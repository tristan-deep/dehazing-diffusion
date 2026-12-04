"""Train a diffusion prior on random patches of the output of ``prepare.py``.

    python train.py --data results/cache/invivo/tissue/train --output-dir results/models/tissue
    python train.py --data results/cache/invivo/haze/train --output-dir results/models/haze

The model is saved as a zea preset.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("MPLBACKEND", "Agg")

import csv
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import jax
import jax.numpy as jnp
import keras
import matplotlib.pyplot as plt
import numpy as np
import tyro
import yaml
import zea
from keras import ops
from zea import log
from zea.models.diffusion import DiffusionModel

import paths
from data import VALUES, list_files


@dataclass
class Args:
    data: str = str(paths.RESULTS_DIR / "cache" / "invivo" / "tissue" / "train")
    """Output of ``prepare.py`` (local folder or ``hf://<repo>/<subdir>``)."""
    output_dir: Path = Path(paths.TISSUE_MODEL)
    init_from: Optional[str] = None
    """Optional preset (local folder or ``hf://<repo>``) to fine-tune from."""

    patch_shape: Tuple[int, int] = (128, 64)
    """(axial, lateral) patch size in model-domain samples."""
    widths: List[int] = field(default_factory=lambda: [64, 128, 256, 256])
    block_depth: int = 2
    min_signal_rate: float = 0.02
    max_signal_rate: float = 0.9999
    """Close to 1, so the last steps resolve the fine RF speckle (paper: sigma_min=0.01)."""

    epochs: int = 100
    steps_per_epoch: int = 1000
    batch_size: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    ema: float = 0.999
    brightness: float = 0.0
    """Max random brightness offset. The paper used 0.1 (on [0, 1]), but on companded RF it is a
    DC offset that the prior learns to generate, so it is off by default."""
    seed: int = 42
    device: str = "auto:1"


def load_data(path: str):
    """All frames (or patches) of a dataset in one array ``(n, height, width, channels)``."""
    loader = zea.Dataloader(path, key=VALUES, batch_size=None, shuffle=False)
    data = np.stack([np.asarray(sample) for sample in loader])
    loader.close()
    return data


def sample_patches(data, key, batch_size: int, patch_shape):
    """Random patches from random frames of ``data`` (on device)."""
    n, height, width, channels = data.shape
    (ph, pw), keys = patch_shape, jax.random.split(key, 3)
    idx = jax.random.randint(keys[0], (batch_size,), 0, n)
    rows = jax.random.randint(keys[1], (batch_size,), 0, height - ph + 1)
    cols = jax.random.randint(keys[2], (batch_size,), 0, width - pw + 1)

    def crop(i, r, c):
        return jax.lax.dynamic_slice(data, (i, r, c, 0), (1, ph, pw, channels))[0]

    return jax.vmap(crop)(idx, rows, cols)


def augment(images, key, brightness: float):
    """Random left-right flips and brightness offsets, clipped to [-1, 1]."""
    key_flip, key_offset = jax.random.split(key)
    flip = jax.random.bernoulli(key_flip, 0.5, (images.shape[0], 1, 1, 1))
    images = jnp.where(flip, images[:, :, ::-1], images)
    offset = jax.random.uniform(
        key_offset, (images.shape[0], 1, 1, 1), minval=-brightness, maxval=brightness
    )
    return jnp.clip(images + offset, -1, 1)


def build_model(args: Args, channels: int) -> DiffusionModel:
    if args.init_from is not None:
        log.info(f"Initializing from {log.yellow(args.init_from)}")
        return DiffusionModel.from_preset(args.init_from, guidance=None, operator=None)
    return DiffusionModel(
        input_shape=(*args.patch_shape, channels),
        input_range=(-1, 1),
        min_signal_rate=args.min_signal_rate,
        max_signal_rate=args.max_signal_rate,
        network_kwargs={"widths": args.widths, "block_depth": args.block_depth},
        ema_val=args.ema,
        guidance=None,
        operator=None,
    )


def make_train_step(model: DiffusionModel, optimizer, args: Args):
    """Jitted, functional (stateless) training step for the JAX backend."""
    network = model.network
    ema = args.ema

    def loss_fn(trainable, non_trainable, data, key):
        key_noise, key_time, key_aug, key_patch = jax.random.split(key, 4)
        images = sample_patches(data, key_patch, args.batch_size, args.patch_shape)
        images = augment(images, key_aug, args.brightness)
        noises = jax.random.normal(key_noise, images.shape)
        times = jax.random.uniform(
            key_time, (images.shape[0], 1, 1, 1), minval=model.min_t, maxval=model.max_t
        )
        noise_rates, signal_rates = model.diffusion_schedule(times)
        noisy_images = signal_rates * images + noise_rates * noises
        pred_noises, non_trainable = network.stateless_call(
            trainable, non_trainable, [noisy_images, noise_rates**2], training=True
        )
        pred_images = (noisy_images - noise_rates * pred_noises) / signal_rates
        noise_loss = jnp.mean((pred_noises - noises) ** 2)
        image_loss = jnp.mean(jnp.abs(pred_images - images))
        return noise_loss, (non_trainable, image_loss)

    @jax.jit
    def train_step(state, data, key):
        trainable, non_trainable, opt_vars, ema_trainable = state
        (noise_loss, (non_trainable, image_loss)), grads = jax.value_and_grad(
            loss_fn, has_aux=True
        )(trainable, non_trainable, data, key)
        trainable, opt_vars = optimizer.stateless_apply(opt_vars, grads, trainable)
        ema_trainable = [ema * e + (1 - ema) * w for e, w in zip(ema_trainable, trainable)]
        state = (trainable, non_trainable, opt_vars, ema_trainable)
        return state, {"noise_loss": noise_loss, "image_loss": image_loss}

    return train_step


def ema_variables(model, variables):
    """EMA-network counterparts of ``model.network`` variables."""
    pairs = {id(w): e for w, e in zip(model.network.weights, model.ema_network.weights)}
    return [pairs[id(v)] for v in variables]


def write_state(model, optimizer, state):
    """Copy the functional training state back into the keras variables."""
    trainable, non_trainable, opt_vars, ema_trainable = state
    network = model.network
    for var, value in zip(network.trainable_variables, trainable):
        var.assign(value)
    for var, value in zip(network.non_trainable_variables, non_trainable):
        var.assign(value)
    for var, value in zip(optimizer.variables, opt_vars):
        var.assign(value)
    for var, value in zip(ema_variables(model, network.trainable_variables), ema_trainable):
        var.assign(value)
    for var, value in zip(ema_variables(model, network.non_trainable_variables), non_trainable):
        var.assign(value)


def save_samples(model, data_patches, path, seed, n=8):
    """Unconditional samples (top) next to training patches (bottom)."""
    samples = ops.convert_to_numpy(model.sample(n_samples=n, n_steps=50, seed=seed))
    fig, axes = plt.subplots(2, n, figsize=(1.2 * n, 4.5))
    for ax, image in zip(axes.T, zip(samples, data_patches[:n])):
        for a, im in zip(ax, image):
            a.imshow(im[..., 0], cmap="gray", vmin=-1, vmax=1, aspect="auto")
            a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(args: Args):
    zea.init_device(args.device)
    keras.utils.set_random_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    settings = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(args).items()}
    (out_dir / "train_args.yaml").write_text(yaml.safe_dump(settings))
    if (Path(args.data) / "domain.yaml").is_file():  # model domain, read by inference.py
        shutil.copy(Path(args.data) / "domain.yaml", out_dir / "domain.yaml")

    files = list_files(args.data)
    with zea.File(files[0]) as f:
        log.info(f"Data: {f.description}")
    data = jnp.asarray(load_data(args.data), dtype=jnp.float32)
    log.info(f"{data.shape[0]} samples of shape {data.shape[1:]} from {len(files)} files.")

    model = build_model(args, data.shape[-1])
    optimizer = keras.optimizers.AdamW(args.learning_rate, weight_decay=args.weight_decay)
    optimizer.build(model.network.trainable_variables)
    train_step = make_train_step(model, optimizer, args)

    state = (
        [v.value for v in model.network.trainable_variables],
        [v.value for v in model.network.non_trainable_variables],
        [v.value for v in optimizer.variables],
        # EMA starts from the online weights (the cloned EMA network has its own random init)
        [v.value for v in model.network.trainable_variables],
    )
    key = jax.random.PRNGKey(args.seed)
    log_file = out_dir / "log.csv"
    with open(log_file, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "noise_loss", "image_loss", "seconds"])

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        progbar = keras.utils.Progbar(args.steps_per_epoch, unit_name="step")
        losses = []
        for step in range(args.steps_per_epoch):
            key, step_key = jax.random.split(key)
            state, logs = train_step(state, data, step_key)
            losses.append((logs["noise_loss"], logs["image_loss"]))
            if (step + 1) % 100 == 0:  # fetching values syncs with the GPU
                progbar.update(step + 1, list(zip(("n_loss", "i_loss"), map(float, losses[-1]))))
        noise_loss, image_loss = np.mean(np.asarray(losses), axis=0)
        with open(log_file, "a", newline="") as f:
            csv.writer(f).writerow([epoch, noise_loss, image_loss, time.perf_counter() - t0])

        write_state(model, optimizer, state)
        model.save_to_preset(str(out_dir))
        if epoch % 10 == 0 or epoch == 1:
            save_samples(
                model,
                np.asarray(sample_patches(data, jax.random.PRNGKey(-epoch), 8, args.patch_shape)),
                out_dir / f"samples_epoch_{epoch:03d}.png",
                jax.random.PRNGKey(epoch),
            )
        log.success(f"Epoch {epoch}: n_loss={noise_loss:.4f}, saved to {log.yellow(out_dir)}")


if __name__ == "__main__":
    main(tyro.cli(Args))
