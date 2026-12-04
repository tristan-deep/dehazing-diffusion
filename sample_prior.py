"""Draw samples from a trained prior and show them next to the training data.

    python sample_prior.py --model results/models/tissue --data data/invivo/tissue/train

The figure is saved to ``--output``.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("MPLBACKEND", "Agg")

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import tyro
import zea
from keras import ops
from zea.models.diffusion import DiffusionModel

from data import SignalDomain, dataset_pipeline, list_files, load_iq, model_domain
from dehaze import JointDiffusion, SamplerConfig


@dataclass
class Args:
    model: str
    """Diffusion prior (zea preset folder or ``hf://<repo>``)."""
    data: str
    """Training data of that prior, shown for comparison."""
    output: Path = Path("prior_samples.png")
    pipeline: Optional[str] = None
    n_patches: int = 8
    n_frames: int = 2
    """Full-frame samples (0 to skip)."""
    n_steps: int = 200
    seed: int = 0
    device: str = "auto:1"


def patch_bmode(domain: SignalDomain, patches) -> np.ndarray:
    """Envelope (dB) of companded patches, normalized over all patches."""
    iq = domain.from_model(patches)
    env = np.abs(iq[..., 0] + 1j * iq[..., 1])
    return 20 * np.log10(env / env.max() + 1e-12)


def main(args: Args):
    zea.init_device(args.device)
    zea.visualize.set_mpl_style()
    domain = SignalDomain(args.pipeline or dataset_pipeline(args.data), **model_domain(args.model))
    model = DiffusionModel.from_preset(args.model, guidance=None, operator=None)
    rng = np.random.default_rng(args.seed)

    # real patches from random frames of random files
    files = list_files(args.data)
    real = []
    ph, pw = model.input_shape[:2]
    for path in rng.choice(files, args.n_patches):
        with zea.File(path) as f:
            n = f.data.beamformed_data.values.shape[0]
        frame = domain.to_model(load_iq(path, [int(rng.integers(n))]))[0]
        r, c = rng.integers(0, frame.shape[0] - ph + 1), rng.integers(0, frame.shape[1] - pw + 1)
        real.append(frame[r : r + ph, c : c + pw])
    real = np.stack(real)
    fake = ops.convert_to_numpy(
        model.sample(n_samples=args.n_patches, n_steps=args.n_steps, seed=args.seed)
    )

    # full frames: the patch prior on the overlapping patch grid, without guidance
    frames = []
    if args.n_frames:
        sampler = JointDiffusion(
            model, model, SamplerConfig(n_steps=args.n_steps, tau=1.0, lam=0.0, kappa=0.0)
        )
        shape = frame.shape
        for i in range(args.n_frames):
            x, _ = sampler(np.zeros(shape, np.float32), seed=args.seed + i)
            frames.append(domain.bmode(domain.from_model(x[None]))[0])
        real_frame = domain.bmode(domain.filter(load_iq(files[0], [0])))[0]

    n = args.n_patches
    rows = 4 + (1 if frames else 0)
    fig = plt.figure(figsize=(1.4 * n, 2.2 * 4 + (4 if frames else 0)))
    grid = fig.add_gridspec(rows, n, height_ratios=[1, 1, 1, 1] + ([2.2] if frames else []))
    db_real, db_fake = patch_bmode(domain, real), patch_bmode(domain, fake)
    for j in range(n):
        for i, (image, kw, label) in enumerate(
            [
                (real[j, ..., 0], dict(vmin=-1, vmax=1), "data (companded RF)"),
                (fake[j, ..., 0], dict(vmin=-1, vmax=1), "prior (companded RF)"),
                (db_real[j], dict(vmin=-50, vmax=0), "data (B-mode)"),
                (db_fake[j], dict(vmin=-50, vmax=0), "prior (B-mode)"),
            ]
        ):
            ax = fig.add_subplot(grid[i, j])
            ax.imshow(image, cmap="gray", aspect="auto", **kw)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(label, fontsize=8)
    if frames:
        dr = domain.params.get("dynamic_range", [-60, 0])
        sub = grid[4, :].subgridspec(1, len(frames) + 1)
        for k, (image, title) in enumerate(
            [(real_frame, "data frame")]
            + [(f, f"prior frame {i + 1}") for i, f in enumerate(frames)]
        ):
            ax = fig.add_subplot(sub[0, k])
            ax.imshow(image, cmap="gray", vmin=dr[0], vmax=dr[1])
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.suptitle(f"Prior samples: {args.model}")
    fig.tight_layout()
    fig.savefig(args.output, dpi=110)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main(tyro.cli(Args))
