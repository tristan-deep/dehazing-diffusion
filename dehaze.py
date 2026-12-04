"""Joint posterior sampling with a tissue and a haze prior (Algorithm 1 of the paper).

Follows the joint posterior sampling for removing structured noise of Stevens et al., TMLR 2025
(https://openreview.net/forum?id=BvKYsaOVEn).

The measurement is the sum of tissue and haze in the RF domain, ``y = x + gamma h``. The priors
work on companded data, so the measurement model is ``y = C(C^-1(x) + gamma C^-1(h))``.

The image is split into overlapping patches of the prior's size, and the patches are stitched
back together after every step.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import keras
import numpy as np
from zea.func import images_to_patches, patches_to_images
from zea.func.tensor import fold_seed, materialize_seed
from zea.models.diffusion import DiffusionModel

from data import compand, expand


@dataclass
class SamplerConfig:
    """Hyperparameters of the joint sampler."""

    n_steps: int = 200
    """Total number of diffusion steps T."""
    tau: float = 0.8
    """Start the reverse diffusion at t = tau from the noised measurement (CCDF)."""
    lam: float = 0.05
    """Data-consistency weight for the tissue (tuned; the paper's VE sampler used 0.5)."""
    kappa: float = 0.75
    """Data-consistency weight for the haze (tuned; the paper's VE sampler used 0.5)."""
    gamma: float = 1.0
    """Haze amplitude in the measurement model; sets how much haze is removed. Unused with
    ``alpha``."""
    guidance: str = "projection"
    """Data-consistency step of the joint sampler:

    - ``projection``: on x_t, against the noised measurement y_t. Used in the paper (Stevens et
      al., IEEE TMI 2024, https://doi.org/10.1109/TMI.2024.3363460).
    - ``tweedie``: on the Tweedie estimates x0 and h0, then re-noised consistently. Extension,
      not in the paper.
    - ``weighted``: as ``tweedie``, with the residual split by the posterior variances of x0
      and h0. Extension, not in the paper.
    - ``dps``: Diffusion Posterior Sampling, gradients through the networks (Chung et al.,
      ICLR 2023, https://arxiv.org/abs/2209.14687), also used in the TMLR paper. Not in the
      TMI paper.
    """
    fixed_measurement_noise: bool = False
    """Projection only: diffuse y with the noise of the initialization instead of fresh noise."""
    dps_normalize: bool = True
    """DPS only: step along the gradient of ||y - A(x0, h0)|| instead of its square."""
    tissue_std: float = 0.167
    """Weighted only: std of the tissue training data (model domain)."""
    haze_std: float = 0.105
    """Weighted only: std of the haze training data (model domain)."""
    rho: float = 0.05
    """Weighted only: measurement noise std; larger means softer data consistency."""
    alpha: tuple[float, float] | None = None
    """Convex blend ``y = C((1 - a) C^-1(x) + a C^-1(h))`` instead of ``gamma`` (as the original
    implementation), with ``a`` going from ``alpha[0]`` at the top to ``alpha[1]`` at the bottom
    along a sigmoid over depth. The original used (0.1, 0.3)."""
    stochastic: bool = True
    """Stochastic (DDPM) reverse steps, as the paper's Euler-Maruyama sampler."""
    overlap: float = 0.1
    """Minimum overlap between neighbouring patches, as a fraction of the patch size."""
    stitch: str = "average"
    """Combine overlapping patches by ``average`` (as the original implementation) or
    ``replace``."""
    mu: float = 255.0
    """Companding parameter, must match the data domain."""


def patch_layout(size: int, patch: int, min_overlap: int):
    """Overlap (>= ``min_overlap``) and padded size so patches tile ``size`` exactly."""
    if size <= patch:
        return 0, patch
    n = int(np.ceil((size - min_overlap) / (patch - min_overlap)))
    overlap = (n * patch - size) // (n - 1)
    return overlap, patch + (n - 1) * (patch - overlap)


class JointDiffusion:
    """Dehaze companded ultrasound frames with a tissue and a haze diffusion prior."""

    def __init__(self, tissue: DiffusionModel, haze: DiffusionModel, config: SamplerConfig):
        assert tuple(haze.input_shape) == tuple(tissue.input_shape), "priors must match"
        self.tissue = tissue
        self.haze = haze
        self.config = config
        self.patch_shape = tuple(tissue.input_shape[:2])
        self._compiled = {}

    def measurement(self, x, h, scale=1.0, gamma=None):
        """Measurement model ``C(C^-1(x) + gamma C^-1(h))`` in the companded domain.

        ``scale`` maps the signals to [-1, 1] before (de)companding. Noisy states ``x_t`` exceed
        that range, so the data-consistency step uses the current range of the states (as the
        original implementation), which keeps the gradients bounded at high noise levels.
        """
        mu = self.config.mu
        gamma = self.config.gamma if gamma is None else gamma
        if self.config.alpha is not None:  # gamma holds the blend weight a
            mixed = (1 - gamma) * expand(x / scale, mu) + gamma * expand(h / scale, mu)
        else:
            mixed = expand(x / scale, mu) + gamma * expand(h / scale, mu)
        return scale * compand(mixed, mu)

    def _build(self, image_shape):
        cfg = self.config
        (h, w, c), (ph, pw) = image_shape, self.patch_shape
        (oy, padded_h) = patch_layout(h, ph, int(np.ceil(cfg.overlap * ph)))
        (ox, padded_w) = patch_layout(w, pw, int(np.ceil(cfg.overlap * pw)))
        overlap = (oy, ox)
        padded = (padded_h, padded_w, c)
        valid = jnp.zeros(padded).at[:h, :w].set(1.0)
        gamma = jnp.full((padded_h, 1, 1), cfg.gamma, jnp.float32)
        if cfg.alpha is not None:
            # sigmoid over depth from alpha[0] (top) to alpha[1] (bottom), as originally
            ramp = jax.nn.sigmoid(jnp.linspace(-10, 10, h))
            ramp = jnp.pad(ramp, (0, padded_h - h), mode="edge")
            gamma = (cfg.alpha[0] + (cfg.alpha[1] - cfg.alpha[0]) * ramp)[:, None, None]

        def to_patches(image):
            return images_to_patches(image[None], self.patch_shape, overlap)

        n_y, n_x = to_patches(jnp.zeros(padded)).shape[1:3]
        n_patches = n_y * n_x

        def flat(patches):
            return jnp.reshape(patches, (n_patches, ph, pw, c))

        def unflat(patches):
            return jnp.reshape(patches, (1, n_y, n_x, ph, pw, c))

        def stitch(patches):
            return patches_to_images(unflat(patches), padded, overlap, window_type=cfg.stitch)[0]

        def rates(model, t):
            noise, signal = model.diffusion_schedule(jnp.full((n_patches, 1, 1, 1), t))
            return noise, signal

        step_size = 1.0 / cfg.n_steps
        initial_step = round((1 - cfg.tau) * cfg.n_steps)

        def error(x, h, y, scale=1.0, gamma_rt=None):
            g = gamma if cfg.alpha is not None or gamma_rt is None else gamma_rt
            return jnp.sum(valid * (y - self.measurement(x, h, scale, g)) ** 2)

        def denoise(model, state, t):
            noise, signal = rates(model, t)
            return model.denoise(flat(to_patches(state)), noise, signal, training=False)

        def reverse(model, pred_noises, pred_images, t, seed):
            _, signal = rates(model, t)
            next_noise, next_signal = rates(model, t - step_size)
            patches = model.reverse_diffusion_step(
                shape=(n_patches, ph, pw, c),
                pred_images=pred_images,
                pred_noises=pred_noises,
                signal_rates=signal,
                next_signal_rates=next_signal,
                next_noise_rates=next_noise,
                seed=seed,
                stochastic_sampling=cfg.stochastic,
            )
            return stitch(patches)

        def step_fn(step, carry):
            x_t, h_t, _, _, y, seed, weights = carry
            lam, kappa, gamma_rt = weights
            t = 1.0 - step * step_size
            seed_y, seed_x, seed_h = (fold_seed(seed, 3 * step + i) for i in range(3))

            if cfg.guidance == "projection":
                noise, signal = rates(self.tissue, t)
                seed_noise = seed if cfg.fixed_measurement_noise else seed_y
                y_t = signal[0] * y + noise[0] * keras.random.normal(y.shape, seed=seed_noise)
                scale = jax.lax.stop_gradient(
                    jnp.maximum(jnp.max(jnp.abs(jnp.stack([x_t, h_t, y_t]))), 1.0)
                )
                g_x, g_h = jax.grad(error, argnums=(0, 1))(x_t, h_t, y_t, scale, gamma_rt)
                x_t = x_t - lam * g_x
                h_t = h_t - kappa * g_h
                eps_x, x0 = denoise(self.tissue, x_t, t)
                eps_h, h0 = denoise(self.haze, h_t, t)
                g_x0 = g_h0 = 0.0
            elif cfg.guidance == "tweedie":
                eps_x, x0 = denoise(self.tissue, x_t, t)
                eps_h, h0 = denoise(self.haze, h_t, t)
                g_x, g_h = jax.grad(error, argnums=(0, 1))(stitch(x0), stitch(h0), y, 1.0, gamma_rt)
                x0 = flat(to_patches(stitch(x0) - lam * g_x))
                h0 = flat(to_patches(stitch(h0) - kappa * g_h))
                # noise estimates consistent with the corrected images
                (noise_x, signal_x), (noise_h, signal_h) = (
                    rates(self.tissue, t),
                    rates(self.haze, t),
                )
                eps_x = (flat(to_patches(x_t)) - signal_x * x0) / noise_x
                eps_h = (flat(to_patches(h_t)) - signal_h * h0) / noise_h
                g_x0 = g_h0 = 0.0
            elif cfg.guidance == "weighted":
                # Kalman-style split of the residual by the posterior variances of x0 and h0
                (noise_x, signal_x), (noise_h, signal_h) = (
                    rates(self.tissue, t),
                    rates(self.haze, t),
                )
                var_x = (
                    cfg.tissue_std**2
                    * noise_x[0] ** 2
                    / (noise_x[0] ** 2 + signal_x[0] ** 2 * cfg.tissue_std**2)
                )
                var_h = (
                    cfg.haze_std**2
                    * noise_h[0] ** 2
                    / (noise_h[0] ** 2 + signal_h[0] ** 2 * cfg.haze_std**2)
                )
                total = var_x + gamma_rt**2 * var_h + cfg.rho**2
                eps_x, x0 = denoise(self.tissue, x_t, t)
                eps_h, h0 = denoise(self.haze, h_t, t)
                g_x, g_h = jax.grad(error, argnums=(0, 1))(stitch(x0), stitch(h0), y, 1.0, gamma_rt)
                x0 = flat(to_patches(stitch(x0) - lam * var_x / total * 0.5 * g_x))
                h0 = flat(to_patches(stitch(h0) - kappa * var_h / total * 0.5 * g_h))
                eps_x = (flat(to_patches(x_t)) - signal_x * x0) / noise_x
                eps_h = (flat(to_patches(h_t)) - signal_h * h0) / noise_h
                g_x0 = g_h0 = 0.0
            elif cfg.guidance == "dps":

                def dps_error(x_t, h_t):
                    eps_x, x0 = denoise(self.tissue, x_t, t)
                    eps_h, h0 = denoise(self.haze, h_t, t)
                    return error(stitch(x0), stitch(h0), y, 1.0, gamma_rt), (eps_x, x0, eps_h, h0)

                (err, (eps_x, x0, eps_h, h0)), (g_x, g_h) = jax.value_and_grad(
                    dps_error, argnums=(0, 1), has_aux=True
                )(x_t, h_t)
                if cfg.dps_normalize:  # step along grad ||r|| (Chung et al.: zeta / ||r||)
                    g_x, g_h = (g / (2 * jnp.sqrt(err) + 1e-8) for g in (g_x, g_h))
                g_x0, g_h0 = lam * g_x, kappa * g_h
            else:
                raise ValueError(f"Unknown guidance {cfg.guidance}")

            x_next = reverse(self.tissue, eps_x, x0, t, seed_x) - g_x0
            h_next = reverse(self.haze, eps_h, h0, t, seed_h) - g_h0
            return x_next, h_next, stitch(x0), stitch(h0), y, seed, weights

        def init(y, seed, weights):
            y = jnp.pad(y, ((0, padded_h - h), (0, padded_w - w), (0, 0)))
            t0 = 1.0 - initial_step * step_size
            noise, signal = rates(self.tissue, t0)
            x_t = signal[0] * y + noise[0] * keras.random.normal(y.shape, seed=seed)
            h_t = x_t  # h_tau = x_tau (Algorithm 1)
            return (x_t, h_t, jnp.zeros_like(y), jnp.zeros_like(y), y, seed, weights)

        @jax.jit
        def run(y, seed, weights):
            carry = jax.lax.fori_loop(initial_step, cfg.n_steps, step_fn, init(y, seed, weights))
            return carry[2][:h, :w], carry[3][:h, :w]

        @jax.jit
        def run_tracked(y, seed, weights):
            def scan_fn(carry, step):
                carry = step_fn(step, carry)
                return carry, (carry[2][:h, :w], carry[3][:h, :w])

            steps = jnp.arange(initial_step, cfg.n_steps)
            _, (x0s, h0s) = jax.lax.scan(scan_fn, init(y, seed, weights), steps)
            return x0s, h0s

        return run, run_tracked

    def __call__(self, y, seed: int = 0, track: bool = False, lam=None, kappa=None, gamma=None):
        """Dehaze one companded frame ``y`` of shape ``(H, W, C)``.

        Returns:
            ``(tissue, haze)`` estimates in the companded domain, each ``(H, W, C)``, or with
            ``track`` the Tweedie estimates of every step, each ``(steps, H, W, C)`` with
            ``steps = n_steps - round((1 - tau) * n_steps)``.
            ``lam``, ``kappa`` and ``gamma`` override the config without recompiling.
        """
        y = jnp.asarray(y, jnp.float32)
        if y.shape not in self._compiled:
            self._compiled[y.shape] = self._build(y.shape)
        run = self._compiled[y.shape][1 if track else 0]
        cfg = self.config
        weights = tuple(
            jnp.float32(cfg_value if value is None else value)
            for value, cfg_value in ((lam, cfg.lam), (kappa, cfg.kappa), (gamma, cfg.gamma))
        )
        x0, h0 = run(y, materialize_seed(seed), weights)
        return np.asarray(x0), np.asarray(h0)


def load_priors(tissue_path: str, haze_path: str):
    """Load the two diffusion priors (zea presets)."""
    tissue = DiffusionModel.from_preset(tissue_path, guidance=None, operator=None)
    haze = DiffusionModel.from_preset(haze_path, guidance=None, operator=None)
    return tissue, haze
