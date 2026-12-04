"""Convert a dataset to the model domain (companded RF) for training.

    python prepare.py --data data/invivo/tissue/train --output results/cache/invivo/tissue/train
    python prepare.py --data data/invivo/haze/train --output results/cache/invivo/haze/train \
        --keep-fraction 0.5

With ``--keep-fraction``, random patches are taken from every frame and only the fraction with
the lowest focus measure is kept. This removes tissue from the haze data (Section III-C.4 of the
paper).
"""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import tyro
import yaml
import zea
from zea import File, log
from zea.beamform.pixelgrid import polar_pixel_grid

from data import SignalDomain, dataset_pipeline, list_files, load_iq, tenengrad


@dataclass
class Args:
    data: str
    """Dataset split (local folder or ``hf://<repo>/<subdir>``) with beamformed IQ."""
    output: Path
    pipeline: Optional[str] = None
    """Dataset ``pipeline.yaml`` (default: found next to ``--data``)."""
    domain: str = "rf"
    upsample: int = 3
    clip: float = 300.0
    mu: float = 255.0
    keep_fraction: Optional[float] = None
    """Write focus-selected patches instead of frames, keeping this fraction."""
    keep_sharpest: bool = False
    """Keep the patches with the highest focus measure instead of the lowest (e.g. tissue)."""
    patch_shape: Tuple[int, int] = (128, 64)
    patches_per_frame: int = 32
    seed: int = 0
    device: str = "cpu"


def frame_coordinates(domain: SignalDomain, n_ax: int, n_lines: int):
    """Polar grid of the model-domain frames, if the pipeline defines one."""
    params = domain.params
    if "zlims" not in params or "polar_limits" not in params:
        return None
    return polar_pixel_grid(params["polar_limits"], params["zlims"], n_ax, n_lines).astype(
        np.float32
    )


def select_patches(frames, domain: SignalDomain, args: Args, rng) -> np.ndarray:
    """Random patches with the lowest (or with ``keep_sharpest`` highest) focus measure."""
    ph, pw = args.patch_shape
    patches, focus = [], []
    for frame in frames:
        h, w, _ = frame.shape
        for _ in range(args.patches_per_frame):
            r, c = rng.integers(0, h - ph + 1), rng.integers(0, w - pw + 1)
            patch = frame[r : r + ph, c : c + pw]
            iq = domain.from_model(patch[None])[0]
            envelope_db = 20 * np.log10(np.abs(iq[..., 0] + 1j * iq[..., 1]) + 1e-6)
            patches.append(patch)
            focus.append(tenengrad(envelope_db))
    order = np.argsort(focus)[::-1] if args.keep_sharpest else np.argsort(focus)
    keep = order[: round(args.keep_fraction * len(patches))]
    return np.stack([patches[i] for i in np.sort(keep)])


def main(args: Args):
    zea.init_device(args.device)
    pipeline = args.pipeline or dataset_pipeline(args.data)
    domain = SignalDomain(pipeline, args.domain, args.upsample, args.clip, args.mu)
    rng = np.random.default_rng(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "domain.yaml").write_text(yaml.safe_dump(domain.settings()))

    description = (
        f"Model domain of {args.data}: {args.domain}, upsample {args.upsample}, "
        f"clip {args.clip}, mu {args.mu}, pipeline {pipeline}."
    )
    for path in list_files(args.data):
        frames = domain.to_model(load_iq(path))
        if args.keep_fraction:
            values, coordinates = select_patches(frames, domain, args, rng), None
            description_file = (
                description
                + f" Focus-selected patches ({args.keep_fraction}, sharpest={args.keep_sharpest})."
            )
        else:
            values = frames
            coordinates = frame_coordinates(domain, *frames.shape[1:3])
            description_file = description
        File.create(
            path=args.output / Path(path).name,
            data={"beamformed_data": {"values": values, "coordinates": coordinates}},
            description=description_file,
            overwrite=True,
            warn_missing_optional_fields=False,
        )
        log.info(f"{Path(path).name}: {values.shape}")


if __name__ == "__main__":
    main(tyro.cli(Args))
