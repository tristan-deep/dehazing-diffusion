"""Dehaze frames with the tissue and haze priors.

    python inference.py --data data/invivo/tissue/val --frames 0 25

Saves figures and the dehazed IQ, and gCNR scores if the files contain gCNR masks.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("MPLBACKEND", "Agg")

import csv
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import tyro
import yaml
import zea
from zea import log
from zea.display import histogram_match
from zea.metrics import gcnr

import paths
from data import SignalDomain, dataset_pipeline, list_files, load_iq, load_masks, model_domain
from dehaze import JointDiffusion, SamplerConfig, load_priors


@dataclass
class Args:
    data: str = f"{paths.DATA_DIR}/invivo/tissue/val"
    """Local folder with zea files, or ``hf://<repo>/<subdir>``."""
    tissue_model: str = paths.TISSUE_MODEL
    haze_model: str = paths.HAZE_MODEL
    output_dir: Path = paths.RESULTS_DIR / "inference"
    pipeline: Optional[str] = None
    """Dataset ``pipeline.yaml`` (default: found next to ``--data``)."""
    files: Optional[List[str]] = None
    """File names to process (default: all)."""
    frames: List[int] = field(default_factory=lambda: [0])
    """Frame indices to dehaze in every file."""
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    figures: bool = True
    seed: int = 0
    device: str = "auto:1"


def gcnr_regions(bmode, masks):
    """gCNR between the first (lumen) and second (tissue) mask region."""
    return float(gcnr(bmode[masks[..., 0]], bmode[masks[..., 1]]))


def save_figure(path, images, titles, dynamic_range):
    fig, axes = plt.subplots(1, len(images), figsize=(4 * len(images), 3.6))
    for ax, image, title in zip(axes, images, titles):
        ax.imshow(image, cmap="gray", vmin=dynamic_range[0], vmax=dynamic_range[1])
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(args: Args):
    zea.init_device(args.device)
    zea.visualize.set_mpl_style()
    out_dir = Path(args.output_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "outputs").mkdir(parents=True, exist_ok=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(args).items()}
    (out_dir / "args.yaml").write_text(yaml.safe_dump(settings))

    pipeline = args.pipeline or dataset_pipeline(args.data)
    domain = SignalDomain(pipeline, **model_domain(args.tissue_model))
    dynamic_range = domain.params.get("dynamic_range", [-60, 0])
    tissue, haze = load_priors(args.tissue_model, args.haze_model)
    sampler = JointDiffusion(tissue, haze, args.sampler)

    files = list_files(args.data)
    if args.files:
        files = [f for f in files if Path(f).name in args.files or Path(f).stem in args.files]
    log.info(f"Dehazing {len(args.frames)} frame(s) of {len(files)} file(s).")

    rows = []
    for path in files:
        name = Path(path).stem
        iq = domain.filter(load_iq(path, args.frames))
        masks, _ = load_masks(path, args.frames)
        for i, frame in enumerate(args.frames):
            y = domain.to_model(iq[i : i + 1], filtered=True)[0]
            t0 = time.perf_counter()
            x, h = sampler(y, seed=args.seed + frame)
            seconds = time.perf_counter() - t0
            iq_x = domain.from_model(x[None])
            iq_h = domain.from_model(h[None])
            np.savez_compressed(
                out_dir / "outputs" / f"{name}_{frame:03d}.npz", tissue=iq_x[0], haze=iq_h[0]
            )

            row = {"file": name, "frame": frame, "seconds": seconds}
            if masks is not None:
                row["gcnr_input"] = gcnr_regions(domain.bmode(iq[i : i + 1], False)[0], masks[i])
                row["gcnr_dehazed"] = gcnr_regions(domain.bmode(iq_x, False)[0], masks[i])
            rows.append(row)
            log.info(
                ", ".join(
                    f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()
                )
            )

            if args.figures:
                hazy, dehazed, haze_db = (domain.bmode(d)[0] for d in (iq[i : i + 1], iq_x, iq_h))
                # haze on its own scale, with its level relative to the input in the title
                level = lambda d: np.percentile(np.hypot(d[..., 0], d[..., 1]), 99)  # noqa: E731
                haze_level = 20 * np.log10(level(iq_h) / level(iq[i]))
                # match the input to the output, so the dehazed image keeps its own contrast
                images = [histogram_match(hazy, dehazed), dehazed, haze_db]
                save_figure(
                    out_dir / "figures" / f"{name}_{frame:03d}.png",
                    images,
                    ["hazy input", "dehazed", f"haze ({haze_level:+.0f} dB vs input)"],
                    dynamic_range,
                )

    if not rows:
        log.warning("No files matched, nothing dehazed.")
        return
    with open(out_dir / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if "gcnr_input" in rows[0]:
        g_in = np.mean([r["gcnr_input"] for r in rows])
        g_out = np.mean([r["gcnr_dehazed"] for r in rows])
        log.success(f"gCNR input {g_in:.3f} -> dehazed {g_out:.3f} ({len(rows)} frames)")


if __name__ == "__main__":
    main(tyro.cli(Args))
