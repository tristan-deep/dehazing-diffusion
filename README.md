<div align="center">

# Dehazing Ultrasound using Diffusion Models

[**Tristan S. W. Stevens**](https://tristan-deep.github.io/)<sup>1</sup>, [**Faik C. Meral**](https://scholar.google.com/citations?user=kX0KaeUAAAAJ)<sup>2</sup>, [**Jason Yu**](https://ieeexplore.ieee.org/author/37088639661)<sup>2</sup>, [**Iason Z. Apostolakis**](https://scholar.google.com/citations?user=C66CMR5yTYQC)<sup>2</sup>, [**Jean-Luc Robert**](https://scholar.google.com/citations?user=BrY9ygYAAAAJ)<sup>2</sup>, [**Ruud J. G. van Sloun**](https://www.tue.nl/en/research/researchers/ruud-van-sloun)<sup>1</sup>

<sup>1</sup>Eindhoven University of Technology &nbsp;&nbsp; <sup>2</sup>Philips Research

*IEEE Transactions on Medical Imaging, 2024*

[![Project page](https://img.shields.io/badge/Project-Page-1f77b4)](https://dehazing-diffusion.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-2307.11204-b31b1b)](https://arxiv.org/abs/2307.11204)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FTMI.2024.3363460-blue)](https://doi.org/10.1109/TMI.2024.3363460)
[![zea](https://img.shields.io/badge/built%20with-zea-ff7f0e)](https://github.com/tue-bmd/zea)

<img src="assets/cardiac_dehazing.gif" alt="Dehazing a cardiac ultrasound sequence" width="720">

</div>

Official repository for the paper *"Dehazing Ultrasound using Diffusion Models"*.

Haze from multipath reverberations in the chest wall degrades cardiac ultrasound, especially in difficult-to-image patients. We model a hazy beamformed RF signal as the sum of tissue and haze, `y = x + γh`, and learn a separate diffusion prior for each. Dehazing is posterior sampling from `p(x, h | y)` with both priors at once:

1. **Two diffusion priors:** A tissue model trained on clean data and a haze model trained on haze-only data ([train.py](train.py)). The modeling is done in the beamformed RF domain.
2. **Companded RF:** The priors operate on companded RF data (patches), which compresses its high dynamic range of RF data into a range more suitable for neural networks. The measurement model is applied in the RF domain ([data.py](data.py)).
3. **Joint posterior sampling:** Tissue and haze are sampled jointly, interleaving reverse diffusion steps with data-consistency steps on both for guidance. This follows the removing structured noise approach using joint posterior sampling of [Stevens et al., 2025 (TMLR)](https://openreview.net/forum?id=BvKYsaOVEn).

## Built with zea

This code is built on [**zea**](https://github.com/tue-bmd/zea) ([docs](https://zea.readthedocs.io)) with the [JAX](https://docs.jax.dev) backend. zea provides the diffusion models, the ultrasound processing pipeline (filtering, envelope detection, scan conversion) and data handling, including streaming datasets from the Hugging Face Hub.

## Installation

Use Linux (or WSL2) with an NVIDIA GPU. Install [uv](https://docs.astral.sh/uv/), then:

```bash
uv sync
```

Paths to data, models and results can be set with command line flags or in a `.env` file (see [.env.example](.env.example)). A [dev container](.devcontainer/devcontainer.json) is included.

## Data

> [!NOTE]
> The in-vivo dataset and the trained models from the paper are not publicly available. Train the two priors on your own data, then use them to dehaze.

The scripts read [zea format](https://zea.readthedocs.io/en/latest/data-acquisition.html) hdf5 files with beamformed IQ data, `data/beamformed_data/values` of shape `(frames, depth, lines, 2)`. Each dataset comes with a [zea pipeline](https://zea.readthedocs.io/en/latest/pipeline.html) `pipeline.yaml` (see [pipeline.example.yaml](pipeline.example.yaml)) that holds the acquisition parameters and turns IQ into B-mode images; operations before `envelope_detect` (e.g. a harmonic band-pass) are applied before dehazing. Expected layout:

```
data/
  invivo/
    pipeline.yaml
    tissue/{train,val}/*.hdf5   # clean data (train), hazy data to dehaze (val)
    haze/train/*.hdf5           # haze-only data
```

Haze-only data can come from a haze phantom, or be estimated from hazy recordings by cancelling the main lobe with two inverted receive apodizations (see the paper). Files to evaluate can hold gCNR regions in `data/segmentation` (labels `lumen`, `tissue`).

## Step 1: Training

Convert the training data to the model domain (companded RF) once. `--keep-fraction` keeps the haze patches with the lowest focus measure, which removes tissue that leaked into haze estimates:

```bash
python prepare.py --data data/invivo/tissue/train --output results/cache/invivo/tissue/train
python prepare.py --data data/invivo/haze/train --output results/cache/invivo/haze/train --keep-fraction 0.5
```

Train the tissue and haze priors on random patches of the prepared data:

```bash
python train.py --data results/cache/invivo/tissue/train --output-dir results/models/tissue
python train.py --data results/cache/invivo/haze/train --output-dir results/models/haze
```

You can draw from the prior (e.g. generate new data from the diffusion model) using the following command to verify the training completed successfully:

```bash
python sample_prior.py --model results/models/tissue --data data/invivo/tissue/train
```

## Step 2: Dehazing

```bash
python inference.py --data data/invivo/tissue/val --frames 0 25
```

Figures (hazy input, dehazed tissue, haze estimate), the dehazed IQ and gCNR scores are written to `results/inference`. The model domain (companding, RF upsampling) is read from the `domain.yaml` that `prepare.py` writes and `train.py` copies next to the model; the `pipeline.yaml` comes from the data being dehazed.

The sampler settings are documented in [dehaze.py](dehaze.py). The data-consistency weights set the amount of dehazing: `--sampler.kappa` (haze) relative to `--sampler.lam` (tissue); a larger ratio removes more haze, but too large removes tissue as well. Overlapping patches are averaged after every step (`--sampler.stitch`).

## Image domain

This method only holds for a forward model in the RF domain and hence one needs to have access to the beamformed RF data. The [Open-H-RF](https://open-h.github.io/Open-H-RF/) repository provides many raw ultrasound channel datasets, including cardiac data.

If only B-mode images are available, one can resort to an alternative method that explores the low-rank structure of haze in the image domain, see [Stevens et al., 2026 (ICASSP)](https://zea.readthedocs.io/en/latest/notebooks/models/nuclear_dehazing_example.html).

## License

[Apache 2.0](LICENSE).

## Citation
For the method:
```bibtex
@article{stevens2024dehazing,
  title   = {Dehazing Ultrasound using Diffusion Models},
  author  = {Stevens, Tristan S. W. and Meral, Faik C. and Yu, Jason and Apostolakis, Iason Z. and
             Robert, Jean-Luc and van Sloun, Ruud J. G.},
  journal = {IEEE Transactions on Medical Imaging},
  volume  = {43},
  number  = {10},
  year    = {2024},
  doi     = {10.1109/TMI.2024.3363460},
}
```
For the code:
```bibtex
@article{stevens2026zea,
  title     = {{zea}: A Toolbox for Cognitive Ultrasound Imaging},
  author    = {Stevens, Tristan S. W. and van Nierop, Wessel L. and Luijten, Ben and
               van de Schaft, Vincent and Nolan, Oisín and Federici, Beatrice and
               van Harten, Louis D. and Penninga, Simon W. and Schueler, Noortje I. P. and
               van Sloun, Ruud J. G.},
  journal   = {Journal of Open Source Software},
  publisher = {The Open Journal},
  volume    = {11},
  number    = {121},
  pages     = {9881},
  year      = {2026},
  doi       = {10.21105/joss.09881},
}
```
