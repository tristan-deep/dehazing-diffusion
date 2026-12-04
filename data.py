"""Data loading and the model domain.

The priors are trained on companded RF data: the IQ data is filtered, converted to RF, scaled to
[-1, 1] and mu-law compressed. All steps can be inverted.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.ndimage
import scipy.signal
import yaml
import zea
from zea import Config, Parameters, Pipeline
from zea.func.ultrasound import demodulate
from zea.ops import Companding

VALUES = "data/beamformed_data/values"


def compand(x, mu: float = 255.0):
    """mu-law compression of ``x`` in [-1, 1]."""
    return Companding._mu_law_compress(x, mu=mu)


def expand(x, mu: float = 255.0):
    """Inverse of :func:`compand`."""
    return Companding._mu_law_expand(x, mu=mu)


def list_files(folder: str) -> list[str]:
    """All zea files in a local folder or ``hf://`` path."""
    with zea.Dataset(folder, validate=False) as dataset:
        return [str(p) for p in dataset.file_paths]


def load_iq(path: str, frames=None) -> np.ndarray:
    """Beamformed IQ ``(n_frames, n_ax, n_lines, 2)`` of a zea file."""
    with zea.File(path) as f:
        values = f.data.beamformed_data.values
        return np.asarray(values[:] if frames is None else values[frames], dtype=np.float32)


def load_masks(path: str, frames=None):
    """gCNR masks ``(n_frames, n_ax, n_lines, 2)`` and their labels, or ``(None, None)``."""
    with zea.File(path) as f:
        try:
            seg = f.data.segmentation
        except (AttributeError, KeyError):
            seg = None
        if seg is None:
            return None, None
        values = seg.values[:] if frames is None else seg.values[frames]
        return np.asarray(values, dtype=bool), list(seg.labels)


def dataset_pipeline(folder: str) -> str:
    """``pipeline.yaml`` of a dataset folder: searched in the folder and its parents."""
    parts = folder.rstrip("/").split("/")
    for i in range(len(parts), 0, -1):
        candidate = "/".join(parts[:i]) + "/pipeline.yaml"
        if candidate.startswith("hf://"):
            try:
                Config.from_path(candidate)
                return candidate
            except Exception:
                continue
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError(f"No pipeline.yaml found for {folder}")


def model_domain(model: str) -> dict:
    """Domain settings saved with a model by ``prepare.py`` / ``train.py`` (``domain.yaml``)."""
    path = Path(model) / "domain.yaml"
    if not path.is_file():
        return {}
    settings = yaml.safe_load(path.read_text())
    settings.pop("pipeline", None)  # the pipeline belongs to the data being processed
    return settings


def _op_name(op) -> str:
    return op if isinstance(op, str) else op["name"]


@dataclass
class SignalDomain:
    """Maps dataset IQ to the model domain (companded RF or IQ) and back.

    Args:
        pipeline: Path to the dataset's ``pipeline.yaml`` (local or ``hf://``). Operations before
            ``envelope_detect`` (e.g. a harmonic filter) are applied before dehazing, the rest
            turns IQ into B-mode images.
        domain: ``"rf"`` (paper) or ``"iq"`` (two channels, ``upsample`` times fewer samples).
        upsample: RF upsampling factor w.r.t. the IQ sampling rate.
        clip: RF amplitude mapped to +-1 before companding.
        mu: mu-law companding parameter.
    """

    pipeline: str
    domain: str = "rf"
    upsample: int = 3
    clip: float = 300.0
    mu: float = 255.0
    config: Config = field(init=False, repr=False)

    def __post_init__(self):
        assert self.domain in ("rf", "iq"), self.domain
        self.config = Config.from_path(self.pipeline)
        self.params = dict(self.config.parameters)
        operations = list(self.config.pipeline.operations)
        names = [_op_name(op) for op in operations]
        pre, post = (
            operations[: names.index("envelope_detect")],
            operations[names.index("envelope_detect") :],
        )
        self._filter = Pipeline.from_config(Config(pipeline={"operations": pre})) if pre else None
        self._bmode = Pipeline.from_config(Config(pipeline={"operations": post}))
        post_names = [_op_name(op) for op in post]
        self._bmode_polar = Pipeline.from_config(
            Config(pipeline={"operations": post[: post_names.index("scan_convert")]})
        )

    def settings(self) -> dict:
        return {k: getattr(self, k) for k in ("pipeline", "domain", "upsample", "clip", "mu")}

    @property
    def channels(self) -> int:
        return 1 if self.domain == "rf" else 2

    @property
    def fs(self) -> float:
        return float(self.params["sampling_frequency"])

    @property
    def fd(self) -> float:
        return float(self.params["demodulation_frequency"])

    def _parameters(self, n_ax: int):
        return Parameters(**{**self.params, "grid_size_z": n_ax, "n_ax": n_ax})

    def filter(self, iq: np.ndarray) -> np.ndarray:
        """Apply the filtering operations of ``pipeline.yaml`` (e.g. the harmonic band-pass)."""
        if self._filter is None:
            return iq
        inputs = self._filter.prepare_parameters(self._parameters(iq.shape[1]))
        return np.asarray(self._filter(data=iq, **inputs)["data"])

    def iq_to_rf(self, iq: np.ndarray) -> np.ndarray:
        """``(..., n_ax, n_lines, 2)`` IQ -> ``(..., n_ax * upsample, n_lines, 1)`` RF.

        Uses FFT resampling rather than ``zea.func.ultrasound.upmix``, whose linear
        interpolation leaves out-of-band images at -30 dB.
        """
        n_ax = iq.shape[-3]
        iq_c = iq[..., 0] + 1j * iq[..., 1]
        iq_up = scipy.signal.resample(iq_c, n_ax * self.upsample, axis=-2)
        t = np.arange(n_ax * self.upsample) / (self.fs * self.upsample)
        rf = np.real(iq_up * np.exp(2j * np.pi * self.fd * t)[:, None])
        return rf[..., None].astype(np.float32)

    def rf_to_iq(self, rf: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`iq_to_rf` (demodulate and decimate)."""
        iq = demodulate(rf, self.fd, self.fs * self.upsample, axis=-3)
        return np.asarray(iq)[..., :: self.upsample, :, :].astype(np.float32)

    def to_model(self, iq: np.ndarray, filtered: bool = False) -> np.ndarray:
        """Dataset IQ -> model domain in [-1, 1]."""
        if not filtered:
            iq = self.filter(iq)
        x = self.iq_to_rf(iq) if self.domain == "rf" else iq
        return np.asarray(compand(x / self.clip, self.mu), dtype=np.float32)

    def from_model(self, x) -> np.ndarray:
        """Model domain -> dataset IQ."""
        x = np.asarray(expand(x, self.mu)) * self.clip
        return self.rf_to_iq(x) if self.domain == "rf" else x.astype(np.float32)

    def bmode(self, iq: np.ndarray, scan_convert: bool = True) -> np.ndarray:
        """Filtered IQ -> B-mode in dB, with the rest of ``pipeline.yaml``."""
        pipeline = self._bmode if scan_convert else self._bmode_polar
        inputs = pipeline.prepare_parameters(self._parameters(iq.shape[1]))
        return np.asarray(pipeline(data=iq, **inputs)["data"])


def tenengrad(image: np.ndarray) -> float:
    """Tenengrad focus measure: mean squared Sobel gradient magnitude."""
    gx = scipy.ndimage.sobel(image, axis=0)
    gy = scipy.ndimage.sobel(image, axis=1)
    return float(np.mean(gx**2 + gy**2))
