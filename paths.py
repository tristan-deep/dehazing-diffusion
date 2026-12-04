"""Default paths. Set them with environment variables or in a ``.env`` file (see ``.env.example``).
Command line flags take precedence.

- ``DEHAZE_DATA_DIR``: dataset root (local folder or ``hf://<repo_id>``).
- ``DEHAZE_RESULTS_DIR``: where models and results are written.
- ``DEHAZE_TISSUE_MODEL`` / ``DEHAZE_HAZE_MODEL``: the two priors (default: where ``train.py``
  saves them).
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent


def _load_dotenv(path: Path = REPO_ROOT / ".env"):
    """Minimal ``.env`` loader: ``KEY=value`` lines; existing env vars are not overwritten."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_load_dotenv()

# Strings rather than Paths, so ``hf://<repo_id>`` datasets work as well.
DATA_DIR = os.environ.get("DEHAZE_DATA_DIR", str(REPO_ROOT / "data")).rstrip("/")
RESULTS_DIR = Path(os.environ.get("DEHAZE_RESULTS_DIR", REPO_ROOT / "results"))

TISSUE_MODEL = os.environ.get("DEHAZE_TISSUE_MODEL", str(RESULTS_DIR / "models" / "tissue"))
HAZE_MODEL = os.environ.get("DEHAZE_HAZE_MODEL", str(RESULTS_DIR / "models" / "haze"))
