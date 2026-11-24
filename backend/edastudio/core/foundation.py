"""Pre-trained ("foundation") models: TabICLv2 for tables and Chronos-2 for time series.

The weights are not part of the installation: each model is downloaded once from Hugging Face, at a pinned
revision, into the app's model folder (``%APPDATA%/EDA Studio/models``) and from then on works offline.
Licences: TabICL BSD-3-Clause, Chronos-2 Apache-2.0 (code and weights) - both allow commercial use.
"""

from __future__ import annotations

import os
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .appdata import app_dir
from .errors import UserError

# quiet, offline-friendly defaults for the Hugging Face / transformers stack (set before they are imported)
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TQDM_DISABLE", "1")


@dataclass(frozen=True)
class Spec:
    repo: str
    revision: str  # pinned commit: the exact weights whose licence was checked
    files: tuple[tuple[str, int], ...]  # (file name, size in bytes)
    label: str
    license: str

    @property
    def size(self) -> int:
        return sum(s for _, s in self.files)

    @property
    def size_mb(self) -> int:
        return round(self.size / 1e6)


SPECS: dict[str, Spec] = {
    "tabicl-clf": Spec("jingang/TabICL", "4dcd344ece2c00be9e831fdd35bed57b5ad83e19",
                       (("tabicl-classifier-v2-20260212.ckpt", 110_368_038),), "TabICLv2 (classification)", "BSD-3-Clause"),
    "tabicl-reg": Spec("jingang/TabICL", "4dcd344ece2c00be9e831fdd35bed57b5ad83e19",
                       (("tabicl-regressor-v2-20260212.ckpt", 114_324_594),), "TabICLv2 (regression)", "BSD-3-Clause"),
    "chronos-2": Spec("amazon/chronos-2", "29ec3766d36d6f73f0696f85560a422f50e8498c",
                      (("config.json", 1_067), ("model.safetensors", 477_930_472)), "Chronos-2", "Apache-2.0"),
    "chronos-2-small": Spec("autogluon/chronos-2-small", "ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a",
                            (("config.json", 969), ("model.safetensors", 111_749_048)), "Chronos-2-small", "Apache-2.0"),
}

_LOCK = threading.Lock()


def model_root() -> Path:
    root = Path(os.environ["EDA_MODEL_DIR"]) if os.environ.get("EDA_MODEL_DIR") else app_dir() / "models"
    root.mkdir(parents=True, exist_ok=True)
    return root


def model_path(name: str) -> Path:
    return model_root() / name


def is_ready(name: str) -> bool:
    spec, d = SPECS[name], model_path(name)
    return all((d / f).is_file() and (d / f).stat().st_size == size for f, size in spec.files)


def status() -> dict[str, dict[str, Any]]:
    return {k: {"ready": is_ready(k), "size_mb": s.size_mb, "label": s.label, "license": s.license} for k, s in SPECS.items()}


def available_ram_gb() -> float:
    try:
        import psutil

        return psutil.virtual_memory().available / 1e9
    except Exception:  # noqa: BLE001
        return 4.0


def ensure(name: str, job: Any | None = None) -> Path:
    """Local folder of the model; downloads the missing files first (with progress on `job`)."""
    if is_ready(name):
        return model_path(name)
    spec, d = SPECS[name], model_path(name)
    with _LOCK:  # one download at a time (two pages may ask for the same model)
        if is_ready(name):
            return d
        from huggingface_hub import hf_hub_download
        from tqdm import tqdm

        done = {"bytes": sum((d / f).stat().st_size for f, s in spec.files if (d / f).is_file() and (d / f).stat().st_size == s)}

        class Progress(tqdm):  # receives the byte counts of the download; prints nothing
            def __init__(self, *a, **kw):
                kw["disable"] = True
                super().__init__(*a, **kw)
                self._got = 0

            def update(self, n=1):
                self._got += n or 0
                if job is not None:
                    got = done["bytes"] + self._got
                    job.update(stage=f"Downloading {spec.label} - first use only ({got / 1e6:.0f} of {spec.size_mb} MB)",
                               pct=min(0.99, got / spec.size))
                    job.check()
                return None

        try:
            for f, size in spec.files:
                if (d / f).is_file() and (d / f).stat().st_size == size:
                    continue
                if job is not None:
                    job.update(stage=f"Downloading {spec.label} - first use only", pct=done["bytes"] / spec.size)
                hf_hub_download(spec.repo, f, revision=spec.revision, local_dir=d, tqdm_class=Progress)
                done["bytes"] += size
        except Exception as exc:  # noqa: BLE001
            if type(exc).__name__ == "Cancelled":
                raise
            raise UserError(
                f"Could not download the pre-trained model {spec.label} ({spec.size_mb} MB).",
                "It is downloaded once and then works offline - check the internet connection (or proxy) and try again.",
            ) from exc
        shutil.rmtree(d / ".cache", ignore_errors=True)  # download bookkeeping of huggingface_hub
        if not is_ready(name):
            raise UserError(f"The download of {spec.label} is incomplete.", "Try again - the download resumes where it stopped.")
    return d
