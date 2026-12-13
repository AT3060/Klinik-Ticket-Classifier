"""Model versioning and rollback.

models/registry.json lists every deployable model version:

    {
      "active": "2.0.0",
      "versions": {
        "1.0.0": {"source": "hf://Areftawana3/klinik-ticket-classifier-geberta-int8@<commit>",
                  "path": "models/1.0.0", "sha256": "...", "policy": {...}, "metrics": {...},
                  "created": "2026-09-23", "notes": "..."},
        "2.0.0": {...}
      }
    }

* Each version pins the exact model files (path + sha256 of model.onnx); the service
  refuses to start if the checksum does not match.
* Each version carries its own decision thresholds and the evaluation numbers it was
  released with, so a rollback restores model AND policy together.
* Rollback = set "active" to the previous version (or start with MODEL_VERSION=1.0.0)
  and restart. Nothing is deleted.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .predictor import Policy


@dataclass
class ModelVersion:
    version: str
    path: Path
    sha256: str | None
    policy: Policy
    metrics: dict
    source: str = ""


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def load_version(registry_file: str | Path, version: str | None = None) -> ModelVersion:
    registry_file = Path(registry_file)
    reg = json.loads(registry_file.read_text())
    v = version or reg["active"]
    if v not in reg["versions"]:
        raise KeyError(f"model version {v!r} not in {registry_file}; known: {sorted(reg['versions'])}")
    e = reg["versions"][v]
    path = Path(e["path"])
    if not path.is_absolute():
        path = registry_file.parent.parent / path
    return ModelVersion(v, path, e.get("sha256"), Policy(**e.get("policy", {})),
                        e.get("metrics", {}), e.get("source", ""))


def verify(mv: ModelVersion) -> None:
    """Fail fast if the model file on disk is not the one that was evaluated."""
    if mv.sha256:
        actual = sha256_of(mv.path / "model.onnx")
        if actual != mv.sha256:
            raise RuntimeError(f"model {mv.version}: sha256 mismatch ({actual[:12]} != {mv.sha256[:12]})")
