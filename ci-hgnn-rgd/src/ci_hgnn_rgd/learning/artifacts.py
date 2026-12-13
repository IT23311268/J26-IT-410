"""Safe model/optimizer serialization and versioned research artifacts."""

import importlib.metadata
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from ..data.manifests import atomic_json
from ..data.provenance import file_sha256


def new_run(root, prefix="run"):
    identifier = prefix + "-" + datetime.now(UTC).isoformat().replace(":", "-") + "-" + uuid4().hex[:8]
    root.mkdir(parents=True, exist_ok=True)
    pending = root / (".pending-" + identifier)
    pending.mkdir()
    return identifier, pending, root / identifier


def save_tensors(path, tensors):
    from safetensors.torch import save_file

    temporary = path.with_name(path.name + ".tmp")
    save_file({k: t.detach().cpu().contiguous().clone() for k, t in tensors.items()}, str(temporary))
    os.replace(temporary, path)


def save_state(path, state):
    """Preserve integer optimizer keys/tuples without executable deserialization."""
    import torch

    tensors = {}

    def encode(value):
        if isinstance(value, torch.Tensor):
            key = f"tensor_{len(tensors)}"
            tensors[key] = value
            return {"tensor": key}
        if isinstance(value, dict):
            return {"dict": [[encode(k), encode(v)] for k, v in value.items()]}
        if isinstance(value, tuple | list):
            return {"tuple" if isinstance(value, tuple) else "list": [encode(v) for v in value]}
        if value is None or isinstance(value, bool | int | float | str):
            return {"value": value}
        raise TypeError(f"unsupported safe state type {type(value).__name__}")

    encoded = encode(state)
    save_tensors(path.with_suffix(".safetensors"), tensors)
    atomic_json(path.with_suffix(".json"), encoded)


def load_state(path):
    from safetensors.torch import load_file

    tensors = load_file(str(path.with_suffix(".safetensors")))

    def decode(value):
        if "tensor" in value:
            return tensors[value["tensor"]]
        if "dict" in value:
            return {decode(k): decode(v) for k, v in value["dict"]}
        if "tuple" in value:
            return tuple(decode(v) for v in value["tuple"])
        if "list" in value:
            return [decode(v) for v in value["list"]]
        return value["value"]

    return decode(json.loads(path.with_suffix(".json").read_text(encoding="utf-8")))


def file_checksums(path):
    return {p.relative_to(path).as_posix(): file_sha256(p) for p in sorted(path.rglob("*"))
            if p.is_file() and p.name not in {"run_manifest.json", "failure.json"}}


def verify_run(path):
    path = Path(path)
    manifest = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETE" or path.name.startswith(".pending-"):
        raise ValueError("a published complete Stage 07 run is required")
    if manifest.get("stage") != 7:
        raise ValueError("unsupported training run stage")
    for name, expected in manifest["artifact_checksums"].items():
        artifact = (path / name).resolve()
        if not artifact.is_relative_to(path.resolve()) or file_sha256(artifact) != expected:
            raise ValueError("Stage 07 artifact checksum mismatch")
    return manifest


def environment():
    import torch

    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True))
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    report = {"python": platform.python_version(), "platform": platform.platform(),
              "git_revision": revision, "working_tree_dirty": dirty,
              "cuda_available": torch.cuda.is_available(),
              "versions": {n: importlib.metadata.version(n) for n in (
                  "torch", "torch-geometric", "numpy", "scikit-learn", "safetensors")},
              "reproducibility": "seeded within recorded software; not bitwise across hardware"}
    try:
        import psutil
        report["memory"] = psutil.virtual_memory()._asdict()
        report["cpu_count"] = psutil.cpu_count()
    except ImportError:
        report["memory"] = None
    return report
