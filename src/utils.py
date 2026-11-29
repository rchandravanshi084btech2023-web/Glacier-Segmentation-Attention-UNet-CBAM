"""Shared configuration, seeding, and directory utilities."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load YAML project configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_project_dirs(root: str | Path) -> Dict[str, Path]:
    """Ensure the standardized project folder hierarchy exists and return Path mapping."""
    root = Path(root)
    rel_dirs = {
        "root": "",
        "notebooks": "notebooks",
        "data": "data",
        "raw_s2": "data/raw/sentinel2",
        "raw_landsat": "data/raw/landsat",
        "raw_rgi": "data/raw/rgi",
        "proc_train": "data/processed/train",
        "proc_val": "data/processed/validation",
        "proc_test": "data/processed/test",
        "proc_landsat": "data/processed/landsat_paired",
        "metadata": "data/metadata",
        "models": "models",
        "checkpoints": "checkpoints",
        "metrics": "results/metrics",
        "predictions": "results/predictions",
        "figures": "results/figures",
        "stats": "results/statistical_analysis",
        "logs": "logs",
        "documentation": "documentation",
    }
    paths: Dict[str, Path] = {}
    for key, rel in rel_dirs.items():
        p = root / rel if rel else root
        p.mkdir(parents=True, exist_ok=True)
        paths[key] = p
    return paths


def save_json(obj: Any, path: str | Path) -> None:
    """Serialize object to formatted JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str | Path) -> Any:
    """Load JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_dir_size_mb(path: str | Path) -> float:
    """Return recursive directory size in megabytes."""
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
    return total / (1024.0 * 1024.0)
