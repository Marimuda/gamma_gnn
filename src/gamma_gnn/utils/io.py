"""Result serialization utilities."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


def to_serializable(obj: Any) -> Any:
    """Recursively convert an object to JSON-serializable types.

    Handles numpy arrays/scalars, torch tensors, dataclasses, and nested
    structures (dicts, lists, tuples).
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy().tolist()
    if is_dataclass(obj) and not isinstance(obj, type):
        return to_serializable(asdict(obj))
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    return obj


def save_results(data: Any, path: str | Path) -> None:
    """Save results to a JSON file.

    Args:
        data: Any JSON-serializable or convertible data (dicts, dataclasses,
              numpy arrays, torch tensors).
        path: Output file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(to_serializable(data), f, indent=2)


def load_results(path: str | Path) -> Any:
    """Load results from a JSON file.

    Args:
        path: Input file path.

    Returns:
        Parsed JSON data.
    """
    with open(path) as f:
        return json.load(f)
