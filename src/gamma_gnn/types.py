"""Shared types, enums, and conversion utilities."""

from __future__ import annotations

from enum import Enum

import numpy as np
import scipy.sparse as sp
import torch
from torch import Tensor


class PoolingType(str, Enum):
    """Available pooling strategies."""

    DIFFPOOL = "diffpool"
    MINCUTPOOL = "mincutpool"
    SAGPOOL = "sagpool"
    TOPK = "topk"
    LOCALITY_CONSTRAINED = "locality_constrained"


class MPType(str, Enum):
    """Message-passing layer types."""

    GCN = "gcn"
    GAT = "gat"


class GammaMethod(str, Enum):
    """Gamma computation methods."""

    EIGENVALUE = "eigenvalue"
    INVERSE_ITERATION = "inverse_iteration"


# Dense pooling types (require batched dense tensors)
DENSE_POOLING_TYPES = frozenset({
    PoolingType.DIFFPOOL,
    PoolingType.MINCUTPOOL,
    PoolingType.LOCALITY_CONSTRAINED,
})


def to_numpy(x: Tensor | np.ndarray | sp.spmatrix) -> np.ndarray | sp.spmatrix:
    """Convert a tensor to numpy, preserving scipy sparse matrices."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return x


def to_dense_numpy(x: Tensor | np.ndarray | sp.spmatrix) -> np.ndarray:
    """Convert to dense numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    if sp.issparse(x):
        return x.toarray()
    return np.asarray(x)
