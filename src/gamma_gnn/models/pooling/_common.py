"""Shared utilities for dense pooling layers."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from gamma_gnn.models.base import HierarchyLevel


def build_dense_hierarchy(
    S: Tensor,
    adj_fine: Tensor,
    adj_coarse: Tensor,
    mask: Optional[Tensor],
) -> HierarchyLevel:
    """Construct HierarchyLevel from a soft assignment matrix.

    Shared by DiffPool, MinCutPool, and LocalityConstrainedPool.
    Extracts R = S^T, P = S, and computes combinatorial Laplacians
    from the fine and coarse adjacency matrices.

    Args:
        S: Soft assignment for a single graph, shape (N, n_coarse).
            Already after softmax.
        adj_fine: Fine-level adjacency for a single graph, shape (N, N).
        adj_coarse: Coarse-level adjacency, shape (n_coarse, n_coarse) or larger.
        mask: Node validity mask for the batch. If provided, mask[0] indicates
            valid nodes in the first graph.

    Returns:
        HierarchyLevel with R, P, L_fine, L_coarse extracted from the
        valid (unpadded) portion of the tensors.
    """
    if mask is not None:
        n_valid = int(mask[0].sum().item())
        S_valid = S[:n_valid]
        adj_fine_valid = adj_fine[:n_valid, :n_valid]
    else:
        S_valid = S
        adj_fine_valid = adj_fine

    n_fine = S_valid.shape[0]
    n_coarse = S_valid.shape[1]

    R = S_valid.T.detach()
    P = S_valid.detach()

    D_fine = adj_fine_valid.sum(dim=1)
    L_fine = torch.diag(D_fine) - adj_fine_valid

    adj_c = adj_coarse[:n_coarse, :n_coarse].detach()
    D_coarse = adj_c.sum(dim=1)
    L_coarse = torch.diag(D_coarse) - adj_c

    return HierarchyLevel(
        R=R,
        P=P,
        L_fine=L_fine.detach(),
        L_coarse=L_coarse.detach(),
        assignment=S_valid.detach(),
        n_fine=n_fine,
        n_coarse=n_coarse,
    )
