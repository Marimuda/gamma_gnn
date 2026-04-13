"""SAGPool and TopKPool wrappers that expose restriction/prolongation operators.

SAGPool (Lee et al., 2019) and TopKPool (Gao & Ji, 2019) are score-based
node selection methods. They select a subset of nodes based on learned
attention scores, discarding the rest.

Mapping to thesis notation:
    R: Sparse selection matrix. R[i, perm[i]] = score[i] for selected nodes.
        Applies selection + score weighting in one step.
    P: Sparse injection matrix. P[perm[i], i] = 1 for selected nodes.
        Injects coarse features back to their original fine positions.

Note: These methods work on sparse (edge_index) graphs, unlike DiffPool/MinCutPool.
The R, P matrices are constructed post-hoc for analysis, not used during the
actual forward pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn
from torch_geometric.nn import SAGPooling as PyGSAGPooling
from torch_geometric.nn import TopKPooling as PyGTopKPooling

from gamma_gnn.models.base import HierarchyLevel, graph_laplacian_from_edge_index


@dataclass
class SparsePoolOutput:
    """Output of a sparse pooling forward pass (SAGPool or TopK).

    Attributes:
        x: Pooled node features, shape (n_coarse, F).
        edge_index: Edges between selected nodes, shape (2, E').
        edge_attr: Edge attributes for surviving edges (or None).
        batch: Batch vector for pooled nodes, shape (n_coarse,).
        perm: Indices of selected nodes in the original graph, shape (n_coarse,).
        score: Attention/selection scores for selected nodes, shape (n_coarse,).
        hierarchy: HierarchyLevel for analysis (built from a single graph).
    """

    x: Tensor
    edge_index: Tensor
    edge_attr: Optional[Tensor]
    batch: Tensor
    perm: Tensor
    score: Tensor
    hierarchy: HierarchyLevel


class SAGPoolLayer(nn.Module):
    """SAGPool wrapper that additionally constructs HierarchyLevel.

    SAGPool uses a GNN to compute per-node scores, then selects the
    top-k nodes by score.

    Args:
        in_channels: Input feature dimension.
        ratio: Fraction of nodes to keep (0 < ratio < 1).
    """

    def __init__(self, in_channels: int, ratio: float = 0.5) -> None:
        """See class docstring for parameters."""
        super().__init__()
        self.pool = PyGSAGPooling(in_channels, ratio=ratio)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        batch: Optional[Tensor] = None,
    ) -> SparsePoolOutput:
        """Forward pass: select nodes and build hierarchy.

        Args:
            x: Node features, shape (N, F).
            edge_index: Graph edges, shape (2, E).
            edge_attr: Edge attributes, shape (E, D) or None.
            batch: Batch vector, shape (N,).

        Returns:
            SparsePoolOutput with pooled graph and analysis data.
        """
        n_fine = x.shape[0]

        x_pool, edge_index_pool, edge_attr_pool, batch_pool, perm, score = self.pool(
            x,
            edge_index,
            edge_attr=edge_attr,
            batch=batch,
        )

        hierarchy = _build_sparse_hierarchy(
            perm,
            score,
            n_fine,
            edge_index,
            edge_index_pool,
            batch,
        )

        return SparsePoolOutput(
            x=x_pool,
            edge_index=edge_index_pool,
            edge_attr=edge_attr_pool,
            batch=batch_pool,
            perm=perm,
            score=score,
            hierarchy=hierarchy,
        )


class TopKPoolLayer(nn.Module):
    """TopKPool wrapper that additionally constructs HierarchyLevel.

    TopKPool uses a learned linear projection to compute per-node scores,
    then selects the top-k nodes.

    Args:
        in_channels: Input feature dimension.
        ratio: Fraction of nodes to keep (0 < ratio < 1).
    """

    def __init__(self, in_channels: int, ratio: float = 0.5) -> None:
        """See class docstring for parameters."""
        super().__init__()
        self.pool = PyGTopKPooling(in_channels, ratio=ratio)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        batch: Optional[Tensor] = None,
    ) -> SparsePoolOutput:
        """Forward pass: select nodes and build hierarchy."""
        n_fine = x.shape[0]

        x_pool, edge_index_pool, edge_attr_pool, batch_pool, perm, score = self.pool(
            x,
            edge_index,
            edge_attr=edge_attr,
            batch=batch,
        )

        hierarchy = _build_sparse_hierarchy(
            perm,
            score,
            n_fine,
            edge_index,
            edge_index_pool,
            batch,
        )

        return SparsePoolOutput(
            x=x_pool,
            edge_index=edge_index_pool,
            edge_attr=edge_attr_pool,
            batch=batch_pool,
            perm=perm,
            score=score,
            hierarchy=hierarchy,
        )


def _build_sparse_hierarchy(
    perm: Tensor,
    score: Tensor,
    n_fine: int,
    edge_index_fine: Tensor,
    edge_index_coarse: Tensor,
    batch: Optional[Tensor],
) -> HierarchyLevel:
    """Build HierarchyLevel from sparse pooling (node selection) results.

    For score-based selection, the restriction R selects nodes and applies
    scores, while prolongation P injects back to original positions.

    We build R and P for the first graph in the batch only (for analysis).

    Args:
        perm: Selected node indices, shape (n_coarse,).
        score: Selection scores, shape (n_coarse,).
        n_fine: Total number of fine nodes (across all graphs in batch).
        edge_index_fine: Fine-level edges.
        edge_index_coarse: Coarse-level edges.
        batch: Batch vector for fine nodes.
    """
    device = perm.device

    # Restrict to first graph in batch for analysis
    if batch is not None:
        graph_0_mask = batch == 0
        n_fine_0 = int(graph_0_mask.sum().item())
        perm_0_mask = perm < n_fine_0
        perm_0 = perm[perm_0_mask]
        score_0 = score[perm_0_mask]
    else:
        n_fine_0 = n_fine
        perm_0 = perm
        score_0 = score

    n_coarse_0 = perm_0.shape[0]

    # R: (n_coarse, n_fine) — selects nodes with score weighting
    # R[i, perm_0[i]] = score_0[i]
    R = torch.zeros(n_coarse_0, n_fine_0, device=device)
    coarse_idx = torch.arange(n_coarse_0, device=device)
    R[coarse_idx, perm_0] = score_0.squeeze()

    # P: (n_fine, n_coarse) — injects coarse back to fine positions
    # P[perm_0[i], i] = 1
    P = torch.zeros(n_fine_0, n_coarse_0, device=device)
    P[perm_0, coarse_idx] = 1.0

    # Compute Laplacians for first graph
    if batch is not None:
        fine_edge_mask = (edge_index_fine[0] < n_fine_0) & (edge_index_fine[1] < n_fine_0)
        ei_fine_0 = edge_index_fine[:, fine_edge_mask]
    else:
        ei_fine_0 = edge_index_fine

    L_fine = graph_laplacian_from_edge_index(ei_fine_0, n_fine_0)

    # Coarse Laplacian from coarse edges (remapped to 0..n_coarse_0-1)
    if batch is not None:
        coarse_edge_mask = (edge_index_coarse[0] < n_coarse_0) & (edge_index_coarse[1] < n_coarse_0)
        ei_coarse_0 = edge_index_coarse[:, coarse_edge_mask]
    else:
        ei_coarse_0 = edge_index_coarse

    L_coarse = graph_laplacian_from_edge_index(ei_coarse_0, n_coarse_0)

    return HierarchyLevel(
        R=R.detach(),
        P=P.detach(),
        L_fine=L_fine.detach(),
        L_coarse=L_coarse.detach(),
        n_fine=n_fine_0,
        n_coarse=n_coarse_0,
    )
