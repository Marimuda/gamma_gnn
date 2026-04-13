"""Graph utility functions."""

from __future__ import annotations

import torch
from torch import Tensor


def reindex_edges(edge_index: Tensor, node_mask: Tensor) -> Tensor:
    """Reindex edges for a subgraph defined by a boolean node mask.

    Given a graph's edge_index and a mask selecting a subset of nodes,
    returns the edge_index for the induced subgraph with node indices
    remapped to 0..n_selected-1.

    Args:
        edge_index: Original edge indices, shape (2, E).
        node_mask: Boolean mask selecting nodes, shape (N,).

    Returns:
        Reindexed edge indices for the subgraph, shape (2, E').
    """
    node_indices = node_mask.nonzero(as_tuple=True)[0]
    edge_mask = node_mask[edge_index[0]] & node_mask[edge_index[1]]
    sub_edges = edge_index[:, edge_mask]

    mapping = torch.zeros(node_mask.shape[0], dtype=torch.long, device=edge_index.device)
    mapping[node_indices] = torch.arange(node_indices.shape[0], device=edge_index.device)
    return mapping[sub_edges]
