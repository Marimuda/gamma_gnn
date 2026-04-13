"""Graph utility functions."""

from __future__ import annotations

from typing import Optional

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


def graph_laplacian_from_edge_index(
    edge_index: Tensor,
    num_nodes: int,
    edge_weight: Optional[Tensor] = None,
    normalized: bool = False,
) -> Tensor:
    """Compute the graph Laplacian from a PyG edge_index.

    Args:
        edge_index: Graph connectivity in COO format, shape (2, num_edges).
        num_nodes: Number of nodes in the graph.
        edge_weight: Optional edge weights, shape (num_edges,).
            Defaults to all ones (unweighted graph).
        normalized: If True, compute the symmetric normalized Laplacian
            D^{-1/2} L D^{-1/2}. If False, compute the combinatorial
            Laplacian L = D - A.

    Returns:
        Dense Laplacian matrix, shape (num_nodes, num_nodes).
    """
    device = edge_index.device

    if edge_weight is None:
        edge_weight = torch.ones(edge_index.shape[1], device=device)

    A = torch.zeros(num_nodes, num_nodes, device=device)
    A[edge_index[0], edge_index[1]] = edge_weight

    D = A.sum(dim=1)

    if normalized:
        D_inv_sqrt = torch.zeros_like(D)
        mask = D > 0
        D_inv_sqrt[mask] = D[mask].pow(-0.5)
        D_inv_sqrt_mat = torch.diag(D_inv_sqrt)
        L = torch.eye(num_nodes, device=device) - D_inv_sqrt_mat @ A @ D_inv_sqrt_mat
    else:
        L = torch.diag(D) - A

    return L
