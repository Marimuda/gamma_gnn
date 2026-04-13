"""DiffPool wrapper that exposes restriction/prolongation operators.

DiffPool (Ying et al., 2018) learns a soft assignment matrix S of shape
(n_fine, n_coarse) mapping fine nodes to coarse clusters. This wrapper
captures S during the forward pass and constructs the R, P operators
needed for gamma-feasibility analysis.

Mapping to thesis notation:
    R = S^T  (restriction: coarse = S^T @ fine)
    P = S    (prolongation: fine = S @ coarse)

Note: DiffPool operates on dense batched tensors. Sparse-to-dense
conversion is handled externally (in the model, not here).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import DenseSAGEConv, dense_diff_pool

from gamma_gnn.models.base import HierarchyLevel
from gamma_gnn.models.pooling._common import build_dense_hierarchy


@dataclass
class DiffPoolOutput:
    """Output of a DiffPool forward pass.

    Attributes:
        x: Pooled node features, shape (B, n_coarse, F).
        adj: Coarsened adjacency, shape (B, n_coarse, n_coarse).
        link_loss: Link prediction loss (for training regularization).
        ent_loss: Entropy loss (for training regularization).
        S: Soft assignment matrix, shape (B, n_fine, n_coarse).
            This is S after softmax normalization.
        hierarchy: HierarchyLevel for analysis (from the first graph in the batch).
    """

    x: Tensor
    adj: Tensor
    link_loss: Tensor
    ent_loss: Tensor
    S: Tensor
    hierarchy: HierarchyLevel


class DiffPoolLayer(nn.Module):
    """Single DiffPool layer with a GNN that computes the assignment matrix.

    Wraps PyG's dense_diff_pool to additionally capture and return the
    soft assignment matrix S and construct HierarchyLevel for analysis.

    Args:
        in_channels: Input feature dimension.
        hidden_channels: Hidden dimension for the assignment GNN.
        n_clusters: Number of coarse clusters (output nodes).
    """

    def __init__(self, in_channels: int, hidden_channels: int, n_clusters: int) -> None:
        """See class docstring for parameters."""
        super().__init__()
        self.n_clusters = n_clusters

        # GNN layers to compute soft assignment logits
        self.assign_conv1 = DenseSAGEConv(in_channels, hidden_channels)
        self.assign_conv2 = DenseSAGEConv(hidden_channels, n_clusters)

    def forward(
        self,
        x: Tensor,
        adj: Tensor,
        mask: Tensor | None = None,
    ) -> DiffPoolOutput:
        """Forward pass: pool the graph and extract hierarchy.

        Args:
            x: Dense node features, shape (B, N, F).
            adj: Dense adjacency, shape (B, N, N).
            mask: Node mask, shape (B, N). True for valid nodes.

        Returns:
            DiffPoolOutput with pooled graph and analysis data.
        """
        # Compute soft assignment logits
        s_logits = F.relu(self.assign_conv1(x, adj, mask))
        s_logits = self.assign_conv2(s_logits, adj, mask)

        # Capture S after softmax (before dense_diff_pool consumes it)
        S = F.softmax(s_logits, dim=-1)

        # Apply DiffPool
        x_pool, adj_pool, link_loss, ent_loss = dense_diff_pool(x, adj, s_logits, mask=mask)

        hierarchy = build_dense_hierarchy(S[0], adj[0], adj_pool[0], mask)

        return DiffPoolOutput(
            x=x_pool,
            adj=adj_pool,
            link_loss=link_loss,
            ent_loss=ent_loss,
            S=S,
            hierarchy=hierarchy,
        )

