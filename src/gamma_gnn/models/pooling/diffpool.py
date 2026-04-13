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

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import DenseSAGEConv, dense_diff_pool

from gamma_gnn.models.base import HierarchyLevel, graph_laplacian_from_edge_index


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
        x_pool, adj_pool, link_loss, ent_loss = dense_diff_pool(
            x, adj, s_logits, mask=mask
        )

        # Build HierarchyLevel from first graph in batch for analysis
        hierarchy = self._build_hierarchy(S[0], adj[0], adj_pool[0], mask)

        return DiffPoolOutput(
            x=x_pool,
            adj=adj_pool,
            link_loss=link_loss,
            ent_loss=ent_loss,
            S=S,
            hierarchy=hierarchy,
        )

    def _build_hierarchy(
        self,
        S: Tensor,
        adj_fine: Tensor,
        adj_coarse: Tensor,
        mask: Tensor | None,
    ) -> HierarchyLevel:
        """Construct HierarchyLevel from the soft assignment matrix.

        R = S^T (restriction), P = S (prolongation).
        L_fine and L_coarse are computed as combinatorial Laplacians.
        """
        # If mask is provided, restrict S to valid nodes
        if mask is not None:
            n_valid = int(mask[0].sum().item())
            S_valid = S[:n_valid]
            adj_fine_valid = adj_fine[:n_valid, :n_valid]
        else:
            S_valid = S
            adj_fine_valid = adj_fine

        n_fine = S_valid.shape[0]
        n_coarse = S_valid.shape[1]

        R = S_valid.T.detach()     # (n_coarse, n_fine)
        P = S_valid.detach()       # (n_fine, n_coarse)

        # Compute Laplacians
        D_fine = adj_fine_valid.sum(dim=1)
        L_fine = torch.diag(D_fine) - adj_fine_valid

        # Coarse adjacency (already S^T A S from DiffPool)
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


