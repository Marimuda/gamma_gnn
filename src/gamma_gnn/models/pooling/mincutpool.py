"""MinCutPool wrapper that exposes restriction/prolongation operators.

MinCutPool (Bianchi et al., 2020) learns a soft assignment matrix S that
minimizes the normalized cut objective. Like DiffPool, it operates on
dense batched graphs.

Mapping to thesis notation:
    R = S^T  (restriction)
    P = S    (prolongation)

The key difference from DiffPool is the loss function (normalized mincut +
orthogonality) and the adjacency normalization in the output.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import DenseSAGEConv, dense_mincut_pool

from gamma_gnn.models.base import HierarchyLevel


@dataclass
class MinCutPoolOutput:
    """Output of a MinCutPool forward pass.

    Attributes:
        x: Pooled node features, shape (B, n_coarse, F).
        adj: Coarsened adjacency, shape (B, n_coarse, n_coarse).
        mincut_loss: Normalized MinCut loss.
        ortho_loss: Orthogonality regularization loss.
        S: Soft assignment matrix after softmax, shape (B, n_fine, n_coarse).
        hierarchy: HierarchyLevel for analysis.
    """

    x: Tensor
    adj: Tensor
    mincut_loss: Tensor
    ortho_loss: Tensor
    S: Tensor
    hierarchy: HierarchyLevel


class MinCutPoolLayer(nn.Module):
    """Single MinCutPool layer with a learned assignment network.

    Args:
        in_channels: Input feature dimension.
        hidden_channels: Hidden dimension for the assignment network.
        n_clusters: Number of coarse clusters.
    """

    def __init__(self, in_channels: int, hidden_channels: int, n_clusters: int) -> None:
        super().__init__()
        self.n_clusters = n_clusters

        # MLP to compute assignment logits (MinCutPool typically uses MLP, not GNN)
        self.assign_net = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, n_clusters),
        )

    def forward(
        self,
        x: Tensor,
        adj: Tensor,
        mask: Tensor | None = None,
    ) -> MinCutPoolOutput:
        """Forward pass: pool and extract hierarchy.

        Args:
            x: Dense node features, shape (B, N, F).
            adj: Dense adjacency, shape (B, N, N).
            mask: Node mask, shape (B, N).

        Returns:
            MinCutPoolOutput with pooled graph and analysis data.
        """
        # Compute assignment logits
        s_logits = self.assign_net(x)

        # Capture S after softmax
        S = F.softmax(s_logits, dim=-1)

        # Apply MinCutPool
        x_pool, adj_pool, mincut_loss, ortho_loss = dense_mincut_pool(
            x, adj, s_logits, mask=mask
        )

        hierarchy = self._build_hierarchy(S[0], adj[0], adj_pool[0], mask)

        return MinCutPoolOutput(
            x=x_pool,
            adj=adj_pool,
            mincut_loss=mincut_loss,
            ortho_loss=ortho_loss,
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
        """Construct HierarchyLevel from the soft assignment matrix."""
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
