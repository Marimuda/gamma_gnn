"""Hierarchical GNN for graph classification with analyzable pooling.

Implements the standard architecture: repeated blocks of
[message-passing → pooling → readout], with a final classifier.
Supports configurable message-passing (GCN or GAT for sparse pooling,
DenseSAGEConv for dense pooling) and pooling
(DiffPool, MinCutPool, SAGPool, TopKPool, LocalityConstrained).

The key feature is extract_hierarchy(), which captures the R, P operators
at each pooling level for gamma-feasibility analysis.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import (
    DenseSAGEConv,
    GATConv,
    GCNConv,
    global_mean_pool,
)
from torch_geometric.utils import to_dense_adj, to_dense_batch

from gamma_gnn.models.base import AnalyzableGNN, HierarchyLevel
from gamma_gnn.models.pooling.diffpool import DiffPoolLayer
from gamma_gnn.models.pooling.locality_constrained import LocalityConstrainedPoolLayer
from gamma_gnn.models.pooling.mincutpool import MinCutPoolLayer
from gamma_gnn.models.pooling.sagpool import SAGPoolLayer, TopKPoolLayer


class HierarchicalGNN(AnalyzableGNN):
    """Graph classification model with hierarchical pooling.

    Architecture per level:
        1. num_mp_layers message-passing layers
        2. One pooling layer

    After all levels: final MP → global mean pool → MLP classifier.

    For dense pooling (DiffPool, MinCutPool, LocalityConstrained), the MP
    layers are DenseSAGEConv operating on batched dense tensors.
    For sparse pooling (SAGPool, TopK), the MP layers are GCNConv/GATConv
    operating on edge_index.

    Args:
        in_channels: Number of input node features.
        hidden_channels: Hidden dimension throughout the network.
        out_channels: Number of output classes.
        num_mp_layers: Message-passing layers per pooling level.
        num_pool_levels: Number of pooling operations.
        pooling_type: One of "diffpool", "mincutpool", "sagpool", "topk",
            "locality_constrained".
        pooling_ratio: Fraction of nodes to keep per pooling step.
        mp_type: Message-passing type: "gcn" or "gat" (sparse only).
        num_heads: Number of attention heads (for GAT only).
        dropout: Dropout rate.
        max_nodes: Maximum number of nodes per graph. For dense pooling this
            determines the padded tensor size and cluster counts. Should be
            set from the dataset (e.g., max graph size).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_mp_layers: int = 3,
        num_pool_levels: int = 2,
        pooling_type: str = "sagpool",
        pooling_ratio: float = 0.5,
        mp_type: str = "gcn",
        num_heads: int = 4,
        dropout: float = 0.0,
        max_nodes: int = 150,
    ) -> None:
        super().__init__()
        self.pooling_type = pooling_type
        self.num_pool_levels = num_pool_levels
        self.dropout = dropout
        self.max_nodes = max_nodes
        self._is_dense_pooling = pooling_type in (
            "diffpool", "mincutpool", "locality_constrained",
        )

        # Initial embedding
        self.input_proj = nn.Linear(in_channels, hidden_channels)

        # Build levels: each has MP layers + pooling
        self.mp_blocks = nn.ModuleList()
        self.pool_layers = nn.ModuleList()

        current_nodes = max_nodes
        for level in range(num_pool_levels):
            # Message-passing block
            mp_layers = nn.ModuleList()
            for _ in range(num_mp_layers):
                if self._is_dense_pooling:
                    mp_layers.append(DenseSAGEConv(hidden_channels, hidden_channels))
                elif mp_type == "gcn":
                    mp_layers.append(GCNConv(hidden_channels, hidden_channels))
                elif mp_type == "gat":
                    if hidden_channels % num_heads != 0:
                        raise ValueError(
                            f"hidden_channels ({hidden_channels}) must be divisible "
                            f"by num_heads ({num_heads}) for GAT"
                        )
                    mp_layers.append(
                        GATConv(
                            hidden_channels,
                            hidden_channels // num_heads,
                            heads=num_heads,
                            concat=True,
                        )
                    )
                else:
                    raise ValueError(f"Unknown mp_type: {mp_type!r}")
            self.mp_blocks.append(mp_layers)

            # Pooling layer
            n_clusters = max(int(current_nodes * pooling_ratio), 1)
            if pooling_type == "diffpool":
                self.pool_layers.append(
                    DiffPoolLayer(hidden_channels, hidden_channels, n_clusters)
                )
            elif pooling_type == "mincutpool":
                self.pool_layers.append(
                    MinCutPoolLayer(hidden_channels, hidden_channels, n_clusters)
                )
            elif pooling_type == "sagpool":
                self.pool_layers.append(
                    SAGPoolLayer(hidden_channels, ratio=pooling_ratio)
                )
            elif pooling_type == "topk":
                self.pool_layers.append(
                    TopKPoolLayer(hidden_channels, ratio=pooling_ratio)
                )
            elif pooling_type == "locality_constrained":
                self.pool_layers.append(
                    LocalityConstrainedPoolLayer(
                        hidden_channels, hidden_channels, n_clusters, radius=1,
                    )
                )
            else:
                raise ValueError(f"Unknown pooling_type: {pooling_type!r}")

            current_nodes = n_clusters

        # Final message-passing after last pooling
        self.final_mp = nn.ModuleList()
        for _ in range(num_mp_layers):
            if self._is_dense_pooling:
                self.final_mp.append(DenseSAGEConv(hidden_channels, hidden_channels))
            elif mp_type == "gcn":
                self.final_mp.append(GCNConv(hidden_channels, hidden_channels))
            elif mp_type == "gat":
                self.final_mp.append(
                    GATConv(
                        hidden_channels,
                        hidden_channels // num_heads,
                        heads=num_heads,
                        concat=True,
                    )
                )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, out_channels),
        )

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Optional[Tensor] = None,
    ) -> Tensor:
        """Standard forward pass for training."""
        if batch is None:
            batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)

        x = F.relu(self.input_proj(x))

        if self._is_dense_pooling:
            return self._forward_dense(x, edge_index, batch)
        else:
            return self._forward_sparse(x, edge_index, batch)

    def extract_hierarchy(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Optional[Tensor] = None,
    ) -> tuple[Tensor, list[HierarchyLevel]]:
        """Forward pass that captures pooling hierarchy for analysis."""
        if batch is None:
            batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)

        x = F.relu(self.input_proj(x))

        if self._is_dense_pooling:
            return self._extract_dense(x, edge_index, batch)
        else:
            return self._extract_sparse(x, edge_index, batch)

    def get_message_passing_layers(self) -> list[nn.Module]:
        """Return all message-passing layers for Jacobian analysis."""
        layers = []
        for block in self.mp_blocks:
            layers.extend(block)
        layers.extend(self.final_mp)
        return layers

    # ── Dense pooling path (DiffPool, MinCutPool, LocalityConstrained) ──

    def _forward_dense(self, x: Tensor, edge_index: Tensor, batch: Tensor) -> Tensor:
        x_dense, mask = to_dense_batch(x, batch, max_num_nodes=self.max_nodes)
        adj = to_dense_adj(edge_index, batch, max_num_nodes=self.max_nodes)

        pool_losses = []
        for mp_block, pool_layer in zip(self.mp_blocks, self.pool_layers):
            x_dense = self._apply_dense_mp(x_dense, adj, mask, mp_block)
            pool_out = pool_layer(x_dense, adj, mask)
            x_dense = pool_out.x
            adj = pool_out.adj
            mask = None  # after first pool, all slots are valid
            pool_losses.append(self._extract_pool_loss(pool_out))

        # Final MP on the coarsened graph
        x_dense = self._apply_dense_mp(x_dense, adj, None, self.final_mp)

        # Global pool: mean over nodes
        out = x_dense.mean(dim=1)  # (B, F)
        logits = self.classifier(out)

        self._pool_losses = pool_losses
        return logits

    def _extract_dense(
        self, x: Tensor, edge_index: Tensor, batch: Tensor
    ) -> tuple[Tensor, list[HierarchyLevel]]:
        x_dense, mask = to_dense_batch(x, batch, max_num_nodes=self.max_nodes)
        adj = to_dense_adj(edge_index, batch, max_num_nodes=self.max_nodes)

        levels = []
        pool_losses = []
        for mp_block, pool_layer in zip(self.mp_blocks, self.pool_layers):
            x_dense = self._apply_dense_mp(x_dense, adj, mask, mp_block)
            pool_out = pool_layer(x_dense, adj, mask)
            levels.append(pool_out.hierarchy)
            x_dense = pool_out.x
            adj = pool_out.adj
            mask = None
            pool_losses.append(self._extract_pool_loss(pool_out))

        x_dense = self._apply_dense_mp(x_dense, adj, None, self.final_mp)

        out = x_dense.mean(dim=1)
        logits = self.classifier(out)
        self._pool_losses = pool_losses
        return logits, levels

    def _apply_dense_mp(
        self,
        x: Tensor,
        adj: Tensor,
        mask: Optional[Tensor],
        mp_block: nn.ModuleList,
    ) -> Tensor:
        """Apply DenseSAGEConv message-passing layers."""
        for layer in mp_block:
            x = F.relu(layer(x, adj, mask))
            if self.dropout > 0:
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    # ── Sparse pooling path (SAGPool, TopK) ──

    def _forward_sparse(self, x: Tensor, edge_index: Tensor, batch: Tensor) -> Tensor:
        pool_losses = []
        for mp_block, pool_layer in zip(self.mp_blocks, self.pool_layers):
            x, edge_index = self._apply_sparse_mp(x, edge_index, mp_block)
            pool_out = pool_layer(x, edge_index, batch=batch)
            x = pool_out.x
            edge_index = pool_out.edge_index
            batch = pool_out.batch

        x, edge_index = self._apply_sparse_mp(x, edge_index, self.final_mp)
        out = global_mean_pool(x, batch)
        logits = self.classifier(out)
        self._pool_losses = pool_losses
        return logits

    def _extract_sparse(
        self, x: Tensor, edge_index: Tensor, batch: Tensor
    ) -> tuple[Tensor, list[HierarchyLevel]]:
        levels = []
        for mp_block, pool_layer in zip(self.mp_blocks, self.pool_layers):
            x, edge_index = self._apply_sparse_mp(x, edge_index, mp_block)
            pool_out = pool_layer(x, edge_index, batch=batch)
            levels.append(pool_out.hierarchy)
            x = pool_out.x
            edge_index = pool_out.edge_index
            batch = pool_out.batch

        x, edge_index = self._apply_sparse_mp(x, edge_index, self.final_mp)
        out = global_mean_pool(x, batch)
        logits = self.classifier(out)
        return logits, levels

    def _apply_sparse_mp(
        self,
        x: Tensor,
        edge_index: Tensor,
        mp_block: nn.ModuleList,
    ) -> tuple[Tensor, Tensor]:
        """Apply GCNConv/GATConv message-passing layers."""
        for layer in mp_block:
            x = F.relu(layer(x, edge_index))
            if self.dropout > 0:
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x, edge_index

    @staticmethod
    def _extract_pool_loss(pool_out) -> Tensor:
        """Extract regularization loss from pooling output."""
        if hasattr(pool_out, "link_loss"):
            return pool_out.link_loss + pool_out.ent_loss
        if hasattr(pool_out, "mincut_loss"):
            return pool_out.mincut_loss + pool_out.ortho_loss
        return torch.tensor(0.0)

    def get_pool_losses(self) -> list[Tensor]:
        """Return pooling regularization losses from the last forward pass."""
        return getattr(self, "_pool_losses", [])
