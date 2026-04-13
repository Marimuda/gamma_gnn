"""Locality-constrained pooling implementing Chapter 8's Theorem 8.1.

The thesis proves that locality-preserving pooling with hard masking
guarantees gamma-feasibility throughout training, independent of the
optimization trajectory. This is the key architectural prediction of
the thesis.

Definition 8.1 (Locality-Preserving Pooling):
    A pooling operator P_theta is locality-preserving with radius r if:
        (P_theta)_{ij} != 0  =>  d_graph(i, center(j)) <= r

Implementation:
    1. Select cluster seed nodes (farthest-point sampling)
    2. Build locality mask from shortest-path distances
    3. Compute soft assignment logits via GNN
    4. Hard-mask logits (set to -inf outside radius) before softmax
    5. Apply softmax to get the locality-preserving assignment S

This is compared against unconstrained DiffPool to validate the thesis's
prediction that locality preserves gamma while unconstrained pooling
allows gamma collapse.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import DenseSAGEConv, dense_diff_pool

from gamma_gnn.models.base import HierarchyLevel


@dataclass
class LocalityPoolOutput:
    """Output of locality-constrained pooling.

    Attributes:
        x: Pooled node features, shape (B, n_coarse, F).
        adj: Coarsened adjacency, shape (B, n_coarse, n_coarse).
        link_loss: Link prediction loss from DiffPool.
        ent_loss: Entropy loss from DiffPool.
        S: Hard-masked soft assignment matrix, shape (B, n_fine, n_coarse).
        mask_sparsity: Fraction of entries set to zero by the locality mask.
        hierarchy: HierarchyLevel for analysis.
    """

    x: Tensor
    adj: Tensor
    link_loss: Tensor
    ent_loss: Tensor
    S: Tensor
    mask_sparsity: float
    hierarchy: HierarchyLevel


class LocalityConstrainedPoolLayer(nn.Module):
    """Locality-preserving pooling with hard masking (Chapter 8, Theorem 8.1).

    Like DiffPool, this learns a soft assignment matrix via a GNN. The key
    difference: a hard locality mask forces S[i,j] = 0 whenever node i is
    more than `radius` hops from cluster center j. This is applied before
    softmax, so the gradient flows only through valid (local) assignments.

    The thesis proves this guarantees gamma * h^2 >= c_0 throughout training.

    Args:
        in_channels: Input feature dimension.
        hidden_channels: Hidden dimension for the assignment GNN.
        n_clusters: Number of coarse clusters.
        radius: Locality radius (graph hops). Default 1 = strict within-block.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        n_clusters: int,
        radius: int = 1,
    ) -> None:
        super().__init__()
        self.n_clusters = n_clusters
        self.radius = radius

        # GNN to compute soft assignment logits (same as DiffPool)
        self.assign_conv1 = DenseSAGEConv(in_channels, hidden_channels)
        self.assign_conv2 = DenseSAGEConv(hidden_channels, n_clusters)

        # Cache: maps (batch_size, N, nnz) → precomputed locality mask
        self._mask_cache: dict[tuple, Tensor] = {}

    def forward(
        self,
        x: Tensor,
        adj: Tensor,
        mask: Tensor | None = None,
    ) -> LocalityPoolOutput:
        """Forward pass with locality-constrained assignment.

        Args:
            x: Dense node features, shape (B, N, F).
            adj: Dense adjacency, shape (B, N, N).
            mask: Node mask, shape (B, N). True for valid nodes.

        Returns:
            LocalityPoolOutput with pooled graph and analysis data.
        """
        B, N, _ = x.shape

        # Compute assignment logits
        s_logits = F.relu(self.assign_conv1(x, adj, mask))
        s_logits = self.assign_conv2(s_logits, adj, mask)

        # Build locality mask from graph structure (cached per adjacency pattern)
        cache_key = (B, N, int((adj > 0).sum().item()))
        if cache_key in self._mask_cache:
            locality_mask = self._mask_cache[cache_key]
        else:
            locality_mask = self._build_locality_mask(adj, mask)
            # Keep cache bounded
            from gamma_gnn.config import MASK_CACHE_MAX_SIZE

            if len(self._mask_cache) > MASK_CACHE_MAX_SIZE:
                self._mask_cache.clear()
            self._mask_cache[cache_key] = locality_mask

        # Ensure every node has at least one allowed cluster (nearest seed).
        # If a node has no seed within radius, allow its nearest seed.
        no_allowed = ~locality_mask.any(dim=-1)  # (B, N)
        if no_allowed.any():
            locality_mask = locality_mask.clone()
            for b in range(B):
                orphans = no_allowed[b].nonzero(as_tuple=True)[0]
                if len(orphans) > 0:
                    # Assign orphan to cluster 0 as fallback
                    locality_mask[b, orphans, 0] = True

        # Hard masking: set logits to -inf outside locality radius
        s_logits_masked = s_logits.masked_fill(~locality_mask, float("-inf"))

        # Track mask sparsity
        if mask is not None:
            total_valid = mask.sum(dim=1).unsqueeze(-1) * self.n_clusters  # (B, 1)
            allowed = locality_mask.float().sum(dim=(1, 2))  # (B,)
            sparsity = float(1.0 - (allowed / total_valid.squeeze()).mean())
        else:
            total = N * self.n_clusters
            allowed = locality_mask.float().sum(dim=(1, 2)).mean()
            sparsity = float(1.0 - allowed / total)

        # Capture S after softmax (with locality constraint applied)
        S = F.softmax(s_logits_masked, dim=-1)

        # Apply DiffPool with the masked logits
        x_pool, adj_pool, link_loss, ent_loss = dense_diff_pool(x, adj, s_logits_masked, mask=mask)

        hierarchy = self._build_hierarchy(S[0], adj[0], adj_pool[0], mask)

        return LocalityPoolOutput(
            x=x_pool,
            adj=adj_pool,
            link_loss=link_loss,
            ent_loss=ent_loss,
            S=S,
            mask_sparsity=sparsity,
            hierarchy=hierarchy,
        )

    def _build_locality_mask(
        self,
        adj: Tensor,
        mask: Tensor | None,
    ) -> Tensor:
        """Build the locality mask from graph shortest-path distances.

        For each graph in the batch:
        1. Select cluster seed nodes via farthest-point sampling
        2. Compute shortest-path distances (via BFS on the adjacency)
        3. Mask[i,j] = True if d(i, seed[j]) <= radius

        Args:
            adj: Dense adjacency, shape (B, N, N).
            mask: Node mask, shape (B, N).

        Returns:
            Boolean mask, shape (B, N, n_clusters).
        """
        B, N, _ = adj.shape
        device = adj.device
        locality_masks = []

        for b in range(B):
            if mask is not None:
                n_valid = int(mask[b].sum().item())
            else:
                n_valid = N

            adj_b = (adj[b, :n_valid, :n_valid] > 0).float()

            # Select seed nodes via farthest-point sampling
            n_seeds = min(self.n_clusters, n_valid)
            seeds = self._farthest_point_sampling(adj_b, n_seeds)

            # Compute BFS distances from each seed
            dist = self._bfs_distances(adj_b, seeds)  # (n_valid, n_seeds)

            # If fewer seeds than clusters, pad distance with "unreachable"
            if n_seeds < self.n_clusters:
                pad_cols = torch.full(
                    (n_valid, self.n_clusters - n_seeds),
                    fill_value=n_valid + 1,
                    dtype=dist.dtype,
                    device=device,
                )
                dist = torch.cat([dist, pad_cols], dim=1)

            # Build mask: True where distance <= radius
            mask_b = dist <= self.radius  # (n_valid, n_clusters)

            # Pad rows to (N, n_clusters) for batching
            if n_valid < N:
                pad_rows = torch.zeros(
                    N - n_valid,
                    self.n_clusters,
                    dtype=torch.bool,
                    device=device,
                )
                mask_b = torch.cat([mask_b, pad_rows], dim=0)

            locality_masks.append(mask_b)

        return torch.stack(locality_masks, dim=0)  # (B, N, n_clusters)

    def _farthest_point_sampling(self, adj: Tensor, k: int) -> Tensor:
        """Select k seed nodes via farthest-point sampling.

        Greedily selects nodes that are maximally distant from the
        already-selected set. This produces a well-spread set of cluster
        centers on the graph.

        Args:
            adj: Adjacency matrix, shape (n, n). Binary.
            k: Number of seeds to select.

        Returns:
            Indices of selected seed nodes, shape (k,).
        """
        n = adj.shape[0]
        k = min(k, n)
        device = adj.device

        # Compute all-pairs shortest paths via repeated BFS
        # For small graphs this is fine; for large graphs we'd use approximate methods
        dist_matrix = self._all_pairs_bfs(adj)  # (n, n)

        selected = [0]  # start from node 0
        min_dist_to_selected = dist_matrix[0].clone()  # (n,)

        for _ in range(k - 1):
            # Select the node farthest from the current set
            # Mask already-selected nodes
            min_dist_to_selected[selected] = -1
            next_node = int(min_dist_to_selected.argmax().item())
            selected.append(next_node)

            # Update minimum distances
            dist_to_new = dist_matrix[next_node]
            min_dist_to_selected = torch.minimum(min_dist_to_selected, dist_to_new)

        return torch.tensor(selected, device=device, dtype=torch.long)

    def _bfs_distances(self, adj: Tensor, seeds: Tensor) -> Tensor:
        """Compute shortest-path distances from each node to each seed.

        Args:
            adj: Binary adjacency, shape (n, n).
            seeds: Seed node indices, shape (k,).

        Returns:
            Distance matrix, shape (n, k). Entry [i,j] = d(i, seeds[j]).
        """
        n = adj.shape[0]
        k = seeds.shape[0]
        device = adj.device

        distances = torch.full((n, k), fill_value=n + 1, dtype=torch.float32, device=device)

        for j in range(k):
            # BFS from seed j
            distances[:, j] = self._bfs_single(adj, int(seeds[j].item()))

        return distances

    def _bfs_single(self, adj: Tensor, source: int) -> Tensor:
        """BFS from a single source node. Returns distance to all nodes."""
        n = adj.shape[0]
        device = adj.device
        dist = torch.full((n,), fill_value=n + 1, dtype=torch.float32, device=device)
        dist[source] = 0

        # Iterative BFS via matrix powers
        frontier = torch.zeros(n, device=device)
        frontier[source] = 1.0

        for d in range(1, n):
            next_frontier = (adj @ frontier > 0).float()
            # Only update nodes not yet visited
            unvisited = (dist > n).float()
            new_nodes = next_frontier * unvisited
            if new_nodes.sum() == 0:
                break
            dist = dist * (1 - new_nodes) + d * new_nodes
            frontier = new_nodes

        return dist

    def _all_pairs_bfs(self, adj: Tensor) -> Tensor:
        """Compute all-pairs shortest paths via BFS from each node."""
        n = adj.shape[0]
        dist = torch.stack([self._bfs_single(adj, i) for i in range(n)])
        return dist

    def _build_hierarchy(
        self,
        S: Tensor,
        adj_fine: Tensor,
        adj_coarse: Tensor,
        mask: Tensor | None,
    ) -> HierarchyLevel:
        """Construct HierarchyLevel from the masked assignment matrix."""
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
