"""Tests for multi-source BFS in locality-constrained pooling.

Verifies the vectorized multi-source BFS produces correct shortest-path
distances, matching known results on small graphs.
"""

import torch
from gamma_gnn.models.pooling.locality_constrained import LocalityConstrainedPoolLayer


def _make_path_adj(n: int) -> torch.Tensor:
    """Path graph: 0-1-2-..-(n-1)."""
    adj = torch.zeros(n, n)
    for i in range(n - 1):
        adj[i, i + 1] = 1
        adj[i + 1, i] = 1
    return adj


def _make_cycle_adj(n: int) -> torch.Tensor:
    """Cycle graph: 0-1-2-..-(n-1)-0."""
    adj = _make_path_adj(n)
    adj[0, n - 1] = 1
    adj[n - 1, 0] = 1
    return adj


class TestMultiSourceBFS:
    """Test _bfs_distances (multi-source BFS)."""

    def _layer(self) -> LocalityConstrainedPoolLayer:
        """Create a layer just to access the BFS methods."""
        return LocalityConstrainedPoolLayer(4, 4, 2, radius=1)

    def test_single_source_path_graph(self):
        """BFS from node 0 on a 5-node path should give [0,1,2,3,4]."""
        layer = self._layer()
        adj = _make_path_adj(5)
        seeds = torch.tensor([0])
        dist = layer._bfs_distances(adj, seeds)

        expected = torch.tensor([[0], [1], [2], [3], [4]], dtype=torch.float32)
        assert torch.allclose(dist, expected)

    def test_multi_source_path_graph(self):
        """BFS from nodes 0 and 4 on a 5-node path."""
        layer = self._layer()
        adj = _make_path_adj(5)
        seeds = torch.tensor([0, 4])
        dist = layer._bfs_distances(adj, seeds)

        expected = torch.tensor(
            [[0, 4], [1, 3], [2, 2], [3, 1], [4, 0]],
            dtype=torch.float32,
        )
        assert torch.allclose(dist, expected)

    def test_cycle_graph_shortest_path(self):
        """On a 6-node cycle, distance from 0 to 3 should be 3 (not 3 via long path)."""
        layer = self._layer()
        adj = _make_cycle_adj(6)
        seeds = torch.tensor([0])
        dist = layer._bfs_distances(adj, seeds)

        # On a 6-cycle: 0→1=1, 0→2=2, 0→3=3, 0→4=2, 0→5=1
        expected = torch.tensor([[0], [1], [2], [3], [2], [1]], dtype=torch.float32)
        assert torch.allclose(dist, expected)

    def test_all_pairs_matches_multi_source(self):
        """all_pairs_bfs should be equivalent to bfs_distances with all nodes."""
        layer = self._layer()
        adj = _make_cycle_adj(6)

        all_pairs = layer._all_pairs_bfs(adj)
        multi = layer._bfs_distances(adj, torch.arange(6))

        # all_pairs is (n, n) where row i = distances from node i
        # multi is (n, n) where column j = distances from node j
        # So all_pairs should equal multi.T
        assert torch.allclose(all_pairs, multi.T)

    def test_disconnected_graph(self):
        """Unreachable nodes should have distance > n."""
        layer = self._layer()
        adj = torch.zeros(4, 4)
        adj[0, 1] = 1
        adj[1, 0] = 1
        # Nodes 2,3 are disconnected from 0,1

        seeds = torch.tensor([0])
        dist = layer._bfs_distances(adj, seeds)

        assert dist[0, 0] == 0
        assert dist[1, 0] == 1
        assert dist[2, 0] > 4  # unreachable
        assert dist[3, 0] > 4  # unreachable


class TestLocalityMaskFromBFS:
    """Test that the locality mask correctly uses BFS distances."""

    def test_radius_1_on_path(self):
        """With radius=1, each node should only reach its immediate neighbors' clusters."""
        layer = LocalityConstrainedPoolLayer(4, 4, n_clusters=2, radius=1)
        # 5-node path, batch of 1
        adj = _make_path_adj(5).unsqueeze(0)  # (1, 5, 5)
        x = torch.randn(1, 5, 4)

        out = layer(x, adj)
        # Mask sparsity should be > 0 (not all nodes can reach all clusters)
        assert out.mask_sparsity > 0

    def test_large_radius_allows_all(self):
        """With radius >= diameter, every node should reach every cluster."""
        layer = LocalityConstrainedPoolLayer(4, 4, n_clusters=2, radius=10)
        adj = _make_path_adj(5).unsqueeze(0)
        x = torch.randn(1, 5, 4)

        out = layer(x, adj)
        # Very large radius should allow all assignments
        assert out.mask_sparsity < 0.1
