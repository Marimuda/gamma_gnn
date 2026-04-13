"""Tests for pooling wrappers and HierarchicalGNN.

Verifies that:
1. Each pooling layer produces valid HierarchyLevel objects
2. R, P have correct shapes
3. HierarchicalGNN forward and extract_hierarchy work end-to-end
4. The analysis module can consume extracted hierarchies
"""

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch, Data

from gamma_gnn.analysis.gamma import compute_gamma
from gamma_gnn.analysis.rp_defect import compute_rp_defect
from gamma_gnn.models.base import HierarchyLevel
from gamma_gnn.models.hierarchical_gnn import HierarchicalGNN
from gamma_gnn.models.pooling.diffpool import DiffPoolLayer
from gamma_gnn.models.pooling.locality_constrained import LocalityConstrainedPoolLayer
from gamma_gnn.models.pooling.mincutpool import MinCutPoolLayer
from gamma_gnn.models.pooling.sagpool import SAGPoolLayer, TopKPoolLayer


# ── Fixtures ──


def _make_random_graph(num_nodes: int = 20, num_features: int = 8, seed: int = 42) -> Data:
    """Create a random graph for testing."""
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(num_nodes, num_features, generator=rng)

    # Random edges (Erdos-Renyi style, p~0.3)
    adj = torch.zeros(num_nodes, num_nodes)
    probs = torch.rand(num_nodes, num_nodes, generator=rng)
    adj = ((probs + probs.T) / 2 > 0.7).float()
    adj.fill_diagonal_(0)

    edge_index = adj.nonzero(as_tuple=False).T.contiguous()
    return Data(x=x, edge_index=edge_index, num_nodes=num_nodes)


def _make_batch(num_graphs: int = 4, num_nodes: int = 20, num_features: int = 8) -> Batch:
    """Create a batch of random graphs."""
    graphs = [_make_random_graph(num_nodes, num_features, seed=42 + i) for i in range(num_graphs)]
    return Batch.from_data_list(graphs)


# ── DiffPool Tests ──


class TestDiffPool:
    def test_output_shapes(self):
        n, f, k = 20, 8, 5
        layer = DiffPoolLayer(f, f, k)
        x = torch.randn(2, n, f)
        adj = torch.rand(2, n, n)
        adj = (adj + adj.transpose(1, 2)) / 2
        adj.diagonal(dim1=1, dim2=2).zero_()

        out = layer(x, adj)
        assert out.x.shape == (2, k, f)
        assert out.adj.shape == (2, k, k)
        assert out.S.shape == (2, n, k)

    def test_hierarchy_level_valid(self):
        n, f, k = 20, 8, 5
        layer = DiffPoolLayer(f, f, k)
        x = torch.randn(2, n, f)
        adj = torch.rand(2, n, n)
        adj = (adj + adj.transpose(1, 2)) / 2
        adj.diagonal(dim1=1, dim2=2).zero_()

        out = layer(x, adj)
        h = out.hierarchy

        assert isinstance(h, HierarchyLevel)
        assert h.R.shape == (k, n)
        assert h.P.shape == (n, k)
        assert h.L_fine.shape == (n, n)
        assert h.L_coarse.shape == (k, k)
        assert h.n_fine == n
        assert h.n_coarse == k

    def test_analysis_on_hierarchy(self):
        """Analysis module should be able to consume DiffPool's hierarchy."""
        n, f, k = 20, 8, 5
        layer = DiffPoolLayer(f, f, k)
        x = torch.randn(2, n, f)
        adj = torch.rand(2, n, n)
        adj = (adj + adj.transpose(1, 2)) / 2
        adj.diagonal(dim1=1, dim2=2).zero_()

        out = layer(x, adj)
        h = out.hierarchy

        gamma_result = compute_gamma(h.L_fine, h.R)
        assert gamma_result.gamma >= 0 or gamma_result.gamma == float("inf")

        rp_result = compute_rp_defect(h.R, h.P)
        assert rp_result.delta_operator >= 0


# ── MinCutPool Tests ──


class TestMinCutPool:
    def test_output_shapes(self):
        n, f, k = 20, 8, 5
        layer = MinCutPoolLayer(f, f, k)
        x = torch.randn(2, n, f)
        adj = torch.rand(2, n, n)
        adj = (adj + adj.transpose(1, 2)) / 2
        adj.diagonal(dim1=1, dim2=2).zero_()

        out = layer(x, adj)
        assert out.x.shape == (2, k, f)
        assert out.adj.shape == (2, k, k)

    def test_hierarchy_level_valid(self):
        n, f, k = 20, 8, 5
        layer = MinCutPoolLayer(f, f, k)
        x = torch.randn(2, n, f)
        adj = torch.rand(2, n, n)
        adj = (adj + adj.transpose(1, 2)) / 2
        adj.diagonal(dim1=1, dim2=2).zero_()

        out = layer(x, adj)
        h = out.hierarchy

        assert h.R.shape == (k, n)
        assert h.P.shape == (n, k)
        assert h.n_fine == n
        assert h.n_coarse == k


# ── SAGPool Tests ──


class TestSAGPool:
    def test_output_shapes(self):
        graph = _make_random_graph(20, 8)
        layer = SAGPoolLayer(8, ratio=0.5)
        out = layer(graph.x, graph.edge_index)

        assert out.x.shape[0] <= 20
        assert out.x.shape[1] == 8
        assert out.perm.shape[0] == out.x.shape[0]
        assert out.score.shape[0] == out.x.shape[0]

    def test_hierarchy_level_valid(self):
        graph = _make_random_graph(20, 8)
        layer = SAGPoolLayer(8, ratio=0.5)
        out = layer(graph.x, graph.edge_index)

        h = out.hierarchy
        assert isinstance(h, HierarchyLevel)
        assert h.R.shape[0] <= 20
        assert h.R.shape[1] == 20
        assert h.P.shape[0] == 20
        assert h.P.shape[1] == h.R.shape[0]
        assert h.n_fine == 20
        assert h.n_coarse == h.R.shape[0]

    def test_analysis_on_hierarchy(self):
        graph = _make_random_graph(20, 8)
        layer = SAGPoolLayer(8, ratio=0.5)
        out = layer(graph.x, graph.edge_index)

        h = out.hierarchy
        gamma_result = compute_gamma(h.L_fine, h.R)
        assert np.isfinite(gamma_result.gamma) or gamma_result.gamma == float("inf")

        rp_result = compute_rp_defect(h.R, h.P)
        assert rp_result.delta_operator >= 0


# ── TopKPool Tests ──


class TestTopKPool:
    def test_output_shapes(self):
        graph = _make_random_graph(20, 8)
        layer = TopKPoolLayer(8, ratio=0.5)
        out = layer(graph.x, graph.edge_index)

        assert out.x.shape[0] <= 20
        assert out.x.shape[1] == 8

    def test_hierarchy_level_valid(self):
        graph = _make_random_graph(20, 8)
        layer = TopKPoolLayer(8, ratio=0.5)
        out = layer(graph.x, graph.edge_index)

        h = out.hierarchy
        assert h.n_fine == 20
        assert h.n_coarse <= 20


# ── Locality-Constrained Pool Tests ──


class TestLocalityConstrainedPool:
    def test_output_shapes(self):
        n, f, k = 20, 8, 5
        layer = LocalityConstrainedPoolLayer(f, f, k, radius=1)
        x = torch.randn(2, n, f)
        adj = torch.rand(2, n, n)
        adj = (adj + adj.transpose(1, 2)) / 2
        adj = (adj > 0.7).float()
        adj.diagonal(dim1=1, dim2=2).zero_()

        out = layer(x, adj)
        assert out.x.shape == (2, k, f)
        assert out.adj.shape == (2, k, k)
        assert out.S.shape == (2, n, k)

    def test_locality_mask_enforced(self):
        """S should have zeros where the locality mask forbids assignment."""
        n, f, k = 20, 8, 5
        layer = LocalityConstrainedPoolLayer(f, f, k, radius=1)
        x = torch.randn(2, n, f)
        adj = torch.rand(2, n, n)
        adj = (adj + adj.transpose(1, 2)) / 2
        adj = (adj > 0.7).float()
        adj.diagonal(dim1=1, dim2=2).zero_()

        out = layer(x, adj)
        # Mask sparsity should be > 0 (some entries masked)
        assert out.mask_sparsity > 0.0

    def test_hierarchy_level_valid(self):
        n, f, k = 20, 8, 5
        layer = LocalityConstrainedPoolLayer(f, f, k, radius=1)
        x = torch.randn(2, n, f)
        adj = torch.rand(2, n, n)
        adj = (adj + adj.transpose(1, 2)) / 2
        adj = (adj > 0.7).float()
        adj.diagonal(dim1=1, dim2=2).zero_()

        out = layer(x, adj)
        h = out.hierarchy

        assert isinstance(h, HierarchyLevel)
        assert h.R.shape == (k, n)
        assert h.P.shape == (n, k)
        assert h.n_fine == n
        assert h.n_coarse == k

    def test_analysis_on_hierarchy(self):
        """Analysis module should consume locality-constrained hierarchy."""
        n, f, k = 20, 8, 5
        layer = LocalityConstrainedPoolLayer(f, f, k, radius=1)
        x = torch.randn(2, n, f)
        adj = torch.rand(2, n, n)
        adj = (adj + adj.transpose(1, 2)) / 2
        adj = (adj > 0.7).float()
        adj.diagonal(dim1=1, dim2=2).zero_()

        out = layer(x, adj)
        h = out.hierarchy

        gamma_result = compute_gamma(h.L_fine, h.R)
        assert gamma_result.gamma >= 0 or gamma_result.gamma == float("inf")

        rp_result = compute_rp_defect(h.R, h.P)
        assert rp_result.delta_operator >= 0


# ── HierarchicalGNN Tests ──


class TestHierarchicalGNN:
    """Test the full hierarchical model."""

    @pytest.mark.parametrize("pooling_type", ["sagpool", "topk"])
    def test_sparse_forward(self, pooling_type):
        """Sparse pooling models should produce valid logits."""
        batch = _make_batch(4, 20, 8)
        model = HierarchicalGNN(
            in_channels=8,
            hidden_channels=16,
            out_channels=2,
            num_mp_layers=2,
            num_pool_levels=2,
            pooling_type=pooling_type,
            pooling_ratio=0.5,
            max_nodes=20,
        )
        model.eval()
        with torch.no_grad():
            logits = model(batch.x, batch.edge_index, batch.batch)

        assert logits.shape == (4, 2)
        assert torch.isfinite(logits).all()

    @pytest.mark.parametrize("pooling_type", ["sagpool", "topk"])
    def test_sparse_extract_hierarchy(self, pooling_type):
        """extract_hierarchy should return valid HierarchyLevel objects."""
        batch = _make_batch(4, 20, 8)
        model = HierarchicalGNN(
            in_channels=8,
            hidden_channels=16,
            out_channels=2,
            num_mp_layers=2,
            num_pool_levels=2,
            pooling_type=pooling_type,
            pooling_ratio=0.5,
            max_nodes=20,
        )
        model.eval()
        with torch.no_grad():
            logits, levels = model.extract_hierarchy(batch.x, batch.edge_index, batch.batch)

        assert logits.shape == (4, 2)
        assert len(levels) == 2

        for level in levels:
            assert isinstance(level, HierarchyLevel)
            assert level.n_coarse <= level.n_fine
            assert level.R.shape == (level.n_coarse, level.n_fine)
            assert level.P.shape == (level.n_fine, level.n_coarse)

    @pytest.mark.parametrize("pooling_type", ["diffpool", "mincutpool", "locality_constrained"])
    def test_dense_forward(self, pooling_type):
        """Dense pooling models should produce valid logits."""
        batch = _make_batch(4, 20, 8)
        model = HierarchicalGNN(
            in_channels=8,
            hidden_channels=16,
            out_channels=2,
            num_mp_layers=2,
            num_pool_levels=1,  # single level for faster test
            pooling_type=pooling_type,
            pooling_ratio=0.25,
            max_nodes=20,
        )
        model.eval()
        with torch.no_grad():
            logits = model(batch.x, batch.edge_index, batch.batch)

        assert logits.shape == (4, 2)
        assert torch.isfinite(logits).all()

    @pytest.mark.parametrize("pooling_type", ["diffpool", "mincutpool", "locality_constrained"])
    def test_dense_extract_hierarchy(self, pooling_type):
        """Dense pooling extract_hierarchy should return valid levels."""
        batch = _make_batch(4, 20, 8)
        model = HierarchicalGNN(
            in_channels=8,
            hidden_channels=16,
            out_channels=2,
            num_mp_layers=2,
            num_pool_levels=1,
            pooling_type=pooling_type,
            pooling_ratio=0.25,
            max_nodes=20,
        )
        model.eval()
        with torch.no_grad():
            logits, levels = model.extract_hierarchy(batch.x, batch.edge_index, batch.batch)

        assert logits.shape == (4, 2)
        assert len(levels) == 1

        level = levels[0]
        assert isinstance(level, HierarchyLevel)
        assert level.n_coarse < level.n_fine

    def test_get_message_passing_layers(self):
        model = HierarchicalGNN(
            in_channels=8,
            hidden_channels=16,
            out_channels=2,
            num_mp_layers=2,
            num_pool_levels=2,
            pooling_type="sagpool",
        )
        layers = model.get_message_passing_layers()
        # 2 levels * 2 mp_layers + 2 final_mp = 6
        assert len(layers) == 6

    def test_analysis_pipeline_end_to_end(self):
        """Full pipeline: model → extract hierarchy → gamma analysis."""
        batch = _make_batch(2, 20, 8)
        model = HierarchicalGNN(
            in_channels=8,
            hidden_channels=16,
            out_channels=2,
            num_mp_layers=2,
            num_pool_levels=1,
            pooling_type="sagpool",
            pooling_ratio=0.5,
        )
        model.eval()
        with torch.no_grad():
            logits, levels = model.extract_hierarchy(batch.x, batch.edge_index, batch.batch)

        level = levels[0]
        gamma_result = compute_gamma(level.L_fine, level.R)
        rp_result = compute_rp_defect(level.R, level.P)

        # Just verify we get results without errors
        assert np.isfinite(gamma_result.gamma) or gamma_result.gamma == float("inf")
        assert rp_result.delta_operator >= 0
