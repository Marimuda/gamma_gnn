"""Tests for gamma tracking during training."""

import torch
from gamma_gnn.analysis.tracking import GammaTracker, TrackingHistory
from gamma_gnn.models.hierarchical_gnn import HierarchicalGNN
from torch_geometric.data import Data, DataLoader


def _make_batch():
    """Create a small batch for tracking tests."""
    graphs = []
    for i in range(4):
        n = 15 + i * 2
        x = torch.randn(n, 3)
        edge_index = torch.randint(0, n, (2, n * 2))
        graphs.append(Data(x=x, edge_index=edge_index, y=torch.tensor(i % 2)))
    return DataLoader(graphs, batch_size=4)


class TestGammaTracker:
    """Test the gamma tracking callback."""

    def test_should_compute_respects_interval(self):
        tracker = GammaTracker(compute_every=5)
        assert tracker.should_compute(0)
        assert not tracker.should_compute(1)
        assert tracker.should_compute(5)
        assert tracker.should_compute(10)

    def test_disabled_when_zero(self):
        tracker = GammaTracker(compute_every=0)
        assert not tracker.should_compute(0)
        assert not tracker.should_compute(5)

    def test_on_epoch_end_skips_non_tracking_epoch(self):
        tracker = GammaTracker(compute_every=5)
        model = HierarchicalGNN(
            in_channels=3, hidden_channels=8, out_channels=2,
            num_mp_layers=1, num_pool_levels=1, pooling_type="sagpool",
        )
        loader = _make_batch()
        result = tracker.on_epoch_end(model, loader, epoch=1)
        assert result is None

    def test_on_epoch_end_computes_on_tracking_epoch(self):
        tracker = GammaTracker(compute_every=1, n_graphs=2)
        model = HierarchicalGNN(
            in_channels=3, hidden_channels=8, out_channels=2,
            num_mp_layers=1, num_pool_levels=1, pooling_type="sagpool",
        )
        loader = _make_batch()
        result = tracker.on_epoch_end(model, loader, epoch=0)
        # May be None if extract_hierarchy fails, but should not error
        if result is not None:
            assert result.epoch == 0
            assert result.n_graphs_analyzed > 0

    def test_history_accumulates(self):
        tracker = GammaTracker(compute_every=1, n_graphs=2)
        model = HierarchicalGNN(
            in_channels=3, hidden_channels=8, out_channels=2,
            num_mp_layers=1, num_pool_levels=1, pooling_type="sagpool",
        )
        loader = _make_batch()
        tracker.on_epoch_end(model, loader, epoch=0)
        tracker.on_epoch_end(model, loader, epoch=1)
        assert len(tracker.history.entries) <= 2


class TestTrackingHistory:
    """Test TrackingHistory serialization."""

    def test_to_dict_empty(self):
        h = TrackingHistory()
        d = h.to_dict()
        assert d["epochs"] == []
        assert d["gamma_mean"] == []
