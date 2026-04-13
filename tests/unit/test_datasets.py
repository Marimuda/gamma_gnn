"""Tests for dataset loading."""

from gamma_gnn.config import DatasetInfo
from gamma_gnn.data.datasets import load_tu_dataset


class TestLoadTUDataset:
    """Test TUDataset loading with filtering."""

    def test_loads_proteins(self):
        """Should load PROTEINS and return loaders + DatasetInfo."""
        train, val, test, info = load_tu_dataset(
            "PROTEINS",
            batch_size=32,
            seed=42,
        )
        assert isinstance(info, DatasetInfo)
        assert info.num_features == 3
        assert info.num_classes == 2
        assert info.num_graphs > 0
        assert info.max_nodes > 0

    def test_split_ratios(self):
        """Train/val/test split should respect ratios."""
        _, _, _, info = load_tu_dataset(
            "PROTEINS",
            train_ratio=0.8,
            val_ratio=0.1,
            batch_size=32,
        )
        total = info.num_train + info.num_val + info.num_test
        assert total == info.num_graphs
        assert abs(info.num_train / info.num_graphs - 0.8) < 0.01

    def test_filtering_reduces_count(self):
        """Stricter percentile should filter more graphs."""
        _, _, _, info_loose = load_tu_dataset(
            "PROTEINS",
            max_nodes_percentile=99.0,
            batch_size=32,
        )
        _, _, _, info_strict = load_tu_dataset(
            "PROTEINS",
            max_nodes_percentile=80.0,
            batch_size=32,
        )
        assert info_strict.num_graphs <= info_loose.num_graphs
        assert info_strict.max_nodes <= info_loose.max_nodes

    def test_deterministic_with_seed(self):
        """Same seed should give same split."""
        _, _, _, info1 = load_tu_dataset("PROTEINS", seed=42, batch_size=32)
        _, _, _, info2 = load_tu_dataset("PROTEINS", seed=42, batch_size=32)
        assert info1.num_train == info2.num_train

    def test_loader_yields_batches(self):
        """DataLoaders should yield batches with expected attributes."""
        train, _, _, _ = load_tu_dataset("PROTEINS", batch_size=16)
        batch = next(iter(train))
        assert hasattr(batch, "x")
        assert hasattr(batch, "edge_index")
        assert hasattr(batch, "y")
        assert hasattr(batch, "batch")
