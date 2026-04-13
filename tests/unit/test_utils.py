"""Tests for utility modules: seed, io."""

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from gamma_gnn.utils.io import load_results, save_results, to_serializable
from gamma_gnn.utils.seed import seed_everything


class TestSeedEverything:
    """Test reproducible seeding."""

    def test_numpy_deterministic(self):
        """Same seed should produce same numpy random numbers."""
        seed_everything(123)
        a = np.random.randn(5)
        seed_everything(123)
        b = np.random.randn(5)
        np.testing.assert_array_equal(a, b)

    def test_torch_deterministic(self):
        """Same seed should produce same torch random numbers."""
        seed_everything(123)
        a = torch.randn(5)
        seed_everything(123)
        b = torch.randn(5)
        assert torch.equal(a, b)

    def test_different_seeds_differ(self):
        """Different seeds should produce different outputs."""
        seed_everything(1)
        a = np.random.randn(5)
        seed_everything(2)
        b = np.random.randn(5)
        assert not np.array_equal(a, b)


class TestToSerializable:
    """Test JSON serialization of various types."""

    def test_numpy_array(self):
        result = to_serializable(np.array([1.0, 2.0, 3.0]))
        assert result == [1.0, 2.0, 3.0]

    def test_numpy_scalar(self):
        assert to_serializable(np.float64(3.14)) == 3.14
        assert to_serializable(np.int64(42)) == 42
        assert to_serializable(np.bool_(True)) is True

    def test_torch_tensor(self):
        result = to_serializable(torch.tensor([1.0, 2.0]))
        assert result == [1.0, 2.0]

    def test_nested_dict(self):
        data = {"a": np.array([1, 2]), "b": {"c": torch.tensor(3.0)}}
        result = to_serializable(data)
        assert result == {"a": [1, 2], "b": {"c": 3.0}}

    def test_dataclass(self):
        @dataclass
        class Sample:
            x: float = 1.0
            y: int = 2

        result = to_serializable(Sample())
        assert result == {"x": 1.0, "y": 2}

    def test_plain_types_passthrough(self):
        assert to_serializable(42) == 42
        assert to_serializable("hello") == "hello"
        assert to_serializable(None) is None


class TestSaveLoadResults:
    """Test save/load round-trip."""

    def test_round_trip(self):
        data = {"gamma": 1.5, "spectrum": [1.0, 2.0, 3.0], "n": 10}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "results.json"
            save_results(data, path)
            loaded = load_results(path)
        assert loaded == data

    def test_creates_parent_dirs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "nested" / "deep" / "results.json"
            save_results({"x": 1}, path)
            assert path.exists()

    def test_numpy_round_trip(self):
        data = {"arr": np.array([1.0, 2.0]), "val": np.float64(3.14)}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "results.json"
            save_results(data, path)
            loaded = load_results(path)
        assert loaded["arr"] == [1.0, 2.0]
        assert abs(loaded["val"] - 3.14) < 1e-10
