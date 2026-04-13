"""Integration tests for the training and analysis pipelines.

Tests run_training() and run_analysis_pipeline() directly with typed
config objects — no Hydra infrastructure needed. This validates the
business logic independent of config resolution.

Marked as slow — skipped by default, run with: pytest -m slow
"""

import tempfile
from pathlib import Path

import pytest
import torch
from gamma_gnn.config import (
    AnalysisConfig,
    DatasetConfig,
    ExperimentConfig,
    ModelConfig,
    PoolingConfig,
    TrainingConfig,
)
from gamma_gnn.data.datasets import load_tu_dataset
from gamma_gnn.models.hierarchical_gnn import HierarchicalGNN
from gamma_gnn.train import build_model, run_training
from gamma_gnn.utils.seed import seed_everything


def _quick_config(**overrides) -> ExperimentConfig:
    """Build a minimal ExperimentConfig for testing."""
    cfg = ExperimentConfig(
        training=TrainingConfig(epochs=3, patience=3, batch_size=32),
        analysis=AnalysisConfig(
            track_gamma_every=1,
            n_analysis_graphs=5,
            compute_jacobian=False,
        ),
        model=ModelConfig(hidden_channels=16, num_mp_layers=1, num_pool_levels=1),
        pooling=PoolingConfig(name="sagpool", ratio=0.5),
        dataset=DatasetConfig(name="PROTEINS", max_nodes_percentile=90.0),
        seed=42,
        device="cpu",
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


@pytest.fixture
def proteins_loaders():
    """Load PROTEINS with small batch for fast testing."""
    return load_tu_dataset(
        "PROTEINS",
        batch_size=32,
        seed=42,
        max_nodes_percentile=90.0,
    )


@pytest.mark.slow
class TestRunTraining:
    """Test run_training() directly with typed config."""

    @pytest.mark.parametrize("pooling_type", ["sagpool", "topk"])
    def test_sparse_run_training(self, proteins_loaders, pooling_type):
        """run_training should complete and return valid results."""
        train_loader, val_loader, test_loader, info = proteins_loaders
        cfg = _quick_config(pooling=PoolingConfig(name=pooling_type, ratio=0.5))
        seed_everything(42)

        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_training(
                cfg=cfg,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                dataset_info=info,
                device=torch.device("cpu"),
                save_dir=Path(tmpdir),
            )

        assert 0.0 <= result.test_accuracy <= 1.0
        assert result.n_params > 0
        assert "summary" in result.analysis

    def test_analysis_in_result(self, proteins_loaders):
        """run_training result should include per-graph analysis."""
        train_loader, val_loader, test_loader, info = proteins_loaders
        cfg = _quick_config()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_training(
                cfg=cfg,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                dataset_info=info,
                device=torch.device("cpu"),
                save_dir=Path(tmpdir),
            )

        assert len(result.analysis["graphs"]) > 0
        first_graph = result.analysis["graphs"][0]
        assert "gamma" in first_graph or "n_fine" in first_graph


@pytest.mark.slow
class TestRunAnalysisPipeline:
    """Test run_analysis_pipeline() directly."""

    def test_analysis_on_untrained_model(self, proteins_loaders):
        """Should produce analysis results even on an untrained model."""
        from gamma_gnn.analyze import run_analysis_pipeline

        _, _, test_loader, info = proteins_loaders
        cfg = _quick_config()

        model = build_model(
            cfg.model, cfg.pooling, info["num_features"],
            info["num_classes"], info.get("max_nodes", 150),
        )

        results = run_analysis_pipeline(
            model, test_loader, torch.device("cpu"), cfg.analysis,
        )

        assert "summary" in results
        assert "graphs" in results


@pytest.mark.slow
class TestBuildModel:
    """Test model construction from typed config."""

    @pytest.mark.parametrize("pooling", ["sagpool", "topk", "diffpool", "mincutpool"])
    def test_build_all_pooling_types(self, pooling):
        model = build_model(
            ModelConfig(hidden_channels=16, num_mp_layers=1, num_pool_levels=1),
            PoolingConfig(name=pooling, ratio=0.5),
            num_features=3,
            num_classes=2,
            max_nodes=50,
        )
        assert isinstance(model, HierarchicalGNN)
        assert sum(p.numel() for p in model.parameters()) > 0

    def test_checkpoint_round_trip(self, proteins_loaders):
        """Model should survive save/load cycle with identical output."""
        _, _, _, info = proteins_loaders
        cfg = _quick_config()

        model = build_model(
            cfg.model, cfg.pooling, info["num_features"],
            info["num_classes"], info.get("max_nodes", 150),
        )

        with tempfile.NamedTemporaryFile(suffix=".pt") as f:
            torch.save(model.state_dict(), f.name)
            model2 = build_model(
                cfg.model, cfg.pooling, info["num_features"],
                info["num_classes"], info.get("max_nodes", 150),
            )
            model2.load_state_dict(torch.load(f.name, weights_only=True))

        batch = next(iter(proteins_loaders[0]))
        model.eval()
        model2.eval()
        with torch.no_grad():
            out1 = model(batch.x, batch.edge_index, batch.batch)
            out2 = model2(batch.x, batch.edge_index, batch.batch)
        assert torch.allclose(out1, out2)
