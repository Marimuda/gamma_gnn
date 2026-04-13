"""Integration tests for the full training and analysis pipeline.

These tests run actual training loops (short) and verify end-to-end
correctness including model construction, training, analysis, and
result serialization.

Marked as slow — skipped by default, run with: pytest -m slow
"""

import tempfile

import pytest
import torch
from gamma_gnn.data.datasets import load_tu_dataset
from gamma_gnn.models.hierarchical_gnn import HierarchicalGNN
from gamma_gnn.utils.seed import seed_everything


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
class TestTrainPipeline:
    """End-to-end training pipeline tests."""

    @pytest.mark.parametrize("pooling_type", ["sagpool", "topk"])
    def test_sparse_train_loop(self, proteins_loaders, pooling_type):
        """Train a sparse pooling model for a few epochs."""
        train_loader, val_loader, _, info = proteins_loaders
        seed_everything(42)

        model = HierarchicalGNN(
            in_channels=info["num_features"],
            hidden_channels=16,
            out_channels=info["num_classes"],
            num_mp_layers=1,
            num_pool_levels=1,
            pooling_type=pooling_type,
            pooling_ratio=0.5,
            max_nodes=info["max_nodes"],
        )
        device = torch.device("cpu")
        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        # Train 3 epochs
        for epoch in range(3):
            model.train()
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                out = model(batch.x, batch.edge_index, batch.batch)
                loss = torch.nn.functional.cross_entropy(out, batch.y)
                loss.backward()
                optimizer.step()

        # Evaluate
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                pred = model(batch.x, batch.edge_index, batch.batch).argmax(1)
                correct += (pred == batch.y).sum().item()
                total += batch.y.size(0)

        assert total > 0
        # Not checking accuracy — just that it runs without error

    def test_extract_hierarchy_and_analyze(self, proteins_loaders):
        """Extract hierarchy from trained model and run analysis."""
        from gamma_gnn.analysis.gamma import compute_gamma
        from gamma_gnn.analysis.rp_defect import compute_rp_defect

        train_loader, _, _, info = proteins_loaders
        model = HierarchicalGNN(
            in_channels=info["num_features"],
            hidden_channels=16,
            out_channels=info["num_classes"],
            num_mp_layers=1,
            num_pool_levels=1,
            pooling_type="sagpool",
            pooling_ratio=0.5,
            max_nodes=info["max_nodes"],
        )
        model.eval()

        # Analyze individual graphs
        batch = next(iter(train_loader))
        mask = batch.batch == 0
        x = batch.x[mask]
        node_idx = mask.nonzero(as_tuple=True)[0]
        edge_mask = mask[batch.edge_index[0]] & mask[batch.edge_index[1]]
        ei = batch.edge_index[:, edge_mask]
        mapping = torch.zeros(mask.shape[0], dtype=torch.long)
        mapping[node_idx] = torch.arange(node_idx.shape[0])
        ei = mapping[ei]

        with torch.no_grad():
            _, levels = model.extract_hierarchy(x, ei)

        assert len(levels) == 1
        level = levels[0]

        gamma_result = compute_gamma(level.L_fine, level.R)
        rp_result = compute_rp_defect(level.R, level.P)

        assert gamma_result.gamma >= 0 or gamma_result.gamma == float("inf")
        assert rp_result.delta_operator >= 0

    def test_checkpoint_save_load(self, proteins_loaders):
        """Model should be saveable and loadable."""
        _, _, _, info = proteins_loaders
        model = HierarchicalGNN(
            in_channels=info["num_features"],
            hidden_channels=16,
            out_channels=info["num_classes"],
            num_mp_layers=1,
            num_pool_levels=1,
            pooling_type="sagpool",
            max_nodes=info["max_nodes"],
        )

        with tempfile.NamedTemporaryFile(suffix=".pt") as f:
            torch.save(model.state_dict(), f.name)
            model2 = HierarchicalGNN(
                in_channels=info["num_features"],
                hidden_channels=16,
                out_channels=info["num_classes"],
                num_mp_layers=1,
                num_pool_levels=1,
                pooling_type="sagpool",
                max_nodes=info["max_nodes"],
            )
            model2.load_state_dict(
                torch.load(f.name, weights_only=True)
            )

        # Verify same output
        batch = next(iter(proteins_loaders[0]))
        model.eval()
        model2.eval()
        with torch.no_grad():
            out1 = model(batch.x, batch.edge_index, batch.batch)
            out2 = model2(batch.x, batch.edge_index, batch.batch)
        assert torch.allclose(out1, out2)
