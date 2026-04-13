"""Analysis-only pipeline and Hydra entry point.

Loads a trained model checkpoint and runs the gamma-feasibility analysis
suite without training. Business logic in run_analysis_pipeline(),
Hydra wrapper in main().

Usage:
    python -m gamma_gnn.analyze experiment=gamma_on_pooling \
        experiment.checkpoint=outputs/.../model.pt \
        dataset=proteins pooling=sagpool
"""

from __future__ import annotations

import logging
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch_geometric.data import DataLoader

from gamma_gnn.config import AnalysisConfig
from gamma_gnn.data.datasets import load_tu_dataset
from gamma_gnn.models.hierarchical_gnn import HierarchicalGNN
from gamma_gnn.train import build_model, resolve_device, run_analysis
from gamma_gnn.utils.io import save_results
from gamma_gnn.utils.seed import seed_everything

logger = logging.getLogger(__name__)


def run_analysis_pipeline(
    model: HierarchicalGNN,
    test_loader: DataLoader,
    device: torch.device,
    analysis_cfg: AnalysisConfig,
) -> dict:
    """Run analysis on a model. Testable without Hydra.

    Args:
        model: Trained (or untrained) model.
        test_loader: Data loader for analysis graphs.
        device: Torch device.
        analysis_cfg: What to compute.

    Returns:
        Analysis results dict with per-graph and summary data.
    """
    model = model.to(device)
    results = run_analysis(model, test_loader, device, analysis_cfg)
    logger.info(f"Summary: {results.get('summary', {})}")
    return results


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Hydra entry point — resolves config and delegates to run_analysis_pipeline."""
    from gamma_gnn.train import _cfg_to_experiment

    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    experiment_cfg = _cfg_to_experiment(cfg)
    seed_everything(experiment_cfg.seed)
    device = resolve_device(experiment_cfg.device)

    _, _, test_loader, dataset_info = load_tu_dataset(
        name=experiment_cfg.dataset.name,
        root=experiment_cfg.dataset.root,
        train_ratio=experiment_cfg.dataset.train_ratio,
        val_ratio=experiment_cfg.dataset.val_ratio,
        batch_size=experiment_cfg.training.batch_size,
        seed=experiment_cfg.seed,
    )

    model = build_model(
        experiment_cfg.model,
        experiment_cfg.pooling,
        dataset_info.num_features,
        dataset_info.num_classes,
        getattr(dataset_info, "max_nodes", 150),
    ).to(device)

    checkpoint_path = cfg.experiment.get("checkpoint")
    if checkpoint_path:
        logger.info(f"Loading checkpoint: {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
    else:
        logger.warning("No checkpoint specified — analyzing untrained model")

    results = run_analysis_pipeline(model, test_loader, device, experiment_cfg.analysis)

    save_results(results, "analysis/results.json")
    logger.info(f"Analysis results saved to {Path('.').resolve()}/analysis/results.json")


if __name__ == "__main__":
    main()
