"""Hydra-based analysis-only entry point.

Loads a trained model checkpoint and runs the gamma-feasibility analysis
suite without any training.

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

from gamma_gnn.data.datasets import load_tu_dataset
from gamma_gnn.train import build_model, resolve_device, run_analysis
from gamma_gnn.utils.io import save_results
from gamma_gnn.utils.seed import seed_everything

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main analysis entry point."""
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    seed_everything(cfg.seed)
    device = resolve_device(cfg)

    # Load data
    _, _, test_loader, dataset_info = load_tu_dataset(
        name=cfg.dataset.name,
        root=cfg.dataset.root,
        train_ratio=cfg.dataset.train_ratio,
        val_ratio=cfg.dataset.val_ratio,
        batch_size=cfg.experiment.training.batch_size,
        seed=cfg.seed,
    )

    # Build and load model
    model = build_model(cfg, dataset_info).to(device)

    checkpoint_path = cfg.experiment.get("checkpoint")
    if checkpoint_path:
        logger.info(f"Loading checkpoint: {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
    else:
        logger.warning("No checkpoint specified — analyzing untrained model")

    # Run analysis
    logger.info("Running analysis suite...")
    results = run_analysis(model, test_loader, device, cfg)

    # Save
    save_results(results, "analysis/results.json")
    logger.info(f"Analysis results saved to {Path('.').resolve()}/analysis/results.json")

    # Print summary
    summary = results.get("summary", {})
    logger.info(f"Summary: {summary}")


if __name__ == "__main__":
    main()
