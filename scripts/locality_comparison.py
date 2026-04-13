"""Locality-constrained vs unconstrained DiffPool comparison.

Trains both variants on PROTEINS and compares gamma stability,
RP defect, and commutator evolution. Produces the result file
used in Chapter 8's GNN validation remark.

Usage:
    python scripts/locality_comparison.py
    python scripts/locality_comparison.py --epochs 50 --dataset PROTEINS
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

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
from gamma_gnn.train import run_training
from gamma_gnn.utils.io import save_results
from gamma_gnn.utils.seed import seed_everything

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Locality vs unconstrained DiffPool")
    parser.add_argument("--dataset", default="PROTEINS")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader, info = load_tu_dataset(
        args.dataset, batch_size=64, seed=args.seed,
    )
    logger.info(f"Dataset: {info}")

    all_results = {
        "experiment": "constrained_vs_free",
        "dataset": args.dataset,
        "setup": {
            "epochs": args.epochs,
            "patience": args.patience,
            "seed": args.seed,
            "max_nodes": info["max_nodes"],
            "num_graphs": info["num_graphs"],
        },
        "results": {},
    }

    for pooling_name in ["diffpool", "locality_constrained"]:
        logger.info(f"\n{'='*60}")
        logger.info(f"Training: {pooling_name}")
        logger.info(f"{'='*60}")

        seed_everything(args.seed)

        cfg = ExperimentConfig(
            training=TrainingConfig(
                epochs=args.epochs,
                patience=args.patience,
                batch_size=64,
            ),
            analysis=AnalysisConfig(
                track_gamma_every=5,
                n_analysis_graphs=30,
            ),
            model=ModelConfig(
                hidden_channels=64,
                num_mp_layers=3,
                num_pool_levels=1,
            ),
            pooling=PoolingConfig(name=pooling_name, ratio=0.25),
            dataset=DatasetConfig(name=args.dataset),
            seed=args.seed,
            device=str(device),
        )

        save_dir = output_dir / f"checkpoints_{pooling_name}"
        save_dir.mkdir(parents=True, exist_ok=True)

        result = run_training(
            cfg=cfg,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            dataset_info=info,
            device=device,
            save_dir=save_dir,
        )

        all_results["results"][pooling_name] = {
            "test_accuracy": result.test_accuracy,
            "test_loss": result.test_loss,
            "best_val_accuracy": result.best_val_accuracy,
            "n_params": result.n_params,
            "tracking": result.tracking,
            "analysis_summary": result.analysis.get("summary", {}),
        }

        logger.info(f"  Test accuracy: {result.test_accuracy:.4f}")

    # Save
    output_path = output_dir / f"locality_vs_diffpool_{args.dataset.lower()}.json"
    save_results(all_results, output_path)
    logger.info(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
