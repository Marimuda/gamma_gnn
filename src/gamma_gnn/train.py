"""Training pipeline and Hydra entry point.

The business logic lives in run_training() which takes typed config objects
and injected dependencies (loaders, device). The @hydra.main entry point
is a thin wrapper that resolves config and calls run_training().

Usage:
    python -m gamma_gnn.train experiment=pooling_comparison dataset=proteins pooling=sagpool
    python -m gamma_gnn.train -m pooling=diffpool,mincutpool,sagpool  # sweep
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch import Tensor
from torch_geometric.data import DataLoader

from gamma_gnn.analysis.tracking import GammaTracker
from gamma_gnn.config import AnalysisConfig, ExperimentConfig, ModelConfig, PoolingConfig
from gamma_gnn.data.datasets import load_tu_dataset
from gamma_gnn.models.hierarchical_gnn import HierarchicalGNN
from gamma_gnn.utils.io import save_results
from gamma_gnn.utils.seed import seed_everything

logger = logging.getLogger(__name__)


# ── Model construction ──


def build_model(
    model_cfg: ModelConfig,
    pooling_cfg: PoolingConfig,
    num_features: int,
    num_classes: int,
    max_nodes: int,
) -> HierarchicalGNN:
    """Construct the model from typed config and dataset metadata."""
    return HierarchicalGNN(
        in_channels=num_features,
        hidden_channels=model_cfg.hidden_channels,
        out_channels=num_classes,
        num_mp_layers=model_cfg.num_mp_layers,
        num_pool_levels=model_cfg.num_pool_levels,
        pooling_type=pooling_cfg.name,
        pooling_ratio=pooling_cfg.ratio,
        mp_type="gat" if model_cfg.name == "hierarchical_gat" else "gcn",
        num_heads=model_cfg.num_heads,
        dropout=model_cfg.dropout,
        max_nodes=max_nodes,
    )


def resolve_device(device_str: str) -> torch.device:
    """Resolve device string to torch.device."""
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


# ── Training primitives ──


def train_epoch(
    model: HierarchicalGNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Run one training epoch. Returns mean loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        logits = model(batch.x, batch.edge_index, batch.batch)
        loss = F.cross_entropy(logits, batch.y)

        for pool_loss in model.get_pool_losses():
            loss = loss + 0.1 * pool_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(
    model: HierarchicalGNN,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate model. Returns (loss, accuracy)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.batch)
        loss = F.cross_entropy(logits, batch.y)

        total_loss += loss.item() * batch.y.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == batch.y).sum().item()
        total += batch.y.size(0)

    avg_loss = total_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


# ── Analysis ──


@torch.no_grad()
def run_analysis(
    model: HierarchicalGNN,
    loader: DataLoader,
    device: torch.device,
    analysis_cfg: AnalysisConfig,
) -> dict:
    """Run the full analysis suite on trained model.

    Processes graphs individually (batch_size=1) to avoid padding artifacts.
    """
    from gamma_gnn.analysis.gamma import compute_gamma
    from gamma_gnn.analysis.rp_defect import compute_rp_defect
    from gamma_gnn.analysis.spectral import (
        compute_commutator_norm,
        spectral_analysis,
    )

    model.eval()
    results: dict = {"graphs": []}
    n_analyzed = 0
    max_graphs = analysis_cfg.n_analysis_graphs

    # Collect individual graphs from the loader
    graphs = []
    for batch in loader:
        for i in range(batch.num_graphs):
            if len(graphs) >= max_graphs:
                break
            mask = batch.batch == i
            data = batch.__class__(
                x=batch.x[mask],
                edge_index=_reindex_edges(batch.edge_index, mask),
                y=batch.y[i : i + 1] if batch.y.dim() == 1 else batch.y[i],
            )
            graphs.append(data)
        if len(graphs) >= max_graphs:
            break

    for graph in graphs:
        graph = graph.to(device)
        try:
            _, levels = model.extract_hierarchy(graph.x, graph.edge_index)
        except Exception as e:
            logger.warning(f"extract_hierarchy failed (n={graph.x.shape[0]}): {e}")
            continue

        for i, level in enumerate(levels):
            graph_result: dict = {
                "pool_level": i,
                "n_fine": level.n_fine,
                "n_coarse": level.n_coarse,
            }

            if analysis_cfg.compute_gamma:
                try:
                    gamma_res = compute_gamma(level.L_fine, level.R)
                    graph_result["gamma"] = gamma_res.gamma
                    graph_result["spectrum_ker_R"] = gamma_res.spectrum_ker_R.tolist()
                except Exception as e:
                    logger.warning(f"Gamma computation failed: {e}")

            if analysis_cfg.compute_rp_defect:
                try:
                    rp_res = compute_rp_defect(level.R, level.P)
                    graph_result["rp_defect_operator"] = rp_res.delta_operator
                    graph_result["rp_defect_frobenius"] = rp_res.delta_frobenius
                    graph_result["rp_spectral_radius"] = rp_res.spectral_radius
                except Exception as e:
                    logger.warning(f"RP defect failed: {e}")

            if analysis_cfg.compute_commutator:
                try:
                    comm = compute_commutator_norm(level.L_fine, level.P, level.R)
                    graph_result["commutator_norm"] = comm
                except Exception as e:
                    logger.warning(f"Commutator computation failed: {e}")

            if analysis_cfg.compute_spectral:
                try:
                    spec = spectral_analysis(
                        level.L_fine,
                        level.L_coarse,
                        level.R,
                        level.P,
                    )
                    graph_result["symmetry_defect"] = spec.symmetry_defect
                    graph_result["condition_number"] = spec.condition_number
                    graph_result["n_fine_eigenvalues"] = len(spec.eigenvalues_fine)
                    graph_result["n_coarse_eigenvalues"] = len(spec.eigenvalues_coarse)
                except Exception as e:
                    logger.warning(f"Spectral analysis failed: {e}")

            results["graphs"].append(graph_result)

        n_analyzed += 1

    gammas = [g["gamma"] for g in results["graphs"] if "gamma" in g]
    rp_defects = [g["rp_defect_operator"] for g in results["graphs"] if "rp_defect_operator" in g]
    commutators = [g["commutator_norm"] for g in results["graphs"] if "commutator_norm" in g]

    results["summary"] = {
        "n_graphs_analyzed": n_analyzed,
        "gamma_mean": float(np.mean(gammas)) if gammas else None,
        "gamma_std": float(np.std(gammas)) if gammas else None,
        "gamma_min": float(np.min(gammas)) if gammas else None,
        "gamma_max": float(np.max(gammas)) if gammas else None,
        "rp_defect_mean": float(np.mean(rp_defects)) if rp_defects else None,
        "rp_defect_std": float(np.std(rp_defects)) if rp_defects else None,
        "commutator_mean": float(np.mean(commutators)) if commutators else None,
        "commutator_std": float(np.std(commutators)) if commutators else None,
    }

    return results


def _reindex_edges(edge_index: Tensor, node_mask: Tensor) -> Tensor:
    """Reindex edges for a subgraph defined by node_mask."""
    node_indices = node_mask.nonzero(as_tuple=True)[0]
    edge_mask = node_mask[edge_index[0]] & node_mask[edge_index[1]]
    sub_edges = edge_index[:, edge_mask]

    mapping = torch.zeros(node_mask.shape[0], dtype=torch.long, device=edge_index.device)
    mapping[node_indices] = torch.arange(node_indices.shape[0], device=edge_index.device)
    return mapping[sub_edges]


# ── Training orchestration (testable without Hydra) ──


@dataclass
class TrainingResult:
    """Result of a training run."""

    test_accuracy: float
    test_loss: float
    best_val_accuracy: float
    n_params: int
    analysis: dict
    tracking: dict


def run_training(
    cfg: ExperimentConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    dataset_info: dict,
    device: torch.device | None = None,
    wandb_run=None,
    save_dir: Path | None = None,
) -> TrainingResult:
    """Run the full training pipeline.

    This is the core orchestration function, decoupled from Hydra.
    Takes typed config and injected dependencies (loaders, device).

    Args:
        cfg: Experiment configuration.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        test_loader: Test data loader.
        dataset_info: Dataset metadata dict.
        device: Torch device. If None, resolved from cfg.device.
        wandb_run: Optional wandb run for logging.
        save_dir: Directory for saving results. If None, uses current directory.

    Returns:
        TrainingResult with metrics, analysis, and tracking history.
    """
    if device is None:
        device = resolve_device(cfg.device)
    if save_dir is None:
        save_dir = Path(".")

    model = build_model(
        cfg.model, cfg.pooling, dataset_info["num_features"],
        dataset_info["num_classes"], dataset_info.get("max_nodes", 150),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model: {n_params:,} parameters")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )

    tracker = GammaTracker(
        compute_every=cfg.analysis.track_gamma_every,
        n_graphs=min(10, dataset_info["num_train"]),
        wandb_run=wandb_run,
    )

    # Training loop
    best_val_acc = 0.0
    patience_counter = 0
    model_path = save_dir / "model.pt"

    for epoch in range(cfg.training.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, device)

        if wandb_run:
            wandb_run.log(
                {"train/loss": train_loss, "val/loss": val_loss, "val/accuracy": val_acc},
                step=epoch,
            )

        if epoch % 10 == 0:
            logger.info(
                f"Epoch {epoch}: train_loss={train_loss:.4f}, "
                f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
            )

        tracker.on_epoch_end(model, train_loader, epoch)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), model_path)
        else:
            patience_counter += 1
            if patience_counter >= cfg.training.patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    # Load best model
    model.load_state_dict(torch.load(model_path, weights_only=True))

    # Final evaluation
    test_loss, test_acc = evaluate(model, test_loader, device)
    logger.info(f"Test accuracy: {test_acc:.4f}")

    # Analysis
    logger.info("Running analysis suite...")
    analysis_results = run_analysis(model, test_loader, device, cfg.analysis)

    tracking_data = tracker.history.to_dict() if tracker.history.entries else {}

    return TrainingResult(
        test_accuracy=test_acc,
        test_loss=test_loss,
        best_val_accuracy=best_val_acc,
        n_params=n_params,
        analysis=analysis_results,
        tracking=tracking_data,
    )


# ── Hydra entry point (thin wrapper) ──


def _cfg_to_experiment(cfg: DictConfig) -> ExperimentConfig:
    """Convert Hydra DictConfig to typed ExperimentConfig."""
    from gamma_gnn.config import (
        AnalysisConfig,
        DatasetConfig,
        ModelConfig,
        PoolingConfig,
        TrainingConfig,
    )

    return ExperimentConfig(
        training=TrainingConfig(**OmegaConf.to_container(cfg.experiment.training)),
        analysis=AnalysisConfig(**OmegaConf.to_container(cfg.analysis)),
        model=ModelConfig(**OmegaConf.to_container(cfg.model)),
        pooling=PoolingConfig(
            name=cfg.pooling.name,
            ratio=cfg.pooling.ratio,
            radius=cfg.pooling.get("radius", 1),
        ),
        dataset=DatasetConfig(
            name=cfg.dataset.name,
            root=cfg.dataset.root,
            train_ratio=cfg.dataset.train_ratio,
            val_ratio=cfg.dataset.val_ratio,
        ),
        seed=cfg.seed,
        device=cfg.device,
    )


def init_wandb(cfg: DictConfig) -> object | None:
    """Initialize wandb if configured. Returns the wandb run or None."""
    if cfg.logging.backend != "wandb":
        return None
    try:
        import wandb

        return wandb.init(
            project=cfg.logging.project,
            entity=cfg.logging.entity,
            config=OmegaConf.to_container(cfg, resolve=True),
            tags=list(cfg.logging.tags) if cfg.logging.tags else [],
        )
    except Exception as e:
        logger.warning(f"wandb init failed: {e}. Continuing without wandb.")
        return None


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> float:
    """Hydra entry point — resolves config and delegates to run_training."""
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    experiment_cfg = _cfg_to_experiment(cfg)
    seed_everything(experiment_cfg.seed)

    train_loader, val_loader, test_loader, dataset_info = load_tu_dataset(
        name=experiment_cfg.dataset.name,
        root=experiment_cfg.dataset.root,
        train_ratio=experiment_cfg.dataset.train_ratio,
        val_ratio=experiment_cfg.dataset.val_ratio,
        batch_size=experiment_cfg.training.batch_size,
        seed=experiment_cfg.seed,
    )
    logger.info(f"Dataset: {dataset_info}")

    wandb_run = init_wandb(cfg)

    result = run_training(
        cfg=experiment_cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        dataset_info=dataset_info,
        wandb_run=wandb_run,
    )

    # Save results
    save_results(result.analysis, "analysis/results.json")
    if result.tracking:
        save_results(result.tracking, "analysis/gamma_tracking.json")
    save_results(
        {
            "test_accuracy": result.test_accuracy,
            "test_loss": result.test_loss,
            "best_val_accuracy": result.best_val_accuracy,
            "n_params": result.n_params,
            "dataset": dataset_info,
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
        "metrics.json",
    )

    if wandb_run:
        wandb_run.log({"test/accuracy": result.test_accuracy, "test/loss": result.test_loss})
        wandb_run.finish()

    logger.info(f"Results saved to {Path('.').resolve()}")
    return result.test_accuracy


if __name__ == "__main__":
    main()
