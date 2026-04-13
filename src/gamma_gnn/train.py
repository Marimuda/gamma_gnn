"""Hydra-based training entry point.

Usage:
    python -m gamma_gnn.train experiment=pooling_comparison dataset=proteins pooling=sagpool
    python -m gamma_gnn.train -m pooling=diffpool,mincutpool,sagpool  # sweep
"""

from __future__ import annotations

import logging
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch import Tensor
from torch_geometric.data import DataLoader

from gamma_gnn.analysis.tracking import GammaTracker
from gamma_gnn.data.datasets import load_tu_dataset
from gamma_gnn.models.hierarchical_gnn import HierarchicalGNN
from gamma_gnn.utils.io import save_results
from gamma_gnn.utils.seed import seed_everything

logger = logging.getLogger(__name__)


def build_model(cfg: DictConfig, dataset_info: dict) -> HierarchicalGNN:
    """Construct the model from config and dataset metadata."""
    return HierarchicalGNN(
        in_channels=dataset_info["num_features"],
        hidden_channels=cfg.model.hidden_channels,
        out_channels=dataset_info["num_classes"],
        num_mp_layers=cfg.model.num_mp_layers,
        num_pool_levels=cfg.model.num_pool_levels,
        pooling_type=cfg.pooling.name,
        pooling_ratio=cfg.pooling.ratio,
        mp_type="gat" if cfg.model.name == "hierarchical_gat" else "gcn",
        num_heads=cfg.model.get("num_heads", 4),
        dropout=cfg.model.dropout,
        max_nodes=dataset_info.get("max_nodes", 150),
    )


def resolve_device(cfg: DictConfig) -> torch.device:
    """Resolve the device from config."""
    if cfg.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg.device)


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

        # Add pooling regularization losses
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


@torch.no_grad()
def run_analysis(
    model: HierarchicalGNN,
    loader: DataLoader,
    device: torch.device,
    cfg: DictConfig,
) -> dict:
    """Run the full analysis suite on trained model.

    Processes graphs individually (batch_size=1) to avoid padding artifacts
    in the hierarchy extraction. This is critical for dense pooling methods
    (DiffPool, MinCutPool, LocalityConstrained) where batched dense tensors
    include padding that contaminates gamma and RP defect measurements.
    """
    from gamma_gnn.analysis.gamma import compute_gamma
    from gamma_gnn.analysis.rp_defect import compute_rp_defect
    from gamma_gnn.analysis.spectral import (
        compute_commutator_norm,
        spectral_analysis,
    )

    model.eval()
    results = {"graphs": []}
    n_analyzed = 0
    max_graphs = cfg.analysis.n_analysis_graphs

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

    # Analyze each graph individually — no padding, clean measurements
    for graph in graphs:
        graph = graph.to(device)
        try:
            _, levels = model.extract_hierarchy(graph.x, graph.edge_index)
        except Exception as e:
            logger.warning(f"extract_hierarchy failed (n={graph.x.shape[0]}): {e}")
            continue

        for i, level in enumerate(levels):
            graph_result = {
                "pool_level": i,
                "n_fine": level.n_fine,
                "n_coarse": level.n_coarse,
            }

            if cfg.analysis.compute_gamma:
                try:
                    gamma_res = compute_gamma(level.L_fine, level.R)
                    graph_result["gamma"] = gamma_res.gamma
                    graph_result["spectrum_ker_R"] = gamma_res.spectrum_ker_R.tolist()
                except Exception as e:
                    logger.warning(f"Gamma computation failed: {e}")

            if cfg.analysis.compute_rp_defect:
                try:
                    rp_res = compute_rp_defect(level.R, level.P)
                    graph_result["rp_defect_operator"] = rp_res.delta_operator
                    graph_result["rp_defect_frobenius"] = rp_res.delta_frobenius
                    graph_result["rp_spectral_radius"] = rp_res.spectral_radius
                except Exception as e:
                    logger.warning(f"RP defect failed: {e}")

            if cfg.analysis.compute_commutator:
                try:
                    comm = compute_commutator_norm(level.L_fine, level.P, level.R)
                    graph_result["commutator_norm"] = comm
                except Exception as e:
                    logger.warning(f"Commutator computation failed: {e}")

            if cfg.analysis.compute_spectral:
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

    # Compute summary statistics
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

    # Map old node indices to 0..n-1
    mapping = torch.zeros(node_mask.shape[0], dtype=torch.long, device=edge_index.device)
    mapping[node_indices] = torch.arange(node_indices.shape[0], device=edge_index.device)
    return mapping[sub_edges]


def init_wandb(cfg: DictConfig) -> object | None:
    """Initialize wandb if configured. Returns the wandb run or None."""
    if cfg.logging.backend != "wandb":
        return None

    try:
        import wandb

        run = wandb.init(
            project=cfg.logging.project,
            entity=cfg.logging.entity,
            config=OmegaConf.to_container(cfg, resolve=True),
            tags=list(cfg.logging.tags) if cfg.logging.tags else [],
        )
        return run
    except Exception as e:
        logger.warning(f"wandb init failed: {e}. Continuing without wandb.")
        return None


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> float:
    """Main training entry point."""
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    seed_everything(cfg.seed)
    device = resolve_device(cfg)
    logger.info(f"Using device: {device}")

    # Load data
    train_loader, val_loader, test_loader, dataset_info = load_tu_dataset(
        name=cfg.dataset.name,
        root=cfg.dataset.root,
        train_ratio=cfg.dataset.train_ratio,
        val_ratio=cfg.dataset.val_ratio,
        batch_size=cfg.experiment.training.batch_size,
        seed=cfg.seed,
    )
    logger.info(f"Dataset: {dataset_info}")

    # Build model
    model = build_model(cfg, dataset_info).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model: {n_params:,} parameters")

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.experiment.training.lr,
        weight_decay=cfg.experiment.training.weight_decay,
    )

    # Logging
    wandb_run = init_wandb(cfg)

    # Gamma tracker
    tracker = GammaTracker(
        compute_every=cfg.analysis.track_gamma_every,
        n_graphs=min(10, dataset_info["num_train"]),
        wandb_run=wandb_run,
    )

    # Training loop
    best_val_acc = 0.0
    patience_counter = 0
    patience = cfg.experiment.training.patience

    for epoch in range(cfg.experiment.training.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, device)

        # Log metrics
        if wandb_run:
            wandb_run.log(
                {
                    "train/loss": train_loss,
                    "val/loss": val_loss,
                    "val/accuracy": val_acc,
                },
                step=epoch,
            )

        if epoch % 10 == 0:
            logger.info(
                f"Epoch {epoch}: train_loss={train_loss:.4f}, "
                f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
            )

        # Gamma tracking
        tracker.on_epoch_end(model, train_loader, epoch)

        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), "model.pt")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    # Load best model
    model.load_state_dict(torch.load("model.pt", weights_only=True))

    # Final evaluation
    test_loss, test_acc = evaluate(model, test_loader, device)
    logger.info(f"Test accuracy: {test_acc:.4f}")

    # Run analysis on test set
    logger.info("Running analysis suite...")
    analysis_results = run_analysis(model, test_loader, device, cfg)

    # Save results
    save_results(analysis_results, "analysis/results.json")

    if tracker.history.entries:
        save_results(tracker.history.to_dict(), "analysis/gamma_tracking.json")

    save_results(
        {
            "test_accuracy": test_acc,
            "test_loss": test_loss,
            "best_val_accuracy": best_val_acc,
            "n_params": n_params,
            "dataset": dataset_info,
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
        "metrics.json",
    )

    if wandb_run:
        wandb_run.log({"test/accuracy": test_acc, "test/loss": test_loss})
        wandb_run.finish()

    logger.info(f"Results saved to {Path('.').resolve()}")
    return test_acc


if __name__ == "__main__":
    main()
