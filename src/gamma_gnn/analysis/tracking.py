"""Gamma tracking during training.

Computes gamma, RP defect, and spectral diagnostics at regular intervals
during training and logs them. This addresses Gap 5 from the thesis:
gamma is not directly computable for learned operators, but we can track
a surrogate across epochs to observe how pooling quality evolves.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import torch
from torch_geometric.data import DataLoader

from gamma_gnn.analysis.gamma import GammaResult, compute_gamma
from gamma_gnn.analysis.rp_defect import RPDefectResult, compute_rp_defect
from gamma_gnn.analysis.spectral import compute_commutator_norm
from gamma_gnn.models.base import AnalyzableGNN

logger = logging.getLogger(__name__)


@dataclass
class EpochDiagnostics:
    """Diagnostics computed at a single epoch."""

    epoch: int
    gamma_mean: float = 0.0
    gamma_std: float = 0.0
    gamma_min: float = 0.0
    rp_defect_mean: float = 0.0
    rp_defect_std: float = 0.0
    commutator_mean: float = 0.0
    n_graphs_analyzed: int = 0


@dataclass
class TrackingHistory:
    """Full history of gamma tracking across training."""

    entries: list[EpochDiagnostics] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "epochs": [e.epoch for e in self.entries],
            "gamma_mean": [e.gamma_mean for e in self.entries],
            "gamma_std": [e.gamma_std for e in self.entries],
            "gamma_min": [e.gamma_min for e in self.entries],
            "rp_defect_mean": [e.rp_defect_mean for e in self.entries],
            "rp_defect_std": [e.rp_defect_std for e in self.entries],
            "commutator_mean": [e.commutator_mean for e in self.entries],
        }


class GammaTracker:
    """Tracks gamma and related diagnostics during training.

    Call on_epoch_end() at regular intervals to compute and log diagnostics.

    Args:
        compute_every: Compute diagnostics every N epochs. 0 disables tracking.
        n_graphs: Number of graphs to analyze per computation.
        wandb_run: Optional wandb run object for logging. If None, only stores locally.
    """

    def __init__(
        self,
        compute_every: int = 5,
        n_graphs: int = 10,
        wandb_run=None,
    ) -> None:
        self.compute_every = compute_every
        self.n_graphs = n_graphs
        self.wandb_run = wandb_run
        self.history = TrackingHistory()

    def should_compute(self, epoch: int) -> bool:
        """Whether to compute diagnostics at this epoch."""
        if self.compute_every <= 0:
            return False
        return epoch % self.compute_every == 0

    @torch.no_grad()
    def on_epoch_end(
        self,
        model: AnalyzableGNN,
        dataloader: DataLoader,
        epoch: int,
    ) -> EpochDiagnostics | None:
        """Compute diagnostics if this is a tracking epoch.

        Args:
            model: The model being trained.
            dataloader: Data loader to sample graphs from.
            epoch: Current epoch number.

        Returns:
            EpochDiagnostics if computed, None if skipped.
        """
        if not self.should_compute(epoch):
            return None

        model.eval()
        gammas = []
        rp_defects = []
        commutators = []
        n_analyzed = 0

        device = next(model.parameters()).device

        # Process individual graphs to avoid padding artifacts
        for batch in dataloader:
            if n_analyzed >= self.n_graphs:
                break

            batch = batch.to(device)
            n_graphs_in_batch = batch.num_graphs if hasattr(batch, "num_graphs") else 1

            for gi in range(min(n_graphs_in_batch, self.n_graphs - n_analyzed)):
                # Extract single graph
                if hasattr(batch, "batch"):
                    mask = batch.batch == gi
                    x_i = batch.x[mask]
                    node_idx = mask.nonzero(as_tuple=True)[0]
                    edge_mask = mask[batch.edge_index[0]] & mask[batch.edge_index[1]]
                    ei_i = batch.edge_index[:, edge_mask]
                    mapping = torch.zeros(mask.shape[0], dtype=torch.long, device=device)
                    mapping[node_idx] = torch.arange(node_idx.shape[0], device=device)
                    ei_i = mapping[ei_i]
                else:
                    x_i = batch.x
                    ei_i = batch.edge_index

                try:
                    _, levels = model.extract_hierarchy(x_i, ei_i)
                except Exception as e:
                    logger.warning(f"extract_hierarchy failed at epoch {epoch}: {e}")
                    continue

                for level in levels:
                    try:
                        gamma_result = compute_gamma(level.L_fine, level.R)
                        if gamma_result.gamma != float("inf"):
                            gammas.append(gamma_result.gamma)
                    except Exception:
                        pass

                    try:
                        rp_result = compute_rp_defect(level.R, level.P)
                        rp_defects.append(rp_result.delta_operator)
                    except Exception:
                        pass

                    try:
                        comm = compute_commutator_norm(level.L_fine, level.P, level.R)
                        commutators.append(comm)
                    except Exception:
                        pass

                n_analyzed += 1

        model.train()

        if not gammas:
            logger.warning(f"No valid gamma values at epoch {epoch}")
            return None

        import numpy as np

        diag = EpochDiagnostics(
            epoch=epoch,
            gamma_mean=float(np.mean(gammas)),
            gamma_std=float(np.std(gammas)),
            gamma_min=float(np.min(gammas)),
            rp_defect_mean=float(np.mean(rp_defects)) if rp_defects else 0.0,
            rp_defect_std=float(np.std(rp_defects)) if rp_defects else 0.0,
            commutator_mean=float(np.mean(commutators)) if commutators else 0.0,
            n_graphs_analyzed=n_analyzed,
        )

        self.history.entries.append(diag)
        self._log(diag)

        logger.info(
            f"Epoch {epoch}: gamma={diag.gamma_mean:.4f}±{diag.gamma_std:.4f} "
            f"(min={diag.gamma_min:.4f}), RP_defect={diag.rp_defect_mean:.4f}, "
            f"commutator={diag.commutator_mean:.4f}"
        )

        return diag

    def _log(self, diag: EpochDiagnostics) -> None:
        """Log diagnostics to wandb if available."""
        if self.wandb_run is None:
            return

        self.wandb_run.log(
            {
                "gamma/mean": diag.gamma_mean,
                "gamma/std": diag.gamma_std,
                "gamma/min": diag.gamma_min,
                "rp_defect/mean": diag.rp_defect_mean,
                "commutator/mean": diag.commutator_mean,
            },
            step=diag.epoch,
        )
