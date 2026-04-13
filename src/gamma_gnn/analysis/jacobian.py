r"""Jacobian linearization of message-passing layers.

The thesis framework analyzes operators L acting on node features. In real
GNNs, the "operator" is a nonlinear, input-dependent message-passing function:

    h^{(k+1)} = MP(h^{(k)}, edge_index)

This module computes the effective linear operator at a given input via the
Jacobian:

    L_eff(x) = J_MP(x) = d MP / d x |_{x}

This addresses Gap 1 from the thesis notes: "The operator in a GNN is not L."
The Jacobian is a concrete matrix that the thesis's spectral analysis (gamma
computation, commutator norms, etc.) can operate on.

Two representations are provided:
- **Full Jacobian**: shape (n*f_out, n*f_in) — the complete derivative.
- **Spatial operator**: shape (n, n) — the node-to-node influence matrix,
  obtained by summing the squared Frobenius norms of the per-channel blocks.
  This captures "how much does node j influence node i" regardless of channel.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor, nn


@dataclass
class JacobianResult:
    """Result of Jacobian computation for a message-passing layer.

    Attributes:
        spatial_operator: Node-to-node influence matrix, shape (n, n).
            Entry [i,j] = ||dMP_i/dx_j||_F, the Frobenius norm of the
            (f_out, f_in) block measuring how much node j's features
            affect node i's output. This is the "effective L" for spectral
            analysis.
        eigenvalues: Eigenvalues of the spatial operator, sorted ascending.
        symmetry_defect: ||K|| / ||S+K|| where S is symmetric part, K skew.
            Zero for self-adjoint operators.
        spectral_radius: Largest absolute eigenvalue.
        laplacian_correlation: Pearson correlation between the spatial
            operator's entries and the graph Laplacian's entries. High
            correlation means the GNN's effective operator is Laplacian-like.
        n_nodes: Number of nodes.
        in_channels: Input feature dimension.
        out_channels: Output feature dimension.
    """

    spatial_operator: np.ndarray = field(default_factory=lambda: np.array([]))
    eigenvalues: np.ndarray = field(default_factory=lambda: np.array([]))
    symmetry_defect: float = 0.0
    spectral_radius: float = 0.0
    laplacian_correlation: float = 0.0
    n_nodes: int = 0
    in_channels: int = 0
    out_channels: int = 0


@torch.no_grad()
def compute_jacobian(
    layer: nn.Module,
    x: Tensor,
    edge_index: Tensor,
    graph_laplacian: Tensor | None = None,
) -> JacobianResult:
    """Compute the Jacobian of a message-passing layer and extract the spatial operator.

    Args:
        layer: A PyG message-passing layer (GCNConv, GATConv, DenseSAGEConv, etc.).
        x: Node features, shape (n, f_in).
        edge_index: Graph connectivity, shape (2, E).
        graph_laplacian: Optional graph Laplacian for correlation analysis,
            shape (n, n).

    Returns:
        JacobianResult with spatial operator, spectrum, and diagnostics.
    """
    n, f_in = x.shape
    x_detached = x.detach().clone()

    # Compute full Jacobian via autograd
    # We need grad enabled inside this function even though the outer context is no_grad
    with torch.enable_grad():
        x_input = x_detached.requires_grad_(True)

        def mp_fn(x_flat: Tensor) -> Tensor:
            x_2d = x_flat.reshape(n, f_in)
            out = layer(x_2d, edge_index)
            return out.reshape(-1)

        full_jacobian = torch.autograd.functional.jacobian(
            mp_fn,
            x_input.reshape(-1),
        )  # (n*f_out, n*f_in)

    f_out = full_jacobian.shape[0] // n

    # Extract spatial operator: node-to-node influence
    # J has block structure: J[i*f_out:(i+1)*f_out, j*f_in:(j+1)*f_in] is the
    # (f_out, f_in) block for node i ← node j influence
    spatial_op = torch.zeros(n, n, device=x.device)
    for i in range(n):
        for j in range(n):
            block = full_jacobian[i * f_out : (i + 1) * f_out, j * f_in : (j + 1) * f_in]
            spatial_op[i, j] = block.norm()  # Frobenius norm of block

    spatial_np = spatial_op.cpu().numpy()

    # Eigenvalue analysis
    sym_part = 0.5 * (spatial_np + spatial_np.T)
    eigenvalues = np.linalg.eigvalsh(sym_part)

    # Symmetry defect
    skew_part = 0.5 * (spatial_np - spatial_np.T)
    skew_norm = np.linalg.norm(skew_part, ord=2)
    total_norm = np.linalg.norm(spatial_np, ord=2)
    sym_defect = float(skew_norm / total_norm) if total_norm > 0 else 0.0

    spectral_radius = float(np.max(np.abs(eigenvalues)))

    # Correlation with graph Laplacian
    laplacian_corr = 0.0
    if graph_laplacian is not None:
        L_np = (
            graph_laplacian.detach().cpu().numpy()
            if isinstance(graph_laplacian, Tensor)
            else graph_laplacian
        )
        # Correlation between off-diagonal entries (structure comparison)
        mask = ~np.eye(n, dtype=bool)
        if mask.sum() > 0:
            s_flat = spatial_np[mask]
            l_flat = L_np[mask]
            if np.std(s_flat) > 0 and np.std(l_flat) > 0:
                laplacian_corr = float(np.corrcoef(s_flat, l_flat)[0, 1])

    return JacobianResult(
        spatial_operator=spatial_np,
        eigenvalues=eigenvalues,
        symmetry_defect=sym_defect,
        spectral_radius=spectral_radius,
        laplacian_correlation=laplacian_corr,
        n_nodes=n,
        in_channels=f_in,
        out_channels=f_out,
    )


@torch.no_grad()
def compute_jacobian_spectrum_batch(
    layer: nn.Module,
    xs: list[Tensor],
    edge_indices: list[Tensor],
) -> dict:
    """Compute Jacobian spatial operator spectrum across multiple graphs.

    Useful for understanding the distributional properties of the effective
    operator across a dataset.

    Args:
        layer: A message-passing layer.
        xs: List of node feature tensors.
        edge_indices: List of edge index tensors (same length as xs).

    Returns:
        Dict with 'spectral_radii', 'symmetry_defects', 'eigenvalue_ranges'.
    """
    spectral_radii = []
    sym_defects = []
    eig_mins = []
    eig_maxs = []

    for x, ei in zip(xs, edge_indices):
        result = compute_jacobian(layer, x, ei)
        spectral_radii.append(result.spectral_radius)
        sym_defects.append(result.symmetry_defect)
        if len(result.eigenvalues) > 0:
            eig_mins.append(float(result.eigenvalues[0]))
            eig_maxs.append(float(result.eigenvalues[-1]))

    return {
        "spectral_radii": spectral_radii,
        "symmetry_defects": sym_defects,
        "eigenvalue_mins": eig_mins,
        "eigenvalue_maxs": eig_maxs,
        "spectral_radius_mean": float(np.mean(spectral_radii)) if spectral_radii else 0.0,
        "symmetry_defect_mean": float(np.mean(sym_defects)) if sym_defects else 0.0,
    }
