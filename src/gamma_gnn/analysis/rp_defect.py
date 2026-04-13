r"""RP defect measurement for real pooling operators.

The thesis framework assumes RP = I (exact left-inverse): applying pooling
then unpooling on the coarse space recovers the coarse representation exactly.
Real pooling operators violate this. This module measures the defect:

    delta_RP = ||RP - I_coarse||

and decomposes it to understand which coarse modes are poorly preserved.

A large RP defect means the pooling/unpooling cycle loses information even
in the coarse space, introducing error independent of the fine-to-coarse
projection quality.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import torch
from torch import Tensor


@dataclass
class RPDefectResult:
    """Result of RP defect analysis.

    Attributes:
        delta_operator: ||RP - I|| in operator (spectral) norm.
        delta_frobenius: ||RP - I|| in Frobenius norm.
        eigenvalues_RP: Eigenvalues of RP. If RP = I exactly, all are 1.
            Deviations from 1 indicate how the pooling/unpooling cycle
            distorts each mode of the coarse space.
        spectral_radius: Spectral radius of RP (largest |eigenvalue|).
            Should be close to 1 for well-behaved pooling.
        rank_R: Rank of R.
        rank_P: Rank of P.
        n_fine: Number of fine-level nodes.
        n_coarse: Number of coarse-level nodes.
    """

    delta_operator: float
    delta_frobenius: float
    eigenvalues_RP: np.ndarray = field(default_factory=lambda: np.array([]))
    spectral_radius: float = 0.0
    rank_R: int = 0
    rank_P: int = 0
    n_fine: int = 0
    n_coarse: int = 0


def compute_rp_defect(
    R: Tensor | np.ndarray | sp.spmatrix,
    P: Tensor | np.ndarray | sp.spmatrix,
) -> RPDefectResult:
    """Compute the RP defect: how far RP is from the identity.

    For the thesis's framework to apply, we need RP ≈ I on the coarse space.
    This function measures the deviation and provides a spectral decomposition
    of the defect.

    Args:
        R: Restriction operator, shape (n_coarse, n_fine).
        P: Prolongation operator, shape (n_fine, n_coarse).

    Returns:
        RPDefectResult with norms, eigenvalue decomposition, and rank info.
    """
    R_np = _to_dense(R)
    P_np = _to_dense(P)

    n_coarse, n_fine = R_np.shape

    RP = R_np @ P_np
    I_coarse = np.eye(n_coarse)
    defect = RP - I_coarse

    delta_operator = float(la.norm(defect, ord=2))
    delta_frobenius = float(la.norm(defect, ord="fro"))

    eigenvalues_RP = la.eigvals(RP)
    spectral_radius = float(np.max(np.abs(eigenvalues_RP)))

    tol_R = max(R_np.shape) * np.finfo(R_np.dtype).eps * la.norm(R_np, ord=2)
    tol_P = max(P_np.shape) * np.finfo(P_np.dtype).eps * la.norm(P_np, ord=2)
    rank_R = int(np.linalg.matrix_rank(R_np, tol=tol_R))
    rank_P = int(np.linalg.matrix_rank(P_np, tol=tol_P))

    return RPDefectResult(
        delta_operator=delta_operator,
        delta_frobenius=delta_frobenius,
        eigenvalues_RP=eigenvalues_RP,
        spectral_radius=spectral_radius,
        rank_R=rank_R,
        rank_P=rank_P,
        n_fine=n_fine,
        n_coarse=n_coarse,
    )


def compute_pr_defect(
    P: Tensor | np.ndarray | sp.spmatrix,
    R: Tensor | np.ndarray | sp.spmatrix,
) -> float:
    r"""Compute ||PR - \Pi|| where \Pi is the orthogonal projector onto range(P).

    PR is the fine-level operator that projects onto the coarse space and
    back. If P has full column rank, \Pi = P(P^T P)^{-1} P^T. The defect
    ||PR - \Pi|| measures how well R acts as the left-inverse of P on
    the fine space.

    This is a complementary diagnostic to compute_rp_defect: RP defect
    measures distortion in the coarse space, while PR defect measures
    how well the round-trip preserves fine-level vectors in range(P).

    Args:
        P: Prolongation operator, shape (n_fine, n_coarse).
        R: Restriction operator, shape (n_coarse, n_fine).

    Returns:
        ||PR - Pi|| in operator norm.
    """
    P_np = _to_dense(P)
    R_np = _to_dense(R)

    PR = P_np @ R_np

    # Orthogonal projector onto range(P)
    Q, _ = la.qr(P_np, mode="economic")
    Pi = Q @ Q.T

    return float(la.norm(PR - Pi, ord=2))


def _to_dense(x: Tensor | np.ndarray | sp.spmatrix) -> np.ndarray:
    """Convert to dense numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    if sp.issparse(x):
        return x.toarray()
    return np.asarray(x)
