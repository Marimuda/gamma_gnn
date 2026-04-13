r"""Spectral analysis of hierarchical operators.

Analyzes the eigenvalue structure of fine-level, coarse-level, and restricted
operators to understand how well a pooling hierarchy preserves spectral information.

This addresses multiple thesis gaps:
- Gap 2 (no e^{-tL}): spectral analysis reveals whether K message-passing
  steps approximate the semigroup's spectral decay.
- Gap 3 (non-self-adjoint): symmetric/skew decomposition quantifies departure
  from self-adjointness, connecting to Chapter 9's gamma-kappa stability.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import torch
from torch import Tensor


@dataclass
class SpectralResult:
    """Result of spectral analysis of a hierarchical operator pair.

    Attributes:
        eigenvalues_fine: Eigenvalues of L_fine, sorted ascending.
        eigenvalues_coarse: Eigenvalues of L_coarse, sorted ascending.
        eigenvalues_eliminated: Eigenvalues of L restricted to ker(R),
            sorted ascending. The smallest of these is gamma.
        spectral_mapping_error: For each coarse eigenvalue, the distance
            to the nearest fine eigenvalue. Measures how well the coarse
            operator approximates the fine operator's low-frequency spectrum.
        commutator_norm: ||[L, PR]|| / ||L||. Normalized commutator norm.
            Zero iff L and the projector PR commute (spectral coarsening).
        symmetry_defect: ||(L - L^T)/2|| / ||L||. Zero for self-adjoint L.
        skew_norm: ||(L - L^T)/2||. Norm of the skew-symmetric part.
            Connects to Chapter 9's kappa parameter.
        condition_number: Condition number of L_fine (ratio of largest
            to smallest nonzero eigenvalue).
    """

    eigenvalues_fine: np.ndarray = field(default_factory=lambda: np.array([]))
    eigenvalues_coarse: np.ndarray = field(default_factory=lambda: np.array([]))
    eigenvalues_eliminated: np.ndarray = field(default_factory=lambda: np.array([]))
    spectral_mapping_error: np.ndarray = field(default_factory=lambda: np.array([]))
    commutator_norm: float = 0.0
    symmetry_defect: float = 0.0
    skew_norm: float = 0.0
    condition_number: float = 0.0


def spectral_analysis(
    L_fine: Tensor | np.ndarray | sp.spmatrix,
    L_coarse: Tensor | np.ndarray | sp.spmatrix,
    R: Tensor | np.ndarray | sp.spmatrix,
    P: Tensor | np.ndarray | sp.spmatrix,
) -> SpectralResult:
    """Full spectral analysis of a hierarchical operator pair.

    Computes eigenvalue spectra of fine, coarse, and restricted operators,
    commutator norms, and self-adjointness diagnostics.

    Args:
        L_fine: Fine-level operator, shape (n_fine, n_fine).
        L_coarse: Coarse-level operator, shape (n_coarse, n_coarse).
        R: Restriction operator, shape (n_coarse, n_fine).
        P: Prolongation operator, shape (n_fine, n_coarse).

    Returns:
        SpectralResult with all computed spectral diagnostics.
    """
    L_f = _to_dense(L_fine)
    L_c = _to_dense(L_coarse)
    R_np = _to_dense(R)
    P_np = _to_dense(P)

    # Eigenvalues of fine operator
    eig_fine = _eigenvalues(L_f)

    # Eigenvalues of coarse operator
    eig_coarse = _eigenvalues(L_c)

    # Eigenvalues of L restricted to ker(R)
    eig_eliminated = _eigenvalues_on_kernel(L_f, R_np)

    # Spectral mapping quality
    mapping_error = _spectral_mapping_error(eig_fine, eig_coarse)

    # Commutator norm
    comm_norm = _commutator_norm(L_f, P_np, R_np)

    # Self-adjointness analysis
    sym_defect, skew_n = _symmetry_analysis(L_f)

    # Condition number (using nonzero eigenvalues)
    nonzero = np.abs(eig_fine) > 1e-10 * np.max(np.abs(eig_fine))
    if np.any(nonzero):
        eig_nz = np.abs(eig_fine[nonzero])
        cond = float(np.max(eig_nz) / np.min(eig_nz))
    else:
        cond = float("inf")

    return SpectralResult(
        eigenvalues_fine=eig_fine,
        eigenvalues_coarse=eig_coarse,
        eigenvalues_eliminated=eig_eliminated,
        spectral_mapping_error=mapping_error,
        commutator_norm=comm_norm,
        symmetry_defect=sym_defect,
        skew_norm=skew_n,
        condition_number=cond,
    )


def compute_commutator_norm(
    L: Tensor | np.ndarray | sp.spmatrix,
    P: Tensor | np.ndarray | sp.spmatrix,
    R: Tensor | np.ndarray | sp.spmatrix,
    normalized: bool = True,
) -> float:
    """Compute the commutator norm ||[L, PR]||.

    The commutator [L, PR] = L @ PR - PR @ L measures how far L is from
    commuting with the projector PR. When this is zero, L and the coarsening
    commute (spectral coarsening is exact). The thesis's error bounds depend
    on this quantity (epsilon in the three-factor diagnostic).

    Args:
        L: Operator matrix, shape (n, n).
        P: Prolongation, shape (n, m).
        R: Restriction, shape (m, n).
        normalized: If True, return ||[L, PR]|| / ||L||. If False, return raw norm.

    Returns:
        Commutator norm (normalized or raw).
    """
    return _commutator_norm(_to_dense(L), _to_dense(P), _to_dense(R), normalized)


def compute_symmetry_defect(
    L: Tensor | np.ndarray | sp.spmatrix,
) -> tuple[float, float]:
    """Compute the symmetry defect of an operator.

    Decomposes L = S + K where S = (L + L^T)/2 (symmetric part) and
    K = (L - L^T)/2 (skew-symmetric part).

    Returns:
        Tuple of (symmetry_defect, skew_norm) where:
            symmetry_defect = ||K|| / ||L|| (relative skew-symmetric content)
            skew_norm = ||K|| (absolute skew-symmetric norm)
    """
    return _symmetry_analysis(_to_dense(L))


def _eigenvalues(M: np.ndarray) -> np.ndarray:
    """Compute eigenvalues of a matrix, handling symmetric and general cases."""
    sym_defect = la.norm(M - M.T, ord="fro")
    sym_scale = la.norm(M, ord="fro")

    if sym_scale > 0 and sym_defect / sym_scale < 1e-10:
        # Symmetric — use eigh for real eigenvalues
        M_sym = 0.5 * (M + M.T)
        evals = la.eigvalsh(M_sym)
    else:
        # General — eigenvalues may be complex
        evals = la.eigvals(M)
        # Sort by real part
        idx = np.argsort(evals.real)
        evals = evals[idx]
    return evals


def _eigenvalues_on_kernel(L: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Eigenvalues of L restricted to ker(R)."""
    U, s, Vt = la.svd(R, full_matrices=True)
    tol = max(R.shape) * np.finfo(R.dtype).eps * s[0] if len(s) > 0 else 0.0
    rank = np.sum(s > tol)
    ker_basis = Vt[rank:].T

    if ker_basis.shape[1] == 0:
        return np.array([])

    L_restricted = ker_basis.T @ L @ ker_basis
    L_restricted = 0.5 * (L_restricted + L_restricted.T)
    return la.eigvalsh(L_restricted)


def _spectral_mapping_error(eig_fine: np.ndarray, eig_coarse: np.ndarray) -> np.ndarray:
    """For each coarse eigenvalue, distance to nearest fine eigenvalue.

    Measures how well the coarse operator approximates the low-frequency
    part of the fine operator's spectrum.
    """
    if len(eig_coarse) == 0 or len(eig_fine) == 0:
        return np.array([])

    eig_f_real = eig_fine.real
    eig_c_real = eig_coarse.real

    errors = np.array([
        float(np.min(np.abs(eig_f_real - ec)))
        for ec in eig_c_real
    ])
    return errors


def _commutator_norm(
    L: np.ndarray,
    P: np.ndarray,
    R: np.ndarray,
    normalized: bool = True,
) -> float:
    """||[L, PR]|| / ||L||."""
    PR = P @ R
    commutator = L @ PR - PR @ L
    comm_norm = la.norm(commutator, ord=2)
    if normalized:
        L_norm = la.norm(L, ord=2)
        return float(comm_norm / L_norm) if L_norm > 0 else 0.0
    return float(comm_norm)


def _symmetry_analysis(L: np.ndarray) -> tuple[float, float]:
    """Compute symmetry defect and skew norm."""
    K = 0.5 * (L - L.T)  # skew-symmetric part
    skew_norm = float(la.norm(K, ord=2))
    L_norm = float(la.norm(L, ord=2))
    sym_defect = skew_norm / L_norm if L_norm > 0 else 0.0
    return sym_defect, skew_norm


def _to_dense(x: Tensor | np.ndarray | sp.spmatrix) -> np.ndarray:
    """Convert to dense numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    if sp.issparse(x):
        return x.toarray()
    return np.asarray(x)
