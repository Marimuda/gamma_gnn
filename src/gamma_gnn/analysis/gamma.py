r"""Gamma (elimination gap) computation for real pooling operators.

The elimination gap is the central invariant of gamma-feasibility theory:

    gamma = min_{v in ker(R)} <Lv, v> / ||v||^2

This is the smallest eigenvalue of the operator L restricted to the kernel
of the restriction operator R. It controls how fast eliminated modes (those
lost during pooling) decay under the operator's dynamics.

The thesis proves (Chapter 3, gamma-dichotomy theorem):
    - gamma >= c * h^{-2}  =>  O(h^2) consistency (feasible)
    - gamma <  c * h^{-2}  =>  O(1) error floor (infeasible)

This module computes gamma for real pooling operators extracted from trained
GNNs, bridging the theoretical quantity to practice.

Methods:
    - "eigenvalue": Full eigendecomposition of L restricted to ker(R).
      Exact but O(n^3). Suitable for small/medium graphs.
    - "inverse_iteration": Iterative computation of the smallest eigenvalue
      of L restricted to ker(R). More efficient for large graphs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
from torch import Tensor


@dataclass
class GammaResult:
    """Result of gamma computation.

    Attributes:
        gamma: The elimination gap (smallest eigenvalue of L on ker(R)).
        gamma_h2: Normalized gamma * h^2. Should be >= ~2.0 for feasibility.
        h: Mesh spacing used for normalization. If not provided, set to 0.
        witness_vector: The eigenvector achieving the minimum (the most
            problematic eliminated mode). Shape (n_fine,).
        spectrum_ker_R: All eigenvalues of L restricted to ker(R), sorted ascending.
            The full spectrum of eliminated modes.
        method: Which computation method was used.
    """

    gamma: float
    gamma_h2: float = 0.0
    h: float = 0.0
    witness_vector: np.ndarray = field(default_factory=lambda: np.array([]))
    spectrum_ker_R: np.ndarray = field(default_factory=lambda: np.array([]))
    method: str = ""


def compute_gamma(
    L: Tensor | np.ndarray | sp.spmatrix,
    R: Tensor | np.ndarray | sp.spmatrix,
    h: float = 0.0,
    method: str = "eigenvalue",
    k: int = 10,
) -> GammaResult:
    """Compute the elimination gap gamma for an operator L and restriction R.

    gamma = min_{v in ker(R)} <Lv, v> / ||v||^2

    This is equivalent to the smallest eigenvalue of L restricted to ker(R),
    computed by projecting L onto an orthonormal basis of ker(R).

    Args:
        L: Operator matrix (graph Laplacian, Jacobian, etc.).
            Shape (n, n). Can be torch Tensor, numpy array, or scipy sparse.
        R: Restriction (pooling) operator mapping fine to coarse.
            Shape (m, n) where m < n.
        h: Mesh spacing for normalization. If > 0, gamma_h2 = gamma * h^2
            is computed. Useful for checking the feasibility condition
            gamma * h^2 >= c.
        method: Computation method.
            "eigenvalue" — full eigendecomposition of L on ker(R). Exact.
            "inverse_iteration" — iterative, for larger problems. Computes
                only the k smallest eigenvalues.
        k: Number of eigenvalues to compute when method="inverse_iteration".

    Returns:
        GammaResult with gamma, witness vector, and spectrum of eliminated modes.
    """
    L_np = _to_numpy(L)
    R_np = _to_numpy(R)

    # Compute orthonormal basis for ker(R)
    ker_R = _kernel_basis(R_np)

    if ker_R.shape[1] == 0:
        return GammaResult(
            gamma=float("inf"),
            gamma_h2=float("inf") if h > 0 else 0.0,
            h=h,
            method=method,
        )

    if method == "eigenvalue":
        result = _gamma_eigenvalue(L_np, ker_R, h)
    elif method == "inverse_iteration":
        result = _gamma_inverse_iteration(L_np, ker_R, h, k)
    else:
        raise ValueError(f"Unknown method: {method!r}. Use 'eigenvalue' or 'inverse_iteration'.")

    result.method = method
    return result


def compute_gamma_batch(
    Ls: list[Tensor | np.ndarray],
    Rs: list[Tensor | np.ndarray],
    h: float = 0.0,
    method: str = "eigenvalue",
) -> list[GammaResult]:
    """Compute gamma for a batch of (L, R) pairs.

    Useful for computing gamma across multiple graphs in a dataset or
    across multiple samples to get distributional statistics.

    Args:
        Ls: List of operator matrices.
        Rs: List of restriction operators (same length as Ls).
        h: Mesh spacing for normalization.
        method: Computation method (see compute_gamma).

    Returns:
        List of GammaResult, one per (L, R) pair.
    """
    if len(Ls) != len(Rs):
        raise ValueError(f"Ls and Rs must have same length, got {len(Ls)} and {len(Rs)}")

    return [compute_gamma(L, R, h=h, method=method) for L, R in zip(Ls, Rs)]


def _kernel_basis(R: np.ndarray) -> np.ndarray:
    """Compute an orthonormal basis for ker(R) via SVD.

    Args:
        R: Matrix of shape (m, n).

    Returns:
        Orthonormal basis for ker(R), shape (n, dim_ker).
        Columns are the right singular vectors corresponding to zero
        singular values (below tolerance).
    """
    if sp.issparse(R):
        R = R.toarray()

    U, s, Vt = la.svd(R, full_matrices=True)
    tol = max(R.shape) * np.finfo(R.dtype).eps * s[0] if len(s) > 0 else 0.0
    rank = np.sum(s > tol)
    ker_basis = Vt[rank:].T  # shape (n, n - rank)
    return ker_basis


def _gamma_eigenvalue(
    L: np.ndarray,
    ker_R: np.ndarray,
    h: float,
) -> GammaResult:
    """Exact gamma via full eigendecomposition of L restricted to ker(R).

    Projects L onto ker(R): L_restricted = ker_R^T @ L @ ker_R,
    then computes all eigenvalues.
    """
    if sp.issparse(L):
        L_restricted = ker_R.T @ (L @ ker_R)
    else:
        L_restricted = ker_R.T @ L @ ker_R

    # Symmetrize to handle numerical asymmetry
    L_restricted = 0.5 * (L_restricted + L_restricted.T)

    eigenvalues, eigenvectors = la.eigh(L_restricted)

    gamma = float(eigenvalues[0])
    witness_in_ker = eigenvectors[:, 0]
    witness_full = ker_R @ witness_in_ker

    return GammaResult(
        gamma=gamma,
        gamma_h2=gamma * h * h if h > 0 else 0.0,
        h=h,
        witness_vector=witness_full,
        spectrum_ker_R=eigenvalues,
    )


def _gamma_inverse_iteration(
    L: np.ndarray,
    ker_R: np.ndarray,
    h: float,
    k: int,
) -> GammaResult:
    """Gamma via iterative eigenvalue computation (Lanczos on restricted operator).

    More efficient for large problems where full eigendecomposition is expensive.
    Computes only the k smallest eigenvalues.
    """
    if sp.issparse(L):
        L_restricted = ker_R.T @ (L @ ker_R)
    else:
        L_restricted = ker_R.T @ L @ ker_R

    L_restricted = 0.5 * (L_restricted + L_restricted.T)

    dim = L_restricted.shape[0]
    k_actual = min(k, dim - 1) if dim > 1 else 1

    if dim <= 2 * k + 1:
        # Fall back to full eigendecomposition for small problems
        return _gamma_eigenvalue(L, ker_R, h)

    L_sparse = sp.csr_matrix(L_restricted)
    eigenvalues, eigenvectors = spla.eigsh(L_sparse, k=k_actual, which="SM")

    idx = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    gamma = float(eigenvalues[0])
    witness_in_ker = eigenvectors[:, 0]
    witness_full = ker_R @ witness_in_ker

    return GammaResult(
        gamma=gamma,
        gamma_h2=gamma * h * h if h > 0 else 0.0,
        h=h,
        witness_vector=witness_full,
        spectrum_ker_R=eigenvalues,
    )


def _to_numpy(x: Tensor | np.ndarray | sp.spmatrix) -> np.ndarray | sp.spmatrix:
    """Convert a tensor to numpy, preserving scipy sparse matrices."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return x
