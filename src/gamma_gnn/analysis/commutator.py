r"""Commutator analysis for hierarchical operators.

The commutator [L, PR] = L·PR - PR·L measures how far the operator L is
from commuting with the coarsening projector PR. This is the "epsilon"
in the thesis's three-factor diagnostic and controls the error accumulation
rate across levels.

This module provides:
- Basic commutator norm computation (also available in spectral.py)
- Cross-level commutator analysis (same-level vs cross-level, Chapter 4)
- Commutator decomposition into symmetric and skew-symmetric parts
- Commutator spectrum analysis

The thesis proves (Chapter 4):
- Same-level commutators [A_l, B_l] = 0 for polynomial operators of the
  same Laplacian (exact commutativity within a level)
- Cross-level commutators ||[A_l, B_m]|| = O(h^2) (finite, scales with
  the coarser mesh spacing)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import torch
from torch import Tensor


@dataclass
class CommutatorResult:
    """Result of commutator analysis.

    Attributes:
        norm: ||[L, PR]|| in operator (spectral) norm.
        norm_normalized: ||[L, PR]|| / ||L||. The "epsilon" diagnostic.
        frobenius_norm: ||[L, PR]||_F.
        symmetric_part_norm: ||([L,PR] + [L,PR]^T)/2||. The self-adjoint
            component of the commutator.
        skew_part_norm: ||([L,PR] - [L,PR]^T)/2||. The skew-symmetric
            component.
        eigenvalues: Eigenvalues of [L, PR] (may be complex for non-symmetric).
        n: Matrix dimension.
    """

    norm: float = 0.0
    norm_normalized: float = 0.0
    frobenius_norm: float = 0.0
    symmetric_part_norm: float = 0.0
    skew_part_norm: float = 0.0
    eigenvalues: np.ndarray = field(default_factory=lambda: np.array([]))
    n: int = 0


def compute_commutator(
    L: Tensor | np.ndarray | sp.spmatrix,
    P: Tensor | np.ndarray | sp.spmatrix,
    R: Tensor | np.ndarray | sp.spmatrix,
) -> CommutatorResult:
    """Compute the commutator [L, PR] and analyze its structure.

    Args:
        L: Operator matrix, shape (n, n).
        P: Prolongation, shape (n, m).
        R: Restriction, shape (m, n).

    Returns:
        CommutatorResult with norms, decomposition, and spectrum.
    """
    L_np = _to_dense(L)
    P_np = _to_dense(P)
    R_np = _to_dense(R)

    n = L_np.shape[0]
    PR = P_np @ R_np
    comm = L_np @ PR - PR @ L_np

    norm = float(la.norm(comm, ord=2))
    L_norm = float(la.norm(L_np, ord=2))
    norm_normalized = norm / L_norm if L_norm > 0 else 0.0

    frob = float(la.norm(comm, ord="fro"))

    # Symmetric / skew decomposition
    sym = 0.5 * (comm + comm.T)
    skew = 0.5 * (comm - comm.T)
    sym_norm = float(la.norm(sym, ord=2))
    skew_norm = float(la.norm(skew, ord=2))

    # Eigenvalues of commutator
    eigenvalues = la.eigvals(comm)
    idx = np.argsort(np.abs(eigenvalues))
    eigenvalues = eigenvalues[idx]

    return CommutatorResult(
        norm=norm,
        norm_normalized=norm_normalized,
        frobenius_norm=frob,
        symmetric_part_norm=sym_norm,
        skew_part_norm=skew_norm,
        eigenvalues=eigenvalues,
        n=n,
    )


@dataclass
class CrossLevelResult:
    """Result of cross-level commutator analysis.

    Attributes:
        same_level_norms: ||[L_l, P_l R_l]|| for each level l.
            Should be near zero for polynomial operators of the same Laplacian.
        cross_level_norms: ||[L_l, P_m R_m]|| for l != m.
            Should scale as O(h^2) with the coarser mesh.
        ratio: max(cross) / max(same) if same > 0. Quantifies the
            separation between same-level and cross-level commutation.
    """

    same_level_norms: list[float] = field(default_factory=list)
    cross_level_norms: list[float] = field(default_factory=list)
    ratio: float = 0.0


def cross_level_commutator_analysis(
    Ls: list[Tensor | np.ndarray],
    Ps: list[Tensor | np.ndarray],
    Rs: list[Tensor | np.ndarray],
) -> CrossLevelResult:
    """Analyze same-level vs cross-level commutator norms.

    The thesis (Chapter 4) proves that same-level commutators vanish while
    cross-level commutators are O(h^2). This function verifies this
    distinction for extracted GNN hierarchies.

    Args:
        Ls: Operators at each level, [L_0, L_1, ...].
        Ps: Prolongation operators, [P_0, P_1, ...].
            P_l maps from level l+1 to level l.
        Rs: Restriction operators, [R_0, R_1, ...].
            R_l maps from level l to level l+1.

    Returns:
        CrossLevelResult with same-level and cross-level norms.
    """
    n_levels = len(Ls)
    same_norms = []
    cross_norms = []

    for l in range(n_levels):
        if l < len(Ps) and l < len(Rs):
            L_l = _to_dense(Ls[l])
            P_l = _to_dense(Ps[l])
            R_l = _to_dense(Rs[l])

            # Same-level commutator
            PR_l = P_l @ R_l
            comm_same = L_l @ PR_l - PR_l @ L_l
            same_norms.append(float(la.norm(comm_same, ord=2)))

    # Cross-level: use level l operator with level m projector (l != m)
    for l in range(n_levels):
        for m in range(len(Ps)):
            if l != m:
                L_l = _to_dense(Ls[l])
                P_m = _to_dense(Ps[m])
                R_m = _to_dense(Rs[m])

                # Need compatible dimensions — only works if operators are same size
                if L_l.shape[0] == P_m.shape[0]:
                    PR_m = P_m @ R_m
                    comm_cross = L_l @ PR_m - PR_m @ L_l
                    cross_norms.append(float(la.norm(comm_cross, ord=2)))

    max_same = max(same_norms) if same_norms else 0.0
    max_cross = max(cross_norms) if cross_norms else 0.0
    ratio = max_cross / max_same if max_same > 1e-15 else float("inf")

    return CrossLevelResult(
        same_level_norms=same_norms,
        cross_level_norms=cross_norms,
        ratio=ratio,
    )


def _to_dense(x: Tensor | np.ndarray | sp.spmatrix) -> np.ndarray:
    """Convert to dense numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    if sp.issparse(x):
        return x.toarray()
    return np.asarray(x)
