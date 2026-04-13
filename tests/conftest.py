"""Shared test fixtures for gamma-gnn.

Provides synthetic grid Laplacians and coarsening operators that match
the constructions in thesis_manuscript/scripts/close_experiment_gaps.py
(which uses sgcp.core.grid2d_laplacian and sgcp.core.coarsen_2x2_RP).

This allows cross-validation: the new PyTorch-based analysis module should
produce the same gamma, RP defect, and spectral values as the existing
numpy/scipy implementations.
"""

import numpy as np
import pytest
import scipy.sparse as sp


@pytest.fixture
def grid_laplacian_16():
    """2D Laplacian on 16x16 grid with Dirichlet boundary conditions.

    Matches sgcp.core.grid2d_laplacian(16). The 2D Laplacian on an NxN grid
    has N^2 nodes. Each interior node has 4 neighbors; boundary nodes have
    2 or 3 neighbors.
    """
    return _grid2d_laplacian(16)


@pytest.fixture
def grid_laplacian_8():
    """2D Laplacian on 8x8 grid."""
    return _grid2d_laplacian(8)


@pytest.fixture
def coarsening_2x2_16():
    """2x2 block geometric coarsening for 16x16 grid.

    Matches sgcp.core.coarsen_2x2_RP(16). Restriction R averages each
    2x2 block to a single coarse node. Prolongation P = R^T (up to scaling).
    """
    return _coarsen_2x2(16)


@pytest.fixture
def coarsening_2x2_8():
    """2x2 block geometric coarsening for 8x8 grid."""
    return _coarsen_2x2(8)


@pytest.fixture
def simple_hierarchy():
    """Small (8x8) Laplacian + coarsening for quick tests.

    Returns (L, R, P, h) where h = 1/8.
    """
    L = _grid2d_laplacian(8)
    R, P = _coarsen_2x2(8)
    return L, R, P, 1.0 / 8


@pytest.fixture
def non_symmetric_operator():
    """Non-symmetric operator for testing non-self-adjoint analysis.

    Adds a small advection-like skew-symmetric perturbation to a Laplacian.
    """
    N = 8
    n = N * N
    L = _grid2d_laplacian(N).toarray()

    rng = np.random.default_rng(42)
    K = rng.standard_normal((n, n))
    K = 0.1 * (K - K.T)  # skew-symmetric

    return L + K


def _grid2d_laplacian(N: int) -> sp.csr_matrix:
    """Build 2D Laplacian on NxN grid with Dirichlet BC.

    Standard 5-point stencil:
        [  0  -1   0 ]
        [ -1   4  -1 ]
        [  0  -1   0 ]

    Interior nodes have degree 4; boundary nodes have degree 2 or 3.
    """
    n = N * N
    diags = np.zeros((5, n))

    # Main diagonal: degree of each node
    for i in range(N):
        for j in range(N):
            idx = i * N + j
            degree = 4
            if i == 0 or i == N - 1:
                degree -= 1
            if j == 0 or j == N - 1:
                degree -= 1
            diags[2, idx] = degree

    # Off-diagonals: -1 for each neighbor
    for i in range(N):
        for j in range(N):
            idx = i * N + j
            if j + 1 < N:
                diags[3, idx] = -1      # right neighbor (offset +1)
            if j - 1 >= 0:
                diags[1, idx] = -1      # left neighbor (offset -1)
            if i + 1 < N:
                diags[4, idx] = -1      # below neighbor (offset +N)
            if i - 1 >= 0:
                diags[0, idx] = -1      # above neighbor (offset -N)

    L = sp.diags(
        [diags[0, N:], diags[1, 1:], diags[2], diags[3, :-1], diags[4, :-N]],
        offsets=[-N, -1, 0, 1, N],
        shape=(n, n),
        format="csr",
    )
    return L


def _coarsen_2x2(N: int) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Build 2x2 block coarsening for NxN grid.

    Restriction R: each coarse node is the average of its 2x2 block.
    Prolongation P: each fine node copies its coarse block's value.

    This gives RP = I (exact left-inverse on the coarse space).

    Args:
        N: Grid size (must be even).

    Returns:
        (R, P) where R is (N/2)^2 x N^2 and P is N^2 x (N/2)^2.
    """
    assert N % 2 == 0, f"N must be even, got {N}"

    N_c = N // 2
    n_f = N * N
    n_c = N_c * N_c

    rows, cols, vals_R, vals_P = [], [], [], []

    for ic in range(N_c):
        for jc in range(N_c):
            c_idx = ic * N_c + jc

            # 2x2 block of fine nodes
            for di in range(2):
                for dj in range(2):
                    f_row = 2 * ic + di
                    f_col = 2 * jc + dj
                    f_idx = f_row * N + f_col

                    rows.append(c_idx)
                    cols.append(f_idx)
                    vals_R.append(0.25)   # average
                    vals_P.append(1.0)    # copy

    R = sp.csr_matrix((vals_R, (rows, cols)), shape=(n_c, n_f))
    P = sp.csr_matrix((vals_P, (cols, rows)), shape=(n_f, n_c))

    return R, P
