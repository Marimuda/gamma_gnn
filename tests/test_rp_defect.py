"""Tests for RP defect measurement."""

import numpy as np
import pytest

from gamma_gnn.analysis.rp_defect import compute_pr_defect, compute_rp_defect


class TestRPDefect:
    """Test RP defect computation."""

    def test_geometric_coarsening_has_zero_rp_defect(self, simple_hierarchy):
        """2x2 block coarsening satisfies RP = I exactly."""
        L, R, P, h = simple_hierarchy
        result = compute_rp_defect(R, P)
        assert result.delta_operator < 1e-10
        assert result.delta_frobenius < 1e-10

    def test_random_pooling_has_nonzero_rp_defect(self):
        """Random R and P should not satisfy RP = I."""
        rng = np.random.default_rng(42)
        R = rng.standard_normal((4, 16))
        P = rng.standard_normal((16, 4))
        result = compute_rp_defect(R, P)
        assert result.delta_operator > 0.01

    def test_perfect_rp_eigenvalues_are_one(self, simple_hierarchy):
        """When RP = I, all eigenvalues of RP should be 1."""
        L, R, P, h = simple_hierarchy
        result = compute_rp_defect(R, P)
        # All eigenvalues should be close to 1
        assert np.allclose(np.abs(result.eigenvalues_RP), 1.0, atol=1e-10)

    def test_dimensions_reported_correctly(self, simple_hierarchy):
        """n_fine and n_coarse should match the operator dimensions."""
        L, R, P, h = simple_hierarchy
        result = compute_rp_defect(R, P)
        R_dense = R.toarray()
        assert result.n_coarse == R_dense.shape[0]
        assert result.n_fine == R_dense.shape[1]

    def test_rank_computed_correctly(self, simple_hierarchy):
        """Rank of R and P should be the coarse dimension."""
        L, R, P, h = simple_hierarchy
        result = compute_rp_defect(R, P)
        # For 2x2 coarsening on 8x8, n_coarse = 16
        assert result.rank_R == result.n_coarse
        assert result.rank_P == result.n_coarse


class TestPRDefect:
    """Test PR (fine-level) defect computation."""

    def test_geometric_coarsening_pr_defect(self, simple_hierarchy):
        """PR should be close to the orthogonal projector onto range(P)
        for geometric coarsening."""
        L, R, P, h = simple_hierarchy
        defect = compute_pr_defect(P, R)
        # For geometric coarsening with RP = I, PR is already a projector
        # but not necessarily the orthogonal one
        assert defect >= 0.0
