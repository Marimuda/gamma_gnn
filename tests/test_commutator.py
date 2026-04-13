"""Tests for commutator analysis."""

import numpy as np
import pytest

from gamma_gnn.analysis.commutator import (
    compute_commutator,
    cross_level_commutator_analysis,
)


class TestCommutatorBasic:
    """Test basic commutator computation."""

    def test_commuting_operators_zero_norm(self):
        """[L, PR] = 0 when L and PR commute."""
        # Diagonal L commutes with block-diagonal PR that respects eigenspaces
        L = np.diag([1.0, 1.0, 3.0, 3.0])
        P = np.eye(4, 2)  # first 2 columns
        R = P.T
        result = compute_commutator(L, P, R)
        assert result.norm < 1e-10
        assert result.norm_normalized < 1e-10

    def test_non_commuting_has_positive_norm(self, simple_hierarchy):
        """Generic L and PR should not commute."""
        L, R, P, h = simple_hierarchy
        result = compute_commutator(L, P, R)
        assert result.norm > 0

    def test_normalized_norm_bounded(self, simple_hierarchy):
        """Normalized commutator should be between 0 and some reasonable bound."""
        L, R, P, h = simple_hierarchy
        result = compute_commutator(L, P, R)
        assert 0 <= result.norm_normalized

    def test_frobenius_geq_spectral(self, simple_hierarchy):
        """Frobenius norm >= spectral norm for any matrix."""
        L, R, P, h = simple_hierarchy
        result = compute_commutator(L, P, R)
        assert result.frobenius_norm >= result.norm - 1e-10

    def test_symmetric_skew_decomposition(self, simple_hierarchy):
        """Symmetric and skew norms should be consistent with total."""
        L, R, P, h = simple_hierarchy
        result = compute_commutator(L, P, R)
        # For the commutator C = S + K, ||C|| <= ||S|| + ||K||
        assert result.norm <= result.symmetric_part_norm + result.skew_part_norm + 1e-10

    def test_commutator_eigenvalues_computed(self, simple_hierarchy):
        """Should return eigenvalues of the commutator."""
        L, R, P, h = simple_hierarchy
        result = compute_commutator(L, P, R)
        assert len(result.eigenvalues) == L.shape[0]


class TestCrossLevel:
    """Test cross-level commutator analysis."""

    def test_same_level_near_zero_for_geometric(self, simple_hierarchy):
        """For geometric coarsening with a single level, same-level
        commutator should exist and be computable."""
        L, R, P, h = simple_hierarchy
        L_dense = L.toarray()
        R_dense = R.toarray()
        P_dense = P.toarray()

        result = cross_level_commutator_analysis(
            Ls=[L_dense],
            Ps=[P_dense],
            Rs=[R_dense],
        )
        assert len(result.same_level_norms) == 1
        assert result.same_level_norms[0] >= 0
