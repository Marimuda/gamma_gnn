"""Tests for spectral analysis."""

import numpy as np
import pytest

from gamma_gnn.analysis.spectral import (
    compute_commutator_norm,
    compute_symmetry_defect,
    spectral_analysis,
)


class TestSpectralAnalysis:
    """Test full spectral analysis."""

    def test_laplacian_eigenvalues_are_nonnegative(self, simple_hierarchy):
        """Graph Laplacian eigenvalues should be >= 0."""
        L, R, P, h = simple_hierarchy
        L_c = (R @ L @ P).toarray()
        result = spectral_analysis(L, L_c, R, P)
        assert np.all(result.eigenvalues_fine.real >= -1e-10)

    def test_coarse_eigenvalues_approximate_fine(self, simple_hierarchy):
        """Coarse eigenvalues should approximate the lowest fine eigenvalues."""
        L, R, P, h = simple_hierarchy
        L_c = (R @ L @ P).toarray()
        result = spectral_analysis(L, L_c, R, P)

        # Spectral mapping error for the smallest coarse eigenvalues
        # should be small (good approximation of low frequencies)
        n_check = min(5, len(result.spectral_mapping_error))
        low_freq_errors = np.sort(result.spectral_mapping_error)[:n_check]
        # At least the very lowest should be well-approximated
        assert low_freq_errors[0] < 1.0

    def test_eliminated_eigenvalues_match_gamma_spectrum(self, simple_hierarchy):
        """Eliminated eigenvalues should start at gamma."""
        L, R, P, h = simple_hierarchy
        L_c = (R @ L @ P).toarray()
        result = spectral_analysis(L, L_c, R, P)

        from gamma_gnn.analysis.gamma import compute_gamma

        gamma_result = compute_gamma(L, R, h=h)
        if len(result.eigenvalues_eliminated) > 0:
            assert np.isclose(
                result.eigenvalues_eliminated[0],
                gamma_result.gamma,
                rtol=1e-6,
            )


class TestCommutatorNorm:
    """Test commutator norm computation."""

    def test_commutator_nonnegative(self, simple_hierarchy):
        """Commutator norm should be >= 0."""
        L, R, P, h = simple_hierarchy
        norm = compute_commutator_norm(L, P, R)
        assert norm >= 0.0

    def test_commuting_operators_have_zero_commutator(self):
        """If L and PR commute, commutator norm should be 0."""
        # Diagonal L commutes with block-diagonal PR
        L = np.diag([1.0, 2.0, 3.0, 4.0])
        P = np.eye(4, 2)  # first 2 columns
        R = P.T
        # PR is a projector onto first 2 coords; L is diagonal,
        # so [L, PR] = 0 iff L preserves the subspace structure.
        # With this specific choice, [L, PR] != 0 in general.
        # Use L that commutes with PR:
        L = np.diag([1.0, 1.0, 3.0, 3.0])  # constant within each block
        norm = compute_commutator_norm(L, P, R)
        assert norm < 1e-10


class TestSymmetryDefect:
    """Test self-adjointness analysis."""

    def test_symmetric_operator_has_zero_defect(self, simple_hierarchy):
        """Graph Laplacian is symmetric, so defect should be 0."""
        L, R, P, h = simple_hierarchy
        sym_defect, skew_norm = compute_symmetry_defect(L)
        assert sym_defect < 1e-10
        assert skew_norm < 1e-10

    def test_non_symmetric_operator_has_positive_defect(self, non_symmetric_operator):
        """Operator with skew-symmetric perturbation should have nonzero defect."""
        sym_defect, skew_norm = compute_symmetry_defect(non_symmetric_operator)
        assert sym_defect > 0.01
        assert skew_norm > 0.0

    def test_defect_is_normalized(self, non_symmetric_operator):
        """Symmetry defect should be between 0 and 1 for reasonable operators."""
        sym_defect, _ = compute_symmetry_defect(non_symmetric_operator)
        assert 0.0 <= sym_defect <= 1.0
