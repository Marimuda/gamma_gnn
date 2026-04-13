"""Tests for gamma computation.

Cross-validates the new PyTorch-based gamma computation against known
properties of the 2D grid Laplacian with 2x2 block coarsening.
"""

import numpy as np
import pytest
import torch

from gamma_gnn.analysis.gamma import GammaResult, compute_gamma, compute_gamma_batch


class TestGammaBasicProperties:
    """Test fundamental properties of gamma computation."""

    def test_gamma_is_positive_for_laplacian(self, simple_hierarchy):
        """Gamma should be positive for a positive semi-definite Laplacian
        with a coarsening that doesn't capture all modes."""
        L, R, P, h = simple_hierarchy
        result = compute_gamma(L, R, h=h)
        assert result.gamma > 0

    def test_gamma_is_eigenvalue_of_restricted_operator(self, simple_hierarchy):
        """Gamma should be the smallest eigenvalue of L restricted to ker(R)."""
        L, R, P, h = simple_hierarchy
        result = compute_gamma(L, R, h=h, method="eigenvalue")

        # Verify: gamma is in the spectrum
        assert len(result.spectrum_ker_R) > 0
        assert np.isclose(result.gamma, result.spectrum_ker_R[0], rtol=1e-10)

    def test_witness_vector_in_kernel_of_R(self, simple_hierarchy):
        """The witness vector should lie in ker(R)."""
        L, R, P, h = simple_hierarchy
        result = compute_gamma(L, R, h=h)

        R_dense = R.toarray()
        Rv = R_dense @ result.witness_vector
        assert np.linalg.norm(Rv) < 1e-10 * np.linalg.norm(result.witness_vector)

    def test_witness_achieves_gamma(self, simple_hierarchy):
        """The Rayleigh quotient of the witness should equal gamma."""
        L, R, P, h = simple_hierarchy
        result = compute_gamma(L, R, h=h)

        v = result.witness_vector
        L_dense = L.toarray()
        rayleigh = (v @ L_dense @ v) / (v @ v)
        assert np.isclose(rayleigh, result.gamma, rtol=1e-8)

    def test_gamma_h2_normalization(self, simple_hierarchy):
        """gamma_h2 should equal gamma * h^2."""
        L, R, P, h = simple_hierarchy
        result = compute_gamma(L, R, h=h)
        assert np.isclose(result.gamma_h2, result.gamma * h * h, rtol=1e-12)

    def test_empty_kernel_gives_infinity(self):
        """If ker(R) is trivial (R is surjective onto full space), gamma = inf."""
        # R = identity (full rank, trivial kernel)
        R = np.eye(4)
        L = np.diag([1.0, 2.0, 3.0, 4.0])
        result = compute_gamma(L, R)
        assert result.gamma == float("inf")


class TestGammaMethods:
    """Test that different computation methods agree."""

    def test_eigenvalue_and_inverse_iteration_agree(self, simple_hierarchy):
        """Both methods should give the same gamma."""
        L, R, P, h = simple_hierarchy
        result_eig = compute_gamma(L, R, h=h, method="eigenvalue")
        result_inv = compute_gamma(L, R, h=h, method="inverse_iteration")
        assert np.isclose(result_eig.gamma, result_inv.gamma, rtol=1e-6)


class TestGammaInputFormats:
    """Test that gamma computation works with various input types."""

    def test_scipy_sparse(self, simple_hierarchy):
        """Should work with scipy sparse matrices."""
        L, R, P, h = simple_hierarchy
        result = compute_gamma(L, R, h=h)
        assert isinstance(result, GammaResult)
        assert result.gamma > 0

    def test_numpy_dense(self, simple_hierarchy):
        """Should work with dense numpy arrays."""
        L, R, P, h = simple_hierarchy
        result = compute_gamma(L.toarray(), R.toarray(), h=h)
        assert result.gamma > 0

    def test_torch_tensor(self, simple_hierarchy):
        """Should work with PyTorch tensors."""
        L, R, P, h = simple_hierarchy
        L_t = torch.tensor(L.toarray(), dtype=torch.float64)
        R_t = torch.tensor(R.toarray(), dtype=torch.float64)
        result = compute_gamma(L_t, R_t, h=h)
        assert result.gamma > 0

    def test_formats_agree(self, simple_hierarchy):
        """All input formats should give the same result."""
        L, R, P, h = simple_hierarchy
        result_sparse = compute_gamma(L, R, h=h)
        result_dense = compute_gamma(L.toarray(), R.toarray(), h=h)
        result_torch = compute_gamma(
            torch.tensor(L.toarray(), dtype=torch.float64),
            torch.tensor(R.toarray(), dtype=torch.float64),
            h=h,
        )
        assert np.isclose(result_sparse.gamma, result_dense.gamma, rtol=1e-10)
        assert np.isclose(result_sparse.gamma, result_torch.gamma, rtol=1e-6)


class TestGammaScaling:
    """Test gamma scaling with mesh refinement."""

    def test_graph_laplacian_gamma_is_mesh_independent(
        self, grid_laplacian_8, coarsening_2x2_8, grid_laplacian_16, coarsening_2x2_16
    ):
        """For the graph Laplacian (D-A) with 2x2 block coarsening, gamma
        itself should be approximately constant across refinements, since
        the graph Laplacian has O(1) entries independent of h.

        (The FEM stiffness matrix L_fem = h^{-2} * L_graph would give
        gamma ~ h^{-2}, but GNNs use the graph Laplacian, not the FEM one.)
        """
        R8, P8 = coarsening_2x2_8
        R16, P16 = coarsening_2x2_16

        result_8 = compute_gamma(grid_laplacian_8, R8)
        result_16 = compute_gamma(grid_laplacian_16, R16)

        # For graph Laplacian, gamma should be approximately constant
        ratio = result_8.gamma / result_16.gamma
        assert 0.5 < ratio < 2.0, (
            f"gamma not approximately constant across refinements: "
            f"8x8={result_8.gamma:.4f}, 16x16={result_16.gamma:.4f}"
        )

    def test_fem_laplacian_gamma_scales_as_h_minus_2(
        self, grid_laplacian_8, coarsening_2x2_8, grid_laplacian_16, coarsening_2x2_16
    ):
        """For the FEM stiffness matrix L_fem = h^{-2} * L_graph, gamma
        should scale as h^{-2}, giving gamma * h^2 ~ constant.

        This is the thesis's feasibility condition (Chapter 3).
        """
        R8, P8 = coarsening_2x2_8
        R16, P16 = coarsening_2x2_16

        h8, h16 = 1.0 / 8, 1.0 / 16

        # Scale graph Laplacians to FEM stiffness matrices
        L_fem_8 = grid_laplacian_8 * (1.0 / (h8 * h8))
        L_fem_16 = grid_laplacian_16 * (1.0 / (h16 * h16))

        result_8 = compute_gamma(L_fem_8, R8, h=h8)
        result_16 = compute_gamma(L_fem_16, R16, h=h16)

        # gamma * h^2 should be approximately constant
        ratio = result_8.gamma_h2 / result_16.gamma_h2
        assert 0.5 < ratio < 2.0, (
            f"gamma*h^2 not approximately constant for FEM Laplacian: "
            f"8x8={result_8.gamma_h2:.4f}, 16x16={result_16.gamma_h2:.4f}"
        )


class TestGammaBatch:
    """Test batch gamma computation."""

    def test_batch_matches_individual(self, simple_hierarchy):
        """Batch computation should match individual calls."""
        L, R, P, h = simple_hierarchy
        L_np = L.toarray()
        R_np = R.toarray()

        results_batch = compute_gamma_batch([L_np, L_np], [R_np, R_np], h=h)
        result_single = compute_gamma(L_np, R_np, h=h)

        assert len(results_batch) == 2
        assert np.isclose(results_batch[0].gamma, result_single.gamma, rtol=1e-10)
        assert np.isclose(results_batch[1].gamma, result_single.gamma, rtol=1e-10)
