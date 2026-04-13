"""Tests for Jacobian linearization of message-passing layers."""

import numpy as np
import torch
from gamma_gnn.analysis.jacobian import compute_jacobian
from torch_geometric.nn import GCNConv


def _make_small_graph():
    """Small 6-node graph for Jacobian tests."""
    edge_index = torch.tensor(
        [
            [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0],
            [1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 0, 5],
        ]
    )
    x = torch.randn(6, 4)
    return x, edge_index


class TestJacobianComputation:
    """Test Jacobian extraction from GCN layers."""

    def test_spatial_operator_shape(self):
        """Spatial operator should be (n, n)."""
        x, edge_index = _make_small_graph()
        layer = GCNConv(4, 8)
        result = compute_jacobian(layer, x, edge_index)

        assert result.spatial_operator.shape == (6, 6)
        assert result.n_nodes == 6
        assert result.in_channels == 4
        assert result.out_channels == 8

    def test_spatial_operator_respects_graph_structure(self):
        """Non-neighboring nodes should have near-zero influence in a 1-hop GCN."""
        x, edge_index = _make_small_graph()
        layer = GCNConv(4, 8)
        result = compute_jacobian(layer, x, edge_index)

        # In a 6-node cycle (0-1-2-3-4-5-0), nodes 0 and 3 are 3 hops apart.
        # A single GCN layer only aggregates 1-hop neighbors.
        # So spatial_operator[0, 3] should be near zero.
        assert result.spatial_operator[0, 3] < 1e-6

        # But neighbors should have nonzero influence
        assert result.spatial_operator[0, 1] > 1e-6
        assert result.spatial_operator[0, 5] > 1e-6

    def test_eigenvalues_are_real_for_symmetric_graph(self):
        """For an undirected graph, eigenvalues of the symmetric part should be real."""
        x, edge_index = _make_small_graph()
        layer = GCNConv(4, 8)
        result = compute_jacobian(layer, x, edge_index)

        # Eigenvalues are computed from the symmetric part, so should be real
        assert np.all(np.isreal(result.eigenvalues))

    def test_spectral_radius_positive(self):
        """Spectral radius should be positive for a non-trivial graph."""
        x, edge_index = _make_small_graph()
        layer = GCNConv(4, 8)
        result = compute_jacobian(layer, x, edge_index)

        assert result.spectral_radius > 0

    def test_laplacian_correlation(self):
        """Should compute correlation with graph Laplacian when provided."""
        x, edge_index = _make_small_graph()
        layer = GCNConv(4, 8)

        # Build Laplacian
        from gamma_gnn.models.base import graph_laplacian_from_edge_index

        L = graph_laplacian_from_edge_index(edge_index, num_nodes=6)

        result = compute_jacobian(layer, x, edge_index, graph_laplacian=L)

        # Correlation should be a finite number between -1 and 1
        assert -1.0 <= result.laplacian_correlation <= 1.0

    def test_jacobian_vs_finite_differences(self):
        """Jacobian spatial operator should agree with finite-difference approximation."""
        x, edge_index = _make_small_graph()
        layer = GCNConv(4, 8)
        layer.eval()

        result = compute_jacobian(layer, x, edge_index)

        # Finite-difference check: perturb node j, measure effect on node i
        eps = 1e-4
        with torch.no_grad():
            out_base = layer(x, edge_index)

            for j in range(6):
                x_pert = x.clone()
                x_pert[j] += eps  # perturb all channels of node j
                out_pert = layer(x_pert, edge_index)
                diff = (out_pert - out_base) / eps

                for i in range(6):
                    fd_influence = diff[i].norm().item()
                    jac_influence = result.spatial_operator[i, j]

                    # These won't match exactly (FD perturbs all channels at once,
                    # Jacobian measures per-channel). But zero vs nonzero should match.
                    if jac_influence < 1e-6:
                        assert (
                            fd_influence < 1e-2
                        ), f"Jacobian says no influence [{i},{j}] but FD sees {fd_influence}"


class TestSpatialOperatorVectorization:
    """Verify the vectorized block-norm extraction is correct."""

    def test_reshape_matches_loop(self):
        """Vectorized reshape+norm should match explicit loop over blocks."""
        x, edge_index = _make_small_graph()
        layer = GCNConv(4, 8)

        result = compute_jacobian(layer, x, edge_index)
        n = 6
        f_in, f_out = 4, 8

        # Recompute via explicit loop for reference
        with torch.enable_grad():
            x_input = x.detach().clone().requires_grad_(True)

            def mp_fn(x_flat):
                return layer(x_flat.reshape(n, f_in), edge_index).reshape(-1)

            full_J = torch.autograd.functional.jacobian(mp_fn, x_input.reshape(-1))

        spatial_loop = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                block = full_J[i * f_out : (i + 1) * f_out, j * f_in : (j + 1) * f_in]
                spatial_loop[i, j] = block.norm().item()

        np.testing.assert_allclose(
            result.spatial_operator, spatial_loop, rtol=1e-5,
            err_msg="Vectorized spatial operator doesn't match loop-based computation",
        )

    def test_diagonal_is_self_influence(self):
        """Diagonal entries should be the self-influence (node i on itself)."""
        x, edge_index = _make_small_graph()
        layer = GCNConv(4, 8)
        result = compute_jacobian(layer, x, edge_index)

        # Every node should have nonzero self-influence (GCN includes self-loops)
        for i in range(6):
            assert result.spatial_operator[i, i] > 0

    def test_symmetry_for_undirected_graph(self):
        """Spatial operator should be symmetric for GCN on undirected graph."""
        x, edge_index = _make_small_graph()
        layer = GCNConv(4, 8)
        result = compute_jacobian(layer, x, edge_index)

        np.testing.assert_allclose(
            result.spatial_operator, result.spatial_operator.T, atol=1e-6,
            err_msg="Spatial operator should be symmetric for GCN on undirected graph",
        )


class TestJacobianBatch:
    """Test batch Jacobian computation."""

    def test_batch_returns_stats(self):
        from gamma_gnn.analysis.jacobian import compute_jacobian_spectrum_batch

        x1, ei1 = _make_small_graph()
        x2 = torch.randn(8, 4)
        ei2 = torch.tensor(
            [
                [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 0],
                [1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 0, 7],
            ]
        )

        layer = GCNConv(4, 8)
        result = compute_jacobian_spectrum_batch(layer, [x1, x2], [ei1, ei2])

        assert len(result["spectral_radii"]) == 2
        assert len(result["symmetry_defects"]) == 2
        assert result["spectral_radius_mean"] > 0
