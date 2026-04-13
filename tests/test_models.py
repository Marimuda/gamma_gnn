"""Tests for model base abstractions."""

import torch
from gamma_gnn.models.base import HierarchyLevel, graph_laplacian_from_edge_index


class TestHierarchyLevel:
    """Test HierarchyLevel dataclass."""

    def test_dimensions_inferred(self):
        """n_fine and n_coarse should be inferred from R shape."""
        R = torch.randn(4, 16)
        P = torch.randn(16, 4)
        L_fine = torch.randn(16, 16)
        L_coarse = torch.randn(4, 4)

        level = HierarchyLevel(R=R, P=P, L_fine=L_fine, L_coarse=L_coarse)
        assert level.n_fine == 16
        assert level.n_coarse == 4

    def test_explicit_dimensions(self):
        """Explicit dimensions should override inference."""
        R = torch.randn(4, 16)
        P = torch.randn(16, 4)
        L_fine = torch.randn(16, 16)
        L_coarse = torch.randn(4, 4)

        level = HierarchyLevel(
            R=R,
            P=P,
            L_fine=L_fine,
            L_coarse=L_coarse,
            n_fine=16,
            n_coarse=4,
        )
        assert level.n_fine == 16
        assert level.n_coarse == 4


class TestGraphLaplacian:
    """Test graph Laplacian computation from edge_index."""

    def test_path_graph(self):
        """Laplacian of a 4-node path graph: 0-1-2-3."""
        edge_index = torch.tensor(
            [
                [0, 1, 1, 2, 2, 3],
                [1, 0, 2, 1, 3, 2],
            ]
        )
        L = graph_laplacian_from_edge_index(edge_index, num_nodes=4)

        expected = torch.tensor(
            [
                [1.0, -1.0, 0.0, 0.0],
                [-1.0, 2.0, -1.0, 0.0],
                [0.0, -1.0, 2.0, -1.0],
                [0.0, 0.0, -1.0, 1.0],
            ]
        )
        assert torch.allclose(L, expected)

    def test_laplacian_is_symmetric(self):
        """Combinatorial Laplacian should be symmetric for undirected graphs."""
        edge_index = torch.tensor(
            [
                [0, 1, 1, 2, 0, 2],
                [1, 0, 2, 1, 2, 0],
            ]
        )
        L = graph_laplacian_from_edge_index(edge_index, num_nodes=3)
        assert torch.allclose(L, L.T)

    def test_laplacian_row_sums_zero(self):
        """Row sums of combinatorial Laplacian should be zero."""
        edge_index = torch.tensor(
            [
                [0, 1, 1, 2, 0, 2],
                [1, 0, 2, 1, 2, 0],
            ]
        )
        L = graph_laplacian_from_edge_index(edge_index, num_nodes=3)
        assert torch.allclose(L.sum(dim=1), torch.zeros(3), atol=1e-7)

    def test_laplacian_psd(self):
        """Laplacian eigenvalues should be non-negative."""
        edge_index = torch.tensor(
            [
                [0, 1, 1, 2, 2, 3, 3, 0],
                [1, 0, 2, 1, 3, 2, 0, 3],
            ]
        )
        L = graph_laplacian_from_edge_index(edge_index, num_nodes=4)
        eigenvalues = torch.linalg.eigvalsh(L)
        assert torch.all(eigenvalues >= -1e-7)

    def test_normalized_laplacian(self):
        """Normalized Laplacian eigenvalues should be in [0, 2]."""
        edge_index = torch.tensor(
            [
                [0, 1, 1, 2, 2, 3, 3, 0],
                [1, 0, 2, 1, 3, 2, 0, 3],
            ]
        )
        L = graph_laplacian_from_edge_index(edge_index, num_nodes=4, normalized=True)
        eigenvalues = torch.linalg.eigvalsh(L)
        assert torch.all(eigenvalues >= -1e-7)
        assert torch.all(eigenvalues <= 2.0 + 1e-7)
