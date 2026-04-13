"""Base abstractions for analyzable GNN models.

Every model in the suite implements AnalyzableGNN, which exposes the
hierarchical structure (restriction R, prolongation P, operators) needed
for gamma-feasibility analysis.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from torch import Tensor, nn


@dataclass
class HierarchyLevel:
    """One level of the pooling hierarchy extracted from a forward pass.

    The analysis module operates on these: it computes gamma from (L_fine, R),
    RP defect from (R, P), spectral mapping quality from (L_fine, L_coarse), etc.

    Attributes:
        R: Restriction operator mapping fine to coarse, shape (n_coarse, n_fine).
            For soft pooling (DiffPool), this is the assignment matrix S^T.
            For hard pooling (SAGPool, TopK), this is the selection/aggregation matrix.
        P: Prolongation operator mapping coarse to fine, shape (n_fine, n_coarse).
            The pseudo-inverse or transpose of R, depending on the pooling method.
        L_fine: Fine-level graph Laplacian before pooling, shape (n_fine, n_fine).
        L_coarse: Coarse-level operator after pooling, shape (n_coarse, n_coarse).
            For Galerkin coarsening this would be R @ L_fine @ P.
        assignment: Soft assignment matrix if applicable (e.g., DiffPool's S),
            shape (n_fine, n_coarse). None for hard pooling methods.
        n_fine: Number of fine-level nodes.
        n_coarse: Number of coarse-level nodes.
    """

    R: Tensor
    P: Tensor
    L_fine: Tensor
    L_coarse: Tensor
    assignment: Optional[Tensor] = None
    n_fine: int = 0
    n_coarse: int = 0

    def __post_init__(self) -> None:
        """Infer n_fine/n_coarse from R shape if not explicitly provided."""
        if self.n_fine == 0:
            self.n_fine = self.R.shape[1]
        if self.n_coarse == 0:
            self.n_coarse = self.R.shape[0]


class AnalyzableGNN(nn.Module, ABC):
    """Abstract base class for GNNs that expose their hierarchical structure.

    The key contract: any model inheriting from this class can have its pooling
    hierarchy extracted and analyzed through the gamma-feasibility lens. The
    analysis module (gamma.py, rp_defect.py, spectral.py, etc.) operates on
    the HierarchyLevel objects returned by extract_hierarchy().

    Subclasses must implement:
        - forward(): standard PyTorch forward pass for training/inference
        - extract_hierarchy(): forward pass that additionally returns
          HierarchyLevel at each pooling stage
        - get_message_passing_layers(): returns MP layers for Jacobian analysis
    """

    @abstractmethod
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Optional[Tensor] = None,
    ) -> Tensor:
        """Standard forward pass for training and inference."""
        ...

    @abstractmethod
    def extract_hierarchy(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Optional[Tensor] = None,
    ) -> tuple[Tensor, list[HierarchyLevel]]:
        """Forward pass that exposes the pooling hierarchy for analysis.

        Runs the same computation as forward() but additionally captures and
        returns the restriction/prolongation operators and graph Laplacians
        at each pooling level.

        Args:
            x: Node feature matrix, shape (num_nodes, in_channels).
            edge_index: Graph connectivity in COO format, shape (2, num_edges).
            batch: Batch vector assigning each node to a graph, shape (num_nodes,).

        Returns:
            A tuple of:
                - output: The model's prediction (same as forward()).
                - levels: List of HierarchyLevel, one per pooling operation,
                  ordered from finest to coarsest.
        """
        ...

    @abstractmethod
    def get_message_passing_layers(self) -> list[nn.Module]:
        """Return the message-passing layers for Jacobian analysis.

        The Jacobian of each returned layer can be computed to obtain the
        effective linear operator L_eff(x) = J_MP(x) at a given input.

        Returns:
            List of nn.Module instances, each a message-passing layer.
        """
        ...


# Re-export for backwards compatibility — canonical location is utils.graph
from gamma_gnn.utils.graph import graph_laplacian_from_edge_index  # noqa: F401, E402
