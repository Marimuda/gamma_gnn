"""Analysis module: bridges gamma-feasibility theory to real GNN operators.

This is the core of the suite. Each submodule maps to a specific gap
between the thesis's abstract framework and real GNN architectures:

    gamma.py      — Gap 5: gamma computation for learned operators
    rp_defect.py  — Gap 4: RP ≠ I measurement
    spectral.py   — Gaps 2,3: eigenvalue analysis, non-self-adjoint decomposition
    commutator.py — Cross-cutting: commutator norms and cross-level analysis
    jacobian.py   — Gap 1: effective operator via Jacobian linearization
    tracking.py   — Gap 5: gamma evolution during training
"""

from gamma_gnn.analysis.commutator import (
    CommutatorResult,
    CrossLevelResult,
    compute_commutator,
    cross_level_commutator_analysis,
)
from gamma_gnn.analysis.gamma import GammaResult, compute_gamma, compute_gamma_batch
from gamma_gnn.analysis.jacobian import JacobianResult, compute_jacobian
from gamma_gnn.analysis.rp_defect import RPDefectResult, compute_pr_defect, compute_rp_defect
from gamma_gnn.analysis.spectral import (
    SpectralResult,
    compute_commutator_norm,
    compute_symmetry_defect,
    spectral_analysis,
)

__all__ = [
    "CommutatorResult",
    "CrossLevelResult",
    "GammaResult",
    "JacobianResult",
    "RPDefectResult",
    "SpectralResult",
    "compute_commutator",
    "compute_gamma",
    "compute_gamma_batch",
    "compute_commutator_norm",
    "compute_jacobian",
    "compute_pr_defect",
    "compute_rp_defect",
    "compute_symmetry_defect",
    "cross_level_commutator_analysis",
    "spectral_analysis",
]
