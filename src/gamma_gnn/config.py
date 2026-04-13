"""Typed configuration dataclasses.

These decouple business logic from Hydra's DictConfig, enabling
direct testing without Hydra infrastructure.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TrainingConfig:
    """Training hyperparameters."""

    epochs: int = 200
    lr: float = 0.001
    weight_decay: float = 1e-4
    batch_size: int = 64
    patience: int = 20


@dataclass
class AnalysisConfig:
    """Analysis suite configuration."""

    compute_gamma: bool = True
    compute_rp_defect: bool = True
    compute_spectral: bool = True
    compute_jacobian: bool = False
    compute_commutator: bool = True
    track_gamma_every: int = 5
    n_analysis_graphs: int = 50


@dataclass
class ModelConfig:
    """Model architecture configuration."""

    name: str = "hierarchical_gcn"
    hidden_channels: int = 64
    num_mp_layers: int = 3
    num_pool_levels: int = 2
    num_heads: int = 4
    dropout: float = 0.0


@dataclass
class PoolingConfig:
    """Pooling strategy configuration."""

    name: str = "sagpool"
    ratio: float = 0.5
    radius: int = 1


@dataclass
class DatasetConfig:
    """Dataset configuration."""

    name: str = "PROTEINS"
    root: str = "data/"
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    max_nodes_percentile: float = 95.0


@dataclass
class ExperimentConfig:
    """Full experiment configuration, assembled from components."""

    training: TrainingConfig = field(default_factory=TrainingConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    pooling: PoolingConfig = field(default_factory=PoolingConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    seed: int = 42
    device: str = "auto"
