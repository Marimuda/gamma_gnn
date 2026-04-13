# gamma-gnn: Gamma-Feasibility Analysis for Real Graph Neural Networks

Experimental suite for the PhD thesis on hierarchical neural operators and γ-feasibility theory. Bridges the thesis's abstract spectral framework to real GNN architectures via Jacobian linearization, gamma computation, and pooling analysis.

## Setup

```bash
cd experiments
pip install -e ".[dev]"
pytest  # 75 tests
```

Requires PyTorch and PyTorch Geometric. Datasets (PROTEINS, ENZYMES, DD) are downloaded automatically on first run.

## Key Experiments

### Pooling comparison (train + analyze)
```bash
python -m gamma_gnn.train experiment=pooling_comparison dataset=proteins pooling=sagpool
python -m gamma_gnn.train -m pooling=sagpool,topk,diffpool,mincutpool  # sweep
```

### Constrained vs unconstrained pooling (Chapter 8 validation)
```bash
python -m gamma_gnn.train experiment=constrained_vs_free dataset=proteins pooling=locality_constrained
```

### Jacobian regime analysis across datasets
```bash
python scripts/jacobian_regime_analysis.py --datasets PROTEINS ENZYMES DD
```

### Analysis-only (on a trained checkpoint)
```bash
python -m gamma_gnn.analyze experiment=gamma_on_pooling checkpoint=path/to/model.pt
```

## Structure

```
src/gamma_gnn/
├── analysis/           # Theory-to-GNN bridge
│   ├── gamma.py        # γ = min_{v∈ker(R)} ⟨Lv,v⟩/‖v‖²
│   ├── jacobian.py     # L_eff(x) = J_MP(x) via autograd
│   ├── rp_defect.py    # δ_RP = ‖RP − I‖
│   ├── spectral.py     # Eigenvalue analysis, commutator, symmetry
│   ├── commutator.py   # ‖[L, PR]‖ and cross-level analysis
│   └── tracking.py     # Gamma evolution during training
├── models/
│   ├── base.py         # AnalyzableGNN interface
│   ├── hierarchical_gnn.py
│   └── pooling/        # DiffPool, MinCutPool, SAGPool, TopK, LocalityConstrained
├── data/datasets.py    # TUDataset loading with p95 filtering
├── train.py            # Hydra training entry point
└── analyze.py          # Hydra analysis-only entry point

configs/                # Hydra config groups
├── experiment/         # 7 experiment types
├── model/              # GCN, GAT, MeshGraphNet
├── pooling/            # 5 pooling strategies
├── dataset/            # PROTEINS, ENZYMES, DD, etc.
├── analysis/           # full, gamma_only, spectral_only
└── logging/            # wandb, none

results/                # Saved experiment results (JSON)
scripts/                # Standalone analysis scripts
tests/                  # 75 tests
```
