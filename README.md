# gamma-gnn

Experimental suite for the PhD thesis on hierarchical neural operators and γ-feasibility theory. Bridges the abstract spectral framework to real GNN architectures via Jacobian linearization, gamma computation, and pooling analysis.

## Quick start

```bash
pip install -e ".[dev]"
make test          # 98 fast unit tests (~11s)
make test-all      # 107 tests including integration (~40s)
make coverage      # with coverage report (91%)
```

Requires Python ≥ 3.10, PyTorch, and PyTorch Geometric. Datasets are downloaded automatically on first run. For exact version pinning: `pip install -r requirements-lock.txt`.

## Reproducing results

```bash
make reproduce     # re-run all experiments, regenerate results/
make figures       # generate thesis figures from results
```

Individual experiments:

```bash
# Jacobian regime taxonomy across 3 datasets (Table 8.X in thesis)
python scripts/jacobian_regime_analysis.py --datasets PROTEINS ENZYMES DD

# Jacobian deep dive: linear fit, eigenvector alignment, trained vs untrained
python scripts/jacobian_deep_dive.py --dataset PROTEINS

# Locality-constrained vs unconstrained DiffPool (Remark 8.X in thesis)
python scripts/locality_comparison.py --dataset PROTEINS
```

## Hydra experiments

```bash
# Train with specific pooling on a dataset
python -m gamma_gnn.train experiment=pooling_comparison dataset=proteins pooling=sagpool

# Sweep over pooling types
python -m gamma_gnn.train -m pooling=sagpool,topk,diffpool,mincutpool

# Analyze a trained checkpoint
python -m gamma_gnn.analyze experiment=gamma_on_pooling checkpoint=path/to/model.pt
```

## Structure

```
src/gamma_gnn/
├── config.py           # Typed dataclasses (ExperimentConfig, etc.)
├── train.py            # run_training() + thin Hydra wrapper
├── analyze.py          # run_analysis_pipeline() + thin Hydra wrapper
├── analysis/           # Theory-to-GNN bridge
│   ├── gamma.py        # γ = min_{v∈ker(R)} ⟨Lv,v⟩/‖v‖²
│   ├── jacobian.py     # L_eff(x) = J_MP(x) via autograd
│   ├── rp_defect.py    # δ_RP = ‖RP − I‖
│   ├── spectral.py     # Eigenvalue analysis, commutator, symmetry
│   ├── commutator.py   # ‖[L, PR]‖ and cross-level analysis
│   └── tracking.py     # Gamma evolution callback during training
├── models/
│   ├── base.py         # AnalyzableGNN interface + HierarchyLevel
│   ├── hierarchical_gnn.py
│   └── pooling/        # DiffPool, MinCutPool, SAGPool, TopK, LocalityConstrained
└── data/datasets.py    # TUDataset loading with p95 filtering

configs/                # Hydra config groups (experiment, model, pooling, dataset, ...)
scripts/                # Reproducible experiment scripts
results/                # Saved experiment results (JSON)
figures/                # Generated thesis figures (PDF)
tests/
├── unit/               # Fast tests (pytest, default)
└── integration/        # Slow tests (pytest -m slow)
```

## License

MIT
