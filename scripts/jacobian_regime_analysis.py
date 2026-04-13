"""Jacobian regime identification across datasets and architectures.

Runs the spatial Jacobian analysis on multiple datasets (PROTEINS, ENZYMES, DD)
and architectures (GCN, GraphSAGE, ChebNet) to verify that the three-regime
taxonomy is not dataset-specific.

Also trains a SAGPool model on each dataset and analyzes gamma/RP defect
on the trained model's extracted hierarchy.

Usage:
    python scripts/jacobian_regime_analysis.py
    python scripts/jacobian_regime_analysis.py --datasets ENZYMES DD
    python scripts/jacobian_regime_analysis.py --datasets PROTEINS --no-train
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gamma_gnn.analysis.gamma import compute_gamma
from gamma_gnn.analysis.jacobian import compute_jacobian
from gamma_gnn.analysis.rp_defect import compute_rp_defect
from gamma_gnn.models.base import graph_laplacian_from_edge_index
from gamma_gnn.models.hierarchical_gnn import HierarchicalGNN
from gamma_gnn.utils.io import save_results
from gamma_gnn.utils.seed import seed_everything
from torch_geometric.data import DataLoader
from torch_geometric.datasets import TUDataset
from torch_geometric.nn import ChebConv, GCNConv, SAGEConv

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def load_and_filter(name: str, root: str = "data/", max_nodes_cap: int = 300) -> tuple:
    """Load a TUDataset and filter by p95 node count."""
    dataset = TUDataset(root=root, name=name)
    sizes = [d.num_nodes for d in dataset]
    max_n = min(int(np.percentile(sizes, 95)), max_nodes_cap)
    filtered = [d for d in dataset if max_n >= d.num_nodes >= 10]
    logger.info(
        f"  {name}: {len(dataset)} total, {len(filtered)} after filtering "
        f"(max_nodes={max_n}, features={dataset.num_features}, classes={dataset.num_classes})"
    )
    return filtered, dataset.num_features, dataset.num_classes, max_n


def run_jacobian_analysis(
    dataset_name: str,
    graphs: list,
    num_features: int,
    device: torch.device,
    n_graphs: int = 10,
    max_graph_size: int = 80,
) -> dict:
    """Run Jacobian regime identification on a dataset."""
    test_graphs = [g for g in graphs if 15 <= g.num_nodes <= max_graph_size][:n_graphs]
    logger.info(
        f"  Jacobian analysis on {len(test_graphs)} graphs "
        f"(sizes: {[g.num_nodes for g in test_graphs]})"
    )

    architectures = {
        "GCN": GCNConv(num_features, 16),
        "GraphSAGE": SAGEConv(num_features, 16),
        "ChebNet(K=3)": ChebConv(num_features, 16, K=3),
    }

    results = {}
    for arch_name, layer in architectures.items():
        layer = layer.to(device)
        corrs, sym_defs, spec_rads, eig_mins, eig_maxs = [], [], [], [], []

        for graph in test_graphs:
            g = graph.clone().to(device)
            L = graph_laplacian_from_edge_index(g.edge_index, g.num_nodes).to(device)
            try:
                jac = compute_jacobian(layer, g.x, g.edge_index, graph_laplacian=L)
                corrs.append(jac.laplacian_correlation)
                sym_defs.append(jac.symmetry_defect)
                spec_rads.append(jac.spectral_radius)
                eig_mins.append(float(jac.eigenvalues[0]))
                eig_maxs.append(float(jac.eigenvalues[-1]))
            except Exception as e:
                logger.warning(f"    {arch_name} failed on n={graph.num_nodes}: {e}")

        indefinite = bool(np.mean(eig_mins) < -0.01) if eig_mins else False

        arch_result = {
            "laplacian_correlation_mean": float(np.mean(corrs)) if corrs else None,
            "laplacian_correlation_std": float(np.std(corrs)) if corrs else None,
            "symmetry_defect_mean": float(np.mean(sym_defs)) if sym_defs else None,
            "symmetry_defect_std": float(np.std(sym_defs)) if sym_defs else None,
            "spectral_radius_mean": float(np.mean(spec_rads)) if spec_rads else None,
            "eigenvalue_min_mean": float(np.mean(eig_mins)) if eig_mins else None,
            "eigenvalue_max_mean": float(np.mean(eig_maxs)) if eig_maxs else None,
            "indefinite": indefinite,
            "n_graphs_analyzed": len(corrs),
        }
        results[arch_name] = arch_result

        corr = arch_result["laplacian_correlation_mean"]
        corr_s = arch_result["laplacian_correlation_std"]
        sym = arch_result["symmetry_defect_mean"]
        sym_s = arch_result["symmetry_defect_std"]
        sr = arch_result["spectral_radius_mean"]
        emin = arch_result["eigenvalue_min_mean"]
        emax = arch_result["eigenvalue_max_mean"]

        logger.info(f"  {arch_name}:")
        logger.info(f"    Lap corr:   {corr:.3f} ± {corr_s:.3f}")
        logger.info(f"    Sym defect: {sym:.4f} ± {sym_s:.4f}")
        logger.info(f"    Spec rad:   {sr:.3f}")
        logger.info(f"    Eig range:  [{emin:.3f}, {emax:.3f}]")
        logger.info(f"    Indefinite: {indefinite}")

    return results


def run_pooling_analysis(
    dataset_name: str,
    graphs: list,
    num_features: int,
    num_classes: int,
    max_nodes: int,
    device: torch.device,
    train_epochs: int = 30,
    n_analysis_graphs: int = 20,
) -> dict:
    """Train a SAGPool model and analyze gamma/RP defect."""
    model = HierarchicalGNN(
        in_channels=num_features,
        hidden_channels=32,
        out_channels=num_classes,
        num_mp_layers=2,
        num_pool_levels=1,
        pooling_type="sagpool",
        pooling_ratio=0.5,
        max_nodes=max_nodes,
    ).to(device)

    # Train
    n_train = min(400, int(len(graphs) * 0.8))
    train_loader = DataLoader(graphs[:n_train], batch_size=32, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(train_epochs):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(batch.x, batch.edge_index, batch.batch), batch.y)
            loss.backward()
            optimizer.step()

    # Evaluate
    model.eval()
    test_graphs = graphs[n_train:]
    test_loader = DataLoader(test_graphs[:100], batch_size=32)
    correct = total = 0
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            pred = model(batch.x, batch.edge_index, batch.batch).argmax(dim=1)
            correct += (pred == batch.y).sum().item()
            total += batch.y.size(0)

    test_acc = correct / max(total, 1)
    logger.info(f"  SAGPool test accuracy: {test_acc:.3f}")

    # Per-graph gamma/RP analysis
    analysis_set = test_graphs[:n_analysis_graphs]
    gammas, rp_defects = [], []

    with torch.no_grad():
        for graph in analysis_set:
            g = graph.clone().to(device)
            try:
                _, levels = model.extract_hierarchy(g.x, g.edge_index)
                if levels:
                    level = levels[0]
                    g = compute_gamma(level.L_fine, level.R)
                    rp = compute_rp_defect(level.R, level.P)
                    if g.gamma != float("inf"):
                        gammas.append(g.gamma)
                    rp_defects.append(rp.delta_operator)
            except Exception:
                pass

    result = {
        "test_accuracy": test_acc,
        "n_test": total,
        "gamma_mean": float(np.mean(gammas)) if gammas else None,
        "gamma_std": float(np.std(gammas)) if gammas else None,
        "gamma_min": float(np.min(gammas)) if gammas else None,
        "rp_defect_mean": float(np.mean(rp_defects)) if rp_defects else None,
        "rp_defect_std": float(np.std(rp_defects)) if rp_defects else None,
        "n_graphs_analyzed": len(gammas),
    }

    if gammas:
        g_m, g_s, g_min = result["gamma_mean"], result["gamma_std"], result["gamma_min"]
        logger.info(f"  Gamma: {g_m:.3f} ± {g_s:.3f} (min={g_min:.3f})")
    if rp_defects:
        rp_m, rp_s = result["rp_defect_mean"], result["rp_defect_std"]
        logger.info(f"  RP defect: {rp_m:.3f} ± {rp_s:.3f}")

    return result


def main():
    parser = argparse.ArgumentParser(description="Jacobian regime analysis across datasets")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["ENZYMES", "DD"],
        help="Datasets to analyze (default: ENZYMES DD)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-train", action="store_true", help="Skip pooling training/analysis")
    parser.add_argument("--output-dir", type=str, default="results", help="Output directory")
    parser.add_argument(
        "--max-nodes-cap", type=int, default=300, help="Hard cap on max_nodes for filtering"
    )
    parser.add_argument(
        "--n-jacobian-graphs", type=int, default=10, help="Graphs for Jacobian analysis"
    )
    parser.add_argument(
        "--train-epochs", type=int, default=30, help="Training epochs for pooling analysis"
    )
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for ds_name in args.datasets:
        logger.info(f"\n{'='*70}")
        logger.info(f"DATASET: {ds_name}")
        logger.info(f"{'='*70}")

        graphs, num_features, num_classes, max_n = load_and_filter(
            ds_name,
            max_nodes_cap=args.max_nodes_cap,
        )

        if not graphs:
            logger.warning(f"  No graphs after filtering, skipping {ds_name}")
            continue

        # Jacobian regime identification
        logger.info("\n--- Jacobian Regime Identification ---")
        jacobian_results = run_jacobian_analysis(
            ds_name,
            graphs,
            num_features,
            device,
            n_graphs=args.n_jacobian_graphs,
            max_graph_size=min(80, max_n),
        )

        ds_result = {
            "dataset": ds_name,
            "num_graphs_total": len(graphs),
            "max_nodes": max_n,
            "num_features": num_features,
            "num_classes": num_classes,
            "jacobian": jacobian_results,
        }

        # Pooling analysis (optional)
        if not args.no_train:
            logger.info(f"\n--- Pooling Analysis (SAGPool, {args.train_epochs} epochs) ---")
            pooling_results = run_pooling_analysis(
                ds_name,
                graphs,
                num_features,
                num_classes,
                max_n,
                device,
                train_epochs=args.train_epochs,
            )
            ds_result["pooling_sagpool"] = pooling_results

        all_results[ds_name] = ds_result

    # Print summary table
    logger.info(f"\n{'='*70}")
    logger.info("SUMMARY: Jacobian Regime Taxonomy Across Datasets")
    logger.info(f"{'='*70}")
    logger.info(
        f"{'Architecture':<15} {'Dataset':<10} {'Lap corr':>10} {'Sym def':>10} {'Indef?':>8}"
    )
    logger.info("-" * 55)
    for ds_name, ds_result in all_results.items():
        for arch_name, arch_result in ds_result["jacobian"].items():
            corr = arch_result["laplacian_correlation_mean"]
            sym = arch_result["symmetry_defect_mean"]
            indef = arch_result["indefinite"]
            corr_str = f"{corr:.3f}" if corr is not None else "N/A"
            sym_str = f"{sym:.4f}" if sym is not None else "N/A"
            indef_str = "Yes" if indef else "No"
            logger.info(
                f"{arch_name:<15} {ds_name:<10} {corr_str:>10}"
                f" {sym_str:>10} {indef_str:>8}"
            )

    # Save
    output_path = output_dir / "jacobian_regime_cross_dataset.json"
    save_results(all_results, output_path)
    logger.info(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
