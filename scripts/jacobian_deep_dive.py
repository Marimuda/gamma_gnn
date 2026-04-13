"""Jacobian deep dive: structure, eigenvector alignment, trained vs untrained.

Analyzes a single dataset in depth:
- Linear fit J ≈ -a*L (off-diagonal)
- Eigenvector alignment between J and L
- Layer-by-layer Jacobian stability
- Trained vs untrained comparison

Usage:
    python scripts/jacobian_deep_dive.py
    python scripts/jacobian_deep_dive.py --dataset ENZYMES --n-graphs 15
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gamma_gnn.analysis.jacobian import compute_jacobian
from gamma_gnn.models.base import graph_laplacian_from_edge_index
from gamma_gnn.models.hierarchical_gnn import HierarchicalGNN
from gamma_gnn.utils.io import save_results
from gamma_gnn.utils.seed import seed_everything
from torch_geometric.data import DataLoader
from torch_geometric.datasets import TUDataset
from torch_geometric.nn import GCNConv

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Jacobian deep dive analysis")
    parser.add_argument("--dataset", default="PROTEINS")
    parser.add_argument("--n-graphs", type=int, default=10)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--train-epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    dataset = TUDataset(root="data/", name=args.dataset)
    max_n = int(np.percentile([d.num_nodes for d in dataset], 95))
    filtered = [d for d in dataset if 10 <= d.num_nodes <= max_n]

    test_graphs = [
        d for d in filtered[len(filtered) // 2 :]
        if 15 <= d.num_nodes <= min(60, max_n)
    ][: args.n_graphs]

    logger.info(
        f"Dataset: {args.dataset}, {len(filtered)} graphs, "
        f"analyzing {len(test_graphs)}"
    )

    results: dict = {"dataset": args.dataset, "n_graphs": len(test_graphs)}

    # ── Linear fit: J ≈ -a*L ──
    logger.info("\n--- Linear fit: J ≈ -a*L ---")
    layer = GCNConv(dataset.num_features, 16).to(device)
    fits = []

    for graph in test_graphs:
        g = graph.clone().to(device)
        n = g.num_nodes
        L = graph_laplacian_from_edge_index(g.edge_index, n)
        L_np = L.cpu().numpy()
        jac = compute_jacobian(layer, g.x, g.edge_index, graph_laplacian=L.to(device))
        J = jac.spatial_operator

        mask = np.triu_indices(n, k=1)
        L_flat = L_np[mask]
        J_flat = J[mask]
        if np.std(L_flat) > 0:
            slope, intercept = np.polyfit(L_flat, J_flat, 1)
            fits.append({"slope": float(slope), "intercept": float(intercept)})

    results["linear_fit"] = {
        "slopes": [f["slope"] for f in fits],
        "intercepts": [f["intercept"] for f in fits],
        "mean_slope": float(np.mean([f["slope"] for f in fits])),
    }
    logger.info(
        f"  J ≈ {results['linear_fit']['mean_slope']:.3f} * L "
        f"(mean over {len(fits)} graphs)"
    )

    # ── Eigenvector alignment ──
    logger.info("\n--- Eigenvector alignment ---")
    alignments = []

    for graph in test_graphs:
        g = graph.clone().to(device)
        n = g.num_nodes
        L = graph_laplacian_from_edge_index(g.edge_index, n).cpu().numpy()
        jac = compute_jacobian(layer, g.x.to(device), g.edge_index.to(device))
        J = jac.spatial_operator

        J_sym = 0.5 * (J + J.T)
        L_sym = 0.5 * (L + L.T)
        _, V_J = np.linalg.eigh(J_sym)
        _, V_L = np.linalg.eigh(L_sym)

        overlap = np.abs(V_J.T @ V_L)
        max_overlaps = overlap.max(axis=1)
        alignments.append({
            "mean_max_overlap": float(max_overlaps.mean()),
            "min_max_overlap": float(max_overlaps.min()),
            "frac_gt_0.9": float((max_overlaps > 0.9).mean()),
            "frac_gt_0.7": float((max_overlaps > 0.7).mean()),
        })

    results["eigenvector_alignment"] = {
        "per_graph": alignments,
        "mean_overlap": float(np.mean([a["mean_max_overlap"] for a in alignments])),
        "mean_frac_gt_0.7": float(np.mean([a["frac_gt_0.7"] for a in alignments])),
    }
    logger.info(
        f"  Mean max overlap: {results['eigenvector_alignment']['mean_overlap']:.3f}"
    )

    # ── Trained vs untrained ──
    logger.info("\n--- Trained vs untrained ---")
    trained_model = HierarchicalGNN(
        in_channels=dataset.num_features, hidden_channels=args.hidden,
        out_channels=dataset.num_classes, num_mp_layers=2, num_pool_levels=1,
        pooling_type="sagpool", pooling_ratio=0.5, max_nodes=max_n,
    ).to(device)

    # Train
    loader = DataLoader(filtered[:200], batch_size=32, shuffle=True)
    optimizer = torch.optim.Adam(trained_model.parameters(), lr=0.001)
    for _ in range(args.train_epochs):
        trained_model.train()
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(
                trained_model(batch.x, batch.edge_index, batch.batch), batch.y,
            )
            loss.backward()
            optimizer.step()

    untrained_model = HierarchicalGNN(
        in_channels=dataset.num_features, hidden_channels=args.hidden,
        out_channels=dataset.num_classes, num_mp_layers=2, num_pool_levels=1,
        pooling_type="sagpool", pooling_ratio=0.5, max_nodes=max_n,
    ).to(device)

    comparison = {}
    for label, model in [("untrained", untrained_model), ("trained", trained_model)]:
        model.eval()
        layers = model.get_message_passing_layers()
        corrs, sym_defs, spec_rads = [], [], []
        for graph in test_graphs[:8]:
            g = graph.clone().to(device)
            with torch.no_grad():
                x_e = F.relu(model.input_proj(g.x))
            L = graph_laplacian_from_edge_index(g.edge_index, g.num_nodes).to(device)
            jac = compute_jacobian(layers[0], x_e, g.edge_index, graph_laplacian=L)
            corrs.append(jac.laplacian_correlation)
            sym_defs.append(jac.symmetry_defect)
            spec_rads.append(jac.spectral_radius)

        comparison[label] = {
            "laplacian_correlation": float(np.mean(corrs)),
            "symmetry_defect": float(np.mean(sym_defs)),
            "spectral_radius": float(np.mean(spec_rads)),
        }
        logger.info(
            f"  {label}: corr={comparison[label]['laplacian_correlation']:.3f}, "
            f"sym={comparison[label]['symmetry_defect']:.4f}, "
            f"rho={comparison[label]['spectral_radius']:.3f}"
        )

    results["trained_vs_untrained"] = comparison

    # Save
    output_path = output_dir / f"jacobian_deep_dive_{args.dataset.lower()}.json"
    save_results(results, output_path)
    logger.info(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
