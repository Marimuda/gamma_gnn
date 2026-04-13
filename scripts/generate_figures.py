"""Generate thesis figures and LaTeX tables from experiment results.

Reads JSON files in results/ and produces:
- PDF figures for the thesis
- LaTeX table snippets for copy-paste into .tex files

Usage:
    python scripts/generate_figures.py
    python scripts/generate_figures.py --results-dir results --output-dir figures
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")
plt.rcParams.update({
    "font.size": 11,
    "font.family": "serif",
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.figsize": (6, 4),
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def fig_locality_gamma_evolution(results_dir: Path, output_dir: Path) -> None:
    """Plot gamma evolution: DiffPool vs locality-constrained."""
    path = results_dir / "locality_vs_diffpool_proteins.json"
    if not path.exists():
        logger.warning(f"  Skipping: {path} not found")
        return

    data = load_json(path)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for key, label, color in [
        ("diffpool", "DiffPool (unconstrained)", "C3"),
        ("locality_constrained", "Locality-constrained", "C0"),
    ]:
        r = data["results"].get(key, {})
        tracking = r.get("tracking", {})
        epochs = tracking.get("epochs", [])
        gamma_mean = tracking.get("gamma_mean", [])
        rp_defect = tracking.get("rp_defect_mean", [])

        if epochs:
            axes[0].plot(epochs, gamma_mean, "o-", label=label, color=color, markersize=4)
            axes[1].plot(epochs, rp_defect, "o-", label=label, color=color, markersize=4)

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel(r"$\bar{\gamma}$")
    axes[0].set_title("Elimination gap during training")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel(r"$\|\mathbf{RP} - \mathbf{I}\|$")
    axes[1].set_title("RP defect during training")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    out = output_dir / "locality_vs_diffpool_evolution.pdf"
    fig.savefig(out)
    plt.close(fig)
    logger.info(f"  Saved {out}")


def fig_jacobian_regime_comparison(results_dir: Path, output_dir: Path) -> None:
    """Bar chart comparing Jacobian properties across architectures and datasets."""
    path = results_dir / "jacobian_regime_cross_dataset.json"
    if not path.exists():
        logger.warning(f"  Skipping: {path} not found")
        return

    data = load_json(path)
    datasets = list(data.keys())
    archs = ["GCN", "GraphSAGE", "ChebNet(K=3)"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # Laplacian correlation
    x = np.arange(len(datasets))
    width = 0.25
    for i, arch in enumerate(archs):
        vals = []
        for ds in datasets:
            v = data[ds]["jacobian"].get(arch, {}).get("laplacian_correlation_mean", 0)
            vals.append(abs(v) if v else 0)
        axes[0].bar(x + i * width, vals, width, label=arch)
    axes[0].set_ylabel("|Laplacian correlation|")
    axes[0].set_xticks(x + width)
    axes[0].set_xticklabels(datasets)
    axes[0].legend()
    axes[0].set_ylim(0.6, 1.05)
    axes[0].grid(True, alpha=0.3, axis="y")

    # Symmetry defect
    for i, arch in enumerate(archs):
        vals = []
        for ds in datasets:
            v = data[ds]["jacobian"].get(arch, {}).get("symmetry_defect_mean", 0)
            vals.append(v if v else 0)
        axes[1].bar(x + i * width, vals, width, label=arch)
    axes[1].set_ylabel("Symmetry defect")
    axes[1].set_xticks(x + width)
    axes[1].set_xticklabels(datasets)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis="y")

    # Indefinite?
    for i, arch in enumerate(archs):
        vals = []
        for ds in datasets:
            v = data[ds]["jacobian"].get(arch, {}).get("indefinite", False)
            vals.append(1 if v else 0)
        axes[2].bar(x + i * width, vals, width, label=arch)
    axes[2].set_ylabel("Indefinite on ker(R)")
    axes[2].set_xticks(x + width)
    axes[2].set_xticklabels(datasets)
    axes[2].set_yticks([0, 1])
    axes[2].set_yticklabels(["No", "Yes"])
    axes[2].legend()

    fig.suptitle("Jacobian operator regime identification across datasets", y=1.02)
    fig.tight_layout()
    out = output_dir / "jacobian_regime_comparison.pdf"
    fig.savefig(out)
    plt.close(fig)
    logger.info(f"  Saved {out}")


def table_operator_regimes(results_dir: Path, output_dir: Path) -> None:
    """Generate LaTeX table for operator regime identification."""
    path = results_dir / "jacobian_regime_cross_dataset.json"
    if not path.exists():
        logger.warning(f"  Skipping: {path} not found")
        return

    data = load_json(path)
    datasets = list(data.keys())
    archs = ["GCN", "GraphSAGE", "ChebNet(K=3)"]

    lines = [
        r"\begin{tabular}{@{}llccc@{}}",
        r"\toprule",
        r"\textbf{Architecture} & \textbf{Dataset} "
        r"& \textbf{$|r_L|$} & \textbf{$\kappa$} & \textbf{Indef.?} \\",
        r"\midrule",
    ]

    for arch in archs:
        for i, ds in enumerate(datasets):
            jac = data[ds]["jacobian"].get(arch, {})
            corr = jac.get("laplacian_correlation_mean")
            sym = jac.get("symmetry_defect_mean")
            indef = jac.get("indefinite", False)

            corr_s = f"{abs(corr):.3f}" if corr is not None else "---"
            sym_s = f"{sym:.3f}" if sym is not None else "---"
            indef_s = "Yes" if indef else "No"

            arch_col = arch if i == 0 else ""
            lines.append(
                f"{arch_col} & {ds} & {corr_s} & {sym_s} & {indef_s} \\\\"
            )
        if arch != archs[-1]:
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}"])

    out = output_dir / "table_operator_regimes.tex"
    out.write_text("\n".join(lines))
    logger.info(f"  Saved {out}")


def main():
    parser = argparse.ArgumentParser(description="Generate thesis figures from results")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", default="figures")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Generating figures from experiment results...")
    logger.info(f"  Results: {results_dir}")
    logger.info(f"  Output:  {output_dir}")

    fig_locality_gamma_evolution(results_dir, output_dir)
    fig_jacobian_regime_comparison(results_dir, output_dir)
    table_operator_regimes(results_dir, output_dir)

    logger.info("\nDone.")


if __name__ == "__main__":
    main()
