"""
AMOF Visualization — Publication-Quality Figures

Generates all figures needed for a PhD paper:
    Fig 1: Box plots — metric distributions per approach
    Fig 2: Per-workload comparison bar charts
    Fig 3: AMOF adaptation timeline
    Fig 4: Heatmap — effect sizes (Cohen's d)
    Fig 5: Radar chart — multi-metric comparison
    Fig 6: Per-workload box plots for key metrics

Usage:
    python analysis/visualizations.py \
        --data case_studies/online_boutique/data/raw \
        --stats case_studies/online_boutique/results \
        --output case_studies/online_boutique/results/figures
"""

import argparse
import glob
import json
import logging
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

logger = logging.getLogger(__name__)

# ── Journal-quality style ──────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Color palette — distinct, colorblind-friendly, print-safe
COLORS = {
    "STATIC": "#4878A8",      # Steel blue
    "HPA": "#E8853A",         # Warm orange
    "RULE_BASED": "#5BA05B",  # Forest green
    "AMOF": "#C44E52",        # Deep red
}
APPROACH_ORDER = ["STATIC", "HPA", "RULE_BASED", "AMOF"]
APPROACH_LABELS = {
    "STATIC": "Static",
    "HPA": "K8s HPA",
    "RULE_BASED": "Rule-Based",
    "AMOF": "AMOF",
}
WORKLOADS = ["W1_NORMAL", "W2_STRESS", "W3_EXTREME"]
WORKLOAD_LABELS = {"W1_NORMAL": "Normal", "W2_STRESS": "Stress", "W3_EXTREME": "Extreme"}

METRIC_LABELS = {
    "cpu": "CPU Utilization",
    "memory": "Memory Utilization",
    "latency": "Latency (normalized)",
    "coupling": "Coupling",
    "cohesion": "Cohesion",
    "granularity": "Granularity",
}


def load_data(data_dir: str) -> pd.DataFrame:
    """Load all CSVs with approach/workload tags."""
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        basename = os.path.basename(f).replace(".csv", "")
        if "RULE_BASED" in basename:
            approach = "RULE_BASED"
            rest = basename.replace("RULE_BASED_", "")
        else:
            parts = basename.split("_")
            approach = parts[0]
            rest = "_".join(parts[1:])
        for wl in WORKLOADS:
            if wl in rest:
                df["workload"] = wl
                break
        else:
            df["workload"] = "UNKNOWN"
        df["approach"] = approach
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def fig1_boxplots(data: pd.DataFrame, output_dir: str):
    """Fig 1: Box plots for all 6 metrics across approaches."""
    metrics = ["cpu", "memory", "latency", "coupling", "cohesion", "granularity"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.flatten()

    for i, metric in enumerate(metrics):
        ax = axes[i]
        box_data = []
        positions = []
        colors_list = []

        for j, approach in enumerate(APPROACH_ORDER):
            vals = data[data["approach"] == approach][metric].dropna().values
            box_data.append(vals)
            positions.append(j + 1)
            colors_list.append(COLORS[approach])

        bp = ax.boxplot(
            box_data, positions=positions, widths=0.6,
            patch_artist=True, showfliers=False, showmeans=True,
            meanprops=dict(marker="D", markerfacecolor="white", markersize=4, markeredgecolor="black"),
            medianprops=dict(color="black", linewidth=1.5),
            whiskerprops=dict(linewidth=1),
            capprops=dict(linewidth=1),
        )

        for patch, color in zip(bp["boxes"], colors_list):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
            patch.set_edgecolor("black")
            patch.set_linewidth(0.8)

        ax.set_title(METRIC_LABELS[metric], fontweight="bold")
        ax.set_xticks(positions)
        ax.set_xticklabels([APPROACH_LABELS[a] for a in APPROACH_ORDER], rotation=20, ha="right")
        ax.set_ylabel("Normalized Value")

    fig.suptitle("Distribution of Metrics Across Scaling Approaches", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(output_dir, "fig1_boxplots.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    logger.info(f"Saved: {path}")


def fig2_workload_bars(data: pd.DataFrame, output_dir: str):
    """Fig 2: Per-workload mean comparison for key metrics."""
    key_metrics = ["cpu", "memory", "latency", "cohesion"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))

    bar_width = 0.18

    for idx, metric in enumerate(key_metrics):
        ax = axes[idx]
        for j, approach in enumerate(APPROACH_ORDER):
            means = []
            stds = []
            for wl in WORKLOADS:
                subset = data[(data["approach"] == approach) & (data["workload"] == wl)]
                means.append(subset[metric].mean())
                stds.append(subset[metric].std() / np.sqrt(len(subset)))  # SE

            x = np.arange(len(WORKLOADS))
            ax.bar(
                x + j * bar_width, means, bar_width,
                yerr=stds, label=APPROACH_LABELS[approach],
                color=COLORS[approach], alpha=0.8, edgecolor="black", linewidth=0.5,
                capsize=2, error_kw={"linewidth": 0.8},
            )

        ax.set_title(METRIC_LABELS[metric], fontweight="bold")
        ax.set_xticks(np.arange(len(WORKLOADS)) + bar_width * 1.5)
        ax.set_xticklabels([WORKLOAD_LABELS[w] for w in WORKLOADS])
        ax.set_ylabel("Mean Value")

        if idx == 0:
            ax.legend(fontsize=7, loc="upper left")

    fig.suptitle("Per-Workload Comparison of Scaling Approaches", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, "fig2_workload_bars.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    logger.info(f"Saved: {path}")


def fig3_adaptation_timeline(data_dir: str, output_dir: str):
    """Fig 3: AMOF adaptation actions over time for one experiment."""
    json_files = sorted(glob.glob(os.path.join(data_dir, "AMOF_*_adaptations.json")))
    if not json_files:
        logger.warning("No adaptation logs found, skipping fig3")
        return

    # Use the first W2_STRESS experiment for a good example
    target_file = None
    for f in json_files:
        if "W2_STRESS_RUN1" in f or "W3_EXTREME_RUN1" in f:
            target_file = f
            break
    if not target_file:
        target_file = json_files[0]

    with open(target_file) as f:
        adaptations = json.load(f)

    if not adaptations:
        logger.warning("Empty adaptation log, skipping fig3")
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True,
                                     gridspec_kw={"height_ratios": [2, 1]})

    # Parse timestamps relative to first
    steps = [a["step"] for a in adaptations]
    rewards = [a["reward"] for a in adaptations]
    actions = [a["action"] for a in adaptations]
    services = [a["service"] for a in adaptations]

    action_colors = {
        "SPLIT": "#2196F3",
        "MERGE": "#FF9800",
        "RECONFIGURE_COUPLING": "#9C27B0",
        "ADJUST_COHESION": "#4CAF50",
    }

    # Top: rewards over time
    ax1.plot(range(len(rewards)), rewards, "o-", color="#333", markersize=4, linewidth=1)
    ax1.axhline(y=0, color="green", linestyle="--", alpha=0.5, linewidth=0.8)
    ax1.fill_between(range(len(rewards)), rewards, 0,
                      where=[r > 0 for r in rewards], alpha=0.2, color="green")
    ax1.fill_between(range(len(rewards)), rewards, 0,
                      where=[r <= 0 for r in rewards], alpha=0.2, color="red")
    ax1.set_ylabel("Reward")
    ax1.set_title(f"AMOF Adaptation Timeline — {os.path.basename(target_file).replace('_adaptations.json', '')}",
                  fontweight="bold")

    # Bottom: action types as colored markers
    for i, (action, service) in enumerate(zip(actions, services)):
        color = action_colors.get(action, "gray")
        ax2.scatter(i, 0.5, c=color, s=80, marker="s", edgecolors="black", linewidth=0.5, zorder=3)
        if len(adaptations) < 30:
            ax2.text(i, 0.1, service[:8], rotation=45, ha="right", fontsize=6, alpha=0.7)

    ax2.set_ylim(-0.2, 1.2)
    ax2.set_xlabel("Adaptation Number")
    ax2.set_ylabel("Action")
    ax2.set_yticks([])

    # Legend for actions
    legend_elements = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor=c, markersize=8,
               markeredgecolor="black", label=a.replace("_", " ").title())
        for a, c in action_colors.items()
    ]
    ax2.legend(handles=legend_elements, loc="upper right", ncol=2, fontsize=7)

    plt.tight_layout()
    path = os.path.join(output_dir, "fig3_adaptation_timeline.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    logger.info(f"Saved: {path}")


def fig4_effect_size_heatmap(stats_dir: str, output_dir: str):
    """Fig 4: Heatmap of Cohen's d effect sizes."""
    tests_path = os.path.join(stats_dir, "pairwise_tests.csv")
    if not os.path.exists(tests_path):
        logger.warning("pairwise_tests.csv not found, skipping fig4")
        return

    tests = pd.read_csv(tests_path)
    metrics = ["cpu", "memory", "latency", "coupling", "cohesion", "granularity"]
    comparisons = ["AMOF vs STATIC", "AMOF vs HPA", "AMOF vs RULE_BASED"]

    # Build matrix
    matrix = np.zeros((len(comparisons), len(metrics)))
    sig_matrix = []

    for i, comp in enumerate(comparisons):
        row_sigs = []
        for j, metric in enumerate(metrics):
            row = tests[(tests["comparison"] == comp) & (tests["metric"] == metric)]
            if len(row) > 0:
                matrix[i, j] = row.iloc[0]["cohens_d"]
                row_sigs.append(row.iloc[0]["significance"])
            else:
                row_sigs.append("ns")
        sig_matrix.append(row_sigs)

    fig, ax = plt.subplots(figsize=(9, 3.5))

    # Custom diverging colormap: green (negative=improvement) to red (positive=degradation)
    im = ax.imshow(matrix, cmap="RdYlGn_r", aspect="auto", vmin=-1, vmax=1)

    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([METRIC_LABELS[m] for m in metrics], rotation=25, ha="right")
    ax.set_yticks(range(len(comparisons)))
    ax.set_yticklabels([c.replace("AMOF vs ", "vs ") for c in comparisons])

    # Annotate with values and significance
    for i in range(len(comparisons)):
        for j in range(len(metrics)):
            val = matrix[i, j]
            sig = sig_matrix[i][j]
            color = "white" if abs(val) > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}\n{sig}", ha="center", va="center",
                    fontsize=8, color=color, fontweight="bold" if sig != "ns" else "normal")

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Cohen's d (negative = AMOF better)", fontsize=9)

    ax.set_title("Effect Size Heatmap — AMOF vs Baselines", fontweight="bold", pad=10)
    plt.tight_layout()
    path = os.path.join(output_dir, "fig4_effect_heatmap.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    logger.info(f"Saved: {path}")


def fig5_radar_chart(data: pd.DataFrame, output_dir: str):
    """Fig 5: Radar chart comparing all approaches on normalized metrics."""
    metrics = ["cpu", "memory", "latency", "coupling", "cohesion", "granularity"]

    # Compute means and normalize to [0, 1] relative to max across approaches
    approach_means = {}
    for approach in APPROACH_ORDER:
        subset = data[data["approach"] == approach]
        means = [subset[m].mean() for m in metrics]
        approach_means[approach] = means

    # Normalize each metric by its max across approaches
    max_per_metric = [max(approach_means[a][i] for a in APPROACH_ORDER) for i in range(len(metrics))]
    for approach in APPROACH_ORDER:
        approach_means[approach] = [
            v / mx if mx > 0 else 0 for v, mx in zip(approach_means[approach], max_per_metric)
        ]

    # Radar
    N = len(metrics)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

    for approach in APPROACH_ORDER:
        values = approach_means[approach] + approach_means[approach][:1]
        ax.plot(angles, values, "o-", linewidth=1.5, label=APPROACH_LABELS[approach],
                color=COLORS[approach], markersize=4)
        ax.fill(angles, values, alpha=0.1, color=COLORS[approach])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([METRIC_LABELS[m] for m in metrics], fontsize=9)
    ax.set_title("Multi-Metric Comparison\n(normalized to max)", fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)

    plt.tight_layout()
    path = os.path.join(output_dir, "fig5_radar.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    logger.info(f"Saved: {path}")


def fig6_key_metric_workload_boxes(data: pd.DataFrame, output_dir: str):
    """Fig 6: Box plots for memory and CPU broken down by workload."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))

    for row_idx, metric in enumerate(["memory", "cpu"]):
        for col_idx, wl in enumerate(WORKLOADS):
            ax = axes[row_idx, col_idx]
            box_data = []
            colors_list = []

            for approach in APPROACH_ORDER:
                vals = data[(data["approach"] == approach) & (data["workload"] == wl)][metric].dropna().values
                box_data.append(vals)
                colors_list.append(COLORS[approach])

            bp = ax.boxplot(
                box_data, widths=0.6, patch_artist=True, showfliers=False,
                showmeans=True,
                meanprops=dict(marker="D", markerfacecolor="white", markersize=3, markeredgecolor="black"),
                medianprops=dict(color="black", linewidth=1.5),
            )

            for patch, color in zip(bp["boxes"], colors_list):
                patch.set_facecolor(color)
                patch.set_alpha(0.75)
                patch.set_edgecolor("black")
                patch.set_linewidth(0.8)

            ax.set_title(f"{METRIC_LABELS[metric]} — {WORKLOAD_LABELS[wl]}", fontsize=10, fontweight="bold")
            ax.set_xticks(range(1, 5))
            ax.set_xticklabels([APPROACH_LABELS[a] for a in APPROACH_ORDER], rotation=20, ha="right", fontsize=8)

            if col_idx == 0:
                ax.set_ylabel("Normalized Value")

    fig.suptitle("Key Metrics Distribution Across Workload Conditions", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(output_dir, "fig6_workload_boxes.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    logger.info(f"Saved: {path}")


def fig7_improvement_summary(stats_dir: str, output_dir: str):
    """Fig 7: Bar chart showing % improvement of AMOF vs each baseline."""
    tests_path = os.path.join(stats_dir, "pairwise_tests.csv")
    if not os.path.exists(tests_path):
        return

    tests = pd.read_csv(tests_path)
    key_metrics = ["cpu", "memory", "latency", "cohesion"]
    comparisons = ["AMOF vs STATIC", "AMOF vs HPA", "AMOF vs RULE_BASED"]
    comp_labels = ["vs Static", "vs K8s HPA", "vs Rule-Based"]

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))

    for idx, metric in enumerate(key_metrics):
        ax = axes[idx]
        pct_changes = []
        sig_markers = []
        bar_colors = []

        for comp in comparisons:
            row = tests[(tests["comparison"] == comp) & (tests["metric"] == metric)]
            if len(row) > 0:
                pct = row.iloc[0]["pct_change"]
                sig = row.iloc[0]["significance"]
            else:
                pct = 0
                sig = "ns"
            pct_changes.append(pct)
            sig_markers.append(sig)
            bar_colors.append("#2E7D32" if pct < 0 else "#C62828")

        bars = ax.bar(range(len(comparisons)), pct_changes, color=bar_colors, alpha=0.8,
                       edgecolor="black", linewidth=0.5)

        # Add significance markers
        for i, (bar, sig) in enumerate(zip(bars, sig_markers)):
            y = bar.get_height()
            offset = 2 if y >= 0 else -4
            ax.text(bar.get_x() + bar.get_width()/2, y + offset, sig,
                    ha="center", va="bottom" if y >= 0 else "top", fontsize=9, fontweight="bold")

        ax.axhline(y=0, color="black", linewidth=0.8)
        ax.set_title(METRIC_LABELS[metric], fontweight="bold")
        ax.set_xticks(range(len(comparisons)))
        ax.set_xticklabels(comp_labels, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("% Change" if idx == 0 else "")

    fig.suptitle("AMOF Performance vs Baselines (negative = improvement for CPU/Memory/Latency)",
                 fontsize=11, fontweight="bold", y=1.03)
    plt.tight_layout()
    path = os.path.join(output_dir, "fig7_improvement_bars.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    logger.info(f"Saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="AMOF Publication Visualizations")
    parser.add_argument("--data", required=True)
    parser.add_argument("--stats", required=True, help="Directory with statistical results CSVs")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    os.makedirs(args.output, exist_ok=True)

    data = load_data(args.data)
    logger.info(f"Loaded {len(data)} rows")

    print(f"\nGenerating publication figures...")
    fig1_boxplots(data, args.output)
    fig2_workload_bars(data, args.output)
    fig3_adaptation_timeline(args.data, args.output)
    fig4_effect_size_heatmap(args.stats, args.output)
    fig5_radar_chart(data, args.output)
    fig6_key_metric_workload_boxes(data, args.output)
    fig7_improvement_summary(args.stats, args.output)

    figures = glob.glob(os.path.join(args.output, "*.pdf"))
    print(f"\n{'='*50}")
    print(f"GENERATED {len(figures)} FIGURES")
    print(f"{'='*50}")
    for f in sorted(figures):
        print(f"  {os.path.basename(f)}")
    print(f"\n  Output: {args.output}/")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
