"""
AMOF Cross-Application Comparison Analysis

Compares AMOF's effectiveness across multiple microservice applications
to demonstrate generalizability. This is the PhD-level contribution.

Generates:
    1. Cross-app summary table (AMOF vs HPA for each app)
    2. Cross-app statistical comparison
    3. Combined visualization figures
    4. LaTeX tables for paper

Usage:
    python analysis/cross_app_comparison.py \
        --apps online_boutique,sock_shop \
        --data-dirs case_studies/online_boutique/data/raw,case_studies/sock_shop/data/raw \
        --stats-dirs case_studies/online_boutique/results,case_studies/sock_shop/results \
        --output case_studies/cross_app_results
"""

import argparse
import glob
import json
import logging
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

logger = logging.getLogger(__name__)

METRICS = ["cpu", "memory", "latency", "coupling", "cohesion", "granularity"]
APPROACHES = ["STATIC", "HPA", "RULE_BASED", "AMOF"]
WORKLOADS = ["W1_NORMAL", "W2_STRESS", "W3_EXTREME"]

# --- Style ---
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

COLORS = {
    "STATIC": "#4878A8",
    "HPA": "#E8853A",
    "RULE_BASED": "#5BA05B",
    "AMOF": "#C44E52",
}
APP_COLORS = {
    "online_boutique": "#2196F3",
    "sock_shop": "#FF9800",
}
APP_LABELS = {
    "online_boutique": "Online Boutique",
    "sock_shop": "Sock Shop",
}
APPROACH_LABELS = {
    "STATIC": "Static",
    "HPA": "K8s HPA",
    "RULE_BASED": "Rule-Based",
    "AMOF": "AMOF",
}
METRIC_LABELS = {
    "cpu": "CPU Utilization",
    "memory": "Memory Utilization",
    "latency": "Latency",
    "coupling": "Coupling",
    "cohesion": "Cohesion",
    "granularity": "Granularity",
}


def load_app_data(data_dir: str, app_name: str) -> pd.DataFrame:
    """Load all CSVs for one application."""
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
                run = rest.replace(f"{wl}_", "")
                break
        else:
            df["workload"] = "UNKNOWN"
            run = "RUN1"
        df["approach"] = approach
        df["run"] = run
        df["app"] = app_name
        dfs.append(df)
    combined = pd.concat(dfs, ignore_index=True)
    logger.info(f"  {app_name}: {len(files)} CSVs, {len(combined)} rows")
    return combined


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    nx, ny = len(x), len(y)
    pooled_std = np.sqrt(((nx - 1) * x.std()**2 + (ny - 1) * y.std()**2) / (nx + ny - 2))
    if pooled_std == 0:
        return 0.0
    return (x.mean() - y.mean()) / pooled_std


def cross_app_summary(all_data: pd.DataFrame, apps: List[str]) -> pd.DataFrame:
    """Summary table: AMOF vs each baseline, per app."""
    rows = []
    for app in apps:
        app_data = all_data[all_data["app"] == app]
        amof = app_data[app_data["approach"] == "AMOF"]

        for baseline in ["STATIC", "HPA", "RULE_BASED"]:
            base = app_data[app_data["approach"] == baseline]

            for m in ["cpu", "memory", "latency"]:
                a_vals = amof[m].dropna().values
                b_vals = base[m].dropna().values
                if len(a_vals) == 0 or len(b_vals) == 0:
                    continue

                t_stat, p_value = stats.ttest_ind(a_vals, b_vals, equal_var=False)
                d = cohens_d(a_vals, b_vals)
                pct = ((a_vals.mean() - b_vals.mean()) / b_vals.mean() * 100) if b_vals.mean() != 0 else 0

                sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"

                abs_d = abs(d)
                if abs_d < 0.2:
                    effect = "negligible"
                elif abs_d < 0.5:
                    effect = "small"
                elif abs_d < 0.8:
                    effect = "medium"
                else:
                    effect = "large"

                rows.append({
                    "app": APP_LABELS.get(app, app),
                    "comparison": f"AMOF vs {baseline}",
                    "metric": m,
                    "amof_mean": round(a_vals.mean(), 6),
                    "baseline_mean": round(b_vals.mean(), 6),
                    "pct_change": round(pct, 2),
                    "p_value": p_value,
                    "significance": sig,
                    "cohens_d": round(d, 4),
                    "effect_size": effect,
                })
    return pd.DataFrame(rows)


def cross_app_per_workload(all_data: pd.DataFrame, apps: List[str]) -> pd.DataFrame:
    """Per-workload comparison across apps."""
    rows = []
    for app in apps:
        app_data = all_data[all_data["app"] == app]
        amof = app_data[app_data["approach"] == "AMOF"]

        for wl in WORKLOADS:
            amof_wl = amof[amof["workload"] == wl]
            for baseline in ["HPA"]:  # Focus on HPA as primary comparison
                base_wl = app_data[(app_data["approach"] == baseline) & (app_data["workload"] == wl)]

                for m in ["cpu", "memory", "latency"]:
                    a = amof_wl[m].dropna().values
                    b = base_wl[m].dropna().values
                    if len(a) == 0 or len(b) == 0:
                        continue
                    t_stat, p_value = stats.ttest_ind(a, b, equal_var=False)
                    d = cohens_d(a, b)
                    pct = ((a.mean() - b.mean()) / b.mean() * 100) if b.mean() != 0 else 0
                    sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"

                    rows.append({
                        "app": APP_LABELS.get(app, app),
                        "workload": wl,
                        "metric": m,
                        "amof_mean": round(a.mean(), 6),
                        "hpa_mean": round(b.mean(), 6),
                        "pct_change": round(pct, 2),
                        "significance": sig,
                        "cohens_d": round(d, 4),
                    })
    return pd.DataFrame(rows)


def adaptation_comparison(data_dirs: List[str], apps: List[str]) -> pd.DataFrame:
    """Compare adaptation behavior across apps."""
    rows = []
    for app, data_dir in zip(apps, data_dirs):
        json_files = sorted(glob.glob(os.path.join(data_dir, "AMOF_*_adaptations.json")))
        all_adaptations = []
        for f in json_files:
            with open(f) as fh:
                all_adaptations.extend(json.load(fh))

        if not all_adaptations:
            rows.append({
                "app": APP_LABELS.get(app, app),
                "total_adaptations": 0,
                "avg_reward": 0,
                "positive_pct": 0,
                "n_experiments": len(json_files),
                "adaptations_per_exp": 0,
            })
            continue

        rewards = [a["reward"] for a in all_adaptations]
        rows.append({
            "app": APP_LABELS.get(app, app),
            "total_adaptations": len(all_adaptations),
            "avg_reward": round(np.mean(rewards), 6),
            "positive_pct": round(sum(1 for r in rewards if r > 0) / len(rewards) * 100, 1),
            "n_experiments": len(json_files),
            "adaptations_per_exp": round(len(all_adaptations) / len(json_files), 1),
        })
    return pd.DataFrame(rows)


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def fig_cross_app_bars(all_data: pd.DataFrame, apps: List[str], output_dir: str):
    """Fig: Side-by-side bar chart — AMOF vs HPA % change for each app."""
    key_metrics = ["cpu", "memory", "latency"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))

    bar_width = 0.3

    for idx, metric in enumerate(key_metrics):
        ax = axes[idx]
        pct_changes = []
        significances = []

        for i, app in enumerate(apps):
            app_data = all_data[all_data["app"] == app]
            amof = app_data[app_data["approach"] == "AMOF"][metric].dropna().values
            hpa = app_data[app_data["approach"] == "HPA"][metric].dropna().values

            if len(amof) > 0 and len(hpa) > 0 and hpa.mean() != 0:
                pct = (amof.mean() - hpa.mean()) / hpa.mean() * 100
                _, p = stats.ttest_ind(amof, hpa, equal_var=False)
                sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            else:
                pct = 0
                sig = "ns"

            pct_changes.append(pct)
            significances.append(sig)

        colors = ["#2E7D32" if p < 0 else "#C62828" for p in pct_changes]
        x = np.arange(len(apps))
        bars = ax.bar(x, pct_changes, bar_width * 2, color=colors, alpha=0.8,
                      edgecolor="black", linewidth=0.5)

        for i, (bar, sig) in enumerate(zip(bars, significances)):
            y = bar.get_height()
            offset = 2 if y >= 0 else -3
            ax.text(bar.get_x() + bar.get_width()/2, y + offset, sig,
                    ha="center", va="bottom" if y >= 0 else "top",
                    fontsize=10, fontweight="bold")

        ax.axhline(y=0, color="black", linewidth=0.8)
        ax.set_title(METRIC_LABELS[metric], fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([APP_LABELS.get(a, a) for a in apps], fontsize=9)
        ax.set_ylabel("% Change vs HPA" if idx == 0 else "")

    fig.suptitle("AMOF vs Kubernetes HPA — Cross-Application Comparison",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, "fig_cross_app_vs_hpa.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    logger.info(f"Saved: {path}")


def fig_cross_app_workload_heatmap(all_data: pd.DataFrame, apps: List[str], output_dir: str):
    """Fig: Heatmap of % change (AMOF vs HPA) per app × workload × metric."""
    key_metrics = ["cpu", "memory", "latency"]
    n_apps = len(apps)
    n_wl = len(WORKLOADS)

    fig, axes = plt.subplots(1, len(key_metrics), figsize=(14, 3 + n_apps))

    for idx, metric in enumerate(key_metrics):
        ax = axes[idx]
        matrix = np.zeros((n_apps * n_wl, 1))
        labels = []

        for i, app in enumerate(apps):
            app_data = all_data[all_data["app"] == app]
            for j, wl in enumerate(WORKLOADS):
                amof = app_data[(app_data["approach"] == "AMOF") & (app_data["workload"] == wl)][metric].dropna().values
                hpa = app_data[(app_data["approach"] == "HPA") & (app_data["workload"] == wl)][metric].dropna().values

                if len(amof) > 0 and len(hpa) > 0 and hpa.mean() != 0:
                    pct = (amof.mean() - hpa.mean()) / hpa.mean() * 100
                    _, p = stats.ttest_ind(amof, hpa, equal_var=False)
                    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
                else:
                    pct = 0
                    sig = ""

                row_idx = i * n_wl + j
                matrix[row_idx, 0] = pct
                wl_label = {"W1_NORMAL": "W1", "W2_STRESS": "W2", "W3_EXTREME": "W3"}[wl]
                labels.append(f"{APP_LABELS.get(app, app)[:8]} {wl_label}")

        # Reshape for proper heatmap
        matrix_2d = matrix.reshape(n_apps, n_wl)
        row_labels = [APP_LABELS.get(a, a) for a in apps]
        col_labels = ["Normal", "Stress", "Extreme"]

        vmax = max(abs(matrix_2d.min()), abs(matrix_2d.max()), 10)
        im = ax.imshow(matrix_2d, cmap="RdYlGn_r", aspect="auto", vmin=-vmax, vmax=vmax)

        ax.set_xticks(range(n_wl))
        ax.set_xticklabels(col_labels, fontsize=9)
        ax.set_yticks(range(n_apps))
        ax.set_yticklabels(row_labels, fontsize=9)
        ax.set_title(METRIC_LABELS[metric], fontweight="bold")

        # Annotate
        for i in range(n_apps):
            for j in range(n_wl):
                val = matrix_2d[i, j]
                color = "white" if abs(val) > vmax * 0.6 else "black"
                # Get significance
                app_data = all_data[all_data["app"] == apps[i]]
                amof = app_data[(app_data["approach"] == "AMOF") & (app_data["workload"] == WORKLOADS[j])][metric].dropna().values
                hpa = app_data[(app_data["approach"] == "HPA") & (app_data["workload"] == WORKLOADS[j])][metric].dropna().values
                if len(amof) > 0 and len(hpa) > 0:
                    _, p = stats.ttest_ind(amof, hpa, equal_var=False)
                    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
                else:
                    sig = ""
                ax.text(j, i, f"{val:.1f}%\n{sig}", ha="center", va="center",
                        fontsize=8, color=color, fontweight="bold" if sig else "normal")

    fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02, label="% Change (AMOF vs HPA)")
    fig.suptitle("Cross-Application Performance — AMOF vs HPA by Workload",
                 fontsize=12, fontweight="bold", y=1.05)
    plt.tight_layout()
    path = os.path.join(output_dir, "fig_cross_app_workload_heatmap.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    logger.info(f"Saved: {path}")


def fig_cross_app_combined_boxes(all_data: pd.DataFrame, apps: List[str], output_dir: str):
    """Fig: Combined box plots for key metrics across both apps."""
    key_metrics = ["cpu", "memory", "latency"]
    n_apps = len(apps)

    fig, axes = plt.subplots(n_apps, len(key_metrics), figsize=(12, 4 * n_apps))
    if n_apps == 1:
        axes = axes.reshape(1, -1)

    for row, app in enumerate(apps):
        app_data = all_data[all_data["app"] == app]
        for col, metric in enumerate(key_metrics):
            ax = axes[row, col]
            box_data = []
            colors_list = []

            for approach in APPROACHES:
                vals = app_data[app_data["approach"] == approach][metric].dropna().values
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

            if row == 0:
                ax.set_title(METRIC_LABELS[metric], fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{APP_LABELS.get(app, app)}\nNormalized Value", fontweight="bold")

            ax.set_xticks(range(1, 5))
            ax.set_xticklabels([APPROACH_LABELS[a] for a in APPROACHES], rotation=20, ha="right", fontsize=8)

    fig.suptitle("Metric Distributions Across Applications and Approaches",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(output_dir, "fig_cross_app_boxes.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    logger.info(f"Saved: {path}")


def fig_adaptation_comparison(data_dirs: List[str], apps: List[str], output_dir: str):
    """Fig: Adaptation behavior comparison across apps."""
    fig, axes = plt.subplots(1, len(apps), figsize=(6 * len(apps), 4))
    if len(apps) == 1:
        axes = [axes]

    action_colors = {
        "SPLIT": "#2196F3",
        "MERGE": "#FF9800",
        "RECONFIGURE_COUPLING": "#9C27B0",
        "ADJUST_COHESION": "#4CAF50",
    }

    for idx, (app, data_dir) in enumerate(zip(apps, data_dirs)):
        ax = axes[idx]
        json_files = sorted(glob.glob(os.path.join(data_dir, "AMOF_*_adaptations.json")))

        action_counts = {}
        total_rewards = []
        for f in json_files:
            with open(f) as fh:
                adaptations = json.load(fh)
            for a in adaptations:
                action = a["action"]
                action_counts[action] = action_counts.get(action, 0) + 1
                total_rewards.append(a["reward"])

        if action_counts:
            actions = list(action_counts.keys())
            counts = list(action_counts.values())
            colors = [action_colors.get(a, "gray") for a in actions]
            short_labels = [a.replace("RECONFIGURE_COUPLING", "RECONFIG").replace("ADJUST_COHESION", "ADJ_COH")
                           for a in actions]

            bars = ax.bar(range(len(actions)), counts, color=colors, alpha=0.8,
                         edgecolor="black", linewidth=0.5)
            ax.set_xticks(range(len(actions)))
            ax.set_xticklabels(short_labels, rotation=30, ha="right", fontsize=8)

            # Add count labels
            for bar, count in zip(bars, counts):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                        str(count), ha="center", fontsize=9)

        ax.set_title(f"{APP_LABELS.get(app, app)}\n(avg reward: {np.mean(total_rewards):.4f})" if total_rewards
                     else f"{APP_LABELS.get(app, app)}\n(no adaptations)",
                     fontweight="bold")
        ax.set_ylabel("Count" if idx == 0 else "")

    fig.suptitle("AMOF Adaptation Action Distribution — Cross-Application",
                 fontsize=12, fontweight="bold", y=1.03)
    plt.tight_layout()
    path = os.path.join(output_dir, "fig_adaptation_comparison.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    logger.info(f"Saved: {path}")


def generate_cross_app_latex(summary: pd.DataFrame) -> str:
    """Generate LaTeX table for cross-app comparison."""
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Cross-application comparison — AMOF vs baselines}",
        r"\label{tab:cross_app}",
        r"\begin{tabular}{llllrrrrl}",
        r"\hline",
        r"Application & Comparison & Metric & AMOF & Baseline & \%Change & Cohen's $d$ & Sig. \\",
        r"\hline",
    ]
    for _, row in summary.iterrows():
        p_str = f"{row['p_value']:.2e}" if row['p_value'] < 0.001 else f"{row['p_value']:.4f}"
        lines.append(
            f"{row['app']} & {row['comparison']} & {row['metric']} & "
            f"{row['amof_mean']:.4f} & {row['baseline_mean']:.4f} & "
            f"{row['pct_change']:+.1f}\\% & {row['cohens_d']:.3f} & {row['significance']} \\\\"
        )
    lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="AMOF Cross-Application Comparison")
    parser.add_argument("--apps", required=True, help="Comma-separated app names")
    parser.add_argument("--data-dirs", required=True, help="Comma-separated data directories")
    parser.add_argument("--stats-dirs", required=True, help="Comma-separated stats directories")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    os.makedirs(args.output, exist_ok=True)
    os.makedirs(os.path.join(args.output, "figures"), exist_ok=True)

    apps = [a.strip() for a in args.apps.split(",")]
    data_dirs = [d.strip() for d in args.data_dirs.split(",")]
    stats_dirs = [s.strip() for s in args.stats_dirs.split(",")]

    print("=" * 70)
    print("AMOF CROSS-APPLICATION COMPARISON")
    print("=" * 70)
    print(f"  Applications: {apps}")
    print(f"  Data dirs: {data_dirs}")
    print("=" * 70)

    # 1. Load all data
    print("\n[1] Loading data from all applications...")
    all_data = pd.concat([load_app_data(d, a) for d, a in zip(data_dirs, apps)], ignore_index=True)
    logger.info(f"Combined: {len(all_data)} total rows across {len(apps)} apps")

    # 2. Cross-app summary
    print("\n" + "=" * 70)
    print("2. CROSS-APPLICATION SUMMARY (AMOF vs Baselines)")
    print("=" * 70)
    summary = cross_app_summary(all_data, apps)
    display_cols = ["app", "comparison", "metric", "pct_change", "significance", "cohens_d", "effect_size"]
    print(summary[display_cols].to_string(index=False))
    summary.to_csv(os.path.join(args.output, "cross_app_summary.csv"), index=False)

    # 3. Per-workload cross-app (AMOF vs HPA)
    print("\n" + "=" * 70)
    print("3. PER-WORKLOAD COMPARISON (AMOF vs HPA)")
    print("=" * 70)
    wl_comp = cross_app_per_workload(all_data, apps)
    print(wl_comp.to_string(index=False))
    wl_comp.to_csv(os.path.join(args.output, "cross_app_per_workload.csv"), index=False)

    # 4. Adaptation comparison
    print("\n" + "=" * 70)
    print("4. ADAPTATION BEHAVIOR COMPARISON")
    print("=" * 70)
    adapt_comp = adaptation_comparison(data_dirs, apps)
    print(adapt_comp.to_string(index=False))
    adapt_comp.to_csv(os.path.join(args.output, "adaptation_comparison.csv"), index=False)

    # 5. Key findings
    print("\n" + "=" * 70)
    print("5. KEY CROSS-APPLICATION FINDINGS")
    print("=" * 70)

    # Focus on AMOF vs HPA
    hpa_summary = summary[summary["comparison"] == "AMOF vs HPA"]
    print("\n  AMOF vs HPA (Industry Standard):")
    for _, row in hpa_summary.iterrows():
        direction = "↓" if row["pct_change"] < 0 else "↑"
        print(f"    {row['app']:20s} | {row['metric']:8s}: {row['pct_change']:+.1f}% {direction} "
              f"(p={row['p_value']:.2e}, d={row['cohens_d']:.3f}) {row['significance']}")

    # Consistency check
    print("\n  Consistency across applications:")
    for m in ["cpu", "memory", "latency"]:
        app_results = []
        for app in apps:
            row = hpa_summary[(hpa_summary["app"] == APP_LABELS.get(app, app)) & (hpa_summary["metric"] == m)]
            if len(row) > 0:
                app_results.append({
                    "app": app,
                    "pct": row.iloc[0]["pct_change"],
                    "sig": row.iloc[0]["significance"],
                })
        if app_results:
            all_negative = all(r["pct"] < 0 for r in app_results)
            all_sig = all(r["sig"] != "ns" for r in app_results)
            status = "✓ CONSISTENT" if all_negative and all_sig else "△ MIXED" if all_negative else "✗ INCONSISTENT"
            print(f"    {m:8s}: {status} — " +
                  ", ".join(f"{r['app']}={r['pct']:+.1f}%({r['sig']})" for r in app_results))

    # 6. Visualizations
    print("\n" + "=" * 70)
    print("6. GENERATING CROSS-APPLICATION FIGURES")
    print("=" * 70)
    fig_dir = os.path.join(args.output, "figures")
    fig_cross_app_bars(all_data, apps, fig_dir)
    fig_cross_app_workload_heatmap(all_data, apps, fig_dir)
    fig_cross_app_combined_boxes(all_data, apps, fig_dir)
    fig_adaptation_comparison(data_dirs, apps, fig_dir)

    # 7. LaTeX table
    latex = generate_cross_app_latex(summary)
    with open(os.path.join(args.output, "table_cross_app.tex"), "w") as f:
        f.write(latex)
    print(f"\n  LaTeX table: {args.output}/table_cross_app.tex")

    print("\n" + "=" * 70)
    print("CROSS-APPLICATION ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"  Results: {args.output}/")
    print(f"  Figures: {fig_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
