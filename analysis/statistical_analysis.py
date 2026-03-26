"""
AMOF Statistical Analysis — Phase 6

Complete analysis pipeline for PhD paper:
    1. Descriptive statistics per approach × workload
    2. Pairwise t-tests (AMOF vs each baseline)
    3. Cohen's d effect sizes
    4. Per-workload breakdown
    5. AMOF adaptation analysis
    6. Publication-ready tables

Usage:
    python analysis/statistical_analysis.py \
        --data case_studies/online_boutique/data/raw \
        --output case_studies/online_boutique/results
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

logger = logging.getLogger(__name__)

METRICS = ["cpu", "memory", "latency", "coupling", "cohesion", "granularity"]
APPROACHES = ["STATIC", "HPA", "RULE_BASED", "AMOF"]
WORKLOADS = ["W1_NORMAL", "W2_STRESS", "W3_EXTREME"]


def load_all_data(data_dir: str) -> pd.DataFrame:
    """Load and tag all experiment CSVs."""
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        basename = os.path.basename(f).replace(".csv", "")
        parts = basename.split("_")
        # Extract approach, workload, run
        if "RULE_BASED" in basename:
            approach = "RULE_BASED"
            rest = basename.replace("RULE_BASED_", "")
        else:
            approach = parts[0]
            rest = "_".join(parts[1:])

        for wl in WORKLOADS:
            if wl in rest:
                workload = wl
                run = rest.replace(f"{wl}_", "")
                break
        else:
            workload = "UNKNOWN"
            run = "RUN1"

        df["approach"] = approach
        df["workload"] = workload
        df["run"] = run
        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)
    logger.info(f"Loaded {len(files)} CSVs, {len(combined)} total rows")
    return combined


def descriptive_stats(data: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics per approach."""
    rows = []
    for approach in APPROACHES:
        subset = data[data["approach"] == approach]
        if len(subset) == 0:
            continue
        row = {"approach": approach, "n_samples": len(subset)}
        for m in METRICS:
            row[f"{m}_mean"] = subset[m].mean()
            row[f"{m}_std"] = subset[m].std()
            row[f"{m}_median"] = subset[m].median()
        rows.append(row)
    return pd.DataFrame(rows)


def descriptive_by_workload(data: pd.DataFrame) -> pd.DataFrame:
    """Descriptive stats per approach × workload."""
    rows = []
    for approach in APPROACHES:
        for wl in WORKLOADS:
            subset = data[(data["approach"] == approach) & (data["workload"] == wl)]
            if len(subset) == 0:
                continue
            row = {"approach": approach, "workload": wl, "n_samples": len(subset)}
            for m in METRICS:
                row[f"{m}_mean"] = subset[m].mean()
                row[f"{m}_std"] = subset[m].std()
            rows.append(row)
    return pd.DataFrame(rows)


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Cohen's d effect size."""
    nx, ny = len(x), len(y)
    pooled_std = np.sqrt(((nx - 1) * x.std()**2 + (ny - 1) * y.std()**2) / (nx + ny - 2))
    if pooled_std == 0:
        return 0.0
    return (x.mean() - y.mean()) / pooled_std


def pairwise_tests(data: pd.DataFrame) -> pd.DataFrame:
    """Run pairwise t-tests: AMOF vs each baseline for all metrics."""
    amof_data = data[data["approach"] == "AMOF"]
    rows = []

    for baseline in ["STATIC", "HPA", "RULE_BASED"]:
        base_data = data[data["approach"] == baseline]

        for m in METRICS:
            amof_vals = amof_data[m].dropna().values
            base_vals = base_data[m].dropna().values

            t_stat, p_value = stats.ttest_ind(amof_vals, base_vals, equal_var=False)
            d = cohens_d(amof_vals, base_vals)

            amof_mean = amof_vals.mean()
            base_mean = base_vals.mean()
            pct_change = ((amof_mean - base_mean) / base_mean * 100) if base_mean != 0 else 0

            # Significance markers
            if p_value < 0.001:
                sig = "***"
            elif p_value < 0.01:
                sig = "**"
            elif p_value < 0.05:
                sig = "*"
            else:
                sig = "ns"

            # Effect size interpretation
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
                "comparison": f"AMOF vs {baseline}",
                "metric": m,
                "amof_mean": round(amof_mean, 6),
                "baseline_mean": round(base_mean, 6),
                "pct_change": round(pct_change, 2),
                "t_statistic": round(t_stat, 4),
                "p_value": p_value,
                "significance": sig,
                "cohens_d": round(d, 4),
                "effect_size": effect,
            })

    return pd.DataFrame(rows)


def per_workload_tests(data: pd.DataFrame) -> pd.DataFrame:
    """T-tests per workload: AMOF vs baselines, broken down by W1/W2/W3."""
    rows = []
    for wl in WORKLOADS:
        amof = data[(data["approach"] == "AMOF") & (data["workload"] == wl)]
        for baseline in ["STATIC", "HPA", "RULE_BASED"]:
            base = data[(data["approach"] == baseline) & (data["workload"] == wl)]
            for m in METRICS:
                a = amof[m].dropna().values
                b = base[m].dropna().values
                if len(a) == 0 or len(b) == 0:
                    continue
                t_stat, p_value = stats.ttest_ind(a, b, equal_var=False)
                d = cohens_d(a, b)
                sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
                rows.append({
                    "workload": wl,
                    "comparison": f"AMOF vs {baseline}",
                    "metric": m,
                    "amof_mean": round(a.mean(), 6),
                    "baseline_mean": round(b.mean(), 6),
                    "pct_change": round((a.mean() - b.mean()) / b.mean() * 100, 2) if b.mean() != 0 else 0,
                    "p_value": p_value,
                    "significance": sig,
                    "cohens_d": round(d, 4),
                })
    return pd.DataFrame(rows)


def per_run_means(data: pd.DataFrame) -> pd.DataFrame:
    """Compute per-run means for ANOVA-style analysis."""
    rows = []
    for approach in APPROACHES:
        for wl in WORKLOADS:
            for run in data["run"].unique():
                subset = data[
                    (data["approach"] == approach) &
                    (data["workload"] == wl) &
                    (data["run"] == run)
                ]
                if len(subset) == 0:
                    continue
                row = {"approach": approach, "workload": wl, "run": run}
                for m in METRICS:
                    row[m] = subset[m].mean()
                rows.append(row)
    return pd.DataFrame(rows)


def run_anova(run_means: pd.DataFrame) -> pd.DataFrame:
    """One-way ANOVA across approaches for each metric."""
    rows = []
    for m in METRICS:
        groups = []
        for approach in APPROACHES:
            vals = run_means[run_means["approach"] == approach][m].dropna().values
            if len(vals) > 0:
                groups.append(vals)
        if len(groups) >= 2:
            f_stat, p_value = stats.f_oneway(*groups)
            sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
            rows.append({
                "metric": m,
                "f_statistic": round(f_stat, 4),
                "p_value": p_value,
                "significance": sig,
            })
    return pd.DataFrame(rows)


def adaptation_analysis(data_dir: str) -> Dict:
    """Analyze AMOF adaptation logs."""
    json_files = sorted(glob.glob(os.path.join(data_dir, "AMOF_*_adaptations.json")))
    if not json_files:
        return {"note": "No adaptation logs found"}

    all_adaptations = []
    for f in json_files:
        with open(f) as fh:
            adaptations = json.load(fh)
            all_adaptations.extend(adaptations)

    if not all_adaptations:
        return {"note": "No adaptations recorded"}

    rewards = [a["reward"] for a in all_adaptations]
    actions = [a["action"] for a in all_adaptations]
    services = [a["service"] for a in all_adaptations]

    # Action distribution
    action_counts = {}
    for a in actions:
        action_counts[a] = action_counts.get(a, 0) + 1

    # Service distribution
    svc_counts = {}
    for s in services:
        svc_counts[s] = svc_counts.get(s, 0) + 1

    # Reward stats
    result = {
        "total_adaptations": len(all_adaptations),
        "avg_reward": round(np.mean(rewards), 6),
        "std_reward": round(np.std(rewards), 6),
        "min_reward": round(np.min(rewards), 6),
        "max_reward": round(np.max(rewards), 6),
        "positive_reward_pct": round(sum(1 for r in rewards if r > 0) / len(rewards) * 100, 1),
        "action_distribution": action_counts,
        "service_distribution": svc_counts,
        "n_adaptation_logs": len(json_files),
    }
    return result


def generate_latex_table(desc: pd.DataFrame) -> str:
    """Generate LaTeX table for descriptive statistics."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Descriptive statistics across approaches — Online Boutique}",
        r"\label{tab:descriptive}",
        r"\begin{tabular}{lcccccc}",
        r"\hline",
        r"Approach & CPU & Memory & Latency & Coupling & Cohesion & Granularity \\",
        r"\hline",
    ]
    for _, row in desc.iterrows():
        line = f"{row['approach']}"
        for m in METRICS:
            mean = row[f"{m}_mean"]
            std = row[f"{m}_std"]
            line += f" & {mean:.4f}±{std:.4f}"
        line += r" \\"
        lines.append(line)
    lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def generate_comparison_latex(tests: pd.DataFrame) -> str:
    """Generate LaTeX table for pairwise comparisons."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Pairwise comparisons — AMOF vs baselines}",
        r"\label{tab:pairwise}",
        r"\begin{tabular}{llrrrrl}",
        r"\hline",
        r"Comparison & Metric & \%Change & $t$ & $p$ & Cohen's $d$ & Sig. \\",
        r"\hline",
    ]
    for _, row in tests.iterrows():
        p_str = f"{row['p_value']:.2e}" if row['p_value'] < 0.001 else f"{row['p_value']:.4f}"
        lines.append(
            f"{row['comparison']} & {row['metric']} & "
            f"{row['pct_change']:+.1f}\\% & {row['t_statistic']:.2f} & "
            f"{p_str} & {row['cohens_d']:.3f} & {row['significance']} \\\\"
        )
    lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="AMOF Statistical Analysis")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    os.makedirs(args.output, exist_ok=True)

    # Load data
    data = load_all_data(args.data)

    # 1. Descriptive statistics
    print("\n" + "=" * 70)
    print("1. DESCRIPTIVE STATISTICS")
    print("=" * 70)
    desc = descriptive_stats(data)
    print(desc.to_string(index=False))
    desc.to_csv(os.path.join(args.output, "descriptive_stats.csv"), index=False)

    # 2. Per-workload descriptive
    print("\n" + "=" * 70)
    print("2. PER-WORKLOAD DESCRIPTIVE STATISTICS")
    print("=" * 70)
    desc_wl = descriptive_by_workload(data)
    print(desc_wl.to_string(index=False))
    desc_wl.to_csv(os.path.join(args.output, "descriptive_by_workload.csv"), index=False)

    # 3. Pairwise t-tests
    print("\n" + "=" * 70)
    print("3. PAIRWISE T-TESTS (AMOF vs Baselines)")
    print("=" * 70)
    tests = pairwise_tests(data)
    # Display key columns
    display_cols = ["comparison", "metric", "pct_change", "p_value", "significance", "cohens_d", "effect_size"]
    print(tests[display_cols].to_string(index=False))
    tests.to_csv(os.path.join(args.output, "pairwise_tests.csv"), index=False)

    # 4. Per-workload t-tests
    print("\n" + "=" * 70)
    print("4. PER-WORKLOAD T-TESTS")
    print("=" * 70)
    wl_tests = per_workload_tests(data)
    display_cols_wl = ["workload", "comparison", "metric", "pct_change", "significance", "cohens_d"]
    print(wl_tests[display_cols_wl].to_string(index=False))
    wl_tests.to_csv(os.path.join(args.output, "per_workload_tests.csv"), index=False)

    # 5. ANOVA
    print("\n" + "=" * 70)
    print("5. ONE-WAY ANOVA (across approaches)")
    print("=" * 70)
    run_means = per_run_means(data)
    anova = run_anova(run_means)
    print(anova.to_string(index=False))
    anova.to_csv(os.path.join(args.output, "anova_results.csv"), index=False)

    # 6. Adaptation analysis
    print("\n" + "=" * 70)
    print("6. AMOF ADAPTATION ANALYSIS")
    print("=" * 70)
    adapt = adaptation_analysis(args.data)
    for k, v in adapt.items():
        print(f"  {k}: {v}")
    with open(os.path.join(args.output, "adaptation_analysis.json"), "w") as f:
        json.dump(adapt, f, indent=2)

    # 7. Summary — key findings
    print("\n" + "=" * 70)
    print("7. KEY FINDINGS SUMMARY")
    print("=" * 70)

    sig_improvements = tests[(tests["pct_change"] < 0) & (tests["significance"] != "ns")]
    sig_degradations = tests[(tests["pct_change"] > 0) & (tests["significance"] != "ns")]

    print("\n  AMOF Significant Improvements (lower is better for cpu/memory/latency/coupling):")
    for _, row in sig_improvements.iterrows():
        print(f"    {row['comparison']} | {row['metric']}: {row['pct_change']:+.1f}% (p={row['p_value']:.2e}, d={row['cohens_d']:.3f})")

    print("\n  AMOF Significant Degradations:")
    for _, row in sig_degradations.iterrows():
        print(f"    {row['comparison']} | {row['metric']}: {row['pct_change']:+.1f}% (p={row['p_value']:.2e}, d={row['cohens_d']:.3f})")

    # 8. LaTeX tables
    latex_desc = generate_latex_table(desc)
    with open(os.path.join(args.output, "table_descriptive.tex"), "w") as f:
        f.write(latex_desc)

    latex_comp = generate_comparison_latex(tests)
    with open(os.path.join(args.output, "table_pairwise.tex"), "w") as f:
        f.write(latex_comp)

    print(f"\n  All results saved to: {args.output}/")
    print(f"  LaTeX tables: table_descriptive.tex, table_pairwise.tex")
    print("=" * 70)


if __name__ == "__main__":
    main()
