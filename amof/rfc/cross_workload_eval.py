"""
RFC Cross-Workload Evaluation

Trains on W1_NORMAL data, tests on W2_STRESS and W3_EXTREME.
This demonstrates the RFC generalizes across workload conditions.

Usage:
    python -m amof.rfc.cross_workload_eval \
        --data case_studies/online_boutique/data/raw \
        --output case_studies/online_boutique/data/models \
        --framework-config config/framework_config.yaml
"""

import argparse
import glob
import json
import logging
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from amof.rfc.labeler import DegradationLabeler

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = ["cpu", "memory", "latency", "coupling", "cohesion", "granularity"]


def load_by_workload(data_dir: str, labeler: DegradationLabeler):
    """Load CSVs grouped by workload type."""
    workloads = {}
    for f in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        basename = os.path.basename(f)
        df = pd.read_csv(f)
        if "error_rate" not in df.columns:
            df["error_rate"] = 0.0
        df = labeler.label_dataframe(df)
        df = df.dropna(subset=FEATURE_COLUMNS)

        if "W1_NORMAL" in basename:
            workloads.setdefault("W1_NORMAL", []).append(df)
        elif "W2_STRESS" in basename:
            workloads.setdefault("W2_STRESS", []).append(df)
        elif "W3_EXTREME" in basename:
            workloads.setdefault("W3_EXTREME", []).append(df)

    return {k: pd.concat(v, ignore_index=True) for k, v in workloads.items()}


def evaluate(model, X, y, name):
    """Evaluate and return metrics dict."""
    y_pred = model.predict(X)
    m = {
        "accuracy": round(accuracy_score(y, y_pred), 4),
        "precision": round(precision_score(y, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y, y_pred, zero_division=0), 4),
        "n_samples": len(y),
        "n_degraded": int(y.sum()),
    }
    logger.info(f"  {name}: acc={m['accuracy']} prec={m['precision']} rec={m['recall']} f1={m['f1']} (n={m['n_samples']}, deg={m['n_degraded']})")
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--framework-config", required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    import yaml
    with open(args.framework_config) as f:
        fw = yaml.safe_load(f)

    rfc_config = fw["rfc"]
    labeler = DegradationLabeler(rfc_config.get("degradation_thresholds", {}))

    # Load data by workload
    workloads = load_by_workload(args.data, labeler)
    for wl, df in workloads.items():
        deg = df["degraded"].sum()
        logger.info(f"  {wl}: {len(df)} samples, {deg} degraded ({deg/len(df)*100:.1f}%)")

    if "W1_NORMAL" not in workloads:
        logger.error("No W1_NORMAL data found")
        return

    # Train on W1 only
    train_df = workloads["W1_NORMAL"]
    X_train = train_df[FEATURE_COLUMNS].values
    y_train = train_df["degraded"].values

    model = RandomForestClassifier(
        n_estimators=rfc_config.get("n_estimators", 100),
        max_depth=rfc_config.get("max_depth", 10),
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    logger.info(f"Trained on W1_NORMAL: {len(X_train)} samples")

    # Evaluate on all workloads
    results = {}
    print(f"\n{'='*60}")
    print(f"CROSS-WORKLOAD RFC EVALUATION")
    print(f"Train: W1_NORMAL | Test: W1, W2, W3")
    print(f"{'='*60}")

    for wl_name in ["W1_NORMAL", "W2_STRESS", "W3_EXTREME"]:
        if wl_name in workloads:
            df = workloads[wl_name]
            X = df[FEATURE_COLUMNS].values
            y = df["degraded"].values
            label = f"{wl_name} ({'train' if wl_name == 'W1_NORMAL' else 'unseen'})"
            results[wl_name] = evaluate(model, X, y, label)

    print(f"\n  {'Workload':<20} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8} {'Samples':>8} {'Degraded':>8}")
    print(f"  {'-'*72}")
    for wl, m in results.items():
        tag = " (train)" if wl == "W1_NORMAL" else ""
        print(f"  {wl+tag:<20} {m['accuracy']:>8.4f} {m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f} {m['n_samples']:>8} {m['n_degraded']:>8}")
    print(f"{'='*60}")

    # Save results
    os.makedirs(args.output, exist_ok=True)
    out_path = os.path.join(args.output, "rfc_cross_workload.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    main()
