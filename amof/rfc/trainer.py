"""
RFC Trainer — Random Forest Classifier for Degradation Detection

Trains on baseline experiment data to detect when a service is degraded.
This is the first component of AMOF's dual-model architecture:
    RFC detects degradation → triggers DQN to select an action.

Usage:
    python -m amof.rfc.trainer \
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
from datetime import datetime
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from amof.rfc.labeler import DegradationLabeler

logger = logging.getLogger(__name__)

# Feature columns — the 6 state dimensions from Definition 1
FEATURE_COLUMNS = ["cpu", "memory", "latency", "coupling", "cohesion", "granularity"]
TARGET_COLUMN = "degraded"


class RFCTrainer:
    """Trains and evaluates the degradation detection RFC."""

    def __init__(self, rfc_config: Dict):
        """
        Args:
            rfc_config: The 'rfc' section from framework_config.yaml
        """
        self.config = rfc_config
        self.labeler = DegradationLabeler(rfc_config.get("degradation_thresholds", {}))

        # Model hyperparameters
        self.model = RandomForestClassifier(
            n_estimators=rfc_config.get("n_estimators", 100),
            max_depth=rfc_config.get("max_depth", 10),
            min_samples_split=rfc_config.get("min_samples_split", 5),
            min_samples_leaf=rfc_config.get("min_samples_leaf", 2),
            class_weight=rfc_config.get("class_weight", "balanced"),
            random_state=rfc_config.get("random_state", 42),
            n_jobs=-1,
        )

        self.test_size = rfc_config.get("test_size", 0.2)

    def load_and_prepare_data(self, data_dir: str) -> pd.DataFrame:
        """
        Load all baseline CSVs and prepare training data.

        Args:
            data_dir: Directory containing experiment CSV files

        Returns: DataFrame with features and 'degraded' label
        """
        csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {data_dir}")

        logger.info(f"Loading {len(csv_files)} CSV files from {data_dir}")

        dfs = []
        for f in csv_files:
            try:
                df = pd.read_csv(f)
                if all(col in df.columns for col in FEATURE_COLUMNS):
                    dfs.append(df)
            except Exception as e:
                logger.warning(f"Skipping {f}: {e}")

        combined = pd.concat(dfs, ignore_index=True)
        logger.info(f"Combined dataset: {len(combined)} rows")

        # Add error_rate column if missing (needed for labeling)
        if "error_rate" not in combined.columns:
            combined["error_rate"] = 0.0

        # Label the data
        combined = self.labeler.label_dataframe(combined)

        # Drop rows with NaN in feature columns
        before = len(combined)
        combined = combined.dropna(subset=FEATURE_COLUMNS)
        after = len(combined)
        if before != after:
            logger.warning(f"Dropped {before - after} rows with NaN values")

        return combined

    def train(self, data: pd.DataFrame) -> Dict:
        """
        Train the RFC and return evaluation metrics.

        Args:
            data: DataFrame with FEATURE_COLUMNS and TARGET_COLUMN

        Returns: Dict with accuracy, precision, recall, f1, confusion matrix
        """
        X = data[FEATURE_COLUMNS].values
        y = data[TARGET_COLUMN].values

        # Check class balance
        n_degraded = y.sum()
        n_normal = len(y) - n_degraded
        logger.info(
            f"Class distribution: normal={n_normal} ({n_normal/len(y)*100:.1f}%), "
            f"degraded={n_degraded} ({n_degraded/len(y)*100:.1f}%)"
        )

        if n_degraded == 0 or n_normal == 0:
            raise ValueError(
                "Only one class present in data. RFC needs both degraded and "
                "normal samples. Collect data under both normal and stress workloads."
            )

        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size,
            random_state=42, stratify=y
        )

        logger.info(
            f"Train: {len(X_train)} samples, Test: {len(X_test)} samples"
        )

        # Train
        self.model.fit(X_train, y_train)

        # Evaluate on test set
        y_pred = self.model.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "classification_report": classification_report(y_test, y_pred, output_dict=True),
        }

        # Cross-validation
        cv_scores = cross_val_score(self.model, X, y, cv=5, scoring="f1")
        metrics["cv_f1_mean"] = cv_scores.mean()
        metrics["cv_f1_std"] = cv_scores.std()

        # Feature importance
        importances = dict(zip(
            FEATURE_COLUMNS,
            self.model.feature_importances_.tolist()
        ))
        metrics["feature_importance"] = importances

        # Training metadata
        metrics["n_samples"] = len(data)
        metrics["n_train"] = len(X_train)
        metrics["n_test"] = len(X_test)
        metrics["n_degraded"] = int(n_degraded)
        metrics["n_normal"] = int(n_normal)
        metrics["degradation_thresholds"] = self.labeler.get_thresholds()
        metrics["timestamp"] = datetime.utcnow().isoformat()

        logger.info(f"Results:")
        logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall:    {metrics['recall']:.4f}")
        logger.info(f"  F1:        {metrics['f1']:.4f}")
        logger.info(f"  CV F1:     {metrics['cv_f1_mean']:.4f} ± {metrics['cv_f1_std']:.4f}")
        logger.info(f"  Feature importance: {importances}")

        return metrics

    def save(self, output_dir: str, metrics: Dict):
        """Save trained model and metrics."""
        os.makedirs(output_dir, exist_ok=True)

        # Save model
        model_path = os.path.join(output_dir, "rfc_model.joblib")
        joblib.dump(self.model, model_path)
        logger.info(f"Model saved: {model_path}")

        # Save metrics
        metrics_path = os.path.join(output_dir, "rfc_metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Metrics saved: {metrics_path}")

        return model_path, metrics_path


class RFCDetector:
    """
    Loads a trained RFC model and predicts degradation in real-time.

    Used by the AMOF controller during experiments.
    """

    def __init__(self, model_path: str):
        """Load a trained RFC model."""
        self.model = joblib.load(model_path)
        logger.info(f"RFC model loaded from {model_path}")

    def predict(self, state_vector: np.ndarray) -> bool:
        """
        Predict if the current state is degraded.

        Args:
            state_vector: numpy array of shape (6,) — the state from Definition 1

        Returns: True if degraded, False if normal
        """
        X = state_vector.reshape(1, -1)
        return bool(self.model.predict(X)[0])

    def predict_proba(self, state_vector: np.ndarray) -> float:
        """
        Get probability of degradation.

        Returns: float in [0, 1] — probability of degraded class
        """
        X = state_vector.reshape(1, -1)
        proba = self.model.predict_proba(X)[0]
        # Class 1 = degraded
        return float(proba[1]) if len(proba) > 1 else float(proba[0])

    def predict_batch(self, states: np.ndarray) -> np.ndarray:
        """Predict degradation for multiple states at once."""
        return self.model.predict(states)


def main():
    parser = argparse.ArgumentParser(description="Train AMOF RFC for degradation detection")
    parser.add_argument("--data", required=True, help="Directory with baseline CSV files")
    parser.add_argument("--output", required=True, help="Directory to save model and metrics")
    parser.add_argument("--framework-config", required=True, help="Path to framework_config.yaml")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    import yaml
    with open(args.framework_config) as f:
        fw_config = yaml.safe_load(f)

    trainer = RFCTrainer(fw_config["rfc"])

    # Load and prepare
    data = trainer.load_and_prepare_data(args.data)

    # Train and evaluate
    metrics = trainer.train(data)

    # Check quality gates
    if metrics["accuracy"] < 0.85:
        logger.warning(f"⚠ Accuracy {metrics['accuracy']:.4f} < 0.85 target")
    if metrics["precision"] < 0.80:
        logger.warning(f"⚠ Precision {metrics['precision']:.4f} < 0.80 target")
    if metrics["recall"] < 0.80:
        logger.warning(f"⚠ Recall {metrics['recall']:.4f} < 0.80 target")

    # Save
    trainer.save(args.output, metrics)

    print(f"\n{'='*50}")
    print(f"RFC TRAINING COMPLETE")
    print(f"{'='*50}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  CV F1:     {metrics['cv_f1_mean']:.4f} ± {metrics['cv_f1_std']:.4f}")
    print(f"  Model:     {args.output}/rfc_model.joblib")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
