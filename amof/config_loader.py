"""
Configuration Loader

Single entry point for loading framework_config.yaml, app_config.yaml,
and experiment_matrix.yaml. Validates required keys exist.
"""

import os
import yaml
import logging
from typing import Dict, Tuple

logger = logging.getLogger(__name__)


def load_framework_config(path: str) -> Dict:
    """Load and validate framework_config.yaml."""
    config = _load_yaml(path)
    required = ["monitoring", "rfc", "dqn", "reward", "scaling", "actions"]
    _validate_keys(config, required, path)
    return config


def load_app_config(path: str) -> Dict:
    """Load and validate app_config.yaml."""
    config = _load_yaml(path)
    required = ["app", "services", "workload"]
    _validate_keys(config, required, path)

    # Validate app section
    app = config["app"]
    for key in ["name", "namespace"]:
        if key not in app:
            raise ValueError(f"Missing app.{key} in {path}")

    # Validate at least one service
    if not config["services"]:
        raise ValueError(f"No services defined in {path}")

    return config


def load_experiment_matrix(path: str) -> Dict:
    """Load and validate experiment_matrix.yaml."""
    config = _load_yaml(path)
    required = ["approaches", "workloads", "runs_per_combination"]
    _validate_keys(config, required, path)
    return config


def load_all(
    framework_config_path: str,
    app_config_path: str,
    experiment_matrix_path: str,
) -> Tuple[Dict, Dict, Dict]:
    """Load all three configs at once."""
    fw = load_framework_config(framework_config_path)
    app = load_app_config(app_config_path)
    matrix = load_experiment_matrix(experiment_matrix_path)
    logger.info(
        f"Configs loaded: app={app['app']['name']}, "
        f"{len(app['services'])} services, "
        f"{len(matrix['approaches'])} approaches × "
        f"{len(matrix['workloads'])} workloads × "
        f"{matrix['runs_per_combination']} runs"
    )
    return fw, app, matrix


def _load_yaml(path: str) -> Dict:
    """Load a YAML file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid YAML (not a dict): {path}")
    return config


def _validate_keys(config: Dict, required: list, path: str):
    """Check that required top-level keys exist."""
    missing = [k for k in required if k not in config]
    if missing:
        raise ValueError(f"Missing required keys in {path}: {missing}")
