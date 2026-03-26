# AMOF — Adaptive Microservice Optimization Framework

A runtime engine that combines a Random Forest Classifier (RFC) for rapid adaptation triggers with a Deep Q-Network (DQN) for learning long-term strategies under a Markov Decision Process (MDP) formulation.

**Paper**: *"Toward Intelligent Runtime Adaptation in Microservices: Empirical Trade-off Analysis and a Hybrid AI Framework"*

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Deploy your application + Prometheus + Istio

# 3. Verify metrics collection
python -m amof.metrics.unified_collector --config config/framework_config.yaml \
    --app case_studies/online_boutique/app_config.yaml --test

# 4. Run baseline experiments
python experiments/run_matrix.py --config config/experiment_matrix.yaml \
    --app case_studies/online_boutique/app_config.yaml --approaches STATIC,HPA,RULE_BASED

# 5. Train RFC
python -m amof.rfc.trainer --data case_studies/online_boutique/data/raw/ \
    --output case_studies/online_boutique/data/models/

# 6. Train DQN
python -m amof.dqn.trainer --data case_studies/online_boutique/data/raw/ \
    --output case_studies/online_boutique/data/models/

# 7. Run AMOF experiments
python experiments/run_matrix.py --config config/experiment_matrix.yaml \
    --app case_studies/online_boutique/app_config.yaml --approaches AMOF

# 8. Analyze results
python analysis/statistical_tests.py --data case_studies/online_boutique/data/raw/ \
    --output case_studies/online_boutique/results/
```

## Project Structure

```
amof-framework/
├── config/                     Global configuration (YAML)
├── amof/                       Framework code (app-agnostic)
│   ├── state.py                State Space (Definition 1)
│   ├── actions.py              Action Space (Definition 2)
│   ├── reward.py               Reward Function (Definition 3)
│   ├── controller.py           AMOF main loop (Algorithm 1)
│   ├── rfc/                    Degradation detector
│   ├── dqn/                    Action selector
│   ├── metrics/                Metric collection
│   └── baselines/              Baseline approaches
├── case_studies/               Per-application configs and data
├── experiments/                Experiment orchestration
├── analysis/                   Statistical analysis
└── docs/                       Documentation
```

## Adding a New Application

1. Create `case_studies/your_app/app_config.yaml` with service topology
2. Deploy the app with Istio sidecar injection
3. Run the experiment matrix — no code changes needed

## Key Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| State Space | 6 dimensions | Matches paper Definition 1 exactly |
| Action Space | 4 actions mapped to K8s ops | Paper Definition 2, Option A mapping |
| Degradation | CPU>80%, Mem>85%, Lat>500ms, Err>5% | Conservative thresholds from literature |
| Runs per experiment | 5 | Minimum for paired t-tests with statistical power |
| Case studies | Online Boutique, Sock Shop, TeaStore | Low/medium/high complexity spectrum |
