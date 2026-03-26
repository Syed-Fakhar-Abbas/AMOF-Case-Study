# AMOF Framework — Complete Restructuring Plan

## 1. What's Wrong With the Current Implementation

### 1.1 Paper vs Code Misalignment

Your paper defines AMOF very precisely. The code doesn't match it.

| Paper Says | Code Does | Problem |
|---|---|---|
| **State Space**: S = {cpu, mem, lat, gran, coup, coh} — 6 dimensions | DQN uses 10-dimensional state (adds pods, request_rate, error_rate, design_quality, dependencies) | Mismatch — your results can't be traced back to the formal MDP definition |
| **Action Space**: A = {Split, Merge, Reconfigure_coupling, Adjust_cohesion} — 4 architectural actions | Code uses 7 scaling actions: maintain, scale_up, scale_up_by_2, scale_down, scale_down_by_2, scale_to_target_3, scale_to_target_5 | **Critical** — the paper says architectural actions, the code does pod scaling. These are completely different things |
| **Reward Function**: R = w_CPU·ΔCPU + w_MEM·ΔMEM + w_LAT·ΔLAT + R_penalty | Reward function in code has extra terms, different weighting, inconsistent penalty logic | Results can't be validated against the formula |
| RFC detects "states requiring adaptation" from normalized state vector | RFC trained on `degraded` label but the labeling logic is unclear and threshold-based | How was ground truth for "degraded" established? |
| Convergence criterion: moving average reward change < ε=0.001 | No convergence check implemented | DQN training has no proper stopping condition |

### 1.2 Structural Problems

- **9 duplicate scripts** with `_v2`, `_fixed`, `_enhanced` suffixes — no single source of truth
- **19 markdown files** documenting patches — FIXES_APPLIED, DQN_TRAINING_FIX_ROUND2, etc.
- **Workloads directory is empty** — workload definitions are hardcoded inside shell scripts
- **No configuration files** — everything is hardcoded (Prometheus URL, namespace, thresholds, weights)
- **No separation between framework and case study** — Online Boutique specifics baked into framework code

### 1.3 Data Quality Issues

- **Design metrics are 52% zeros** — coupling, cohesion, granularity show 0.0 for over half the rows
- **AMOF experiments only cover W1** — only 2 CSVs for AMOF (W1_RUN1, W1_RUN2), while baselines have W1–W5
- **Only 2 runs per experiment** — insufficient for statistical power (need minimum 5, ideally 10)
- **W4/W5 exist in data but not in methodology** — paper describes W1–W3, data has W1–W5

### 1.4 Results Integrity Issue

AMOF shows 91–177% **worse** latency than HPA. The existing docs suggest framing this as a "trade-off" but that won't survive peer review. You need to either:
- Fix the root cause (likely DQN inference overhead + aggressive scaling)
- Or redefine your objective function to explicitly deprioritize latency with justification

---

## 2. The Correct Framework Architecture

### 2.1 Directory Structure

```
amof-framework/
│
├── README.md                           ← How to use the framework
├── requirements.txt                    ← Python dependencies
├── setup.py                            ← Package installation
│
├── config/
│   ├── framework_config.yaml           ← Global: Prometheus URL, collection interval, model hyperparameters
│   └── experiment_matrix.yaml          ← What experiments to run (approaches × workloads × runs)
│
├── amof/                               ← THE FRAMEWORK (app-agnostic, reusable)
│   ├── __init__.py
│   │
│   ├── state.py                        ← State Space (Definition 1 from paper)
│   │                                      Constructs S = {cpu, mem, lat, gran, coup, coh}
│   │                                      Normalizes all values to [0,1]
│   │
│   ├── actions.py                      ← Action Space (Definition 2 from paper)
│   │                                      A = {Split, Merge, Reconfigure_coupling, Adjust_cohesion}
│   │                                      Maps abstract actions to concrete K8s operations
│   │
│   ├── reward.py                       ← Reward Function (Definition 3 from paper)
│   │                                      R(st, at, st+1) = w_CPU·ΔCPU + w_MEM·ΔMEM + w_LAT·ΔLAT + R_penalty
│   │                                      Configurable weights and thresholds
│   │
│   ├── rfc/                            ← Random Forest Classifier module
│   │   ├── __init__.py
│   │   ├── trainer.py                  ← Train RFC on labeled monitoring data
│   │   ├── detector.py                 ← Runtime: predict(state) → adaptation_flag (True/False)
│   │   └── labeler.py                  ← Ground truth labeling logic (explicit, documented)
│   │
│   ├── dqn/                            ← Deep Q-Network module
│   │   ├── __init__.py
│   │   ├── network.py                  ← DQN architecture (match paper's state_size=6, action_size=4)
│   │   ├── trainer.py                  ← Train DQN with replay buffer, target network, convergence check
│   │   ├── agent.py                    ← Runtime: select_action(state) → action
│   │   └── replay_buffer.py            ← Experience replay memory
│   │
│   ├── metrics/                        ← Monitoring & data collection
│   │   ├── __init__.py
│   │   ├── prometheus_collector.py     ← Collect CPU, memory, latency from Prometheus
│   │   ├── design_metrics.py           ← Calculate coupling, cohesion, granularity from Istio/K8s
│   │   └── unified_collector.py        ← Merge all metrics into single state vector per interval
│   │
│   ├── controller.py                   ← THE AMOF CONTROLLER (Algorithm 1 from paper)
│   │                                      The main loop: collect → RFC → DQN → apply → observe → reward → update
│   │
│   └── baselines/                      ← Baseline approaches (for comparison)
│       ├── __init__.py
│       ├── static_baseline.py          ← Fixed replicas, no scaling
│       ├── hpa_baseline.py             ← Kubernetes HPA setup/teardown
│       └── rule_based_baseline.py      ← Threshold-based scaling
│
├── case_studies/                        ← EACH APPLICATION IS A CASE STUDY
│   │
│   ├── online_boutique/                ← Case Study 1 (Google Online Boutique)
│   │   ├── app_config.yaml             ← Services, dependency graph, namespace, ports
│   │   ├── deploy/                     ← K8s manifests to deploy the app
│   │   │   └── kubernetes-manifests.yaml
│   │   ├── baselines/                  ← HPA YAMLs specific to this app's services
│   │   │   ├── hpa_frontend.yaml
│   │   │   ├── hpa_cartservice.yaml
│   │   │   └── hpa_checkoutservice.yaml
│   │   ├── data/                       ← All experimental data
│   │   │   ├── raw/                    ← Raw CSVs from experiments
│   │   │   ├── processed/              ← Processed/labeled training data
│   │   │   └── models/                 ← Trained RFC + DQN models for this app
│   │   └── results/                    ← Analysis outputs, tables, figures
│   │
│   ├── sock_shop/                      ← Case Study 2 (Weaveworks Sock Shop)
│   │   ├── app_config.yaml
│   │   ├── deploy/
│   │   ├── baselines/
│   │   ├── data/
│   │   └── results/
│   │
│   └── train_ticket/                   ← Case Study 3 (FudanSELab Train Ticket)
│       ├── app_config.yaml
│       ├── deploy/
│       ├── baselines/
│       ├── data/
│       └── results/
│
├── experiments/                         ← Experiment orchestration
│   ├── run_single.py                   ← Run one experiment (1 approach + 1 workload + 1 run)
│   ├── run_matrix.py                   ← Run the full experiment matrix
│   └── workload_generator.py           ← Generate workloads from config (uses `hey` or `locust`)
│
├── analysis/                            ← Statistical analysis pipeline
│   ├── descriptive_stats.py            ← Mean, SD, percentiles, CI
│   ├── statistical_tests.py            ← t-tests, ANOVA, effect sizes, normality tests
│   ├── visualizations.py               ← Generate publication-quality figures
│   ├── cross_app_comparison.py         ← Compare AMOF performance across all 3 apps
│   └── generate_report.py              ← Produce journal-ready tables and figures
│
└── docs/                                ← ONE place for documentation
    ├── SETUP.md                         ← Environment setup instructions
    ├── EXPERIMENT_PROTOCOL.md           ← Step-by-step experiment execution guide
    └── TROUBLESHOOTING.md              ← Known issues and fixes
```

### 2.2 Why This Structure

The key design principle is **separation of concerns**:

- `amof/` is the **framework**. It knows nothing about Online Boutique, Sock Shop, or any specific app. It reads a config file that tells it what services exist, what their dependencies are, and how to reach Prometheus. When you add a new app, you don't touch this code.

- `case_studies/` are **pluggable applications**. Each one has its own `app_config.yaml` that describes the app's service topology. The framework reads this config and operates generically.

- `experiments/` is the **orchestrator**. It reads `experiment_matrix.yaml` (which says "run 4 approaches × 3 workloads × 5 runs") and executes them systematically.

- `analysis/` is the **post-processing pipeline**. It reads raw data from any case study and produces journal-ready outputs.

---

## 3. Configuration Files (The Foundation)

### 3.1 `config/framework_config.yaml`

```yaml
# AMOF Framework Configuration
# This file contains all global settings — NO hardcoded values in code

monitoring:
  prometheus_url: "http://localhost:9090"  # Change per environment
  collection_interval_seconds: 10
  scrape_timeout_seconds: 5

rfc:
  n_estimators: 100
  max_depth: 10
  test_size: 0.2
  random_state: 42
  # Degradation labeling thresholds
  degradation_thresholds:
    cpu_high: 0.80        # CPU usage > 80% = potentially degraded
    memory_high: 0.85     # Memory usage > 85%
    latency_high_ms: 500  # Latency > 500ms
    error_rate_high: 0.05 # Error rate > 5%

dqn:
  # Architecture (must match paper Definition 1)
  state_size: 6          # {cpu, mem, lat, gran, coup, coh}
  action_size: 4         # {Split, Merge, Reconfigure_coupling, Adjust_cohesion}
  # Hyperparameters
  hidden_layers: [128, 64]
  learning_rate: 0.001
  gamma: 0.95            # Discount factor
  epsilon_start: 1.0
  epsilon_end: 0.01
  epsilon_decay: 0.995
  batch_size: 32
  replay_buffer_size: 10000
  target_update_frequency: 10  # Episodes
  # Convergence (Definition 4 from paper)
  convergence_epsilon: 0.001
  convergence_window: 100

reward:
  # Weights for reward function (Definition 3 from paper)
  w_cpu: 0.4
  w_memory: 0.3
  w_latency: 0.3
  # Thresholds
  tau_cpu: 0.70
  tau_memory: 0.80
  tau_latency: 0.500    # 500ms
  # Penalty
  lambda_penalty: 0.1
  tau_adapt_frequency: 5  # Max adaptations per window

scaling:
  min_replicas: 1
  max_replicas: 10
  cooldown_seconds: 60
```

### 3.2 `case_studies/online_boutique/app_config.yaml`

```yaml
# Application-specific configuration for Google Online Boutique
app:
  name: "online-boutique"
  namespace: "default"        # K8s namespace
  description: "Google's microservices demo — e-commerce application"

services:
  frontend:
    type: "gateway"
    port: 8080
    dependencies: [adservice, cartservice, productcatalogservice, currencyservice,
                   checkoutservice, recommendationservice, shippingservice]
    scalable: true

  cartservice:
    type: "backend"
    port: 7070
    dependencies: [redis-cart]
    scalable: true

  checkoutservice:
    type: "backend"
    port: 5050
    dependencies: [cartservice, productcatalogservice, currencyservice,
                   paymentservice, shippingservice, emailservice]
    scalable: true

  productcatalogservice:
    type: "backend"
    port: 3550
    dependencies: []
    scalable: true

  currencyservice:
    type: "backend"
    port: 7000
    dependencies: []
    scalable: true

  paymentservice:
    type: "backend"
    port: 50051
    dependencies: []
    scalable: true

  shippingservice:
    type: "backend"
    port: 50051
    dependencies: []
    scalable: true

  emailservice:
    type: "backend"
    port: 8080
    dependencies: []
    scalable: true

  recommendationservice:
    type: "backend"
    port: 8080
    dependencies: [productcatalogservice]
    scalable: true

  adservice:
    type: "backend"
    port: 9555
    dependencies: []
    scalable: true

  redis-cart:
    type: "datastore"
    port: 6379
    dependencies: []
    scalable: false           # Stateful — don't scale

# Design metrics calculation parameters
design_metrics:
  coupling:
    source: "istio"           # Calculate from Istio traffic data
    metric: "istio_requests_total"
    normalization: "min-max"
  cohesion:
    source: "istio"
    metric: "istio_request_duration_seconds"
    normalization: "min-max"
  granularity:
    method: "dependency_ratio" # dependencies / total_services
    normalization: "min-max"

# Workload target for load generation
workload:
  target_url: "http://frontend.default.svc.cluster.local:8080"
  # External access (if using NodePort/LoadBalancer)
  external_url: "http://localhost:30080"
  tool: "hey"                 # or "locust"
```

### 3.3 `config/experiment_matrix.yaml`

```yaml
# Experiment Matrix — defines ALL experiments to run
# Total experiments = approaches × workloads × runs_per_combination

approaches:
  - name: "STATIC"
    type: "baseline"
    config:
      replicas: 1              # Fixed replica count

  - name: "HPA"
    type: "baseline"
    config:
      cpu_threshold: 70
      memory_threshold: 80
      min_replicas: 1
      max_replicas: 5

  - name: "RULE_BASED"
    type: "baseline"
    config:
      scale_up_cpu: 80
      scale_down_cpu: 30
      scale_up_memory: 85
      min_replicas: 1
      max_replicas: 5

  - name: "AMOF"
    type: "framework"
    config:
      # Uses framework_config.yaml for RFC/DQN settings
      use_rfc: true
      use_dqn: true

workloads:
  - name: "W1_NORMAL"
    duration_minutes: 10
    concurrent_users: 100
    requests_per_second: 50
    description: "Normal operating conditions"

  - name: "W2_STRESS"
    duration_minutes: 10
    concurrent_users: 300
    requests_per_second: 150
    description: "High load stress test"

  - name: "W3_EXTREME"
    duration_minutes: 10
    concurrent_users: 500
    requests_per_second: 300
    description: "Extreme peak load"

runs_per_combination: 5        # Minimum 5 for statistical power

# Computed: 4 approaches × 3 workloads × 5 runs = 60 experiments per app
# Across 3 apps = 180 total experiments
```

---

## 4. Phase-by-Phase Execution Plan

### PHASE 1 — Foundation (Week 1-2)

**Goal**: Set up the clean repo structure, configs, and monitoring stack.

Steps:
1. Create the directory structure exactly as shown in Section 2.1
2. Write `framework_config.yaml`, `app_config.yaml` for Online Boutique, `experiment_matrix.yaml`
3. Write `amof/state.py` — State Space matching Definition 1 (6 dimensions only)
4. Write `amof/actions.py` — Action Space matching Definition 2 (4 actions only)
5. Write `amof/reward.py` — Reward function matching Definition 3 exactly
6. Write `amof/metrics/prometheus_collector.py` — clean metric collection
7. Write `amof/metrics/design_metrics.py` — coupling/cohesion/granularity that produces NON-ZERO values
8. Deploy Online Boutique + Prometheus + Istio, verify metrics are flowing

**Deliverable**: Framework skeleton that can collect metrics from a running app.

**Verification**: Run the collector for 5 minutes, confirm ALL 6 state dimensions have non-zero, normalized values for every collection interval.

### PHASE 2 — Baselines (Week 2-3)

**Goal**: Run all baseline experiments properly.

Steps:
1. Write `amof/baselines/static_baseline.py`
2. Write `amof/baselines/hpa_baseline.py`
3. Write `amof/baselines/rule_based_baseline.py`
4. Write `experiments/workload_generator.py` — configurable, reads from `experiment_matrix.yaml`
5. Write `experiments/run_single.py` — runs one experiment end-to-end
6. Run: 3 baselines × 3 workloads × 5 runs = 45 experiments for Online Boutique
7. Verify data quality: no zeros in design metrics, consistent sample counts

**Deliverable**: 45 clean CSV files in `case_studies/online_boutique/data/raw/`

**Verification**: Every CSV has non-zero values in all columns, each experiment has 60+ data points per 10-minute run.

### PHASE 3 — RFC Training (Week 3)

**Goal**: Train the degradation detector with proper ground truth.

Steps:
1. Write `amof/rfc/labeler.py` — clearly document how "degraded=True" is defined
2. Write `amof/rfc/trainer.py` — train on baseline data with cross-validation
3. Write `amof/rfc/detector.py` — runtime prediction
4. Validate: accuracy, precision, recall, F1, confusion matrix
5. Document everything: what features, what thresholds, what labels

**Deliverable**: Trained RFC model with documented performance metrics.

**Verification**: RFC accuracy ≥ 85% on held-out test set. Precision/Recall both ≥ 80%.

### PHASE 4 — DQN Training (Week 3-4)

**Goal**: Train the decision agent with proper MDP formulation.

Steps:
1. Write `amof/dqn/network.py` — architecture matching paper (state=6, actions=4)
2. Write `amof/dqn/replay_buffer.py`
3. Write `amof/dqn/trainer.py` — with convergence check (Definition 4)
4. Decide: what do Split, Merge, Reconfigure_coupling, Adjust_cohesion mean concretely in K8s?
   - **Split** → increase replicas (scale out)
   - **Merge** → decrease replicas (scale in)
   - **Reconfigure_coupling** → adjust resource limits to reduce inter-service calls
   - **Adjust_cohesion** → redistribute traffic weights via Istio
5. Train DQN on simulated environment first, then fine-tune on real cluster
6. Verify convergence

**Deliverable**: Trained DQN model that converges per Definition 4.

**Verification**: Plot training reward curve, confirm convergence within specified epsilon.

### PHASE 5 — AMOF Experiments (Week 4-5)

**Goal**: Run AMOF experiments and compare.

Steps:
1. Write `amof/controller.py` — the main loop (Algorithm 1 from paper)
2. Run: AMOF × 3 workloads × 5 runs = 15 experiments
3. Collect all metrics including design metrics
4. Verify AMOF decisions are reasonable (check adaptation logs)

**Deliverable**: 15 AMOF experiment CSVs + adaptation decision logs.

**Verification**: Design metrics non-zero, DQN makes diverse decisions (not just one action repeatedly), latency is competitive with baselines.

### PHASE 6 — Analysis & Comparison (Week 5-6)

**Goal**: Proper statistical analysis.

Steps:
1. Write `analysis/descriptive_stats.py` — mean, SD, CI, percentiles for all metrics
2. Write `analysis/statistical_tests.py`:
   - Shapiro-Wilk normality test
   - Paired t-tests (AMOF vs each baseline) with Bonferroni correction
   - One-way ANOVA across all 4 approaches
   - Post-hoc Tukey HSD
   - Cohen's d effect sizes
   - Wilcoxon signed-rank (if normality violated)
3. Write `analysis/visualizations.py` — publication-quality figures
4. Generate tables in journal format: Mean ± SD [95% CI], p-values, effect sizes

**Deliverable**: Complete statistical report for Online Boutique case study.

### PHASE 7 — Case Study 2 & 3 (Week 6-9)

**Goal**: Demonstrate AMOF generalizes.

Steps:
1. Deploy Sock Shop, create `app_config.yaml`
2. Run full experiment matrix (60 experiments)
3. Deploy Train Ticket, create `app_config.yaml`
4. Run full experiment matrix (60 experiments)
5. No code changes to the framework — only new config files

**Deliverable**: Complete data for all 3 case studies.

### PHASE 8 — Cross-Application Analysis (Week 9-10)

**Goal**: The PhD-level contribution — AMOF generalizes across apps.

Steps:
1. Write `analysis/cross_app_comparison.py`
2. Compare: Does AMOF improve all 3 apps consistently?
3. Analyze: How does service topology complexity affect AMOF?
4. Analyze: Does DQN transfer across apps or need retraining?
5. Generate cross-app comparison tables and figures

**Deliverable**: Final comprehensive analysis across all case studies.

---

## 5. Critical Decisions You Must Make Before Coding

### Decision 1: Action Space — Paper vs Reality

Your paper says: A = {Split, Merge, Reconfigure_coupling, Adjust_cohesion}

These are **architectural** actions. But in a running Kubernetes cluster, you can't literally split or merge services at runtime. You need to decide what these mean concretely:

**Option A — Map to Scaling Operations** (simpler, defensible):
- Split → Scale up (add replicas)
- Merge → Scale down (remove replicas)
- Reconfigure_coupling → Adjust resource limits
- Adjust_cohesion → Modify traffic routing via Istio

**Option B — True Architectural Actions** (harder, stronger contribution):
- Split → Deploy a new version with finer granularity
- Merge → Consolidate services into one pod
- Reconfigure_coupling → Add/remove service mesh policies
- Adjust_cohesion → Redistribute API endpoints

**Recommendation**: Go with Option A for practical feasibility, but document the mapping clearly in your paper and explain why this is a valid operationalization.

### Decision 2: Design Metrics — How to Compute Them Reliably

The 52% zeros happened because design metrics were collected inconsistently. You need:

**Coupling**: Calculate from Istio traffic — count inter-service calls per second. Higher calls/sec between services = tighter coupling. Normalize to [0,1].

**Cohesion**: Calculate from internal vs external request ratio. If a service handles mostly internal requests (does its own job) vs forwarding to others, it has high cohesion. Use Istio metrics.

**Granularity**: Calculate from the dependency graph. A service with 7 dependencies (frontend) has different granularity than one with 0 (standalone). This can be computed statically from `app_config.yaml` and updated dynamically if pod counts change.

**Rule**: These metrics must produce non-zero values at EVERY collection interval. If Istio data isn't available for an interval, use the last known value — never write 0.0.

### Decision 3: Degradation Labeling for RFC

You need explicit ground truth. Define "degraded" as:

```
degraded = True IF ANY of:
  - cpu_usage > 0.80 (80% utilization)
  - memory_usage > 0.85
  - latency_p95 > 500ms
  - error_rate > 0.05 (5%)
```

Document this. A reviewer will ask "how did you label your training data?" and you need a clear answer.

### Decision 4: Number of Runs

Current: 2 runs per experiment (statistical power ≈ 0)
Required minimum: 5 runs per experiment (acceptable for paired t-tests)
Recommended: 10 runs per experiment (good statistical power)

With 5 runs: 4 approaches × 3 workloads × 5 runs = 60 experiments per app × 3 apps = 180 total.
At ~15 min per experiment including setup/teardown = ~45 hours of experiment time.

### Decision 5: Application Selection for Case Studies 2 & 3

Recommended choices (pick 2):

| Application | Services | Complexity | Why |
|---|---|---|---|
| **Sock Shop** (Weaveworks) | 13 | Medium | Well-documented, different tech stack (Go, Node, Java), good contrast with Online Boutique |
| **Train Ticket** (FudanSELab) | 40+ | High | Very complex dependency graph, tests AMOF at scale |
| **TeaStore** (Descartes Research) | 5 | Low | Simple, tests AMOF on minimal architectures |
| **BookInfo** (Istio sample) | 4 | Low | Native Istio support, clean testing |

**Recommendation**: Choose one medium-complexity (Sock Shop) and one high-complexity (Train Ticket) to show AMOF scales across different architectures.

---

## 6. What NOT To Do

1. **Do NOT carry over any code from the old repo.** Write every module fresh. The old code has too many patches.
2. **Do NOT create multiple versions of the same file.** One `controller.py`, period. Use git for versioning.
3. **Do NOT hardcode anything.** Prometheus URL, namespace, thresholds, weights — everything in YAML config.
4. **Do NOT start experiments before verifying the metrics pipeline.** Run the collector for 30 minutes first and verify every field is populated.
5. **Do NOT skip statistical validation.** Every comparison needs p-values, confidence intervals, and effect sizes.
6. **Do NOT write documentation files for fixes.** Use git commit messages. The repo should have exactly 3 docs: SETUP.md, EXPERIMENT_PROTOCOL.md, TROUBLESHOOTING.md.
7. **Do NOT run AMOF experiments before baselines are complete and verified.** Baselines are your ground truth.

---

## 7. Getting Started Checklist

- [ ] Archive old repo (`mv amof-validation-phd amof-validation-phd-v0-archive`)
- [ ] Create new directory structure (Section 2.1)
- [ ] Initialize git repository
- [ ] Write all 3 config files (Section 3)
- [ ] Make Decision 1–5 (Section 5) and document your choices
- [ ] Set up environment: MicroK8s + Istio + Prometheus
- [ ] Deploy Online Boutique
- [ ] Verify Prometheus is collecting metrics
- [ ] Start Phase 1 coding
