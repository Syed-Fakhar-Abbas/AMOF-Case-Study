#!/bin/bash
# =============================================================================
# AMOF Sock Shop Full Pipeline
# =============================================================================
# Runs the complete experiment pipeline for the Sock Shop case study:
#   1. Verify Prometheus metrics
#   2. Baseline experiments (45 runs)
#   3. RFC training
#   4. DQN training
#   5. AMOF experiments (15 runs)
#   6. Statistical analysis + visualizations
#
# Usage: bash case_studies/sock_shop/run_pipeline.sh
# Estimated time: ~14 hours total
# =============================================================================

set -e
cd "$(dirname "$0")/../.."

APP_CONFIG="case_studies/sock_shop/app_config.yaml"
FW_CONFIG="config/framework_config.yaml"
EXP_MATRIX="config/experiment_matrix_sockshop.yaml"
DATA_DIR="case_studies/sock_shop/data/raw"
MODEL_DIR="case_studies/sock_shop/data/models"
RESULTS_DIR="case_studies/sock_shop/results"

# Clean old data for fresh run
rm -f "$DATA_DIR"/*.csv "$DATA_DIR"/*.json "$DATA_DIR"/progress.json
rm -f "$MODEL_DIR"/*.joblib "$MODEL_DIR"/*.pth "$MODEL_DIR"/*.json

mkdir -p "$DATA_DIR" "$MODEL_DIR" "$RESULTS_DIR" "$RESULTS_DIR/figures"

echo "============================================================"
echo "AMOF SOCK SHOP PIPELINE"
echo "============================================================"
echo "  App config: $APP_CONFIG"
echo "  Data dir:   $DATA_DIR"
echo "  Models:     $MODEL_DIR"
echo "  Results:    $RESULTS_DIR"
echo "============================================================"

# --- Step 0: Verify Prometheus ---
echo ""
echo "[Step 0] Verifying Prometheus metrics for sock-shop..."
python3 -c "
from amof.metrics.prometheus_collector import PrometheusCollector
import yaml

with open('$FW_CONFIG') as f:
    fw = yaml.safe_load(f)
with open('$APP_CONFIG') as f:
    app = yaml.safe_load(f)

pc = PrometheusCollector(fw['monitoring']['prometheus_url'], app['app']['namespace'])
services = list(app['services'].keys())
print(f'Services: {len(services)}')

cpu = pc.collect_cpu(services)
mem = pc.collect_memory(services)
lat = pc.collect_latency_p95(services)
print(f'CPU data: {sum(1 for v in cpu.values() if v > 0)}/{len(cpu)} services')
print(f'Memory data: {sum(1 for v in mem.values() if v > 0)}/{len(mem)} services')
print(f'Latency data: {sum(1 for v in lat.values() if v > 0)}/{len(lat)} services')

zeros = sum(1 for v in list(cpu.values()) + list(mem.values()) if v == 0)
total = len(cpu) + len(mem)
print(f'Zero values: {zeros}/{total} ({zeros/total*100:.1f}%)')
if zeros/total > 0.5:
    print('WARNING: Too many zero values. Check Prometheus config.')
else:
    print('✓ Prometheus metrics OK')
"
echo ""

# --- Step 1: Baseline Experiments ---
echo "[Step 1] Running baseline experiments (45 runs, ~10 hours)..."
python3 experiments/run_matrix.py \
    --framework-config "$FW_CONFIG" \
    --app-config "$APP_CONFIG" \
    --experiment-matrix "$EXP_MATRIX" \
    --output-dir "$DATA_DIR" \
    --approaches STATIC,HPA,RULE_BASED

echo ""
echo "[Step 1] ✓ Baselines complete"

# --- Step 2: Validate data ---
echo ""
echo "[Step 2] Validating baseline data..."
python3 -c "
import pandas as pd, glob
files = glob.glob('$DATA_DIR/*.csv')
all_df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
print(f'CSVs: {len(files)}, Rows: {len(all_df)}')
for m in ['cpu','memory','latency','coupling','cohesion','granularity']:
    zeros = (all_df[m] == 0).sum()
    print(f'  {m}: zeros={zeros}/{len(all_df)} ({zeros/len(all_df)*100:.1f}%), mean={all_df[m].mean():.4f}')
"

# --- Step 3: Train RFC ---
echo ""
echo "[Step 3] Training RFC..."
python3 -m amof.rfc.trainer \
    --data "$DATA_DIR" \
    --output "$MODEL_DIR" \
    --framework-config "$FW_CONFIG"

# --- Step 4: Cross-workload RFC evaluation ---
echo ""
echo "[Step 4] Cross-workload RFC evaluation..."
python3 -m amof.rfc.cross_workload_eval \
    --data "$DATA_DIR" \
    --output "$MODEL_DIR" \
    --framework-config "$FW_CONFIG"

# --- Step 5: Train DQN ---
echo ""
echo "[Step 5] Training DQN..."
python3 -m amof.dqn.trainer \
    --data "$DATA_DIR" \
    --output "$MODEL_DIR" \
    --framework-config "$FW_CONFIG"

# --- Step 6: AMOF Experiments ---
echo ""
echo "[Step 6] Running AMOF experiments (15 runs, ~3.5 hours)..."

python3 experiments/run_matrix.py \
    --framework-config "$FW_CONFIG" \
    --app-config "$APP_CONFIG" \
    --experiment-matrix "$EXP_MATRIX" \
    --output-dir "$DATA_DIR" \
    --approaches AMOF

echo ""
echo "[Step 6] ✓ AMOF experiments complete"

# --- Step 7: Statistical Analysis ---
echo ""
echo "[Step 7] Running statistical analysis..."
python3 analysis/statistical_analysis.py \
    --data "$DATA_DIR" \
    --output "$RESULTS_DIR"

# --- Step 8: Visualizations ---
echo ""
echo "[Step 8] Generating visualizations..."
python3 analysis/visualizations.py \
    --data "$DATA_DIR" \
    --stats "$RESULTS_DIR" \
    --output "$RESULTS_DIR/figures"

echo ""
echo "============================================================"
echo "SOCK SHOP PIPELINE COMPLETE"
echo "============================================================"
echo "  Data:    $DATA_DIR/"
echo "  Models:  $MODEL_DIR/"
echo "  Results: $RESULTS_DIR/"
echo "  Figures: $RESULTS_DIR/figures/"
echo "============================================================"
