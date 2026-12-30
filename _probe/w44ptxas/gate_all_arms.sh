#!/bin/bash
# W44 R5 三门总链: 四臂冷编 A/B + 两臂暖跑 steps/s 点, 全程单 flock 窗串行。
# 用法: gate_all_arms.sh
set -u
BASE_PY=/home/qwe/src/test_mj/venvs/qd_w44ptxas_base/bin/python
TRIAL_PY=/home/qwe/src/test_mj/venvs/qd_w44ptxas_trial/bin/python
RUNS=/home/qwe/src/test_mj/w44ptxas_ws/runs
GATES=/home/qwe/src/test_mj/wt/qd_w44_ptxas/_probe/w44ptxas
AB="$GATES/gate_cold_ab.sh"

echo "=== arm1: base engine serial (jobs unset) ==="
bash "$AB" "$BASE_PY" a1_base_serial "" "$RUNS" tunnel3 10 1

echo "=== arm2: trial engine jobs=1 (degenerate inline path) ==="
bash "$AB" "$TRIAL_PY" a2_trial_j1 1 "$RUNS" tunnel3 10 1

echo "=== arm3: trial engine jobs=8 (auto default) ==="
bash "$AB" "$TRIAL_PY" a3_trial_j8 8 "$RUNS" tunnel3 10 1

echo "=== arm4: trial engine jobs=32 (full concurrency) ==="
bash "$AB" "$TRIAL_PY" a4_trial_j32 32 "$RUNS" tunnel3 10 1

echo "=== gate1 cubin sha compare: arm1 vs arm4 ==="
"$BASE_PY" -I "$GATES/gate1_cubin_sha.py" "$RUNS/a1_base_serial_cache" "$RUNS/a4_trial_j32_cache" | tee "$RUNS/gate1_verdict.log"

echo "=== rod chain: base engine (W43B 口径) ==="
bash "$AB" "$BASE_PY" a5_rod_base "" "$RUNS" rod 10 1
grep RESULT_JSON "$RUNS/a5_rod_base_run.log"

echo "=== rod chain: trial engine pool (W43B 口径) ==="
bash "$AB" "$TRIAL_PY" a6_rod_trial 32 "$RUNS" rod 10 1
grep RESULT_JSON "$RUNS/a6_rod_trial_run.log"

echo "=== warm steps/s: base engine on its seeded cache ==="
export QD_W43B_CACHE="$RUNS/a1_base_serial_cache"
export QD_W43B_TAG="warm_base"
export PYTHONDONTWRITEBYTECODE=1
unset QD_PTXAS QD_PTXAS_SHIM_LOG QD_PTXAS_JOBS
"$BASE_PY" -I "$GATES/ptxas_steps_gate.py" tunnel3 300 graph 1 > "$RUNS/warm_base.log" 2>&1
grep RESULT_JSON "$RUNS/warm_base.log"

echo "=== warm steps/s: trial engine (pool) on its seeded cache ==="
export QD_W43B_CACHE="$RUNS/a4_trial_j32_cache"
export QD_W43B_TAG="warm_trial_pool"
"$TRIAL_PY" -I "$GATES/ptxas_steps_gate.py" tunnel3 300 graph 1 > "$RUNS/warm_trial.log" 2>&1
grep RESULT_JSON "$RUNS/warm_trial.log"

echo "=== ALL ARMS DONE ==="
