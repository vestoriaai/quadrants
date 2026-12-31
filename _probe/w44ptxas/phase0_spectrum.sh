#!/bin/bash
# W44 R5 Phase 0: 冷编译预算分解 — ptxas shim 逐核计时 + 全程墙钟。
# 用法: phase0_spectrum.sh <venv_python> <cache_dir> <shim_log> <out_log> [scene] [steps] [nw]
set -u
PY="$1"; CACHE="$2"; SHIM_LOG="$3"; OUT="$4"; SCENE="${5:-tunnel3}"; STEPS="${6:-10}"; NW="${7:-1}"
GATE_PROBE="/home/qwe/src/test_mj/w44launch_ws/probes/w44launch_sha_gate.py"
SHIM="/home/qwe/src/test_mj/wt/qd_w44_ptxas/_probe/w44ptxas/ptxas_shim.sh"

rm -rf "$CACHE" "$SHIM_LOG"
mkdir -p "$CACHE"
: > "$SHIM_LOG"

export QD_PTXAS="$SHIM"
export QD_PTXAS_SHIM_LOG="$SHIM_LOG"
export QD_W43B_CACHE="$CACHE"
export PYTHONDONTWRITEBYTECODE=1
unset QD_STEP_GRAPH

T0=$(date +%s%N)
"$PY" -I "$GATE_PROBE" "$SCENE" "$STEPS" eager "$NW" > "$OUT" 2>&1
RC=$?
T1=$(date +%s%N)
echo "RUN_WALL_NS_START=$T0" >> "$OUT"
echo "RUN_WALL_NS_END=$T1" >> "$OUT"
echo "RUN_WALL_MS=$(( (T1 - T0) / 1000000 ))" >> "$OUT"
echo "RUN_RC=$RC" >> "$OUT"
echo "PTXAS_CALLS=$(grep -c '' "$SHIM_LOG")" >> "$OUT"
exit 0
