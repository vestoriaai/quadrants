#!/bin/bash
# W44 R5 三门跑批: 逐臂冷编译 A/B (shim 逐核计时) + cubin 逐字节比对原料。
# 用法: gate_cold_ab.sh <venv_python> <tag> <jobs_env(空串=不设)> <runs_dir> [scene] [steps] [nw]
#   产物: <runs_dir>/<tag>_run.log (墙钟/RESULT_JSON)
#         <runs_dir>/<tag>_ptxas.log (shim 时间线)
#         <runs_dir>/<tag>_cache/ (该臂独立冷缓存 = cubin 比对原料)
set -u
PY="$1"; TAG="$2"; JOBS="$3"; RUNS="$4"; SCENE="${5:-tunnel3}"; STEPS="${6:-10}"; NW="${7:-1}"
PROBE_DIR="/home/qwe/src/test_mj/wt/qd_w44_ptxas/_probe/w44ptxas"
CACHE="$RUNS/${TAG}_cache"
SHIM_LOG="$RUNS/${TAG}_ptxas.log"
OUT="$RUNS/${TAG}_run.log"

rm -rf "$CACHE"; mkdir -p "$CACHE" "$RUNS"; : > "$SHIM_LOG"

export QD_PTXAS="$PROBE_DIR/ptxas_shim.sh"
export QD_PTXAS_SHIM_LOG="$SHIM_LOG"
export QD_W43B_CACHE="$CACHE"
export QD_W43B_TAG="$TAG"
export PYTHONDONTWRITEBYTECODE=1
if [ -n "$JOBS" ]; then export QD_PTXAS_JOBS="$JOBS"; else unset QD_PTXAS_JOBS || true; fi

T0=$(date +%s%N)
"$PY" -I /home/qwe/src/test_mj/w44launch_ws/probes/w44launch_sha_gate.py "$SCENE" "$STEPS" eager "$NW" > "$OUT" 2>&1
RC=$?
T1=$(date +%s%N)
{
  echo "TAG=$TAG JOBS=${JOBS:-unset}"
  echo "RUN_WALL_NS_START=$T0"
  echo "RUN_WALL_NS_END=$T1"
  echo "RUN_WALL_MS=$(( (T1 - T0) / 1000000 ))"
  echo "RUN_RC=$RC"
  echo "PTXAS_CALLS=$(grep -c '' "$SHIM_LOG")"
} >> "$OUT"
exit 0
