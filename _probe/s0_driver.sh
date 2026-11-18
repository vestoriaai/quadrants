#!/bin/bash
# S0 败率基线驱动: N 轮 × 独立进程 × humanoid nw=64 metal RETAINED_FLUSH=1 + QD_DEBUG_ADSTACK canary 轮询.
# 用法: s0_driver.sh <n_rounds> <tag> [extra env as KEY=V ...]
set -u
N=${1:-10}
TAG=${2:-base}
shift 2 2>/dev/null || shift $#
PY=/tmp/flush-wt/.venv-run/bin/python
LOGD=/tmp/flush-wt/_probe/logs
export PYTHONPATH=/tmp/flush-wt/_deps
export MQD_ROOT=/Users/mini0/Code/mujoqo
mkdir -p "$LOGD"
pass=0; fail=0
declare -a failkinds
FLUSH=${FLUSH:-1}
for i in $(seq 1 "$N"); do
  log="$LOGD/${TAG}_r$i.log"
  env QD_METAL_RETAINED_FLUSH=$FLUSH QD_DEBUG_ADSTACK=1 QD_ACT_DEV=0 QD_PROBE_ARCH=metal \
      QD_COMPOS_MEGA=0 \
      QD_ALLOC_LOG=stderr \
      "$@" \
      "$PY" /tmp/flush-wt/_probe/s0_round.py --xml humanoid --T 3 --nworld 64 --reps 3 --fwd-steps 30 \
      > "$log" 2>&1 &
  rpid=$!
  # 看门狗: 600s 未结束判 hang kill -9(缓存命中轮 ~4min, 冷编译轮另计)
  w=0
  while kill -0 $rpid 2>/dev/null && [ $w -lt 600 ]; do sleep 5; w=$((w+5)); done
  if kill -0 $rpid 2>/dev/null; then
    kill -9 $rpid 2>/dev/null
    echo "HANGWATCHDOG: round $i killed at ${w}s" >> "$log"
  fi
  wait $rpid 2>/dev/null
  rc=$?
  verdict=$(grep "canary=NO" "$log" 2>/dev/null | grep -cv "poll#0 ")
  overflow=$(grep -c "Adstack overflow" "$log" 2>/dev/null)
  gradmm=$(grep -c "GRAD_BAD" "$log" 2>/dev/null)
  hang=$(grep -c "HANGWATCHDOG" "$log" 2>/dev/null)
  maxrss=$(grep -o "maxrss=[0-9.]*GB" "$log" | tail -1 | grep -o "[0-9.]*")
  kinds=""
  [ "$overflow" -gt 0 ] && kinds="${kinds}overflow,"
  [ "$gradmm" -gt 0 ] && kinds="${kinds}grad_bad,"
  [ "$verdict" -gt 0 ] && kinds="${kinds}canary(${verdict}),"
  [ "$hang" -gt 0 ] && kinds="${kinds}hang,"
  if [ $rc -ne 0 ] && [ -z "$kinds" ]; then kinds="exc_rc$rc,"; fi
  if [ -n "$kinds" ]; then
    fail=$((fail+1)); failkinds+=("r$i:$kinds")
    echo "round $i: FAIL $kinds (rc=$rc) log=$log"
  else
    pass=$((pass+1))
    echo "round $i: PASS (rc=$rc maxrss=${maxrss:-?}GB) log=$log"
  fi
done
echo "== BASELINE[$TAG]: PASS=$pass FAIL=$fail / $N =="
for k in "${failkinds[@]:-}"; do [ -n "$k" ] && echo "  $k"; done
