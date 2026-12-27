#!/bin/bash
# A90 归因窗 perf v2: rod_curved qd_cuda w64 — A/B ABAB 交错 × 2 轮 fresh-process。
# 竞争防护: 每轮采样 nvidia-smi compute-apps; 发现非本跑 pid = 轮污染 → 标注并复跑(≤3 次)。
# A = arm_base, B = $BTREE (默认 arm_gate_pre; 曲线用 arm_noop + A90_NOOP_N)
set -u
PY=/home/qwe/src/test_mj/venvs/align42/bin/python
ATREE=${ATREE:-/tmp/qd_a90/exp9/arm_base}
BTREE=${BTREE:-/tmp/qd_a90/exp9/arm_gate_pre}
SCENE=${SCENE:-rod_curved}
ROUNDS=${ROUNDS:-2}
LOG=${LOG:-/tmp/qd_a90/_probe/a90_perf_runs2.jsonl}
TAG=${TAG:-a90}

run_one() { # side tree round
  local side=$1 tree=$2 rd=$3
  local line polluted="" tries=0
  local arm_extra=""
  if [ "$side" = "B" ] && [ -n "${EXTRA_ENV_B:-}" ]; then arm_extra="$EXTRA_ENV_B"; fi
  if [ "$side" = "A" ] && [ -n "${EXTRA_ENV_A:-}" ]; then arm_extra="$EXTRA_ENV_A"; fi
  while [ $tries -lt 3 ]; do
    tries=$((tries+1))
    # fd-9 持锁(exec 于替换体内打开, 保证子 shell 可见) + 锁内竞争采样:
    # 采样器只在持锁后启动 (锁前他跑不算污染)
    line=$(
      exec 9>>/tmp/qd_gpu.lock
      flock -w 7200 9 || { echo "LOCK-FAIL"; return; }
      ( while true; do
          nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | sort | tr '\n' ',' > /tmp/qd_a90/_probe/.gpu_apps_${side}_${rd}.txt
          sleep 4
        done ) &
      sampler=$!
      env BENCH_REPO="$tree" QD_OFFLINE_CACHE_FILE_PATH=${QDCACHE:-/tmp/qd_a90/_probe/a90_qdcache} ${arm_extra} \
        systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 \
        taskset -c 0-15 "$PY" "$tree/benchmarks/bench_std.py" worker --arm qd_cuda --scene "$SCENE" \
          --nworld 64 --warmup 200 --steps 1000 --round-idx "$rd" --pin off 2>&1 \
        | grep '^RESULT_JSON ' | head -1
      kill $sampler 2>/dev/null
      wait $sampler 2>/dev/null
    )
    # 竞争判定: 采样到的 pid 集合里出现非本跑 bench 的 pid
    if [ -n "$line" ]; then
      polluted=$(python3 /tmp/qd_a90/_probe/a90_contam_check.py /tmp/qd_a90/_probe/.gpu_apps_${side}_${rd}.txt "$$" 2>/dev/null || echo UNKNOWN)
    fi
    if [ -n "$line" ] && [ "$polluted" = "CLEAN" ]; then
      break
    elif [ -n "$line" ] && [ "$polluted" != "CLEAN" ]; then
      echo "  [$side r$rd attempt$tries] CONTAMINATED($polluted) — re-running"
      sleep 20
    elif [ -z "$line" ]; then
      echo "  [$side r$rd attempt$tries] FAILED"
      sleep 10
    fi
  done
  if [ -n "$line" ]; then
    echo "$line" | sed 's/^RESULT_JSON //' | python3 /tmp/qd_a90/_probe/a90_perf_parse.py "$side" "$TAG" >> "$LOG"
  fi
}

: > "$LOG"
for rd in $(seq 0 $((ROUNDS-1))); do
  run_one A "$ATREE" "$rd"
  run_one B "$BTREE" "$rd"
done

echo "=== summary ($SCENE A=$ATREE B=$BTREE) ==="
python3 - "$LOG" <<'EOF'
import json, sys, collections
vals = collections.defaultdict(list)
cks = collections.defaultdict(set)
for line in open(sys.argv[1]):
    r = json.loads(line)
    m = r["world_steps_per_s"] if r["nworld"] > 1 else r["steps_per_s"]
    vals[r["side"]].append(m)
    cks[r["side"]].add(r["sanity"]["qpos_sha1_w0"])
def med(x):
    s = sorted(x); n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
for side in ("A", "B"):
    if side in vals:
        print(f"{side}: {vals[side]} med={med(vals[side]):,.1f} cksum={cks[side]}")
if "A" in vals and "B" in vals:
    d = (med(vals["B"]) - med(vals["A"])) / med(vals["A"]) * 100.0
    print(f"delta B vs A = {d:+.2f}%")
EOF
