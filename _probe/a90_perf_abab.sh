#!/bin/bash
# A90 归因窗 perf: rod_curved qd_cuda w64 — A/B ABAB 交错 × 2 轮 fresh-process。
# A = arm_base (HEAD 042270e 导出, rod_curved 原 170 发射路径)
# B = $BTREE (默认 arm_gate_pre = 纯 pre 段 −4 空发射门禁)
# 协议同 w42d: flock /tmp/qd_gpu.lock; QD_OFFLINE_CACHE=0; systemd-run 40G;
# taskset 0-15 双臂同; warmup 200 + steps 1000。
set -u
PY=/home/qwe/src/test_mj/venvs/align42/bin/python
ATREE=${ATREE:-/tmp/qd_a90/exp9/arm_base}
BTREE=${BTREE:-/tmp/qd_a90/exp9/arm_gate_pre}
SCENE=${SCENE:-rod_curved}
ROUNDS=${ROUNDS:-2}
LOG=${LOG:-/tmp/qd_a90/_probe/a90_perf_runs.jsonl}
TAG=${TAG:-a90}

run_one() { # side tree round
  local side=$1 tree=$2 rd=$3
  local line
  line=$(flock -w 7200 /tmp/qd_gpu.lock \
    env BENCH_REPO="$tree" QD_OFFLINE_CACHE=0 \
    systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 \
    taskset -c 0-15 "$PY" "$tree/benchmarks/bench_std.py" worker --arm qd_cuda --scene "$SCENE" \
      --nworld 64 --warmup 200 --steps 1000 --round-idx "$rd" --pin off 2>&1 \
    | grep '^RESULT_JSON ' | head -1)
  if [ -n "$line" ]; then
    echo "$line" | sed 's/^RESULT_JSON //' | python3 /tmp/qd_a90/_probe/a90_perf_parse.py "$side" "$TAG" >> "$LOG"
  else
    echo "  [$side r$rd] FAILED"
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
    print(f"{side}: {vals[side]} med={med(vals[side]):,.1f} cksum={cks[side]}")
if "A" in vals and "B" in vals:
    d = (med(vals["B"]) - med(vals["A"])) / med(vals["A"]) * 100.0
    print(f"delta B vs A = {d:+.2f}%")
EOF
