#!/bin/bash
# A90 chain4: gate+pad 判决实验 (删 4 补 4) — B 臂 = arm_gate_pad + A90_NOOP_N=4。
set -u
cd /tmp/qd_a90/_probe
PY=/home/qwe/src/test_mj/venvs/align42/bin/python

echo "=== gate_pad census (bench-cfg, pre 段 op 数核对) ==="
flock -w 7200 /tmp/qd_gpu.lock env QD_OFFLINE_CACHE_FILE_PATH=/tmp/qd_a90/_probe/a90_qdcache A90_NOOP_N=4 \
  systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
  taskset -c 0-15 "$PY" -I /tmp/qd_a90/_probe/a90_seg_census.py \
    --repo /tmp/qd_a90/exp9/arm_gate_pad --scene rod_curved --nw 64 --steps 4 --bench-cfg \
    > /tmp/qd_a90/_probe/a90_seg_gatepad.log 2>&1
grep "^== final" /tmp/qd_a90/_probe/a90_seg_gatepad.log

echo "=== gate_pad ABAB (B 臂 A90_NOOP_N=4) ==="
TAG=a90-gatepad LOG=/tmp/qd_a90/_probe/a90_perf_gatepad.jsonl \
  BTREE=/tmp/qd_a90/exp9/arm_gate_pad EXTRA_ENV_B="A90_NOOP_N=4" \
  bash a90_perf_abab2.sh 2>&1 | tail -8
echo "=== chain4 done ==="
