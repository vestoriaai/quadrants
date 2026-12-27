#!/bin/bash
# A90 归因窗 chain3: gate_half (−2 中点) census + ABAB — 接在 chain2 后。
set -u
cd /tmp/qd_a90/_probe
PY=/home/qwe/src/test_mj/venvs/align42/bin/python

echo "=== gate_half census (CUDA, bench-cfg) ==="
flock -w 7200 /tmp/qd_gpu.lock env QD_OFFLINE_CACHE_FILE_PATH=/tmp/qd_a90/_probe/a90_qdcache \
  systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
  taskset -c 0-15 "$PY" -I /tmp/qd_a90/_probe/a90_seg_census.py \
    --repo /tmp/qd_a90/exp9/arm_gate_half --scene rod_curved --nw 64 --steps 4 --bench-cfg \
    > /tmp/qd_a90/_probe/a90_seg_gatehalf.log 2>&1
grep "^== final" /tmp/qd_a90/_probe/a90_seg_gatehalf.log

echo "=== gate_half ABAB ==="
TAG=a90-gatehalf LOG=/tmp/qd_a90/_probe/a90_perf_gatehalf.jsonl \
  BTREE=/tmp/qd_a90/exp9/arm_gate_half bash a90_perf_abab2.sh 2>&1 | tail -8
echo "=== chain3 done ==="
