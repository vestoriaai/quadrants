#!/bin/bash
# A90 微复现矩阵: S=0,2,4,6,8 × 2 rep — flock 串行 (与曲线链互斥), 锁内采样无竞争。
set -u
PY=/home/qwe/src/test_mj/venvs/align42/bin/python
for s in 0 4 2 6 8 0 4; do
  flock -w 7200 /tmp/qd_gpu.lock \
    systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
    taskset -c 0-15 "$PY" -I /tmp/qd_a90/_probe/a90_micro_repro.py \
      --pre 140 --slow $s --body 15 --post 20 --reps 300 2>&1 | grep -E "RESULT|ISOLATED"
done
echo "micro matrix done"
