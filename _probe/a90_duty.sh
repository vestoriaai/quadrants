#!/bin/bash
# A90 归因窗: replay 期 GPU 占空比 — 整步图回放步长 vs GPU 活动占比。
# 50ms 采样 SM util; runner 30 replay 步。双臂同 taskset。
set -u
PY=/home/qwe/src/test_mj/venvs/align42/bin/python
for pair in "arm_base base" "arm_gate_pre gatepre"; do
  set -- $pair
  tree=$1; tag=$2
  flock -w 7200 /tmp/qd_gpu.lock bash -c "
    ( for i in \$(seq 1 200); do
        nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits >> /tmp/qd_a90/_probe/.duty_${tag}.txt
        sleep 0.1
      done ) &
    sampler=\$!
    env QD_STEP_GRAPH=1 QD_OFFLINE_CACHE_FILE_PATH=/tmp/qd_a90/_probe/a90_qdcache \
      systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
      taskset -c 0-15 $PY -I /tmp/qd_a90/_probe/a90_nsys_runner.py \
        --repo /tmp/qd_a90/exp9/$tree --scene rod_curved --nw 64 --warm 10 --steps 30 \
        > /tmp/qd_a90/_probe/a90_duty_${tag}.log 2>&1
    kill \$sampler 2>/dev/null
  "
  echo "$tag duty: $(cat /tmp/qd_a90/_probe/.duty_${tag}.txt | awk '{s+=$1; n++} END {printf "mean=%.1f%% n=%d", s/n, n}')"
done
echo duty done
