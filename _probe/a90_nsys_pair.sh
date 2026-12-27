#!/bin/bash
# A90 归因窗: nsys 时间线取证 ×2 臂 (base / gate_pre) — flock 串行插队曲线链。
set -u
RUN=/tmp/qd_a90/_probe/a90_nsys_runner.py
PY=/home/qwe/src/test_mj/venvs/align42/bin/python
NSYS=/home/qwe/.local/cuda-13.2/bin/nsys

for pair in "arm_base base" "arm_gate_pre gatepre"; do
  set -- $pair
  tree=$1; tag=$2
  rm -f /tmp/qd_a90/_probe/a90_nsys_${tag}.sqlite /tmp/qd_a90/_probe/a90_nsys_${tag}.nsys-rep
  flock -w 7200 /tmp/qd_gpu.lock \
    env QD_STEP_GRAPH=1 QD_OFFLINE_CACHE_FILE_PATH=/tmp/qd_a90/_probe/a90_qdcache \
    "$NSYS" profile -f true -o /tmp/qd_a90/_probe/a90_nsys_${tag} \
      --trace=cuda,nvtx --sample=none --cpuctxsw=none \
      systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
      taskset -c 0-15 "$PY" -I "$RUN" --repo /tmp/qd_a90/exp9/$tree \
        --scene rod_curved --nw 64 --warm 10 --steps 30 \
      > /tmp/qd_a90/_probe/a90_nsys_${tag}.log 2>&1
  echo "nsys $tag: rc=$?"
  "$NSYS" export --type sqlite -o /tmp/qd_a90/_probe/a90_nsys_${tag}.sqlite \
    /tmp/qd_a90/_probe/a90_nsys_${tag}.nsys-rep >> /tmp/qd_a90/_probe/a90_nsys_${tag}.log 2>&1
  echo "export $tag: rc=$?"
done
echo "nsys pair done"
