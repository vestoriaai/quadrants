#!/bin/bash
# A90 归因窗: ABAB 结束后自动接续 — bench 形态 replay census ×3 臂 + bench 形态图 dump ×2。
set -u
# 等 ABAB 任务退出 (其最后一个 bench python 退出 = 无 bench_std 进程)
while pgrep -f "bench_std.py worker" > /dev/null; do sleep 15; done
echo "=== ABAB done, starting census chain ==="
PY=/home/qwe/src/test_mj/venvs/align42/bin/python

echo "--- census bench-style base ---"
flock -w 7200 /tmp/qd_gpu.lock env QD_OFFLINE_CACHE=0 systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 \
  taskset -c 0-15 "$PY" -I /tmp/qd_a90/_probe/a90_replay_census_bench.py --repo /tmp/qd_a90/exp9/arm_base --steps 200 \
  > /tmp/qd_a90/_probe/a90_rc_base.log 2>&1
grep "^==" /tmp/qd_a90/_probe/a90_rc_base.log

echo "--- census bench-style gate_pre ---"
flock -w 7200 /tmp/qd_gpu.lock env QD_OFFLINE_CACHE=0 systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 \
  taskset -c 0-15 "$PY" -I /tmp/qd_a90/_probe/a90_replay_census_bench.py --repo /tmp/qd_a90/exp9/arm_gate_pre --steps 200 \
  > /tmp/qd_a90/_probe/a90_rc_gatepre.log 2>&1
grep "^==" /tmp/qd_a90/_probe/a90_rc_gatepre.log

echo "--- census bench-style gate (all-sites) ---"
flock -w 7200 /tmp/qd_gpu.lock env QD_OFFLINE_CACHE=0 systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 \
  taskset -c 0-15 "$PY" -I /tmp/qd_a90/_probe/a90_replay_census_bench.py --repo /tmp/qd_a90/exp9/arm_gate --steps 200 \
  > /tmp/qd_a90/_probe/a90_rc_gate.log 2>&1
grep "^==" /tmp/qd_a90/_probe/a90_rc_gate.log

echo "--- census census-style gate_pre (对照, cfg_opt=False) ---"
flock -w 7200 /tmp/qd_gpu.lock env QD_OFFLINE_CACHE=0 systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 \
  taskset -c 0-15 "$PY" -I /tmp/qd_a90/_probe/a90_replay_census_bench.py --repo /tmp/qd_a90/exp9/arm_gate_pre --steps 200 --census-cfg \
  > /tmp/qd_a90/_probe/a90_rc_gatepre_ccfg.log 2>&1
grep "^==" /tmp/qd_a90/_probe/a90_rc_gatepre_ccfg.log

echo "--- dump bench-style base ---"
bash /tmp/qd_a90/_probe/a90_dump_arm.sh /tmp/qd_a90/exp9/arm_base base
echo "--- dump bench-style gate_pre ---"
bash /tmp/qd_a90/_probe/a90_dump_arm.sh /tmp/qd_a90/exp9/arm_gate_pre gatepre
echo "=== census chain done ==="
