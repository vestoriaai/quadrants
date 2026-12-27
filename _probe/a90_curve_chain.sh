#!/bin/bash
# A90 归因窗 perf 队列 (24G 帽 + 竞争筛查 + 私有缓存):
# 1) gate (all-sites EXP-9) ABAB  2) gate_pre (pure-pre) ABAB  3) noop 注入 N=1,4,8 ABAB
set -u
cd /tmp/qd_a90/_probe

echo "=== [1/5] gate all-sites ABAB ==="
TAG=a90-gate LOG=/tmp/qd_a90/_probe/a90_perf_gate.jsonl \
  BTREE=/tmp/qd_a90/exp9/arm_gate bash a90_perf_abab2.sh 2>&1 | tail -8

echo "=== [2/5] gate_pre pure-pre ABAB ==="
TAG=a90-gatepre LOG=/tmp/qd_a90/_probe/a90_perf_gatepre.jsonl \
  BTREE=/tmp/qd_a90/exp9/arm_gate_pre bash a90_perf_abab2.sh 2>&1 | tail -8

echo "=== [3/5] noop N=1 ==="
TAG=a90-noop1 LOG=/tmp/qd_a90/_probe/a90_perf_noop1.jsonl A90_NOOP_N=1 \
  BTREE=/tmp/qd_a90/exp9/arm_noop bash a90_perf_abab2.sh 2>&1 | tail -8

echo "=== [4/5] noop N=4 ==="
TAG=a90-noop4 LOG=/tmp/qd_a90/_probe/a90_perf_noop4.jsonl A90_NOOP_N=4 \
  BTREE=/tmp/qd_a90/exp9/arm_noop bash a90_perf_abab2.sh 2>&1 | tail -8

echo "=== [5/5] noop N=8 ==="
TAG=a90-noop8 LOG=/tmp/qd_a90/_probe/a90_perf_noop8.jsonl A90_NOOP_N=8 \
  BTREE=/tmp/qd_a90/exp9/arm_noop bash a90_perf_abab2.sh 2>&1 | tail -8

echo "=== perf queue done ==="
# (追加) 6) QD_JV_COOP=0 对照: 同树同发射数, 仅核身份变 — 预期平价
echo "=== [6] JV_COOP=0 identity control ==="
TAG=a90-jvcoop0 LOG=/tmp/qd_a90/_probe/a90_perf_jvcoop0.jsonl EXTRA_ENV_B="QD_JV_COOP=0" \
  BTREE=/tmp/qd_a90/exp9/arm_base bash a90_perf_abab2.sh 2>&1 | tail -8
echo "=== chain fully done ==="
