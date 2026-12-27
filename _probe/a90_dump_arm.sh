#!/bin/bash
# A90 归因窗: bench-形态图拓扑 dump — 用插桩 wheel (QD_GRAPH_DUMP) 对指定 mujoqo 树
# dump 整步图 (G_whole + while-body)。flock + cache=0, ~5 分钟/臂。
# 用法: a90_dump_arm.sh <tree> <out_tag>
set -u
TREE=$1
TAG=$2
PY=/tmp/qd_a90_venv/bin/python
flock -w 7200 /tmp/qd_gpu.lock \
  env QD_GRAPH_DUMP=/tmp/qd_a90/_probe/a90_dump_${TAG}.txt \
      QD_OFFLINE_CACHE_FILE_PATH=${QDCACHE:-/tmp/qd_a90/_probe/a90_qdcache} \
  systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 \
  taskset -c 0-15 "$PY" -I /tmp/qd_a90/_probe/a90_seg_census.py \
    --repo "$TREE" --scene rod_curved --nw 64 --steps 4 --bench-cfg \
    > /tmp/qd_a90/_probe/a90_dump_${TAG}.census.log 2>&1
echo "dump done: /tmp/qd_a90/_probe/a90_dump_${TAG}.txt"
grep -c "qd-graph-dump" /tmp/qd_a90/_probe/a90_dump_${TAG}.txt 2>/dev/null || echo "(no dump lines — capture may have failed)"
tail -3 /tmp/qd_a90/_probe/a90_dump_${TAG}.census.log
