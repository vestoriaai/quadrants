#!/usr/bin/env python
"""A90 归因窗: quadrants 层微复现 — 合成 whole 图 (pre 链 + 条件 WHILE + post) 的
流水回放吞吐对 pre 段节点数/构成的敏感性 (脱离 mujoqo 的最小探针)。

结构: pre = P 个快路径发射(同参同核) + S 个慢路径发射(双数组交替 → arg 字节
失配 → memcpy 节点), while 体 = B 个发射 (nsolving=0, max_iter=1 → 恰一圈),
post = Q 个发射。对照 S=0/2 (对应 EXP-9 的 −2 memcpy 节点)。

用法: python a90_micro_repro.py [--pre 20] [--slow 0|2] [--body 4] [--post 4]
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

AP = argparse.ArgumentParser()
AP.add_argument("--pre", type=int, default=20)
AP.add_argument("--slow", type=int, default=2)
AP.add_argument("--body", type=int, default=4)
AP.add_argument("--post", type=int, default=4)
AP.add_argument("--reps", type=int, default=200)
args = AP.parse_args()

os.environ.setdefault("QD_OFFLINE_CACHE_FILE_PATH", "/tmp/qd_a90/_probe/a90_qdcache")

import quadrants as qd  # noqa: E402
from quadrants.lang import impl  # noqa: E402


qd.init(arch=qd.cuda)

prog = impl.get_runtime().prog


@qd.kernel
def bump(x: qd.types.ndarray(dtype=qd.f32, ndim=1)):
    x[0] = x[0] + 1.0


@qd.kernel
def bump2(x: qd.types.ndarray(dtype=qd.f32, ndim=1)):
    for i in range(1):
        x[i] = x[i] + 2.0


a = qd.ndarray(dtype=qd.f32, shape=(64,))
b = qd.ndarray(dtype=qd.f32, shape=(64,))
cond = qd.ndarray(dtype=int, shape=(1,))  # zero_fill=0 → nsolving=0
# nsolving 默认 zero_fill=0 → while 恰跑一圈

# eager 暖机: 让两个核的 per-handle scratch + shadow 就位 (FAST 判定面)
for _ in range(3):
    bump(a)
    bump(b)
qd.sync()

P, S, B, Q = args.pre, args.slow, args.body, args.post

# ---- 捕获: pre(S 个慢交替) → while(body) → post ----
cond_ptr = prog.get_ndarray_data_ptr_as_int(cond.arr)
ok = prog.step_while_nested_alloc(cond_ptr, 1)
assert ok, "nested_alloc failed"
assert prog.step_capture_begin(), "capture_begin failed"

for _ in range(P):
    bump(a)
for i in range(S):
    if i % 2 == 0:
        bump(a)
    else:
        bump(b)
if not prog.step_while_nested_begin():
    raise SystemExit("nested_begin failed")
for _ in range(B):
    bump(a)
prog.step_while_nested_end()
for _ in range(Q):
    bump(a)
handle = prog.step_capture_end()
assert handle is not None and handle >= 0, f"capture_end failed: {handle}"
print(f"captured handle={handle} pre={P}(+{S} slow) body={B} post={Q}")

qd.sync()

# ---- 流水回放吞吐 (无逐步 sync — bench 口径) ----
for _ in range(20):
    prog.step_graph_launch(handle)  # 热身
qd.sync()

t0 = time.perf_counter()
for _ in range(args.reps):
    prog.step_graph_launch(handle)
qd.sync()
wall = time.perf_counter() - t0
per_step_us = wall / args.reps * 1e6
print(f"RESULT pre={P} slow={S} body={B} post={Q} reps={args.reps} "
      f"per_step={per_step_us:.1f}us total={wall:.3f}s")

# ---- 同步逐步延迟 (隔离口径) ----
walls = []
for _ in range(20):
    t0 = time.perf_counter()
    prog.step_graph_launch(handle)
    qd.sync()
    walls.append((time.perf_counter() - t0) * 1e6)
walls.sort()
print(f"ISOLATED pre={P} slow={S}: median={statistics.median(walls):.1f}us "
      f"p10={walls[2]:.1f} p90={walls[18]:.1f}")
