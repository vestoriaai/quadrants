#!/usr/bin/env python
"""A90 归因窗: whole-graph 回放逐步延迟 — qd.sync 每步, 测稳态步延迟分布.

输出: warm 后 N 步的逐步 wall (ms) — median/p10/p90 + 末 10 步逐值。
双臂对比 = 图回放执行时间差 (host 块在 cuGraphLaunch 上的部分同含)。
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

AP = argparse.ArgumentParser()
AP.add_argument("--repo", required=True)
AP.add_argument("--scene", default="rod_curved")
AP.add_argument("--nw", type=int, default=64)
AP.add_argument("--warm", type=int, default=8)
AP.add_argument("--steps", type=int, default=40)
args = AP.parse_args()

REPO = os.path.abspath(args.repo)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "benchmarks", "scenes"))
os.environ.setdefault("QD_STEP_GRAPH", "1")
os.environ.setdefault("QD_OFFLINE_CACHE_FILE_PATH", "/tmp/qd_a90/_probe/a90_qdcache")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import quadrants as qd  # noqa: E402

qd.init(arch=qd.cuda)

import mujoco_qd as mjw  # noqa: E402
import rod as rod_scenes  # noqa: E402

XMLS = {"rod": rod_scenes.ROD_XML, "rod_articulated": rod_scenes.ROD_ARTICULATED_XML,
        "rod_curved": rod_scenes.ROD_CURVED_XML}

mjm = mujoco.MjModel.from_xml_string(XMLS[args.scene])
mjd = mujoco.MjData(mjm)
mjd.qpos[:] = 0.02 * np.sin(1.7 * np.arange(mjm.nq) + 0.3)
mjd.qvel[:] = 0.5 * np.cos(1.3 * np.arange(mjm.nv))
m = mjw.put_model(mjm)
d = mjw.put_data(mjm, mjd, nworld=args.nw)

from mujoco_qd._src import forward as qd_forward  # noqa: E402

for _ in range(args.warm):
    qd_forward.step(m, d)
qd.sync()

walls = []
for i in range(args.steps):
    t0 = time.perf_counter()
    qd_forward.step(m, d)
    qd.sync()
    walls.append((time.perf_counter() - t0) * 1e3)

walls.sort()
n = len(walls)
print(f"== repo={args.repo}")
print(f"== {n} steps: median={statistics.median(walls):.3f}ms p10={walls[n//10]:.3f} p90={walls[(9*n)//10]:.3f} min={walls[0]:.3f} max={walls[-1]:.3f}")
print("last10:", " ".join(f"{w:.2f}" for w in walls[-10:]))
