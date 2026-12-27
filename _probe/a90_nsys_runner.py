#!/usr/bin/env python
"""A90 归因窗: nsys 取证 runner — rod_curved cuda64 whole-graph 稳态 30 步。

在 nsys profile 下运行; 产出紧凑 timeline 供双臂 diff:
  - 每步 cuGraphLaunch 次数
  - kernel 执行区间 (per-node start/end) → 步内间隙分布
用法: nsys profile -o <out> python a90_nsys_runner.py --repo <tree>
"""
from __future__ import annotations

import argparse
import os
import sys

AP = argparse.ArgumentParser()
AP.add_argument("--repo", required=True)
AP.add_argument("--scene", default="rod_curved")
AP.add_argument("--nw", type=int, default=64)
AP.add_argument("--warm", type=int, default=10)
AP.add_argument("--steps", type=int, default=30)
args = AP.parse_args()

REPO = os.path.abspath(args.repo)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "benchmarks", "scenes"))
os.environ.setdefault("QD_STEP_GRAPH", "1")
os.environ.setdefault("QD_OFFLINE_CACHE", "0")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import quadrants as qd  # noqa: E402

qd.init(arch=qd.cuda, offline_cache=False, cfg_optimization=False)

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
for _ in range(args.steps):
    qd_forward.step(m, d)
qd.sync()
print("nsys runner done", file=sys.stderr)
