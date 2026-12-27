#!/usr/bin/env python
"""A90 归因窗: bench-形态 whole-graph replay census — rod_curved cuda64.

复刻 bench_std worker 的 quadrants 配置 (qd.init(arch=cuda) 默认 cfg_optimization
+ QD_STEP_GRAPH=1 QD_PCG_RECORD_CAP=12), 统计 200 步: replay_ok / guard_miss /
capture 尝试/失败 / eager 步, 并抓 QD_WARN(stderr) 的捕获失败原因。

用法: <python> a90_replay_census_bench.py --repo <tree> [--census-cfg]
  --census-cfg = cfg_optimization=False (census 探针形态, 对照用)
"""
from __future__ import annotations

import argparse
import os
import sys

AP = argparse.ArgumentParser()
AP.add_argument("--repo", required=True)
AP.add_argument("--scene", default="rod_curved")
AP.add_argument("--nw", type=int, default=64)
AP.add_argument("--steps", type=int, default=200)
AP.add_argument("--census-cfg", action="store_true")
args = AP.parse_args()

REPO = os.path.abspath(args.repo)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "benchmarks", "scenes"))

os.environ.setdefault("QD_STEP_GRAPH", "1")
os.environ.setdefault("QD_PCG_RECORD_CAP", "12")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import quadrants as qd  # noqa: E402

if args.census_cfg:
    qd.init(arch=qd.cuda, offline_cache=False, cfg_optimization=False)
else:
    qd.init(arch=qd.cuda)

import mujoco_qd as mjw  # noqa: E402
import mujoco_qd._src.step_graph as sg  # noqa: E402

import rod as rod_scenes  # noqa: E402

XMLS = {"rod": rod_scenes.ROD_XML, "rod_articulated": rod_scenes.ROD_ARTICULATED_XML,
        "rod_curved": rod_scenes.ROD_CURVED_XML}

STATS = {"replay_ok": 0, "guard_miss": 0, "capture": 0, "capture_fail": 0, "capture_exc": 0}
CAPTURE_ERRORS = []

orig_replay = sg._StepGraphWhole.replay


def spy_replay(self, m, d):
    ok = orig_replay(self, m, d)
    STATS["replay_ok" if ok else "guard_miss"] += 1
    return ok


sg._StepGraphWhole.replay = spy_replay

orig_cap = sg._capture_session_whole


def spy_cap(mm, dd, recorded):
    try:
        out = orig_cap(mm, dd, recorded)
    except Exception as e:  # noqa: BLE001
        STATS["capture_exc"] += 1
        CAPTURE_ERRORS.append(f"EXC {type(e).__name__}: {e}")
        return None
    STATS["capture"] += 1
    if out is None:
        STATS["capture_fail"] += 1
    return out


sg._capture_session_whole = spy_cap

mjm = mujoco.MjModel.from_xml_string(XMLS[args.scene])
mjd = mujoco.MjData(mjm)
mjd.qpos[:] = 0.02 * np.sin(1.7 * np.arange(mjm.nq) + 0.3)
mjd.qvel[:] = 0.5 * np.cos(1.3 * np.arange(mjm.nv))
m = mjw.put_model(mjm)
d = mjw.put_data(mjm, mjd, nworld=args.nw)

from mujoco_qd._src import forward as qd_forward  # noqa: E402

for _ in range(args.steps):
    qd_forward.step(m, d)
qd.sync()

print(f"== repo={args.repo} scene={args.scene} census_cfg={args.census_cfg}")
print(f"== steps={args.steps} stats: {STATS}")
for e in CAPTURE_ERRORS[:3]:
    print("   ", e)
