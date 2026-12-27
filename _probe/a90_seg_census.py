#!/usr/bin/env python
"""A90 归因窗: whole-graph 分段 census — pre/iter0/post 段命名 op 序列 dump.

spy step_graph._capture_session_whole, 记录段 op 序列(核名+fill), 输出:
  - 每段 op 总数 + 命名 Counter + 有序序列(短名)
  - JSON 落盘 (A90_CENSUS_OUT)

用法: <align42 python> a90_seg_census.py --repo <mujoqo tree> --scene rod_curved --nw 64
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

AP = argparse.ArgumentParser()
AP.add_argument("--repo", required=True)
AP.add_argument("--scene", default="rod_curved")
AP.add_argument("--nw", type=int, default=64)
AP.add_argument("--steps", type=int, default=4)
AP.add_argument("--bench-cfg", action="store_true", help="qd.init 默认形态(bench 口径, cfg_optimization=True)+PCG cap")
args = AP.parse_args()

REPO = os.path.abspath(args.repo)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "benchmarks", "scenes"))

os.environ.setdefault("QD_OFFLINE_CACHE", "0")
os.environ.setdefault("QD_STEP_GRAPH", "1")
if args.bench_cfg:
    os.environ.setdefault("QD_PCG_RECORD_CAP", "12")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import quadrants as qd  # noqa: E402

if args.bench_cfg:
    qd.init(arch=qd.cuda)
else:
    qd.init(arch=qd.cuda, offline_cache=False, cfg_optimization=False)

import mujoco_qd as mjw  # noqa: E402
import mujoco_qd._src.step_graph as sg  # noqa: E402

import rod as rod_scenes  # noqa: E402

XMLS = {"rod": rod_scenes.ROD_XML, "rod_articulated": rod_scenes.ROD_ARTICULATED_XML,
        "rod_curved": rod_scenes.ROD_CURVED_XML}


def op_name(e):
    if type(e) is int:
        return "ITER-MARK"
    if type(e) is tuple and len(e) == 2 and type(e[0]) is int:
        return "BRK"
    if type(e) is tuple and len(e) >= 2 and e[0] == "fill":
        arr = e[1]
        arrname = type(arr).__name__
        return f"fill[{arrname}]"
    if type(e) is tuple and len(e) >= 1:
        k = e[0]
        fname = getattr(getattr(k, "func", None), "__name__", None) or getattr(k, "name", None) or repr(k)[:40]
        return f"k:{fname}"
    return repr(e)[:60]


orig_cap = sg._capture_session_whole
reports = []


def spy_cap(mm, dd, recorded):
    out = orig_cap(mm, dd, recorded)
    pre_ops, segs, post_ops, brk = recorded
    reports.append({
        "pre_seq": [op_name(e) for e in pre_ops],
        "iter_seqs": [[op_name(e) for e in s] for s in segs],
        "post_seq": [op_name(e) for e in post_ops],
        "brk": str(brk)[:60],
        "handle_ok": out is not None,
    })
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

print(f"== scene={args.scene} nw={args.nw} captures={len(reports)}")
for i, r in enumerate(reports):
    if i < len(reports) - 1:
        continue
    pre = r["pre_seq"]
    iters = r["iter_seqs"]
    post = r["post_seq"]
    print(f"== final capture {i}: pre={len(pre)} ops, iters={len(iters)} x {[len(s) for s in iters]}, post={len(post)} ops, ok={r['handle_ok']}")
    for segname, seq in (("PRE", pre), ("ITER0", iters[0] if iters else []), ("POST", post)):
        c = collections.Counter(seq)
        print(f"-- {segname} ({len(seq)} ops) --")
        for k, v in sorted(c.items()):
            print(f"   {v:3d}x {k}")

out_path = os.environ.get("A90_CENSUS_OUT", "/tmp/qd_a90/_probe/a90_seg_census_out.json")
with open(out_path, "w") as f:
    json.dump(reports, f, indent=1)
print("census written:", out_path)
