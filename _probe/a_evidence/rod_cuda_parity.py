#!/usr/bin/env python
"""§165d rod CUDA 修复后 CPU/CUDA 数值对照 (worker 版, 每 arm 一进程).

用法: PARITY_ARCH=cuda|cpu python rod_cuda_parity.py <scene> <nworld> <steps>
输出: RESULT_PARITY json 行 (stdout)。
"""
import json
import os
import sys

import numpy as np

MJQD_REPO = os.environ.get("MJQD_REPO", "/tmp/mjqd_cudafix")
ROD_SCENES = "/tmp/mjw_rod/_probe/rod_scenes"

sys.path.insert(0, ROD_SCENES)
sys.path.insert(0, MJQD_REPO)
import rod  # noqa: E402

scenes = dict(rod.SCENES)
import pathlib  # noqa: E402

bench_src = pathlib.Path("/tmp/mjw_rod/_probe/bench_rod_perf.py").read_text()
scenes.setdefault(
    "box_contact_dense", bench_src.split('BOX_CONTACT_DENSE_XML = """')[1].split('"""')[0]
)

scene = sys.argv[1]
nworld = int(sys.argv[2])
steps = int(sys.argv[3])
arch = os.environ.get("PARITY_ARCH", "cuda")

import mujoco  # noqa: E402
import quadrants as qd  # noqa: E402

qd.init(arch=qd.cuda if arch == "cuda" else qd.cpu)
import mujoco_qd as mjw  # noqa: E402

mjm = mujoco.MjModel.from_xml_string(scenes[scene])
mjd = mujoco.MjData(mjm)
m = mjw.put_model(mjm)
d = mjw.put_data(mjm, mjd, nworld=nworld)
for _ in range(steps):
    mjw.step(m, d)
qd.sync()
try:
    nacon = int(d.nacon.numpy())
except Exception:
    nacon = None
qpos = d.qpos.to_numpy()
result = {
    "arm": f"qd_{arch}",
    "scene": scene,
    "nworld": nworld,
    "steps": steps,
    "nacon": nacon,
    "qpos_sum": float(qpos.sum()),
    "qpos_absmax": float(np.abs(qpos).max()) if qpos.size else 0.0,
    "qpos_head": qpos.ravel()[:256].tolist(),
}
print("RESULT_PARITY " + json.dumps(result), flush=True)
