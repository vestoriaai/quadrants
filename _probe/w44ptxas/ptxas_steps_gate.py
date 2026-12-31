#!/usr/bin/env python3
"""W44 R5 门3 steps/s 点探针: 暖缓存 + 固定场景步环计时 + 终态 sha。

usage: ptxas_steps_gate.py <scene> <steps> [mode] [nw]
  骨架与 w44launch_sha_gate.py 同源 (mujoqo main 7738c9a 只读)。
输出: RESULT_JSON: {"steps_per_s": ..., "sha_final": ..., "sha_s1": ..., ...}
口径: 暖缓存 (QD_W43B_CACHE 已播种) + 全部步完成后统一 qd.sync,
  steps/s = STEPS / 墙钟 (含每步 sync 语义 = eager; graph 模式 = replay)。
"""
import hashlib
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.environ.get("QD_W44LAUNCH_MJQD_ROOT", "/home/qwe/src/test_mj/repos/mujoqo")
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "benchmarks", "scenes"))

SCENE = sys.argv[1] if len(sys.argv) > 1 else "tunnel3"
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 300
MODE = sys.argv[3] if len(sys.argv) > 3 else "graph"
NW = int(sys.argv[4]) if len(sys.argv) > 4 else 1

os.environ.setdefault("QD_PLAN", "0")
if MODE == "graph":
    os.environ["QD_STEP_GRAPH"] = "1"

import numpy as np
import quadrants as qd

ARCH = os.environ.get("QD_W43B_ARCH", "cuda")
qd.init(arch=getattr(qd, ARCH), cfg_optimization=False, offline_cache=True,
        offline_cache_file_path=os.environ["QD_W43B_CACHE"])

import mujoco
import mujoco_qd as mjw

if SCENE == "tunnel3":
    from ipc_cloth import IPC_TUNNEL_XML as XML
elif SCENE == "rod":
    from rod import ROD_XML as XML
else:
    raise SystemExit("scene?")

mjm = mujoco.MjModel.from_xml_string(XML)
m = mjw.put_model(mjm)
d = mjw.put_data(mjm, mujoco.MjData(mjm), nworld=NW)
if not os.environ.get("QD_W43B_NO_EXCITE"):
    qvel = np.full(tuple(d.qvel.shape), -0.5, dtype=np.float32)
    d.qvel.from_numpy(qvel)


def _sha():
    parts = []
    for f in ("qpos", "qvel", "flexvert_xpos"):
        a = np.asarray(getattr(d, f).to_numpy(), dtype=np.float32)
        parts.append(a.view(np.uint32).tobytes())
    return hashlib.sha256(b"|".join(parts)).hexdigest()[:16]


shas = {}
t0 = time.perf_counter()
for i in range(STEPS):
    mjw.step(m, d)
    qd.sync()
    if i in (0, STEPS // 2):
        shas["s%d" % (i + 1)] = _sha()
t1 = time.perf_counter()
shas["s%d" % STEPS] = _sha()

wall = t1 - t0
print("RESULT_JSON:" + json.dumps({
    "probe": "w44ptxas_steps_gate", "scene": SCENE, "steps": STEPS, "mode": MODE, "nw": NW,
    "engine_so": os.environ.get("QD_W43B_TAG", ""),
    "wall_s": round(wall, 3), "steps_per_s": round(STEPS / wall, 1), "sha": shas,
}), flush=True)
