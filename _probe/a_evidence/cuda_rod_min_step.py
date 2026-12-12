#!/usr/bin/env python
"""§165d CUDA ILLEGAL_ADDRESS 最小步进复现(mujoqo 层, rod 场景).

用法(须 flock + CUDA_LAUNCH_BLOCKING=1 钉真凶):
  CUDA_LAUNCH_BLOCKING=1 flock -w 7200 /tmp/qd_gpu.lock \
    /tmp/m161d/venv_mjw41/bin/python cuda_rod_min_step.py [scene] [nworld]

env: MJQD_REPO(默认 /tmp/mjw_rodperf), ROD_SCENES(默认 /tmp/mjw_rod/_probe/rod_scenes)
"""
import os
import sys

MJQD_REPO = os.environ.get("MJQD_REPO", "/tmp/mjw_rodperf")
ROD_SCENES = os.environ.get("ROD_SCENES", "/tmp/mjw_rod/_probe/rod_scenes")
scene_name = sys.argv[1] if len(sys.argv) > 1 else "rod"
nworld = int(sys.argv[2]) if len(sys.argv) > 2 else 1

sys.path.insert(0, ROD_SCENES)
sys.path.insert(0, MJQD_REPO)
import rod  # noqa: E402

scenes = dict(rod.SCENES)
scenes.setdefault(
    "box_contact_dense",
    __import__("pathlib").Path(
        "/tmp/mjw_rod/_probe/bench_rod_perf.py"
    ).read_text().split('BOX_CONTACT_DENSE_XML = """')[1].split('"""')[0],
)

import mujoco  # noqa: E402
import quadrants as qd  # noqa: E402

print(f"[probe] arch=cuda scene={scene_name} nworld={nworld}", flush=True)
qd.init(arch=qd.cuda)
print("[probe] init done", flush=True)

import mujoco_qd as mjw  # noqa: E402

mjm = mujoco.MjModel.from_xml_string(scenes[scene_name])
mjd = mujoco.MjData(mjm)
m = mjw.put_model(mjm)
d = mjw.put_data(mjm, mjd, nworld=nworld)
print(
    f"[probe] put done nv={mjm.nv} nflex={mjm.nflex} nflexelem={mjm.nflexelem}",
    flush=True,
)

for i in range(3):
    mjw.step(m, d)
    qd.sync()
    print(f"[probe] step {i + 1} ok", flush=True)
print("[probe] ALL OK", flush=True)
