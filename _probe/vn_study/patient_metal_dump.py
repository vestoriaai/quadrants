# V0 patient-core dump probe: humanoid metal mega=1 nw=1 T=1 reverse chain.
# Modeled on /tmp/mega_study/w_probe_dump.py; dumps IR stages to /tmp/vn_study/dump.
import os, sys, time, json, resource

os.environ["QD_DUMP_IR"] = "1"
os.environ["QD_COMPOS_MEGA"] = "1"
os.environ.setdefault("QD_WS_REUSE", "1")
MQD_ROOT = "/Users/mini0/Code/mujoqo"
sys.path.insert(0, MQD_ROOT)

import numpy as np
import quadrants as qd

t0 = time.time()
qd.init(arch=qd.metal, cfg_optimization=False, advanced_optimization=False, opt_level=0,
        ad_stack_experimental_enabled=True, ad_stack_size=128, num_compile_threads=1)
qd.cfg.debug_dump_path = "/tmp/vn_study/dump"
print(f"[dump-dir] {qd.cfg.debug_dump_path}", flush=True)

import mujoco_qd as mjw
from mujoco_qd import test_data

xml_src = open(f"{MQD_ROOT}/mujoco_qd/test_data/humanoid/humanoid.xml").read()
NW = 1
FLAGS = "contact | warmstart | sensor | limit"


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


with warp_util.ad_alloc():
    mjm, mjd, m, d = test_data.fixture(xml=xml_src, qvel_noise=0.01, ctrl_noise=0.1,
                                       overrides=[f"opt.disableflags = {FLAGS}",
                                                  "opt.iterations = 100"],
                                       nworld=NW)
nv, nu, nq = m.nv, m.nu, m.nq
print(f"[setup] nw={NW} nv={nv} nu={nu} fixture={time.time()-t0:.1f}s", flush=True)

tc = time.time()
mjw.step(m, d)
qd.sync()
print(f"[fwd-compile] {time.time()-tc:.1f}s rss={rss_gb():.2f}GB", flush=True)

L = qd.field(dtype=qd.f32, shape=(), needs_grad=True)
tgtd = qd.ndarray(dtype=qd.f32, shape=(NW, nv))
tgtd.from_numpy((d.qvel.to_numpy() + 0.05).astype(np.float32))

@qd.kernel
def loss_terminal(qvel: qd.types.ndarray(dtype=qd.f32, ndim=2), t: qd.types.ndarray(dtype=qd.f32, ndim=2),
                  L: qd.types.template()):
    for w in range(NW):
        for i in range(nv):
            diff = qvel[w, i] - t[w, i]
            L[None] += 0.5 * diff * diff

ta = time.time()
with qd.ad.Tape(loss=L):
    mjw.step(m, d)
    loss_terminal(d.qvel, tgtd, L)
qd.sync()
g = d.qvel.grad.to_numpy()
nz = int(np.count_nonzero(g))
print(f"[adj-compile+run] {time.time()-ta:.1f}s qvel.grad nz={nz}/{g.size} rss={rss_gb():.2f}GB", flush=True)
print("grad sha256:", __import__("hashlib").sha256(g.tobytes()).hexdigest(), flush=True)
result = {"phase": "dump", "mega": 1, "nw": NW, "nv": nv, "nu": nu,
          "rss_gb": rss_gb(),
          "grad_sha": __import__("hashlib").sha256(g.tobytes()).hexdigest(),
          "mqd_sha": os.popen(f"git -C {MQD_ROOT} rev-parse --short HEAD").read().strip()}
print("RESULT: " + json.dumps(result), flush=True)
