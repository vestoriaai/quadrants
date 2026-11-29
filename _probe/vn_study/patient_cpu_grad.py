# Gate-a baseline probe: mujoqo humanoid CPU arm reverse chain.
# Outputs deterministic gradient sha256s (qvel/ctrl) for A/B bitwise comparison
# across wheels. Usage: python patient_cpu_grad.py [--T 3] [--nworld 8]
import os, sys, time, json, resource, hashlib, argparse

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, default=3)
ap.add_argument("--nworld", type=int, default=8)
ap.add_argument("--xml", default="humanoid")
ap.add_argument("--stack", type=int, default=256)
args = ap.parse_args()

sys.path.insert(0, "/Users/mini0/Code/mujoqo")
os.environ.setdefault("QD_WS_REUSE", "1")

import numpy as np
import quadrants as qd

qd.init(arch=qd.cpu, cfg_optimization=False, advanced_optimization=False, opt_level=0,
        ad_stack_experimental_enabled=True, ad_stack_size=args.stack, num_compile_threads=1)

import mujoco_qd as mjw
from mujoco_qd import test_data
from mujoco_qd._src import warp_util

XML = {
    "humanoid": "/Users/mini0/Code/mujoqo/mujoco_qd/test_data/humanoid/humanoid.xml",
    "pendula": "/Users/mini0/Code/mujoqo/mujoco_qd/test_data/pendula.xml",
}[args.xml]
xml_src = open(XML).read()
FLAGS = "contact | warmstart | sensor | limit"
NW = args.nworld
T = args.T


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:24]


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


with warp_util.ad_alloc():
    mjm, mjd, m, d = test_data.fixture(xml=xml_src, qvel_noise=0.01, ctrl_noise=0.1,
                                       overrides=[f"opt.disableflags = {FLAGS}",
                                                  "opt.iterations = 100"], nworld=NW)
nv, nu = m.nv, m.nu
print(f"[setup] xml={args.xml} nw={NW} nv={nv} T={T}", flush=True)

L = qd.field(dtype=qd.f32, shape=(), needs_grad=True)
tgtd = qd.ndarray(dtype=qd.f32, shape=(NW, nv))
np.random.seed(0)
tgtd.from_numpy((d.qvel.to_numpy() + 0.05).astype(np.float32))


@qd.kernel
def loss_terminal(qvel: qd.types.ndarray(dtype=qd.f32, ndim=2), t: qd.types.ndarray(dtype=qd.f32, ndim=2),
                  L: qd.types.template()):
    for w in range(NW):
        for i in range(nv):
            diff = qvel[w, i] - t[w, i]
            L[None] += 0.5 * diff * diff


mjw.step(m, d)
qd.sync()
t0 = time.time()
L.fill(0.0)
with qd.ad.Tape(loss=L):
    for _ in range(T):
        mjw.step(m, d)
    loss_terminal(d.qvel, tgtd, L)
qd.sync()
g_qvel = d.qvel.grad.to_numpy()
g_ctrl = d.ctrl.grad.to_numpy()
res = {
    "xml": args.xml, "nw": NW, "T": T,
    "qvel_grad_sha": sha(g_qvel),
    "qvel_grad_norm": float(np.linalg.norm(g_qvel)),
    "ctrl_grad_sha": sha(g_ctrl),
    "rss_gb": rss_gb(),
    "adj_s": round(time.time() - t0, 1),
}
print("RESULT: " + json.dumps(res), flush=True)
