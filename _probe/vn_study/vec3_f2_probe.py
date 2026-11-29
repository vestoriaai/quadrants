# F2 probe: exempt-class extension check — unary neg/floor/ceil/round on
# Tensor[3] f32 chains under AD. Grad sha256 A/B env-on vs env-off (cache
# cleared by the caller).
import os, sys
os.environ["QD_DUMP_IR"] = "1"
sys.path.insert(0, "/Users/mini0/Code/mujoqo")
os.environ.setdefault("QD_WS_REUSE", "1")
import numpy as np
import quadrants as qd

qd.init(arch=qd.cpu, cfg_optimization=False, advanced_optimization=False, opt_level=0,
        ad_stack_experimental_enabled=True, ad_stack_size=64, num_compile_threads=1)
qd.cfg.debug_dump_path = "/tmp/vn_study/dump"

n = 4
x_in = qd.ndarray(dtype=qd.f32, shape=(n, 3), needs_grad=True)
y_out = qd.ndarray(dtype=qd.f32, shape=(n, 3), needs_grad=True)
x_in.from_numpy(np.random.RandomState(3).rand(n, 3).astype(np.float32) + 0.25)

@qd.kernel
def vec3_unary(x: qd.types.ndarray(dtype=qd.f32, ndim=2), y: qd.types.ndarray(dtype=qd.f32, ndim=2)):
    for i in range(n):
        a = qd.math.vec3(x[i, 0], x[i, 1], x[i, 2])
        b = a * 2.0 + 0.5
        c = -b + qd.floor(b * 1.3)          # neg + floor (exempt unary, F2)
        d = qd.ceil(c * 0.7 - 0.3) + qd.round(c * 0.9)  # ceil + round
        for j in range(3):
            # a/b terms keep live linear gradient paths; the step functions
            # contribute correct values with zero local derivative.
            y[i, j] = a[j] * 3.0 + b[j] * 0.5 + c[j] + d[j]

L = qd.ndarray(dtype=qd.f32, shape=(1,), needs_grad=True)

@qd.kernel
def reduce(y: qd.types.ndarray(dtype=qd.f32, ndim=2), l: qd.types.ndarray(dtype=qd.f32, ndim=1)):
    for i in range(n):
        for j in range(3):
            l[0] += y[i, j] * y[i, j]

y_out.fill(0.0)
vec3_unary(x_in, y_out)
qd.sync()

L.fill(0.0)
with qd.ad.Tape(loss=L):
    y_out.fill(0.0)
    vec3_unary(x_in, y_out)
    reduce(y_out, L)
qd.sync()
g = x_in.grad.to_numpy()
print("grad:", g.tolist(), flush=True)
print("grad sha256:", __import__("hashlib").sha256(g.tobytes()).hexdigest(), flush=True)
print("F2_PROBE_DONE", flush=True)
