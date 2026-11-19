# V0 minimal probe: a tiny vec3 (TensorType(3)) kernel with elementwise arith
# + AD reverse. Dumps IR stages (a3 pre-autodiff / a4 after-autodiff) so we can
# see the exact vector-vs-scalar shape of make_adjoint output on a minimal body.
import os, sys
os.environ["QD_DUMP_IR"] = "1"
sys.path.insert(0, "/Users/mini0/Code/mujoqo")
os.environ.setdefault("QD_WS_REUSE", "1")
import numpy as np
import quadrants as qd

qd.init(arch=qd.cpu, cfg_optimization=False, advanced_optimization=False, opt_level=0,
        ad_stack_experimental_enabled=True, ad_stack_size=64, num_compile_threads=1)
qd.cfg.debug_dump_path = "/tmp/vn_study/dump"
print("[dump-dir]", qd.cfg.debug_dump_path, flush=True)

n = 4
x_in = qd.ndarray(dtype=qd.f32, shape=(n, 3), needs_grad=True)
y_out = qd.ndarray(dtype=qd.f32, shape=(n, 3), needs_grad=True)
x_in.from_numpy(np.random.RandomState(0).rand(n, 3).astype(np.float32) + 0.5)

w = 2.0

@qd.kernel
def vec3_chain(x: qd.types.ndarray(dtype=qd.f32, ndim=2), y: qd.types.ndarray(dtype=qd.f32, ndim=2)):
    for i in range(n):
        a = qd.math.vec3(x[i, 0], x[i, 1], x[i, 2])
        b = a * w + 1.0
        c = qd.max(b, 1.0)
        for j in range(3):
            y[i, j] = c[j] * b[j] + a[j]

L = qd.ndarray(dtype=qd.f32, shape=(1,), needs_grad=True)

@qd.kernel
def reduce(y: qd.types.ndarray(dtype=qd.f32, ndim=2), l: qd.types.ndarray(dtype=qd.f32, ndim=1)):
    for i in range(n):
        for j in range(3):
            l[0] += y[i, j] * y[i, j]

y_out.fill(0.0)
vec3_chain(x_in, y_out)
qd.sync()
print("fwd y:", y_out.to_numpy().tolist(), flush=True)

L.fill(0.0)
with qd.ad.Tape(loss=L):
    y_out.fill(0.0)
    vec3_chain(x_in, y_out)
    reduce(y_out, L)
qd.sync()
g = x_in.grad.to_numpy()
print("grad:", g.tolist(), flush=True)
print("grad sha256:", __import__("hashlib").sha256(g.tobytes()).hexdigest(), flush=True)
print("VEC3_PROBE_DONE", flush=True)
