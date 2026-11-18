import os, sys, time
sys.path.insert(0, "/Users/mini0/Code/mujoqo")
os.environ["QD_WS_REUSE"] = "1"
import quadrants as qd
qd.init(arch=qd.metal, cfg_optimization=False, advanced_optimization=False, opt_level=0, num_compile_threads=1)

@qd.kernel
def busy(x: qd.types.ndarray(dtype=qd.f32, ndim=1)):
  for i in range(2000):
    x[0] = x[0] + 1.0 * i

x = qd.ndarray(dtype=qd.f32, shape=(64,))
busy(x); qd.sync()
t0 = time.perf_counter()
for _ in range(600):
  busy(x)
qd.sync()
dt = (time.perf_counter() - t0) / 600 * 1e3
print(f"PERLAUNCH_US: {dt*1000:.1f}")
