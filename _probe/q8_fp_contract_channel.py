"""Q8: per-kernel fp_contract CPU 通道微验证 — 单进程双核对照.

s = a*b + c, a=1+2^-23, b=0.75, c=-(0.75+2^-23):
  fma(收缩):  2^-25 ≈ 2.98e-08
  两舍入:     0.0
"""
import numpy as np
import quadrants as qd
qd.init(arch=qd.cpu)

@qd.kernel
def k_default(a: qd.types.ndarray(dtype=float, ndim=1), out: qd.types.ndarray(dtype=float, ndim=1)):
    for i in range(1):
        out[i] = a[0] * a[1] + a[2]

@qd.kernel(fp_contract=False)
def k_strict(a: qd.types.ndarray(dtype=float, ndim=1), out: qd.types.ndarray(dtype=float, ndim=1)):
    for i in range(1):
        out[i] = a[0] * a[1] + a[2]

@qd.kernel(fp_contract=True)
def k_forced(a: qd.types.ndarray(dtype=float, ndim=1), out: qd.types.ndarray(dtype=float, ndim=1)):
    for i in range(1):
        out[i] = a[0] * a[1] + a[2]

a = qd.ndarray(dtype=qd.f32, shape=(3,))
a.from_numpy(np.array([np.float32(1.0) + np.float32(2.0)**-23, np.float32(0.75), -(np.float32(0.75) + np.float32(2.0)**-23)], dtype=np.float32))
import os
print("env QD_CPU_FMA_CONTRACT =", os.environ.get("QD_CPU_FMA_CONTRACT", "<unset=1>"))

o1 = qd.ndarray(dtype=qd.f32, shape=(1,)); k_default(a, o1); qd.sync()
o2 = qd.ndarray(dtype=qd.f32, shape=(1,)); k_strict(a, o2); qd.sync()
o3 = qd.ndarray(dtype=qd.f32, shape=(1,)); k_forced(a, o3); qd.sync()
r1, r2, r3 = float(o1.to_numpy()[0]), float(o2.to_numpy()[0]), float(o3.to_numpy()[0])
print(f"default      : {r1!r}  ({'fma' if r1 != 0.0 else 'strict'})")
print(f"fp_contract=F: {r2!r}  ({'fma' if r2 != 0.0 else 'strict'})")
print(f"fp_contract=T: {r3!r}  ({'fma' if r3 != 0.0 else 'strict'})")
env_off = os.environ.get("QD_CPU_FMA_CONTRACT", "") == "0"
assert r2 == 0.0, "fp_contract=False must produce the strict two-rounding form"
assert r3 != 0.0, "fp_contract=True must contract even under env off"
if not env_off:
    assert r1 != 0.0, "default must contract (env default on)"
else:
    assert r1 == 0.0, "env=0 (session TM Strict) must give global strict"
print("CHANNEL OK")
