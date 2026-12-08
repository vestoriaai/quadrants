"""k_e_multigraph.py — T-instance 捕获协议引擎基础认证(§83.2 前置, 引擎原生版).

认证目标(桥 T-instance 协议的引擎侧前提, 引擎原生 step_capture 机制):
  1. 同一 kernel 柄在两个连续 step_capture 窗以不同参数发射(= seg 表跨窗
     指针漂移同型) → 每窗影子门/F4 把该窗参数冻结进该窗自己的图。
  2. 两图 exec 共存; 交错 replay 各自输出窗私有、逐位稳定。
  3. 影子门不把窗 2 误路由到 fast-reuse(窗 2 参数 ≠ 窗 1 影子 → F4/重 staging)。
判定: 全部断言过 = 引擎基础就绪, T-instance 协议(桥侧)可落地。
"""
import os

os.environ.update(QD_ARCH="cuda", QD_WS_REUSE="1", QD_PIPELINE_CACHE="1",
                  QD_PLAN_AD="0", QD_STEP_GRAPH="0",
                  QD_BPTT_ROLLIFT="0", QD_LAUNCHER_PERSISTENT_SCRATCH="1")
import numpy as np
import quadrants as qd
qd.init(arch=qd.cuda, opt_level=0, cfg_optimization=False,
        advanced_optimization=False, ad_stack_experimental_enabled=True,
        ad_stack_size=256, num_compile_threads=1)
from quadrants.lang import impl

prog = impl.get_runtime().prog


@qd.kernel
def k_e_fill(x: qd.types.ndarray(dtype=qd.f32, ndim=1), v: qd.f32):
    for i in range(8):
        x[i] = v


a1 = qd.ndarray(dtype=qd.f32, shape=(8,))
a2 = qd.ndarray(dtype=qd.f32, shape=(8,))
b1 = qd.ndarray(dtype=qd.f32, shape=(8,))
b2 = qd.ndarray(dtype=qd.f32, shape=(8,))
for arr in (a1, a2, b1, b2):
    arr.from_numpy(np.zeros(8, dtype=np.float32))
qd.sync()

# 预热(冷 JIT 排除)
k_e_fill(a1, 1.0)
qd.sync()
for arr in (a1, a2, b1, b2):
    arr.from_numpy(np.zeros(8, dtype=np.float32))
qd.sync()

# 窗 1: 同柄两次发射(不同数组/值 = 跨窗指针漂移同型)
assert prog.step_capture_begin(), "win1 begin failed"
k_e_fill(a1, 11.0)
k_e_fill(a2, 22.0)
h1 = prog.step_capture_end()
assert h1 >= 0, f"win1 poisoned: {h1}"

# 窗 2: 同柄再两次发射(不同数组/值)
assert prog.step_capture_begin(), "win2 begin failed"
k_e_fill(b1, 33.0)
k_e_fill(b2, 44.0)
h2 = prog.step_capture_end()
assert h2 >= 0, f"win2 poisoned: {h2}"
qd.sync()
print(f"[pass] both windows captured: h1={h1} h2={h2}", flush=True)

# 捕获期不执行: 全零
for name, arr in (("a1", a1), ("a2", a2), ("b1", b1), ("b2", b2)):
    got = arr.to_numpy().copy()
    assert np.allclose(got, 0.0), f"post-capture {name} not zero: {got}"
print("[pass] post-capture all zero (exactly-once preserved)", flush=True)

# 交错 replay: 2,1,2,1
prog.step_graph_launch(h2)
prog.step_graph_launch(h1)
prog.step_graph_launch(h2)
prog.step_graph_launch(h1)
qd.sync()
r1, r2 = a1.to_numpy().copy(), a2.to_numpy().copy()
r3, r4 = b1.to_numpy().copy(), b2.to_numpy().copy()
print(f"[result] a1={r1[:3]} a2={r2[:3]} b1={r3[:3]} b2={r4[:3]}", flush=True)
assert np.allclose(r1, 11.0) and np.allclose(r2, 22.0), f"window1 corrupted: {r1} {r2}"
assert np.allclose(r3, 33.0) and np.allclose(r4, 44.0), f"window2 corrupted: {r3} {r4}"

# 再一轮乱序 + 稳定性
prog.step_graph_launch(h1)
prog.step_graph_launch(h2)
qd.sync()
assert np.allclose(a1.to_numpy(), 11.0) and np.allclose(a2.to_numpy(), 22.0)
assert np.allclose(b1.to_numpy(), 33.0) and np.allclose(b2.to_numpy(), 44.0)
print("[pass] interleaved replays window-private and bitwise stable", flush=True)
print("MULTI-WINDOW-GRAPH PASS")
