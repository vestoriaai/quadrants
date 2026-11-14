"""CPU-4 最小复现: 线程池发射固定开销 + CPU 小/中 kernel 实际单线程问题.

复现(修复前, 2026-11-12 前的部署):
  1. 池 run() 无论 desired 都 notify_all 唤醒全部 worker, undesired worker 也要
     抢 mutex 做谓词检查(~27us/个), master 在 cv 上等待;
  2. transform 的 minimal_block_range=512(上游遗产)让 total_range < NT×512 的
     kernel 只切出 ceil(total/512) 个非空任务 — 368 批 Cholesky 在 20 线程下
     只有 1 个非空任务, 实际单线程(0.5ms 与线程数无关);
  3. 已提交未部署的 CPU-3 自旋改造(1967dc5b8)另有握手缺陷 — master 谓词读
     mutex 保护的 started/running_threads, 自旋 worker 只写原子量且不持锁
     notify(丢失唤醒), 且 started latch 不复位(连续发射可提前放行 = 正确性 bug)。

断言(修复后必须全过, NT 由 QD_CPU_THREADS 注入):
  1. 握手压力: cfg=NT 下 2000 次连续小发射逐代校验(提前放行/丢失唤醒 = 结果
     缺失或错代);
  2. 数值: 并行 chol 与串行参考逐位一致(单次发射, kernel 非幂等 — 必须先比后跑 perf);
  3. perf: NT=1 时 kmin < 0.75ms(串行本体 ~0.48ms 的 sanity 上界);
     NT>=4 时 kmin < 0.30ms(修复前 ~0.5ms 与线程数无关 = 单任务串行)。
"""
import os
import time

import numpy as np

import quadrants as qd

NT = int(os.environ.get("QD_CPU_THREADS", "20"))
qd.init(arch="cpu", cpu_max_num_threads=NT)
from quadrants.lang import impl  # noqa: E402

cfg = impl.get_runtime().prog.config()
assert cfg.cpu_max_num_threads == NT, f"readback {cfg.cpu_max_num_threads} != {NT}"

N, B = 35, 368
a = qd.field(dtype=qd.f32, shape=(B, N, N))
tiny_out = qd.field(dtype=qd.i32, shape=(8,))


@qd.kernel
def chol(x: qd.template()):
    for b in range(B):
        for j in range(N):
            for k in range(j):
                s = 0.0
                for p in range(k):
                    s += x[b, j, p] * x[b, k, p]
                x[b, j, j] = x[b, j, j] - s
            x[b, j, j] = max(x[b, j, j], 1e-6)


@qd.kernel
def tiny(out: qd.template()):
    for i in range(8):
        out[i] = out[i] + 1


an = np.ones((B, N, N), dtype=np.float32) * 1.01
ii = np.arange(N)
an[:, ii, ii] += 35.0

# --- 断言 2(先于 perf 循环 — chol 非幂等, 就地多次发射会改值): 并行 vs 串行逐位一致 ---
a.from_numpy(an)
chol(a)
Bs = 4
ref = qd.field(dtype=qd.f32, shape=(Bs, N, N))


@qd.kernel
def chol_ref(x: qd.template()):
    for b in range(Bs):
        for j in range(N):
            for k in range(j):
                s = 0.0
                for p in range(k):
                    s += x[b, j, p] * x[b, k, p]
                x[b, j, j] = x[b, j, j] - s
            x[b, j, j] = max(x[b, j, j], 1e-6)


ref.from_numpy(an[:Bs])
chol_ref(ref)
A, R = a.to_numpy()[:Bs], ref.to_numpy()
assert np.isfinite(A).all(), "NaN/Inf in parallel result"
assert (A == R).all(), f"parallel != serial (max abs diff {np.abs(A - R).max():.3e})"
print(f"numeric parity ok (cfg={NT})")

# --- 断言 1: 握手压力 — 连续小发射, 池路径, 每代校验 ---
tiny_out.from_numpy(np.zeros(8, dtype=np.int32))
for gen in range(2000):
    tiny(tiny_out)
    got = tiny_out.to_numpy()
    expect = np.full(8, gen + 1, dtype=np.int32)
    if not (got == expect).all():
        raise AssertionError(f"HANDSHAKE-FAIL at gen {gen}: got {got} expect {expect}")
print(f"handshake 2000 launches ok (cfg={NT})")

# --- 断言 3: perf — 恢复输入后计时(chol 非幂等, 但对时间无影响) ---
a.from_numpy(an)
for _ in range(3):
    chol(a)
ts = []
for _ in range(9):
    t0 = time.perf_counter()
    chol(a)
    ts.append((time.perf_counter() - t0) * 1e3)
kmin = min(ts)
print(f"cfg_threads={NT} kernel_min={kmin:.3f}ms (median {sorted(ts)[len(ts)//2]:.3f}ms)")

if NT == 1:
    # 串行本体 ~0.48ms; sanity 上界
    assert kmin < 0.75, f"SERIAL-SANITY-FAIL: {kmin:.3f}ms"
else:
    # 修复前: ~0.5ms 与 NT 无关(单任务串行); 修复后 NT>=4 应 <0.30ms
    assert kmin < 0.30, f"PERF-FAIL: NT={NT} kernel_min={kmin:.3f}ms >= 0.30ms (并行未生效?)"
print("CPU-4 PROBE PASS")
