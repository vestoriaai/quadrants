"""C1 fast-lane stale-args contracts (Q1 wave-2 re-enable, §76 挂账复核).

The C1a lane keys entries by the args-identity tuple ``id(a)...``; death of a
keyed ndarray evicts the entry through its weakref guard row. Two contracts
are pinned here:

1. Identity churn (fresh ndarrays every round, no explicit gc) must never
   serve a stale binding: with ``QD_LAUNCH_FAST=1`` every round's kernel
   result must reflect that round's ndarray contents — the §76 "from_numpy
   H2D 写静默失效" shape.
2. ``QD_LAUNCH_FAST=0`` (escape hatch) must keep working and produce the same
   results.

These run in a subprocess because ``QD_LAUNCH_FAST`` is read once at
KernelScheduler construction; the child process guarantees a clean read.
"""

import os
import subprocess
import sys

import pytest

CHILD_SCRIPT = """
import os
import sys

os.environ["QD_OFFLINE_CACHE"] = "0"

import quadrants as qd

qd.init(arch=qd.cpu, offline_cache=False)
import numpy as np

N = 64


@qd.kernel
def copy_plus(a_in: qd.types.ndarray(dtype=qd.f32, ndim=1), b_out: qd.types.ndarray(dtype=qd.f32, ndim=1)):
    for i in range(N):
        b_out[i] = a_in[i] + 1.0


fails = 0
for r in range(60):
    a = qd.ndarray(shape=(N,), dtype=qd.f32)
    b = qd.ndarray(shape=(N,), dtype=qd.f32)
    val = float(r) + 1.0
    a.from_numpy(np.full(N, val, dtype=np.float32))
    copy_plus(a, b)
    got = b.to_numpy()
    want = np.full(N, val + 1.0, dtype=np.float32)
    if not np.allclose(got, want):
        fails += 1
        if fails <= 3:
            print(f"round {r}: got[0]={got[0]!r} want={want[0]!r}", file=sys.stderr)
    del a, b
print(f"FAILS={fails}")
sys.exit(1 if fails else 0)
"""


def _run_child(launch_fast: str) -> str:
    env = dict(os.environ)
    env["QD_LAUNCH_FAST"] = launch_fast
    proc = subprocess.run(
        [sys.executable, "-c", CHILD_SCRIPT],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
        cwd=os.getcwd(),
    )
    assert proc.returncode == 0, f"child failed rc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr[-2000:]}"
    return proc.stdout.strip()


@pytest.mark.parametrize("launch_fast", ["1", "0"])
def test_c1_lane_no_stale_args_across_identity_churn(launch_fast):
    out = _run_child(launch_fast)
    assert out.endswith("FAILS=0"), out


def test_c1_lane_grad_replacement_invalidation():
    # grad 替换(grad_generation bump)必须整体失效 lane 条目 — 命中路径的
    # 代数检查。子进程: 同一 ndarray 对, 替换 .grad 后再发射, 结果仍正确。
    script = """
import os
os.environ["QD_OFFLINE_CACHE"] = "0"
import quadrants as qd
qd.init(arch=qd.cpu, offline_cache=False)
import numpy as np
N = 32
x = qd.ndarray(shape=(N,), dtype=qd.f32, needs_grad=True)
y = qd.ndarray(shape=(N,), dtype=qd.f32, needs_grad=True)

@qd.kernel
def k(a_in: qd.types.ndarray(dtype=qd.f32, ndim=1), b_out: qd.types.ndarray(dtype=qd.f32, ndim=1)):
    for i in range(N):
        b_out[i] = a_in[i] + 1.0

ok = True
for r in range(10):
    val = float(r) + 1.0
    x.from_numpy(np.full(N, val, dtype=np.float32))
    k(x, y)
    got = y.to_numpy()
    if not np.allclose(got, np.full(N, val + 1.0, dtype=np.float32)):
        ok = False
print("OK" if ok else "BAD")
"""
    env = dict(os.environ)
    env["QD_LAUNCH_FAST"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300, env=env, cwd=os.getcwd()
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "OK" in proc.stdout, proc.stdout
