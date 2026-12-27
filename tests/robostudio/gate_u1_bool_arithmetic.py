"""Gate 23 (u1 bool arithmetic lowering): the branch-free mask idiom.

Background: taichi cmp results are u1 (bool); the branch-free mask idiom
`mask = (x > a) * (y >= b)` (robostudio qd_kernels_nj.py ik trust-region
acceptance) lowered to `OpIMul %bool` — structurally invalid SPIR-V
(OpIMul requires an integer/float result type). The opt pipeline runs
spvtools with the validator disabled, so the invalid module reached
SimplificationPass folding and segfaulted (folding_rules ElementWidth on
the Bool type: release build elides the assert, AsInteger()->width()
reads address 0x24). Fix: SpirvOperations::mul lowers u1 to OpLogicalAnd
({0,1} booleans: product == conjunction); u1 add/sub/div/mod now fail
loudly at codegen (QD_ERROR) instead of shipping an invalid module.

One qd.init per process is the S-guard contract: run with --arch, one
process per arch (the union runner does this).

Gates (cpu+metal):
  G1  mask mul: (a > 0.5) * (b >= 0.25) equals the numpy AND reference.
  G2  ik acceptance chain: acc = trf * ((pred>0)*(rho>=rho_min)) +
      (1-trf)*(cost<cost_bar) equals the numpy twin for trf in {0.0, 1.0}.
  G3  chained masks compose: three-way mask product == all-three AND.
  G4  u1 add is rejected loudly at codegen (named error, no launch).
"""
import argparse

import numpy as np

import quadrants as qd

parser = argparse.ArgumentParser()
parser.add_argument("--arch", default="metal", choices=["metal", "cpu"])
args = parser.parse_args()

qd.init(arch=getattr(qd, args.arch))
ARCH = args.arch

failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        failures.append(name)


@qd.kernel
def mask_mul(x: qd.types.ndarray(ndim=2, dtype=qd.f32),
             out: qd.types.ndarray(ndim=2, dtype=qd.f32),
             trf: float, n: int):
    for i in range(n):
        pred = x[i, 0] - 0.5
        rho = x[i, 1] - 0.25
        cost = x[i, 2]
        acc_tr = (pred > 0.0) * (rho >= 0.0)
        acc_sd = cost < 0.75
        acc = trf * acc_tr + (1.0 - trf) * acc_sd
        out[i, 0] = acc


@qd.kernel
def mask_chain(x: qd.types.ndarray(ndim=2, dtype=qd.f32),
               out: qd.types.ndarray(ndim=2, dtype=qd.f32),
               n: int):
    for i in range(n):
        m = (x[i, 0] > 0.5) * (x[i, 1] >= 0.25) * (x[i, 2] < 0.75)
        out[i, 0] = m * 1.0


@qd.kernel
def u1_add(x: qd.types.ndarray(ndim=2, dtype=qd.f32),
           out: qd.types.ndarray(ndim=2, dtype=qd.f32),
           n: int):
    for i in range(n):
        c1 = x[i, 0] > 0.5
        c2 = x[i, 1] >= 0.25
        out[i, 0] = (c1 + c2) * 1.0


def numpy_acc(x, trf):
    pred = x[:, 0] - 0.5
    rho = x[:, 1] - 0.25
    acc_tr = (pred > 0.0) * (rho >= 0.0)
    acc_sd = (x[:, 2] < 0.75) * 1.0
    return trf * acc_tr + (1.0 - trf) * acc_sd


rng = np.random.default_rng(0)
x = rng.uniform(0.0, 1.0, (64, 3)).astype(np.float32)
n = 64

out = np.zeros((n, 1), np.float32)
mask_mul(x, out, 1.0, n)
ref = numpy_acc(x, 1.0)
check("G1 mask mul (trf=1)", np.allclose(out[:, 0], ref, atol=1e-6),
      f"max|d|={np.abs(out[:, 0] - ref).max():.2e}")

mask_mul(x, out, 0.0, n)
ref0 = numpy_acc(x, 0.0)
check("G2 acceptance chain (trf=0)", np.allclose(out[:, 0], ref0, atol=1e-6),
      f"max|d|={np.abs(out[:, 0] - ref0).max():.2e}")

out2 = np.zeros((n, 1), np.float32)
mask_chain(x, out2, n)
refc = ((x[:, 0] > 0.5) & (x[:, 1] >= 0.25) & (x[:, 2] < 0.75)).astype(np.float32)
check("G3 chained masks", np.array_equal(out2[:, 0], refc))

if ARCH == "metal":
    try:
        u1_add(x, out2, n)
        check("G4 u1 add loud rejection", False, "kernel compiled without error")
    except Exception as e:  # noqa: BLE001 - the loud named codegen error
        msg = str(e)
        check("G4 u1 add loud rejection", "u1 arithmetic" in msg,
              f"raised: {type(e).__name__}: {msg[:80]}")
else:
    print("[SKIP] G4 u1 add loud rejection  (cpu lowers via LLVM i1, not the SPIR-V path)")

verdict = "PASS" if not failures else "FAIL"
print(f"U1 GATE [{ARCH}]: {verdict}")
raise SystemExit(0 if not failures else 1)
