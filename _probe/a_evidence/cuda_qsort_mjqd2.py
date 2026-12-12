#!/usr/bin/env python
"""直接调用 mujoqo collision_flex._qsort_segmented_cuda(原版 kernel 族)在 CUDA 上
验证 rod 形状 (nworld, nelem) 的排序正确性 — 排除镜像转录失真."""
import os
import sys
import numpy as np
import quadrants as qd

sys.path.insert(0, os.environ.get("MJQD_REPO", "/tmp/mjqd_cudafix"))
from mujoco_qd._src.collision_flex import _qsort_segmented_cuda, _log256_depth  # noqa: E402
from quadrants.algorithms import sort_segmented_scratch_slots  # noqa: E402

qd.init(arch=qd.cuda)
nworld = int(sys.argv[1]) if len(sys.argv) > 1 else 1
nelem = int(sys.argv[2]) if len(sys.argv) > 2 else 11
iters = int(sys.argv[3]) if len(sys.argv) > 3 else 3
n = nworld * nelem
log_d = _log256_depth(n)
print(f"[mjqd] n={n} nseg={nworld} log_d={log_d}", flush=True)
rng = np.random.default_rng(3)
fails = 0
for it in range(iters):
    keys_np = rng.normal(size=(nworld, nelem)).astype(np.float32).reshape(-1)
    keys_np[0] = np.float32(-1e30)
    keys_np[-1] = np.float32(1e30)
    vals_np = np.arange(n, dtype=np.int32)
    seg_np = np.arange(nworld + 1, dtype=np.int32) * nelem
    fk = qd.ndarray(dtype=qd.f32, shape=(n,)); fk.from_numpy(keys_np)
    fkt = qd.ndarray(dtype=qd.f32, shape=(n,))
    fv = qd.ndarray(dtype=int, shape=(n,)); fv.from_numpy(vals_np)
    fvt = qd.ndarray(dtype=int, shape=(n,))
    sidx = qd.ndarray(dtype=int, shape=(nworld + 1,)); sidx.from_numpy(seg_np)
    tseg = qd.ndarray(dtype=int, shape=(n,))
    scr = qd.ndarray(dtype=qd.u32, shape=(sort_segmented_scratch_slots(n, log_d),))
    n0 = qd.ndarray(dtype=int, shape=()); n0.fill(n)
    nseg0 = qd.ndarray(dtype=int, shape=()); nseg0.fill(nworld)
    _qsort_segmented_cuda(qd.f32, True, 32, log_d)(fk, fkt, fv, fvt, sidx, tseg, scr, n0, nseg0)
    qd.sync()
    got = fk.to_numpy()
    want = keys_np.copy()
    for j in range(nworld):
        a, b = j * nelem, (j + 1) * nelem
        o = np.argsort(keys_np[a:b], kind="stable")
        want[a:b] = keys_np[a:b][o]
    ok = np.array_equal(got, want)
    print(f"[iter {it}] mjqd_cuda: {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        print(f"  got ={got}", flush=True)
        print(f"  want={want}", flush=True)
        fails += 1
print(f"[mjqd] DONE fails={fails}", flush=True)
raise SystemExit(fails)
