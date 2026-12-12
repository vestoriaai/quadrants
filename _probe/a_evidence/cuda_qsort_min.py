#!/usr/bin/env python
"""§165d quadrants 层 sort_segmented CUDA 崩溃最小复现.

镜像 mujoco_qd collision_flex._run_flex_sap_sort 的拆分相位序列(调 quadrants 库
同一组 @qd.func), rod 形状 n=nworld*nelem / nseg=nworld。两臂:
  split   = 每相一 kernel(mujoqo CUDA 工作路径, bench 实崩点 scatter_key)
  composed= 库 sort_segmented 单 kernel(mujoqo §160 记载 CUDA 崩)
用法:
  python cuda_qsort_min.py [arch=cuda] [nworld] [nelem] [iters] [dump]
env QD_QSORT_ARM=split|composed|both
"""
import os
import sys

import numpy as np
import quadrants as qd
from quadrants.algorithms._radix_sort import (  # noqa: F401
    RADIX_BITS,
    RADIX_DIGITS,
    _key_width_bits,
    _radix_twiddle,
    sort_scratch_slots,
)
from quadrants.algorithms._reduce import BLOCK_DIM
from quadrants.algorithms._scan import _emit_exclusive_scan_add
from quadrants.algorithms._segmented import (
    _seg_hist,
    _seg_mark_starts,
    _seg_rank_fixup,
    _seg_scatter,
    _seg_zero_flags,
    sort_segmented,
    sort_segmented_scratch_slots,
)
from quadrants.algorithms._select import _emit_select_scan

arch = sys.argv[1] if len(sys.argv) > 1 else "cuda"
nworld = int(sys.argv[2]) if len(sys.argv) > 2 else 1
nelem = int(sys.argv[3]) if len(sys.argv) > 3 else 11
iters = int(sys.argv[4]) if len(sys.argv) > 4 else 3
dump = len(sys.argv) > 5

if arch == "cuda":
    qd.init(arch=qd.cuda)
else:
    qd.init(arch=qd.cpu)

key_dtype = qd.f32
key_width = _key_width_bits(key_dtype)
needs_twiddle = True  # f32
num_key_passes = 32 // RADIX_BITS
n = nworld * nelem
nseg = nworld
log_d = 1
while 256**log_d < n:
    log_d += 1
total_passes = num_key_passes + log_d
print(
    f"[repro] arch={arch} n={n} nseg={nseg} log_d={log_d} "
    f"key_passes={num_key_passes} total_passes={total_passes}",
    flush=True,
)

# ---- split-path kernel family (mujoqo collision_flex 同款, 调同一批库 func) ----


@qd.kernel
def k_twiddle_in(keys: qd.types.ndarray(dtype=key_dtype, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0)):
    _radix_twiddle(keys, n_in[()], key_dtype, key_width, True)


@qd.kernel
def k_zero_flags(tmp_seg: qd.types.ndarray(dtype=int, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0)):
    _seg_zero_flags(tmp_seg, n_in[()])


@qd.kernel
def k_mark_starts(seg_ids: qd.types.ndarray(dtype=int, ndim=1), tmp_seg: qd.types.ndarray(dtype=int, ndim=1),
                  n_in: qd.types.ndarray(dtype=int, ndim=0), nseg_in: qd.types.ndarray(dtype=int, ndim=0)):
    _seg_mark_starts(seg_ids, tmp_seg, nseg_in[()], n_in[()])


@qd.kernel
def k_select_scan(tmp_seg: qd.types.ndarray(dtype=int, ndim=1), scratch: qd.types.ndarray(dtype=qd.u32, ndim=1),
                  n_in: qd.types.ndarray(dtype=int, ndim=0)):
    _emit_select_scan(tmp_seg, scratch, n_in[()], log_d)


@qd.kernel
def k_rank_fixup(scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), tmp_seg: qd.types.ndarray(dtype=int, ndim=1),
                 n_in: qd.types.ndarray(dtype=int, ndim=0)):
    _seg_rank_fixup(scratch, tmp_seg, n_in[()])


@qd.kernel
def k_hist_key(keys: qd.types.ndarray(dtype=key_dtype, ndim=1), scratch: qd.types.ndarray(dtype=qd.u32, ndim=1),
               n_in: qd.types.ndarray(dtype=int, ndim=0), bit_start: int):
    count = n_in[()]
    num_blocks = (count + (256 - 1)) // 256
    _seg_hist(keys, scratch, count, num_blocks, count, bit_start, 1, key_width)


@qd.kernel
def k_hist_tmpkeys(tmp_keys: qd.types.ndarray(dtype=key_dtype, ndim=1), scratch: qd.types.ndarray(dtype=qd.u32, ndim=1),
                   n_in: qd.types.ndarray(dtype=int, ndim=0), bit_start: int):
    count = n_in[()]
    num_blocks = (count + (256 - 1)) // 256
    _seg_hist(tmp_keys, scratch, count, num_blocks, count, bit_start, 1, key_width)


@qd.kernel
def k_hist_rank_a(rank_a: qd.types.ndarray(dtype=qd.u32, ndim=1), scratch: qd.types.ndarray(dtype=qd.u32, ndim=1),
                  n_in: qd.types.ndarray(dtype=int, ndim=0), bit_start: int):
    count = n_in[()]
    num_blocks = (count + (256 - 1)) // 256
    _seg_hist(rank_a, scratch, count, num_blocks, count, bit_start, 0, key_width)


@qd.kernel
def k_hist_rank_b(rank_b: qd.types.ndarray(dtype=int, ndim=1), scratch: qd.types.ndarray(dtype=qd.u32, ndim=1),
                  n_in: qd.types.ndarray(dtype=int, ndim=0), bit_start: int):
    count = n_in[()]
    num_blocks = (count + (256 - 1)) // 256
    _seg_hist(rank_b, scratch, count, num_blocks, count, bit_start, 0, key_width)


@qd.kernel
def k_scan(keys: qd.types.ndarray(dtype=key_dtype, ndim=1), scratch: qd.types.ndarray(dtype=qd.u32, ndim=1),
           n_in: qd.types.ndarray(dtype=int, ndim=0)):
    count = n_in[()]
    num_blocks = (count + (256 - 1)) // 256
    _emit_exclusive_scan_add(scratch, count, num_blocks * RADIX_DIGITS, log_d - 1)


@qd.kernel
def k_scatter_key(keys: qd.types.ndarray(dtype=key_dtype, ndim=1), tmp_keys: qd.types.ndarray(dtype=key_dtype, ndim=1),
                  values: qd.types.ndarray(dtype=int, ndim=1), tmp_values: qd.types.ndarray(dtype=int, ndim=1),
                  rank_a: qd.types.ndarray(dtype=qd.u32, ndim=1), rank_b: qd.types.ndarray(dtype=int, ndim=1),
                  scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0),
                  bit_start: int, parity: int):
    count = n_in[()]
    num_blocks = (count + (256 - 1)) // 256
    if parity == 0:
        _seg_scatter(keys, tmp_keys, values, tmp_values, rank_a, rank_b, scratch, count, num_blocks, count,
                     bit_start, key_dtype, True, key_width, 1)
    else:
        _seg_scatter(tmp_keys, keys, tmp_values, values, rank_b, rank_a, scratch, count, num_blocks, count,
                     bit_start, key_dtype, True, key_width, 1)


@qd.kernel
def k_scatter_rank(keys: qd.types.ndarray(dtype=key_dtype, ndim=1), tmp_keys: qd.types.ndarray(dtype=key_dtype, ndim=1),
                   values: qd.types.ndarray(dtype=int, ndim=1), tmp_values: qd.types.ndarray(dtype=int, ndim=1),
                   rank_a: qd.types.ndarray(dtype=qd.u32, ndim=1), rank_b: qd.types.ndarray(dtype=int, ndim=1),
                   scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0),
                   bit_start: int, parity: int):
    count = n_in[()]
    num_blocks = (count + (256 - 1)) // 256
    if parity == 0:
        _seg_scatter(keys, tmp_keys, values, tmp_values, rank_a, rank_b, scratch, count, num_blocks, count,
                     bit_start, key_dtype, True, key_width, 0)
    else:
        _seg_scatter(tmp_keys, keys, tmp_values, values, rank_b, rank_a, scratch, count, num_blocks, count,
                     bit_start, key_dtype, True, key_width, 0)


@qd.kernel
def k_tail(keys: qd.types.ndarray(dtype=key_dtype, ndim=1), tmp_keys: qd.types.ndarray(dtype=key_dtype, ndim=1),
           values: qd.types.ndarray(dtype=int, ndim=1), tmp_values: qd.types.ndarray(dtype=int, ndim=1),
           n_in: qd.types.ndarray(dtype=int, ndim=0)):
    count = n_in[()]
    if needs_twiddle:
        if total_passes % 2 == 0:
            _radix_twiddle(keys, count, key_dtype, key_width, False)
        else:
            _radix_twiddle(tmp_keys, count, key_dtype, key_width, False)
    if total_passes % 2 != 0:
        for i in range(count):
            keys[i] = tmp_keys[i]
            values[i] = tmp_values[i]


@qd.kernel
def k_composed(keys: qd.types.ndarray(dtype=key_dtype, ndim=1), tmp_keys: qd.types.ndarray(dtype=key_dtype, ndim=1),
               values: qd.types.ndarray(dtype=int, ndim=1), tmp_values: qd.types.ndarray(dtype=int, ndim=1),
               seg_ids: qd.types.ndarray(dtype=int, ndim=1), tmp_seg: qd.types.ndarray(dtype=int, ndim=1),
               scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0),
               nseg_in: qd.types.ndarray(dtype=int, ndim=0)):
    sort_segmented(keys, tmp_keys, values, tmp_values, seg_ids, tmp_seg, scratch, n_in, nseg_in,
                   key_dtype, True, 32, log_d)


def run_split(fk, fkt, fv, fvt, sidx, tseg, scr, n0, nseg0, sync_each):
    phases = []
    if sync_each:
        def mark(name):
            qd.sync()
            phases.append(name)
    else:
        def mark(name):
            phases.append(name)
    if needs_twiddle:
        k_twiddle_in(fk, n0)
        mark("twiddle_in")
    k_zero_flags(tseg, n0)
    mark("zero_flags")
    k_mark_starts(sidx, tseg, n0, nseg0)
    mark("mark_starts")
    k_select_scan(tseg, scr, n0)
    mark("select_scan")
    k_rank_fixup(scr, tseg, n0)
    mark("rank_fixup")
    for p in range(num_key_passes):
        bs = p * RADIX_BITS
        parity = p % 2
        if parity == 0:
            k_hist_key(fk, scr, n0, bs)
            mark(f"hist_key p{p}")
        else:
            k_hist_tmpkeys(fkt, scr, n0, bs)
            mark(f"hist_tmpkeys p{p}")
        k_scan(fk, scr, n0)
        mark(f"scan p{p}")
        k_scatter_key(fk, fkt, fv, fvt, scr, tseg, scr, n0, bs, parity)
        mark(f"scatter_key p{p}")
    for p in range(log_d):
        pp = num_key_passes + p
        bs = pp * RADIX_BITS
        parity = pp % 2
        if parity == 0:
            k_hist_rank_a(scr, scr, n0, bs)
            mark(f"hist_rank_a p{pp}")
        else:
            k_hist_rank_b(tseg, scr, n0, bs)
            mark(f"hist_rank_b p{pp}")
        k_scan(fk, scr, n0)
        mark(f"scan p{pp}")
        k_scatter_rank(fk, fkt, fv, fvt, scr, tseg, scr, n0, bs, parity)
        mark(f"scatter_rank p{pp}")
    k_tail(fk, fkt, fv, fvt, n0)
    mark("tail")


def main():
    rng = np.random.default_rng(11)
    arm = os.environ.get("QD_QSORT_ARM", "split")
    sync_each = os.environ.get("QD_QSORT_SYNC_EACH", "1") == "1"
    fails = 0
    for it in range(iters):
        # fresh buffers per iteration, mirroring _run_flex_sap_sort per-step allocs
        fk = qd.ndarray(dtype=key_dtype, shape=(n,))
        fkt = qd.ndarray(dtype=key_dtype, shape=(n,))
        fv = qd.ndarray(dtype=int, shape=(n,))
        fvt = qd.ndarray(dtype=int, shape=(n,))
        sidx = qd.ndarray(dtype=int, shape=(nseg + 1,))
        tseg = qd.ndarray(dtype=int, shape=(n,))
        scr = qd.ndarray(dtype=qd.u32, shape=(sort_segmented_scratch_slots(n, log_d),))
        n0 = qd.ndarray(dtype=int, shape=())
        nseg0 = qd.ndarray(dtype=int, shape=())
        n0.fill(n)
        nseg0.fill(nseg)
        # SAP-like keys: mostly ascending per segment, one NaN-ish extreme
        keys_np = np.sort(rng.normal(size=(nworld, nelem)).astype(np.float32), axis=1).reshape(-1)
        keys_np[0] = np.float32(-1e30)
        keys_np[-1] = np.float32(1e30)
        fk.from_numpy(keys_np)
        vals_np = np.arange(n, dtype=np.int32)
        fv.from_numpy(vals_np)
        seg_np = (np.arange(nworld + 1, dtype=np.int32) * nelem)
        sidx.from_numpy(seg_np)
        if dump:
            print(f"[iter {it}] keys in: {fk.to_numpy()}", flush=True)
        if arm in ("split", "both"):
            run_split(fk, fkt, fv, fvt, sidx, tseg, scr, n0, nseg0, sync_each)
            qd.sync()
            got = fk.to_numpy()
            order = np.argsort(keys_np, kind="stable")
            want = keys_np[order]
            ok = np.array_equal(got, want)
            print(f"[iter {it}] split: {'PASS' if ok else 'FAIL'} got={got}", flush=True)
            if not ok:
                print(f"  want={want}", flush=True)
                fails += 1
        if arm in ("composed", "both"):
            k_composed(fk, fkt, fv, fvt, sidx, tseg, scr, n0, nseg0)
            qd.sync()
            got = fk.to_numpy()
            order = np.argsort(keys_np, kind="stable")
            want = keys_np[order]
            ok = np.array_equal(got, want)
            print(f"[iter {it}] composed: {'PASS' if ok else 'FAIL'} got={got}", flush=True)
            if not ok:
                print(f"  want={want}", flush=True)
                fails += 1
    print(f"[repro] DONE fails={fails}", flush=True)
    return fails


if __name__ == "__main__":
    raise SystemExit(main())
