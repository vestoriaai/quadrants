#!/usr/bin/env python
"""聚焦: scatter kernel 的运行时分支包裹形态是否是 CUDA 错序触发条件.

V1 单调用无分支(bisect 基线) / V2 运行时 parity 分支 / V3 mujoqo 原样
(closure sel 外层 + parity 内层) / V4 static 折叠分支。
用法: python cuda_qsort_scatter_branch.py [nworld] [nelem]
"""
import os
import sys
import numpy as np
import quadrants as qd
from quadrants.algorithms._radix_sort import RADIX_BITS, RADIX_DIGITS, _key_width_bits, sort_scratch_slots
from quadrants.algorithms._scan import _emit_exclusive_scan_add
from quadrants.algorithms._segmented import _seg_hist, _seg_scatter, sort_segmented_scratch_slots
from quadrants.lang.impl import static

qd.init(arch=qd.cuda, debug_dump_path=os.environ.get('QD_DUMP_DIR', 'ir_dump'), offline_cache=False, src_ll_cache=False)

key_dtype = qd.f32
key_width = _key_width_bits(key_dtype)
nworld = int(sys.argv[1]) if len(sys.argv) > 1 else 1
nelem = int(sys.argv[2]) if len(sys.argv) > 2 else 11
n = nworld * nelem
nseg = nworld
log_d = 1
while 256**log_d < n:
    log_d += 1
SEL = 1  # closure const, V3 用


@qd.kernel
def k_hist(src: qd.types.ndarray(dtype=key_dtype, ndim=1), scratch: qd.types.ndarray(dtype=qd.u32, ndim=1),
           n_in: qd.types.ndarray(dtype=int, ndim=0), bit_start: int):
    count = n_in[()]
    num_blocks = (count + (256 - 1)) // 256
    _seg_hist(src, scratch, count, num_blocks, count, bit_start, 1, key_width)


@qd.kernel
def k_scan(scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0)):
    count = n_in[()]
    num_blocks = (count + (256 - 1)) // 256
    _emit_exclusive_scan_add(scratch, count, num_blocks * RADIX_DIGITS, log_d - 1)


@qd.kernel
def k_scatter_v1(keys_in: qd.types.ndarray(dtype=key_dtype, ndim=1), keys_out: qd.types.ndarray(dtype=key_dtype, ndim=1),
                 values_in: qd.types.ndarray(dtype=int, ndim=1), values_out: qd.types.ndarray(dtype=int, ndim=1),
                 rank_in: qd.types.ndarray(dtype=qd.u32, ndim=1), rank_out: qd.types.ndarray(dtype=int, ndim=1),
                 scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0),
                 bit_start: int, parity: int):
    count = n_in[()]
    num_blocks = (count + (256 - 1)) // 256
    _seg_scatter(keys_in, keys_out, values_in, values_out, rank_in, rank_out, scratch, count, num_blocks, count,
                 bit_start, key_dtype, True, key_width, 1)


@qd.kernel
def k_scatter_v2(keys_in: qd.types.ndarray(dtype=key_dtype, ndim=1), keys_out: qd.types.ndarray(dtype=key_dtype, ndim=1),
                 values_in: qd.types.ndarray(dtype=int, ndim=1), values_out: qd.types.ndarray(dtype=int, ndim=1),
                 rank_in: qd.types.ndarray(dtype=qd.u32, ndim=1), rank_out: qd.types.ndarray(dtype=int, ndim=1),
                 scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0),
                 bit_start: int, parity: int):
    count = n_in[()]
    num_blocks = (count + (256 - 1)) // 256
    if parity == 0:
        _seg_scatter(keys_in, keys_out, values_in, values_out, rank_in, rank_out, scratch, count, num_blocks, count,
                     bit_start, key_dtype, True, key_width, 1)
    else:
        _seg_scatter(keys_out, keys_in, values_out, values_in, rank_out, rank_in, scratch, count, num_blocks, count,
                     bit_start, key_dtype, True, key_width, 1)


@qd.kernel
def k_scatter_v3(keys_in: qd.types.ndarray(dtype=key_dtype, ndim=1), keys_out: qd.types.ndarray(dtype=key_dtype, ndim=1),
                 values_in: qd.types.ndarray(dtype=int, ndim=1), values_out: qd.types.ndarray(dtype=int, ndim=1),
                 rank_in: qd.types.ndarray(dtype=qd.u32, ndim=1), rank_out: qd.types.ndarray(dtype=int, ndim=1),
                 scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0),
                 bit_start: int, parity: int):
    count = n_in[()]
    num_blocks = (count + (256 - 1)) // 256
    if SEL == 1:
        if parity == 0:
            _seg_scatter(keys_in, keys_out, values_in, values_out, rank_in, rank_out, scratch, count, num_blocks, count,
                         bit_start, key_dtype, True, key_width, 1)
        else:
            _seg_scatter(keys_out, keys_in, values_out, values_in, rank_out, rank_in, scratch, count, num_blocks, count,
                         bit_start, key_dtype, True, key_width, 1)
    else:
        if parity == 0:
            _seg_scatter(keys_in, keys_out, values_in, values_out, rank_in, rank_out, scratch, count, num_blocks, count,
                         bit_start, key_dtype, True, key_width, 0)
        else:
            _seg_scatter(keys_out, keys_in, values_out, values_in, rank_out, rank_in, scratch, count, num_blocks, count,
                         bit_start, key_dtype, True, key_width, 0)


@qd.kernel
def k_scatter_v4(keys_in: qd.types.ndarray(dtype=key_dtype, ndim=1), keys_out: qd.types.ndarray(dtype=key_dtype, ndim=1),
                 values_in: qd.types.ndarray(dtype=int, ndim=1), values_out: qd.types.ndarray(dtype=int, ndim=1),
                 rank_in: qd.types.ndarray(dtype=qd.u32, ndim=1), rank_out: qd.types.ndarray(dtype=int, ndim=1),
                 scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0),
                 bit_start: int, parity: int):
    count = n_in[()]
    num_blocks = (count + (256 - 1)) // 256
    if static(SEL == 1):
        if parity == 0:
            _seg_scatter(keys_in, keys_out, values_in, values_out, rank_in, rank_out, scratch, count, num_blocks, count,
                         bit_start, key_dtype, True, key_width, 1)
        else:
            _seg_scatter(keys_out, keys_in, values_out, values_in, rank_out, rank_in, scratch, count, num_blocks, count,
                         bit_start, key_dtype, True, key_width, 1)
    else:
        if parity == 0:
            _seg_scatter(keys_in, keys_out, values_in, values_out, rank_in, rank_out, scratch, count, num_blocks, count,
                         bit_start, key_dtype, True, key_width, 0)
        else:
            _seg_scatter(keys_out, keys_in, values_out, values_in, rank_out, rank_in, scratch, count, num_blocks, count,
                         bit_start, key_dtype, True, key_width, 0)


def setup(rng):
    keys_np = np.sort(rng.normal(size=(nworld, nelem)).astype(np.float32), axis=1).reshape(-1)
    keys_np[0] = np.float32(-1e30)
    keys_np[-1] = np.float32(1e30)
    _v = keys_np.view(np.uint32).astype(np.uint64)
    kbits = np.where(_v & 0x80000000 != 0, _v ^ 0xFFFFFFFF, _v ^ 0x80000000).astype(np.uint32)
    vals_np = np.arange(n, dtype=np.int32)
    rank_np = np.zeros(n, dtype=np.uint32)
    fk = qd.ndarray(dtype=key_dtype, shape=(n,)); fk.from_numpy(kbits.view(np.float32))
    fkt = qd.ndarray(dtype=key_dtype, shape=(n,))
    fv = qd.ndarray(dtype=int, shape=(n,)); fv.from_numpy(vals_np)
    fvt = qd.ndarray(dtype=int, shape=(n,))
    tseg = qd.ndarray(dtype=int, shape=(n,))
    scr = qd.ndarray(dtype=qd.u32, shape=(sort_segmented_scratch_slots(n, log_d),))
    n0 = qd.ndarray(dtype=int, shape=()); n0.fill(n)
    # 预写 rank=0 到 scr[0:n](单段) — 相位序列里 rank_fixup 已做
    scr[:n].fill(0) if False else None
    import numpy as _np
    zbuf = _np.zeros(n, dtype=np.uint32)
    _sa = qd.ndarray(dtype=qd.u32, shape=(n,)); _sa.from_numpy(zbuf)
    _copy_u32(_sa, scr, n)
    k_hist(fk, scr, n0, 0)
    k_scan(scr, n0)
    qd.sync()
    digits = (kbits & np.uint32(255)).astype(np.int64)
    order = np.argsort(digits, kind="stable")
    want_k = kbits[order]
    want_v = vals_np[order]
    return fk, fkt, fv, fvt, tseg, scr, n0, want_k, want_v


@qd.kernel
def _copy_u32_kernel(src: qd.types.ndarray(dtype=qd.u32, ndim=1), dst: qd.types.ndarray(dtype=qd.u32, ndim=1), cnt: int):
    for i in range(cnt):
        dst[i] = src[i]


def _copy_u32(src, dst, cnt):
    _copy_u32_kernel(src, dst, cnt)


def check(name, fk, fkt, fv, fvt, tseg, want_k, want_v):
    got_k = fkt.to_numpy().view(np.uint32)
    got_v = fvt.to_numpy()
    ok = np.array_equal(got_k, want_k) and np.array_equal(got_v, want_v)
    print(f"{name}: {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        print(f"  got_k ={got_k}", flush=True)
        print(f"  want_k={want_k}", flush=True)
        print(f"  got_v ={got_v}", flush=True)
        print(f"  want_v={want_v}", flush=True)
    return 0 if ok else 1


def main():
    rng = np.random.default_rng(9)
    fails = 0
    fk, fkt, fv, fvt, tseg, scr, n0, want_k, want_v = setup(rng)
    # fk 已被 scatter 消费? 不 — setup 只做了 hist+scan, fk 未动
    k_scatter_v1(fk, fkt, fv, fvt, scr, tseg, scr, n0, 0, 0)
    qd.sync()
    fails += check("V1 no-branch", fk, fkt, fv, fvt, tseg, want_k, want_v)

    # 重置输入(重新建 fk/fv, hist+scan 重做)
    fk2, fkt2, fv2, fvt2, tseg2, scr2, n0b, want_k, want_v = setup(rng)
    k_scatter_v2(fk2, fkt2, fv2, fvt2, scr2, tseg2, scr2, n0b, 0, 0)
    qd.sync()
    fails += check("V2 runtime-parity-branch", fk2, fkt2, fv2, fvt2, tseg2, want_k, want_v)

    fk3, fkt3, fv3, fvt3, tseg3, scr3, n0c, want_k, want_v = setup(rng)
    k_scatter_v3(fk3, fkt3, fv3, fvt3, scr3, tseg3, scr3, n0c, 0, 0)
    qd.sync()
    fails += check("V3 closure-sel+parity", fk3, fkt3, fv3, fvt3, tseg3, want_k, want_v)

    fk4, fkt4, fv4, fvt4, tseg4, scr4, n0d, want_k, want_v = setup(rng)
    k_scatter_v4(fk4, fkt4, fv4, fvt4, scr4, tseg4, scr4, n0d, 0, 0)
    qd.sync()
    fails += check("V4 static-sel+parity", fk4, fkt4, fv4, fvt4, tseg4, want_k, want_v)

    print(f"[branch-probe] DONE fails={fails}", flush=True)
    return fails


if __name__ == "__main__":
    raise SystemExit(main())
