#!/usr/bin/env python
"""相位级二分: split 相位序列逐相 dump + numpy 模型对照, 钉第一个分歧相位.

用法: python cuda_qsort_bisect.py [nworld] [nelem] [bit_passes]
"""
import sys
import numpy as np
import quadrants as qd
from quadrants.algorithms._radix_sort import RADIX_BITS, RADIX_DIGITS, _key_width_bits, _radix_twiddle, sort_scratch_slots
from quadrants.algorithms._scan import _emit_exclusive_scan_add
from quadrants.algorithms._segmented import _seg_hist, _seg_mark_starts, _seg_rank_fixup, _seg_scatter, _seg_zero_flags, sort_segmented_scratch_slots
from quadrants.algorithms._select import _emit_select_scan

qd.init(arch=qd.cuda)

key_dtype = qd.f32
key_width = _key_width_bits(key_dtype)
num_key_passes = 32 // RADIX_BITS
nworld = int(sys.argv[1]) if len(sys.argv) > 1 else 1
nelem = int(sys.argv[2]) if len(sys.argv) > 2 else 11
n = nworld * nelem
nseg = nworld
log_d = 1
while 256**log_d < n:
    log_d += 1
total_passes = num_key_passes + log_d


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
def k_scatter(keys_in: qd.types.ndarray(dtype=key_dtype, ndim=1), keys_out: qd.types.ndarray(dtype=key_dtype, ndim=1),
              values_in: qd.types.ndarray(dtype=int, ndim=1), values_out: qd.types.ndarray(dtype=int, ndim=1),
              rank_in: qd.types.ndarray(dtype=qd.u32, ndim=1), rank_out: qd.types.ndarray(dtype=int, ndim=1),
              scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0),
              bit_start: int):
    count = n_in[()]
    num_blocks = (count + (256 - 1)) // 256
    _seg_scatter(keys_in, keys_out, values_in, values_out, rank_in, rank_out, scratch, count, num_blocks, count,
                 bit_start, key_dtype, True, key_width, 1)


def main():
    rng = np.random.default_rng(5)
    keys_np = np.sort(rng.normal(size=(nworld, nelem)).astype(np.float32), axis=1).reshape(-1)
    keys_np[0] = np.float32(-1e30)
    keys_np[-1] = np.float32(1e30)
    # u32 视角(fw twiddle 后的位型)统一走 u32 数组传 hist/scatter(位等价)
    # twiddle-in 模型 = CUB F2I: 负数(符号位1)全位反转, 非负翻符号位
    _v = keys_np.view(np.uint32).astype(np.uint64)
    kbits = np.where(_v & 0x80000000 != 0, _v ^ 0xFFFFFFFF, _v ^ 0x80000000).astype(np.uint32)
    vals_np = np.arange(n, dtype=np.int32)
    rank_np = np.zeros(n, dtype=np.uint32)  # 单段 rank=0

    fk = qd.ndarray(dtype=key_dtype, shape=(n,)); fk.from_numpy(keys_np)
    fkt = qd.ndarray(dtype=key_dtype, shape=(n,))
    fv = qd.ndarray(dtype=int, shape=(n,)); fv.from_numpy(vals_np)
    fvt = qd.ndarray(dtype=int, shape=(n,))
    sidx = qd.ndarray(dtype=int, shape=(nseg + 1,))
    sidx.from_numpy(np.arange(nseg + 1, dtype=np.int32) * nelem)
    tseg = qd.ndarray(dtype=int, shape=(n,))
    scr = qd.ndarray(dtype=qd.u32, shape=(sort_segmented_scratch_slots(n, log_d),))
    n0 = qd.ndarray(dtype=int, shape=()); n0.fill(n)

    # 1) twiddle_in
    k_twiddle_in(fk, n0); qd.sync()
    got = fk.to_numpy().view(np.uint32)
    ok = np.array_equal(got, kbits)
    print(f"twiddle_in: {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        print(f"  got ={got}", flush=True)

    # 2..4) zero/mark/select/rank -> rank 应全 0
    k_zero_flags(tseg, n0)
    k_mark_starts(sidx, tseg, n0, qd_ndfill(nseg))
    k_select_scan(tseg, scr, n0)
    k_rank_fixup(scr, tseg, n0)
    qd.sync()
    scr0 = scr.to_numpy().view(np.uint32)
    rank_got = scr0[:n]
    ok = np.array_equal(rank_got, rank_np)
    print(f"rank build: {'PASS' if ok else 'FAIL'} rank={rank_got}", flush=True)

    # 5) hist p0
    base = n
    k_hist(fk, scr, n0, 0); qd.sync()
    scr1 = scr.to_numpy().view(np.uint32)
    hist = scr1[base:base + 256]
    # numpy 模型: digit = (kbits >> 0) & 255
    want_hist = np.bincount((kbits & np.uint32(255)).astype(np.int64), minlength=256).astype(np.uint32)
    ok = np.array_equal(hist, want_hist)
    print(f"hist p0: {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        bad = np.nonzero(hist != want_hist)[0][:10]
        for b in bad:
            print(f"  digit {b}: got {hist[b]} want {want_hist[b]}", flush=True)

    # 6) scan p0: exclusive scan of scr[base:base+256]
    k_scan(scr, n0); qd.sync()
    scr2 = scr.to_numpy().view(np.uint32)
    scanned = scr2[base:base + 256]
    excl = np.concatenate([[np.uint32(0)], np.cumsum(want_hist)[:-1]]).astype(np.uint32)
    ok = np.array_equal(scanned, excl)
    print(f"scan p0: {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        bad = np.nonzero(scanned != excl)[0][:10]
        for b in bad:
            print(f"  slot {b}: got {scanned[b]} want {excl[b]}", flush=True)

    # 7) scatter p0: 输入 = twiddle 后 keys + rank 全 0(scr[0:n]) + 扫描后的 hist 区
    #    正确输出: stable sort by digit0
    k_scatter(fk, fkt, fv, fvt, scr, tseg, scr, n0, 0); qd.sync()
    got_k = fkt.to_numpy().view(np.uint32)
    got_v = fvt.to_numpy()
    got_r = tseg.to_numpy()
    digits = (kbits & np.uint32(255)).astype(np.int64)
    # stable 排序: 按 digit 升序, 稳定次序 = 原下标
    order = np.argsort(digits, kind="stable")
    want_k = kbits[order]
    want_v = vals_np[order]
    want_r = rank_np[order]
    ok = np.array_equal(got_k, want_k) and np.array_equal(got_v, want_v)
    print(f"scatter p0: {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        print(f"  got_k ={got_k}", flush=True)
        print(f"  want_k={want_k}", flush=True)
        print(f"  got_v ={got_v}", flush=True)
        print(f"  want_v={want_v}", flush=True)
        print(f"  got_r ={got_r}", flush=True)
        print(f"  want_r={want_r}", flush=True)
        # dst 重构: 每个 i 落点 = keys_out 里等于 keys_in[i] 的位置(按值唯一时)
    print("[bisect] DONE", flush=True)


def qd_ndfill(v):
    a = qd.ndarray(dtype=int, shape=())
    a.fill(v)
    return a


if __name__ == "__main__":
    main()
