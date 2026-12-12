import numpy as np
import quadrants as qd
qd.init(arch=qd.cuda)
from quadrants.algorithms._radix_sort import RADIX_BITS, RADIX_DIGITS, _key_width_bits, sort_scratch_slots
from quadrants.algorithms._scan import _emit_exclusive_scan_add
from quadrants.algorithms._segmented import _seg_mark_starts, _seg_rank_fixup, _seg_zero_flags, sort_segmented_scratch_slots
from quadrants.algorithms._select import _emit_select_scan

key_dtype = qd.f32
key_width = _key_width_bits(key_dtype)
nworld, nelem = 5, 11
n = nworld * nelem
nseg = nworld
log_d = 1
while 256**log_d < n:
    log_d += 1

@qd.kernel
def rb_zero(tmp_seg: qd.types.ndarray(dtype=int, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0)):
    _seg_zero_flags(tmp_seg, n_in[()])

@qd.kernel
def rb_mark(seg_ids: qd.types.ndarray(dtype=int, ndim=1), tmp_seg: qd.types.ndarray(dtype=int, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0), nseg_in: qd.types.ndarray(dtype=int, ndim=0)):
    _seg_mark_starts(seg_ids, tmp_seg, nseg_in[()], n_in[()])

@qd.kernel
def rb_select(tmp_seg: qd.types.ndarray(dtype=int, ndim=1), scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0)):
    _emit_select_scan(tmp_seg, scratch, n_in[()], log_d)

@qd.kernel
def rb_fixup(scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), tmp_seg: qd.types.ndarray(dtype=int, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0)):
    _seg_rank_fixup(scratch, tmp_seg, n_in[()])

seg_np = np.arange(nseg + 1, dtype=np.int32) * nelem
sidx = qd.ndarray(dtype=int, shape=(nseg + 1,)); sidx.from_numpy(seg_np)
tseg = qd.ndarray(dtype=int, shape=(n,))
scr = qd.ndarray(dtype=qd.u32, shape=(sort_segmented_scratch_slots(n, log_d),))
n0 = qd.ndarray(dtype=int, shape=()); n0.fill(n)
nseg0 = qd.ndarray(dtype=int, shape=()); nseg0.fill(nseg)

rb_zero(tseg, n0)
rb_mark(sidx, tseg, n0, nseg0)
qd.sync()
flags = tseg.to_numpy()
print("flags:", flags)
rb_select(tseg, scr, n0)
rb_fixup(scr, tseg, n0)
qd.sync()
scr_np = scr.to_numpy()
ranks = scr_np[:n]
want_ranks = np.zeros(n, dtype=np.int64)
for j in range(nseg):
    want_ranks[j*nelem:(j+1)*nelem] = j
print("ranks:", ranks)
print("want :", want_ranks)
print("RANK-BUILD", "PASS" if np.array_equal(ranks.astype(np.int64), want_ranks) else "FAIL")
