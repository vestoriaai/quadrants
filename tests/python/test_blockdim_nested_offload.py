"""§165d regression: ``qd.loop_config(block_dim=..)`` range-fors must not be silently demoted.

The offloader promotes ONLY kernel-top-level range-fors into block-parallel tasks; anything
nested under runtime control flow (``if``/``while``) is demoted into a 1x1 serial task where
block-tier semantics (``block.SharedArray`` / ``block.sync`` / subgroup primitives) are
unimplementable. Before the ``error_on_demoted_block_dim_for`` guard (offload.cpp) the demotion
was silent: on CUDA the loop ran single-threaded with garbage block-tier state — observed as a
corrupted segmented radix-sort scatter (mujoco SAP broadphase) whose garbage destination indices
crashed the context with ``CUDA_ERROR_ILLEGAL_ADDRESS`` (mujoco_qd rod/box_contact, 100% repro).

Two regression faces:

1. ``test_s165d_nested_blockdim_guard`` — the guard turns the pattern into a loud, named
   compile error (all archs; the demotion itself is arch-independent).
2. ``test_s165d_seg_scatter_top_level`` — the real-world shape (the segmented sort's scatter
   phase, shared-memory radix rank + scatter) composed *branch-free* at the kernel top level
   produces byte-correct results (CUDA-only: the block-tier primitives have no CPU lowering).
"""

import numpy as np
import pytest

import quadrants as qd
from quadrants.lang.exception import QuadrantsCompilationError, QuadrantsRuntimeError

from tests.helpers import test_utils

# ---------------------------------------------------------------------------


@test_utils.test(arch=[qd.cpu, qd.gpu])
def test_s165d_nested_blockdim_guard():
    """A loop_config(block_dim=) range-for nested under a top-level runtime if must fail to
    compile with the named guard error instead of silently demoting to a 1-thread serial task."""

    @qd.kernel
    def s165d_guard_probe(flag: qd.types.ndarray(dtype=int, ndim=0), out: qd.types.ndarray(dtype=int, ndim=1)):
        n_out = out.shape[0]
        if flag[()] == 0:
            qd.loop_config(block_dim=64)
            for i in range(n_out):
                out[i] = 1
        else:
            qd.loop_config(block_dim=64)
            for i in range(n_out):
                out[i] = 2

    flag = qd.ndarray(dtype=int, shape=())
    flag.fill(0)
    out = qd.ndarray(dtype=int, shape=(64,))
    # the C++ offloader QD_ERROR surfaces as a (Quadrants)RuntimeError from prog.compile_kernel
    with pytest.raises((QuadrantsCompilationError, QuadrantsRuntimeError, RuntimeError),
                       match=r"block_dim=\d+"):
        s165d_guard_probe(flag, out)


@test_utils.test(arch=[qd.cpu, qd.gpu])
def test_s165d_top_level_blockdim_still_allowed():
    """Control: the same block-tier loop at the kernel top level compiles and runs fine (and a
    strictly-serialized loop carrying a block_dim keeps its documented serial behaviour)."""

    @qd.kernel
    def s165d_top_level_ok(out: qd.types.ndarray(dtype=int, ndim=1)):
        n_out = out.shape[0]
        qd.loop_config(block_dim=64)
        for i in range(n_out):
            out[i] = i

    out = qd.ndarray(dtype=int, shape=(64,))
    s165d_top_level_ok(out)
    got = out.to_numpy()
    assert np.array_equal(got, np.arange(64, dtype=np.int32))


# ---------------------------------------------------------------------------
# Face 2: the segmented-sort scatter phase, branch-free, at rod scale (§165d) and past one
# block. Mirrors mujoco_qd collision_flex._qsort_segmented_cuda's per-phase kernels; the phase
# sequence must reproduce numpy's stable segmented order bitwise.
# ---------------------------------------------------------------------------

_SEG_KEY_DTYPES = {
    qd.f32: (np.float32, 32),
}


def _s165d_seg_scatter_probe_cpu_reference(keys, values, seg_ids):
    """Stable per-segment ascending key sort (numpy twin of the phase composition's contract)."""
    out_k = keys.copy()
    out_v = values.copy()
    for j in range(len(seg_ids) - 1):
        s, e = int(seg_ids[j]), int(seg_ids[j + 1])
        order = np.argsort(keys[s:e], kind="stable")
        out_k[s:e] = keys[s:e][order]
        out_v[s:e] = values[s:e][order]
    return out_k, out_v


@pytest.mark.parametrize("nworld,nelem", [(1, 11), (5, 64)])
@test_utils.test(arch=qd.gpu)
def test_s165d_seg_scatter_top_level(nworld, nelem):
    """Branch-free _seg_scatter composition: full segmented sort matches numpy bitwise."""
    from quadrants.algorithms._radix_sort import (
        RADIX_BITS,
        RADIX_DIGITS,
        _key_width_bits,
        _radix_twiddle,
        sort_scratch_slots,
    )
    from quadrants.algorithms._scan import _emit_exclusive_scan_add
    from quadrants.algorithms._segmented import (
        _seg_hist,
        _seg_mark_starts,
        _seg_rank_fixup,
        _seg_scatter,
        _seg_zero_flags,
        sort_segmented_scratch_slots,
    )
    from quadrants.algorithms._select import _emit_select_scan

    key_dtype = qd.f32
    key_width = _key_width_bits(key_dtype)
    num_key_passes = 32 // RADIX_BITS
    n = nworld * nelem
    nseg = nworld
    log_d = 1
    while 256**log_d < n:
        log_d += 1
    total_passes = num_key_passes + log_d

    @qd.kernel
    def s165d_twiddle_in(keys: qd.types.ndarray(dtype=key_dtype, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0)):
        _radix_twiddle(keys, n_in[()], key_dtype, key_width, True)

    @qd.kernel
    def s165d_zero_flags(tmp_seg: qd.types.ndarray(dtype=int, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0)):
        _seg_zero_flags(tmp_seg, n_in[()])

    @qd.kernel
    def s165d_mark_starts(seg_ids: qd.types.ndarray(dtype=int, ndim=1), tmp_seg: qd.types.ndarray(dtype=int, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0), nseg_in: qd.types.ndarray(dtype=int, ndim=0)):
        _seg_mark_starts(seg_ids, tmp_seg, nseg_in[()], n_in[()])

    @qd.kernel
    def s165d_select_scan(tmp_seg: qd.types.ndarray(dtype=int, ndim=1), scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0)):
        _emit_select_scan(tmp_seg, scratch, n_in[()], log_d)

    @qd.kernel
    def s165d_rank_fixup(scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), tmp_seg: qd.types.ndarray(dtype=int, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0)):
        _seg_rank_fixup(scratch, tmp_seg, n_in[()])

    @qd.kernel
    def s165d_hist_key(keys: qd.types.ndarray(dtype=key_dtype, ndim=1), scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0), bit_start: int):
        count = n_in[()]
        num_blocks = (count + (256 - 1)) // 256
        _seg_hist(keys, scratch, count, num_blocks, count, bit_start, 1, key_width)

    @qd.kernel
    def s165d_hist_tmpkeys(tmp_keys: qd.types.ndarray(dtype=key_dtype, ndim=1), scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0), bit_start: int):
        count = n_in[()]
        num_blocks = (count + (256 - 1)) // 256
        _seg_hist(tmp_keys, scratch, count, num_blocks, count, bit_start, 1, key_width)

    @qd.kernel
    def s165d_hist_rank_a(rank_a: qd.types.ndarray(dtype=qd.u32, ndim=1), scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0), bit_start: int):
        count = n_in[()]
        num_blocks = (count + (256 - 1)) // 256
        _seg_hist(rank_a, scratch, count, num_blocks, count, bit_start, 0, key_width)

    @qd.kernel
    def s165d_hist_rank_b(rank_b: qd.types.ndarray(dtype=int, ndim=1), scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0), bit_start: int):
        count = n_in[()]
        num_blocks = (count + (256 - 1)) // 256
        _seg_hist(rank_b, scratch, count, num_blocks, count, bit_start, 0, key_width)

    @qd.kernel
    def s165d_scan(keys: qd.types.ndarray(dtype=key_dtype, ndim=1), scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0)):
        count = n_in[()]
        num_blocks = (count + (256 - 1)) // 256
        _emit_exclusive_scan_add(scratch, count, num_blocks * RADIX_DIGITS, log_d - 1)

    # §165d face: scatter kernels are BRANCH-FREE — parity is expressed by the host pre-swapping
    # src/dst/rank_in/rank_out arguments (rank dtype swaps sides with it, hence two kernels per
    # sel). Each _seg_scatter call sits at the kernel top level = promotable block-parallel task.
    def s165d_make_scatter(sel, rank_in_is_u32):
        rank_in_dtype = qd.u32 if rank_in_is_u32 else int
        rank_out_dtype = int if rank_in_is_u32 else qd.u32
        if sel == 1:

            @qd.kernel
            def s165d_scatter(src_keys: qd.types.ndarray(dtype=key_dtype, ndim=1), dst_keys: qd.types.ndarray(dtype=key_dtype, ndim=1), src_values: qd.types.ndarray(dtype=int, ndim=1), dst_values: qd.types.ndarray(dtype=int, ndim=1), rank_in: qd.types.ndarray(dtype=rank_in_dtype, ndim=1), rank_out: qd.types.ndarray(dtype=rank_out_dtype, ndim=1), scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0), bit_start: int):
                count = n_in[()]
                num_blocks = (count + (256 - 1)) // 256
                _seg_scatter(src_keys, dst_keys, src_values, dst_values, rank_in, rank_out, scratch, count, num_blocks, count, bit_start, key_dtype, True, key_width, 1)

        else:

            @qd.kernel
            def s165d_scatter(src_keys: qd.types.ndarray(dtype=key_dtype, ndim=1), dst_keys: qd.types.ndarray(dtype=key_dtype, ndim=1), src_values: qd.types.ndarray(dtype=int, ndim=1), dst_values: qd.types.ndarray(dtype=int, ndim=1), rank_in: qd.types.ndarray(dtype=rank_in_dtype, ndim=1), rank_out: qd.types.ndarray(dtype=rank_out_dtype, ndim=1), scratch: qd.types.ndarray(dtype=qd.u32, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0), bit_start: int):
                count = n_in[()]
                num_blocks = (count + (256 - 1)) // 256
                _seg_scatter(src_keys, dst_keys, src_values, dst_values, rank_in, rank_out, scratch, count, num_blocks, count, bit_start, key_dtype, True, key_width, 0)

        return s165d_scatter

    @qd.kernel
    def s165d_tail(keys: qd.types.ndarray(dtype=key_dtype, ndim=1), tmp_keys: qd.types.ndarray(dtype=key_dtype, ndim=1), values: qd.types.ndarray(dtype=int, ndim=1), tmp_values: qd.types.ndarray(dtype=int, ndim=1), n_in: qd.types.ndarray(dtype=int, ndim=0)):
        count = n_in[()]
        if total_passes % 2 == 0:
            _radix_twiddle(keys, count, key_dtype, key_width, False)
        else:
            _radix_twiddle(tmp_keys, count, key_dtype, key_width, False)
        if total_passes % 2 != 0:
            for i in range(count):
                keys[i] = tmp_keys[i]
                values[i] = tmp_values[i]

    scatter_key_p0 = s165d_make_scatter(1, True)
    scatter_key_p1 = s165d_make_scatter(1, False)
    scatter_rank_p0 = s165d_make_scatter(0, True)
    scatter_rank_p1 = s165d_make_scatter(0, False)

    rng = np.random.default_rng(seed=165)
    keys_np = rng.normal(size=(nworld, nelem)).astype(np.float32).reshape(-1)
    keys_np[0] = np.float32(-1e30)
    keys_np[-1] = np.float32(1e30)
    values_np = np.arange(n, dtype=np.int32)
    seg_np = np.arange(nworld + 1, dtype=np.int32) * nelem

    keys_dev = qd.ndarray(dtype=key_dtype, shape=(n,))
    keys_dev.from_numpy(keys_np)
    tmp_keys_dev = qd.ndarray(dtype=key_dtype, shape=(n,))
    values_dev = qd.ndarray(dtype=int, shape=(n,))
    values_dev.from_numpy(values_np)
    tmp_values_dev = qd.ndarray(dtype=int, shape=(n,))
    seg_dev = qd.ndarray(dtype=int, shape=(nseg + 1,))
    seg_dev.from_numpy(seg_np)
    tmp_seg_dev = qd.ndarray(dtype=int, shape=(n,))
    scratch_dev = qd.ndarray(dtype=qd.u32, shape=(sort_segmented_scratch_slots(n, log_d),))
    n_dev = qd.ndarray(dtype=int, shape=())
    n_dev.fill(n)
    nseg_dev = qd.ndarray(dtype=int, shape=())
    nseg_dev.fill(nseg)

    s165d_twiddle_in(keys_dev, n_dev)
    s165d_zero_flags(tmp_seg_dev, n_dev)
    s165d_mark_starts(seg_dev, tmp_seg_dev, n_dev, nseg_dev)
    s165d_select_scan(tmp_seg_dev, scratch_dev, n_dev)
    s165d_rank_fixup(scratch_dev, tmp_seg_dev, n_dev)
    for p in range(num_key_passes):
        bit_start = p * RADIX_BITS
        if p % 2 == 0:
            s165d_hist_key(keys_dev, scratch_dev, n_dev, bit_start)
        else:
            s165d_hist_tmpkeys(tmp_keys_dev, scratch_dev, n_dev, bit_start)
        s165d_scan(keys_dev, scratch_dev, n_dev)
        if p % 2 == 0:
            scatter_key_p0(keys_dev, tmp_keys_dev, values_dev, tmp_values_dev, scratch_dev, tmp_seg_dev, scratch_dev, n_dev, bit_start)
        else:
            scatter_key_p1(tmp_keys_dev, keys_dev, tmp_values_dev, values_dev, tmp_seg_dev, scratch_dev, scratch_dev, n_dev, bit_start)
    for p in range(log_d):
        pp = num_key_passes + p
        # §165d: bit_start is rank-relative (p * RADIX_BITS); ping-pong parity follows pp.
        bit_start = p * RADIX_BITS
        if pp % 2 == 0:
            s165d_hist_rank_a(scratch_dev, scratch_dev, n_dev, bit_start)
        else:
            s165d_hist_rank_b(tmp_seg_dev, scratch_dev, n_dev, bit_start)
        s165d_scan(keys_dev, scratch_dev, n_dev)
        if pp % 2 == 0:
            scatter_rank_p0(keys_dev, tmp_keys_dev, values_dev, tmp_values_dev, scratch_dev, tmp_seg_dev, scratch_dev, n_dev, bit_start)
        else:
            scatter_rank_p1(tmp_keys_dev, keys_dev, tmp_values_dev, values_dev, tmp_seg_dev, scratch_dev, scratch_dev, n_dev, bit_start)
    s165d_tail(keys_dev, tmp_keys_dev, values_dev, tmp_values_dev, n_dev)

    qd.sync()
    got_keys = keys_dev.to_numpy()
    got_values = values_dev.to_numpy()
    want_keys, want_values = _s165d_seg_scatter_probe_cpu_reference(keys_np, values_np, seg_np)
    np.testing.assert_array_equal(got_keys, want_keys)
    np.testing.assert_array_equal(got_values, want_values)
