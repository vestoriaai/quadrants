"""Tape-domain snapshot stack tests (A91 phase-2; overwrite-save contract).

Covers: LIFO push/restore order on the tape-instance stack, nested-tape
independence, ``frame.restore()`` without pop, the only-passed-arrays
contract (the caller-side ``_qd_perstep`` filter form), the twins-mapping
handle form for observer channels, strong-ref lifetime across gc, sweep at
``grad()`` completion / outermost-exit blanket sweep, and the AD integration
where a reverse VJP consumes a restored snapshot (the mujoqo euler-scratch
overwrite-save pattern). Engine cases run on every available arch (x64 +
cuda) via ``test_utils.test()``.
"""

import gc

import numpy as np

import quadrants as qd
from quadrants import ad as qd_ad

from tests.helpers import test_utils

N = 8


def _loss():
    return qd.ndarray(qd.f32, shape=1, needs_grad=True)


def _write(buf, base):
    for i in range(N):
        buf[i] = base + i


def _read(buf):
    return np.array([buf[i] for i in range(N)], dtype=np.float32)


# ---------------------------------------------------------------------------
# stack semantics (tape instance domain, LIFO)
# ---------------------------------------------------------------------------
@test_utils.test()
def test_snapshot_lifo_restore_order():
    """restore_snapshot pops T..1: each restore yields that step's exit values."""
    buf = qd.ndarray(qd.f32, shape=N)
    vals = []
    with qd.ad.Tape(loss=_loss()) as tape:
        for v in (1.5, 2.5, 3.5):
            _write(buf, v)
            vals.append(_read(buf))
            tape.snapshot(buf)
        assert qd_ad.tape_snapshot_depth(tape) == 3
        for expect in reversed(vals):
            frame = tape.restore_snapshot()
            assert frame is not None
            assert np.array_equal(_read(buf), expect)
        assert tape.restore_snapshot() is None  # empty stack
        assert qd_ad.tape_snapshot_depth(tape) == 0


@test_utils.test()
def test_nested_tape_stacks_independent():
    """Nested tapes own independent stacks; no cross-tape frame leakage."""
    buf = qd.ndarray(qd.f32, shape=N)
    y_outer = qd.ndarray(qd.f32, shape=1, needs_grad=True)
    y_inner = qd.ndarray(qd.f32, shape=1, needs_grad=True)
    with qd.ad.Tape(loss=y_outer) as outer:
        _write(buf, 1.0)
        outer.snapshot(buf)
        with qd.ad.Tape(loss=y_inner) as inner:
            _write(buf, 2.0)
            inner.snapshot(buf)
            assert qd_ad.tape_snapshot_depth(outer) == 1
            assert qd_ad.tape_snapshot_depth(inner) == 1
            # inner pops its own top (2.0-row), outer's frame untouched
            inner.restore_snapshot()
            assert np.array_equal(_read(buf), np.arange(N, dtype=np.float32) + 2.0)
            assert qd_ad.tape_snapshot_depth(inner) == 0
            assert qd_ad.tape_snapshot_depth(outer) == 1
        # outer's restore is unaffected by the inner push/pop cycle
        _write(buf, 99.0)
        outer.restore_snapshot()
        assert np.array_equal(_read(buf), np.arange(N, dtype=np.float32) + 1.0)


@test_utils.test()
def test_frame_restore_without_pop_and_handle_form():
    """frame.restore() restores in place (depth unchanged); twins mapping aligned."""
    buf = qd.ndarray(qd.f32, shape=N)
    buf2 = qd.ndarray(qd.f32, shape=4)
    with qd.ad.Tape(loss=_loss()) as tape:
        _write(buf, 5.0)
        for i in range(4):
            buf2[i] = 7.0 + i
        frame = tape.snapshot(buf, buf2)
        assert frame.arrays[0] is buf and frame.arrays[1] is buf2
        assert len(frame.twins) == 2
        for arr, twin in zip(frame.arrays, frame.twins):
            assert twin is not arr  # separate buffers
        assert np.array_equal(_read(frame.twins[0]), _read(buf))
        # observer-channel form: wrapper keeps a name→twin dict next to the frame
        channel = {"buf": frame.twins[0], "buf2": frame.twins[1]}
        assert np.array_equal([channel["buf2"][i] for i in range(4)],
                              np.array([7.0 + i for i in range(4)], dtype=np.float32))
        # forward overwrites the originals after the snapshot
        _write(buf, 100.0)
        frame.restore()
        assert np.array_equal(_read(buf), np.arange(N, dtype=np.float32) + 5.0)
        assert qd_ad.tape_snapshot_depth(tape) == 1  # restore() does not pop


@test_utils.test()
def test_only_passed_arrays_snapshotted():
    """Caller-side filter form: the frame carries exactly the passed arrays."""
    buf = qd.ndarray(qd.f32, shape=N)
    perstep = qd.ndarray(qd.f32, shape=3)  # caller filters these out (T3-P9 form)
    perstep._qd_perstep = True
    with qd.ad.Tape(loss=_loss()) as tape:
        _write(buf, 2.0)
        for i in range(3):
            perstep[i] = i
        frame = tape.snapshot(*[a for a in (buf, perstep)
                                if not getattr(a, "_qd_perstep", False)])
        assert frame.arrays[0] is buf and len(frame.arrays) == 1
        assert len(frame.twins) == 1


@test_utils.test()
def test_tape_holds_frames_across_gc():
    """The tape's strong refs keep twins (and their values) alive mid-window."""
    with qd.ad.Tape(loss=_loss()) as tape:
        w = qd.ndarray(qd.f32, shape=4)
        for i in range(4):
            w[i] = 3.0 + i
        frame = tape.snapshot(w)
        del w
        gc.collect()
        twin = frame.twins[0]
        assert np.array_equal([twin[i] for i in range(4)],
                              np.array([3.0 + i for i in range(4)], dtype=np.float32))


@test_utils.test()
def test_sweep_grad_completion_and_outermost_exit():
    """Sole-tape grad completion sweeps; nested exits over-hold; outermost sweeps all."""
    buf = qd.ndarray(qd.f32, shape=N)
    with qd.ad.Tape(loss=_loss()) as outer:
        _write(buf, 1.0)
        outer.snapshot(buf)
        with qd.ad.Tape(loss=_loss()) as inner:
            _write(buf, 2.0)
            inner.snapshot(buf)
            # inner's grad() runs inside its __exit__ while nested: over-hold
            assert qd_ad.tape_snapshot_depth(inner) == 1
            assert qd_ad.tape_snapshot_depth(outer) == 1
        assert qd_ad.tape_snapshot_depth(inner) == 1  # inner exit: nested, no sweep
        assert qd_ad.tape_snapshot_depth(outer) == 1
    # outermost exit: blanket sweep of every tape's stack
    assert qd_ad.tape_snapshot_depth(outer) == 0
    assert qd_ad.tape_snapshot_depth(inner) == 0
    assert qd_ad.list_tape_snapshot_frames() == []


# ---------------------------------------------------------------------------
# AD integration: reverse consumes a restored snapshot (mujoqo euler pattern)
# ---------------------------------------------------------------------------
def _make_scale_chain():
    """Primal writes a scratch buffer from x; reverse vjp kernel consumes it."""
    x = qd.field(dtype=qd.f32, shape=N, needs_grad=True)
    y = qd.field(dtype=qd.f32, shape=(), needs_grad=True)
    buf = qd.ndarray(qd.f32, shape=N)

    @qd.kernel
    def scale(buf: qd.types.ndarray(), a: qd.f32):
        for i in x:
            buf[i] = x[i] * a
        for i in x:
            y[()] += buf[i] * buf[i]

    @qd.kernel
    def scale_vjp(buf: qd.types.ndarray(), a: qd.f32):
        # consumes buf (the scratch the forward overwrote after snapshotting)
        for i in x:
            x.grad[i] += buf[i] * a * 2.0

    return x, y, buf, scale, scale_vjp


@test_utils.test()
def test_reverse_consumes_restored_snapshot_frame_form():
    """Host vjp restores via frame.restore(): grads follow snapshot-time values."""
    x, y, buf, scale, scale_vjp = _make_scale_chain()
    frames = []

    def vjp(buf, a):  # the mujoqo euler-grad shape: restore, then consume
        frames.pop().restore()
        scale_vjp(buf, a)

    qd_ad.register_vjp(scale._primal, vjp)
    try:
        for i in range(N):
            x[i] = i + 1.0
        with qd.ad.Tape(loss=y) as tape:
            y[()] = 0
            scale(buf, 2.0)                  # buf = v1
            frames.append(tape.snapshot(buf))
            buf.fill(0.0)                    # forward overwrites (not a graph node)
            assert np.array_equal(_read(buf), np.zeros(N, dtype=np.float32))
            # wrapper channel form: name→twin dict rides a plain list (LIFO)
            channel = [{"buf": frames[-1].twins[0]}]
            scale(buf, 3.0)                  # buf = v2
            frames.append(tape.snapshot(buf))
            channel.append({"buf": frames[-1].twins[0]})
            assert qd_ad.tape_snapshot_depth(tape) == 2
        # reverse ran vjp LIFO; each call restored via its frame first
        expect = 2.0 * 3.0 * (3.0 * (np.arange(N) + 1.0)) \
            + 2.0 * 2.0 * (2.0 * (np.arange(N) + 1.0))
        assert np.allclose(x.grad.to_numpy(), expect)
        # the channel carried the per-step twins (observer/plan contract shape)
        for frame, entry in zip(frames, channel):
            assert entry["buf"] is frame.twins[0]
        assert qd_ad.tape_snapshot_depth(tape) == 0  # grad completion sweep
    finally:
        qd_ad.unregister_vjp(scale._primal)


@test_utils.test()
def test_reverse_consumes_restored_snapshot_pop_form():
    """Host vjp restores via tape.restore_snapshot() (engine-domain LIFO pop)."""
    x, y, buf, scale, scale_vjp = _make_scale_chain()
    holder = {}

    def vjp(buf, a):
        holder["tape"].restore_snapshot()
        scale_vjp(buf, a)

    qd_ad.register_vjp(scale._primal, vjp)
    try:
        for i in range(N):
            x[i] = i + 1.0
        with qd.ad.Tape(loss=y) as tape:
            y[()] = 0
            holder["tape"] = tape
            scale(buf, 2.0)
            tape.snapshot(buf)
            buf.fill(0.0)
            scale(buf, 3.0)
            tape.snapshot(buf)
            buf.fill(0.0)
        expect = 2.0 * 3.0 * (3.0 * (np.arange(N) + 1.0)) \
            + 2.0 * 2.0 * (2.0 * (np.arange(N) + 1.0))
        assert np.allclose(x.grad.to_numpy(), expect)
        assert qd_ad.tape_snapshot_depth(holder["tape"]) == 0
    finally:
        qd_ad.unregister_vjp(scale._primal)


@test_utils.test()
def test_reverse_consumes_restored_snapshot_wrapper_key_form():
    """A91④ key normalization: snapshot consume path dispatches wrapper-keyed.

    Same chain/pop-form as above, but the registration uses the bare
    ``@qd.kernel`` wrapper (``scale``) instead of ``scale._primal`` — the
    form that pre-normalization never dispatched (inner-Kernel key mismatch,
    auto-adjoint cover, mujoqo ledger §177). Sentinel hits prove the
    registered vjp (not the auto adjoint) drove the reverse.
    """
    x, y, buf, scale, scale_vjp = _make_scale_chain()
    holder = {}
    hits = []

    def vjp(buf, a):
        hits.append(1)
        holder["tape"].restore_snapshot()
        scale_vjp(buf, a)

    qd_ad.register_vjp(scale, vjp)  # wrapper form (dead key pre-normalization)
    try:
        for i in range(N):
            x[i] = i + 1.0
        with qd.ad.Tape(loss=y) as tape:
            y[()] = 0
            holder["tape"] = tape
            scale(buf, 2.0)
            tape.snapshot(buf)
            buf.fill(0.0)
            scale(buf, 3.0)
            tape.snapshot(buf)
            buf.fill(0.0)
        assert hits == [1, 1]  # registered vjp ran per call (not auto adjoint)
        expect = 2.0 * 3.0 * (3.0 * (np.arange(N) + 1.0)) \
            + 2.0 * 2.0 * (2.0 * (np.arange(N) + 1.0))
        assert np.allclose(x.grad.to_numpy(), expect)
        assert qd_ad.tape_snapshot_depth(holder["tape"]) == 0
    finally:
        qd_ad.unregister_vjp(scale)


@test_utils.test()
def test_unsnapshotted_overwrite_corrupts_reverse():
    """Without snapshot/restore the VJP reads the overwritten scratch (zero grads).

    Documents the failure mode the snapshot API closes: same chain, no
    snapshot taken — the reverse sees the forward's final overwrite (0-filled
    buffer) instead of the step's exit values.
    """
    x, y, buf, scale, scale_vjp = _make_scale_chain()
    qd_ad.register_vjp(scale._primal, scale_vjp)
    try:
        for i in range(N):
            x[i] = i + 1.0
        with qd.ad.Tape(loss=y):
            y[()] = 0
            scale(buf, 2.0)
            buf.fill(0.0)  # later "step" overwrite, never snapshotted
            scale(buf, 3.0)
            buf.fill(0.0)
        assert np.array_equal(x.grad.to_numpy(), np.zeros(N, dtype=np.float32))
    finally:
        qd_ad.unregister_vjp(scale._primal)
