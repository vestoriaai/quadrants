"""Tape-residual pin registry tests (A91 phase-1; §4.3 single contract point).

Covers: hold keeps a residual buffer alive through the reverse read, default
release at grad/exit, scoped (context-manager) release, nested-tape
conservative over-hold until the outermost exit, release idempotence, and the
zero-difference of the un-held path. Engine cases run on every available arch
(x64 + cuda) via ``test_utils.test()``; pure-registry semantics run without
any device.
"""

import gc

import numpy as np

import quadrants as qd
from quadrants import ad as qd_ad
from quadrants.ad import _tape_residual as _tr

from tests.helpers import test_utils


def _make_scale_chain():
    """Primal kernel writes a residual buffer from x; vjp reads it back."""
    N = 16
    x = qd.field(dtype=qd.f32, shape=N, needs_grad=True)
    y = qd.field(dtype=qd.f32, shape=(), needs_grad=True)
    residual = qd.field(dtype=qd.f32, shape=N, needs_grad=True)

    @qd.kernel
    def scale(a: qd.f32):
        for i in residual:
            residual[i] = x[i] * a
        for i in residual:
            y[()] += residual[i] * residual[i]

    @qd.kernel
    def scale_vjp(a: qd.f32):
        # consumes the residual buffer written by the primal forward
        for i in x:
            x.grad[i] += residual[i] * a * 2.0

    return x, y, residual, scale, scale_vjp, N


# ---------------------------------------------------------------------------
# pure-registry semantics (no device, no kernel)
# ---------------------------------------------------------------------------
def test_registry_hold_scoped_and_default_forms():
    """hold registers at call time; only the scoped form releases on exit."""
    a, b = object(), object()
    tape = object()  # registry is owner-identity based, no real Tape needed
    assert _tr.list_pinned_buffers() == []

    assert not _tr.is_buffer_pinned(a)
    handle = _tr.hold_buffers_on_tape(tape, a, b)
    assert _tr.is_buffer_pinned(a) and _tr.is_buffer_pinned(b)

    handle.release()
    assert not _tr.is_buffer_pinned(a) and not _tr.is_buffer_pinned(b)

    # scoped form: releases on with-exit
    with _tr.hold_buffers_on_tape(tape, a):
        assert _tr.is_buffer_pinned(a)
    assert not _tr.is_buffer_pinned(a)


def test_registry_nested_tapes_over_hold():
    """Pins survive nested exits; the outermost exit sweeps everything."""
    outer, inner = object(), object()
    tape_a, tape_b = object(), object()
    buf = object()

    _tr.note_tape_enter(tape_a)
    _tr.note_tape_enter(tape_b)
    _tr.hold_buffers_on_tape(tape_b, buf)
    _tr.note_tape_exit(tape_b)  # nested exit: over-hold
    assert _tr.is_buffer_pinned(buf)
    _tr.note_tape_exit(tape_a)  # outermost exit: blanket sweep
    assert not _tr.is_buffer_pinned(buf)


def test_registry_default_hold_sweeps_only_unnested():
    """sweep after grad acts only for the sole (unnested) entered tape."""
    tape_a, tape_b = object(), object()
    buf = object()

    _tr.note_tape_enter(tape_a)
    _tr.note_tape_enter(tape_b)
    _tr.hold_buffers_on_tape(tape_b, buf)
    _tr.sweep_tape_default_holds(tape_b)  # nested: must not release
    assert _tr.is_buffer_pinned(buf)
    _tr.note_tape_exit(tape_b)
    _tr.note_tape_exit(tape_a)


def test_registry_open_scoped_hold_survives_default_sweeps():
    """A still-open `with tape.hold(...)` survives grad/exit sweeps."""
    tape = object()
    buf = object()

    _tr.note_tape_enter(tape)
    handle = _tr.hold_buffers_on_tape(tape, buf)
    with handle:
        _tr.sweep_tape_default_holds(tape)  # grad-end sweep: scoped survives
        assert _tr.is_buffer_pinned(buf)
        _tr.note_tape_exit(tape)  # outermost exit blanket sweep
        assert _tr.is_buffer_pinned(buf)
    assert not _tr.is_buffer_pinned(buf)  # block exit ends the scoped hold


def test_registry_identity_keying_is_reuse_safe():
    """A new object never matches a stale pin (id reuse cannot false-positive)."""
    tape = object()
    buf = _tr  # any hashable-by-identity live object works
    with _tr.hold_buffers_on_tape(tape, buf):
        assert _tr.is_buffer_pinned(buf)
        pinned = _tr.list_pinned_buffers()
        assert pinned == [buf]
    assert not _tr.is_buffer_pinned(buf)


# ---------------------------------------------------------------------------
# engine cases (x64 + cuda)
# ---------------------------------------------------------------------------
@test_utils.test()
def test_hold_keeps_buffer_alive_until_reverse_read():
    """A held residual survives (strong-ref pin) until reverse consumes it."""
    x, y, residual, scale, scale_vjp, N = _make_scale_chain()
    a = 2.0
    qd_ad.register_vjp(scale, scale_vjp)
    try:
        for i in range(N):
            x[i] = i + 0.5
        with qd.ad.Tape(loss=y) as tape:
            y[()] = 0
            scale(a)
            assert not qd_ad.is_buffer_pinned(residual)
            tape.hold(residual)
            assert qd_ad.is_buffer_pinned(residual)
            # drop the caller's reference and collect: the fact that the
            # registry still hands the buffer back proves its strong ref
            # carried the object (and its storage) across the gc cycle
            del residual
            gc.collect()
            witness = qd_ad.list_pinned_buffers()
            assert len(witness) == 1
        expect = 2.0 * a * (np.arange(N) + 0.5) * 2.0
        assert np.allclose(x.grad.to_numpy(), expect)
        assert not qd_ad.is_buffer_pinned(witness[0])
        assert qd_ad.list_pinned_buffers() == []
    finally:
        qd_ad.unregister_vjp(scale)


@test_utils.test()
def test_register_vjp_wrapper_key_normally_dispatches():
    """A91④ key normalization: wrapper-keyed registration dispatches for real.

    Reverse replay looks up the inner ``Kernel`` recorded in ``tape.calls``;
    pre-normalization a wrapper-keyed entry never matched and the
    auto-generated adjoint silently covered it (same values, gate-invisible —
    A91② engine-side observation, mujoqo ledger §177). A host sentinel vjp
    makes dispatch observable: fallback leaves the sentinel unset.
    """
    x, y, residual, scale, scale_vjp, N = _make_scale_chain()
    a = 2.0
    hits = []

    def vjp(a):  # same argument tuple as the primal call
        hits.append(1)
        scale_vjp(a)

    qd_ad.register_vjp(scale, vjp)  # wrapper form (dead key pre-normalization)
    try:
        assert qd_ad.has_custom_vjp(scale)  # cross-form query resolves too
        assert qd_ad.has_custom_vjp(scale._primal)
        for i in range(N):
            x[i] = i + 0.5
        with qd.ad.Tape(loss=y):
            y[()] = 0
            scale(a)
        assert hits == [1]  # registered vjp ran (not the auto adjoint)
        expect = 2.0 * a * (np.arange(N) + 0.5) * 2.0
        assert np.allclose(x.grad.to_numpy(), expect)
    finally:
        qd_ad.unregister_vjp(scale)  # wrapper form unregisters the same entry
    assert not qd_ad.has_custom_vjp(scale._primal)
    assert qd_ad.get_custom_vjp(scale._primal) is None


@test_utils.test()
def test_grad_completion_releases_default_holds():
    """Default holds (bare ``tape.hold``) release once grad has completed."""
    x, y, residual, scale, scale_vjp, N = _make_scale_chain()
    a = 2.0
    qd_ad.register_vjp(scale, scale_vjp)
    try:
        for i in range(N):
            x[i] = i + 0.5
        with qd.ad.Tape(loss=y) as tape:
            y[()] = 0
            scale(a)
            tape.hold(residual)
            assert qd_ad.is_buffer_pinned(residual)
        # loss-form tape: grad() runs inside __exit__; default holds released
        assert not qd_ad.is_buffer_pinned(residual)
        assert qd_ad.list_pinned_buffers() == []
    finally:
        qd_ad.unregister_vjp(scale)


@test_utils.test()
def test_scoped_context_exit_releases_early():
    """``with tape.hold(...)`` releases on block exit, tape still active."""
    x, y, residual, scale, _, N = _make_scale_chain()
    with qd.ad.Tape(loss=y) as tape:
        y[()] = 0
        with tape.hold(residual):
            assert qd_ad.is_buffer_pinned(residual)
        assert not qd_ad.is_buffer_pinned(residual)
        scale(2.0)


@test_utils.test()
def test_nested_tape_holds_until_outermost_exit():
    """Pins taken in a nested tape survive its exit; outermost exit sweeps."""
    x = qd.field(dtype=qd.f32, shape=4, needs_grad=True)
    y_outer = qd.field(dtype=qd.f32, shape=(), needs_grad=True)
    y_inner = qd.field(dtype=qd.f32, shape=(), needs_grad=True)
    residual = qd.field(dtype=qd.f32, shape=4, needs_grad=False)

    @qd.kernel
    def fwd_outer():
        for i in x:
            y_outer[()] += x[i]

    @qd.kernel
    def fwd_inner():
        for i in residual:
            y_inner[()] += residual[i] * 3.0

    for i in range(4):
        x[i] = i + 1.0
        residual[i] = i + 2.0

    with qd.ad.Tape(loss=y_outer) as outer:
        y_outer[()] = 0
        fwd_outer()
        with qd.ad.Tape(loss=y_inner) as inner:
            y_inner[()] = 0
            fwd_inner()
            inner.hold(residual)
            assert qd_ad.is_buffer_pinned(residual)
        # inner exited (its grad ran): nested -> conservative over-hold
        assert qd_ad.is_buffer_pinned(residual)
    # outermost exit: blanket sweep
    assert not qd_ad.is_buffer_pinned(residual)


@test_utils.test()
def test_release_is_idempotent():
    """release (tape form and handle form) is a no-op on absent pins."""
    x = qd.field(dtype=qd.f32, shape=4)
    y = qd.field(dtype=qd.f32, shape=(), needs_grad=True)

    @qd.kernel
    def fill():
        for i in x:
            x[i] = 1.0
        y[()] += x[0]

    with qd.ad.Tape(loss=y) as tape:
        y[()] = 0
        # releasing a never-held buffer: no-op, no raise
        tape.release(x)
        h = tape.hold(x)
        h.release()
        h.release()  # idempotent
        assert not qd_ad.is_buffer_pinned(x)
        tape.hold(x)
        tape.release(x)
        tape.release(x)  # idempotent
        assert not qd_ad.is_buffer_pinned(x)
        tape.release()  # blanket form on empty registry: no-op
        fill()
    assert not qd_ad.is_buffer_pinned(x)


@test_utils.test()
def test_unheld_path_zero_difference():
    """No hold: registry stays empty and the AD chain is untouched."""
    assert qd_ad.list_pinned_buffers() == []
    x, y, residual, scale, _, N = _make_scale_chain()
    a = 2.0
    for i in range(N):
        x[i] = i + 0.5
    with qd.ad.Tape(loss=y):
        y[()] = 0
        scale(a)
    # d(sum residual^2)/dx_i = 2 a^2 x_i
    expect = 2.0 * a * a * (np.arange(N) + 0.5)
    assert np.allclose(x.grad.to_numpy(), expect)
    assert qd_ad.list_pinned_buffers() == []


@test_utils.test()
def test_hold_multiple_buffers_and_owners():
    """Multiple buffers and multiple owner tapes are tracked independently."""
    x = qd.field(dtype=qd.f32, shape=4)
    z = qd.field(dtype=qd.f32, shape=4)
    y1 = qd.field(dtype=qd.f32, shape=(), needs_grad=True)
    y2 = qd.field(dtype=qd.f32, shape=(), needs_grad=True)

    @qd.kernel
    def fill1():
        for i in x:
            x[i] = 1.0
        y1[()] += x[0]

    @qd.kernel
    def fill2():
        for i in z:
            z[i] = 2.0
        y2[()] += z[0]

    with qd.ad.Tape(loss=y1) as tape1:
        y1[()] = 0
        tape1.hold(x, z)
        assert qd_ad.is_buffer_pinned(x) and qd_ad.is_buffer_pinned(z)
        with qd.ad.Tape(loss=y2) as tape2:
            y2[()] = 0
            tape2.hold(z)
            tape1.release(x)
            assert not qd_ad.is_buffer_pinned(x)
            assert qd_ad.is_buffer_pinned(z)
        # tape2 exited nested; tape1's pin on z survives
        assert qd_ad.is_buffer_pinned(z)
        fill1()
        fill2()
    assert qd_ad.list_pinned_buffers() == []
