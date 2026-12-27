"""Custom VJP registry tests (phase 1, registry campaign; mujoqo ledger §174).

Covers: registered VJP == auto-adjoint numerically (bitwise intent, approx for
f32 accumulation-order), registry query/replace/unregister semantics, and
coexistence with the legacy python-level grad_replaced/grad_for path.
"""

import numpy as np
import pytest

import quadrants as qd
from quadrants import ad as qd_ad

from tests.helpers import test_utils


@test_utils.test()
def test_register_vjp_matches_auto_adjoint():
    """A registered analytic VJP must reproduce the auto-adjoint result."""
    N = 16

    x = qd.field(dtype=qd.f32, shape=N, needs_grad=True)
    y = qd.field(dtype=qd.f32, shape=N, needs_grad=True)

    @qd.kernel
    def scale(a: qd.f32):
        for i in y:
            y[i] = x[i] * a

    @qd.kernel
    def scale_vjp(a: qd.f32):
        # same argument convention as the auto-adjoint: consumes y.grad,
        # accumulates into x.grad
        for i in x:
            x.grad[i] += y.grad[i] * a

    a = 2.0
    for i in range(N):
        x[i] = i + 0.5

    qd_ad.register_vjp(scale, scale_vjp)
    try:
        # reference: unregistered auto-adjoint pass
        loss = qd.field(dtype=qd.f32, shape=(), needs_grad=True)

        @qd.kernel
        def reduce():
            for i in y:
                loss[()] += y[i] * y[i]

        x.grad.fill(0)
        y.grad.fill(0)
        loss[()] = 0
        with qd_ad.Tape(loss=loss):
            scale(a)
            reduce()
        xg_auto = x.grad.to_numpy().copy()

        # registered replay
        x.grad.fill(0)
        y.grad.fill(0)
        loss[()] = 0
        with qd_ad.Tape(loss=loss):
            scale(a)
            reduce()
        xg_custom = x.grad.to_numpy().copy()
    finally:
        qd_ad.unregister_vjp(scale)

    # d(Σ (a x_i)²)/dx_i = 2 a² x_i
    expect = 2.0 * a * a * (np.arange(N) + 0.5)
    assert np.allclose(xg_auto, expect, rtol=1e-5)
    assert np.allclose(xg_custom, xg_auto, rtol=1e-6)


@test_utils.test()
def test_register_vjp_takes_priority_over_grad_for():
    """A kernel-level registration wins over any python-level wrapper grad."""
    N = 8
    x = qd.field(dtype=qd.f32, shape=N, needs_grad=True)
    y = qd.field(dtype=qd.f32, shape=N, needs_grad=True)

    @qd.kernel
    def double():
        for i in y:
            y[i] = 2.0 * x[i]

    @qd.kernel
    def double_vjp():
        for i in x:
            x.grad[i] += y.grad[i] * 2.0

    qd_ad.register_vjp(double, double_vjp)
    try:
        loss = qd.field(dtype=qd.f32, shape=(), needs_grad=True)

        @qd.kernel
        def reduce():
            for i in y:
                loss[()] += y[i]

        for i in range(N):
            x[i] = 1.0
        x.grad.fill(0)
        with qd_ad.Tape(loss=loss):
            double()
            reduce()
        xg = x.grad.to_numpy()
        assert np.allclose(xg, 2.0, rtol=1e-6)
    finally:
        qd_ad.unregister_vjp(double)
    assert not qd_ad.has_custom_vjp(double)


def test_register_vjp_validation():
    """Registration argument validation and replace/unregister semantics."""

    @qd.kernel
    def dummy():
        pass

    # non-callable vjp rejected
    with pytest.raises(TypeError, match="vjp must be callable"):
        qd_ad.register_vjp(dummy, None)

    # duplicate registration rejected unless replace=True
    def vjp_ok():
        pass

    qd_ad.register_vjp(dummy, vjp_ok)
    with pytest.raises(ValueError, match="already has a custom VJP"):
        qd_ad.register_vjp(dummy, vjp_ok)
    # A91④ key normalization: the wrapper and its inner primal Kernel key the
    # SAME entry — both forms collide on the canonical key (what reverse
    # replay looks up in tape.calls)
    with pytest.raises(ValueError, match="already has a custom VJP"):
        qd_ad.register_vjp(dummy._primal, vjp_ok)
    qd_ad.register_vjp(dummy, vjp_ok, replace=True)
    assert qd_ad.has_custom_vjp(dummy)
    # the registry stores canonical keys: the wrapper unwraps to the kernel
    assert dummy._primal in qd_ad.list_registered_primals()
    assert dummy not in qd_ad.list_registered_primals()

    qd_ad.unregister_vjp(dummy._primal)  # either form unregisters the entry
    assert not qd_ad.has_custom_vjp(dummy)
    # unregister is idempotent
    qd_ad.unregister_vjp(dummy)
    # duplicate registration succeeds again after unregister
    qd_ad.register_vjp(dummy, vjp_ok)
    qd_ad.unregister_vjp(dummy)


@test_utils.test()
def test_custom_vjp_coexists_with_grad_replaced():
    """Legacy python-level grad_replaced/grad_for path stays untouched."""
    N = 8
    x = qd.field(dtype=qd.f32, shape=N, needs_grad=True)
    y = qd.field(dtype=qd.f32, shape=N, needs_grad=True)

    @qd.kernel
    def mul(a: qd.f32):
        for i in y:
            y[i] = x[i] * a

    @qd.kernel
    def mul_grad(a: qd.f32):
        for i in x:
            x.grad[i] += y.grad[i] * a

    @qd_ad.grad_replaced
    def primal(a):
        mul(a)

    @qd_ad.grad_for(primal)
    def primal_grad(a):
        mul_grad(a)

    loss = qd.field(dtype=qd.f32, shape=(), needs_grad=True)

    @qd.kernel
    def reduce():
        for i in y:
            loss[()] += y[i]

    for i in range(N):
        x[i] = 2.0
    x.grad.fill(0)
    with qd_ad.Tape(loss=loss):
        primal(3.0)
        reduce()
    assert np.allclose(x.grad.to_numpy(), 3.0, rtol=1e-6)
    # the python-level primal is not a kernel and must not appear in the
    # kernel-level registry
    assert qd_ad.list_registered_primals() == []
