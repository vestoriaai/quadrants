"""E2E tests for ``qd.capture_if`` (feat/capture-if line, capture_if_development_spec.md).

Contract under test:
- eager form (no active capture window, QD_CAPTURE_IF off): host readback of
  ``condition[0]`` then run the chosen branch -- warp-aligned (the zero-host-
  sync property belongs to the captured/replay form only).
- captured form (active step_capture window + QD_CAPTURE_IF=1 + cuda): the
  branch is a device conditional-graph node; replay picks the branch from the
  DEVICE array at graph-run time (flipping the condition between launches
  flips the branch with zero host involvement).
- knob-off inside a window declines loudly without touching the window.
- failure modes: empty body rejected; type errors mirror upstream messages.
"""

import numpy as np
import pytest

import quadrants as qd
from quadrants.lang import impl

from tests.helpers import test_utils


def _prog():
    return impl.get_runtime().prog


def _on_cuda():
    return impl.current_cfg().arch == qd.cuda


@qd.kernel
def capif_touch_big(a: qd.types.ndarray(dtype=qd.i32, ndim=1)):
    a[0] = a[0] + 100


@qd.kernel
def capif_touch_small(a: qd.types.ndarray(dtype=qd.i32, ndim=1)):
    a[0] = a[0] + 7


def _capif_branches(a):
    return (lambda: capif_touch_big(a)), (lambda: capif_touch_small(a))


def _expect_conditional_graph_support():
    """CUDA conditional graph nodes need the bundled control-kernel fatbin
    (sm_86 ships first) plus a conditional-node-capable driver."""
    if not _on_cuda():
        pytest.skip("capture_if graph form is cuda-only")
    try:
        return _prog().capture_if_kernels_loaded()
    except Exception:  # pragma: no cover - older engine without the accessor
        pytest.skip("capture_if engine support missing")


@test_utils.test(arch=qd.cuda)
def test_capture_if_eager_true_false():
    """Eager form (no window, knob off): branch follows condition[0]."""
    cond = qd.ndarray(qd.i32, shape=(1,))
    a = qd.ndarray(qd.i32, shape=(1,))
    on_true, on_false = _capif_branches(a)

    a.from_numpy(np.zeros(1, dtype=np.int32))
    cond.from_numpy(np.ones(1, dtype=np.int32))
    qd.capture_if(cond, on_true=on_true, on_false=on_false)
    qd.sync()
    assert a.to_numpy()[0] == 100

    a.from_numpy(np.zeros(1, dtype=np.int32))
    cond.from_numpy(np.zeros(1, dtype=np.int32))
    qd.capture_if(cond, on_true=on_true, on_false=on_false)
    qd.sync()
    assert a.to_numpy()[0] == 7


@test_utils.test(arch=qd.cuda)
def test_capture_if_eager_single_branches():
    """Eager form with only one branch provided skips the other."""
    cond = qd.ndarray(qd.i32, shape=(1,))
    a = qd.ndarray(qd.i32, shape=(1,))
    on_true, _ = _capif_branches(a)

    a.from_numpy(np.zeros(1, dtype=np.int32))
    cond.from_numpy(np.zeros(1, dtype=np.int32))  # false -> no on_false -> no-op
    qd.capture_if(cond, on_true=on_true)
    qd.sync()
    assert a.to_numpy()[0] == 0

    cond.from_numpy(np.ones(1, dtype=np.int32))  # true -> on_true runs
    qd.capture_if(cond, on_true=on_true)
    qd.sync()
    assert a.to_numpy()[0] == 100


@test_utils.test(arch=qd.cuda)
def test_capture_if_both_none_noop():
    cond = qd.ndarray(qd.i32, shape=(1,))
    cond.from_numpy(np.ones(1, dtype=np.int32))
    # must not raise and must not touch anything
    qd.capture_if(cond)


@test_utils.test(arch=qd.cuda)
def test_capture_if_type_errors():
    cond = qd.ndarray(qd.f32, shape=(1,))
    a = qd.ndarray(qd.i32, shape=(1,))
    with pytest.raises(TypeError):
        qd.capture_if(cond, on_true=lambda: capif_touch_big(a))
    with pytest.raises(TypeError):
        qd.capture_if(cond, on_false=lambda: capif_touch_big(a))


@test_utils.test(arch=qd.cuda)
def test_capture_if_knob_off_declines_inside_window(monkeypatch):
    """QD_CAPTURE_IF off + active window: loud decline, window untouched."""
    monkeypatch.delenv("QD_CAPTURE_IF", raising=False)
    prog = _prog()
    cond = qd.ndarray(qd.i32, shape=(1,))
    a = qd.ndarray(qd.i32, shape=(1,))
    on_true, on_false = _capif_branches(a)
    a.from_numpy(np.zeros(1, dtype=np.int32))
    capif_touch_big(a)  # warm eager launch (arg scratch + pre-op semantics)

    assert prog.step_capture_begin()
    capif_touch_big(a)  # captured pre op
    with pytest.raises(RuntimeError, match="QD_CAPTURE_IF"):
        qd.capture_if(cond, on_true=on_true, on_false=on_false)
    h = prog.step_capture_end()
    assert h >= 0  # window survived the decline (not poisoned)

    prog.step_graph_launch(h)
    qd.sync()
    assert a.to_numpy()[0] == 200  # warm eager + captured pre replay only


@test_utils.test(arch=qd.cuda)
def test_capture_if_capture_replay_true_false(monkeypatch):
    """Captured form: replay picks the branch from the device array per launch."""
    monkeypatch.setenv("QD_CAPTURE_IF", "1")
    _expect_conditional_graph_support()
    prog = _prog()
    cond = qd.ndarray(qd.i32, shape=(1,))
    a = qd.ndarray(qd.i32, shape=(1,))
    on_true, on_false = _capif_branches(a)

    # warm every kernel with the exact captured args (arg-scratch contract)
    a.from_numpy(np.zeros(1, dtype=np.int32))
    cond.from_numpy(np.ones(1, dtype=np.int32))
    capif_touch_big(a)  # pre op warm
    capif_touch_small(a)  # post op warm
    capif_touch_big(a)  # on_true body warm
    capif_touch_small(a)  # on_false body warm

    assert prog.step_capture_begin()
    capif_touch_big(a)  # pre op (captured)
    qd.capture_if(cond, on_true=on_true, on_false=on_false)
    capif_touch_small(a)  # post op (captured)
    h = prog.step_capture_end()
    assert h >= 0

    # replay true: pre(+100) + branch(+100) + post(+7)
    a.from_numpy(np.zeros(1, dtype=np.int32))
    cond.from_numpy(np.ones(1, dtype=np.int32))
    prog.step_graph_launch(h)
    qd.sync()
    assert a.to_numpy()[0] == 207

    # replay false, same graph: pre(+100) + branch(+7) + post(+7)
    a.from_numpy(np.zeros(1, dtype=np.int32))
    cond.from_numpy(np.zeros(1, dtype=np.int32))
    prog.step_graph_launch(h)
    qd.sync()
    assert a.to_numpy()[0] == 114


@test_utils.test(arch=qd.cuda)
def test_capture_if_replay_relaunch_stability(monkeypatch):
    """Same graph relaunched repeatedly follows the live device condition."""
    monkeypatch.setenv("QD_CAPTURE_IF", "1")
    _expect_conditional_graph_support()
    prog = _prog()
    cond = qd.ndarray(qd.i32, shape=(1,))
    a = qd.ndarray(qd.i32, shape=(1,))
    on_true, on_false = _capif_branches(a)

    a.from_numpy(np.zeros(1, dtype=np.int32))
    cond.from_numpy(np.zeros(1, dtype=np.int32))
    capif_touch_big(a)
    capif_touch_small(a)
    capif_touch_big(a)
    capif_touch_small(a)

    assert prog.step_capture_begin()
    qd.capture_if(cond, on_true=on_true, on_false=on_false)
    h = prog.step_capture_end()
    assert h >= 0

    expected = {True: 100, False: 7}
    for i in range(4):
        flag = i % 2 == 0
        a.from_numpy(np.zeros(1, dtype=np.int32))
        cond.from_numpy(np.ones(1, dtype=np.int32) if flag else np.zeros(1, dtype=np.int32))
        prog.step_graph_launch(h)
        qd.sync()
        assert a.to_numpy()[0] == expected[flag], f"launch {i}"


@test_utils.test(arch=qd.cuda)
def test_capture_if_capture_matches_eager_bitwise(monkeypatch):
    """Capture+replay result equals the eager result for both branch states."""
    monkeypatch.setenv("QD_CAPTURE_IF", "1")
    _expect_conditional_graph_support()
    prog = _prog()
    cond = qd.ndarray(qd.i32, shape=(1,))
    a_eager = qd.ndarray(qd.i32, shape=(1,))
    a_graph = qd.ndarray(qd.i32, shape=(1,))
    on_true, on_false = _capif_branches(a_eager)
    on_true_g, on_false_g = _capif_branches(a_graph)

    for state, value in ((True, 1), (False, 0)):
        np_cond = np.array([value], dtype=np.int32)
        np_zero = np.zeros(1, dtype=np.int32)

        # eager arm
        a_eager.from_numpy(np_zero)
        cond.from_numpy(np_cond)
        qd.capture_if(cond, on_true=on_true, on_false=on_false)
        qd.sync()
        eager_out = a_eager.to_numpy().copy()

        # graph arm (warm -> reset -> capture -> replay)
        a_graph.from_numpy(np_zero)
        capif_touch_big(a_graph)
        capif_touch_small(a_graph)
        a_graph.from_numpy(np_zero)  # warm launches count; reset before replay accounting
        assert prog.step_capture_begin()
        qd.capture_if(cond, on_true=on_true_g, on_false=on_false_g)
        h = prog.step_capture_end()
        assert h >= 0
        prog.step_graph_launch(h)
        qd.sync()
        graph_out = a_graph.to_numpy()

        np.testing.assert_array_equal(eager_out, graph_out)
        assert eager_out[0] == (100 if state else 7)


@test_utils.test(arch=qd.cuda)
def test_capture_if_empty_body_rejected(monkeypatch):
    """A branch that captures nothing fails loudly; the window is recoverable."""
    monkeypatch.setenv("QD_CAPTURE_IF", "1")
    _expect_conditional_graph_support()
    prog = _prog()
    cond = qd.ndarray(qd.i32, shape=(1,))
    a = qd.ndarray(qd.i32, shape=(1,))
    a.from_numpy(np.zeros(1, dtype=np.int32))
    cond.from_numpy(np.ones(1, dtype=np.int32))

    assert prog.step_capture_begin()
    with pytest.raises(RuntimeError, match="capture_if"):
        qd.capture_if(cond, on_true=lambda: None)
    # caller contract: body failure -> abort the whole window, rerun eagerly
    prog.step_capture_abort()
    capif_touch_big(a)  # post-abort eager launches must work
    qd.sync()
    assert a.to_numpy()[0] == 100
