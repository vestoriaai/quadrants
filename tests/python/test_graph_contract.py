"""GraphBuilder/GraphExec contract + launch-time pin validation gate tests.

P0 revision domain (backend 设计文档 §4/§4.3/§10.3): python Protocol surface
conformance, the ``graph_buffer_pin`` capability key truth table, the §4.3
gate semantics (alive passes / released refuses / default no-op), and the
engine wiring — a ``graph=True`` replay launch is refused while an enrolled
exec holds a dangling pin, and proceeds when pins are alive.
"""

import pytest

import quadrants as qd
from quadrants import ad as qd_ad
from quadrants.lang._graph_contract import (
    GraphBufferPinMismatchError,
    GraphBuilder,
    GraphExec,
    list_registered_pinned_graph_execs,
    register_pinned_graph_exec,
    unregister_pinned_graph_exec,
    validate_pinned_buffers,
    validate_pinned_graph_launch,
)

from tests.helpers import test_utils


class _RecordingBuilder:
    """Minimal GraphBuilder conformant double (record → freeze → instantiate)."""

    def __init__(self, buffers=()):
        self._buffers = tuple(buffers)
        self.frozen = False

    def record(self, *args, **kwargs):
        return args

    def freeze(self):
        self.frozen = True

    def instantiate(self):
        return _ReplayExec(self._buffers)


class _ReplayExec:
    """Minimal GraphExec conformant double with test-populated pinned_buffers."""

    def __init__(self, buffers=()):
        self.pinned_buffers = tuple(buffers)
        self.launched = 0

    def launch(self, *args, **kwargs):
        validate_pinned_buffers(self.pinned_buffers, context=self)
        self.launched += 1
        return self.launched

    def update(self, *args, **kwargs):
        return args

    def validate(self):
        validate_pinned_buffers(self.pinned_buffers, context=self)


# ---------------------------------------------------------------------------
# contract conformance (pure python, no device)
# ---------------------------------------------------------------------------
def test_graph_builder_protocol_conformance():
    builder = _RecordingBuilder()
    assert isinstance(builder, GraphBuilder)
    # structural: a non-conforming object fails the runtime check
    assert not isinstance(object(), GraphBuilder)


def test_graph_exec_protocol_conformance():
    exec_ = _ReplayExec()
    assert isinstance(exec_, GraphExec)
    assert not isinstance(object(), GraphExec)


def test_builder_instantiate_produces_exec():
    builder = _RecordingBuilder()
    builder.freeze()
    assert isinstance(builder.instantiate(), GraphExec)


# ---------------------------------------------------------------------------
# capability key (graph_buffer_pin, §4.3)
# ---------------------------------------------------------------------------
@test_utils.test()
def test_capability_key_graph_buffer_pin():
    """cuda/amdgpu = True (GraphExec 缓存指针形态), 其余 False."""
    arch = qd.lang.impl.current_cfg().arch
    caps = qd.lang.device.capabilities_for_arch(arch)
    if arch == qd.cuda or arch == qd.amdgpu:
        assert caps.supports_graph_buffer_pin is True
    else:
        assert caps.supports_graph_buffer_pin is False


def test_capability_key_table_x64_and_amdgpu_shapes():
    """Pure-table check without a device: x64 (cpu) arm = False; amdgpu = True."""
    from quadrants._lib import core as _qd_core

    caps = qd.lang.device.capabilities_for_arch(_qd_core.x64)
    assert caps.supports_graph_buffer_pin is False
    caps_amd = qd.lang.device.capabilities_for_arch(_qd_core.amdgpu)
    assert caps_amd.supports_graph_buffer_pin is True


# ---------------------------------------------------------------------------
# gate semantics (§4.3)
# ---------------------------------------------------------------------------
def _gate_fixture():
    a, b = object(), object()
    tape = object()
    from quadrants.ad import _tape_residual as _tr

    handle = _tr.hold_buffers_on_tape(tape, a, b)
    return a, b, handle


def test_gate_default_state_is_noop():
    assert list_registered_pinned_graph_execs() == []
    validate_pinned_graph_launch()  # must not raise


def test_gate_alive_passes_and_unregister_is_idempotent():
    a, b, handle = _gate_fixture()
    exec_ = _ReplayExec([a])
    register_pinned_graph_exec(exec_)
    try:
        assert list_registered_pinned_graph_execs() == [exec_]
        validate_pinned_graph_launch()
        exec_.launch()  # exec-side validate also consults the same registry
    finally:
        unregister_pinned_graph_exec(exec_)
        handle.release()
    unregister_pinned_graph_exec(exec_)  # idempotent
    assert list_registered_pinned_graph_execs() == []


def test_gate_refuses_after_release_and_recovers_on_repin():
    a, _, handle = _gate_fixture()
    exec_ = _ReplayExec([a])
    register_pinned_graph_exec(exec_)
    try:
        validate_pinned_graph_launch()
        handle.release()
        with pytest.raises(GraphBufferPinMismatchError):
            validate_pinned_graph_launch()
        with pytest.raises(GraphBufferPinMismatchError):
            exec_.launch()
        # register duplicate is a no-op; a fresh pin restores the launch
        register_pinned_graph_exec(exec_)
        from quadrants.ad import _tape_residual as _tr

        with _tr.hold_buffers_on_tape(object(), a):
            validate_pinned_graph_launch()
            exec_.launch()
    finally:
        unregister_pinned_graph_exec(exec_)


def test_validate_pinned_buffers_lists_all_offenders():
    a, b, handle = _gate_fixture()
    exec_ = _ReplayExec([a, b])
    register_pinned_graph_exec(exec_)
    try:
        validate_pinned_buffers([a, b])
        handle.release()
        with pytest.raises(GraphBufferPinMismatchError) as exc_info:
            validate_pinned_buffers([a, b], context=exec_)
        # both offenders named, exec context named
        assert repr(a) in str(exc_info.value) and repr(b) in str(exc_info.value)
        assert repr(exec_) in str(exc_info.value)
    finally:
        unregister_pinned_graph_exec(exec_)


def test_register_rejects_non_exec_shape():
    with pytest.raises(TypeError):
        register_pinned_graph_exec(object())


# ---------------------------------------------------------------------------
# engine wiring: graph=True replay launch funnel
# ---------------------------------------------------------------------------
@test_utils.test()
def test_kernel_launch_gate_refuses_dangling_pin():
    """graph=True launch is refused while an enrolled exec pin dangles."""
    n = 8
    x = qd.field(dtype=qd.f32, shape=n)
    y = qd.field(dtype=qd.f32, shape=n)

    @qd.kernel(graph=True)
    def two_incr():
        for i in x:
            x[i] = x[i] + 1.0
        for i in y:
            y[i] = y[i] + 2.0

    buf = qd.field(dtype=qd.f32, shape=n)
    exec_ = _ReplayExec([buf])
    from quadrants.ad import _tape_residual as _tr

    handle = _tr.hold_buffers_on_tape(object(), buf)
    register_pinned_graph_exec(exec_)
    try:
        two_incr()  # alive pin: launch proceeds (gate passes)
        handle.release()
        with pytest.raises(GraphBufferPinMismatchError):
            two_incr()  # dangling pin: launch refused before take-off
        with _tr.hold_buffers_on_tape(object(), buf):
            two_incr()  # repinned: proceeds again
    finally:
        unregister_pinned_graph_exec(exec_)
