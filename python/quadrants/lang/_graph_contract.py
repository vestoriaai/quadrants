# type: ignore

"""GraphBuilder / GraphExec python contract + launch-time pin validation gate.

The P0 revision domain of the backend-abstraction campaign
(``docs/backend_abstraction_and_graph_architecture_design.md`` §4, §4.3,
§10.3): a python-facing expression of the target GraphBuilder/GraphExec
contract plus the §4.3 residual-lifecycle gate — a graph replay may not take
off with a dangling pinned buffer.

Contract surface (Protocol, structural — implementations need not inherit):

- :class:`GraphBuilder` — plan IR: ``record`` → ``freeze`` → ``instantiate``.
  The existing capture paths (``graph=True`` fused-kernel graphs,
  ``step_capture`` windows) are the engine's current GraphExec producers and
  are untouched by this module; this contract is the seam they migrate onto
  in P1 (CUDA collection adapter moved to the P1 window head).
- :class:`GraphExec` — per-backend replay instance: ``launch`` / ``update`` /
  ``pinned_buffers`` / ``validate``. ``pinned_buffers`` is the weak set of
  buffers whose device pointers the compiled graph holds across launches
  (§4.3 引用登记).

Validation gate (§4.3 失配校验, the actual safety delivery of this window):

- Buffers register their liveness in the residual pin registry
  (``quadrants/ad/_tape_residual.py``) — the **single contract point** of
  §4.3; this module consumes it and never re-derives liveness.
- :func:`register_pinned_graph_exec` enrolls an exec for gate checking;
  :func:`validate_pinned_buffers` refuses any enrolled exec whose
  ``pinned_buffers`` lost pin-alive state.
- :func:`validate_pinned_graph_launch` is wired into the engine's graph
  replay launch funnel (``Kernel.launch_kernel``, ``use_graph`` branch,
  before ``prog.launch_kernel``): a dangling pin raises
  :class:`GraphBufferPinMismatchError` and the launch is refused. Default
  state (nothing enrolled) is a no-op — zero behavior difference for every
  path that does not use the contract.

v1 consumer = tests (the exec's ``pinned_buffers`` are test-populated);
mujoqo's rev-graph replay reaches ``Program::step_graph_launch`` directly
and wires this gate in its own (② pilot) window — this module exposes
:func:`validate_pinned_buffers` as its canonical entry. Pointer-level
(allocator alive 查询) validation and the CUDA GraphExec collection adapter
are the P1 faces of the same contract; v1 keys liveness on wrapper object
identity through the pin registry's strong references (id-reuse safe).
"""

from typing import Protocol, runtime_checkable

__all__ = [
    "GraphBuilder",
    "GraphExec",
    "GraphBufferPinMismatchError",
    "register_pinned_graph_exec",
    "unregister_pinned_graph_exec",
    "list_registered_pinned_graph_execs",
    "validate_pinned_buffers",
    "validate_pinned_graph_launch",
]


class GraphBufferPinMismatchError(RuntimeError):
    """A graph replay was refused: an enrolled GraphExec holds a dangling pin.

    §4.3 失配形态: a buffer whose device pointer is baked into the compiled
    graph lost its pin (released by the tape / reclaimed upstream) — the
    replay would read freed storage. The launch is refused, never silently
    repaired (evict/patch semantics land with the P1 RHI adapter).
    """


@runtime_checkable
class GraphBuilder(Protocol):
    """Plan-IR protocol: record → freeze → instantiate (§4 目标契约)."""

    def record(self, *args, **kwargs):
        """Record one launch segment into the plan (kernel/memcpy/memset 面)."""
        ...

    def freeze(self):
        """Freeze the recorded topology; after this only instantiate/patch."""
        ...

    def instantiate(self):
        """Instantiate the frozen plan into a GraphExec."""
        ...


@runtime_checkable
class GraphExec(Protocol):
    """Replay-instance protocol: launch / update / pinned_buffers / validate."""

    @property
    def pinned_buffers(self):
        """Buffers whose pointers this exec holds across launches (§4.3)."""
        ...

    def launch(self, *args, **kwargs):
        """Replay the compiled graph once."""
        ...

    def update(self, *args, **kwargs):
        """Hot-update cached parameters (cuGraphExecUpdate 同义, §4 patch)."""
        ...

    def validate(self):
        """Refuse a dangling-pin replay; see :func:`validate_pinned_buffers`."""
        ...


# Enrolled GraphExec objects (strong refs; deduped by identity). Empty by
# default — the gate below is a no-op until a consumer enrolls an exec.
_PINNED_GRAPH_EXECS = []


def register_pinned_graph_exec(graph_exec):
    """Enroll ``graph_exec`` for launch-time pin validation (§4.3).

    The object must expose ``pinned_buffers`` (the GraphExec protocol face);
    duplicate enrollment by identity is a no-op.
    """
    if not hasattr(graph_exec, "pinned_buffers"):
        raise TypeError(
            "graph_exec must expose pinned_buffers (the GraphExec protocol face)"
        )
    for existing in _PINNED_GRAPH_EXECS:
        if existing is graph_exec:
            return
    _PINNED_GRAPH_EXECS.append(graph_exec)


def unregister_pinned_graph_exec(graph_exec):
    """Remove ``graph_exec`` from the gate; a no-op if not enrolled."""
    for i, existing in enumerate(_PINNED_GRAPH_EXECS):
        if existing is graph_exec:
            del _PINNED_GRAPH_EXECS[i]
            return


def list_registered_pinned_graph_execs():
    """Return the currently enrolled execs (diagnostics/tests)."""
    return list(_PINNED_GRAPH_EXECS)


def validate_pinned_buffers(buffers, context=None):
    """Refuse if any ``buffer`` lost pin-alive state (§4.3 判据单点).

    Liveness is consulted exclusively at the residual pin registry
    (``quadrants.ad._tape_residual``) — the single contract point; this
    module never re-derives it.

    Raises:
        GraphBufferPinMismatchError: listing every buffer that is no longer
            pin-alive (the launch must be refused).
    """
    from quadrants.ad._tape_residual import is_buffer_pinned  # leaf module; lazy to dodge import cycles

    dangling = [buffer for buffer in buffers if not is_buffer_pinned(buffer)]
    if dangling:
        raise GraphBufferPinMismatchError(
            f"graph replay refused: {len(dangling)} pinned buffer(s) lost their "
            f"pin (dangling storage would be replayed)"
            + (f" [context: {context!r}]" if context is not None else "")
            + f"; offending buffers: {dangling!r}"
        )


def validate_pinned_graph_launch():
    """Gate: refuse the launch while any enrolled exec holds a dangling pin.

    Wired into the graph replay launch funnel (``Kernel.launch_kernel``,
    ``use_graph`` branch) before the engine launch call. No-op with an empty
    enrollment — the default path never enters this module's logic.
    """
    for graph_exec in list(_PINNED_GRAPH_EXECS):
        validate_pinned_buffers(graph_exec.pinned_buffers, context=graph_exec)
