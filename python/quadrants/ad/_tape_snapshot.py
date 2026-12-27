# type: ignore

"""Tape-domain snapshot stack (A91 phase-2; the overwrite-save contract).

A86 tape-replay invariant (``docs/a86-adstack-repair-plan.md`` §1): every
forward value a reverse kernel consumes must either be untouched between
forward and reverse, or be snapshotted. Invariant (ii)'s *overwrite-save*
form is the **snapshot**: a scratch buffer the solver overwrites step by step
(e.g. a factorization's working set) needs its *exit-of-this-step* value
preserved, because the reverse replay of this step must read exactly the
values this step produced — pin/hold (A91①) does not apply: the buffer is
legitimately rewritten after the snapshot and the twin is the only carrier of
the step's values.

Where A91① moved residual *liveness* onto the tape, A91② moves the snapshot
*lifecycle* onto the tape: the LIFO snapshot stack becomes **tape instance
state** (:meth:`quadrants.ad.Tape.snapshot` / :meth:`quadrants.ad.Tape.restore_snapshot`)
instead of a module-level dict keyed by ``id(data)``. The ``id()`` global key
is a known disease class (§173: stale entries for dead ids, cross-case
bucket pollution) — a per-tape stack dies with its tape and nested tapes are
independent by construction.

Contract:

- ``Tape.snapshot(*arrays)`` allocates same-shape/device twins (v1: fresh
  allocation per snapshot; twin pooling is a later optimization — the
  legacy QD_A84_POOL path remains available to callers that have not
  migrated), launches one device→device copy per array under a no-tape
  suppression window (copies are state saves, not graph nodes — if they
  entered the tape, a reverse replay would re-copy *post-hoc* values over
  the twins and the restore would read poisoned snapshots; A86 T=2 failure
  mode), and pushes a :class:`TapeSnapshotFrame` on the tape's LIFO stack.
  The tape holds the frames (and thereby the twins) strongly: twins cannot
  die or be recycled while a reverse may still read them.
- ``Tape.restore_snapshot()`` pops the top frame and restores (copy twins →
  arrays) in the same suppressed window; returns the popped frame (or
  ``None`` on an empty stack).
- ``TapeSnapshotFrame.restore()`` restores *this* frame without popping.
  Callers that thread snapshots through their own LIFO channel (e.g. a
  plan/replay protocol that re-pushes recorded frames) drive the pop order
  themselves and call ``frame.restore()`` — the tape stack then acts as the
  strong-reference lifetime owner, and the frames are swept when the capture
  window closes.
- Frames/twins are released when the capture window closes: after a
  successful ``grad()`` of an unnested tape, and blanket-swept when the
  outermost tape exits (nested tapes over-hold until the outermost exit,
  宁多不少 — same conservative shape as the A91① pin registry).

v1 boundaries (documented honestly): twins are freshly allocated per
snapshot (no pooling — the launch-context miss tax the legacy pool amortizes
is accepted here until the pool moves behind this API); copies are per-pair
``ndarray_to_ndarray`` launches (no segmented batching); twin allocation
failure of one array skips that array (frame carries only the surviving
pairs — the restore then restores only what was snapshotted, matching the
legacy per-array ``try/except`` semantics).

Compatibility marker: twins carry ``_qd_a84_twin = True`` — the marker the
mujoqo plan/bridge layers scan for (F-a pin/retire, DRY graph pinning).
Engine v1 twins never enter a pool, so the pool-retire half of that contract
is a structural no-op for them while the pin half keeps working unchanged.
"""

__all__ = [
    "TapeSnapshotFrame",
    "TapeSnapshotStack",
    "snapshot_on_tape",
    "restore_tape_snapshot",
    "tape_snapshot_depth",
    "list_tape_snapshot_frames",
    "sweep_tape_snapshots_after_grad",
    "sweep_tape_snapshots_on_exit",
]

import weakref as _weakref

from contextlib import contextmanager as _contextmanager

from quadrants.lang import impl as _impl


class TapeSnapshotFrame:
    """One pushed snapshot: the arrays and their twins (positionally aligned).

    ``arrays``/``twins`` are exposed so a caller-side channel (observer /
    plan protocol) can keep a name→twin mapping alive next to the frame;
    ``restore()`` is the only mutation the frame performs.
    """

    __slots__ = ("_tape", "arrays", "twins")

    def __init__(self, tape, arrays, twins):
        self._tape = tape
        self.arrays = arrays
        self.twins = twins

    def restore(self):
        """Copy twins → arrays for this frame (no stack interaction)."""
        _copy_twins_back(self.arrays, self.twins)
        return self

    def __len__(self):
        return len(self.arrays)

    def __repr__(self):
        return (f"TapeSnapshotFrame(n={len(self.arrays)}, "
                f"tape_entered={getattr(self._tape, 'entered', False)})")


class TapeSnapshotStack:
    """Per-tape LIFO of :class:`TapeSnapshotFrame` (tape instance domain).

    Created lazily on the tape by :func:`snapshot_on_tape`; the tape holds
    the stack, the stack holds the frames, the frames hold the twins — the
    whole snapshot lifecycle is unreachable from module-level state and dies
    with the tape.
    """

    __slots__ = ("_tape", "_frames")

    def __init__(self, tape):
        self._tape = tape
        self._frames = []

    def push(self, *arrays):
        """Allocate twins, copy under suppression, push a frame."""
        pairs = []
        for arr in arrays:
            try:
                pairs.append((arr, _snapshot_twin(arr)))
            except Exception:
                continue  # legacy per-array semantics: skip the un-twinnable
        frame = TapeSnapshotFrame(
            self._tape,
            tuple(arr for arr, _ in pairs),
            [twin for _, twin in pairs],
        )
        _copy_snapshot_pairs(pairs)
        self._frames.append(frame)
        return frame

    def pop_frame(self):
        """Pop the top frame (no restore); ``None`` on empty stack."""
        if self._frames:
            return self._frames.pop()
        return None

    def depth(self):
        return len(self._frames)

    def clear(self):
        """Drop every frame (twins become collectable once consumers drop them)."""
        self._frames.clear()

    def __len__(self):
        return len(self._frames)


# (weakref.ref(tape), TapeSnapshotStack) — blanket-sweep registry. Weak by
# design: the registry must never extend a tape's life; dead tapes are
# pruned on sight (their stacks died with them).
_STACKS: list = []


def _stack_for(tape):
    stack = getattr(tape, "_qd_snapshot_stack", None)
    if stack is None:
        stack = TapeSnapshotStack(tape)
        tape._qd_snapshot_stack = stack
        _STACKS.append((_weakref.ref(tape), stack))
    return stack


def snapshot_on_tape(tape, *arrays):
    """``Tape.snapshot`` body: snapshot ``arrays`` on ``tape``'s LIFO stack."""
    if not arrays:
        raise ValueError("Tape.snapshot requires at least one array")
    return _stack_for(tape).push(*arrays)


def restore_tape_snapshot(tape):
    """``Tape.restore_snapshot`` body: pop the top frame and restore it."""
    frame = _stack_for(tape).pop_frame()
    if frame is not None:
        frame.restore()
    return frame


def tape_snapshot_depth(tape):
    """Number of currently-held frames on ``tape``'s stack (diagnostics/tests)."""
    stack = getattr(tape, "_qd_snapshot_stack", None)
    return stack.depth() if stack is not None else 0


def list_tape_snapshot_frames():
    """All live frames across all tapes (diagnostics/tests; oldest first)."""
    frames = []
    for ref, stack in list(_STACKS):
        if ref() is None:
            continue
        frames.extend(stack._frames)
    return frames


def sweep_tape_snapshots_after_grad(tape):
    """Release ``tape``'s frames after a successful ``grad()`` (sole tape only).

    Nested tapes over-hold: their frames may still be consumed by the
    enclosing window's reverse pass, so they wait for the outermost exit.
    """
    from quadrants.ad._tape_residual import _TAPE_STACK

    if _TAPE_STACK == [tape]:
        _stack_for(tape).clear()


def sweep_tape_snapshots_on_exit(tape):
    """Blanket sweep when the outermost capture window closes.

    Frames of *all* live tapes are released here (nested tapes over-held
    until this point). Frames already threaded into caller-side channels
    (e.g. recorded plan events) survive through those references — sweeping
    only ends the tape-stack's strong hold.
    """
    from quadrants.ad._tape_residual import _TAPE_STACK

    if _TAPE_STACK:
        return  # nested exit: over-hold (宁多不少)
    for entry in list(_STACKS):
        ref, stack = entry
        stack.clear()
        if ref() is None:
            _STACKS.remove(entry)


@_contextmanager
def _no_tape_window():
    """Suppress tape insertion while snapshot/restore copies launch.

    Snapshot/restore are state saves, not graph nodes: if the copy kernels
    entered the tape, the reverse replay would re-execute them and overwrite
    the twins with post-hoc values — the restore would then read poisoned
    snapshots (A86 T=2 failure mode). Inside a ``grad_replaced`` boundary the
    flag is already set (save/restore keeps it net-identical); the window
    exists for call sites outside such boundaries (argument-evaluation
    points, direct ``Tape.snapshot`` users).
    """
    rt = _impl.get_runtime()
    prev = getattr(rt, "grad_replaced", False)
    rt.grad_replaced = True
    try:
        yield
    finally:
        rt.grad_replaced = prev


def _snapshot_twin(arr):
    """Allocate ``arr``'s same-shape/device twin (zero-filled, no copy).

    Mirrors the legacy caller twin shape: physical-shape allocation,
    ``_qd_layout`` propagation and the ``_qd_a84_twin`` marker (the mujoqo
    plan/bridge twin-scanner contract — see module docstring).
    """
    from quadrants.lang.field import Field

    if isinstance(arr, Field):
        raise TypeError(
            "Tape.snapshot supports ndarrays only in v1 (got Field); "
            "snapshot the underlying ndarray buffer instead"
        )
    from quadrants.lang._ndarray import ScalarNdarray
    try:
        from quadrants.lang.matrix import MatrixNdarray, VectorNdarray
    except ImportError:
        MatrixNdarray = VectorNdarray = None
    shape = getattr(arr, "_physical_shape", None) or tuple(arr.shape)
    if MatrixNdarray is not None and isinstance(arr, MatrixNdarray):
        twin = MatrixNdarray(arr.n, arr.m, arr.dtype, shape)
    elif VectorNdarray is not None and isinstance(arr, VectorNdarray):
        twin = VectorNdarray(arr.n, arr.dtype, shape)
    else:
        twin = ScalarNdarray(arr.dtype, shape)
    layout = getattr(arr, "_qd_layout", None)
    if layout is not None:
        twin._qd_layout = layout
    twin._qd_a84_twin = True  # plan/bridge twin-scanner contract marker
    return twin


def _copy_snapshot_pairs(pairs):
    """Snapshot direction: twin ← array, one launch per pair, suppressed."""
    from quadrants._kernels import ndarray_to_ndarray

    with _no_tape_window():
        for arr, twin in pairs:
            try:
                ndarray_to_ndarray(twin, arr)
            except Exception:
                continue  # legacy per-pair semantics: skip the un-copyable


def _copy_twins_back(arrays, twins):
    """Restore direction: arrays ← twins, one launch per pair, suppressed."""
    if len(arrays) != len(twins):
        return
    from quadrants._kernels import ndarray_to_ndarray

    with _no_tape_window():
        for arr, twin in zip(arrays, twins):
            try:
                ndarray_to_ndarray(arr, twin)
            except Exception:
                continue  # legacy per-pair semantics: skip the un-copyable
