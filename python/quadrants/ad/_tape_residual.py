# type: ignore

"""Tape-residual pin registry (A91 phase-1; the §4.3 single contract point).

A86 tape-replay invariant (``docs/a86-adstack-repair-plan.md`` §1): every
forward value a reverse kernel consumes must either be untouched between
forward and reverse, or be snapshotted. Invariant (i) made *explicit by
construction* is the **pin**: the residual buffer a forward kernel writes and
the reverse replay reads is held by a strong reference on the capturing
:class:`quadrants.ad.Tape` and registered in this module's pin registry for
the whole forward-to-reverse window. A pinned buffer cannot die, therefore it
cannot be recycled, rewritten-by-reuse, or handed out again by any allocator
— "未被改变" holds by construction, not by convention.

This registry is the **single contract point** shared with the GraphBuilder
campaign (``docs/backend_abstraction_and_graph_architecture_design.md``
§4.3): a GraphExec that cached buffer pointers at instantiate time validates,
before every replay launch, that its ``pinned_buffers`` are still pin-alive
*here* — one lifecycle definition, two consumers, no second lifecycle
judgement (see ``quadrants/lang/_graph_contract.py``).

Lifecycle contract (conservative over-hold, 宁多不少):

- ``Tape.hold(*arrays)`` registers pins immediately and returns a handle;
  used as a context manager (``with tape.hold(a):``) the handle releases its
  pins on exit (scoped form); used bare, the pins become *default holds*.
- Default holds release when the capture window closes: at successful
  ``Tape.grad()`` completion (unnested tapes) and at tape ``__exit__`` —
  whichever the tape usage reaches, whichever is later in effect for nested
  usage: a pin taken inside a nested tape survives until the **outermost**
  tape exits (blanket sweep at stack-empty).
- ``Tape.release(*arrays)`` (or ``handle.release()``) releases early;
  both are idempotent no-ops for anything not currently held.

Pool/allocation reality of v1 (documented honestly): the engine's device
memory pool is C++-internal and not python-reachable (no alive-query or
free-list surface in the python bindings), so v1 cannot consult allocator
liveness directly. What v1 *does* guarantee: an :class:`~quadrants.lang._ndarray.Ndarray`
returns its storage to the engine only from ``Ndarray.__del__``, so the
registry's strong references keep the storage out of the pool for the whole
pin window — pool recycling is excluded by construction for the ndarray path.
Pointer-level (allocator alive 查询) validation is the P1 RHI-adapter face of
the same contract.

Buffers are keyed by object identity with the registry itself holding the
strong reference: ids of pinned objects cannot be reused while pinned, so a
*new* allocation reusing a freed device pointer can never match a stale pin.
"""

__all__ = [
    "is_buffer_pinned",
    "list_pinned_buffers",
    "hold_buffers_on_tape",
    "release_buffers_from_tape",
    "note_tape_enter",
    "note_tape_exit",
    "sweep_tape_default_holds",
]


class _PinEntry:
    """One hold of one buffer by one owner tape (optionally via a handle)."""

    __slots__ = ("buffer", "owner", "handle")

    def __init__(self, buffer, owner, handle=None):
        self.buffer = buffer
        self.owner = owner
        self.handle = handle

    def _is_live_scoped(self):
        """True while the owning handle is an open ``with`` block.

        Open scoped holds survive the default sweeps (保守过持) — only their
        own ``__exit__``/``release`` ends them. Bare holds (never entered) and
        already-released handles are plain default holds.
        """
        return (
            self.handle is not None
            and self.handle._entered
            and not self.handle._released
        )


class _PinHandle:
    """Scoped handle returned by ``Tape.hold``; context-manager optional.

    Registration happens at ``hold`` time: the call form registers plain
    default holds; entering the handle (``with tape.hold(...)``) upgrades its
    entries to *scoped*, surviving the default sweeps until the block exits.
    ``__exit__`` (or an explicit ``release``) removes exactly the entries
    this handle created.
    """

    __slots__ = ("_entries", "_entered", "_released")

    def __init__(self, entries):
        self._entries = entries
        self._entered = False
        self._released = False

    def release(self):
        """Release this handle's pins early; idempotent."""
        if self._released:
            return
        self._released = True
        for entry in self._entries:
            _remove_entry(entry)
        self._entries = []

    def __enter__(self):
        self._entered = True
        return self

    def __exit__(self, _type, value, tb):
        self.release()
        return False


# id(buffer) -> list[_PinEntry]. The entries hold the only strong references
# needed for liveness (plus the caller's and the tape's argument tuples);
# while any entry exists the id cannot be reused by another object.
_RECORDS = {}

# Entered tapes, outermost first. Nested tapes keep their pins alive until
# this stack empties (conservative over-hold).
_TAPE_STACK = []


def _entries_for(buffer_id):
    return _RECORDS.setdefault(buffer_id, [])


def _remove_entry(entry):
    entries = _RECORDS.get(id(entry.buffer))
    if entries is None:
        return
    try:
        entries.remove(entry)
    except ValueError:
        pass
    if not entries:
        _RECORDS.pop(id(entry.buffer), None)


def hold_buffers_on_tape(tape, *buffers):
    """Register ``buffers`` as pinned by ``tape``; return a scoped handle.

    Called bare, the pins last until the tape's default sweep (``grad()``
    completion / ``__exit__``, outermost-tape conservative). Used as a
    context manager (``with tape.hold(a, b):``) the pins release on exit
    (and survive the default sweeps while the block is still open).
    """
    handle = _PinHandle([])
    entries = [_PinEntry(buffer, tape, handle) for buffer in buffers]
    handle._entries = entries
    for entry in entries:
        _entries_for(id(entry.buffer)).append(entry)
    return handle


def release_buffers_from_tape(tape, *buffers):
    """Release ``tape``'s pins on ``buffers`` early; idempotent.

    With no ``buffers``, releases every pin ``tape`` currently holds
    (both default and scoped entries owned by this tape).
    """
    if not buffers:
        for entries in list(_RECORDS.values()):
            for entry in list(entries):
                if entry.owner is tape:
                    _remove_entry(entry)
        return
    for buffer in buffers:
        for entry in list(_RECORDS.get(id(buffer), ())):
            if entry.owner is tape:
                _remove_entry(entry)


def note_tape_enter(tape):
    """Record a tape entering its capture window (lifecycle hook)."""
    _TAPE_STACK.append(tape)


def note_tape_exit(tape):
    """Record a tape leaving its capture window (lifecycle hook).

    Pins survive nested exits (保守过持); when the outermost tape leaves,
    every remaining default hold is swept — a pin never outlives the
    outermost capture window.
    """
    try:
        _TAPE_STACK.remove(tape)
    except ValueError:
        pass
    if not _TAPE_STACK:
        _sweep_all_default_holds()


def sweep_tape_default_holds(tape):
    """Release ``tape``'s default holds after a successful ``grad()``.

    Conservative: only acts when ``tape`` is the sole entered tape (not
    nested) — a nested tape's residuals may still be consumed by the
    enclosing window's reverse pass, so they over-hold until its exit. Open
    scoped holds (``with tape.hold(...)`` still running) survive here too.
    """
    if _TAPE_STACK == [tape]:
        for entries in list(_RECORDS.values()):
            for entry in list(entries):
                if entry.owner is tape and not entry._is_live_scoped():
                    _remove_entry(entry)


def _sweep_all_default_holds():
    """Blanket sweep of every default hold (outermost tape exit).

    Open scoped holds are left alive — only their own block exit ends them.
    """
    for entries in list(_RECORDS.values()):
        for entry in list(entries):
            if not entry._is_live_scoped():
                _remove_entry(entry)


def is_buffer_pinned(buffer):
    """Return whether ``buffer`` is currently pin-alive (§4.3 query point)."""
    return bool(_RECORDS.get(id(buffer)))


def list_pinned_buffers():
    """Return the distinct buffers currently pin-alive (diagnostics/tests)."""
    seen = {}
    for buffer_id, entries in _RECORDS.items():
        if entries:
            seen[buffer_id] = entries[0].buffer
    return list(seen.values())
