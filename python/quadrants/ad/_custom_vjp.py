# type: ignore

"""Custom VJP registry for kernels (A86 invariant-(ii) made explicit).

A kernel whose primal call is registered here is replayed by
:class:`quadrants.ad.Tape` through its registered VJP (the same argument
tuple as the primal call) instead of the auto-generated adjoint kernel.

Design context (registry campaign, phase 1; mujoqo ledger §174):

- The auto reverse pass must satisfy the tape-replay invariant documented in
  ``docs/a86-adstack-repair-plan.md``: every forward value consumed by a
  reverse kernel is either untouched between forward and reverse, or
  snapshotted (adstack push). Kernels that break this invariant silently
  produce wrong adjoints while remaining perfectly valid *forward* kernels.
- A registered VJP sidesteps the invariant entirely: the primal's reverse
  pass is user-authored, so the caller owns residual lifecycle explicitly —
  residuals are buffers written by the primal forward and read by the VJP,
  passed in the primal argument tuple (invariant (ii), explicit form).
- Python-function-level custom gradients already exist
  (:func:`quadrants.ad.grad_replaced` + :func:`quadrants.ad.grad_for`);
  this registry adds *kernel-level* registration with a central, queryable
  table (needed by downstream graph-replay consumers to enumerate custom
  segments).

The registry holds strong references: kernels are module-level artifacts
created by ``@qd.kernel`` at import time, so entries live for the process
lifetime by design.
"""

__all__ = [
    "register_vjp",
    "get_custom_vjp",
    "has_custom_vjp",
    "unregister_vjp",
    "list_registered_primals",
]

# primal kernel -> vjp (kernel or host callable taking the same argument tuple)
_REGISTRY = {}


def _canonical_primal(primal):
    """A91④: registration/query key normalization.

    ``Tape.grad()`` reverse replay looks its calls up by what a launch
    actually recorded in ``tape.calls`` — for a kernel that is the inner
    primal ``Kernel`` (``callable._primal``, see ``lang/kernel_impl.py``),
    not the ``@qd.kernel`` ``QuadrantsCallable`` wrapper. A registry keyed
    by the wrapper therefore never dispatched: the auto-generated adjoint
    silently covered the miss (mathematically identical values, so gates
    stayed green — A91② engine-side observation, mujoqo ledger §177).

    Normalize every registry key to the inner primal: kernel wrappers (and
    data-oriented bound methods, same ``_primal`` wiring) unwrap; bare
    ``Kernel`` objects and ``grad_replaced`` python functions pass through
    unchanged (their ``tape.calls`` identity already matches). Both
    registration and query sides normalize, so either form registers,
    dispatches, queries and unregisters symmetrically.
    """
    inner = getattr(primal, "_primal", None)
    return primal if inner is None else inner


def register_vjp(primal, vjp, *, replace=False):
    """Register a custom VJP for a kernel.

    Once registered, :class:`quadrants.ad.Tape` replays this kernel through
    ``vjp`` (called with the identical argument tuple as the primal call)
    instead of the auto-generated adjoint.

    Args:
        primal: The primal unit — typically a kernel (the ``@qd.kernel``
            ``QuadrantsCallable`` wrapper or its inner
            :class:`~quadrants.lang.kernel_impl.Kernel`; both forms key the
            same registry entry — A91④ key normalization, since reverse
            replay looks up the inner ``Kernel`` recorded in ``tape.calls``)
            or a :func:`quadrants.ad.grad_replaced`-decorated python function
            (its recorded ``Tape.insert`` entry is what the registry lookup
            hits during reverse replay).
        vjp: The reverse kernel or host callable. It must accept the same
            argument tuple as ``primal``; it consumes the output-adjoint
            fields (``y.grad``) and accumulates into the input-adjoint fields
            (``x.grad``), mirroring the calling convention of the
            auto-generated adjoint (``primal.grad``).
        replace: Allow replacing an existing registration for ``primal``.

    Raises:
        TypeError: If ``primal`` is not hashable or ``vjp`` is not callable.
        ValueError: If ``primal`` already has a registration and ``replace``
            is False.

    Example::

        >>> @qd.kernel
        >>> def scale(x: qd.template(), y: qd.template(), a: qd.f32):
        >>>     for I in qd.grouped(y):
        >>>         y[I] = x[I] * a
        >>>
        >>> @qd.kernel
        >>> def scale_vjp(x: qd.template(), y: qd.template(), a: qd.f32):
        >>>     for I in qd.grouped(y):
        >>>         x.grad[I] += y.grad[I] * a
        >>>
        >>> qd.ad.register_vjp(scale, scale_vjp)
    """
    if vjp is None or not callable(vjp):
        raise TypeError("vjp must be callable (a kernel or a host function)")
    primal = _canonical_primal(primal)
    try:
        hash(primal)
    except TypeError as e:
        raise TypeError("primal must be hashable (a kernel object)") from e
    if primal in _REGISTRY and not replace:
        raise ValueError(
            f"primal {getattr(primal, '__name__', primal)!r} already has a custom VJP; "
            "pass replace=True to override it explicitly"
        )
    _REGISTRY[primal] = vjp


def get_custom_vjp(primal):
    """Return the registered VJP for ``primal``, or None if unregistered.

    This is the single query point consumed by ``Tape.grad()`` during the
    reverse replay.
    """
    try:
        return _REGISTRY.get(_canonical_primal(primal))
    except TypeError:  # unhashable callables never register, never match
        return None


def has_custom_vjp(primal):
    """Return whether ``primal`` has a registered custom VJP."""
    return get_custom_vjp(primal) is not None


def unregister_vjp(primal):
    """Remove the registration for ``primal``; a no-op if absent."""
    _REGISTRY.pop(_canonical_primal(primal), None)


def list_registered_primals():
    """Return the list of currently registered primal kernels."""
    return list(_REGISTRY.keys())
