import os
import sys
from functools import partial
from typing import Any, TypeAlias
from weakref import ReferenceType, WeakKeyDictionary

import numpy as np

from quadrants.lang import impl
from quadrants.lang.impl import Program
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.lang._ndarray import Ndarray
from quadrants.lang.util import is_data_oriented
from quadrants.types import ndarray_type

from .. import _warnings
from ._container_aliases import cached_get_container_alias_key
from ._kernel_specialization_mapper_hotpath import (
    _build_argument_specialization_signature,
    _primitive_types,
    _struct_nd_paths_for,
    annotation_has_final_subtree,
)
from ._kernel_types import ArgsHash
from ._optional_annotation import OPTIONAL_ABSENT

# Whether an arg of this class contributes to the args_hash ndarray-id walk in ``KernelSpecializationMapper.lookup``.
# Only the
# decision is per class; the paths themselves must stay per instance, since a @qd.data_oriented class can have a
# different attribute structure per instance (Genesis ``DataManager``).
# Weak keys avoid retaining user classes and their kernels, which can keep the runtime alive during shutdown.
_class_needs_ndarray_member_walk: WeakKeyDictionary[type, object] = WeakKeyDictionary()
_SKIP = object()
_PER_INSTANCE = object()


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


# FIFO bound for ``_mapping_cache`` / ``_mapping_cache_tracker`` (perf/launch-channel-leak). Both are keyed by argument
# identity and evicted only via weakref death of the args; a caller holding its arrays forever while minting fresh
# identities every step grows them without bound. 0 disables the cap (pre-fix behavior).
_MAPPING_CACHE_MAX = _env_int("QD_MAPPING_CACHE_MAX", 16384)

# perf/mapper-value-hash: second-tier cache ``_mapping_cache_value`` keyed by a mixed hash that keys *primitive*
# arguments (int/float/bool/str) and *external arrays* (numpy/torch) by value, everything else by identity. 0
# disables the tier entirely (verbatim pre-fix behavior).
_VALUE_HASH = _env_int("QD_MAPPER_VALUE_HASH", 1)

# Primitive classes whose instances are re-minted per call by callers (pybind attribute reads mint a fresh
# ``int`` object for values outside CPython's -5..256 intern range; 309-keys-per-probe churn in mujoqo launch
# channels before its ``_ci()`` interning fix). Keyed with the *class object itself* as tag so the Python dict
# ``1 == True == 1.0`` collision cannot merge distinct specialisations into one cache slot.
_VALUE_HASH_PRIMITIVES = frozenset({int, float, bool, str})
_np_ndarray = np.ndarray


def _value_slot(arg: Any) -> Any:
    """One ``_mapping_cache_value`` key slot: value form for primitives/external arrays, ``id()`` otherwise.

    External numpy arrays are freshly minted objects on essentially every bridge call (to_numpy/from_numpy), so
    ``id()`` keying churned one cache entry per launch. What their extraction reads off the array is only
    ``(dtype, shape[, requires_grad])`` plus the mapper-fixed annotation, so the value descriptor is a complete
    substitute. Torch tensors likewise expose ``requires_grad``. The numpy ``requires_grad`` read mirrors the
    ``getattr(arg, "requires_grad", False)`` in ``_build_argument_specialization_signature`` verbatim (ndarray has no
    ``__dict__``).
    Exact ``type()`` checks: ``bool`` is an ``int`` subclass but ``type(True) is int`` is False, and subclasses
    (IntEnum, ``np.int64``, ``nn.Parameter``) conservatively keep the identity slot.

    Returns ``(slot, tracks_lifetime)``: ``tracks_lifetime`` is True exactly when the slot is an ``id()`` one,
    i.e. the entry's validity is coupled to that object's lifetime and the value-tier tracker must weakref it.
    """
    t = type(arg)
    if t in _VALUE_HASH_PRIMITIVES:
        return (t, arg), False
    if t is _np_ndarray:
        return (_np_ndarray, arg.dtype, arg.shape, getattr(arg, "requires_grad", False)), False
    torch = sys.modules.get("torch")
    if torch is not None and t is torch.Tensor:
        return (torch.Tensor, arg.dtype, tuple(arg.shape), arg.requires_grad), False
    return id(arg), True


def _classify_disposition(arg: Any) -> object:
    """Return ``_SKIP`` (no per-call walk for this class) or ``_PER_INSTANCE``.

    ``_qd_stable_members`` promises ndarray members are never reassigned, so the walk can be skipped. It is a
    launch-time hint only and has no bearing on fastcache keys."""
    if not is_data_oriented(arg):
        return _SKIP
    if type(arg).__dict__.get("_qd_stable_members"):
        return _SKIP
    return _PER_INSTANCE


Key: TypeAlias = tuple[Any, ...]


def _destroy_callback(specialization_mapper_ref: ReferenceType["KernelSpecializationMapper"], ref: ReferenceType):
    maybe_kernel_specialization_mapper = specialization_mapper_ref()
    if maybe_kernel_specialization_mapper is not None:
        maybe_kernel_specialization_mapper._mapping_cache.clear()
        maybe_kernel_specialization_mapper._mapping_cache_value.clear()
        maybe_kernel_specialization_mapper._mapping_cache_value_tracker.clear()
        maybe_kernel_specialization_mapper._mapping_cache_tracker.clear()
        maybe_kernel_specialization_mapper._prog_weakref = None


class KernelSpecializationMapper:
    """Map argument specialization signatures to kernel-specialization identifiers."""

    def __init__(self, arguments: list[ArgMetadata], template_slot_locations: list[int]) -> None:
        self.arguments: list[ArgMetadata] = arguments
        self.num_args: int = len(arguments)
        self.template_slot_locations: list[int] = template_slot_locations
        self.mapping: dict[Key, int] = {}
        self._mapping_cache: dict[ArgsHash, tuple[int, Key]] = {}
        # perf/mapper-value-hash: value-keyed second tier. Consulted only on an identity-tier miss, so the
        # identity hit path (the common case for callers that hold their arrays) is unchanged. Serving a stored
        # ``(count, key)`` is exactly what re-extraction would produce. Entries whose hash carries ``id()`` slots
        # (non-primitive, non-external-array args) are lifetime-tracked in ``_mapping_cache_value_tracker`` and
        # evicted on arg death; pure-value hashes (all primitives/external arrays) are permanent but bounded by
        # the value domains the workload can mint. Both regimes additionally bounded by the FIFO cap below.
        self._mapping_cache_value: dict[ArgsHash, tuple[int, Key]] = {}
        self._mapping_cache_value_tracker: dict[ArgsHash, list[ReferenceType | None]] = {}
        self._mapping_cache_tracker: dict[ArgsHash, list[ReferenceType | None]] = {}
        self._prog_weakref: ReferenceType[Program] | None = None
        # Whether a Final-bearing argument disables the instance-keyed ``_mapping_cache`` (see
        # ``annotation_has_final_subtree``). Computed lazily on first ``lookup`` so its ``Final`` validation runs then.
        self._mapping_cache_disabled: bool | None = None

    def build_arguments_specialization_signature(self, raise_on_templated_floats: bool, args: tuple[Any, ...]) -> Key:
        # Optional ndarray + None gets its own key: _build_argument_specialization_signature's NdarrayType branch reads
        # .shape and raises on None.
        return tuple(
            [
                (
                    OPTIONAL_ABSENT
                    if arg is None and kernel_arg.optional and type(kernel_arg.annotation) is ndarray_type.NdarrayType
                    else _build_argument_specialization_signature(
                        raise_on_templated_floats, arg, kernel_arg.annotation, kernel_arg.name
                    )
                )
                for arg, kernel_arg in zip(args, self.arguments)
            ]
        )

    def lookup(self, raise_on_templated_floats: bool, args: tuple[Any, ...]) -> tuple[int, Key]:
        if len(args) != self.num_args:
            raise TypeError(f"{self.num_args} argument(s) needed but {len(args)} provided.")

        # Keep track of quadrants runtime to automatically clear cache if destroyed
        if self._prog_weakref is None:
            prog = impl.get_runtime().prog
            assert prog is not None
            self._prog_weakref = ReferenceType(prog, partial(_destroy_callback, ReferenceType(self)))
        else:
            # Since we already store a weak reference to quadrants program, it is much faster to use it rather than
            # paying the overhead of calling pybind11 functions (~200ns vs 5ns).
            prog = self._prog_weakref()
        assert prog is not None

        # Pre-fix reality this module still relies on for the identity hit path: hashing primitive args by
        # ``id()`` is cheap and usually stable (CPython interns -5..256). What broke is the minting case - fresh
        # large-int objects per call (pybind attribute reads) and bridge-numpy arrays per call - which the
        # ``_mapping_cache_value`` tier below absorbs only on identity misses. Avoiding extra branching here
        # keeps the identity hit path at its pre-fix speed.
        mapping_cache_tracker: list[ReferenceType | None] | None = None
        value_hash: ArgsHash | None = None
        args_hash: ArgsHash = tuple([id(arg) for arg in args])
        # A86 追踪五十一: ndarray 的 grad companion 分配状态参与缓存键。特征
        # needs_grad 按 `arg.grad is not None` 提取(见 _kernel_specialization_mapper_hotpath),
        # 而 companion 可能晚于首次 launch 才挂上(set_grad/惰性分配)—— 仅按对象
        # id 固化的 args_hash 会在状态翻转后命中旧特征编译的变体(grad-less,
        # 伴随发射被裁 → 该 kernel 的自动伴随永久丢失, REV 写入静默无效)。
        # companion 一旦分配即恒定(创建 needs_grad=True 或 set_grad), 键因此
        # 稳定; 状态翻转必然 miss 并重算特征, 生成独立 instance。
        _grad_bits = tuple(
            (a.grad is not None) for a in args if isinstance(a, Ndarray)
        )
        if _grad_bits:
            args_hash = args_hash + _grad_bits
        # A ``@qd.data_oriented`` container's member ndarrays can be reassigned between calls on the same instance
        # (``state.x = other_ndarray``), which ``id(arg)`` cannot see, so the specialization signature cache would serve
        # an entry compiled for the old dtype/ndim. Fold the reachable ndarray ids in as well.
        #
        # Only ``template_slot_locations`` is iterated: a data_oriented container can only appear at a ``qd.template()``
        # position (a typed-dataclass arg carries a dataclass type, and data_oriented classes are never dataclasses).
        #
        # PERF: the ``arg.__dict__["_qd_nd_paths"]`` lookup is inlined rather than left to ``_struct_nd_paths_for``,
        # which costs ~60ns/call at 4 template args - ~15% of this loop. The call remains for the cold-miss cases.
        nd_ids: list = []
        for i in self.template_slot_locations:
            arg = args[i]
            cls = type(arg)
            disposition = _class_needs_ndarray_member_walk.get(cls)
            if disposition is None:
                disposition = _classify_disposition(arg)
                _class_needs_ndarray_member_walk[cls] = disposition
            if disposition is _SKIP:
                continue
            try:
                paths = arg.__dict__["_qd_nd_paths"]
            except (AttributeError, KeyError):
                paths = _struct_nd_paths_for(arg)
            if not paths:
                continue
            for chain in paths:
                v = arg
                for a in chain:
                    v = getattr(v, a)
                nd_ids.append(id(v))
        if nd_ids:
            args_hash = args_hash + tuple(nd_ids)
        # A Final-bearing argument disables this cache: serving a prior ``(count, key)`` would skip
        # ``build_arguments_specialization_signature()`` and
        # its per-launch ``final_scalar_key`` revalidation. Final-free mappers are unaffected.
        cache_disabled = self._mapping_cache_disabled
        if cache_disabled is None:
            cache_disabled = self._mapping_cache_disabled = any(
                annotation_has_final_subtree(kernel_arg.annotation) for kernel_arg in self.arguments
            )

        if not cache_disabled:
            try:
                mapping_cache_tracker = self._mapping_cache_tracker[args_hash]
            except KeyError:
                pass
            if mapping_cache_tracker:
                return self._mapping_cache[args_hash]
            # Value tier: only on an identity-tier miss, so minting-fresh-identity callers (bridge-numpy arrays,
            # out-of-intern-range ints) stop paying extract + registration per launch while identity-stable
            # callers never build the value key. Must live under ``cache_disabled``: a Final-bearing mapper has
            # to revalidate every launch.
            if _VALUE_HASH:
                slots = []
                value_tracks = []  # args whose slot is an id() one; lifetime-couple the entry to them
                for arg in args:
                    slot, is_id_slot = _value_slot(arg)
                    slots.append(slot)
                    if is_id_slot:
                        value_tracks.append(arg)
                value_hash = tuple(slots)
                if _grad_bits:
                    value_hash = value_hash + _grad_bits
                if nd_ids:
                    value_hash = value_hash + tuple(nd_ids)
                try:
                    return self._mapping_cache_value[value_hash]
                except KeyError:
                    pass

        alias_key = cached_get_container_alias_key(args)
        key = self.build_arguments_specialization_signature(raise_on_templated_floats, args) + (alias_key,)
        try:
            count = self.mapping[key]
        except KeyError:
            count = self.mapping[key] = len(self.mapping)

        # Skip the store too when disabled, so the read above always misses and every launch revalidates.
        if not cache_disabled:
            # Note that it is important to prepend the cache tracker with 'None' to avoid misclassifying no argument with
            # expired cache entry caused by deallocated argument.
            mapping_cache_tracker_: list[ReferenceType | None] = [None]

            # Clear the tracker (original invalidation) and also remove the stale
            # dict entries so they do not accumulate indefinitely.
            def _evict_callback(ref, _tracker=mapping_cache_tracker_, _self=self, _hash=args_hash):
                _tracker.clear()
                _self._mapping_cache.pop(_hash, None)
                _self._mapping_cache_tracker.pop(_hash, None)

            try:
                # Note that it is necessary to handle primitive types separately because it does not make sense to use
                # these arguments to track the lifetime of the corresponding cache entry and taking weakref of primitive
                # types if forbidden anyway.
                mapping_cache_tracker_ += [
                    ReferenceType(arg, _evict_callback) for arg in args if type(arg) not in _primitive_types
                ]
                self._mapping_cache_tracker[args_hash] = mapping_cache_tracker_
                self._mapping_cache[args_hash] = (count, key)
                if _MAPPING_CACHE_MAX > 0 and len(self._mapping_cache) > _MAPPING_CACHE_MAX:
                    # FIFO bound: drop the oldest identity from both parallel dicts. A same-hash re-registration
                    # requires every old tracked arg to be dead first (ids of live objects are unique), and its
                    # tracker list no longer belongs to this cache, so no evict callback can fire on the new entry.
                    old = next(iter(self._mapping_cache))
                    self._mapping_cache.pop(old, None)
                    self._mapping_cache_tracker.pop(old, None)
                # Value-tier store, inside the try on purpose: when any arg cannot be weakref'd (composite
                # containers, DisableBit, slots-only dataclasses) the pre-fix behavior is *no caching at all* -
                # per-launch re-extraction that test_template_mapper_cache(use_slots=True) pins by counting
                # ``_extract_arg`` calls. The value tier must not quietly re-enable caching there.
                if _VALUE_HASH and value_hash is not None:
                    # Lifetime coupling: entries whose hash carries id() slots (re-minted object sets, e.g. a
                    # plan re-record replacing every arg object) must die with their objects, exactly like the
                    # identity tier - otherwise each re-mint would strand a permanent entry. Pure-value hashes
                    # (all primitives/external arrays) keep the permanent [None] tracker and are bounded by the
                    # value domains. Serving safety mirrors the identity tier: the same value hash implies the
                    # same id-slot objects, so the tracker weakrefs are precisely the args future hits rely on.
                    value_tracker_: list[ReferenceType | None] = [None]

                    def _value_evict_callback(ref, _vh=value_hash, _self=self):
                        _self._mapping_cache_value.pop(_vh, None)
                        _self._mapping_cache_value_tracker.pop(_vh, None)

                    value_tracker_ += [ReferenceType(arg, _value_evict_callback) for arg in value_tracks]
                    self._mapping_cache_value_tracker[value_hash] = value_tracker_
                    self._mapping_cache_value[value_hash] = (count, key)
                    if _MAPPING_CACHE_MAX > 0 and len(self._mapping_cache_value) > _MAPPING_CACHE_MAX:
                        # FIFO bound (same rationale as the identity tier above).
                        old = next(iter(self._mapping_cache_value))
                        self._mapping_cache_value.pop(old, None)
                        self._mapping_cache_value_tracker.pop(old, None)
            except TypeError as e:
                _warnings.warn_uncacheable_weakref(e)

        return (count, key)
