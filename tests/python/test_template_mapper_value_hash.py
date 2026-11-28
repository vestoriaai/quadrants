"""perf/mapper-value-hash: TemplateMapper value-tier cache unit tests.

Covers the pre-registered acceptance gate (d) correctness boundaries:
- int 1 / True / 1.0 must NOT collide in the value cache despite Python dict semantics
  merging them (negative control included);
- freshly minted equal-value large ints and per-call bridge numpy arrays dedup to one
  value entry (the churn this line removes);
- dtype/shape/requires_grad differences must NOT dedup;
- identity semantics for quadrants Ndarray args (distinct objects never share) and the
  A86 grad-companion flip guard carry over to the value tier;
- QD_MAPPER_VALUE_HASH=0 reproduces pre-fix behavior (empty value tier).

Note on identity: ``lookup`` pre-existingly stores and returns *distinct* ``(count, key)``
outer tuples, so hit-identity is asserted against the stored entry object, not against a
previous call's return.
"""
import numpy as np
import pytest

import quadrants as qd
from quadrants.lang._kernel_specialization_mapper import (
    KernelSpecializationMapper as TemplateMapper,
    _value_slot,
)
from quadrants.lang.kernel_arguments import ArgMetadata

from tests import test_utils


def _template_mapper(n=1):
    return TemplateMapper(
        tuple(ArgMetadata(qd.template(), qd.template()) for _ in range(n)),
        tuple(range(n)),
    )


def _runtime_mapper():
    return TemplateMapper((ArgMetadata(qd.types.ndarray(), qd.types.ndarray()),), ())


@test_utils.test()
def test_value_hash_primitive_collision_negative_control():
    """int 1 / True / 1.0 are equal under Python dict semantics; the tagged value slots must not merge them."""
    # Negative control: a plain dict keyed on raw values collapses them into one entry.
    plain = {(1,): "a"}
    plain[(True,)] = "b"
    plain[(1.0,)] = "c"
    assert len(plain) == 1

    mapper = _template_mapper()
    mapper.lookup(False, (1,))
    mapper.lookup(False, (True,))
    mapper.lookup(False, (1.0,))
    # Three distinct cache slots (the whole point of the (type, value) tag form).
    assert len(mapper._mapping_cache_value) == 3
    assert len(mapper._mapping_cache) == 3  # identity tier stays per-object too
    # 1/True are interned, so their repeats hit the identity tier; content is identical
    # either way (value-tier serving of minted primitives is covered by the large-int test).
    assert mapper.lookup(False, (1,)) == mapper._mapping_cache_value[((int, 1),)]
    assert mapper.lookup(False, (True,)) == mapper._mapping_cache_value[((bool, True),)]
    assert len(mapper._mapping_cache_value) == 3


@test_utils.test()
def test_value_hash_fresh_large_ints_dedup():
    """Large ints outside CPython's -5..256 intern range are re-minted per call; equal values must dedup."""
    mapper = _template_mapper()
    first = mapper.lookup(False, (4096,))
    for _ in range(50):
        # int(str) guarantees a fresh object with the same value.
        result = mapper.lookup(False, (int("4096"),))
        assert result == first
    assert len(mapper._mapping_cache_value) == 1
    assert len(mapper._mapping_cache) == 1  # identity tier: skipped on value hits (see above)


@test_utils.test()
def test_value_hash_ext_arr_dedup_and_dtype_shape_distinction():
    """Bridge-style per-call numpy arrays dedup; dtype and shape differences must not."""
    mapper = _runtime_mapper()
    first = mapper.lookup(False, (np.ones((2, 3), dtype=np.float32),))
    for _ in range(50):
        assert mapper.lookup(False, (np.ones((2, 3), dtype=np.float32),)) == first
    assert len(mapper._mapping_cache_value) == 1

    # Distinct dtype -> distinct slot despite identical shape and equal numeric values.
    mapper.lookup(False, (np.ones((2, 3), dtype=np.int32),))
    assert len(mapper._mapping_cache_value) == 2
    # Distinct shape -> distinct slot (conservative: shape joins the descriptor even though
    # only ndim feeds the extracted features).
    mapper.lookup(False, (np.ones((3, 2), dtype=np.float32),))
    assert len(mapper._mapping_cache_value) == 3


@test_utils.test()
def test_value_hash_str_args():
    """str args cannot be weakref'd (``ReferenceType(str)`` raises), so the mapper keeps the
    pre-fix no-caching behavior; the (str, value) slot stays reserved in the descriptor set."""
    mapper = _template_mapper()
    r1 = mapper.lookup(False, ("hello",))
    r2 = mapper.lookup(False, ("".join(("hel", "lo")),))  # fresh str object, equal value
    assert r1 == r2
    assert len(mapper._mapping_cache_value) == 0  # pinned: untrackable arg -> no caching
    mapper.lookup(False, ("hellp",))
    assert len(mapper._mapping_cache) == 0


@test_utils.test()
def test_value_hash_identity_semantics_preserved():
    """quadrants Ndarray args stay identity-keyed, and the A86 grad-companion flip still misses."""
    a = qd.ndarray(dtype=qd.f32, shape=(4,))
    b = qd.ndarray(dtype=qd.f32, shape=(4,))
    mapper = _runtime_mapper()
    ra = mapper.lookup(False, (a,))
    rb = mapper.lookup(False, (b,))
    # Same spec, but distinct live objects must not share a cache slot.
    assert ra[0] == rb[0]
    assert ra is not rb
    assert len(mapper._mapping_cache_value) == 2

    # A86 guard: attaching a grad companion after the first launch must miss the value tier
    # (grad_bits region of the value hash) so needs_grad re-extracts.
    assert a.grad is None
    before = len(mapper._mapping_cache_value)
    a.grad = qd.ndarray(dtype=qd.f32, shape=(4,))
    after = mapper.lookup(False, (a,))
    assert len(mapper._mapping_cache_value) == before + 1
    assert after[1] != ra[1]  # features differ (needs_grad flipped)


@test_utils.test()
def test_value_hash_id_slot_entry_dies_with_args():
    """Entries whose value hash carries id() slots must be evicted when their args die
    (re-minted object sets, e.g. plan re-records, may not strand permanent entries)."""
    mapper = _runtime_mapper()
    arr = qd.ndarray(dtype=qd.f32, shape=(4,))
    mapper.lookup(False, (arr,))
    assert len(mapper._mapping_cache_value) == 1
    assert len(mapper._mapping_cache_value_tracker) == 1

    # The arg set is re-minted (new object): old entry evicted on death, new one registered.
    arr = qd.ndarray(dtype=qd.f32, shape=(4,))
    mapper.lookup(False, (arr,))
    assert len(mapper._mapping_cache_value) == 1
    assert len(mapper._mapping_cache_value_tracker) == 1

    # Pure-value entries (bridge-numpy ext-arr) stay permanent: bounded by the value domain.
    mapper.lookup(False, (np.ones((2, 3), dtype=np.float32),))
    assert len(mapper._mapping_cache_value) == 2
    assert len(mapper._mapping_cache_value_tracker) == 2


@test_utils.test()
def test_value_hash_torch_ext_arr():
    torch = pytest.importorskip("torch")
    mapper = _runtime_mapper()
    r1 = mapper.lookup(False, (torch.ones((2, 3), dtype=torch.float32),))
    r2 = mapper.lookup(False, (torch.zeros((2, 3), dtype=torch.float32),))
    assert r1 == r2  # same descriptor (dtype/shape/requires_grad), fresh object per call
    assert len(mapper._mapping_cache_value) == 1
    rg = torch.ones((2, 3), dtype=torch.float32, requires_grad=True)
    mapper.lookup(False, (rg,))
    assert len(mapper._mapping_cache_value) == 2  # requires_grad joins the descriptor
    assert _value_slot(rg)[0][0] is torch.Tensor  # slot form: (torch.Tensor, dtype, shape, requires_grad)


@test_utils.test()
def test_value_hash_env_gate_off_reproduces_old_behavior():
    """QD_MAPPER_VALUE_HASH=0: value tier fully inert, identity tier byte-identical to pre-fix."""
    from quadrants.lang import _kernel_specialization_mapper as tm

    mapper_on = _runtime_mapper()
    mapper_off = _runtime_mapper()
    args = [np.ones((2, 3), dtype=np.float32) for _ in range(3)]
    old_flag = tm._VALUE_HASH
    try:
        tm._VALUE_HASH = 0
        r_off_1 = mapper_off.lookup(False, (args[0],))
        r_off_2 = mapper_off.lookup(False, (args[1],))
        assert len(mapper_off._mapping_cache_value) == 0  # tier never touched
        assert len(mapper_off._mapping_cache) == 2  # pre-fix churn exactly
    finally:
        tm._VALUE_HASH = old_flag
    r_on_1 = mapper_on.lookup(False, (args[0],))
    r_on_2 = mapper_on.lookup(False, (args[1],))
    assert len(mapper_on._mapping_cache_value) == 1  # deduped
    # Gated on/off produce identical observable results.
    assert r_on_1 == r_off_1
    assert r_on_2 == r_off_2


@test_utils.test()
def test_value_hash_untrackable_args_keep_no_caching():
    """A tuple arg cannot be weakref'd: pre-fix behavior is *no caching at all* (identity tier
    disabled with a warning, per-launch re-extraction pinned by test_template_mapper_cache
    use_slots=True). The value tier must not quietly re-enable caching there."""
    mapper = _template_mapper()
    payload = (1, 2, 3)
    r1 = mapper.lookup(False, (payload,))
    r2 = mapper.lookup(False, (payload,))
    assert r1 == r2  # results identical, but...
    assert len(mapper._mapping_cache_value) == 0  # ...nothing was cached (verbatim pre-fix)
    assert len(mapper._mapping_cache) == 0
