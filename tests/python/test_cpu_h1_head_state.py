"""CPU head-state / H1 cross-task-promotion safety net (gate-19 companion UT).

Covers, at Python-kernel level, the semantics this repo adjudicated for
kernel-root head state inside top-level loops:

  * H1 head form (`acc = 0` before an unserialized parallel loop, `acc += 1`
    inside): every iteration must see the per-iteration init (all 1s in every
    launch, deterministic across launches). The frontend lowers `acc += 1` to
    `atomic_add(&acc, 1)` with a dead result; since the A62-narrowing in
    offload.cpp rebuild_head_state_per_iteration takes dead-result atomics
    into the per-iteration rebuild, this form is deterministic all-1s instead
    of the launch-shared monotonic 1..N (deterministic only while every
    kernel ran single-task, racy afterwards).
  * A62 observable-atomic form (`out[i] = atomic_add(ck, 1)`): the returned
    old value IS consumed, so the launch-shared promotion stays and the
    result must be the unique-id set {0..N-1} in some order.
  * H2 serialize contract (`qd.loop_config(serialize=True)`): sequential
    task semantics, monotonic 1..N carry (adjudicated R3).
  * Engine regression for the same defect class found by
    _probe/cpu_h1_pattern_scan.py: matrixfree_cg.reduce (now serialized)
    must converge to the exact diagonal-system solution.

Run: <venv>/bin/python -m pytest tests/python/test_cpu_h1_head_state.py -q
"""
import numpy as np
import pytest

import quadrants as qd

N = 64
LAUNCHES = 20


def _init_cpu():
    qd.init(arch=qd.cpu)


@pytest.fixture(scope="module", autouse=True)
def _cpu_session():
    _init_cpu()


def _launch_h1(launches: int) -> list[np.ndarray]:
    out = qd.ndarray(dtype=qd.i32, shape=(N,))
    seen = []
    for _ in range(launches):
        out.from_numpy(np.zeros(N, dtype=np.int32))
        _define_kernels.k_head_acc(out, N)
        seen.append(out.to_numpy())
    return seen


def _define_kernels():
    @qd.kernel
    def k_head_acc(out: qd.types.ndarray(dtype=int, ndim=1), __n0: int):
        acc = 0  # head: before the parallel loop
        for __t in range(__n0):
            acc += 1
            out[__t] = acc

    @qd.kernel
    def k_head_atomic_ids(out: qd.types.ndarray(dtype=int, ndim=1), __n0: int):
        ck = 0  # head counter; the atomic's old value IS consumed below
        for __t in range(__n0):
            out[__t] = qd.atomic_add(ck, 1)

    @qd.kernel
    def k_head_acc_ser(out: qd.types.ndarray(dtype=int, ndim=1), __n0: int):
        acc = 0
        qd.loop_config(serialize=True)
        for __t in range(__n0):
            acc += 1
            out[__t] = acc

    @qd.kernel
    def k_row_write(out: qd.types.ndarray(dtype=float, ndim=2), n: int):
        for e in range(n):
            for j in range(4):
                out[e, j] = e * 4.0 + j

    _define_kernels.k_head_acc = k_head_acc
    _define_kernels.k_head_atomic_ids = k_head_atomic_ids
    _define_kernels.k_head_acc_ser = k_head_acc_ser
    _define_kernels.k_row_write = k_row_write


_define_kernels()


def test_h1_head_rebuild_all_ones_deterministic():
    """H1 exposure/verification: dead-result atomic accumulator takes the
    per-iteration rebuild -- all 1s, bit-stable across launches."""
    seen = _launch_h1(LAUNCHES)
    want = np.ones(N, dtype=np.int32)
    for i, got in enumerate(seen):
        assert (got == want).all(), f"launch {i}: {got[:8]}... != all-ones"


def test_a62_observable_atomic_unique_ids():
    """Narrowing guard: when the atomic's old value IS consumed, the
    launch-shared promotion stays -- unique ids {0..N-1} in some order."""
    out = qd.ndarray(dtype=qd.i32, shape=(N,))
    out.from_numpy(np.full(N, -1, dtype=np.int32))
    _define_kernels.k_head_atomic_ids(out, N)
    got = np.sort(out.to_numpy())
    assert (got == np.arange(N, dtype=np.int32)).all(), f"{got}"


def test_serialize_head_contract_monotonic():
    """H2 (adjudicated R3): serialized head carry is sequential 1..N."""
    out = qd.ndarray(dtype=qd.i32, shape=(N,))
    out.from_numpy(np.zeros(N, dtype=np.int32))
    _define_kernels.k_head_acc_ser(out, N)
    assert (out.to_numpy() == np.arange(1, N + 1, dtype=np.int32)).all()


def test_row_write_stable_across_launches():
    """The pattern class mujoco_qd kernels use (disjoint-row ndarray writes):
    bit-stable across rapid launches at the session thread count."""
    n = 300
    out = qd.ndarray(dtype=qd.f32, shape=(n, 4))
    want = None
    for i in range(200):
        out.from_numpy(np.zeros((n, 4), dtype=np.float32))
        _define_kernels.k_row_write(out, n)
        got = out.to_numpy()
        if want is None:
            want = got
        else:
            assert (got == want).all(), f"launch {i} diverged"


def test_matrixfree_cg_diagonal_solve_reduce_serialized():
    """Engine kernel patched by the same defect class (reduce accumulator):
    CG on a 2*I system must converge to x = b/2 exactly-ish; the serialized
    reduction keeps the dot products sequential-correct."""
    import quadrants.linalg as ql

    n = 128
    b = qd.field(dtype=qd.f32, shape=(n,))
    x = qd.field(dtype=qd.f32, shape=(n,))
    b.from_numpy(np.ones(n, dtype=np.float32))
    x.from_numpy(np.zeros(n, dtype=np.float32))

    @qd.kernel
    def matvec_diag(v: qd.template(), Av: qd.template()):
        for I in v:
            Av[I] = 2.0 * v[I]

    A = ql.LinearOperator(matvec_diag)
    ql.MatrixFreeCG(A, b, x, tol=1e-6, maxiter=200, quiet=True)
    got = x.to_numpy()
    np.testing.assert_allclose(got, np.full(n, 0.5, dtype=np.float32), rtol=1e-4, atol=1e-5)
