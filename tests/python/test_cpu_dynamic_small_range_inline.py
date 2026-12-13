"""Q1 wave-2: dynamic-bound small range-fors + targeted pool wake contracts.

Cut 2: `make_cpu_per_worker_range_for` stamps `cpu_per_worker_rewritten` plus
the pre-rewrite bound kinds/values, so `cpu_parallel_range_for` recovers the
true user iteration count for rewritten (dynamic-bound) kernels: totals at or
under the inline threshold (`QD_AUTO_SERIAL` / `QD_AUTO_SERIAL_THRESHOLD`,
default 650) run sequentially on the submitting thread; larger totals pool
with a desired-thread count capped at the true nonempty-chunk count.

Cut 1: `ThreadPool` grew one condition variable per slave seat; `run` wakes
exactly the invited seats (thread_id < min(desired, splits)) and only the
ones actually blocked — these tests pin that the wake choreography neither
hangs (no lost wakeup) nor changes any observable result under back-to-back
launch storms (the rod w1 pattern: 100+ small launches per step).

Results must equal the pool-computed ones for every env/shape combination;
`QD_AUTO_SERIAL=0` (pool-everything) is the semantic authority both paths are
checked against.
"""

import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils

# (begin, end, expected_total, expected_visits for i in [-2, 6))
SMALL_CASES = [
    (-2, -2, 0, [0, 0, 0, 0, 0, 0, 0, 0]),
    (3, 1, 0, [0, 0, 0, 0, 0, 0, 0, 0]),
    (-2, -1, -2, [1, 0, 0, 0, 0, 0, 0, 0]),
    (-2, 3, 0, [1, 1, 1, 1, 1, 0, 0, 0]),
    (0, 4, 6, [0, 0, 1, 1, 1, 1, 0, 0]),
    (1, 6, 15, [0, 0, 0, 1, 1, 1, 1, 1]),
]


def _run_dynamic_kernel(begin, end):
    num_visits = qd.field(qd.i32, shape=8)

    @qd.kernel
    def k_dynamic_range(begin: qd.i32, end: qd.i32) -> qd.i32:
        total = 0
        for i in range(begin, end):
            num_visits[i + 2] += 1
            total += i
        return total

    num_visits.fill(0)
    total = k_dynamic_range(begin, end)
    return total, num_visits.to_numpy()


@pytest.mark.parametrize("begin,end,expected_total,expected_num_visits", SMALL_CASES)
@test_utils.test(arch=qd.cpu)
def test_dynamic_small_range_inline_bounds(begin, end, expected_total, expected_num_visits):
    # Dynamic bounds (kernel scalar args): the per-worker rewrite runs, then
    # the runtime recovers the true total and inlines. Results must be the
    # exact pool-semantics ones.
    qd.init(arch=qd.cpu)
    total, visits = _run_dynamic_kernel(begin, end)
    assert total == expected_total
    np.testing.assert_array_equal(visits, expected_num_visits)


@pytest.mark.parametrize("begin,end,expected_total,expected_num_visits", SMALL_CASES)
@test_utils.test(arch=qd.cpu)
def test_dynamic_small_range_auto_serial_off_matches_inline(
    monkeypatch, begin, end, expected_total, expected_num_visits
):
    # Escape hatch: QD_AUTO_SERIAL=0 keeps the pool for everything; with cut 1
    # the pool then wakes only the invited seats. Results identical.
    monkeypatch.setenv("QD_AUTO_SERIAL", "0")
    qd.init(arch=qd.cpu)
    total, visits = _run_dynamic_kernel(begin, end)
    assert total == expected_total
    np.testing.assert_array_equal(visits, expected_num_visits)


@pytest.mark.parametrize("n", [651, 2000, 5000, 16385])
@test_utils.test(arch=qd.cpu)
def test_dynamic_mid_range_pool_cap(monkeypatch, n):
    # Above the inline threshold: pool with the desired-thread cap (default
    # env) vs the uncapped pool (QD_AUTO_SERIAL=0). Both must compute the
    # exact same per-element visit counts (scheduling-only difference).
    num_visits = qd.field(qd.i32, shape=n)

    @qd.kernel
    def k_dynamic(n_arg: qd.i32) -> qd.i32:
        total = 0
        for i in range(n_arg):
            qd.atomic_add(num_visits[i], 1)
            total += i
        return total

    def run() -> tuple[int, np.ndarray]:
        num_visits.fill(0)
        return k_dynamic(n), num_visits.to_numpy()

    total_capped, visits_capped = run()
    assert total_capped == n * (n - 1) // 2
    np.testing.assert_array_equal(visits_capped, np.ones(n, dtype=np.int32))

    monkeypatch.setenv("QD_AUTO_SERIAL", "0")
    qd.init(arch=qd.cpu)
    num_visits = qd.field(qd.i32, shape=n)

    @qd.kernel
    def k_dynamic_2(n_arg: qd.i32) -> qd.i32:
        total = 0
        for i in range(n_arg):
            qd.atomic_add(num_visits[i], 1)
            total += i
        return total

    total_uncapped, visits_uncapped = k_dynamic_2(n), num_visits.to_numpy()
    assert total_uncapped == total_capped
    np.testing.assert_array_equal(visits_uncapped, visits_capped)


@test_utils.test(arch=qd.cpu)
def test_dynamic_range_launch_storm_no_lost_wakeup():
    # The rod pattern: hundreds of back-to-back small dynamic launches,
    # interleaved with mid-size ones (single-slave drain + seat re-wake +
    # last-finished skip paths in the pool). Any lost wakeup deadlocks this
    # test; any work-losing schedule breaks the exact-sum checks.
    qd.init(arch=qd.cpu, cpu_max_num_threads=8)
    out = qd.field(qd.f32, shape=1024)

    @qd.kernel
    def k_small(n_arg: qd.i32, seed: qd.f32):
        for i in range(n_arg):
            out[i] = seed * float(i)

    @qd.kernel
    def k_mid(n_arg: qd.i32, seed: qd.f32):
        for i in range(n_arg):
            out[i] = out[i] + seed * float(i)

    sizes = [1, 3, 17, 64, 5, 700, 2, 129, 1024, 650]
    for rep in range(3):
        for idx, n in enumerate(sizes):
            seed = float(rep * 10 + idx)
            out.fill(0.0)
            k_small(n, seed)
            k_mid(n, seed + 1.0)
            got = out.to_numpy()[:n]
            # k_small: seed*i; k_mid adds (seed+1)*i -> (2*seed+1)*i
            want = (2.0 * seed + 1.0) * np.arange(n, dtype=np.float64)
            np.testing.assert_allclose(got.astype(np.float64), want, rtol=1e-5, atol=1e-5)


@test_utils.test(arch=qd.cpu)
def test_dynamic_shape_bound_inline(monkeypatch):
    # Dynamic bounds via external shape (the mujoqo rod form: range(x.shape[0])
    # with a handful of elements). Default env must inline; AS=0 pool must
    # produce identical results.
    def make_and_run():
        x = qd.ndarray(shape=(37,), dtype=qd.f32)
        y = qd.ndarray(shape=(37,), dtype=qd.f32)
        x.from_numpy(np.arange(37, dtype=np.float32))

        @qd.kernel
        def k_shape(x_in: qd.types.ndarray(dtype=qd.f32, ndim=1), y_out: qd.types.ndarray(dtype=qd.f32, ndim=1)):
            for i in range(x_in.shape[0]):
                y_out[i] = x_in[i] * 2.0

        k_shape(x, y)
        return y.to_numpy()

    qd.init(arch=qd.cpu)
    got_inline = make_and_run()
    np.testing.assert_array_equal(got_inline, np.arange(37, dtype=np.float32) * 2.0)

    monkeypatch.setenv("QD_AUTO_SERIAL", "0")
    qd.init(arch=qd.cpu)
    got_pool = make_and_run()
    np.testing.assert_array_equal(got_pool, got_inline)
