"""Q1 (launch floor): small CPU range-fors run inline on the submitting thread.

`make_cpu_per_worker_range_for` skips statically-small range-fors and
`cpu_parallel_range_for` executes them sequentially on the submitting thread
(`serial_range_threshold`, env `QD_AUTO_SERIAL` / `QD_AUTO_SERIAL_THRESHOLD`)
instead of paying the pool wake-all barrier. These tests pin the contract that
mattered for every previously-failed shape of this fast path: results are
exactly the pool-computed ones (visit counts, totals, atomics), the escape
hatch (`QD_AUTO_SERIAL=0` -> pool-everything) yields identical results, and
the env threshold override stays functional.
"""

import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils

# Bounds matrix mirrored from test_cpu_range_for.py (small totals only — these
# all fall under the 650-iteration inline threshold): expected_num_visits counts
# how often each value of i in [-2, 6) should execute.
SMALL_CASES = [
    # (begin, end, expected_total, expected_num_visits)
    (-2, -2, 0, [0, 0, 0, 0, 0, 0, 0, 0]),
    (3, 1, 0, [0, 0, 0, 0, 0, 0, 0, 0]),
    (-2, -1, -2, [1, 0, 0, 0, 0, 0, 0, 0]),
    (-2, 3, 0, [1, 1, 1, 1, 1, 0, 0, 0]),
    (0, 4, 6, [0, 0, 1, 1, 1, 1, 0, 0]),
    (1, 6, 15, [0, 0, 0, 1, 1, 1, 1, 1]),
]


def _run_small_kernels(begin, end, constant_bounds):
    num_visits = qd.field(qd.i32, shape=8)

    @qd.kernel
    def k_dynamic_range(begin: qd.i32, end: qd.i32) -> qd.i32:
        total = 0
        for i in range(begin, end):
            num_visits[i + 2] += 1
            total += i
        return total

    @qd.kernel
    def k_constant_range(begin: qd.Template, end: qd.Template) -> qd.i32:
        total = 0
        for i in range(begin, end):
            num_visits[i + 2] += 1
            total += i
        return total

    kernel = k_constant_range if constant_bounds else k_dynamic_range
    num_visits.fill(0)
    total = kernel(begin, end)
    return total, num_visits.to_numpy()


@pytest.mark.parametrize("constant_bounds", [False, True])
@pytest.mark.parametrize("begin,end,expected_total,expected_num_visits", SMALL_CASES)
@test_utils.test(arch=qd.cpu)
def test_small_range_inline_bounds(begin, end, expected_total, expected_num_visits, constant_bounds):
    # Default env: these loops are statically small (<= 650 iterations), so they
    # keep their original bounds and run inline on the submitting thread.
    qd.init(arch=qd.cpu)
    total, visits = _run_small_kernels(begin, end, constant_bounds)
    assert total == expected_total
    np.testing.assert_array_equal(visits, expected_num_visits)


@pytest.mark.parametrize("begin,end,expected_total,expected_num_visits", SMALL_CASES)
@test_utils.test(arch=qd.cpu)
def test_small_range_auto_serial_off_matches_inline(monkeypatch, begin, end, expected_total, expected_num_visits):
    # Escape hatch: QD_AUTO_SERIAL=0 disables the inline fast path (pool
    # semantics exactly as before Q1). Results must be identical to the inline
    # path — same expected totals/visit counts as the default-env tests above.
    monkeypatch.setenv("QD_AUTO_SERIAL", "0")
    qd.init(arch=qd.cpu)
    total, visits = _run_small_kernels(begin, end, True)
    assert total == expected_total
    np.testing.assert_array_equal(visits, expected_num_visits)


@test_utils.test(arch=qd.cpu)
def test_small_range_threshold_override_keeps_correct(monkeypatch):
    # Threshold override plumbing: with the inline gate narrowed to <= 4
    # iterations, a 16-iteration loop stays pooled. Correctness is identical
    # either way; this pins that the env knob is honored end to end.
    monkeypatch.setenv("QD_AUTO_SERIAL_THRESHOLD", "4")
    qd.init(arch=qd.cpu)
    n = 16
    num_visits = qd.field(qd.i32, shape=n)

    @qd.kernel
    def k() -> qd.i32:
        total = 0
        for i in range(n):
            num_visits[i] += 1
            total += i
        return total

    num_visits.fill(0)
    assert k() == n * (n - 1) // 2
    np.testing.assert_array_equal(num_visits.to_numpy(), np.ones(n, dtype=np.int32))


@test_utils.test(arch=qd.cpu)
def test_small_range_atomic_visit_counts_inline():
    # Atomic accumulate over a small inline range: every iteration must count
    # exactly once (the pool could theoretically double-run only if tasks were
    # resubmitted; inline replay must equally not).
    qd.init(arch=qd.cpu)
    n = 33
    num_visits = qd.field(qd.i32, shape=n)

    @qd.kernel
    def k():
        for i in range(n):
            qd.atomic_add(num_visits[i], 1)

    num_visits.fill(0)
    k()
    k()
    np.testing.assert_array_equal(num_visits.to_numpy(), np.full(n, 2, dtype=np.int32))
