"""P1 acceptance (CPU backend + negative cases).

CPU: the virtual-subgroup model (group_size()==1) must keep vec reduce an identity
per component -- same py-layer expansion path, degenerate trees.
Negative: 2-D matrix aggregate gets a clear typed error (out of P1 scope), and the
message is actionable.

Run (no GPU needed):
  /tmp/venv_prim/bin/python _probe/p1_vec_reduce_cpu_and_neg.py
"""
import traceback

import numpy as np
import quadrants as qd

qd.init(arch=qd.cpu, offline_cache=False)
print("cpu group_size():", qd.simt.subgroup.group_size())


@qd.kernel
def kernel_p1cpu_vec3_add(inp: qd.types.ndarray(dtype=float, ndim=2), out: qd.types.ndarray(dtype=float, ndim=2)):
    for w in range(1):
        for lane in qd.static(range(1)):
            v = qd.math.vec3(inp[lane, 0], inp[lane, 1], inp[lane, 2])
            s = qd.simt.subgroup.reduce_add(v)
            out[w, 0] = s[0]
            out[w, 1] = s[1]
            out[w, 2] = s[2]


def main():
    inp = qd.ndarray(float, shape=(1, 3))
    inp.from_numpy(np.array([[1.25, -3.5, 9.75]], dtype="float32"))
    out = qd.ndarray(float, shape=(1, 3))
    kernel_p1cpu_vec3_add(inp, out)
    qd.sync()
    got = out.to_numpy()[0]
    print("cpu vec3 reduce_add:", got, "expected identity [1.25 -3.5 9.75]")
    assert bool((got.view(np.uint32) == np.array([1.25, -3.5, 9.75], dtype="float32").view(np.uint32)).all())

    # negative: 2-D matrix aggregate -> clear typed error
    @qd.kernel
    def kernel_p1cpu_mat_reduce(inp: qd.types.ndarray(dtype=float, ndim=2), out: qd.types.ndarray(dtype=float, ndim=1)):
        for w in range(1):
            m = qd.math.mat2(inp[w, 0], inp[w, 1], inp[w, 2], inp[w, 3])
            s = qd.simt.subgroup.reduce_add(m)
            out[w] = s[0]

    inp2 = qd.ndarray(float, shape=(1, 4))
    inp2.from_numpy(np.array([[1.0, 2.0, 3.0, 4.0]], dtype="float32"))
    out2 = qd.ndarray(float, shape=(1,))
    err = None
    try:
        kernel_p1cpu_mat_reduce(inp2, out2)
        qd.sync()
    except Exception:  # noqa: BLE001
        err = traceback.format_exc()
    assert err is not None, "2-D matrix reduce unexpectedly accepted (out of P1 scope)"
    assert "1-D vectors only" in err, f"unclear matrix rejection: {err.splitlines()[-3:]}"
    print("negative: 2-D matrix reduce rejected with clear message: OK")
    print("P1 CPU + negative acceptance OK.")


if __name__ == "__main__":
    main()
