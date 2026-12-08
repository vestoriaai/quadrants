"""P1 repro: qd.simt.subgroup.reduce_add(vec3) rejected by codegen.

Expected (mujoqo ledger §四十七): "shuffle_down: unsupported type [Tensor (3) f32]".
Reference: the hand-written 3x scalar expansion must compile and run (this is the
semantics baseline the py-layer expansion must match bit-for-bit).

Run (GPU lock):
  flock -w 7200 /tmp/qd_gpu.lock /tmp/venv_prim/bin/python \
    _probe/p1_vec3_reduce_repro.py
"""
import traceback

import numpy as np

import quadrants as qd

qd.init(arch=qd.cuda, offline_cache=False)

N_WORLDS = 8
B = 32


@qd.kernel
def p1repro_scalar_reduce(__n0: int, inp: qd.types.ndarray(dtype=float, ndim=2), out: qd.types.ndarray(dtype=float, ndim=2)):
    # hand-written 3x scalar reduce: the semantics reference form
    qd.loop_config(block_dim=32)
    for __t in range(__n0 * 32):
        w = __t // 32
        lane = __t % 32
        for c in qd.static(range(3)):
            acc = inp[w * 32 + lane, c]
            acc = qd.simt.subgroup.reduce_add(acc)
            if lane == 0:
                out[w, c] = acc


@qd.kernel
def p1repro_vec3_reduce(__n0: int, inp: qd.types.ndarray(dtype=float, ndim=2), out: qd.types.ndarray(dtype=float, ndim=2)):
    qd.loop_config(block_dim=32)
    for __t in range(__n0 * 32):
        w = __t // 32
        lane = __t % 32
        v = qd.math.vec3(inp[w * 32 + lane, 0], inp[w * 32 + lane, 1], inp[w * 32 + lane, 2])
        s = qd.simt.subgroup.reduce_add(v)
        if lane == 0:
            for c in qd.static(range(3)):
                out[w, c] = s[c]


def main():
    np_inp = np.arange(N_WORLDS * B * 3, dtype="float32").reshape(N_WORLDS * B, 3)
    inp = qd.ndarray(float, shape=(N_WORLDS * B, 3))
    inp.from_numpy(np_inp)
    out = qd.ndarray(float, shape=(N_WORLDS, 3))

    # per-world reference sums, numpy float32 (order differs from the shuffle tree, so
    # the CPU check below only guards the vec3-vs-scalar *bit-exact* comparison, not this)
    ref_np = np_inp.reshape(N_WORLDS, B, 3).sum(axis=1)

    # 1) scalar reference form must work
    p1repro_scalar_reduce(N_WORLDS, inp, out)
    qd.sync()
    got = out.to_numpy()
    print("scalar-form reduce (world 0):", got[0], "numpy-sum:", ref_np[0])

    # 2) vec3 form: REJECTED on the pre-P1 engine (gap evidence, mujoqo ledger §四十七),
    #    accepted + bit-equal to the scalar form once the P1 py-layer expansion lands.
    err = None
    try:
        p1repro_vec3_reduce(N_WORLDS, inp, out)
        qd.sync()
    except Exception:  # noqa: BLE001
        err = traceback.format_exc()
    if err is None:
        got2 = out.to_numpy()
        same = bool((got2.view(np.uint32) == got.view(np.uint32)).all())
        print("vec3 reduce ACCEPTED (P1 expansion landed); bit-equal to scalar form:", same)
        assert same, "vec3 reduce result differs from the scalar reference"
        print("P1 probe OK: gap fixed on this build.")
        return
    lines = [l for l in err.splitlines() if "unsupported" in l.lower() or "shuffle" in l.lower()]
    print("vec3 reduce REJECTED (pre-P1 engine). key error lines:")
    for l in lines[:5]:
        print("   ", l.strip())
    assert "shuffle" in err.lower(), "rejection is not a shuffle-type rejection"
    assert "unsupported" in err.lower(), "rejection is not an unsupported-type rejection"
    print("P1 repro OK: vec3 reduce_add rejected at codegen (gap confirmed on this build).")


if __name__ == "__main__":
    main()
