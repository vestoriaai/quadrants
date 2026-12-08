"""P1 acceptance: qd.simt.subgroup.reduce_add / reduce_all_add on vecN aggregates.

Checks (per spec docs/gpu_primitives_development_spec.md §P1):
1. bit-exact vs the hand-written per-component scalar reduction (uint32 compare);
2. PTX audit: shfl.sync count of the vecN form == N x the scalar form (no extra
   subgroup ops, no cross-component traffic).

Run (GPU lock):
  flock -w 7200 /tmp/qd_gpu.lock /tmp/venv_prim/bin/python \
    _probe/p1_vec_reduce_accept.py
"""
import glob
import os
import re

import numpy as np

import quadrants as qd

qd.init(arch=qd.cuda)  # default offline cache on -> ptx_cache_sm_86 populated

NW = 4
B = 32


# --- reduce_add: vecN vs hand-written scalar expansion ---------------------------------

@qd.kernel
def kernel_p1acc_vec2_add(__n0: int, inp: qd.types.ndarray(dtype=float, ndim=2), out: qd.types.ndarray(dtype=float, ndim=2)):
    qd.loop_config(block_dim=32)
    for __t in range(__n0 * 32):
        w = __t // 32
        lane = __t % 32
        v = qd.math.vec2(inp[w * 32 + lane, 0], inp[w * 32 + lane, 1])
        s = qd.simt.subgroup.reduce_add(v)
        if lane == 0:
            out[w, 0] = s[0]
            out[w, 1] = s[1]


@qd.kernel
def kernel_p1acc_scalar2_add(__n0: int, inp: qd.types.ndarray(dtype=float, ndim=2), out: qd.types.ndarray(dtype=float, ndim=2)):
    qd.loop_config(block_dim=32)
    for __t in range(__n0 * 32):
        w = __t // 32
        lane = __t % 32
        c0 = inp[w * 32 + lane, 0]
        c1 = inp[w * 32 + lane, 1]
        c0 = qd.simt.subgroup.reduce_add(c0)
        c1 = qd.simt.subgroup.reduce_add(c1)
        if lane == 0:
            out[w, 0] = c0
            out[w, 1] = c1


@qd.kernel
def kernel_p1acc_vec3_add(__n0: int, inp: qd.types.ndarray(dtype=float, ndim=2), out: qd.types.ndarray(dtype=float, ndim=2)):
    qd.loop_config(block_dim=32)
    for __t in range(__n0 * 32):
        w = __t // 32
        lane = __t % 32
        v = qd.math.vec3(inp[w * 32 + lane, 0], inp[w * 32 + lane, 1], inp[w * 32 + lane, 2])
        s = qd.simt.subgroup.reduce_add(v)
        if lane == 0:
            out[w, 0] = s[0]
            out[w, 1] = s[1]
            out[w, 2] = s[2]


@qd.kernel
def kernel_p1acc_scalar3_add(__n0: int, inp: qd.types.ndarray(dtype=float, ndim=2), out: qd.types.ndarray(dtype=float, ndim=2)):
    qd.loop_config(block_dim=32)
    for __t in range(__n0 * 32):
        w = __t // 32
        lane = __t % 32
        c0 = inp[w * 32 + lane, 0]
        c1 = inp[w * 32 + lane, 1]
        c2 = inp[w * 32 + lane, 2]
        c0 = qd.simt.subgroup.reduce_add(c0)
        c1 = qd.simt.subgroup.reduce_add(c1)
        c2 = qd.simt.subgroup.reduce_add(c2)
        if lane == 0:
            out[w, 0] = c0
            out[w, 1] = c1
            out[w, 2] = c2


@qd.kernel
def kernel_p1acc_vec4_add(__n0: int, inp: qd.types.ndarray(dtype=float, ndim=2), out: qd.types.ndarray(dtype=float, ndim=2)):
    qd.loop_config(block_dim=32)
    for __t in range(__n0 * 32):
        w = __t // 32
        lane = __t % 32
        v = qd.math.vec4(inp[w * 32 + lane, 0], inp[w * 32 + lane, 1], inp[w * 32 + lane, 2], inp[w * 32 + lane, 0] * 0.5)
        s = qd.simt.subgroup.reduce_add(v)
        if lane == 0:
            out[w, 0] = s[0]
            out[w, 1] = s[1]
            out[w, 2] = s[2]
            out[w, 3] = s[3]


@qd.kernel
def kernel_p1acc_scalar4_add(__n0: int, inp: qd.types.ndarray(dtype=float, ndim=2), out: qd.types.ndarray(dtype=float, ndim=2)):
    qd.loop_config(block_dim=32)
    for __t in range(__n0 * 32):
        w = __t // 32
        lane = __t % 32
        c0 = inp[w * 32 + lane, 0]
        c1 = inp[w * 32 + lane, 1]
        c2 = inp[w * 32 + lane, 2]
        c3 = inp[w * 32 + lane, 0] * 0.5
        c0 = qd.simt.subgroup.reduce_add(c0)
        c1 = qd.simt.subgroup.reduce_add(c1)
        c2 = qd.simt.subgroup.reduce_add(c2)
        c3 = qd.simt.subgroup.reduce_add(c3)
        if lane == 0:
            out[w, 0] = c0
            out[w, 1] = c1
            out[w, 2] = c2
            out[w, 3] = c3


# --- reduce_all_add: vec3 vs hand-written scalar expansion (every lane writes) ---------

@qd.kernel
def kernel_p1acc_vec3_all_add(__n0: int, inp: qd.types.ndarray(dtype=float, ndim=2), out: qd.types.ndarray(dtype=float, ndim=3)):
    qd.loop_config(block_dim=32)
    for __t in range(__n0 * 32):
        w = __t // 32
        lane = __t % 32
        v = qd.math.vec3(inp[w * 32 + lane, 0], inp[w * 32 + lane, 1], inp[w * 32 + lane, 2])
        s = qd.simt.subgroup.reduce_all_add(v)
        out[w, lane, 0] = s[0]
        out[w, lane, 1] = s[1]
        out[w, lane, 2] = s[2]


@qd.kernel
def kernel_p1acc_scalar3_all_add(__n0: int, inp: qd.types.ndarray(dtype=float, ndim=2), out: qd.types.ndarray(dtype=float, ndim=3)):
    qd.loop_config(block_dim=32)
    for __t in range(__n0 * 32):
        w = __t // 32
        lane = __t % 32
        c0 = inp[w * 32 + lane, 0]
        c1 = inp[w * 32 + lane, 1]
        c2 = inp[w * 32 + lane, 2]
        c0 = qd.simt.subgroup.reduce_all_add(c0)
        c1 = qd.simt.subgroup.reduce_all_add(c1)
        c2 = qd.simt.subgroup.reduce_all_add(c2)
        out[w, lane, 0] = c0
        out[w, lane, 1] = c1
        out[w, lane, 2] = c2


# --- local-matrix input form (qd.math.vec3 constructed then stored) --------------------

@qd.kernel
def kernel_p1acc_vec3_add_localvar(__n0: int, inp: qd.types.ndarray(dtype=float, ndim=2), out: qd.types.ndarray(dtype=float, ndim=2)):
    qd.loop_config(block_dim=32)
    for __t in range(__n0 * 32):
        w = __t // 32
        lane = __t % 32
        v = qd.math.vec3(0.0)
        v[0] = inp[w * 32 + lane, 0]
        v[1] = inp[w * 32 + lane, 1]
        v[2] = inp[w * 32 + lane, 2]
        s = qd.simt.subgroup.reduce_add(v)
        if lane == 0:
            out[w, 0] = s[0]
            out[w, 1] = s[1]
            out[w, 2] = s[2]


def run_pair(vec_k, scalar_k, ncomp):
    inp_np = np.random.default_rng(42).standard_normal((NW * B, ncomp)).astype("float32")
    inp = qd.ndarray(float, shape=(NW * B, ncomp))
    inp.from_numpy(inp_np)
    out_v = qd.ndarray(float, shape=(NW, ncomp))
    out_s = qd.ndarray(float, shape=(NW, ncomp))
    vec_k(NW, inp, out_v)
    scalar_k(NW, inp, out_s)
    qd.sync()
    bv = out_v.to_numpy().view(np.uint32)
    bs = out_s.to_numpy().view(np.uint32)
    return bv, bs, out_v.to_numpy()


def count_shfl(kname_base):
    """shfl.sync per .visible .entry whose name starts with kname_base.

    Returns ({entry_name: count}, cache_file) -- entry names are reported so a
    prefix collision (e.g. kernel_foo vs kernel_foo_localvar) is visible."""
    per_entry = {}
    best = None
    for f in glob.glob(os.path.expanduser("~/.cache/quadrants/qdcache/ptx_cache_sm_86/*.ptx")):
        try:
            txt = open(f, errors="ignore").read()
        except OSError:
            continue
        if kname_base not in txt:
            continue
        for m in re.finditer(r"\.visible \.entry (\S+)\(", txt):
            entry = m.group(1)
            if not entry.startswith(kname_base):
                continue
            seg = txt[m.start():]
            nxt = re.search(r"\.visible \.entry", seg[1:])
            seg = seg[: nxt.start() + 1] if nxt else seg
            per_entry[entry] = seg.count("shfl.sync")
            best = os.path.basename(f)
    return per_entry, best


def main():
    cases = [
        ("vec2/reduce_add", "kernel_p1acc_vec2_add", "kernel_p1acc_scalar2_add", 2),
        ("vec3/reduce_add", "kernel_p1acc_vec3_add", "kernel_p1acc_scalar3_add", 3),
        ("vec4/reduce_add", "kernel_p1acc_vec4_add", "kernel_p1acc_scalar4_add", 4),
    ]
    for label, kvec, kscalar, ncomp in cases:
        bv, bs, valsv = run_pair(globals()[kvec], globals()[kscalar], ncomp)
        bit_exact = bool((bv == bs).all())
        print(f"[{label}] bit-exact vs scalar expansion: {bit_exact}  sample world0 = {valsv[0]}")
        assert bit_exact, f"{label} NOT bit-exact vs hand-written scalar expansion"

    # reduce_all_add: every lane's broadcast value compared
    inp_np = np.random.default_rng(7).standard_normal((NW * B, 3)).astype("float32")
    inp = qd.ndarray(float, shape=(NW * B, 3))
    inp.from_numpy(inp_np)
    out_v = qd.ndarray(float, shape=(NW, B, 3))
    out_s = qd.ndarray(float, shape=(NW, B, 3))
    kernel_p1acc_vec3_all_add(NW, inp, out_v)
    kernel_p1acc_scalar3_all_add(NW, inp, out_s)
    qd.sync()
    bv = out_v.to_numpy().view(np.uint32)
    bs = out_s.to_numpy().view(np.uint32)
    bit_exact = bool((bv == bs).all())
    print(f"[vec3/reduce_all_add] bit-exact vs scalar expansion (all {NW * B} lanes): {bit_exact}")
    assert bit_exact, "vec3/reduce_all_add NOT bit-exact"

    # local-var construction form
    out_v2 = qd.ndarray(float, shape=(NW, 3))
    out_s2 = qd.ndarray(float, shape=(NW, 3))
    kernel_p1acc_vec3_add_localvar(NW, inp, out_v2)
    kernel_p1acc_scalar3_add(NW, inp, out_s2)
    qd.sync()
    bv2 = out_v2.to_numpy().view(np.uint32)
    bs2 = out_s2.to_numpy().view(np.uint32)
    assert bool((bv2 == bs2).all()), "vec3 reduce (local var) NOT bit-exact"
    print("[vec3/reduce_add local-var form] bit-exact vs scalar expansion: True")

    # --- PTX audit ---
    print("--- PTX audit (shfl.sync counts per entry segment) ---")
    klist = ["kernel_p1acc_vec2_add", "kernel_p1acc_scalar2_add",
             "kernel_p1acc_vec3_add", "kernel_p1acc_scalar3_add",
             "kernel_p1acc_vec4_add", "kernel_p1acc_scalar4_add",
             "kernel_p1acc_vec3_all_add", "kernel_p1acc_scalar3_all_add"]
    audit = {}
    for k in klist:
        per_entry, f = count_shfl(k)
        # take the entry exactly equal to the kernel base name if present, else
        # the unique shortest entry (task entry may carry a suffix)
        exact = per_entry.get(k)
        if exact is None and per_entry:
            shortest = min(per_entry, key=len)
            exact = per_entry[shortest]
        audit[k] = exact
        print(f"[ptx] {k}: entries={per_entry}  ({f})")
        assert exact is not None, f"no PTX entry found for {k}"
    pairs = [("kernel_p1acc_vec3_add", "kernel_p1acc_scalar3_add", 3),
             ("kernel_p1acc_vec2_add", "kernel_p1acc_scalar2_add", 2),
             ("kernel_p1acc_vec4_add", "kernel_p1acc_scalar4_add", 4),
             ("kernel_p1acc_vec3_all_add", "kernel_p1acc_scalar3_all_add", 3)]
    for kv, ks, n in pairs:
        sv, ss = audit[kv], audit[ks]
        # both kernels already reduce n components: the vec form must carry exactly
        # the same shuffle count as the hand-written scalar expansion (= n x log2(32)).
        ok = sv == ss == 5 * n
        print(f"[ptx] {kv} shfl={sv} vs {ks} shfl={ss} (expected n*5={5 * n}) -> parity: {ok}")
        assert ok, f"PTX shuffle audit failed for {kv}: {sv} / {ss} != {5 * n}"
    print("P1 acceptance OK: bit-exact + PTX shuffle-count parity on all forms.")


if __name__ == "__main__":
    main()
