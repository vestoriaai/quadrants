"""P1 diag: CUDA subgroup layer on dev20 .so (mujoqo-style block_dim launch)."""
import quadrants as qd

qd.init(arch=qd.cuda, offline_cache=False)
print("group_size() host query:", qd.simt.subgroup.group_size())


@qd.kernel
def p1diag_probe(__n0: int, out: qd.types.ndarray(dtype=float, ndim=2)):
    qd.loop_config(block_dim=32)
    for __t in range(__n0 * 32):
        w = __t // 32
        lane = __t % 32
        out[w, lane] = lane
        s = qd.simt.subgroup.reduce_add(qd.cast(lane, float))
        if lane == 0:
            out[w, 32] = s
        b = qd.simt.subgroup.shuffle(qd.cast(lane + 7.0, float), qd.u32(0))
        if lane == 0:
            out[w, 33] = b


NW = 2
out = qd.ndarray(float, shape=(NW, 34))
p1diag_probe(NW, out)
qd.sync()
vals = out.to_numpy()
print("invocation_id written by 32 lanes (world 0):", vals[0, :32])
print("reduce_add(lane):", vals[0, 32], "expected 496")
print("shuffle(lane+7, lane0):", vals[0, 33], "expected 7")
