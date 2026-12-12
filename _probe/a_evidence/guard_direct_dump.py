import quadrants as qd
qd.init(arch=qd.cuda, debug_dump_path="ir_dump2")

@qd.kernel
def guard_probe2(flag: qd.types.ndarray(dtype=int, ndim=0), out: qd.types.ndarray(dtype=int, ndim=1)):
    n_out = out.shape[0]
    if flag[()] == 0:
        qd.loop_config(block_dim=64)
        for i in range(n_out):
            out[i] = 1
    else:
        qd.loop_config(block_dim=64)
        for i in range(n_out):
            out[i] = 2

flag = qd.ndarray(dtype=int, shape=())
flag.fill(0)
out = qd.ndarray(dtype=int, shape=(64,))
try:
    guard_probe2(flag, out)
    qd.sync()
    print("NO-ERROR ran:", out.to_numpy()[:8])
except Exception as e:
    print("ERROR-TYPE:", type(e).__name__)
    print("MSG:", str(e)[:300])
