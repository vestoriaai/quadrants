"""k_mathdx_warpbench.py — D-B1 测速: warp tile_cholesky_solve @ mathdx 管线
(mujoco_warp 生产同构, BS=35/48, nw=4096, real humanoid M27 SPD).

per-launch 墙钟 = M5 census 同单位(对照 coop_rl 0.226 / M5 锚 0.1299)。
"""
import os
import sys
import time

import numpy as np
import warp as wp

BS = int(sys.argv[1]) if len(sys.argv) > 1 else 35
NW = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
B2 = BS * BS
REP = int(sys.argv[3]) if len(sys.argv) > 3 else 50
PREC = sys.argv[4] if len(sys.argv) > 4 else "f32"  # f32 | f64
DTYPE = wp.float32 if PREC == "f32" else wp.float64
DNP = np.float32 if PREC == "f32" else np.float64

wp.init()
dev = wp.get_cuda_device(0)
print(f"[bench] arch={dev.arch} BS={BS} nw={NW} prec={PREC}", flush=True)

M27 = np.load("/tmp/qd_humanoid_M.npy").astype(DNP)
blk = np.zeros((BS, BS), dtype=DNP)
blk[: M27.shape[0], : M27.shape[0]] = M27
blk[M27.shape[0]:, M27.shape[0]:] = np.eye(BS - M27.shape[0], dtype=DNP)
blk = (blk + blk.T) * 0.5
blk[np.diag_indices(BS)] += 1.0
A_np = np.tile(blk, (NW, 1, 1))
y_np = np.tile(np.linspace(0.1, 0.9, BS, dtype=DNP), (NW, 1))
x_out = np.zeros((NW, BS), dtype=DNP)

A_wp = wp.array(A_np, dtype=DTYPE, shape=A_np.shape, device="cuda")
Y_wp = wp.array(y_np, dtype=DTYPE, shape=y_np.shape, device="cuda")
X_wp = wp.array(x_out, dtype=DTYPE, shape=x_out.shape, device="cuda")

# 与 mjwarp _tile_cholesky_factorize_solve_block 同款:
# densify → tile_cholesky_inplace(fill=upper) → tile_cholesky_solve(fill=upper)
def _make_kernel(T):
    @wp.kernel(module="unique", enable_backward=False)
    def chol_factorize_solve(
        M_in: wp.array3d(dtype=T),
        y_in: wp.array2d(dtype=T),
        x_out: wp.array2d(dtype=T),
    ):
        w = wp.tid()
        A = wp.tile_load(M_in[w], shape=(BS, BS), storage="shared")
        wp.tile_cholesky_inplace(A, fill_mode="upper")
        rhs = wp.tile_load(y_in[w], shape=(BS,), storage="shared")
        x = wp.tile_cholesky_solve(A, rhs, fill_mode="upper")
        wp.tile_store(x_out[w], x, offset=(0,))

    return chol_factorize_solve


KRUN = _make_kernel(DTYPE)

# warm ×3
for _ in range(3):
    wp.launch_tiled(KRUN, dim=NW, block_dim=128, inputs=[A_wp, Y_wp, X_wp])
wp.synchronize()

# 计时
walls = []
for _ in range(REP):
    t0 = time.perf_counter()
    wp.launch_tiled(KRUN, dim=NW, block_dim=128, inputs=[A_wp, Y_wp, X_wp])
    wp.synchronize()
    walls.append((time.perf_counter() - t0) * 1e3)
walls.sort()
med = walls[len(walls) // 2]
per_solve_ns = med / NW * 1e6
print(f"[timing] BS={BS} prec={PREC} nw={NW}: median={med:.4f}ms min={min(walls):.4f}ms "
      f"per-solve={per_solve_ns / 1000:.4f}us", flush=True)

# 数值验证: 块 0 residual
x0 = X_wp.numpy()[0].astype(np.float64)
resid = np.linalg.norm(blk.astype(np.float64) @ x0 - y_np[0].astype(np.float64)) / np.linalg.norm(y_np[0].astype(np.float64))
print(f"[numerics] blk[0] resid = {resid:.3e}", flush=True)

print(f"[result] per-launch={med:.4f}ms (对照 coop_rl 0.226 / M5 锚 0.1299)", flush=True)
