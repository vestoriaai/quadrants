"""k_mathdx_warpbench.py — D-B1 测速: warp 生产管线 mathdx chol solve @ 真实
humanoid M 数据 BS=35/48, nw=4096, per-launch 墙钟(对照 coop_rl 0.226 /
M5 mathdx 锚 0.1299, 单位 = ms/launch @ nw=4096 块).

mujoco_warp 同款协议: wp.tile_cholesky_inplace + wp.tile_cholesky_solve
(fill upper; enable_mathdx_solver 默认 True)。
"""
import os
import sys
import time

import numpy as np
import warp as wp

BS = int(sys.argv[1]) if len(sys.argv) > 1 else 35
NW = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
REP = int(sys.argv[3]) if len(sys.argv) > 3 else 100

M27 = np.load("/tmp/qd_humanoid_M.npy").astype(np.float32)
blk = np.zeros((BS, BS), dtype=np.float32)
blk[: M27.shape[0], : M27.shape[0]] = M27
blk[M27.shape[0]:, M27.shape[0]:] = np.eye(BS - M27.shape[0]) * 1.0
blk = 0.5 * (blk + blk.T) + np.eye(BS, dtype=np.float32) * 0.5

A_np = np.tile(blk.reshape(1, BS, BS), (NW, 1, 1))
y_np = np.tile(np.linspace(0.1, 0.9, BS, dtype=np.float32), (NW, 1))


@wp.kernel(module="unique", enable_backward=False)
def chol_solve_kernel(M_in: wp.array3d(dtype=float), y_in: wp.array2d(dtype=float),
                      x_out: wp.array2d(dtype=float)):
    w = wp.tid()
    A = wp.tile_load(M_in[w], shape=(BS, BS), storage="shared")
    wp.tile_cholesky_inplace(A)
    b = wp.tile_load(y_in[w], shape=(BS,), storage="shared")
    x = wp.tile_cholesky_solve(A, b, fill_mode="upper")
    wp.tile_store(x_out[w], x)


wp.init()
dev = wp.get_cuda_device(0)
A_np = A_np.reshape(NW, BS, BS)
A_wp = wp.array(A_np, dtype=wp.float32, shape=A_np.shape, device="cuda")
y_wp = wp.array(y_np, dtype=wp.float32, shape=y_np.shape, device="cuda")
x_wp = wp.empty(shape=(NW, BS), dtype=wp.float32, device="cuda")

# warm ×3(编译含 mathdx LTO 链接)
for _ in range(3):
    wp.launch(chol_solve_kernel, dim=NW, inputs=[A_wp, y_wp, x_wp])
wp.synchronize()
x_wp.numpy()  # 触发读校验
g0 = float(np.abs(x_wp.numpy()).max())
print(f"[warm] |x|max={g0:.4e}", flush=True)

# 计时 REP 轮
walls = []
for _ in range(REP):
    t0 = time.perf_counter()
    wp.launch(chol_solve_kernel, dim=NW, inputs=[A_wp, y_wp, x_wp])
    wp.synchronize()
    walls.append((time.perf_counter() - t0) * 1e3)
walls.sort()
med = walls[len(walls) // 2]
print(f"[timing] BS={BS} nw={NW}: median={med:.3f}ms min={walls[0]:.3f}ms "
      f"per-launch(对照 coop_rl 0.226 / M5 锚 0.1299)", flush=True)

# f64 包络(逐块残差, 前几块)
err = 0.0
M64 = blk.astype(np.float64)
y0 = y_np[0].astype(np.float64)
x0 = x_wp.numpy()[0].astype(np.float64)
resid = np.linalg.norm(M64 @ x0 - y0) / np.linalg.norm(y0)
print(f"[numerics] block0 resid = {resid:.3e}", flush=True)

# ---- 数值深查 ----
M64 = blk.astype(np.float64)
x_ref = np.linalg.solve(M64, y_np[0].astype(np.float64))
x0 = x_wp.numpy()[0].astype(np.float64)
print("[dbg] x_ref[:4] =", x_ref[:4], flush=True)
print("[dbg] x0[:4]     =", x0[:4], flush=True)
print("[dbg] |M x0 - y| =", np.linalg.norm(M64 @ x0 - y_np[0]), flush=True)
print("[dbg] |M^T x0 - y| =", np.linalg.norm(M64.T @ x0 - y_np[0]), flush=True)
r2 = np.linalg.norm(x0 - x_ref) / np.linalg.norm(x_ref)
print(f"[dbg] |x0-x_ref|/|x_ref| = {r2:.3e}", flush=True)
# 检查 A 矩阵本身是否在 kernel 后被覆写(cholesky 因子)
A_now = A_wp.numpy()[0].astype(np.float64)
print("[dbg] A[0] upper-after |A - U| =", np.linalg.norm(A_now - np.linalg.cholesky(M64).T), flush=True)
print("[dbg] A[0].diag[:4] =", np.diag(A_now)[:4], flush=True)
