"""k_mathdx_fused.py — E-F1 融合消费核(期 1): gather + potrf + potrs + scatter 单发射.

规格: docs/mathdx_tile_op_lowering_spec.md §3(管线五步)/附录 B(消费核 TU 模板).
delta vs k_mathdx_batched.py: 消费核从"两入口批量 wrapper(全局往返)"换为
"单 TU 融合核(数据驻留 shared, solver 经 LTO 内化)" — 桥路 0.2321 的全局往返税
消除点 = 1.5× 增益兑现面(门: nw=4096 BS=35 f32 中位 <= 0.15 ms/解).

发射语义 = coop_rl 逐位替换面(block_cholesky_coop.py:1494 签名九参 + M_stride):
  gather: block_elemid 全积槽位 -> M 行(CSR madr, 越界守卫读 0) -> shared U 列主序
          (U[c*BS+r], 上三角取值/下三角置 0 — solver ABI col-major upper)
  solve:  potrf(U,&info) in-place upper -> info==0 时 potrs(U,xs)
  scatter: L_out 行主上三角槽 idx=(r,c) <- U[c*BS+r](列主序转置面, coop_rl :1473
          存储约定同面) + x[world, start+lane] <- xs

数据(真实结构): mujoco g1(nv=35, census anchor 模型)M_rowadr/rownnz/colind ->
M_elemid 对称化(io.py:1303 同构: slot(r,c) -> madr(M[max,min])) + mj_fullM@qpos0
数值 -> CSR M 行; 结构缺失槽 = nC 哨兵(核内守卫读 0, 生产语义同).

NaN 教训落点(spec §1.3): M 恒驻 global 不被改写(每次发射重 gather = 新鲜解),
in-place 重因子化退化路径结构性不存在; 校验只在首次发射后立即 DtoH.

跑法(venv_engine 缺 nvidia cu13 轮包, libnvJitLink 须指生产 venv cu13):
  LD_LIBRARY_PATH=<mmjlab .venv>/site-packages/nvidia/cu13/lib \
    /tmp/venv_engine/bin/python k_mathdx_fused.py [BS] [NW] [PREC] [REP] [model]
"""
import ctypes
import os
import sys
import time
import tempfile

import numpy as np
import warp
import warp as wp
import warp._src.build as wbuild
from cuda.bindings import driver as cudrv
from cuda.bindings import nvjitlink as njl
from cuda.bindings import nvrtc as nvrtc

BS = int(sys.argv[1]) if len(sys.argv) > 1 else 35
NW = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
PREC = int(sys.argv[3]) if len(sys.argv) > 3 else 5  # 5=f32 6=f64
REP = int(sys.argv[4]) if len(sys.argv) > 4 else 50
MODEL = sys.argv[5] if len(sys.argv) > 5 else "g1"
THREADS = int(sys.argv[6]) if len(sys.argv) > 6 else 128  # = solver num_threads 烘焙值
DT = "float" if PREC == 5 else "double"
TS = 4 if PREC == 5 else 8
DNP = np.float32 if PREC == 5 else np.float64

XMLS = {
    "g1": "/home/qwe/src/test_mj/repos/simtest/mmjlab/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml",
    "humanoid": ("/home/qwe/src/test_mj/repos/simtest/mmjlab/.venv/lib/python3.13/"
                 "site-packages/mujoco_warp/test_data/humanoid/humanoid.xml"),
    # A 线定型数据面(M27 dense SPD pad→BS, §0.3 锚表口径): resid 门 2.07e-7 的
    # 严格同数据复验(真实 CSR 结构另见 g1 臂)
    "m27": "/tmp/qd_humanoid_M.npy",
}

wp.init()
core = wp._src.context.runtime.core
dev = wp.get_cuda_device(0)
arch86 = wbuild._get_mathdx_arch(dev.arch)
dev_ctx = wp._src.context.runtime.get_device("cuda").context
cudrv.cuCtxSetCurrent(dev_ctx)
print(f"[discovery] mathdx_enabled={bool(core.wp_is_mathdx_enabled())} "
      f"arch={dev.arch}->sm_{arch86} warp={wp.__version__}", flush=True)

# ---- 第 0.5 步: 结构提取(mujoco 真实 CSR 或 A 线 M27 dense 口径) ----
import mujoco

if MODEL == "m27":
  # A 线定型配方逐项同(k_mathdx_batched.py:41-45): M27 + pad 对角 1.0 +
  # 0.5*eye 正则; dense 全积 elemid 恒等映射(M 行 = 行主 35×35)
  M27 = np.load(XMLS[MODEL]).astype(np.float64)
  nv_real = M27.shape[0]
  Mblk = np.zeros((BS, BS))
  Mblk[:nv_real, :nv_real] = M27
  Mblk[nv_real:, nv_real:] = np.eye(BS - nv_real) * 1.0
  Mblk = 0.5 * (Mblk + Mblk.T) + np.eye(BS) * 0.5
  M64 = Mblk
  nv_real = BS  # 全稠密: 无 pad 哨兵槽(nv 统一取 nv_real)
  nC = BS * BS
  mjm = None
else:
  mjm = mujoco.MjModel.from_xml_path(XMLS[MODEL])
  data = mujoco.MjData(mjm)
  mujoco.mj_forward(mjm, data)
  nv_real = int(mjm.nv)
  M64 = np.zeros((nv_real, nv_real))
  mujoco.mj_fullM(mjm, data, M64)
  M64 = 0.5 * (M64 + M64.T)
  M_elemid = np.full((nv_real, nv_real), -1, dtype=np.int64)
  for i in range(nv_real):
    rowadr = int(mjm.M_rowadr[i])
    for k in range(int(mjm.M_rownnz[i])):
      madr = rowadr + k
      col = int(mjm.M_colind[madr])
      M_elemid[i, col] = madr
  nC = int(mjm.M_rowadr[nv_real - 1] + mjm.M_rownnz[nv_real - 1])
nv = nv_real
M64 = 0.5 * (M64 + M64.T)
eig = np.linalg.eigvalsh(M64)
print(f"[model] {MODEL} nv={nv} eigmin={eig.min():.3e} "
      f"{'SPD-OK' if eig.min() > 0 else 'NOT-SPD'}", flush=True)
assert eig.min() > 0, f"{MODEL} M not SPD"

if mjm is None:
  # m27 dense 口径: 全积恒等映射(M 行 = 行主 BS×BS 全量, M_stride = AREA)
  M_elemid = np.full((nv, nv), -1, dtype=np.int64)
  for r in range(nv):
    for c in range(nv):
      M_elemid[r, c] = r * BS + c
  nC = BS * BS

# 单 gather tile 假设核验(census anchor 形态: nv=35 -> BS=35 域, nblocks=1)
assert nv <= BS, f"nv={nv} > BS={BS}"
# pad 区(槽位涉及 >= nv 的 dof): 对角槽补 1.0(SPD pad, A 线定型), 地址挂在 CSR 之外
M_stride = nC + BS  # 尾段 BS 槽 = pad 对角 1.0; pad 非对角槽用哨兵 nC+BS(越界)
pad_adr = {r: nC + r for r in range(nv, BS)}  # pad 对角槽地址


def slot_adr(r: int, c: int) -> int:
  """全积槽位(r,c) -> M 行地址; pad 对角=1.0 槽; 其余越界 -> M_stride 哨兵."""
  if r >= nv or c >= nv:
    if r == c:
      return pad_adr[r]
    return M_stride
  a = M_elemid[max(r, c), min(r, c)]
  return int(a) if a >= 0 else M_stride


AREA = BS * BS
block_elemid = np.empty((1, AREA), dtype=np.int32)
for r in range(BS):
  for c in range(BS):
    block_elemid[0, r * BS + c] = slot_adr(r, c)

# M 行: CSR 上三角对称值 + pad 对角 1.0(每 world 同系统, A 线 census 口径)
row = np.zeros(M_stride, dtype=DNP)
for r in range(nv):
  for c in range(nv if mjm is None else r + 1):
    a = M_elemid[r, c]
    if a >= 0:
      row[int(a)] = DNP(M64[r, c])  # dense: 行主全量; CSR: 对称下三角
for r in range(nv, BS):
  row[pad_adr[r]] = DNP(1.0)
M_all = np.tile(row, (NW, 1)).astype(DNP)

# rhs/解/因子: block_dof=[0], qLD_block_adr=[0], L 行主上三角打包(BS*(BS+1)/2)
y_all = np.tile(np.linspace(0.1, 0.9, BS, dtype=DNP), (NW, 1))
L_slots = BS * (BS + 1) // 2
if mjm is None:
  # m27 dense 口径: M64 本就是 BS×BS 全量(A 线配方), 校验参考 = 其上三角对称面
  M64p = M64.copy()
  Mref = np.zeros((BS, BS))
  for r in range(BS):
    for c in range(r, BS):
      Mref[r, c] = Mref[c, r] = M64[r, c]
else:
  M64p = np.zeros((BS, BS))
  M64p[:nv, :nv] = M64
  M64p[nv:, nv:] = np.eye(BS - nv)
  M64p = 0.5 * (M64p + M64p.T) + np.eye(BS) * 0.0  # 已含 pad 对角 1.0; 数值面用同矩阵
  # 校验参考 = 组装后的块矩阵(与核 gather 所见逐值同源: 对称 + 缺失槽 0 + pad 1.0)
  Mref = np.zeros((BS, BS))
  for r in range(BS):
    for c in range(BS):
      if r >= nv and c >= nv and r != c:
        continue
      adr = slot_adr(r, c)
      v = 0.0
      if adr < M_stride:
        if r >= nv:
          v = 1.0
        else:
          a = M_elemid[max(r, c), min(r, c)]
          v = M64[max(r, c), min(r, c)] if a >= 0 else 0.0
      Mref[r, c] = Mref[c, r] = v
eigr = np.linalg.eigvalsh(Mref)
assert eigr.min() > 0, f"assembled Mref not SPD: eigmin={eigr.min():.3e}"
print(f"[struct] nC={nC} M_stride={M_stride} L_slots={L_slots} "
      f"tile=1x{BS} Mref eigmin={eigr.min():.3e}", flush=True)
# --- 调试: numpy 侧复演核 gather + solve, 与 Mref 交叉验证 ---
_row = row.astype(np.float64)
_gu = np.zeros((BS, BS))
for _r in range(BS):
  for _c in range(_r, BS):
    _adr = int(block_elemid[0, _r * BS + _c])
    _gu[_r, _c] = _gu[_c, _r] = _row[_adr] if _adr < M_stride else 0.0
_gd = np.abs(_gu - Mref).max()
print(f"[dbg] gather-vs-Mref max diff = {_gd:.3e}", flush=True)
_i = np.unravel_index(np.argmax(np.abs(_gu - Mref)), _gu.shape)
print(f"[dbg] argmax at {_i}: gather={_gu[_i]:.6f} Mref={Mref[_i]:.6f} "
      f"M64={M64[_i]:.6f} slot_adr={slot_adr(_i[0], _i[1])}", flush=True)
_y0 = y_all[0].astype(np.float64)
_x0 = np.linalg.solve(_gu, _y0)
print(f"[dbg] numpy solve(_gu) resid vs Mref: "
      f"{np.linalg.norm(Mref @ _x0 - _y0) / np.linalg.norm(_y0):.3e}", flush=True)

# ---- 第 1 步: solver 产物(wp_cuda_compile_solver x2, A 线定型参数) ----
sym_potrf = f"potrf_{BS}_{BS}_1_{arch86}_{THREADS}_0_0_{PREC}_x_x_0".encode()
sym_potrs = f"potrs_{BS}_{BS}_1_{arch86}_{THREADS}_0_0_{PREC}_x_x_0".encode()
tf = tempfile.mkdtemp(prefix="mathdx_f_")
ok = core.wp_cuda_compile_solver(
    os.path.join(tf, "p.fatbin.lto").encode(), os.path.join(tf, "p.lto").encode(),
    sym_potrf, 0, None, None, arch86, BS, BS, 1, 2, -1, -1, PREC, 0, 0, 0, THREADS)
assert ok, "potrf compile"
ok = core.wp_cuda_compile_solver(
    os.path.join(tf, "s.fatbin.lto").encode(), os.path.join(tf, "s.lto").encode(),
    sym_potrs, 0, None, None, arch86, BS, BS, 1, 3, -1, -1, PREC, 0, 0, 0, THREADS)
assert ok, "potrs compile"

# ---- 第 2 步: 消费核 TU(附录 B 模板; BS/THREADS 烘焙) ----
src = f'''
// qd_chol_fused_bs{BS} — 单 TU 融合消费核(spec 附录 B; NVRTC -dlto).
// 纪律: U 列主序(U[c*BS + r]); solver ABI = potrf(A,info) in-place upper col-major,
//       potrs(U,B) 列主序解; block_dim == THREADS(solver 烘焙值).
#define BS {BS}
#define AREA (BS * BS)
#define THREADS {THREADS}

extern "C" __device__ void {sym_potrf.decode()}({DT}* A, int* info);
extern "C" __device__ void {sym_potrs.decode()}({DT}* LDL, {DT}* B);

extern "C" __global__ void qd_chol_fused_bs{BS}(
    const int*   __restrict__ qLD_block_adr,  // (nblocks) 块首 dof -> L_out 打包地址
    const {DT}* __restrict__ M,               // (nworld, M_stride) CSR 行
    const int*   __restrict__ block_elemid,   // (nblocks*AREA) 全积槽位 -> madr/哨兵
    const int*   __restrict__ block_dof,      // (nblocks) 块起始 dof
    const {DT}* __restrict__ y,               // (nworld, BS) rhs
    {DT}* __restrict__ x,                     // (nworld, BS) 解
    {DT}* __restrict__ L,                     // (nworld, L_stride) 行主上三角槽
    int M_stride, int L_stride, int nworld, int nblocks)
{{
  const int gb      = blockIdx.x;
  const int worldid = gb / nblocks;
  const int blk     = gb % nblocks;
  const int start   = block_dof[blk];
  const int fadr    = qLD_block_adr[start];

  __shared__ {DT} U[AREA];   // 列主序: U[c*BS + r]
  __shared__ {DT} xs[BS];
  __shared__ int   info_sh;

  // 1) gather -> 列主序 shared; 上三角取值(CSR 守卫), 下三角置 0
  for (int idx = threadIdx.x; idx < AREA; idx += THREADS) {{
    const int c = idx / BS;         // 列主序线性化
    const int r = idx % BS;
    {DT} v = 0;
    if (c >= r) {{
      const int adr = block_elemid[blk * AREA + r * BS + c];   // 行主槽位
      v = (adr < M_stride) ? M[worldid * M_stride + adr] : 0;
    }}
    U[idx] = v;
  }}
  if (threadIdx.x < BS) xs[threadIdx.x] = y[worldid * BS + threadIdx.x];
  if (threadIdx.x == 0) info_sh = 0;
  __syncthreads();

  // 2) solver(device 函数, shared 泛型指针; LTO 内化 — 数据驻留 shared)
  {sym_potrf.decode()}(U, &info_sh);
  __syncthreads();
  if (info_sh == 0) {{
    {sym_potrs.decode()}(U, xs);
    __syncthreads();
  }}

  // 3) scatter: L 行主上三角槽(读列主序 U 的转置面 = U[c*BS+r], coop_rl 同面)
  for (int idx = threadIdx.x; idx < AREA; idx += THREADS) {{
    const int r = idx / BS;        // 行主线性化
    const int c = idx % BS;
    if (c >= r) L[worldid * L_stride + fadr + idx] = U[c * BS + r];
  }}
  if (threadIdx.x < BS && info_sh == 0) x[worldid * BS + threadIdx.x] = xs[threadIdx.x];
}}
'''


def nvrtc_ltoir(src, name):
  err, prog = nvrtc.nvrtcCreateProgram(src.encode(), name.encode(), 0, [], [])
  if isinstance(err, tuple):
    err = err[0]
  assert err == 0
  opts = [b"-dlto", f"-arch=compute_{arch86}".encode()]
  r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
  if isinstance(r, tuple):
    r = r[0]
  if r != 0:
    ls = nvrtc.nvrtcGetProgramLogSize(prog)
    if isinstance(ls, tuple):
      ls = ls[1]
    lb = bytearray(ls + 1)
    nvrtc.nvrtcGetProgramLog(prog, lb)
    raise AssertionError(f"nvrtc {name} err={r}: {bytes(lb).decode(errors='replace')[:800]}")
  r, sz = nvrtc.nvrtcGetLTOIRSize(prog)
  if isinstance(r, tuple):
    r, sz = r[0], sz[0]
  buf = bytearray(sz)
  nvrtc.nvrtcGetLTOIR(prog, buf)
  return bytes(buf)


consumer_lto = nvrtc_ltoir(src, f"qd_chol_fused_bs{BS}")
print(f"[nvrtc] consumer LTOIR={len(consumer_lto)}B", flush=True)

# ---- 第 3 步: nvJitLink 4 输入合链(4B 形态, spec §3.4) ----
lto_p_b = open(os.path.join(tf, "p.lto"), "rb").read()
lto_s_b = open(os.path.join(tf, "s.lto"), "rb").read()
fat_p_b = open(os.path.join(tf, "p.fatbin.lto"), "rb").read()

all_inputs = [
    ("consumer.ltoir", consumer_lto, njl.InputType.LTOIR),
    ("solver_potrf.lto", lto_p_b, njl.InputType.LTOIR),
    ("solver_potrs.lto", lto_s_b, njl.InputType.LTOIR),
    ("universal.fatbin", fat_p_b, njl.InputType.FATBIN),
]
lopts = [b"-dlto", f"-arch=sm_{arch86}".encode()]
hs = njl.create(len(lopts), tuple(lopts))
for name, d, ty in all_inputs:
  r = njl.add_data(hs, ty, d, len(d), name)
  if isinstance(r, tuple):
    r = r[0]
  assert r is None or r == 0, f"add_data {name} err={r}"
r = njl.complete(hs)
if isinstance(r, tuple):
  r = r[0]
assert r is None or r == 0, f"complete err={r}"
_es = njl.get_error_log_size(hs)
if isinstance(_es, tuple):
  _es = _es[1]
_eb = bytearray(_es + 1)
njl.get_error_log(hs, _eb)
_et = bytes(_eb).decode(errors="replace")
if _et.strip():
  print(f"[link-err] {_et[:600]}", flush=True)
gn = njl.get_linked_cubin_size(hs)
if isinstance(gn, tuple):
  gn = gn[1]
cub = bytearray(gn)
njl.get_linked_cubin(hs, cub)
njl.destroy(hs)
cub = bytes(cub)
print(f"[link] fused cubin={len(cub)}B (4B 形态参照 68776B=两入口 wrapper, 只记录不判)", flush=True)

# ---- 第 4 步: 加载 + GetFunction ----
err, mod = cudrv.cuModuleLoadData(cub)
if isinstance(err, tuple):
  err = err[0]
assert err == 0, f"load err={err}"
err, k_fused = cudrv.cuModuleGetFunction(mod, f"qd_chol_fused_bs{BS}".encode())
assert int(k_fused) != 0, "GetFunction failed"

# ---- 显存 + 参数包(九参 + M_stride; 全值传) ----
err, M_dev = cudrv.cuMemAlloc(NW * M_stride * TS)
cudrv.cuMemcpyHtoD(M_dev, np.ascontiguousarray(M_all.reshape(-1)), NW * M_stride * TS)
err, EID_dev = cudrv.cuMemAlloc(AREA * 4)
cudrv.cuMemcpyHtoD(EID_dev, block_elemid.reshape(-1), AREA * 4)
err, BDOF_dev = cudrv.cuMemAlloc(4)
cudrv.cuMemcpyHtoD(BDOF_dev, np.array([0], dtype=np.int32), 4)
err, QADR_dev = cudrv.cuMemAlloc(4)
cudrv.cuMemcpyHtoD(QADR_dev, np.array([0], dtype=np.int32), 4)
err, Y_dev = cudrv.cuMemAlloc(NW * BS * TS)
cudrv.cuMemcpyHtoD(Y_dev, np.ascontiguousarray(y_all.reshape(-1)), NW * BS * TS)
err, X_dev = cudrv.cuMemAlloc(NW * BS * TS)
err, L_dev = cudrv.cuMemAlloc(NW * AREA * TS)  # L 行宽 = AREA(m_block_layout off += size*size)

# kernelParams[] = 逐参"指向值"的指针数组; 被指对象必须保活(值参 locals)
a_qadr = ctypes.c_void_p(int(QADR_dev))
a_M = ctypes.c_void_p(int(M_dev))
a_eid = ctypes.c_void_p(int(EID_dev))
a_bdof = ctypes.c_void_p(int(BDOF_dev))
a_y = ctypes.c_void_p(int(Y_dev))
a_x = ctypes.c_void_p(int(X_dev))
a_L = ctypes.c_void_p(int(L_dev))
v_mstride = ctypes.c_int(M_stride)
v_lstride = ctypes.c_int(AREA)
v_nworld = ctypes.c_int(NW)
v_nblocks = ctypes.c_int(1)  # nblocks=1
args = (ctypes.c_void_p * 11)(
    ctypes.addressof(a_qadr), ctypes.addressof(a_M),
    ctypes.addressof(a_eid), ctypes.addressof(a_bdof),
    ctypes.addressof(a_y), ctypes.addressof(a_x),
    ctypes.addressof(a_L),
    ctypes.addressof(v_mstride), ctypes.addressof(v_lstride),
    ctypes.addressof(v_nworld), ctypes.addressof(v_nblocks),
)

# ---- 新鲜解校验(首次发射后立即 DtoH; spec §4.2 门 1 时序纪律) ----
grid = (NW * 1, 1, 1)  # nworld * nblocks
cudrv.cuLaunchKernel(k_fused, grid[0], 1, 1, THREADS, 1, 1, 0, 0, args, 0)
cudrv.cuCtxSynchronize()
x_chk = np.empty(NW * BS, dtype=DNP)
cudrv.cuMemcpyDtoH(x_chk, X_dev, NW * BS * TS)
x_chk = x_chk.reshape(NW, BS).astype(np.float64)
bad = np.where(~np.isfinite(x_chk).all(axis=1))[0]
print(f"[census] bad blocks: {len(bad)} first10={bad[:10]}", flush=True)
assert len(bad) == 0, "non-finite solutions"
y64 = y_all.astype(np.float64)
for b in sorted({0, 1, 100, 1000, NW // 2, NW - 1} & set(range(NW))):
  x = x_chk[b]
  r = np.linalg.norm(Mref @ x - y64[b]) / np.linalg.norm(y64[b])
  print(f"  fresh blk[{b:4d}] resid={r:.3e}", flush=True)
  assert r < (5e-4 if PREC == 5 else 1e-12), f"blk {b} residual too big"
# L 因子面校验(vs fp64 chol 转置上三角; 求和序差 = waiver 包络非逐位).
# 打包布局 = 行主 AREA 槽(上三角有值, 下三角洞) — m_block_layout off += size*size.
L_chk = np.empty(NW * AREA, dtype=DNP)
cudrv.cuMemcpyDtoH(L_chk, L_dev, NW * AREA * TS)
Lrow = L_chk.reshape(NW, AREA)[0].astype(np.float64)
Lref = np.linalg.cholesky(Mref).T  # 上三角 L^T 形
L_dense = np.zeros((BS, BS))
for r in range(BS):
  for c in range(r, BS):
    L_dense[r, c] = Lrow[r * BS + c]
max_ldiff = np.abs(L_dense - Lref).max()
lnorm = np.abs(Lref).max()
print(f"  L parity: max_abs_diff={max_ldiff:.3e} (ref_norm={lnorm:.3e}, "
      f"rel={max_ldiff / lnorm:.3e})", flush=True)
assert max_ldiff / lnorm < 1e-5, "L factor diverged beyond f32 envelope"
print("FUSED-BRIDGE NUMERICS PASS", flush=True)

# ---- 测速: warm x3, REP 轮, 单发射 = 全 NW 块(与 batched 探针同协议) ----
for _ in range(3):
  cudrv.cuLaunchKernel(k_fused, grid[0], 1, 1, THREADS, 1, 1, 0, 0, args, 0)
cudrv.cuCtxSynchronize()

walls = []
for _ in range(REP):
  t0 = time.perf_counter()
  cudrv.cuLaunchKernel(k_fused, grid[0], 1, 1, THREADS, 1, 1, 0, 0, args, 0)
  cudrv.cuCtxSynchronize()
  walls.append((time.perf_counter() - t0) * 1e3)
walls.sort()
med = walls[len(walls) // 2]
gate = "PASS" if med <= 0.15 else "MISS"
print(f"[timing] BS={BS} prec={PREC} nw={NW} model={MODEL}: fused median={med:.4f}ms "
      f"min={walls[0]:.4f}ms", flush=True)
print(f"[anchors] coop_rl=0.226 M5=0.1299 bridge_raw=0.2321 warp_tiled=0.1506 "
      f"-> gate<=0.15: {gate} (k={0.226 / med:.2f}x vs coop_rl)", flush=True)
print(f"FUSED-BRIDGE {'PASS' if med <= 0.15 and len(bad) == 0 else 'GATE-MISS'}", flush=True)
