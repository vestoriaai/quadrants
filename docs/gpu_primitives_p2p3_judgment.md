# gpu-primitives P2/P3 判决报告(2026-12-04)

> 依据 `docs/gpu_primitives_development_spec.md` §2.2/§2.3: P2 = 判决(需要则实现);
> P3 = 可达性判决(**未经批准不实现 mma 后端**)。
> P1 已落地(quadrants-primitivewt @ 971182e, vecN reduce_add/reduce_all_add,
> 逐位 + PTX 审计证据 `_probe/p1_vec_reduce_accept.py`)。

## P2 判决: shuffle 向量化 — **不需要**(按需降级, 不实现)

### 证据链

1. **硬件下界**: PTX `shfl.sync` 每指令搬 4 字节, sm_86 无向量 shuffle 指令 —
   vecN shuffle 的物理下界就是 N 条 shfl.sync。任务书设想的两形态:
   "PTX shfl 逐分量 fuse" = P1 已证明的逐分量展开形态(无 select, 静态 lane 直发,
   `_probe/p1_vec_reduce_accept.py` PTX 审计: shfl 计数恰为 N×log2(32), 零冗余);
   "smem 路径" = ledger §四十八 已证「≥等价 adds + sync + shared 流量 = 持平或更差」。
   即 C++ 侧不存在可赢的第三形态。
2. **在世受益核清零**(P1 落地后逐一核对):
   - chol(原 783 处静态展开 shuffle): F1 v2 已由共享内存后代换绕开(−351 处), 已达标;
   - LS rowpar: P1 后归约形态 = 纯 shuffle 树, §四十八 已证其为 HW 最快路径
     (45 shfl/lane/迭代, 零 sync); vec3 打包**不改变** shfl 数(逐位探针 + PTX parity);
   - kin_rev: com/cvel 上树累加走 shared staging + sync(smooth.py ~1820-2050),
     非 subgroup.shuffle 路径;
   - JTDAJ/cjac/mul_m: FMA 密集循环, 无 shuffle 瓶颈。
   - **结论: 当前 mujoqo 热点表(ledger §一)中不存在支付"逐元素 shfl+select"代价的
     在世核** — P2 缺口在 P1 + F1 落地后已自然消解。
3. **纪律约束**: CLAUDE.md「休眠机制(默认 OFF 且无实测收益)原则上不合入」。

### 若未来需要(按需路径, 记录在案)

`subgroup.shuffle(vecN, lane)` 的 py 层展开是 `_expand_tensor_reduce` 同构的
~10 行改动(subgroup.py: `shuffle` 抽取分量 → N 次 `subgroupShuffle` → 重组),
静态 lane 路径无 select, 语义逐位。无 C++ 工作。立项条件: 出现可 CUPTI 归因的
shuffle 瓶颈核 + PTX 审计证明展开形态不达标(目前不存在)。

## P3 判决: tile-MMA — **不可达 / 不建议立项**(可达性报告, 未实现任何后端)

### 现状(_tile.py 阅读结论)

`matmul_`(`python/quadrants/lang/simt/_tile.py:417-431`)= warp 协作 rank-1 CFMA:
每 lane 驻留一行(`self.r[j]` N 个寄存器槽), 每 k(runtime range(N))做
1 次 `_get_col(k)` 静态级联(select 链)+ 每 j(static N)1 次
`shuffle(B.r[j], lane=k)` + 1 次 FMA → 每 lane 每 matmul_ 共 N² shfl + N² FMA。
全 f32 CUDA-core 路径, py 层无 mma 可言; PTX 无任何 HMMA(构造性保证)。

### 决定性新证据: mjwarp 锚点本身不是 tensor core

对 mujoqo bench 所用 warp 包(生产 venv 同源, site-packages/warp)源码审计:
`warp/native/` 全树(含 `tile_cholesky.h`/`tile_ops.inl`/`tile_reduce.h`)
**零 mma_sync/HMMA/wmma**; `tile_cholesky.h` 自述 "cooperative **scalar**
Cholesky factorization"。即 **mjwarp chol 0.068ms 与 qd tile_cholesky 0.175ms
同为 f32 CFMA 路径** — 2.6× 差距的杠杆是寄存器布局/ILP/staging/occupancy,
不是 tensor core。任务书"mjwarp warp tile mma"前提不成立。

### mma.sync f32 路径精度判决

- sm_86(3090)f32 累加 mma 的唯一输入档位是 tf32
  (`mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`); tf32 尾数 23→10 bit
  截断 → **与 CFMA 非逐位**。与 mujoqo 位级门直接冲突: F1 chol x/L 逐位一致、
  fd 金锚 rel=1.941e-03 逐位复现、forward parity / AD 不回退门。
- **3×F32 emulation**(A=A_hi+A_lo, A_hi@B_hi + A_hi@B_lo + A_lo@B_hi 三次 tf32
  mma): 精度回到 ~fp32 舍入级, **但位型仍非 CFMA**(求和拆分/序不同) — 逐位门
  依旧不可过, 只能走 rtol/envelope 档; 且 GA102 TF32 tensor 稠密吞吐 ≈ FP32
  CUDA-core 同量级(35.6 TFLOPS 档), 3 次拆分 ⇒ 有效吞吐 ~1/3 **低于现有 CFMA**;
  再加 fragment 装箱(_tile.py 行驻留布局 ≠ mma fragment 布局, 每次调用需 N 级
  shuffle 重排)与 N=16/32 小 tile 的利用率损失。
- **判决: mma 后端在精度(逐位门)与吞吐(sm_86)双向不可达; 3×F32 方案技术上
  可表达但被现有 CFMA 严格支配, 不立项。**

### 交叉证据

寄存器块表达立项文档 §7.5.1: metal coop blocked chol「探针 1.15× → e2e +21% 回归」
= 第三次"探针赢 e2e 输"先例; 任何 tile 后端替换必须以 batched e2e 锚验, 进一步
压低 mma 方案期望收益。

### 若要追 0.175 → 0.068(不在本线, 供协调人排期参考)

杠杆 = CFMA 微架构(_tile.py 布局/ILP/staging 与 mjwarp 的形态对照), 属
mujoqo kernel 线或未来 _tile.py 微架构线; 与 tensor core 无关。目标核
JTDAJ(0.083)/cjac(0.095)/mul_m(0.037)均为 F3 家族已优化核, 小 tile FMA/带宽
受限, 无 mma 受益面。
