# M120 — per-kernel 编译选项: fast_math 覆盖 + launch_bounds/maxnreg 细粒度 occupancy

> 2026-12-08。分支 `feat/kernel-options`(worktree /tmp/mjw_qopt),基点 **c43d516a**
> (生产 venv .so 同源;merge-base --is-ancestor c43d516a c509f58 = 非祖先,c509f58
> 之后的 master delta 不混入,保归因洁净)。来源:mujoqo ledger §117/§118/§119 引擎
> 缺口立项(方案 1 ccd 融合核需 per-kernel IEEE-strict;mesh-mesh 核需 mjwarp 同位
> launch_bounds)。

## 需求(实证背景)

1. **per-kernel fast_math**:方案 1(QD_CCD_SINGLE_LAUNCH=1 融合核)在全局
   QD_FAST_MATH=1(生产档)下接触序翻转(qacc worst 1.14e-1 ≫ 7e-3 锚);全局
   QD_FAST_MATH=0 时 0/8 逐位同(§118)。需要"只对指定 kernel 关 fast-math":
   全局其余核保持 fast-math 收益,融合核单独 IEEE-strict → 解锁 −79µs。
   mjwarp 先例:`wp.kernel(module_options={...})` / `wp.set_module_options`。
2. **launch_bounds/maxnreg 细粒度**:mjwarp 用 `__launch_bounds__(64,8)` 把
   mesh-mesh 核压到 128 寄存器/25% occupancy;qd 引擎侧 `loop_config(block_dim=)`
   已消费为 `.maxntid` + 硬编码 `.minnctapersm 2`(`llvm_context.cpp
   mark_function_as_cuda_kernel`),但 DSL 面缺 minctasm/maxnreg 控制:
   block_dim=64+minctasm2 → 128 线束/SM → 寄存器不受限(255/12.5%);
   §119 workaround(QD_CCD_BLOCK_DIM=256,256×2=512 束/SM → 128 寄存器帽,−77µs)
   是钝器。需要 mjwarp 同位的 `(block_dim, min_blocks)` 二元组与可选 maxnreg。

## DSL 面(判决)

新增 `qd.kernel(...)` 四个 keyword 参数(全部默认 None = 继承全局,零行为变化):

```python
@qd.kernel(fast_math=None, block_dim=None, min_blocks=None, maxnreg=None)
def k(...): ...
```

- **fast_math: bool | None** — 该 kernel 编译期 fast-math 覆盖。仅 CUDA 后端消费
  (本轮门面);CPU/metal/amdgpu 保持 Program 全局旗标(a69 判决不变)。
- **block_dim: int | None** — kernel 级默认块宽:作用于 kernel 内**未显式**
  `qd.loop_config(block_dim=)` 的顶层 range_for 的 offload 默认填充点
  (offload.cpp `Program::default_block_dim(config)` 两处)。显式 loop_config >
  kernel block_dim > `default_gpu_block_dim`(优先级链)。
- **min_blocks: int | None** — launch_bounds 第二参(`.minnctapersm`),替代引擎
  硬编码 2。仅当 block_dim 注解发射时随行(与 CUDA `__launch_bounds__(N,M)` 语义
  一致)。
- **maxnreg: int | None** — per-kernel 寄存器帽,双通道:
  ①`nvvm.annotations "maxnreg"`(NVPTX `.maxnreg`,若后端支持);
  ②`CU_JIT_MAX_REGISTERS`(module per-kernel 已成立,`JITSessionCUDA::add_module`
  既有 max_reg 形参,qd 的 chol-regcap 先例)。通道②为语义兜底。
- 语义:全部**编译期静态**(装饰时定,进缓存键);运行期切换 = 新 kernel 对象,
  两变体经缓存键隔离共存(A/B 互污由下节键设计阻断)。
- 与 QD_FAST_MATH 全局旗的关系:`kernel > Program`;None = 现状逐字不变
  (default-path IR/PTX/键全部不变,共享离线缓存)。

## 缓存键(§10.3 A/B 互污教训,三键全对账)

1. **C++ 离线缓存**(`get_hashed_offline_cache_key`):options 显式设置时附加
   序列化(4 字段 + tag);**默认 None 不附加任何字节 → 现有缓存键不变**(生产
   venv 缓存共享盘不受扰)。
2. **PTX cache**(`PtxCache::make_cache_key(llvm_ir, fast_math)`):jit 层改传
   **模块级有效值**(模块 flag `qd.fast_math` 有则用之)。block_dim/min_blocks/
   maxnreg 差异体现在 nvvm.annotations → llvm_ir 文本已不同 → 键天然分离;
   maxnreg 仅 CU_JIT 通道时不改 PTX → 同 PTX 不同 cubin JIT 参数,合法(每进程
   重 JIT)。
3. **py fastcache(src-LL,L2 键)**:options 签名混入 `make_full_cache_key` 输入
   (仅设置时);L1 剪枝键不动(共享安全,L1 只含源+config)。

## 实现面(footprint)

- C++:`Kernel` 增 4 optional 字段 + `set_kernel_options` pybind
  (export_lang.cpp KernelCxx);`TaskCodeGenLLVM` 构造期算有效值;
  `mark_function_as_cuda_kernel(func, block_dim, min_blocks, maxnreg)` 参数化
  (minctasm 默认 2 不变);codegen_cuda 3 处 intrinsic 选型改有效值;
  `run_compilation` cuda 分支挂模块 flag + 传任务注解;`OffloadedTask.maxnreg`
  字段(QD_IO_DEF)+ `register_llvm_kernel` 取帽传 `create_jit_module`;
  offload.cpp 两处默认填充咨询 kernel block_dim;offline_cache_util 序列化。
- py:`kernel()` 装饰器 4 参数 → `Kernel` python 对象 → materialize 后
  `KernelCxx.set_kernel_options`;fastcache L2 键混签。
- 不做:per-loop min_blocks/maxnreg(loop_config 面,留后续);CPU/metal/amdgpu
  per-kernel fast_math;RHI SPIR-V 面(a69 边界维持)。

## 验证方案(门)

1. **SASS/PTX 证据**:ccd mesh-mesh 核(ccd_kernel_*_kernel_0_range_for)不设
   QD_CCD_BLOCK_DIM,经 `@qd.kernel(block_dim=64, min_blocks=8)` → PTX
   `.maxntid 64` + `.minnctapersm 8`(基线 §119:默认 128 无注解 → ptxas 255 寄存
   器/12.5%;bd256 workaround:256/2);ptxas -v sm_86 → ≤128 寄存器 = 25%
   occupancy(mjwarp 同位)。maxnreg 单证:PTX `.maxnreg` 或 cubin 寄存数下降。
2. **门 2 复测(§118 协议)**:/tmp/mjw_ccd 融合核(方案 1)改
   `@qd.kernel(fast_math=False)`,全局 fast_math 保持 1 → blink 单步同态 qacc
   A/B(QD_CCD_SINGLE_LAUNCH 0 vs 1)8 seed ×3 步 → 目标 0/8 接触翻转逐位同
   (§118 全局 0 档已证 0/8;qacc worst ≤7e-3 锭,keyset 全等,niter/nacon 同)。
3. **默认路径不回退**:blink census ABAB(新 .so vs 生产 .so,同 mujoqo 树)+
   CPU 快门(solver/smooth/forward 各一组,失败集逐名同)。
4. **细化**:按验证调 DSL 面(缺省继承全局、显式覆盖单核已为判决;若 maxnreg
   注解通道后端不支持,如实记通道②语义)。
