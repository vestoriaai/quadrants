# V0 画像: make_adjoint 标量化源头 (perf/adj-vector-native stage-1, 2026-11-19)

患者核复现件: `patient_metal_dump_mega.py` (humanoid metal mega=1 nw=1 T=1, 需 monkey-patch
`smooth._ad_capture_active = lambda: False` — 现产线 mujoqo 5c7c40e 在 tape 内已让位 mega,
见 mujoco_qd/_src/smooth.py:555-562)。QD_DUMP_IR=1 dumps 至 /tmp/vn_study/dump。

## 107× 复现 (com_pos_mega 反向核, 逐语句普查)

| stage | stmts | 字节 |
|---|---|---|
| a3_pre_autodiff | 6,985 | 337KB |
| a4_after_autodiff | 750,924 (107.5×) | 37.95MB |
| a5_post_autodiff | 549,650 | 29.2MB |

a4 普查 (ir_census.py): const 345,930 (46%) / scalar add 127,191 / scalar local_load 113,515 /
matrix_ptr_dyn 66,577 / scalar mul 42,437 / scalar local_store 25,950;
TensorType 语句合计仅 ~19k (**a4 约 97% 是标量语句**)。

## 决定性发现: 两 regime

**Regime-1 (mega 患者, 主质量)**: 前向 a3 本身已 ~99% 标量 (const 2011/add 800/mul 532 全标量,
matrix_ptr_dyn 1240)。逐分量标量化发生在 **前端** (kernel 源按 lane/SharedArray/ndarray 行
逐分量索引, smooth.py com_pos_mega 形态), make_adjoint 只是把标量机器放大 (per-stmt adjoint
alloca + load/add/store + BackupSSA spill + const plumbing)。**该 regime 无矢量可透传** —
矢量透传对它 = mujoqo 侧 kernel 源重写 (周级, mujoqo 辖区)。

**Regime-2 (vec3 值链, 探针 vec3_ad_probe.py)**: kernel 源用 `qd.math.vec3` 值变量 →
前向 a3 TensorType 原生 (65 行: `[Tensor (3) f32] mul/add/max`) → **make_adjoint 输出 a4
的 add/mul/select 公式链已经是矢量原生** (451 行: `$1333 = mul <Tensor(3)>`, `$1261 = select`)。
该 regime 在 a4 无"逐分量拆"可修 — 逐分量的只剩 gather/scatter 语义必需类:
- visit(MatrixPtrStmt) 动态索引散射 (make_adjoint.cpp:1092-1143, ~20 stmt/实例, 输出已是 tensor select-scatter)
- visit(MatrixInitStmt) 逐组件累加 (make_adjoint.cpp:1148-1163, 目标本就是标量 adjoint, 不可并)
- BackupSSA 标量 spill 三连 (post_adjoint_cleanup.cpp:37-47, 标量值语义)

## 阻点分类表 (任务 V0 问 ②)

| 类 | 判定 | 位置 |
|---|---|---|
| (a) 类型系统不支持 vec 算术 IR | **否** (TensorType BinaryOp/Select 一等) | ir/statements.h; 前向+a4 实证 |
| (b) make_adjoint 生成端逐分量写死 | **部分否**: 公式链 tensor 原生; 逐分量仅 gather/scatter 类 (语义必需) | make_adjoint.cpp:1043-1163 |
| (c) 后续 pass scalarize 强制拆 | **是 — 真正的拆点**: BinaryOp/Unary/Ternary/AdStack/allocas 全拆, 16× | scalarize.cpp:277/218/615/749/1048; 门 = compile_config.cpp:39 real_matrix_scalarize=true |
| (d) codegen 矢量值支持 | CPU LLVM 有 (CPU-10, `codegen_vector_type`, llvm_context.cpp:159, <3>→<4> pad); **SPIR-V/Metal 无** (spirv_codegen.cpp:1341 primitive-only; tensor adstack 4638-4648 loud abort) | codegen_llvm.cpp:652/3419 |
| (e) 前端 regime-1 逐分量源 | **是 — mega 患者主质量的源头** | mujoqo smooth.py 等 kernel 源形态 |

外部参照 (调研稿 §七十五): 上游 taichi master make_adjoint 与我们同构 (adjoint_stmt 按 Stmt*
键/tensor alloca/RegulateTensorTypedStatements=ir_shaping.cpp 已在树上) — 我们不落后于上游 AD;
上游差异 = scalarize 是末端 fallback 而非默认。Enzyme/XLA 口径: 反向≈前向 1-3× 常数 —
我们的 a4 差距主要来自 regime-1 前端 + AD 栈逐值 spill, 非公式标量化。

## V1 原型 (分支内, env 默认关)

`QD_SCALARIZE_VEC_EXEMPT=1`: scalarize 单类豁免 — 1-D Tensor[3|4]×f32 的
add/sub/mul/div/min/max/select 不逐分量拆, 保持 tensor 形态过 stage-14; codegen 侧
(codegen_utils.h / llvm_context.cpp / codegen_llvm.cpp MatrixInit) 对豁免形状发 LLVM
VectorType (<3> pad <4>, 复用 CPU-10 路径), CPU-only (arch_is_cpu 门)。

状态: 豁免 ✓ (t14 IR: `[Tensor (3) f32] $38 = mul` 幸存单条); 矢量 typing ✓ (<4 x float>
alloca/insertelement/fmul/fadd/splat 常量全部合法); **余 1 个 verifier 阻点**: A42-park
(scalarize_store_stmt val 非 MatrixInit 分支) 在矢量 typing 下的 whole-vector store 悬空
(2 处 `store <4 x float> %x, <null operand!>`) — 定位到 store 链但未及修, env-on 端到端
在此止步; env-off 全部验收绿。

## 验收门结果 (patched wheel @ 本分支)

- a. CPU 逐位: env-off 与基线 wheel 逐位全等 — vec3 探针 grad sha256 `8ef201f1…bf20` 三臂同值
  (基线 wheel / patched env-off); mujoqo humanoid nw=8 T=3 反向链 qvel `d0b503415e3859d37d6446a5`
  + ctrl `ff7e87d8e1215431c5feb175` 与基线 wheel 逐字 (norm 3.9262099266052246)。
  env-on: 被验证器阻点挡在 codegen (无梯度输出 → 该半门如实未达)。
- b. IR 降幅: 方向性证据在 (t14 单类幸存单条 vs OFF 3-lane 拆+再装配+plumbing); 量化 ≥5×
  门未达 (env-on 终端 IR 被 verifier 挡) — 如实挂账。
- c. test_return 46/46 ✓ (patched wheel, env-off)。
- d. Metal: env 不设 = 生产恒等; SPIR-V 矢量值路径不存在 = V2 周级项 (spirv_codegen
  primitive-only + C2 vec helper 与 DataType 体系隔离)。
- e. mujoqo FD/bptt: CPU 臂逐位零回归 ✓ (上 a 同证); metal 臂零影响 (env 不入 cache key,
  门关即恒等)。

## 已知工程事实 (给后续刀)

1. **离线 cache key 不含 QD_SCALARIZE_VEC_EXEMPT** — A/B 双臂必须 `rm -rf ~/.cache/quadrants`
   (本刀 ON 臂第一次"逐位全等"即此假阳性, 已作废重测)。
2. A29 build stamp = sha256(HEAD + **writeback 后的** CMAKE_ARGS), 移植构建树需在 build 内
   首跑后 stamp 才自洽; sccache 全量重编 ~13min 可接受。
3. mujoqo HEAD 已前移 5c7c40e (§七十四 立案): mega 反向核在 tape 内被 `_ad_capture_active`
   让位, 复现 39.7MB 患者需探针内 monkey-patch (mujoqo 零改动)。

## F0 收尾刀 (perf/adj-vec-exempt-fix, 2026-11-19): A42-park 阻点机制定案 + env-on 端到端闭环

**A42-park 悬空机制 (verifier `store <4 x float> %x, <null operand!>` x2)**:
park 在 `DelayedIRModifier` 里插入 `[tensor alloca][whole-vector LocalStore][MatrixPtr(i)+load 读回]`;
后续 `GatherScalarizableLocalPointers` 只审查 MatrixPtr 用途 → park 槽(仅常量偏移)被判可拆;
`ScalarizePointers::visit(AllocaStmt)` 拆成 3 个 f32 alloca 并**擦除原 alloca**, 读回 MatrixPtr 已被改写,
但 whole-vector store 的 dest 仍指向被擦除语句 → 悬空 → codegen `llvm_val[dest]`=null。
env-off 不触发: 六算术在 env-off 全部拆成 MatrixInit, store 走 per-lane 路径, park 仅在
非 MatrixInit tensor 值(前端复合树)时出现。

**修复四件套 (全部 env-off 惰性 — 谓词常假)**:
1. `GatherScalarizableLocalPointers::visit(LocalStoreStmt)`: exempt 值的 whole-tensor store 目标槽不拆
   (park 槽存活为 `<4 x float>` alloca + vector store + per-lane GEP 读回)。
2. `codegen_llvm.cpp visit(TernaryOpStmt)`: exempt select 的 cond 归一 — 标量(u1/i32/f32)→IsNotNull/FCmpUNE
   后 splat 到 `<4 x i1>`; Tensor[n] bool/int MatrixInit(数组型)→逐 lane extractvalue+归一+insertelement。
   (裸 `CreateIsNotNull` 打在数组/向量 cond 上 = ICmp 断言崩溃, 第二个阻点。)
3. 混合链 park: `visit(UnaryOpStmt)`/`visit(BinaryOpStmt)` 的非 MatrixInit tensor 操作数走 A42 park
   (mujoqo `_flex_face_kinematics` 反向: cast 消费 exempt add → 断言)。
4. 豁免谓词收紧: 二元要求两侧操作数均 exempt-typed(f32[3|4]) — make_adjoint 会造出
   "ret=i32 但 lane 值是 f32" 的 MatrixInit(`[0,0,cast(i32)]` 形态), 混元豁免在 codegen 无法定型。

**验收 (最终 wheel)**:
- a-off 逐位: vec3 探针 grad sha `8ef201f1…bf20` = stage-1 基线 ✓; mujoqo qvel `d0b50341` + ctrl `ff7e87d8` ✓
- a-on: vec3 max|Δ|=3.05e-05 (rel 9.9e-08 = 1 ULP, FMA 收缩类, §三十二 第二类容差过);
  mujoqo T=3 放大至 max|Δ| 1.0e-3 (qvel)/1.2e-4, sha 翻转 — 如实非逐位
- b **未达(如实)**: t14 IR env-on **反而增大**: vec3 反向 536→739 stmts (0.73x), 全链 1065→1301 (0.82x)
  — adstack per-lane 机器 + load 拆分再装配 + park 插桩 > 六算术塌缩收益。
  whole-vector store 直存试验(QD_VEC_EXEMPT_KEEP_STORE, 默认关)能把 739→672 但引入
  反向梯度跨迭代累积错误(rel 132, 未根因, 挂账); ExtractLocalPointers 对未拆槽的 CSE 提升
  会破支配(已加 env-on 跳过)。≥5× 门在现 IR 架构(scalar adstack/per-lane load split)下不成立。
- c: test_return 46/46 双臂 ✓
- e: env 默认关 ✓; 快层 bptt 11P env-off 零回归 ✓; env-on 9/11 — 2 个 FD 测试仅**逐位锚**断言失败
  (数值门均过: 5.615e-08 ≤ 1e-06 门 18 倍裕度; 1.413e-03 ≤ 2e-03 门) = ULP 放大类签名
- F2: 豁免扩展 unary neg/floor/ceil/round (LLVM intrinsic 向量直下) — 探针 on/off **逐位全等**
  (sha 30f36e15…); rsqrt/emit_extra_unary 族(标量 runtime call 名)不入。

**工程**: 离线 cache key 仍不含 env(双臂间必清 `~/.cache/quadrants`, 本刀两次再证);
建议 env 入 key。构建: 移植树+直跑 pip wheel(build.py A29 stamp 会核销移植树, misc/build_direct.sh 绕开)。

## S1 刀 (perf/adj-scatter-collapse, 2026-11-19): make_adjoint 散射/累加器链塌缩 — 主门达成 292→132

**S0 定案 (本刀的语义基石)**: TaskCodeGenLLVM::visit(AllocaStmt) 在 **alloca 语句位置** 发射零初始化存
(scalar 分支无条件 codegen_llvm.cpp:228-231; tensor 分支在 vector-adstack env 下 :215-225)。反向 IB 的
17 个邻接槽 alloca 位于 reversed 循环体内 → **每次迭代入口重清零**: 环的 base-load 恒读 0(省 load/add),
同块内消费的 store 全死(下迭代重清)。这就是无显式零存但梯度正确的机制(数值模拟仲裁过: 按字面
carried 语义模拟得错误梯度 → 定位到 codegen 零存机制)。
**上游对表 (fork-base bfa7d10f1 taichi/transforms/auto_diff.cpp)**: 动态 MatrixPtr 散射 (cmp_eq
mask+splat+select) 与 accumulate (local_load+add+local_store 整张量) 与我们**逐字同源** — 上游无更好
IR 形态; 塌缩是我们的增量。残余 292 构成: local_load 69 + local_store 38 + op_add 37 = 144 环类;
alloca 37; 散射机器 ~20; 语义 IO/recompute 其余。

**S1 实现 (QD_ADJOINT_SSA=1, 默认关, CPU-only 约定, 与 VEC_EXEMPT+VECTOR_ADSTACK 同开测量)**:
1. **pending-SSA 累加器** (make_adjoint.cpp): accumulate() 对邻接槽建 pending SSA 链替代 per-贡献
   load/add/store 环。首触 base=0 (IB 零存机制); 读点全转发 (ADTransform::load 变虚 + MakeAdjoint 覆写
   为 pending 感知 — 一处修全公式路径, 包括 mul(adjoint(x),...) helper 内部读); **惰性物化**: 仅当
   pending def 不支配使用点 (block_dominates 沿 block 祖先链) 才落存入 def 块尾 — 跨块读/循环回边/
   地址逃逸 (MatrixInit per-lane MatrixPtr) 三类; visit(LocalStoreStmt) 清零 → pending=0 常量 (escaped
   槽才物理存)。全常量 MatrixInit ([1,1,1]/[2,2,2] 字面量广播) 的邻接不逃逸标记 (无意义梯度, 死存)。
2. **cmp 豁免** (scalarize.cpp+codegen): f32[3|4] 整张量 cmp 进入豁免 (谓词头部按操作数判, cmp 的 u1
   张量 ret 不再被 f32-only 头闸拒); exempt select 接受张量 cmp cond (codegen 新增 <width x i1> 直通
   分支)。max-邻接 mask 的 15-stmt remat park (scalarize 逐 lane 拆 cmp 的产物) 整体塌缩为 1 条张量
   cmp_lt。i32 scatter-mask cmp 未豁免 (需 i32 向量 typing, 面大不本刀)。
3. **公式检查器适配**: accumulate_unary_operand_checked 对 adjoint(stmt) 的 pending 视为不透明 (旧代码
   同样的 fwd 引用藏在 LocalLoad 后; 检查器语义只禁公式自身直读 stmt)。
4. **构建修复**: Apple clang 21 无条件打 probe-stack="__chkstk_darwin" (任何 -fno-* 都去不掉) →
   LLVM 22.1.0 ORC JIT 拒收; runtime_module CMake 增加 strip_probe_stack.sh 后处理链 (llvm-dis→sed→
   llvm-as 剥属性), 修死新配置构建 (移植树旧 .bc 无此属性故幸存)。

**验收 (最终 wheel, 61c5f1aea 基线)**:
- a env-off 逐位✓: vec3 grad sha 8ef201f1…bf20 = 台账三臂锚逐字; mujoqo humanoid T=3 nw=8 qvel
  d0b503415e3859d37d6446a5 + ctrl ff7e87d8e1215431c5feb175 = 台账逐字 (norm 3.9262099266052246)。
- b env-on 数值✓: **ssa 臂梯度与 vad 臂逐位相同** (sha ead755c5…, max|Δ|=0.0 — 塌缩对梯度逐位中性);
  vs off max_rel 9.9e-08 = 1 ULP (第二类容差, 与 vadstack 线同签名)。
- c **主门 t14 536→292→132**: 本刀 2.21×, **累计 4.06×** (预注册 ≤146 ✓ 超额); 全链 t14 总量
  1065→797→620 (1.72×)。产线核 _flex_face_kinematics 反向 t1: 现树 multiflex/rope fixture 三臂
  11698=11698=11698 (vadstack 线的 8796 在现树不复现 = fixture/协议漂移类, A/B 内比有效; 该核
  regime-1 标量, 对本刀 env 结构性不敏感 — 如实)。
- d test_return 46/46 双臂✓。
- e 快层: env-off 11P✓零回归; env-on 9/11 (2 个 FD 仅逐位锚断言失败, 数值门过 — rel=1.413e-03
  与 vadstack 线 env-on 同值, 签名连续)。
- f asm 抽查✓: 反向核最终 LLVM 含 fmul/fadd <4 x float> (contract) ×多 + select <4 x i1> 整向量
  散射; llc -O2 arm64 实际发射 **fmla.4s v1,v2,v0** NEON 4-lane 融合乘加 (.4s 向量指令 19 处)。

**S2 外推**: (1) com_pos_mega 双开: regime-1 前端 99% 标量不变 (结构性上限在 mujoqo 前端重写);
但 a4 750,924 中的环类 (scalar add 127k + local_load 113k + local_store 26k ≈ 266k/549k a5 ≈ 48%)
属 make_adjoint 辖区且标量槽同样适用 pending-SSA — 预期反向 IR −30~45% (待 mega CPU 直接量, 挂账);
(2) 与前端 vec3 化组合: 前端重写把 regime-1 转为 regime-2 后, 本刀+adstack 线的整向量机器全部生效
  — 组合模型: 前端 vec3 化 (×N 值链合并) × 本刀 (环 3→1, 每邻接槽) × vector adstack (栈机器 3×)。

**未决**: i32 张量 cmp 豁免 (散射 mask 再 −1/点, 需 i32 向量 typing); mega CPU 直接量; mujoqo 前端
vec3 化 (周级); env 不入 offline cache key (A/B 必清 ~~/cache/quadrants, 本刀再证)。
