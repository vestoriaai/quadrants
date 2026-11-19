# 素材-adstack-component-subset 设计稿(读集审计定案 + 条件续行设计)

日期: 2026-11-19。性质: **设计阶段交付, 生产代码零改动**(纯审计 + 本文档; 审计工具在 `/tmp/subset_design/`)。
上游: mujoqo 台账 §六十五(quadrants robostudio-main 2170368a7 的 I2 主攻定位)。本稿回答两个用户纲问题
(**可维护性**与**最低修改面**), 并以 S0 读集审计的实测数据作为设计可行性的硬闸。

---

## 0. S0 读集审计定案(硬闸, 数据先行)

### 0.1 审计对象与方法

- 患者 1: **com_pos_mega 反向核**(§六十五 39.7MB dumps 复用, `/tmp/mega_study/dump/kernel__com_pos_mega_ceba3e50618_0_reverse_grad_a{4,5}_post*.ll`)。
  dump 为 **quadrants IR 文本**(`irpass::print`, `.ll` 后缀是历史命名), 可直接做 use-def 解析。
- 患者 2: **humanoid metal 融合反向核**(本刀新 dump: 固定种子, humanoid nw=8, CPU 臂同构核 metal 融合核;
  工具 `/tmp/subset_design/run_humanoid_dump.py` + `/tmp/mega_study/w_probe.py`, dump 在 `/tmp/ir_humanoid_metal/`)。
- 口径:
  - **静态最坏集**(设计绑定口径): 对每 `AdStackAllocaStmt` 提取全部 lane 级消费点——
    ①primal 读(`stack load top` → 物化 alloca → `shift ptr [A+off]` → `local load`, off 为编译期 const 者
    记入位图, 否则记动态索引); ②整张量消费(select 臂 / 二元算 / matrix_init 元素 / 整载 ⇒ 全宽);
    ③梯度注入(`stack acc adj` 的 adjoint-alloca 全量 store / cmp_eq(iota) 动态 lane 路由 ⇒ 全宽/动态);
    ④push 站写宽度(`stack push` val 的 matrix_init 逐臂 = 恒等携带(旧 top lane) vs 新值臂)。
  - **动态实际集**: 运行时 push×read 实录, 需插装构建; 本刀未测(见 0.5 与 §5 阶段 0)。
- 工具: `/tmp/subset_design/{audit_readset.py, audit_final.py, probe_one.py, probe_ctx.py, probe_writepat.py}`(纯 /tmp, 不入仓)。

### 0.2 com_pos_mega 定案数据(a5 = post-autodiff; a4 交叉核对一致)

栈普查: **147 stacks 全在** (与 §六十五 I1 口径吻合), 其中张量栈 92、标量栈 64(u1/i32 snap/trail, 无 lane 维度)。

f32 payload 栈逐栈(a4/a5 一致, a4 的 load 整载计数更高因 simplify 未清):

| stack | 宽 | ltop 前/后向 | load_top_adj | acc_adj | pop | 前向静态 lane 读 | 前向动态 lane 读 | 整载 | push 站形态 | 静态最坏集 |
|---|---|---|---|---|---|---|---|---|---|---|
| $1415488 | 102 | 20/0 | 19 | **1266** | 19 | **102 lane 全读** | 12 | 12 | 6×matrix_init(**fresh=1**/站) + 12×select_merge(fresh=全宽) | **全宽 102/102** |
| $1415492 | 162 | 61/0 | 61 | 132 | 61 | 0 | 6 | 60 | 60×select_merge(全宽) | 全宽 |
| $1415480 | 170 | 22/0 | 21 | 120 | 21 | 0 | 40 | 20 | 20×select_merge(全宽) | 全宽 |
| $1415484 | 162 | 11/0 | 7 | 132 | 7 | 0 | 60 | 6 | 6×select_merge(全宽) | 全宽 |
| $1415476 | 51 | 12/0 | 10 | 54 | 10 | 0 | 18 | 9 | 9×select_merge(全宽) | 全宽 |
| $1415496 | 27 | 4/0 | 2 | 100 | 2 | 0 | 49 | 1 | 1×select_merge(全宽) | 全宽 |
| $1415249 | 6 | 12/0 | 13 | 41 | 13 | 6 lane | 0 | 10 | 11×(add 累积, 全宽) | 全宽 |

u1 掩码栈 61 个(36×162 / 12×102 / 10×170 / 3×51): 每栈 1 body push(select_merge 全宽),
反向整载消费(whole rev=2/栈)——掩码历史被反向 select 逐 lane 用作路由条件, **语义上天然全宽**。

### 0.3 判决: 静态口径证伪 "反向实际只读 6/102"

1. **静态最坏集 = 92/92 张量栈全宽**(push 字节口径削减率 x1.0–1.2, 实测 full=0.1MB vs subset=0.1MB)。
   "只 push 被读分量"的静态掩码方案(§六十五 I2 原设想)在 com_pos_mega 上**无静态削减空间**。
2. 全宽的四个机制(任一即封死静态掩码):
   - (a) **反向梯度通道全宽**: 反向对多数 payload 栈 **0 个 primal load_top**(梯度只经 acc_adj 注入 +
     load_top_adj 提取, 均为整张量语句);
   - (b) **动态索引分量路由**: acc_adj 的 lane 路由 = `select(cmp_eq(idx 向量, iota), grad, passthrough)`,
     idx 来自数据(loop-carry 游标), lane 集数据依赖;
   - (c) **前向半整载消费**: select_merge push val 本身整宽消费旧 top($1415488 更有 102 lane 静态全读站);
   - (d) **u1 掩码栈语义全宽**: 掩码历史逐 lane 参与 select 路由。
3. **"6/102" 出处考证**: 台账/`/tmp/mega_study` 日志中均无该数字的测量记录(无 runtime trace 落盘)。
   结合 0.3-2(a)——多数 payload 栈反向 primal 读恰为 0–6 个静态 lane——推断原判读只数了
   **primal 读通道**(漏计梯度通道与 push 侧整宽合并), 或来自另一患者的粗读。**按预注册门如实报告:
   该数字不成立, 静态分量子集路线对 mega 患者降级/关闭。**
4. **实测到的真实结构机会**(负结果中的正信息):
   - $1415488 的 6 个 `matrix_init` push 站每站 **fresh=1**(102 lane 中仅 1 lane 写新值, 其余 101 lane
     恒等携带)——**移位寄存器/undo-log 形态在 IR 中真实存在**;
   - select_merge push(`val = select(mask, new, top)`)的 mask 与同核内 u1 掩码栈同构 ⇒ **每迭代实际
     被写的 lane 数是运行时稀疏量**, 这是唯一可能的 >10× 来源——但它是**动态**性质, 静态分析不可达,
     必须 runtime trace 定量(§5 阶段 0)。

### 0.4 humanoid 融合反向核(患者 2, 本刀新 dump 实测)

复现协议: 固定种子 humanoid nw=8 metal 融合臂 + QD_DUMP_IR=1(`/tmp/mega_study/w_probe.py --phase full
--mega 0 --nw 8`, quadrants b4e8ebe7 + mujoqo 9deed5d; adj 编译 34.5s, RSS 1.08GB, qvel.grad nz=216/216)。
dump: `/tmp/ir_humanoid_metal/`(全核 a3→t14 全链)。**注意: CPU eager 路径不复现融合反向核**(physics
分解为小核 + euler 五件套走 IFT 手写伴随绕过 AdStack 域, 与 §六十九补一致)——融合核反向只在 metal 臂编译。

全部 31 个反向核逐一审计结果:

| 核 | 张量栈数 | 总宽 | 静态子集率 | 备注 |
|---|---|---|---|---|
| **_M_c60f346a516(融合步反向, 主患者)** | **0** | 0 | — | 仅 9 个标量栈——**融合步反向无宽栈** |
| _transmission_while_pw | 25 | 79 | x1.6 | 最大张量栈患者, 仍无实质削减 |
| kernel__equality_weld | 15 | 57 | x1.0 | |
| _kinematics_tree | 17 | 54 | x1.0 | |
| _next_activation / _next_position / _flex_* / equality_connect / _apply_ft | 2–10 | 6–39 | x1.0 | vec3/vec6 级窄栈 |
| 其余 20 核(euler/qfrc_smooth/friction_dof/equality_joint 等) | 0 | 0 | — | 纯标量栈或无栈 |

**humanoid 判决**: 张量栈窄(vec3/vec6 级)且少(全模型合计 ~80 个/总宽 ~250 lane), lane 子集可削率
x1.0–1.6 ≈ 无。humanoid 的栈负担在**标量栈 push 条数**轴(与 §六十八 census 1355 push 口径一致),
属 recompute/select-重算线辖区, **与 lane 子集无关**。

### 0.4.1 mega 残余: one-hot 合并族(静态可证的窄机会)

对 mega a5 的 108 个张量 select_merge push 站逐站分类 mask 形态:
- **23 站 one-hot**(`cmp_eq(broadcast(idx), iota(0..W-1))`): 每迭代**恰写 1 lane**是静态定理(非运行时
  假设), 覆盖 3005 lane——此族可用 per-lane undo-log 子栈取得 xW 静态证明削减(push+acc+ladj 全通道);
- **85 站掩码变量更新**(mask = u1 掩码栈 load_top): 全宽 boolean 循环携带语义, 不可证 one-hot, 保持全宽;
- 61 个 u1 掩码栈: 反向整载消费, 全宽(§0.2)。

即: **静态可证削减族只覆盖 mega 张量栈 push 流量的 ~24%(3005/(23×W_onehot+85×W_full) 口径)**,
且该结论只适用 mega 患者(humanoid 无此族)。

### 0.5 两口径对照与可削减率定案(预注册门应答)

| 口径 | mega 实测 | humanoid 实测 | 判决 |
|---|---|---|---|
| 静态最坏集(设计绑定) | 92/92 全宽, x1.0 | 全模型 x1.0–1.6(张量栈窄且少, 融合步反向 0 宽栈) | **静态掩码方案关闭(双患者)** |
| 动态实际集 | 未测; one-hot 族(23/108 站)已静态证明=每迭代 1 lane, 其余族无稀疏性结构依据 | 不适用(无宽栈) | 残余机会仅 mega one-hot 族, 削减面 ~24% push 流量 |

**结论(升级 §六十五 I2 的否证范围)**: "~17× 分量子集历史"作为**通用主攻击路线被 S0 双患者实测
推翻**——①唯一有宽栈的患者(mega)静态最坏集全宽, 可证削减族仅 one-hot 合并的 ~24%; ②生产患者
(humanoid)无宽栈问题(其栈负担是标量 push 条数, 属 §六十八 recompute 线)。t14 406MB 死点的
16× 缩减假设(406.7MB→~25MB)在分量子集机制下**无实测支撑**。条件续行的唯一窄口 = §0.4.1 one-hot
族(per-lane undo-log), 它是"单患者 ~24% 级"优化, 不是周级主攻击; **按预注册门, 本路线降级关闭,
负结果成立**。

---

## 1. 可维护性分析(用户纲第一问)

### 1.1 既有栈管线的事实结构(改动面地图)

管线(auto_diff.cpp, 每 IB 顺序):
```
promote_ssa_to_local_var → replace_local_var_with_stacks(栈诞生: AllocaJudger 判定 + mask-select 合并生成)
→ eliminate_recomputable_ad_stack_pushes(QD_ELIM_RECOMPUTABLE, 固定点迭代)
→ [demote_single_push_straight_line_stacks(QD_DEMOTE_SINGLE_PUSH, stage-0 原型)]
→ make_adjoint(反向生成 + A84 snap 栈) → backup_ssa → coalesce_ad_stack_loads
→ (离线链) full_simplify(post_autodiff) → … → t13 → t14_scalarize → codegen(LLVM/MSL)
```

栈相关全接触点(任何 lane 维度改动必查的 14 处):

| # | 文件 | 触点 | 对 lane 子集的敏感性 |
|---|---|---|---|
| 1 | ir/statements.h | AdStackAllocaStmt(dt, max_size, size_expr, stack_id); entry=2×element | **结构中心**: 位图若入 Stmt 需 QD_STMT_DEF_FIELDS/cloner/printer 全套 |
| 2 | auto_diff/forward_state_spill.cpp | ReplaceLocalVarWithStacks: mask-select 合并、return_ptr 物化、动态索引 eq/iota 合并 | push 形态改写主战场 |
| 3 | auto_diff/make_adjoint.cpp | visit(AdStack*) 五种 + A84 cond snap 栈(若体 push 判定 block_pushes_to_stack) | snap 栈对栈数敏感, 对 lane 宽不敏感 |
| 4 | auto_diff/post_adjoint_cleanup.cpp | BackupSSA(load_top 原地克隆/栈重根) | 对 lane 宽不敏感(逐语句) |
| 5 | auto_diff/eliminate_recomputable_pushes.cpp | 单 push 消栈 + QD_ELIM_CENSUS | 判定按整栈, 不触 lane |
| 6 | transforms/determine_ad_stack_size.cpp | 自适应 sizing + size_expr 常量表达式 | **entry 字节宽变化必须同步** |
| 7 | codegen/llvm/codegen_llvm.cpp | stack_push/top_primal/pop/acc_adj, element_size 取 ret_type | 宽度由类型自然携带(方案③需复核) |
| 8 | codegen/spirv/kernel_utils.h | adstack metadata 数组 | stack_id 对齐, 宽度经 entry_size |
| 9 | runtime/gfx/adstack_sizer_launch.cpp + QD_ADSTACK_HEAP_BUDGET_MB | dispatched rows 按 (stride_f+stride_i) 折算 | **堆预算公式须随宽度改** |
| 10 | runtime/llvm/adstack_lazy_claim/* | 惰性行认领 + heap_grow | 宽度经 metadata |
| 11 | program/adstack/device_bytecode.cpp + max_reducer.h | 静态界归约 | 栈数敏感 |
| 12 | transforms/scalarize.cpp | 17 处 AdStack 触点; t14 逐 lane 标量化 | **主项放大器**: 体积 ∝ W×push 数 |
| 13 | ir/stack_ops / runtime.cpp stack_* 帮助函数 | entry = primal+adjoint 对, u64 头 | 宽度语义 |
| 14 | python 导出(qd.init ad_stack_*)+ 各 env 门 | 配置面 | 新门须入 config hasher 排除表 |

### 1.2 维护场景推演(设计是否自动生效/何时失效)

- **新增一个用栈的 kernel**: 方案①(生成点掩码)与方案②(独立 pass)均按模式匹配自动生效——凡
  select_merge/matrix_init push 形态都走同一改写; 失效模式 = 非标准形态(直接标量栈、StructFor 特形),
  两者天然回退为"不子集"(安全默认)。
- **新增一条用栈的 transform**(如未来 select-重算): 若它复制 push(如 RecomputableChainCloner), 方案①
  的掩码随语句克隆自动保持; 方案③的 per-lane 子栈则要求克隆者理解 lane 配对——**维护税最高**。
- **改 scalarize**: t14 逐 lane 化对"栈元素窄化"自动受益(输入变小), 无需改 scalarize 本身——这是
  栈侧手术优于 scalarize 侧手术的关键可维护性论据。
- **诊断对账**: census(QD_ELIM_CENSUS)/插装(QD_DEBUG_ADSTACK)按整栈计数, lane 改动会使其口径漂移,
  须在 census 行加 width 字段(一行)保持台账可比。

### 1.3 可维护性结论

最小可维护形态 = **独立 pass**(方案②): 单文件、单 env 门、失败即整体回退, 不改任何既有 pass 语义;
方案③(Stmt 结构)触碰上表 14 触点中的 8 个, 是唯一不可接受的维护面。**但在 S0 负结果下, ①②的
静态前提已被证伪, 方案③(动态 undo-log)虽有活路但其维护面本身构成反对立项的独立理由。**

---

## 2. 最低修改面论证(用户纲第二问, 候选方案对比)

| 维度 | ①push 生成点分量掩码 | ②独立后处理 pass(栈 IR 生成后剪枝) | ③AdStackStmt 分量位图 + per-lane 子栈 |
|---|---|---|---|
| 改动文件 | forward_state_spill.cpp(1) + 新 pass 文件(1) | 新 pass 文件(1) + auto_diff.cpp 挂钩(1) | statements.h + forward_state_spill + make_adjoint + determine_ad_stack_size + codegen×2 + runtime×2 + sizer + census ≈ 9–11 |
| 行数估计 | +150–250 | +250–400 | +900–1500 |
| 语义风险 | 生成点改写与 mask-select 合并耦合(同一函数内两套改写交织) | 后处理只见成品 IR, 模式失配即跳过(安全) | 结构改动波及 clone/printer/hash/verify 全套 |
| Census/插装/池兼容 | 需 census 加 width; 插装不敏感; 池(堆预算)按 entry 字节, 窄化自动受益 | 同左, 且可整体 env 关 | metadata/sizer/lazy_claim 三处运行时结构同改, 池与预算必须同步 |
| 回退难度 | env 门单点, 但生成点内改写回退须逐形态验证 | **env 门单点, 关=逐字现状(最优)** | 结构性回退: 默认位图=全宽可逐字回退, 但双形态并存的常驻复杂度不可回退 |
| S0 数据判决 | **前提(静态可掩码)已被证伪** | 同左 | 未被证伪, 但需阶段 0 trace 硬闸先行 |

**推荐**: **不立项进入实施**(S0 双患者硬闸未过, §0.5)。§六十五 I2 "分量子集历史(优先, 周级)"的
路线定位应据此降级; humanoid 侧栈负担移交 §六十八 select-重算线辖区, mega 侧残余 = one-hot 族窄优化
(§0.4.1, 单患者 ~24%, 与 406MB 死点不成比例, 不构成 Metal backward 主路径)。若未来证据变化
(如运行时稀疏性 trace 出证 >8×)再按 §2 的方案②壳重启; 避免重新设计成本, 条件续行形状如下,
**本刀的正式推荐 = 关闭, 以下仅存档**:

---

## 3. 正确性论证(条件续行方案的责任范围)

1. **动态索引最坏集处理**: 静态掩码路线对动态索引读必须取全宽(保守); per-lane 子栈路线天然正确——
   每条 lane 一个独立标量栈, push 仅在该 lane 被写时发生(select mask 逐 lane 化), 读侧 load_top 即
   "该 lane 最近一次写的值", 语义与整宽栈逐 lane 等价。铁律: **任何 lane 的任何静态形态消费点
   (整载/动态索引/掩码)未被子集分析覆盖 ⇒ 该 lane 不得入子集**(§0.3-2 四机制就是本刀的反例清单)。
2. **别名与原位覆写(§五十九 ABA 教训)**: AdStack 槽位经 runtime 惰性认领(lazy_claim)与 A1 flush 线
   已知的槽位复用损坏模式同源。per-lane 子栈会把 1 个宽栈变 W 个窄栈 ⇒ 栈数 ×W 级增长, **槽位/VA
   复用压力同步放大**——设计上必须(a)保留 stack_id 单调分配, (b)堆预算按子栈合并计算, (c)复用
   QD_ADSTACK_HEAP_BUDGET_MB 折算门, (d)A1 教训: 任何"释放后复用"敏感路径保持 flush=0 安全模型
   不动。ABA 回归门: 三梯度 sha + overflow 计数器(S=256×5 轮零 overflow, 仿 adstack-sizer 线门 a)。
3. **与 A84 快照孪生机制的协同**: A84 孪生是 **host 侧 ndarray 快照**(euler scratch 原位覆写保护,
   `_copy_pairs` 合批通道), 与 kernel 侧 AdStack **无共享数据通路**——掩码/子栈化不改变 snap 语义
   (§五十九显式 snap 刷新通道记录的是覆写前快照的时序, 不读栈)。真实交互点只有一个:
   euler 五件套不走 AdStack(§六十九补), 子集 pass 对其零触碰。UT 需含 euler 五件套梯度逐位门以证隔离。
4. **移位寄存器特形($1415488)的正确性陷阱**: fresh=1 站的"恒等携带"成立依赖 push val 逐臂可判
   "本臂 = 旧 top 同 lane 的直载"。优化 pass 若把该臂折叠成整宽 select 或重排 lane 顺序即破坏判定——
   故该特形的利用必须放在 full_simplify **之前**的 IR 形态(或做成形态匹配失败即放弃的保守 pass)。

---

## 4. 分阶段施工图(存档: 仅当未来证据推翻 §0.5 关闭判决时生效)

**阶段 0(先决硬闸, ~2 天): runtime 掩码稀疏度 trace**(one-hot 族以外的栈须先证稀疏; one-hot 族
已静态证明, 无需 trace)
- 内容: 在 QD_DEBUG_ADSTACK 插装基建上落一个 per-lane 写掩码实录(select_merge 的 mask 逐 lane
  popcount × 每迭代), 固定种子 humanoid nw=8/64 T=3 + com_pos_mega 双患者, 输出每栈每迭代
  "实际写 lane 数"分布与字节加权削减率。
- 验收门: 报告字节加权削减率 R。**R < 5× ⇒ 线关闭(终局); R ≥ 8× ⇒ 准入阶段 1**; 5–8× 之间 ⇒
  移交用户裁决(与 F-g-3 select-重算线的机会成本对照)。

**阶段 1: 单核 humanoid 原型(~1 周)**
- per-lane 子栈 fission pass, 仅对 select_merge 形态且 W ≥ 32 的栈启用。
- 验收门: a.三梯度 sha256 逐位全等(复用 fg3/bptt UT); b.反向 IR 语句数与 t13 体积降幅 ≥ R×0.8;
  c.test_return 46/46; d.门关臂 census 逐字=生产基线。

**阶段 2: 全模型(mega/pendula/flex 域) + 通用化(~1 周)**
- 验收门: a.全模型逐位; b.栈数增长 ≤ 预算(QD_ADSTACK_HEAP_BUDGET_MB 不破); c.1630 kernel 编译零崩溃。

**阶段 3: Metal t13 直出可编译性单点实验(§六十五 挂账)**
- 阶段 2 的 IR 直出 t13 级 Metal/SPIR-V, 目标 ≤25MB 可编译(对照死点 406.7MB)。
- 验收门: 编译 rc=0 + 逐位; 失败亦为合格交付(挂账关闭/转链拆分)。

**阶段 4: UT 固化 + census width 字段 + 文档回写台账(~2 天)**

---

## 5. 风险登记表

| 风险 | 等级 | 缓解 |
|---|---|---|
| 位精确纪律: lane 重排/压缩改变浮点求和顺序 | 高 | 子栈不改 lane 内算术顺序; 禁 lane 压缩(保位图稀疏布局, 不做 dense 打包) |
| 动态索引路径漏判 ⇒ 静默梯度错 | 高 | 阶段 0 位图工具即漏判检测器; 保守默认=不子集; 逐位门每阶段必过 |
| 栈数×W 放大 ⇒ 槽位/VA 复用压力(A1/§五十九 ABA 族) | 高 | 堆预算门+overflow 计数门; flush=0 安全模型不动 |
| 与 F-g-3 select-重算线合流点: 两者都改 push 形态 | 中 | select-重算在 eliminate 层(消 push), 子集在栈形态层(窄 push); 顺序: 先 eliminate 后 subset; census 加 width 后可对账 |
| 构建互扰(与其他在飞线共用 build 树) | 中 | 实施波次须独立 worktree + 全新 venv(仓库纪律) |
| 回退难度 | 低(②壳) / 高(③核) | env 门 QD_ADSTACK_LANE_SUBSET 三态: 0=逐字现状, 1=仅 f32 select_merge, 2=全形态 |
| 台账数字漂移(§六十五 406.7MB 等基线) | 低 | 所有对比臂双跑(门开/关)并记录 quadrants commit |

---

## 6. UT 清单(条件续行; 阶段对应 §4)

- 阶段 0: trace 工具自检(合成 mini kernel 已知稀疏度, 工具输出必须复现); 双患者分布报告落盘 /tmp → 归档。
- 阶段 1–2 通用门: ①三梯度 sha256 逐位(含 ctrl 全零物理必然臂) ②test_return 46/46 ③门关臂
  census 逐字 ④S=256×5 轮零 overflow(adstack-sizer 门 a 复用) ⑤CPU FD 锚逐位 ⑥新 pass 形态
  失配负对照(非 select_merge 栈必须原样存活, 结构断言) ⑦per-lane 子栈数断言(|子栈| ≤ 位图宽)。
- 阶段 3: Metal 双臂 rc=0 + 编译产物字节量对比落台账。
- 邻接回归: plan_ad_ift / bptt / plan_ad_reverse 三套件分进程零回归(§六十六 d 门形态)。

---

## 7. S2 细节补全

### 7.1 分量位图存储形态(方案③内部)
- **推荐掩码旁路**(不在 AdStackStmt 加字段): 位图作为 fission pass 的私有 IR 附属
  (`std::unordered_map<AdStackAllocaStmt*, std::vector<bool>>`, pass 生命周期内有效), 栈本身被替换为
  W 个标量子栈后位图即消费完毕——**避免触碰 QD_STMT_DEF_FIELDS/cloner/printer**。
  代价: pass 间不可传递(若未来多 pass 需要位图, 再议 Stmt 字段)。
- 子栈布局: 不做 lane 压缩(dense 打包), 保 index=LaneIndex 的稀疏子栈数组, 读侧索引零翻译
  (位精确纪律, §5-1)。

### 7.2 与 A84 合批拷贝(_copy_pairs)的相互作用
- _copy_pairs 是 host 层 ndarray 合批(mujoqo ad_ift.py stage-C), 拷贝对数量由快照域字段数决定,
  **与 AdStack 宽度无关** ⇒ 掩码/子栈化不减少拷贝对数。§六十五 "copy 通道 ~19%" 指的是
  **kernel 内提取式全量 copy 通道**(ReplaceLocalVarWithStacks 的 load_top 物化 alloca + 逐 lane
  store/load 三连), 不是 _copy_pairs。该通道的削减随栈宽窄化自动发生(物化 alloca 从 Tensor(W) 变标量),
  无需改 _copy_pairs。S0 实测佐证: $1415488 单次 load_top 的物化三连 = 102 组 alloca+store+shift+load。

### 7.3 回退开关矩阵(每阶段独立 env 门)

| env 门 | 默认 | 语义 |
|---|---|---|
| QD_ADSTACK_LANE_SUBSET=0/1/2 | 0 | 0=逐字现状; 1=仅 f32 select_merge 栈; 2=全形态 |
| QD_ADSTACK_LANE_SUBSET_MIN_W | 32 | 宽度门槛(小栈不子集, 避免 snap 栈误伤) |
| QD_ADSTACK_LANE_SUBSET_TRACE | 0 | 阶段 0 trace 模式(只记录不改写) |
| QD_ELIM_CENSUS(既有)+width 字段 | 关 | 对账口径 |
| QD_DEBUG_ADSTACK(既有) | 关 | canary/overflow 计数复用 |
| QD_DEMOTE_SINGLE_PUSH(既有) | 关 | 与子集 pass 顺序: demote 先行(消死栈), subset 后行 |

### 7.4 阶段间里程碑数值(预期, 以 com_pos_mega 为锚)

| 阶段 | 反向 IR 语句(t13 口径) | SPIR-V | 依据 |
|---|---|---|---|
| 现状 | 155,861 | 406.7MB(t14 后, 死点) | §六十五 实测 |
| 阶段 0 后 | 不变(trace 不改写) | 不变 | — |
| 阶段 1 | ×(1/R), R 为 trace 实测削减率(R 未证, 上限 = Σ W_dyn×push/W×push) | ∝ 同 | t14 体积 ∝ W×push 数 |
| 阶段 3 目标 | — | ≤25MB(可编译性未知, 单点实验) | §六十五 挂账 |

S0 静态口径下的 R 实测值 = **x1.0(com_pos_mega 全部 92 张量栈)与 x1.0–1.6(humanoid 全模型, 最大单核
_transmission_while_pw x1.6)** ⇒ 静态路线里程碑全线无效, 此表仅在阶段 0 的动态 R 出证后才有意义——
**这正是把阶段 0 设为先决硬闸的原因**(而关闭判决下, 该表整体为存档)。

---

## 8. 本刀交付物清单

- 审计工具(只读, /tmp/subset_design/): audit_readset.py / audit_final.py / probe_*.py /
  run_humanoid_dump.py。
- 数据落盘: /tmp/subset_design/audit_a5.json(逐栈位图 JSON)、/tmp/ir_cpu_humanoid(CPU 臂全链,
  证伪 CPU eager 复现路径)、**/tmp/ir_humanoid_metal/**(metal 融合臂 31 反向核 a3→t14 全链, 本刀新 dump)、
  /tmp/mega_study/dump(com_pos_mega, §六十五 存量)。
- 本设计稿(quadrants docs/paper/, 零生产代码改动; mujoqo/quadrants 工作树核对见交付报告)。
