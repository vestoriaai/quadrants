# §一百二十三 机理(b) 治本第二刀(sizer2)探针集 — 运行方式与结论摘要.
#
# 结论摘要(倍增变换定位 + 方案定案 + 验收数字):
#   1. 倍增变换定位(逐段 push 位点 census, ir_stage_census.py / QD_DUMP_IR=1):
#      broadphase reverse_grad t1 per-task 变换中 **只有 14_scalarize 倍增 push 位点**
#      (294 after_offload → 655 t1_14_scalarize; alloc 103 → 210)。语义 =
#      scalarize::visit(AdStackAllocaStmt/PushStmt) 把 Tensor 型 adstack 拆成
#      num_elements 个标量栈、每个标量 push 各归各栈(lockstep, scalarize.cpp 注释自证
#      "they share its depth exactly", 且 size_expr/max_size 逐组件克隆)——**对每栈深度
#      深度中性**。其余 per-task 段(01..13)push 位点零变化。
#      ⇒ push 位点倍增(294→640/655)不是容量欠配的因, 是同因(张量化 reverse 体)的果。
#   2. 真深度驱动(定案): kernel__nxn_broadphase_det 的 `count`/`cid` 循环计数器 local
#      被 ReplaceLocalVarWithStacks 变成 adstack, 循环体每迭代净 push(positive loop 类)
#      ⇒ 每线程深度随 trip 复合。mujoqo 测试口径 ad_stack_size=256(固定容量)而
#      determine_ad_stack_size 只处理 max_size==0 的 adaptive 栈 ⇒ 固定栈被整体跳过,
#      容量恒 256 < 真实需求 512<need≤768(bisect 口径) ⇒ GUARD 每跑必饱和(=§一百二十三
#      deterministic 检出)。fixture 实测 ngeom=20/npair(triu)=190/filtered=161/nworld=8
#      (n1_probe)——深度不止 __n1 单循环, 含嵌套/多段循环复合。
#   3. 方案定案(任务结构 2 = b 变体 "倍增/循环语义并入 sizer" + 固定栈抬升, v2 形态):
#      a(sizer 后置重跑)被否决: 05_cpu_mt 的 chunk wrapper 界(min/bit_shl)在 SizeExpr
#        文法外, 后置重跑会把今天能解的形态变 hard-error(resolve_range_for_end 注释
#        自证 sizer 必须跑在 make_cpu_multithreaded_range_for 之前); 且 per-task 分裂后
#        跨任务 GlobalTemporary 解析断链 + worker 线程 QD_ERROR 会 abort 进程。
#      实现(v2, 在既有 sizer 时位 compile_to_offloads 尾, pre-transform 形态):
#        (i)   ArgLoadStmt(i32/i64) 入文法(SizeExpr::Kind::ArgScalar, launch 期 typed
#              slot 读 + ArgScalarObs 值比对缓存失效 + 设备字节码 host-fold 为 Const +
#              diagnose snapshot 镜像)——`for e in range(__n1)` 可解, `range(__n0*__n1)`
#              乘积经 expr_mul 动态 Mul 节点自动可解(任务项 3)。
#        (ii)  固定容量栈抬升, 按 CFG phase-1 DP 分类(ControlFlowGraph::
#              determine_ad_stack_size 新增 fixed_results 出参):
#              - balanced 类(多数) → DP 紧确界, 编译期抬 max_size, **不发布 size_expr**
#                (launcher 路径与抬升前逐位同构, 零 per-launch 开销);
#              - positive-loop / 跨 offload deferred 类(深类, broadphase counter 栈所在)
#                → structural walk 可解时发布 size_expr=Max(配置, 界)(per-launch 抬,
#                永不低于用户 floor); 不可解则静默保持配置(无新 hard-error, GUARD 仍是
#                检测器)。
#              v1(对所有固定栈一律发布符号树)曾测得 wall +2.8%(每-launch 树求值), v2
#              phase-1 分类后 per-rep 交替 A/B 归零。
#      pre-transform 界对 post-transform 核的可靠性: scalarize 深度中性(见 1);
#      05_cpu_mt 的 chunk 并集=原 range 且 stack_init 随任务体重入重置(alloca-scope
#      stop 已建模), 单次任务体执行的界即每线程界——可靠。
#   4. 验收数字(全绿):
#      - 门a: 4 个 contact xfail 全 XPASS(strict)(真绿) + QD_OOB_SOFT 位点清单与
#        §一百二十二 基线全等(transmission 哨兵+seg lane 假阳性, 零新增) +
#        QD_ADSTACK_CHECK=1 全程无检出 + QD_DEBUG_ADSTACK 实证 per-launch heap stride
#        抬升(总 stride ~2.2×基线, 深类栈按真需求扩容)。
#      - 门b: test_adstack 714P/1S/7XF 与基线全等; test_return 46/46; bptt 11P;
#        plan_ad_reverse 4P+2S+2XPASS(strict) / plan_ad_ift 5P+2XPASS(strict)
#        (XPASS=marker 翻回前预期态)。quadrants 侧 test_adstack 的 4 个 detector 契约
#        测试(overflow_raises/flag_resets/multithreaded/teardown, 8 例含 metal 臂)内核
#        改为 int(f32 field) 界(文法外)以维持"misconfiguration 不可预见"前提——修
#        复后 const trip 会被自动抬升而不再溢出。
#      - 门c: 冷编译 bptt 套件 A/B 中位 25.41s vs 25.31s(+0.4%≤3%); wall 20 cycles
#        per-rep 轮臂交替(修/基同轮消漂移) 10 对: fix 中位 2.1338s vs base 2.1365s,
#        paired +0.11%(早先顺序测得的 +2.8% 为机器 epoch 漂移伪影, 交替测法为准)。
#   5. 探针:
#      ir_stage_census.py     - QD_DUMP_IR 场景全核 IR dump + broadphase 逐段 push/alloc
#                               census(倍增变换定位证据)
#      capacity_probe.py      - 修复后场景重放, QD_DEBUG_ADSTACK=1 打 adstack_heap stride
#                               (容量抬升实证), 全程无 Adstack overflow(=XPASS 实证)
#      census_fixed.py        - QD_ADSTACK_CHECK=1+QD_OOB_SOFT=1 双门 census(无检出=真绿)
#      compile_time.py        - 冷编译口径(注意: 修轮跑完全部 cycle、基轮在中途 overflow
#                               abort, 编译工作量不对称, 仅作参考; 正式 A/B 用 bptt 套件)
#      wall_one_adaptive.py   - wall_one 的 ad_stack_size=0 变体(本场景 adaptive 两轮都
#                               hard-error[while-spec 文法外], 不可用, 仅存档)
#   运行目录: cd /Users/mini0/Code/mujoqo && DUMP_DIR=/tmp/sizer2_ir(或 QD_DEBUG_ADSTACK=1) \
#     _port.venv-vecsel/bin/python /Users/mini0/Code/quadrants/wt-sizer2/_probe/sizer2/<script>
