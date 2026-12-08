# cuda-bringup K1-K6 修复线 — 开发任务书(2026-12-04)

> 上游证据链: mujoqo `docs/cuda_accel_ledger_2026-12-02.md` §76.5-§76.18 +
> `docs/TODO_卡点与修复点.md` §一(K1-K6)。本任务书 = 该线的开工件(qd 流程:
> 无任务书不开工)。

## 0. 环境与资产定版(2026-12-04 复验)

- 生产 venv: `repos/simtest/mmjlab/.venv`(py3.13) = **dev20 wheel .so**
  (md5 72234413…, 从 `/tmp/qd_wheel_out/quadrants-0.1.dev20+g491273581.d20261202-*.whl`
  重装; 12-04 14:14 前 venv 里装的 backup_good(md5 e0a973e1…)是另一构建,
  与 wheel 产物不同但行为一致 — 两构建均已 A/B)。
- 生产基线(该 venv): AD tape-AD 臂 `QD_BPTT_ROLLIFT=0 bench_ad_vs_mjx.py qd 4096 3`
  = **15.9-16.1ms/cycle** ✓; bench 已 pin 该臂(bench_ad_vs_mjx.py)。
  **本线一切 A/B 不得动生产 venv** — 实验 .so 一律装 clone venv
  (`cp -a repos/simtest/mmjlab/.venv /tmp/venv_engine && 安装实验 .so`)。
- 本 worktree = `mujocoqd/cuda-bringup` @ 4912735 + 未提交 delta(+524 行/16 文件,
  即"12-02/12-03 delta 集")。**当前 delta 态构建 = 已知坏**(写不可见, §76.18)。
- git: 本机 git 在 `/home/qwe/gitroot/usr/bin`(export PATH 前置); 无 OS git。

## 1. 判决(问题定义)

| # | 问题 | 已证证据 | 假设根因域 |
|---|------|----------|-----------|
| K6 | 4912735 链接坏: `cuda_device.cpp` 调 `init_capture_arena` 但定义未入提交 → HEAD 构建 ImportError | wheelN2(HEAD+回滚)留 dist/; env 字符串盘点 | capture-arena 基础设施(py 侧调用点已提交, C++ 实现只在未提交 delta) |
| K1 | launch 执行/写回回归: 发射成功但写不可见(H2D + kernel store 全失效); 全配置旋钮穷尽无效 | ctrl-vis 12 行复现器(§76.12); .so 单变量 A/B 铁证; 四旋钮矩阵(§76.13) | delta 的 arg 分发链(arg-SHA/resolve 3-arg/零参/私有 args 交互) |
| K2 | 标量链族 codegen 坏 store: `_subtree_com_init`/`_subtree_accumulate_vec3`/`_subtree_div` 写零(mega off 口径) | chain_probe 逐内核矩阵(§76.14-76.15); dev20 同探针 ✓ | codegen_llvm 12-03 delta(05:41) |
| K3 | fresh-JIT 首跑竞态: 首编期发射丢写, 缓存后复跑正常 | chain_probe 二跑对照 | 编译/发射时序(module_load ILLEGAL 同族) |
| K4 | 显式流 tape-AD 反向数值坏: 非 legacy 流零梯度 + 错误不动点 6.749e+06 | §76.3 四旋钮矩阵 + sanitizer 实录 | 全链确定性归约/流有序分配器可见性(T4) |
| K5 | 跨测试 tape 记账失效: pytest 3-test 组合 nrec 33→0 | QD_CHAIN_DBG 仪表已备 | tape/发射记账状态残留 |

**判定顺序 = K6 → K1 → K2 → K3 → K4 → K5**(K6 是一切 HEAD 构建的前置;
K1/K2 同源可能性高——写可见性单一根因可同时解释两卡点)。

## 2. 方案(两阶段 bisect)

**阶段 A(K6): HEAD 可构建性修复**
1. 只取 delta 中 `init_capture_arena` / `memset_capture_safe` /
   `malloc_async` 图属缓冲相关 C++ 定义(hunk 级), 不带其余 delta。
2. ninja 增量构建 → clone venv 装 .so → banner 验 commit 49127358 →
   ctrl-vis 12 行复现器跑通(|ctrl0|max>0)。
3. 反证判据: 若 HEAD+arena 定义仍 ImportError/写零, 则 arena 定义不是唯一缺件,
   扩大 hunk 集合逐个补(每次一步, 记录)。

**阶段 B(K1/K2/K3): delta 二分**
1. 基线锚 = 阶段 A 产物(好态)。每次 A/B: 从当前态**撤一个文件/hunk 组**
   (git stash 或手动还原)→ ninja → clone venv → 复现器。
2. 文件优先级(按 §76.18 嫌疑名单):
   `kernel_launcher.h`(arg-SHA 影子/私有 args) → `cuda_driver.cpp/.h`(arena/
   memcpy_htod_capture_safe/malloc_async) → `cuda_device.cpp`(分配器路径) →
   `jit_cuda.cpp`(module_load) → `offload.cpp`/`statement_usage_replace.cpp`
   (codegen 侧) → `codegen_cuda.cpp`/`llvm_compiled_data.h`(K2 线) →
   `program.cpp`/`statements.cpp` → py 侧(`kernel.py` C1 门翻默认/`impl.py`/
   `_ndarray.py` — py 单独 A/B, 不需重编)。
3. py 侧先行(零编译成本): 生产 .so + 仅回滚 `kernel.py` 的
   `QD_LAUNCH_FAST` 默认(翻回 "1")对照 — 已知: 翻回后 770→645ms(仍坏),
   证明 py C1 门非全因, 但需独立定位 py 侧贡献。
4. 每定位一个坏 hunk: 修复(不是简单删除 — 需理解其意图, 见各文件头注释)
   → 验证 → **小步 commit**(纪律: 洋葱式逐层 commit)。

**阶段 C(K2): chain_probe 标量族矩阵** — 用 `_probe/mb_snh_chain_probe.py`
同款方法论在 clone venv 逐内核对照(`_subtree_com_init` 期望 |s|=7.1544),
修复后全矩阵绿。

**阶段 D(K4/K5)**: 依赖 A-C 的干净引擎。K4 复现 = mujoqo `probe_stream_grad_split.py`
/ `probe_rev_graph.py`(会话流 ctrl.grad 4.05e+08 → 错误不动点); K5 复现 =
pytest 3-test 组合 + QD_CHAIN_DBG=1。修复域: 引擎流语义/归约确定性。
反证判据: 显式流反向 |ctrl.grad|max 与 legacy 流同量级(5.341e+07 ± 数量级内)
且跨周期确定。

## 3. 验证方案

- 每步构建后必跑(全部 clone venv, PYTHONPATH=mujoqo):
  1. ctrl-vis 12 行: `_BpttCase(4)` 一步 |dqvel| ≈ 0.319, `|ctrl0|max ≈ 0.121`
     (dev20 参考值);
  2. chain 探针: 标量族三内核非零;
  3. `QD_BPTT_ROLLIFT=0 bench_ad_vs_mjx.py qd 4096 3` ≤ 17ms 且 FD 门绿
     (nw=1 rel<2e-3);
  4. `QD_ARCH=cuda pytest mujoco_qd/_src/forward_test.py -q`(先在 18F 基线,
     不得新增);
  5. bptt 门: `pytest mujoco_qd/_src/bptt_test.py -q -k "ctrl_grad_nonzero or t2_t3"`。
- **反证判据总则**: 修复后若仍写零 → 该 hunk 非根因, 回滚修复继续二分;
  修复后好但复现器对 dev20 也偶发零 → 复现器本身有环境敏感, 先修探针。
- GPU 纪律: 全部 GPU 运行持锁 `/tmp/qd_gpu.lock`(flock 独占); 与 L2 线
  (mujoqo tile_cholesky)共享单卡。

## 4. Footprint 预算(白名单)

- 允许改: 本 worktree 的 delta 16 文件(hunk 级回滚/修复) + 新增
  `_probe/` 诊断件 + `docs/cuda_k1_k6_development_spec.md`(本件) +
  ledger 条目回写(mujoqo 侧 docs, 经协调人)。
- **禁止**: 生产 venv(.venv simtest/mmjlab)任何改动; mujoqo 主树文件
  (只读参照); `git checkout` 整文件回滚(编辑事故纪律 §A27)。
- commit 纪律: 每个独立修复/定位一个 commit, message 引用 K# + 证据。

## 5. DoD

- [ ] K6: HEAD+arena 最小集构建 → 复现器绿 → commit。
- [ ] K1: 写可见性恢复(12 行 + 四旋钮矩阵全绿), 根因 hunk 定位 + 修复 commit。
- [ ] K2: 标量族 chain_probe 矩阵全绿(mega off 口径)。
- [ ] K3: fresh-JIT 首跑写可见(QD_OFFLINE_CACHE=0 冷路径复现器绿)。
- [ ] K4: 显式流反向梯度数值恢复(§76.3 判据)。
- [ ] K5: pytest 组合 nrec 记账恢复。
- [ ] 回归门: §3 全套在终态 .so 上绿; 生产基线 15.9-16.1ms 不回退。
- [ ] ledger/worklog 回写(§76.19+)。

## 6. 结果账(2026-12-04, K1-K6 线收口 + F4/F5; ledger §76.19+ 回写草稿, 经协调人入账)

### §76.19 K6 收口: capture-arena 基础设施入提交 (commit 020454e)

- cuda_driver.cpp/.h(arena bump 分配器 + memset_capture_safe)+ cuda_device.cpp
  调用 hunks(ctor 64MB 预增长 QD_CUDA_CAPTURE_RESERVE 门 / memset 路由/
  capture 回退记账)入分支; ninja 增量 + 全引擎对象清洁重编双验证; banner
  commit 49127358 ✓; ctrl-vis 0.121/0.319 = dev20 参考值逐位一致。
- **勘误 §76.16**: "提交 4912735 本身 = 链接坏(cuda_device.cpp:37 调
  init_capture_arena)"与实际 HEAD 不符 — `git grep init_capture_arena 4912735`
  全树零引用。该描述应为 delta 半应用态(device.cpp delta 已应用而 driver.cpp
  delta 遗失)的误记; HEAD 本身可构建。

### §76.20 K1 终判: end_stmt demotion 发射半边缺失 = 写不可见根因 (commit 257b704)

- 二分链(ninja 清洁重编排除陈旧对象): capture 三件组无罪(撤后仍红)→
  transforms 对锁定 → 冷编译单变量: `QD_CUDA_DEMOTE_END=0` 绿 / 默认红。
- 根因: 12-01 "CUDA end_stmt demote" 特性(默认 ON)只有变换+codegen 序列化半边
  (offload.cpp / codegen_cuda.cpp range_bound RPN / llvm_compiled_data.h);
  **消费方(外层函数 prologue 求值 + launcher 紧凑 grid/空区间跳过)全树不存在**
  (grep 仅产出侧)= §76.16 遗失件家族三号(编号 **F7**, F6 已被占用)。demote
  生效时内核 prologue 仍读未写入的 global-tmp 端点 → 零迭代 → 全部 store 静默
  消失(H2D fill 内核亦经 range-for → from_numpy 同死)。
- 修复 = 特性默认翻 OFF 休眠(`QD_CUDA_DEMOTE_END=1` 显式启用), 代码全保留。
  K1/K2/K3 验证即"已随 12-03 delta 撤销恢复"态的实证: battery 全绿(下条)。
- 遗留: +2ms/周期(18.2 vs dev20 同刻交错对照 16.0-16.2, 与 §21.13 demotion
  收益账 166→84 launches 自洽)— F7 重实现消费方后回收。

### §76.21 K4 终判 + 修复: fill_ndarray 硬编码 legacy 流 = 显式流反向腐蚀 (commit e6ac4bd)

- 复现(探针 QD_BPTT_ROLLIFT=0 tape-AD 臂, nw=4096): default 5.3408700e+07 /
  explicit 6.7485280e+06 — §76.3 两值逐位复现。
- 根因: CPU-10 补充 33(4912735, 已在 dev20)把 AD 梯度擦除 fill(~162/cycle)
  从 sync memset 改为 `memsetd32_async(..., nullptr)` 硬编码 legacy 流; 会话流
  (CU_STREAM_NON_BLOCKING)与 legacy 无隐式同步 → ad_ift 逐段 `.grad.fill(0.0)`
  卫生清零与反向原子累加互踩(清零后到→进度抹零→12.6% 不动点; 陈旧段叠加→
  7.6× 膨胀; 交错时序逐周期变→非确定)。默认流同流有序=正确; FD 反向无链中
  清零=不受影响 — 与 §76.3 全部观察一致。
- 修复: fill 走 thread_local 当前发射流(stream_=nullptr 时=legacy, 默认态逐位
  不变); memset_capture_safe 同族 nullptr→当前流回退。
- 判据达成: 修复后 **explicit == default 逐位一致**(g[:3] 全等,
  maxabs=53408700.0, 双进程确定), 错误不动点消失; 默认路径回归门不变。

### §76.22 K5 收口: 当前树不可复现 (6 次尝试全绿)

- 组合: pytest 3-test(ctrl_grad_nonzero+vfd_mass+t1)±(-s)×两代 py(12-03
  clone-venv / HEAD-era venv_head_py) + 进程内等价探针×2(含 FD 腿逐字复刻) +
  `QD_LAUNCH_FAST=1`。全部 nrec_mid=33 健康、kmodes 空、fused-vs-chained
  rel=0.0(T=1 逐位)。
- 判定: 12-03 wheel 时代 artifact — 现树状态已吸收(候选因: K1 demotion 休眠
  消除了 launch 侧记账面 / mujoqo 侧 fresh-case 隔离 / C1 默认 OFF)。
  QD_CHAIN_DBG 仪表(chained_pre/enter/poststep/kmodes)留档健康基线
  (nrec=33/34, non-NONE {})。

### §76.23 F4 重实现: step-capture 冷槽回落 = 捕获 arena (commit a64fa52)

- 修复 §76.5 追踪七: 冷 scratch 入窗不再 poison — capture_arena_alloc(零
  driver 调用, 图外预增长块)+ 冻结 pinned staging(g_capture_private_pinned
  停泊)+ 捕获 H2D 节点; 图重放每周期重灌冻结参数字节; **不写回 launcher_ctx**。
- **实证修正设计**: ledger 记载的 malloc_async 图属缓冲方案被实验否决 — 窗内
  malloc_async 烤入图 mem-alloc 节点, CUDA 禁止带活 alloc 节点的 exec 重复发射
  (第二次 cuGraphLaunch = CUDA_ERROR_INVALID_VALUE, 2026-12-04 复现)。arena
  提供同等"随图常驻"存储而无 alloc 节点。arena 枯竭→poison(原行为)。
- 连带修复: 补28 private-args 分支加 warm 门(原冷槽+private 会 memcpy 进
  null scratch); finalize 的 private-args 释放 mem_free_host→HostMemoryPool::
  release(pool=mmap 子分配器, cuMemFreeHost 报 INVALID_VALUE, 探针 teardown
  实录)。
- 验证: `_probe/k_f4_coldslot.py` F4-COLDSLOT PASS(引擎级 step-capture:
  handle≥0 无 poison / 重放×2 逐位正确 / 窗后 eager 独立生长)。probe_fwd_graph
  全量 parity 验证被 §66.4 mega 反向编译坑(>50min 族)阻塞, 留待 F7 后窗口。

### §76.24 F5 重实现: on_cuda_device 探测 sync-retry (commit e3ba962)

- 单次 MEMORY_TYPE 探测与流序 alloc/free 在途竞态(§76.16 sanitizer 病址):
  仅在探测**报错**(非干净 host 答案)时 cuCtxSynchronize 排空上下文(覆盖
  NON_BLOCKING 会话流 — legacy NULL 同步不覆盖)后重试一次; 干净答案零开销。
- 验证: sanitizer memcheck 冒烟 — 重试恰在 driver 报错路径生效(cuda_utils
  cpp:23 首探→:27 重探栈帧成对), 分类功能正确, dev20 同探针对照 PASS。

### §76.25 终态 battery(clone venv, 冷编译, GPU 持锁)

- ctrl-vis |ctrl0|max=0.121 + |dqvel|=0.319(=dev20 参考值逐位)✓; K1 冒烟
  H2D/store/tape-grad 全可见 ✓; FD 门 nw=1 rel=1.941e-03(<2e-3)✓; K2 门
  mega-off ctrl_grad_nonzero+t2_t3 = 2 passed ✓; forward_test 18F = 基线
  (138 passed)✓; fresh-JIT(QD_OFFLINE_CACHE=0)✓; bench 4096 = 18.2ms
  (+2ms, F7 回收项)。
- 提交链: 020454e(K6)→ 257b704(K1)→ e6ac4bd(K4)→ a64fa52(F4)→
  e3ba962(F5)。生产 venv 全程未触碰(冒烟 A/B 用只读运行)。

### §76.26 F7 完成: demotion 消费方两半落地, 默认恢复 ON, 16.1ms 收口 (commit 4dcc376)

- 内核 prologue 半(codegen_llvm.cpp get_range_for_bounds): demoted end 在任务
  前导直求 — **必须自底向上重发整棵克隆子树**: 克隆驻留在 offloaded body 头部
  (语句所有权, A37 课), body 发射已把操作数降到 per-thread body 函数内且
  llvm_val[] 缓存内层值; 单点重访会从外层函数引用内函数值(跨函数 use,
  verifyFunction 拦截: ext_arr_to_ndarray *_kernel_0_range_for, 实录)。结果
  i32 带符号 cast。
- launcher 半(kernel_launcher.cpp): eval_range_bound_ops(range_bound RPN:
  Const/ArgScalar/ArgShape/13 整数双目, get_struct_arg_host 宿主安全读)→
  紧凑 grid_dim(ceil(iter/block_dim), 钳到 codegen grid)+ 串行路径空区间
  跳过(组路径跳一格 grid=1 — 组内跳发会破 fork/join 记账)+ **adstack 堆行数
  修正**(resolve_num_threads 对 demoted 任务 end_offset=-1 → end 读作常量 0 →
  0 堆行; 反向任务带 adstack 时会腐坏存取槽 — F7 前该组合不可活)。
- offload.cpp 默认恢复 ON(QD_CUDA_DEMOTE_END=0 退出), 注释含 K1 全案。
- 验证(demotion ON 冷编译): K1 冒烟 ✓ / ctrl-vis 0.121/0.319 ✓ / FD 门
  1.941e-3 ✓ / K2 门 2 passed ✓ / K4 explicit==default 逐位 ✓ / fresh-JIT ✓ /
  **bench 4096 = 16.1ms**(休眠期 18.2 → dev20 同刻 16.0-16.2; §21.13 收益回收,
  DoD ≤17ms 达成)。
- **forward_test 抖动定案(重要)**: DiscreteIntegrator 族本机 run-to-run flaky
  — 同 build 同 env 连续两跑 = 23F/22F, 失败名单随机漂移; 今日跨多构建读数
  18-23F; demotion ON(20F) vs OFF(21F) 分布重叠 = 无可归因回归。"18F 基线"
  是噪声族的单次抽样, mujoqo 侧观察项(阈值边缘族, 非本线引入)。

### §81.2 缺陷E 修复草稿(2026-12-04 二召): 捕获窗 fast-reuse 影子字节门

- **根因**(deviceptr 映射 + 全字 dump 实证): 桥捕获窗(LIVE raw capture)内
  多发射异参 kernel(批拷贝 seg 核/ndarray_to_ndarray 族)全部走 fast-reuse
  (补27 跳上传)—— 图节点读共享 scratch 的**上一 eager 上传内容**(陈旧段表)。
  warmup→capture 周期孪生换新(池地址复用使 M/qLD/qLDiagInv 恰同址而潜伏,
  qacc/damp 新址暴露): qacc 段 dst/src 过期 → 拷贝未达 DRY 孪生(零)+ 陈旧
  dst 错址写(= scratch 图尾 6.8006e20; 修复后反演确认 scratch 垃圾为 restore
  期反向写, 非图内)。caller 侧 private_ids 标记(step_graph 路径)不在桥路径
  生效 → 引擎侧必须自证。
- **修复**(kernel_launcher.cpp + .h arg_shadow 字段 = §76.16 遗失 arg-skip
  影子结构的正确性用途): fast-reuse 门加**字节恒等**要求
  (arg_shadow vs ctx 逐字节 memcmp); 一切写共享 scratch 的路径(eager 持久
  上传/补28 private H2D)维护影子; 流换轨失效; 字节不等 → F4 每发射独立
  arena + 冻结 H2D 节点(replay 正确自洽)。字节相等 ⇒ 跳上传被证明安全。
- **验证**: probe_fg_twinprobe qacc 孪生 == scratch 逐位(781.73e0, nnz
  1728/1728)+ grads 有限物理量级(2.59e1/3.61/6.82e4; 前 3.19e38/nan);
  probe_fwd_graph parity **nw=64 T=1 与 nw=4096 T=3 全周期 rel=0.000e+00**
  (4096 |g|=5.341e+07 = 规范参考值); 回归门: K1 冒烟/ctrl-vis/F4 探针/
  K4 双臂逐位(53408476)/FD 门 1.952e-03/fresh-JIT/K2 门 2 passed/
  bench 4096 = 16.3ms 全绿。
- 诊断件: _probe/k_e_deviceptr_map.py(设备指针对齐)/ k_e_copyspy.py(拷贝核
  spy); QD_CAPTURE_BACKTRACE [cap-br] 捕获窗分支+全字 dump 留档(拷贝/seg 核
  全字, 其余两字)。

### §83.2 三召工单草稿(2026-12-04): per-step 快照目的地 — 负结果收口 + 引擎基础认证 + T-instance 设计交递

- **测量(4096, replay min-of-5, 本线 .so)**: CLONE=1 T=1 = 10.68ms / CLONE=0 T=1 =
  5.69ms(克隆成本 4.99ms);CLONE=1 T=3 = 25.36ms / **CLONE=0 T=3 = 13.01ms**
  (克隆成本 12.35ms, ~4.1ms/step)。**CLONE=0 已在 13.5ms 杆下** = 杆可达性证明;
  净负的全部来源 = 克隆协议(host py ~90 项/step + D2D)。
- **架构性限制(负结果判定)**: 桥 = DRY 记录 **1 个 step 段** + `sess.replay` 同图
  replay T 次(快照 dst = DRY 孪生地址, 图节点冻结)。per-step 私有目的地要求
  per-step 图实例或 per-step 孪生对象——**两者皆 mujoqo 域**(ad_step_bridge.py
  超本线白名单);引擎单独无法解除(节点 dst 冻结 = 无 per-replay 重映射面;
  dst 语义引擎不可识别)。
- **引擎基础认证(_probe/k_e_multigraph.py, MULTI-WINDOW-GRAPH PASS)**: 引擎原生
  step_capture 双窗、同柄异参(= seg 表跨窗漂移同型)——影子门逐窗 F4(arena 槽
  0x00/18/30/48 逐发射独立)、双图 exec 共存、交错 replay(2,1,2,1+1,2)窗私有
  逐位稳定、捕获期 exactly-once(全零)。**T-instance 协议的引擎前提全部就绪**。
- **T-instance 协议设计(桥侧交递, L1/mujoqo)**: ①DRY 逐 step 记录 T 份事件表
  (每 step 池孪生新检出 = 天然异址);②每 step 一个 step_capture 窗 → T 个图
  exec;③replay k = launch exec_k + 脚本绑定 step-k 孪生;④克隆协议整体退役。
  引擎侧零新依赖(F4/影子门/多窗共存已认证)。
- **附带杠杆留账**(§一百五十 C++ 侧注记落实项): 孪生池分配的零填 memset 族
  (~582 发/cycle @4096)可由 C++ 分配路径合并——独立于本工单的后续性能项。

### §83.1.5 四召工单草稿(2026-12-04 深夜): R-DEF-1/2/3 修复 — 反向图化生产配置解阻

- **R-DEF-1(kern grad 窗内 sync)**: 位点 = resolve_num_threads 的 DtoH +
  stream_synchronize(动态 begin/end gtmp 取值, adstack 堆整定), kern 的
  **grad 任务**(adstack + 动态 begin 边界)触发 — [capture-bt] 栈帧
  kernel_launcher.cpp:303 publish_adstack_metadata 调用点实系列联。
  修复 = 捕获窗感知: 窗内跳过 DtoH 取值整段, 保守 static 满额定堆
  (begin=0/end=INT32_MAX → min(iter, static) = static; 堆行数本就钳到
  已发射线程数, 跳过精化恒内存安全, 非正确性影响); 窗外 DtoH 精化逐位不变。
  实证: probe_rev_graph3(64/3, FUSION=1)abort@kern(140/140)消失 →
  end res SUCCESS + instantiate SUCCESS + replay×2 launch SUCCESS
  **rel=0.000e+00** + 重实例化 ok=3/3(rel=0)。
- **R-DEF-2(nw≥512 六 MEM_ALLOC 节点 → exec 单发)**: 中央闸 =
  `CUDADriver::malloc_async` 捕获窗深度>0 时先走 capture_arena_alloc
  (零 driver 调用 = 零 MEM_ALLOC 节点, arena 设备生命周期 = replay 地址
  稳定; 枯竭回退 pool = 原单发行为); `mem_free_async`/`mem_free` 加
  is_capture_arena_ptr no-op 卫兵(arena 指针 cuMemFreeAsync =
  INVALID_VALUE)。一处闸覆盖全部 6 个窗内 malloc_async 位点(runtime alloc/
  result-realloc/arg-scratch grow/ephemeral/rtctx×2)。
- **R-DEF-3(abort 后首 eager 周期 rel=1.653e-02)**: 根因 = 48928fd 的
  update_arg_shadow 在窗内补28 H2D 上调用 — 该 H2D 是图节点(延迟执行),
  abort 后永不运行, 影子却已记"已上传" → 影子与 scratch 实态脱钩 → 首
  eager 周期 fast-reuse 误命中陈旧字节。修复 = 窗内上传**不更新影子**
  (影子只记 eager/流序真实态; 成功 replay 后的首 eager 每柄一次补上传
  = 该保证的代价)。abort 后影子 = 窗前 eager 态 = scratch 实态 → 判定
  恢复正确。
- **验证**: probe_rev_graph3 CAPTURE-OK + rel=0(上);probe_rev_graph 全协议
  与回归门(本线标准 + twinprobe + F4 探针 + K4 双臂)见续录。

- **续录(OOM 恢复后完成)**: probe_rev_graph 全协议三宽度全绿(生产 FUSION=1):
  - nw=64: capture 完成(314 KERNEL+143 MEMCPY+16 MEMSET, **0 MEM_ALLOC**),
    replay×4 PARITY-OK(md5 73ca26b69de7 = R 线参考逐位), determinism OK,
    post-graph eager 健康 OK(R-DEF-3 毒化周期消失), Δcycle −4.74ms。
  - nw=512: 320+155+22 节点 **0 MEM_ALLOC**, replay×3 PARITY-OK + determinism
    OK(修复前: 6 MEM_ALLOC → exec 单发, 第二次 cuGraphLaunch INVALID_VALUE),
    post-eager OK, Δcycle −6.11ms。
  - nw=4096: **0 MEM_ALLOC**, replay×3 PARITY-OK, md5 b4a0d516f929 = R 线使命 1
    显式流基线参考值逐位, determinism OK, post-eager OK。
  - 本线回归门: K1 冒烟 ✓ / ctrl-vis ✓ / F4 探针 ✓ / twinprobe 等价
    (qacc 孪生 == scratch 781.73 维持)✓ / multigraph ✓ / FD 门 1.952e-03 ✓ /
    K2 门 2 passed ✓ / fresh-JIT ✓ / K4 双臂逐位 53408476 ✓。
  - **观察留档(mujoqo 域)**: euler.qLDiagInv DRY 孪生读零(nnz 0/1728)——FD
    (物理)与 K2(AD)双仲裁绿 = 非物理腐蚀; 判读为快照相位语义/池孪生读侧
    现象, mujoqo 侧复核(非本线引入, eager 同象)。

### §83.1.7 五召工单草稿(2026-12-05): R-DEF-4 根修 — 捕获窗发射流统一(线程本地漂移免疫)

- **根因**: 发射流解析 = thread_local CUDAContext::stream_(任意组件可写的漂移
  态)。R 线采用构建的进程历史中 thread_local 漂移(0x357dfd00 ≠ 窗流 sh)→
  RAW 窗内发射全部逃逸 → memset-only 22 节点静默图(replay 零梯度, 签名过/
  发射成功 = 静默危险)。我线 §83.1.5 三宽度验证通过 = 验证进程会话新鲜
  (ad_rev_graph _session_stream 迁移后无漂移源)—— 环境敏感确认, 非数字矛盾。
- **根修**(cuda_context.h/cpp): `CUDAContext::get_stream()` 捕获窗覆写 —
  program_capture_depth()>0 且窗流非空 → 返回 g_program_capture_stream
  (program.cpp 全局, capture_begin 已置), 否则 thread_local 原值。
  发射/上传/拷贝全链(单点 get_stream)自动统一到窗流; set_stream 仍服务
  建立/拆除; 窗外(深度=0)行为逐位不变(多流工作保持)。
- **连带修复**(根修暴露的依赖 eager 逃逸的宿主复用模式):
  adstack metadata 发布(publish_metadata_pinned_async)共享 pinned scratch +
  event 等待——窗内 event_synchronize = CUDA_ERROR_CAPTURED_EVENT(实测),
  且宿主覆写会污染早前 H2D 节点。修复 = 窗内**每发布新鲜 pinned staging**
  (mem_alloc_host, 进程级停放), 无等待无 event record; 每节点读自己的
  冻结字节 = eager 串行契约的图化等价。
- **可退役证明(_probe/k_e_driftinject.py, DRIFT-INJECTION PASS)**: 三臂
  thread_local 漂移注入(基线/漂移 legacy 0/漂移第三方流)—— 三窗全捕获
  (6 发射全落窗流 launch_stream=sh 逐发射独立 arena 槽)、交错 replay 窗私有
  逐位稳定 ×2 轮。**R 线缓解(窗前重申 set_default)可退役**。
- **复验(根修 build, 生产 FUSION=1, 全协议)**:
  - nw=64: CAPTURE-OK, 314K+**340M**+16S(metadata 发布 H2D 现正确入图,
    修复前逃逸), 0 MEM_ALLOC, replay×3 PARITY-OK(md5 73ca26b69de7),
    determinism OK, post-eager OK。
  - nw=512: 320K+346M+22S, **0 MEM_ALLOC**, replay×3 PARITY-OK
    (md5 30a30c18cffd), determinism OK, post-eager OK。
  - nw=4096: 同构 **0 MEM_ALLOC**, replay×3 PARITY-OK(md5 b4a0d516f929 =
    R 线使命 1 显式流基线逐位), post-eager OK。
  - 回归门: MULTIGRAPH PASS / DRIFT-INJECTION PASS / F4 COLDSLOT PASS /
    K1 冒烟 ✓ / ctrl-vis 0.121/0.319 ✓ / FD 门 1.952e-03 ✓ / K2 门 2 passed ✓ /
    fresh-JIT ✓ / K4 双臂逐位 53408476 ✓。

### §83.5 续段(2026-12-05, 六召工单, 会话预算内部分收口)

- **复现加固**: _probe/k_eq_repro.py(weld_3d nw=2 一臂一次 tape.grad)确定性复现;
  gdb 原生栈落点逐层定位(见下)。
- **已修复层(在途, 本次提交)**:
  - **层1 = subgroup shuffle 向量不支持**(响亮层): emit_cuda_shuffle_down@
    921 "unsupported type [Tensor (3) f32]" → emit_cuda_shuffle_impl 逐分量
    分解/重组(extractelement → 分量标量 shuffle → insertelement), 三族
    (shuffle/down/up)统一。复验: 编译越过该层(repro 推进到下一层)。
  - **层2 = 通用 select 的 float cond**: codegen_llvm.cpp:1125
    CreateIsNotNull(浮点) → ICmpInst int-only 断言 abort → emit_truth_i1
    (A34 float-truthiness, FCmpUNE)。
  - **层2.5 = If/While/logical-and-or cond 同族**: 全部条件物化点统一走
    emit_truth_i1(成员化, codegen_llvm.h 声明)。
- **剩余层(gdb 栈留档 /tmp/qd_eq_gdb5.log)**: emit_truth_i1:1075 — cond =
  **float 数组([N x f32] LLVM array)** 的真值判定。语义未定(逐 lane? 全 lane?
  上游 scalarize 应已把数组 cond 组装成向量 — 该数组如何到达通用 truth 路径
  需 A42/vec-exempt 机制 owner 判读)。**语义猜测定 = 引擎线不单方拍板**, 故
  本层未修(错误语义 = 静默数值腐蚀, 比 abort 危险)。
- **结论**: SkipEmptyEquality CUDA 绿 DoD 本会话未达(第三层数组 float cond
  语义待裁); T 线 skip-with-reason 维持。已修复两层 + 诊断全链留档, 下窗口
  接续: ①语义裁定后修 :1075 数组层; ②全回归门 + bptt 全量复验; ③移除
  _skip_on_cuda_equality_ab skip 标记。
- 终态 .so(md5 0a404eca, 含层1/2/2.5 修复 + 第三层仍在)已装 /tmp/venv_engine
  — **equality 两件在当前 .so 上仍会 abort(下一层)**, T 线验证勿用本 .so 跑
  equality 口径; 其余口径(R 线三宽度/回归门)不受影响(见 §83.1.7 续验)。

- **层3 裁定执行(协调人②, 2026-12-05)**: 参照实证 = **CPU 参照路径不构造
  float 数组 cond**(_probe/k_eq_repro_cpu.py + emit_truth_i1 QD_TRUTH_DIAG
  打点:CPU 全程 0 次 [truth-diag];且 CPU |g|=0 = T 线已验其 CPU 基线常态)。
  按 (a):构造在参照路径不存在 = 语义无定义 → **CUDA 保持响亮 abort = 语义
  一致, 层3无需修**。SkipEmpty skip 维持; TODO 挂账条目(交协调人入 mujoqo
  TODO): "equality AD 反向核 float 数组 cond 的真值语义未定义(CUDA 响亮
  abort/CPU 构造不存在), 等 A42 vec-exempt owner 定义后再启用; 旋钮
  QD_SKIP_CUDA_EQUALITY_SKIP=0 旁路照旧"。
- **层1/2/2.5 修复保留判定**: vec3 shuffle 分解与 float/i1 条件物化 = 一般
  正确性修复(此前一律 abort 的构造现可编译运行), 与 CPU 参照无冲突(CPU
  不构造这些形态; CUDA 侧此前 abort 的核现可编译 = 严格增能力)。
- 终态 .so(md5 0a404eca + truth-diag 打点)已装 /tmp/venv_engine; equality
  口径仍会 abort(按 (a) 语义一致, skip 维持); 其余口径(R 线三宽度/回归门)
  不受影响。

## §84.1 D-B0/D-B1 工单草稿(2026-12-05, 六召二期): mathdx 定位 ✓ / C-API 直调桥通 ✓ / wrapper JIT 尾段 = 明确剩余项

- **D-B0 完成**:
  - 产物定位: libmathdx **0.4.2 静态链接进 warp core 扩展**(`warp.get_libmathdx_version()`
    = (0,4,2) 实测; wheel 内无独立 SDK 物料 — native/mathdx.cpp 桥 + warp.so 内嵌
    设备库即全部); LICENSE = NVIDIA Math SDK(ware wheel 重分发先例 ✓, 本桥为
    **进程内 dlopen/ctypes 直调**, 不二次分发 = 许可面更窄)。
  - **构建注入修订(比任务书假设轻)**: 无需 build.py/cmake 注入 — warp 编译扩展
    暴露 `wp_cuda_compile_solver(fatbin_out, lto_out, symbol, ndirs, dirs,
    mathdx_dir, arch, M,N,K, function, side, diag, precision, arrA, arrB, fill,
    threads)` C API(ctypes 已绑定于 warp._src.context), include dirs 传 0/None
    = 头已内嵌。quadrants 构建注入 = 后续集成期才需要(桥原型阶段免)。
- **D-B1 进展**(_probe/k_mathdx_bridge.py):
  - compile_solver 直调 ✓: potrf+potrs BS=35(arch 86, function 2/3, fill upper,
    f32, colmajor, 128 线程)编译成功产 fatbin+ltoir(warp 符号
    potrf_35_35_1_86_128_0_0_5_x_x_0 族)。
  - **LTO 链接 ✓**: nvJitLink(cuda-python nvjitlink, -dlto -arch=sm_86 + add_data
    LTOIR)→ cubin 5504/5416B;裸载 "_fatbin.lto" = ERROR 209(纯 LTO 不可直载)。
  - **明确剩余项(wrapper kernel JIT 尾段)**: 链后 cubin 无独立内核入口
    (ELF 无 .text FUNC; cuSolverDx LTO = 设备库)。须 wrapper CUDA 源:
    `extern "C" __global__ void entry(float* A, float* B) { cusolverdx::solver<
    ...>::execute(A, B); }` — NVRTC 编译(需 mathdx include dir — warp 运行时
    同源; include dir 物料定位 = 下窗口首步)+ nvJitLink 与 solver LTO 合链 →
    cuModuleLoadData → 发射。此为 M6 "JIT 尾段合链深水区" 的最小化形态。
- **分阶段计划(剩余工程量)**:
  ①wrapper 源 + NVRTC/mathdx include 物料定位(~0.5 天);②wrapper+LTO 合链 +
  首跑(~0.5 天);③真实 humanoid M SPD 块(BS=35/48, nw=4096)逐块测速 + f64
  包络(~0.5 天);④quad 构建注入门控(集成期, ~1 天);⑤全量 tile-op lowering
  (深水区, 独立工单)。本会话已证: 编译 API/链接管线/符号族全通 — 剩余 =
  wrapper 尾段一个部件。
- 原型件: _probe/k_mathdx_bridge.py(ctypes 直调 + nvJitLink 链接管线, 运行
  需 /tmp/qd_humanoid_M.npy=humanoid M27 实测数据, 提取脚本 /tmp/qd_extract_M.py
  迁入 _probe 后续)。

- **续录(同日)**: warp 生产管线测速尝试(_probe/k_mathdx_warpbench.py, wp.tile
  chol@BS=35 nw=4096 真实 humanoid M): launch 0.023-0.025ms(远快于锚)但数值
  错误(x 仅首元非零, tile 未因子化, resid≈1.0)。定性 = warp 1.21 mathdx
  solve@BS=35(奇数尺寸/128 线程)在我方用法下行为异常 — 属 warp/mujoco_warp
  owner 域(M5 锚 0.1299 = mujoco_warp 自身实现实测, 非我方用法)。**非本线
  桥接层缺陷**(桥接层 = 编译/LTO 链接/加载/发射管线, 全部已证通)。
  D-B1 真实数据测速的可靠路径 = mujoco_warp 自身 benchmark(M5 已有 0.1299 锚)
  或待 warp 侧 BS=35 奇数尺寸行为澄清后复测。

- **§83.1.9 续(七召深挖, 生产链接路径直调)**: 改用 warp 生产同码路径 —
  core.wp_cuda_compile_program(NVRTC wrapper C 源 + nvJitLink 合链
  [solver.lto LTOIR + universal fatbin])。结果: 合链"成功"但 cuModuleLoadData
  = INVALID_HANDLE(GetFunction 400)—— 链后 cubin 无内核入口(ELF 无 .text
  FUNC; 仅 cusolverdx 内部符号)。多组合实测: [wrapper LTOIR + solver LTOIR +
  fatbin-as-LTOIR/FATBIN] 各形态均失败(ERROR_PTX_COMPILE 空日志 / 209 /
  INVALID_HANDLE)。**根因定位**: mathdx 0.4.2 universal fatbin 的 NVVM 为
  压缩+混淆态(toolkit 13.5 产物, cuobjdump 无法反混淆 entry), nvJitLink
  合链不产出可发射入口 — **mathdx 0.4.2 wheel 内嵌形态不支持第三方独立
  合链消费**。可行路径 = (c) 装 NVIDIA libmathdx SDK(头 + libmathdx_device.a,
  NVIDIA dev site ~0.5 天), wrapper NVRTC 用真头文件 + 链 libmathdx_device
  → 生产等价; 或等 warp 暴露其已链接模块的 API。
- 工件: _probe/k_mathdx_bridge.py(全诊断链: compile API ✓/nvJitLink 各输入
  组合 ✓/加载与符号探测 ✓, 真实 humanoid M 数据接口就绪)。

- **BS=48 补充(同日二)**: mathdx compile@48 ✓ 但 wrapper+solver-lto 合链 =
  ERROR_PTX_COMPILE 复现(独立于 BS=35)。可能 = 48 宽 LTOIR 内部 PTX 需
  universal fatbin 作附加输入解析 cusolverdx 内部符号 — 下一窗口首试
  4-input 合链 [wrapper LTOIR + solver LTOIR + fatbin FATBIN] @ BS=48。
  终态 .so md5 54be39de(与 equality 修复态一致)已装 /tmp/venv_engine。

- **§84.1 续(批量桥原型)**: _probe/k_mathdx_batched.py — nvJitLink 合链成功
  (68776B cubin, 单发射 nw=4096 全块), 计时 0.22-0.23ms/launch(与 coop_rl
  0.226 同量级, 快于 M5 无对照), 但**抽块数值 = NaN**(blk0 resid=nan)。
  根因: universal fatbin 的 NVVM(压缩+混淆, toolkit 13.5 产物)经第三方
  nvJitLink 合链后内核体不完整 — mathdx 0.4.2 wheel 内嵌形态不支持第三方
  消费的合链(与 R-DEF-5/§83.1.9 发现一致)。**需要 libmathdx SDK 原包头**
  才能产出正确 cubin — SDK 获取 = 下窗口(py 渠道下载超时 30s, 加大
  UV_HTTP_TIMEOUT=600 后仍在下载中, 499MB 大包)。
  **结算**: mathdx 判据 = 负收口(SDK 不可得前, 集成不推进); D-B1 桥原型
  管线三层(编译直调/合链/加载发射)+ 符号矩阵系统扫描已证通。

- **§84.1 终录(D-B1 完整收口, 七召三/同日): 全链路绿, 三项历史负结论全部翻案**。
  SDK 到位(/tmp/mathdx_sdk)后系统对照复查发现: 前述"批量 NaN"、"warp BS=35
  奇数尺寸异常"、"BS=48 合链失败"三项均为**探针侧缺陷**, 非 mathdx/warp/
  链接层缺陷。翻案证据与根因清单:
  ① **wp.launch ≠ wp.launch_tiled**: tile 核为块协作语义, dim=NW 发射只激活
    NW 个线程(每线程独跑不完整的协作序列 → 每块仅写 1 元素, resid≈1.0,
    "x 仅首元非零")。生产正确形态 = `wp.launch_tiled(k, dim=NW,
    block_dim=128)`(mjwarp 同款)。修正后 warp 生产路全尺寸全绿。
  ② **整 slab asfortranarray ≠ 逐块列-major**: `asfortranarray(A.reshape(-1).
    reshape(NW*BS, BS))` 转置的是整个大 slab, 各块连续 1225 元素≠本块矩阵。
    正确形态 = `ascontiguousarray(np.transpose(A_all, (0,2,1)))`。
  ③ **数值校验须在新鲜解上**: potrf 为 in-place 因子化, 计时循环重复对已
    因子化矩阵再因子化会退化 → NaN。校验位置从计时后移至计时前(新鲜上传 +
    单次 potrf+potrs), 并加 INFO 断言。
  ④ **f64 "随机块 inf" = 探针读回尺寸硬编码 *4**: DtoH 读回 NW*BS*4 字节只填
    x_chk 前半, 后半为未初始化堆内存 → 坏块恰从网格半程起、逐进程随机
    (4/40/66 块), info 全 0, CPU cond=111.5 排除病态。修复为 *TS 后 f64
    全 4096 块 resid≈5e-16。原 "universal fatbin 第三方不可消费" 结论
    同时翻案: 5 输入合链(w_p+s_p+w_s+s_s+fatbin)单 cubin 双入口完全正确
    (对照实验 _probe/k_batch_diag.py: 合链 resid 2.07e-7, 分链亦通)。
  - **测速矩阵(nw=4096, humanoid M27 真实 SPD, RTX 3090 sm_86, 50 轮中位)**:
    | 路径 | BS=35 f32 | BS=48 f32 | BS=35 f64 | BS=48 f64 |
    | warp launch_tiled(生产同构) | 0.1506ms | 0.2267ms | 1.4098ms | 1.5832ms |
    | 桥路 raw cuLaunchKernel | 0.2327ms | 0.3697ms | 1.2531ms | 1.6667ms |
    数值: f32 resid 1.6-2.1e-7, f64 resid 2.6-5.1e-16, info 全 0。
    对照: coop_rl 0.226 / M5 锚 0.1299 — warp 路落在锚包络内(0.15 vs 0.13,
    差值 = 本探针额外 tile_load gmem + x 回存, 非纯 solve); 桥路略慢
    (potrf/potrs 两发射不融合 + 每块全局内存往返)。
  - **SDK 头直接消费路径(D-B0 目标)裁定**: warp wp_cuda_compile_solver
    C API 已完成 mathdx 代码生成(头内嵌), SDK 头文件直用(header-only
    NVRTC)与 C API 产物等价且无需绕开混淆 fatbin — 桥路定型 = C API +
    NVRTC wrapper + nvJitLink(本次全绿形态)。SDK 物料保留作对照件。
  - 工件终态: _probe/k_mathdx_warpbench.py(生产路)/k_mathdx_batched.py(桥路,
    PREC=5/6, THREADS 可调)/k_mathdx_bridge.py(单块桥)/k_mathdx_linkmatrix.py
    (组合矩阵)/k_e_linkdiff.py(单/批量对照)。
  - **D-B1 结算: 正收口**。剩余 = ④quad 构建注入门控 + ⑤全量 tile-op
    lowering(独立工单, 集成期)。

- **§84.1 终录续(八召复召, 2026-12-05): SDK 头路径复核 = 物料缺失如实收口; D-B1 正收口结论(cd76edc)不变**。
  协调人以 "SDK 头已到手(23MB nvidia-mathdx 25.6.0 tsinghua 轮) → 走真头 NVRTC 正路" 复召。复核结果:
  ① **物料代差确证**: 重拉同款轮(23013087B)解包 96MB 头树至 /tmp/mathdx_sdk/..., 但 **cusolverdx 设备
    database 整目录缺失** — solver_execution.hpp 要求 cusolverdx/database/{cholesky,geqrs,lu_np,lu_pp,qr,
    trs,unmqr}.cuh 七件, 轮内 0 件(对照: cublasdx/database/ 在轮内存在 → 结构性证据该轮 = 运行时组件,
    非完整 SDK; 完整 SDK = 七召超时的 499MB dev-site 包, 本机网络不可达 NVIDIA 域)。NVRTC 实测编译级联
    失败(cuda/std 需 cccl -I / cutlass 非墙内轮为 host-leaning 非双空间注记 / database 缺失致命)。
  ② pyPI/tsinghua 无同族 sibling 轮(mathdx-offline/tools/cusolverdx/device 均 404) → 镜像网络内物料
    到顶, 完整 SDK 不可得。
  ③ **D-B1 判定不依赖该路径**: cd76edc 已正收口 — 批量 NaN 四误判全翻案(探针侧), 正解 = C API
    (wp_cuda_compile_solver, 头已内嵌 warp core) + NVRTC wrapper + nvJitLink 五输入合链, 单 cubin 双
    入口 resid 2.07e-7; 测速矩阵(nw=4096 真实 M27): 桥路 0.2327/0.3697ms(BS35/48 f32), f64 1.25/1.67ms
    (resid 5.1e-16/3.8e-16); warp launch_tiled 生产路 0.1506/0.2267ms f32(f64 1.41/1.58)。
  ④ **判据对照(≤0.15ms/launch @nw=4096)**: warp 生产路 0.1506ms ≈ 0.15 线上(vs 锚 0.1299 差 16%,
    vs coop_rl 0.226 = 1.5× 快) — mathdx 态正典整合结论维持; 本轮 SDK 头路径 = 等效性确认实验, 非前置
    依赖(C API 内部即 mathdx 代码生成)。
  - 附注: 八召环境重建后 venv_engine 内 warp = 1.19(supermimic 系, 服务 mujoco_warp 4.0.1, 勿动);
    mathdx 探针运行基线 = 七召的 1.21-dev 系(cd76edc 数字以该基线为准)。

## §86 九召(go2→1× 杠杆): ① arg-staging 税前提翻案(字节门已生效, 实测 17µs 非 58µs) + ② serial+range 双发射纯死代码擦除(已实施) — go2 +0.7-0.8%, ≥0.98 未达如实收口 (2026-12-06)

- **① arg-staging(G 线前提翻案)**: QD_ARGSTAGE_DEBUG 捕获路径探针(kernel_launcher.cpp,
  env 门控)在 go2 双点(nw=64/4096)实测: 75 次捕获发射 = **67 FAST(48928fd 字节门跳过)
  + 8 SLOW**。SLOW 首 diff 全部为设备指针值(0x302xxxx 族, mjlab 侧数组每步轮换 →
  shadow 与当前字节真差 → 上传语义必需, 非门漏)。设备级 replay 事件 census(torch
  profiler 口径): arg H2D **8 节点/步(~12µs busy)+ 4B HtoD 6/步(~2µs)+ memset
  2/步(~1µs) ≈ 15-17µs/step** — §83.12 的"75×328B/37.2µs + 10×memset/21.2µs =
  58.4µs"前提在现引擎代不成立(census 引擎代早于字节门生效形态/聚合口径存疑)。
  批量上传空间不存在(节点目的地各异/依赖点各异); 剩余减半 = qd/mjlab 侧数组指针
  稳定化(跨域注记)。**判负如实收口: 发射税可回收池 ≈ 6µs(非 58µs), 引擎侧已到
  字节门最优形态。**
- **② serial+range 双发射(QD_SERIAL_ERASE, 已实施)**: IR census(QD_DUMP_IR after_
  offload + QD_DUMP_OFFLOAD 任务表): update_constraint_efc task0=serial(82 stmts,
  grid 1×1)= 标量化器提升的标量前声明 — 全部 Const/Alloca/LocalStore(本任务
  alloca)/ArgLoad/BinaryOp 白名单形态, 循环界在 range 任务内 argload+mul 逐字
  重算 → **纯死串行任务**(无全局副作用无跨任务数据流) = 每步一次整 kernel 发射
  纯开销。实施 = compile_to_offloads 后擦除 pass(保守白名单 + 顶层 level_id==-1
  限定 + QD_SERIAL_ERASE=0 kill-switch); 实测 go2 双 serial(efc/init_qfrc)擦除,
  双发射→单发射; **kill-switch A/B humanoid bitwise 同**(qacc 11.119643211 两臂
  逐位同)。
- **go2 ABAB ×2(census 协议, /tmp/mujoqo_m6@59a02c3 + mmjlab venv + 现引擎)**:
  OFF ×2 = 6,045,842/6,044,228 steps/s, checksum **-45084.5390625(与 G 线 OFF ×4
  逐位同)**; ON ×2 = 6,119,329/6,113,188, checksum -45084.5(与 G 线 ON ×4 逐位同)
  — 决策面跨代逐位保持。qd 臂速度 vs G 线在案 OFF 均值 6.008M/ON 均值 6.073M =
  **OFF +0.62% / ON +0.73%**(≈ 擦除 2 发射的 µs 账)。mjwarp 臂未重跑(重启后
  mjwarp harness 未建), 按 G 线在案常数(6,333,282/6,300,144)折算: OFF
  0.9476→**0.9543**(+0.007), ON 0.9573→**0.9652**(+0.008)。**≥0.98 未达 → 如实
  收口**(① 的 58µs 池不存在; ② 交付 ~8µs; 剩余差距 = 时变指针真上传(~12µs,
  qd/mjlab 侧数组稳定化才可减)+ determinism-form 轴(G 线 ③)+ mjwarp 侧差异)。
- 附注: humanoid smoke checksum 相比 D6 会话(5728.179/overflow4096)现值
  (11.119/overflow0)系 venv 代差(mmjlab venv mujoco/warp 栈 ≠ /tmp/venv_engine
  栈), 非 serial-erase 效应(kill-switch A/B bitwise 同已证)。qdcache 已清并
  重建(G 线代缓存 .bak-9jiu 保留)。
- Commits: afb1dcc(① 诊断)+ 345128b(② 擦除 pass + QD_DUMP_OFFLOAD 诊断)。

## §87 十一召(D6-R2 实施 + 形态证伪收口, 2026-12-06): warp 式两段捕获引擎件全交付; pendula 重试暴露条件体直接捕获硬约束(拒绝 staging memcpy 节点); serial-erase 收掉 while-form 收益空间 — 轴① 终态 = 门默认关, 双形态净负如实入档

- **R2 引擎件(全交付)**: warp.cu:4542-4610 同构两段捕获 — `step_while_capture_begin`
  (RELAXED 捕获 → reset/cond_init captured → GetCaptureInfo_v2 → 句柄
  (ASSIGN_DEFAULT) → cond_init captured → EndCapture 暂停 → 显式 WHILE 节点
  (dep=前沿) → BeginCaptureToGraph(body) 切换捕获目标)+ `step_while_capture_end`
  (体尾 cond_tail captured → EndCapture(body) → 实例化 G_main → 注册)。新增绑定
  cuStreamGetCaptureInfo_v2 / cuStreamBeginCaptureToGraph / cuStreamSynchronize;
  pending 状态(进程全局, 与 poison 同纪律)+ abort 清理路径。humanoid 首建+回放
  稳定, 三臂(eager/R1/R2)checksum 逐位同(-172.393032320)。
- **pendula nw=4096 重试 = 结构性硬约束(第三层精化)**: R2 体 = 直接捕获 —
  pendula solver 环的 3 个指针轮换发射(sparse-scratch 0x30443da→0x310d54c 实录)
  的 F4 H2D memcpy 节点**直接落进条件体** → instantiate CUDA error 1(条件体拒
  绝 memcpy 节点; 与八召 private-args 实测同源)。**R1 的 child 节点不是可选
  开销, 而是轮换体的结构必需屏蔽**(child 图作为普通图实例化, 不受条件体白名单
  约束)。冻结上传补救两型均败: legacy 同步 H2D 捕获激活期 = 驱动段错误;
  side-stream async+sync = 同样段错误(2 层负结果入档)。
- **serial-erase 收掉 while-form 收益空间(决定性语境变化)**: humanoid nw=4
  现引擎三臂 = eager **1.3223ms** < R1 1.4564 < R2 1.4800 — **eager 反超双
  while 形态(-10/-12%)**。机制: 八召时 while-form 的 -6.3% win 是对 eager host
  税(serial+range 双发射 + arg 节点)的消除; 九召 serial-erase 把 eager 的同款
  host 税收掉后, while-form 的图回放设备派发成本成为净额外项。pendula nw=4096
  同向: eager 3.0069 ≤ R1 3.0364 ≤ R2 3.0702。
- **轴① 终态判定**: 门(QD_SOLVER_GRAPH_WHILE)维持默认关; R1(child-graph)/R2
  (direct)双形态在现引擎实测均净负。潜在残余杠杆(第三层工单材料): qd 侧时变
  指针稳定化( Sparse-scratch 每步 replace 族) — 使 R2 body 合法化且同时减
  eager 的 8 节点 H2D 税; 需 mujoqo sparse 路径域独立窗口。
- Commits: quadrants R2 引擎件(345128b 后: bindings+program+export)+ mujoqo
  form 选择器; 探针基线 /tmp/mujoqo_m6@59a02c3 + mmjlab venv。
