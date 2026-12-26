# capture_if 开发规格 (feat/capture-if, 2026-12-24)

quadrants 图条件节点管线的 forward 路径用户面: `qd.capture_if` ——
`wp.capture_if` 语义对齐物。捕获期把一个 launch 段包进 device 条件图节点,
回放期设备侧零 host 同步分支执行。

上游参照(已核对 warp 安装源码, 非 web 猜测):
- `warp/_src/context.py::capture_if(condition, on_true=None, on_false=None, stream=None, **kwargs)`
- `warp/native/warp.cu::wp_cuda_graph_insert_if_else` / `set_conditional_*_handle_kernel`
- warp 文档: deterministic kernels 不支持进条件体图 (capture_while/capture_if)。

## 1. 上游公开语义逐条核对 (对齐选择的依据)

1. **签名**: `capture_if(condition: array[int32], on_true, on_false, stream=None, **kwargs)`。
   两分支全 None = no-op。
2. **条件语义**: **条件数组第一个元素** ("The condition value is retrieved from
   the first element of the ``condition`` array"), `!= 0` 为真。**不是 any-reduce**。
   多世界聚合是调用方前置 kernel 的职责 (mjwarp solver 前段把 nsolving 折进标量槽)。
3. **eager 形态** (无活动捕获窗): pinned buffer D2H 拷回第一个元素 +
   `synchronize_stream`, host 判值后直接执行对应分支 (context.py:13971-14001)。
   **eager 形态有 host 读回 + 同步** —— "回放零 host 同步" 只描述捕获/回放形态。
   本库对齐选择: eager 形态 = 同样的读回 + host 分支执行 (实现走
   `condition.to_numpy()[0]`, DtoH 自带同步, 语义等价)。
4. **捕获形态** (stream 正在捕获): 
   a. 捕获仍 ACTIVE 时向捕获流发射 set-handle kernel (读条件数组 →
      `cudaGraphSetConditional(handle, v)`, 单线程发射 —— 并发
      `cudaGraphSetConditional` 是 UB, 与本库 WHILE 族同一约束);
   b. `cuStreamGetCaptureInfo` → 图 + 前沿; `cudaGraphConditionalHandleCreate`
      (default=0, flags=0 —— 与本库 WHILE 的 default=1+ASSIGN_DEFAULT 不同:
      IF 无循环重入, set kernel 恒为条件节点上游依赖, 值恒新鲜);
   c. `cuGraphAddNode` 加 `CU_GRAPH_NODE_TYPE_CONDITIONAL`(13) 节点,
      `condType = CU_GRAPH_COND_TYPE_IF`(0), size=1;
   d. 双分支 = **两个单体 IF 节点** (handle_true=v, handle_false=!v 由一个
      set kernel 写两个 handle; 第二节点依赖第一节点), 不用 size=2 多体节点
      —— warp 注记: CUDA 12.8/12.9 驱动 instantiate 可能把多体子图节点
      reparent 错, CUDA 13.0 才修; 两节点形态兼容 12.4+ 全域。本库沿用
      两节点形态 (fatbin 需要 CUDA 13 工具链但驱动面 12.4+ 更宽, 从宽)。
   e. 分支体捕获: python 侧 `capture_pause`(EndCapture) → 逐分支
      `capture_resume(graph=body)`(= `cudaStreamBeginCaptureToGraph`) →
      跑回调 → `capture_pause` → 最后 resume 父图 (deps = 父图叶节点)。
      体图空 = 报错 (`wp_cuda_graph_check_conditional_body`)。
5. **Graph 分支**: `on_true`/`on_false` 可为 Callable 或 `wp.Graph`
   (Graph 分支 = 上游 open issue #2197 的 host 侧支持; APIC 下不支持)。
   本库 v1: **仅 Callable**。retained 段图句柄作分支 = 遗留 (见 §7)。
6. **确定性警告**: warp 文档明示 deterministic kernels 不支持进条件体图。
   mujoqo 消费位点 (sensor._run_if_active 等) 进图前须自查。

## 2. 本库 API

```python
qd.capture_if(condition, on_true=None, on_false=None)
```

- 新文件 `python/quadrants/lang/capture_if.py` (最小接触面), 经
  `quadrants.lang.__init__` 星导出为 `qd.capture_if` (imperative 命名, 与上游同名)。
- `condition`: int32 ndarray (device 或 host), 读 `[0]`。dtype 非 int32 →
  TypeError (对齐上游报错文案)。
- `on_true`/`on_false`: python callable (内含 qd kernel 发射)。两 None = no-op。
- 双态:
  - **无活动捕获窗或 QD_CAPTURE_IF 关**: eager 形态 (§1.3, host 读回 + 分支)。
  - **有活动 step_capture 窗 + QD_CAPTURE_IF=1 + cuda arch**: 图条件节点形态。
  - **有窗但旋钮关**: **响亮拒绝** (RuntimeError)。捕获窗内既不能同步读回
    (capture-illegal), 也不能静默双分支执行 (数值变义) —— 消费方 (mujoqo
    窗) 以旋钮门控调用点, 旋钮关 = 保持既有保守态路径, 本 API 不该被走到。
  - 非 cuda arch: 恒 eager 形态 (host 数组直读)。

## 3. 旋钮

`QD_CAPTURE_IF`, python 侧调用时读 (capture_if 非 20k/步 热路径, 不做
import 期快照, 测试可进程内 monkeypatch): 缺省/"0" = eager + 窗内拒绝;
非空非"0" = 允许图条件形态。**缺省关, 不改变任何既有行为**; 门全绿后默认
开与否是后续裁决。

## 4. 与 step_while_nested 机制关系 (同一条件节点管线)

复用同一条管线, 不新增节点类型:
- 同一 `graph_step_while_cond.cu` fatbin 模块 (新增 3 个 set kernels, 见 §5);
- 同一 `graph_conditional_handle_create` / `graph_add_node`(type 13) /
  `stream_get_capture_info_v2` / `stream_begin_capture_to_graph` /
  `stream_end_capture` 驱动封装 (全部已在 `cuda_driver_functions.inc.h`);
- 差异: `condType`=0 (IF) vs 1 (WHILE); 无 iters/dbg 循环簿记 scratch
  (IF 无循环计数, 零设备分配); set kernel 直接读条件数组 (WHILE 的
  cond_init 还兼 max_iterations 帽判定)。
- 与 warp 插入方式的差异: warp 在 ACTIVE 期插节点 (AddNode +
  `cuStreamUpdateCaptureDependencies(Set)`), 本库沿用 step_while_nested 的
  **双段捕获形态** (EndCapture 暂停 → AddNode → BeginCaptureToGraph 以条件
  节点为种子恢复) —— 驱动封装面已齐 (stream_update_capture_dependencies
  虽在表中但无需新增调用), 且与 house 模式一致。两者图拓扑等价
  (post 段依赖 = 条件节点, 传递性覆盖全部前序)。

### 4.1 恢复种子的账目协调 (对既有代码的唯一语义性接触)

嵌套 WHILE 体捕恢复 (`step_while_nested_end`) 现以硬编码
`step_while_pending_.cond_node` 为 post 段依赖种子。若 capture_if 发生在
WHILE 体内 (nested_begin 与 nested_end 之间), 正确种子 = capture_if 的
最后一个 IF 节点 (它传递性支配 body 前沿), 硬编码种子会造成 post 段与
IF 节点结构性并发。

修法: Program 新成员 `void *step_capture_resume_seed_{nullptr}` ——
`step_while_nested_begin` 成功后置为 cond_node, `capture_if_insert` 成功后
置为最后一个 IF 节点, `step_while_nested_end` 恢复时用它; `step_capture_end`
/ `step_capture_abort` 复位。无 capture_if 时值恒 = cond_node, 零行为变化。

## 5. C++ 面 (Program 新方法, program.cpp/h)

```cpp
// 三个 set kernels (graph_step_while_cond.cu, 单线程发射):
//   _qd_capture_if_set(handle, cond)              handle = (cond[0] != 0)
//   _qd_capture_if_set_neg(handle, cond)          handle = (cond[0] == 0)
//   _qd_capture_if_set_two(h_t, h_f, cond)        h_t = (cond[0]!=0), h_f = (cond[0]==0)
// (值归一为 0/1; 语义与上游 raw 透传等价: IF 节点判 handle != 0)
```

- `bool capture_if_insert(intptr_t cond_dev, bool has_true, bool has_false, int64 *body_true_out, int64 *body_false_out)`
  前置: cuda arch + `program_capture_depth()>0` + 未 poison + 无 pending
  capture_if + cond_dev 非空 + 至少一分支; 违例 = false (python 响亮报错,
  **不 poison 外层窗** —— house 纪律)。
  流程: GetCaptureInfo → g+前沿 → handle_create (default=0, flags=0) →
  发射 set kernel (句柄值实参) → GetCaptureInfo → 前沿2 → EndCapture 暂停 →
  graph_add_node IF(0) 节点 (双分支: 节点true 依前沿2, 节点false 依节点true)
  → 记 `capture_if_pending_` {main_graph=g, seed=末节点} 与
  `step_capture_resume_seed_` → 返回体图句柄 (无分支 = 0)。
  任何中途失败: EndCapture + graph_destroy + pending 清零 + poison + false
  (调用方全段 eager 重跑 —— 捕获 ops 未执行, exactly-once)。
- `bool capture_if_body_capture_begin(int64 body_graph)`:
  `stream_begin_capture_to_graph(step_capture_stream_, body, nullptr, nullptr, 0, RELAXED)`。
- `bool capture_if_body_capture_end(int64 body_graph)`:
  EndCapture; 校验返回图 == body、未 poison、**体图非空** (新增
  `graph_get_nodes` 驱动封装, cuGraphGetNodes 计数; 空 = false —— 对齐
  warp check_conditional_body)。
- `bool capture_if_resume()`:
  `stream_begin_capture_to_graph(main_graph, [seed], GraphEdgeData{}, 1, RELAXED)`
  (零初始化 edge = 标准全序列化, nested_end 同款) + pending 清零。
  false = poison (窗已死, 调用方 eager 重跑)。
- `step_capture_abort` / `step_capture_end` / `step_capture_end_retained`:
  复位 `capture_if_pending_` + `step_capture_resume_seed_` (abort 路径须先
  EndCapture 任何打开的体捕获 —— abort 的通用 EndCapture 已覆盖)。
- `ensure_step_while_kernels_loaded`: 追加 3 个 `module_get_function`
  (成员 `capture_if_set_func_` / `capture_if_set_neg_func_` /
  `capture_if_set_two_func_`); 加载失败保持 null → insert 返回 false →
  python 报错 → 调用方 eager 回落 (与 WHILE 同一失败模式)。
- 新驱动封装: `graph_get_nodes`(cuGraphGetNodes) 一条 (体图空判定)。

fatbin 重生成: `QUADRANTS_NVCC_CANDIDATES=<nvcc> python scripts/build_step_while_cond_fatbin.py`
(CUDA 13.2 本机可用; SM_GROUPS 不变 sm_86), 头文件入库。

## 6. Python 面 (capture_if.py)

```python
def capture_if(condition, on_true=None, on_false=None):
  if on_true is None and on_false is None: return
  type checks (int32 ndarray)
  prog = impl.get_runtime().prog
  if not _graph_knob_on() or arch != cuda or not prog.capture_active():
    # eager 形态 (warp 对齐: host 读回 + 分支; 窗内旋钮关 = 响亮拒绝)
    if prog.capture_active(): raise RuntimeError(... QD_CAPTURE_IF=0 ...)
    v = int(condition.to_numpy()[0])   # cuda: DtoH 自带同步
    (on_true if v else on_false)()     # 分支为 None 则跳过
    return
  # 图形态
  ptr = prog.get_ndarray_data_ptr_as_int(<ndarray core>)
  b_t, b_f = prog.capture_if_insert(ptr, on_true is not None, on_false is not None)
  if b_t < 0: raise RuntimeError("capture_if: insert failed (window poisoned; caller falls back to eager)")
  for body, fn in ((b_t, on_true), (b_f, on_false)):
    if fn is None: continue
    if not prog.capture_if_body_capture_begin(body): raise ...
    try: fn()
    except: prog.step_capture_abort(); raise
    if not prog.capture_if_body_capture_end(body): raise ...
  if not prog.capture_if_resume(): raise ...
```

调用方 (mujoqo 窗) 契约: insert/body/resume 任一失败 = 窗已 poison 或体图
不合法, 捕获 ops 从未执行 → 整段 eager 重跑 (与 step-graph 既有失败纪律
同构)。分支 callable 异常 = `step_capture_abort` 整窗作废重跑。

## 7. 门与验收

1. `pytest tests/python/test_return.py` 51/51 (上游既有)。
2. 新 E2E `tests/python/test_capture_if.py`: eager 真/假双态; 捕获+回放
   真/假双态 (回放期翻条件数组 → 分支跟随 = 零 host 分支实证); 重复发射
   稳定; capture 结果 == eager 结果逐位; 旋钮关窗内响亮拒绝; 体空拒绝。
3. robostudio 480 双门 (knob-off 零行为纪律): mb ≥237/240 + mpinets ≥231/240。
4. K=12 sha_probe (probe_devcontract_kcheck dump/compare 跨 venv 对拍) 全位级。
5. mujoqo rod 4 场景 40 步 sha (mujoqo git-archive 副本 + 本 wheel vs 基线
   venv) qpos 逐位同 = knob-off 零行为变化实证。
6. wheel: 本 worktree `rm -rf build` 全量重编 (A29 先例, 不信增量缓存) →
   隔离 venv `/tmp/qd_capif_venv` (uv venv + 本地 wheel); 严禁动
   align41/align42 现役 venv 与任何现役 wheel。

## 8. 遗留 / 风险

- retained 段图句柄作分支 (child-graph node 嵌入条件体): 上游 #2197 同形态
  open 项; v1 不做, mujoqo 消费位点无此形态需求。
- WHILE 体内嵌 capture_if: §4.1 账目已支持 (by construction), E2E 未覆盖
  该嵌套形态 —— 留 mujoqo 窗消费时按需验证。
- 条件数组指向性: set kernel 在捕获期固化 cond 指针 (数组指针入图)。
  回放期改数组**内容**生效 (翻真/假), 换数组对象不生效 (同 WHILE cond_dev
  契约)。文档明示。
- cudaGraphSetConditional 值域: 本实现归一 0/1; 上游 raw 透传。
  IF 判据 handle != 0, 两形态语义一致 (int32 位型作 unsigned 解读对
  负值非零恒真, 归一后不变)。
- 默认开裁决: 门全绿后另行讨论, 本线缺省关。
