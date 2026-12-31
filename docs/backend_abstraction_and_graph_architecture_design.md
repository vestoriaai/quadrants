# 后端无关架构与多平台 Graph 契约设计

日期: 2026-12-26
状态: 设计提案(未实施)
范围: quadrants 引擎仓。上半部为现状架构写实(证据定位), 下半部为第一性原理推导的目标契约与迁移路径。

---

## 1. 分层地图(现状)

引擎保留 taichi 血统的编译器分层, 后端知识只应存在于三面墙之后:

```
python/ (绑定)                    ┐
program/ (编排: Program/编译调度)  ├ 上层: 只允许说两种语言 — IR 与 RHI 接口
ir/ + transforms/ (公共 IR/pass)  ┘        (行为适配唯一合法手段: DeviceCapability 查询)
        ↓ 编译期墙
codegen/{cpu,cuda,amdgpu}         ← codegen.cpp 的 arch 工厂, 全仓唯一合法分派点
        ↓ 运行期墙
rhi/{cuda,vulkan,metal,amdgpu,cpu,llvm}   ← public_device.h: Device/Stream/CommandList
runtime/{llvm,cpu,cuda,amdgpu,gfx}          + device_capability.h
        (每后端 runtime: graph_manager / kernel_launcher / program_impls)
```

后端知识的三种合法形态:

| 形态 | 位置 | 职责 |
|---|---|---|
| arch 工厂分派 | `codegen/codegen.cpp` | 编译期一次定 codegen, 之后上层不再问 arch |
| RHI 多态 + Capability | `rhi/public_device.h`, `rhi/*/` | 运行期一切设备语义 (流/分配/memcpy/pipeline) |
| 构建可用性宏 | `QD_WITH_CUDA` 等 (~147 处) | 只做链接层裁剪 ("编译进没编译进"), 不承载行为差异 |

契约原文 (`rhi/device_capability.h` 头注释):
> "Capabilities are per-device — for backend dependent code (e.g. codegen), or the backend runtime itself."

## 2. 现状病灶(证据)

### 2.1 上层 CUDA 泄漏量化 (qd2 快照 → m190)

| 指标 | qd2 | m190 | 变化 |
|---|---|---|---|
| program/ 层 cuda 字样 | 227 | 393 | +73% |
| program/ 层 QD_WITH_CUDA | 37 | 52 | +15 |
| 运行期 env 旋钮 (getenv) | — | 105 个 | — |

### 2.2 病灶一: capture-graph 状态机寄居 program 层

根因是 **RHI 契约空洞**: `public_device.h` 没有任何 capture/graph 原语, 于是 M19x/M197
战役的图化语义只能在 program 层生长:

- 全局毒标志原子 `g_step_capture_poisoned` (`program/program.cpp:660`)
- `step_capture_begin/end` + `void*` 流句柄 reinterpret_cast (`program.cpp:717-732`)
- 上层直握 RHI 内部单例 `CUDAContext::get_instance().make_current()` (`program.cpp:806, 862`)
- graph exec 句柄表 / upload / 窗内 memcpy 语义 (`program.cpp:946+`)

每个新语义在接口里没有家 → 共享代码里开 `#ifdef` + env 旋钮
(`QD_CUDA_CAPTURE_RESERVE`, `QD_GDW_NATIVE_COND`, `QD_T3_CLEAN_CAPTURE` ...)。

### 2.3 病灶二: StreamManager 的 switch 模拟多态

`program/program_stream.h` 头注释宣称隔离 (*"backend-specific GPU plumbing does not
pollute the core Program interface"*), 但实现是每个方法重复一套
`#ifdef QD_WITH_CUDA` + `arch_==Arch::cuda/amdgpu` 开关 (`program_stream.cpp:23-129`)。
此形态自上游 taichi 继承, 属历史病灶。

### 2.4 历史容忍病灶(合法, 维持)

- `sparse_solver/sparse_matrix` (cusolver/cusparse 绑定): 后端绑定特性, 上层 cuda-only。
- `assets_dir()` (`common/core.h:311`): 零调用者死函数, 顺手可删。

### 2.5 各后端 graph 现状

| 后端 | 实现 | 状态 |
|---|---|---|
| CUDA | `runtime/cuda/graph_manager.{h,cpp}` (888+292 行) + `graph_manager_checkpoint.cpp` + 三个 cond `.cu` fatbin | 活跃: 快照后 5 commits (条件节点/checkpoint/cc 门) |
| amdgpu | `runtime/amdgpu/graph_manager.{h,cpp}` (557+228 行, hipGraph 同构) | 冻结: 快照后 2 commits; 缺 `add_conditional_while_node`/checkpoint gate 族 |
| vulkan (gfx) | 无计算图 (仅有渲染 graphics pipeline) | — |
| metal | 无计算图 (`program_impls/metal` 存活, 仅渲染面) | — |
| cpu | 无图概念 (eager 即解释执行) | — |

两份 graph_manager 同根于仓库初始快照(上游成对实现), 并非 amdgpu 先于 cuda;
漂移风险来自此后 cuda 侧单向演化。

## 3. 第一性原理: 图是什么

**图 = 拓扑冻结、参数可热更、可重放的预录执行计划 (memoized execution plan)。**

它有三个正交变化轴, 每后端取值不同:

| 轴 | 取值空间 | 现状归属 |
|---|---|---|
| 构造 | 流捕获(隐式拦截) / 显式录制(builder API) | 捕获仅 CUDA+HIP 有; 显式全平台可做 |
| 重放原语 | 原生 graph exec / 预编码重投(ICB, DGC) / 重录 / 解释执行 | CUDA=exec, HIP=exec, gfx=重录, metal=ICB/重编码, cpu=解释 |
| 图内控制流 | native cond/while 节点 / host 读回轮询子图 / 不支持 | CUDA cc≥90 native; HIP 待验证; 其余 host 轮询 |

**推论(对上一版提案的修正):** 契约核心不能是 `Stream::begin_capture` — 那把中心放在了
2/5 后端才有的习惯用法上。正确核心是**显式 GraphBuilder(计划 IR)**, 流捕获降级为
CUDA/HIP 的便捷前端:

1. 非捕获后端也能产计划 (program 层发射漏斗本就集中, 录制点现成)。
2. **毒标志全局原子随之消解** — 它是"隐式捕获窗"的寄生概念(窗内任何路径的意外发射都
   要能杀死整窗, 所以必须是 process-global)。显式 builder 无环境态; 捕获失败变成
   capture 前端对象上的 scoped 错误返回, 不再是全局状态。
3. 控制流用 capability 阶梯: native cond → host 轮询 → 直线图, 覆盖五平台。

保留不变的结论: capability 唯一判据 / StreamManager 溶解 / 旋钮按位置治理 / 位级门
作为 enforcement 脊柱。

## 4. 目标契约(RHI 扩展)

新增原语(建议落 `rhi/public_device.h`, 实现落各 `rhi/<backend>/`):

```cpp
class GraphBuilder {                       // 计划 IR — 契约核心
  virtual void add_kernel_node(...);       // kernel + args 绑定
  virtual void add_memcpy(dst, src, size); // 窗内 D2D 语义 (映射 CommandList::buffer_copy)
  virtual void add_memset(...);
  virtual void add_conditional(cond, GraphBuilder&, GraphBuilder&);  // capability: graph_native_cond
  virtual void add_while(cond, GraphBuilder&);                        // 同上
};

class GraphExec {                          // 每后端实例 (CUDA: cuGraphExec; HIP: hipGraphExec;
  virtual RhiResult instantiate();         //  gfx: 重录闭包组; metal: ICB 组; cpu: 解释器)
  virtual RhiResult upload();              // 可选 (预上传)
  virtual void launch(Stream*, const ParamTable&);
  virtual RhiResult patch(const ParamTable&);  // 参数热更 (cuGraphExecUpdate 同义)
};

class Stream {                             // 捕获 = 便捷前端, capability 门控
  virtual RhiResult capture(GraphBuilder& out, CaptureErr& err);  // 失败走 err, 无全局原子
  virtual RhiResult end_capture(GraphExec** out);
};
```

Capability 新键 (后端 init 时硬件探测赋值):

| 键 | CUDA | HIP | vulkan | metal | cpu |
|---|---|---|---|---|---|
| `graph_capture` | 1 | 1 | 0 | 0 | 0 |
| `graph_native_cond` | cc≥90 | ROCm 探测 | 0 | 0 | 0 |
| `graph_param_patch` | 1 | 1 | 0 | ICB 时 1 | 1 (trivially) |
| `graph_upload` | 1 | 1 | 0 | 0 | 0 |

控制流 fallback 阶梯 (由 capability 选择, 上层无感):
native cond 节点 → host 读回轮询子图重放 (现状 amdgpu/metal 形态) → 拒绝构图(builder error)。

### 4.1 多平台映射表

| 平台 | 构造 | 重放 | 控制流 | 备注收编来源 |
|---|---|---|---|---|
| CUDA | capture 前端 + builder | cuGraphExec 原生 | cond/while native (cc≥90), 旧卡 host 轮询 | 现 graph_manager 888 行收编为实现 |
| amdgpu | capture 前端 + builder | hipGraphExec | capability 探测, 缺省 host 轮询 | 现 557 行收编; 与 cuda 差异收敛到 capability |
| vulkan (gfx) | builder only | command buffer 重录; 可选增强 VK_NV_device_generated_commands | host 轮询 | program 层发射漏斗录制点 |
| metal | builder only | MTLIndirectCommandBuffer (参数可热更→patch=1) / 重编码 | host 轮询 | `program_impls/metal` 落地 |
| cpu | builder only | 解释执行 (即现 eager 路径) | host 循环(天然) | — |

### 4.2 与既有资产的衔接

**缓冲生命周期契约 (A91 协同点, 2026-12-26 增补)**: GraphExec 缓存的节点参数持有
buffer 设备指针; 任何 buffer 的释放方 (tape 残差退出释放 / ndarray 归还池) 必须使
引用它的 GraphExec 进入失配态 — launch 前 `patch`/存活性校验, 或释放钩子触发 evict。
两战役 (§10) 共享此单一定义, 禁止各写一套生命周期判据。

- `qd.capture_if` (feat/capture-if 未合并分支): 即 `add_conditional` 的前端形态,
  合并时应绑到本契约的条件原语上, 而非再开一套窗语义。
- `ndarray_memcpy_d2d` 的 `resolve_context_stream` (`rhi/cuda/cuda_context.cpp:23`):
  已在正确的层, 收编为 Stream/CommandList 语义的一部分。
- 现有 `launch_cached_graph`/`cache_size`/`mark_not_used` 缓存面 → GraphExec 生命周期
  (instantiate/cache/evict) 的各后端实现细节。
- **`supports_step_capture` 真值单源键** (§173, `export_lang.cpp:1291`): 与
  `Program::step_capture_begin` 的 C++ 判定同谓词, 经 query 键暴露给 python capability
  表消费, 消灭 python 硬表/C++ 判定双份漂移 — "capability 单源"方向的首件落地。
  §4 扩键时直接复用该 query 键通道, DeviceCapability enum 与键面**二选一收敛**, 不并行养两套。

## 5. 迁移路径(每步过位级门)

| 阶段 | 内容 | 判卷 |
|---|---|---|
| P0 | 契约定义 (`public_device.h` + capability 扩键) + CUDA 收编 (graph_manager 实现 GraphExec; capture 前端包装现 step_capture 流程) | rod 逐位门 + 三尺寸 hash 门, 默认态逐位不变 |
| P1 | program 层改写: step_capture 状态机 → capture 前端调用; StreamManager 溶解 (per-backend impl); 全局毒原子 → capture 前端 scoped err; lint 门上线 | 同上 + 新增 480 判定集 |
| P2 | amdgpu 收编: 557 行实现映射新契约; cond 差异收敛到 capability | amdgpu 侧位级门 |
| P3 (按需) | gfx vulkan builder (重录式) / metal builder (ICB) / cpu 解释器 | 各自 e2e |

纪律: 遵守 AGENTS 最小接触面 — 契约新增走新文件/新接口, program 改写保持小 diff。

## 6. 旋钮处置表(按位置合法性)

| 类别 | 允许位置 | 例子 |
|---|---|---|
| 行为选择 | `compile_config`/kernel_options (先例: fp_contract 通道, per-kernel 配置 + cache key 纳入; env 仅会话回退) | — |
| 后端内部策略 | `runtime/cuda/**`, `rhi/cuda/**` | `QD_CUDA_CAPTURE_RESERVE`, `QD_CUDA_CHOL_MAX_REG` |
| capability 调试覆盖 | 任意, 但默认必须 = capability 探测值 | `QD_GDW_NATIVE_COND` |
| 取证 dial (默认关, 不改默认数值语义) | 任意 | `QD_GRAPH_DUMP`, `QD_ALLOC_LOG` |
| 禁止 | program/python/transforms 的行为选择 env 旋钮 | 待清账: 105 个中逐个归位 |

`QD_GRAPH_INSTANTIATE_FLAGS` → `GraphExec::instantiate` 参数; `QD_T3_CLEAN_CAPTURE` →
capture 前端策略 (backend impl 内部); `QD_MEMCPY_SYNC` 已判死移除。

m198 新增旋钮裁定补充: `QD_CUBIN_CACHE`/`QD_PTXAS` = 编译工具链面, 后端内部策略合法;
`QD_CAPTURE_IF` = 行为选择但守卫形态正确 (窗外/非 cuda 恒等 eager, `capture_if.py:114`),
待绑定 `add_conditional` 后按 §4 收编; `QD_ADV_OPT_AUTO_SKIP_THRESHOLD` = 行为阈值,
建议迁 compile_config (先例: fp_contract 通道)。census: 105 → ~110。

## 7. Enforcement

1. **lint 门** (挂 qd-verify lint 环节): 禁止 program/、python/ 新增 `arch == Arch::X`
   行为分支与裸 CUDA include (豁免: codegen 工厂、链接裁剪宏、§2.4 两个历史病灶)。
2. **AGENTS review 规则**: 违反上条 = PR flag (与"最小接触面"审查同批)。
3. **位级门**: rod 逐位门 + 三尺寸 hash 门 + 480 判定集, 一切迁移的判卷标准 —
   默认态逐位不变才允许合并。

## 8. 务实边界

不追求 100% 去条件化: sparse solver、profiler、checkpoint fatbin 本就是后端绑定特性,
`QD_WITH_CUDA` 挡它们合法。目标是**共享代码不再新增行为条件**; 旧病灶按触碰频率顺手
吸收 — program.cpp capture 机器是最热区, 最先收敛。

## 9. 后记(2026-12-26): capture-if 评估与平台问题裁定

**capture-if 合并裁定**: `feat/capture-if` 三 commit 仍 FF 于 m190 tip (96c6891)。
六门数据: 位级零翻转(vs base 确定性对全零翻) / E2E 9/9 双旋钮态 / K=12 最差 0 ulp /
rod 三场景逐位同 → 特性默认关时数值中性, **可并(FF + 默认关)**。
但 480 绝对门 FAIL 为**基线继承**: 二分定位于 1e9e630..96c6891 (M190/M192/M194/M197 线,
mb 235/229 六翻签名), 头号嫌疑 f8c920d(R-DEF-1 skip 缓存) 与 592f077(流解析),
T3-P3 已排除 — 该欠账属 m190 线自身, 与本特性无关; **default-on 以载体二分清账为前置**。
合并形态注意: +350 行落 program.cpp 属特性宿主, P1 改写时收编进 capture 前端契约;
用户面文档已在分支内 (docs/source/user_guide/graph.md), AGENTS 要求满足;
`capture_if.py` 的守卫形态 (非 cuda/窗外 → eager 恒等) 即 capability 阶梯哲学的现成样板。

**metal/vulkan 平台裁定**: 捕获 = 语言不支持 (仅 CUDA/HIP 提供 stream capture);
重放 = 语言给部分原语 (metal MTLIndirectCommandBuffer 参数可热更 / vulkan
VK_NV/EXT_device_generated_commands), 本仓均未使用。**plan IR (GraphBuilder) 即
语言无关 fallback 的通用层**, 重放阶梯: native exec (CUDA/HIP) → ICB (metal) →
重录 (vulkan) → 解释 (cpu)。如实记录: fallback 重投有 CPU 侧重提交开销,
目标是语义统一与跨平台兼容, 性能不与 CUDA 对齐作承诺。

**amdgpu 裁定**: kernel 级 graph 缓存管线自快照即接线 (kernel_launcher 的
try_launch/launch_cached_graph/yield DtoH 与 cuda 同构), 但本机无 AMD 硬件从未执行过
(纯编译期在册)。P2 对齐 = **契约形态对齐** (GraphBuilder/GraphExec + capability 子集
行为 + host 轮询 fallback), 不移植 M197 checkpoint/cond 机制, 待真实 AMD 工作单再补齐。

**m198 交割更新 (branch `m198-ad-legacy-fix` @ 256d121, 2026-12-26 晚)**:

- **capture-if 已并入**: squash 256d121 (原 feat/capture-if 三 commit 内容原样),
  `QD_CAPTURE_IF` 默认关 — 前文"可并"裁定兑现。480 载体二分嫌疑 (f8c920d /
  592f077) 已验证为误诊清除 (2026-12-26), default-on 前置解除。
- **装轮验证清账 (2026-12-27)**: main 自建轮 (g5039e83, 隔离 venv) capture-if
  套件 **9/9** (含窗内默认关响亮拒绝 / 捕获回放真值 / 重放再发射稳定 /
  捕获 ≡ eager 逐位一致) + 标准冒烟 test_return **51/51** — 挂账清偿。过程中
  发现 main squash 漏带 w43 线 spirv 两参签名修复 → **main tip 编译不过**
  (codegen/spirv load_impl override 失配), 已补 5039e83 (与 39fb9b1 同款,
  `with_module` 恒忽略)。运行注记: 构建入口为 `python -S -m qd_build.entry`
  需 PATH 带 llvm cache bin + PYTHONPATH 带 bootstrap/3.13 (entry.py 无
  `__main__` 守卫, `-m` 直跑只会空退出); 32 核冷全量构建需 MAKEFLAGS 限并行
  (20G 帽内 -j6, 默认 -j32 会 OOM 杀 cc1plus)。
- **39fb9b1 余量单一 squash 补账**: w43 汇合窗的 squash 长在 70ca5ec 之上(门全绿:
  六 sha 逐位 ON≡OFF + capture_if smoke + mmjlab w4096 cache-ON 零崩)但从未推送
  (无分支悬挂) → 按单一 commit squash 约定补账: W43B P0-1b alias 必覆写修复
  (jit_cuda, 修两会话汇编形态不同 → 直载别名与 qdc IR 脱钩 → 暖直载 lookup 失败,
  mmjlab 崩) + QD_GRAPH_DUMP 嫁接(program/driver inc) + A90 取证件探针入册 +
  kernel_compilation_manager graph_get_nodes 去重; spirv 签名已由 5039e83 先行
  同款; 文档取 main 侧较新版。
- **§173 所有权归还**: 引擎域三件默认翻 ON (`QD_GDW_NATIVE_COND` /
  `QUADRANTS_ADSTACK_CAPTURE_CACHE` / `QD_GC_TUNE`, 均 =0 退出) — "裸装即生产"在引擎层
  成立; `supports_step_capture` 单源键落地 (见 §4.2), 本方案 capability 方向首件进线。
- **§174 custom VJP registry 阶段1** (`quadrants/ad/_custom_vjp.py`, autograd.Function
  模式): 注册式 VJP 绕开 A86 静态判据不变量 (反向用户自证, 引擎只管调度)。路线:
  阶段2 solve_ift 试点 / 阶段3 逐原语迁移已在 mujoqo 侧交割 (17 位点
  register_grad_for 单行等价); **阶段4 rev graph 捕获窗接线天然依赖本方案 §4 契约**
  (窗语义 + 条件原语到位即通); 残差生命周期框架化转 A91。AD registry 为 python 层
  调度面, 不判后端 — 分层合规样板。
- **W43B cubin 缓存 P0**: 编译管线新增 cubin 级磁盘缓存 + 直接 cubin 注册 (绕 LLVM
  重载链) + PtxCache atexit 落盘 (`run_need_finalizing` 导出) + wheel
  `provenance.json` (480 向前重认证前置件)。分层合规: 全部落 codegen/runtime 编译域,
  未穿 program 上层; 三 sha 门逐位同 (ptxas CLI SASS ≡ driver JIT SASS); 暖启动 1.56×,
  阈值裁决数据交用户 (30k 默认不翻)。
- **迁移路径修订**: P1 的 program.cpp 收编范围扩大 (capture-if +350 行已进线);
  P0 capability 键面直接复用 query 键通道 (§173 先例), 不再单列 enum 引入节点。

## 10. GraphBuilder × A91 并行开发冲突分析 (2026-12-26)

A91 (mujoqo 立项, 引擎需求清单同账) = 残差生命周期框架化: 快照/池/owner/流纪律衔接
劳动 (~几千行) 从 mujoqo ad_ift 上移引擎 Tape 契约, ad_ift 收缩到纯 IFT 数学。
排期 3-5 窗: ① 引擎 tape-residual API (fwd 持有→反放用→退出释放, 融合栈式快照
in-place 检测/push/pop/嵌套 rollout) → ② mujoqo 单原语试点 (solve_ift, bptt 锚门) → …

### 10.1 冲突矩阵

| 触点 | GraphBuilder | A91 | 冲突面 |
|---|---|---|---|
| `rhi/public_device.h` 契约新类 | P0 主战场 | 不碰 | 无 — **P0 可与 A91① 立即并行** |
| `runtime/cuda/graph_manager` (GraphExec 实现) | P0 | 不碰 | 无 |
| `program/program.cpp` capture 状态机 | P1 重写 | 嵌套 rollout 语义间接相关 | 中 |
| `program_stream.cpp` / `rhi/cuda/cuda_context.cpp` 流纪律 | P1 (StreamManager 溶解) | **A91① 流纪律上移直接同文件** | **高** |
| adstack 快照机器 + capture-cache/poison | P1 (poison 单源化) | **A91① 主战场** (快照 push/pop/嵌套) | **高** |
| allocator/pool | P1 持指针面 | 池上移 | 中 |
| python 层 (`capture_if.py` / tape) | P1 绑 `add_conditional` | tape 契约 + ②试点 | 低 (不同文件) |

### 10.2 裁定

1. **P0 ∥ A91① 并行无冲突** — 文件域不相交 (契约新类/新文件 vs tape 快照域), 立即并行。
2. **P1 与 A91① 串行**, 顺序 A91① → P1: 流纪律、快照语义、poison 三处同域, A91① 先定
   引擎侧终态, P1 重写对着终态写, 避免同一片代码双重返工。若排期倒挂 (P1 先), 则
   P1 只做 poison/流单源化, 快照衔接面留给 A91①。
3. **一个必须现在约定的语义接口** (已补入 §4.3): 残差退出释放 × GraphExec 缓存指针 —
   residual buffer 被图节点持指针时, tape 的"退出释放"必须触发 GraphExec 失配校验
   或 evict 钩子, 否则图重放 use-after-free。这是语义耦合, 不随文件排期消失。
4. poison 单源共享: A91 的快照/池在窗内行为 (ADSTACK_CAPTURE_CACHE bound_eval
   miss→poison, §173 已默认 ON) 是 capture poison 规则的组成部分; P1 的 poison
   前端化必须吸收同一定义, 两战役不各写一套。

## 4.3 语义接口: 残差生命周期 × GraphExec(§10 约定的具体化, 融合立项 2026-12-26)

tape-residual(A91①)与 GraphExec(GraphBuilder)的缓冲生命周期耦合契约 — 两战役
共享单一定义, 禁止各写一套判据:

- **引用登记**: `GraphBuilder::add_kernel_node` 记录的参数缓冲(设备指针)在
  `GraphExec::instantiate` 时登记进 `GraphExec::pinned_buffers`(弱引用集)。
- **失配校验**: launch 前对 pinned_buffers 做存活性校验(allocator alive 查询),
  失配 → 失配错误返回 + 缓存条目 evict(mujoqo 侧 calls_sig 同族守卫的框架层
  单源化 — 上层守卫降级为消费 capability)。
- **释放钩子**: 残差退出释放(tape exit)/池归还 → allocator 事件单源 →
  `GraphExec::on_buffer_release(ptr)` 命中 pinned 即 evict 或标 dirty(下次
  launch 前 patch)。A91① 的 tape 退出释放与 GraphBuilder 的持针面共用此事件。
- **capability 键**: `graph_buffer_pin`(CUDA=1; 其余按 §4 表补)。

## 10.3 融合立项落地(2026-12-26, 双仓分支 feat/a91-graphbuilder)

- **本窗并行启动(review 修订 2026-12-26)**: P0 修订域 = 契约定义 +
  capability 扩键(graph_buffer_pin)+ **launch 前持针校验门**(§4.3 失配
  校验的实际落地 — 当前 rev-graph replay 消费残差无任何防护, 本窗关窗;
  v1 消费者 = 测试, mujoqo ② 试点起真实 populate); CUDA GraphExec 收编
  adapter 移 P1 头(契约先行, 免收编两次)∥ A91①(tape-residual API,
  python/ad 层新文件 residual registry, pin registry = §4.3 单一契约点)。
  文件域不相交(§10.1 矩阵), AGENTS 最小接触面 = P0/A91① 均新文件优先 +
  最薄接线, program 改写留 P1。
- **排期融合表**: P0(修订域)∥ A91①(本窗)→ mujoqo ② solve_ift 试点
  (依赖 A91①, 首个真实 populate + pin 守卫消费)+ P1 capture 状态机改写
  (按 A91① 终态写, 头部 = CUDA 收编 adapter + capture-if +350 行收编)→
  P2 amdgpu 契约对齐 → P3 按需。
- **判卷**: P0/A91① = rod 逐位门 + 三尺寸 hash 门 + bptt 锚门(默认态逐位不变);
  门基线先过 §174 挂账的位变 triage + 门重校准(mujoqo 侧并行窗)。
- **本窗交割行(2026-12-26 quad_b 窗, feat/a91-graphbuilder)**:
  ① **A91① tape-residual API ✅** — `quadrants/ad/_tape_residual.py` pin
  registry(§4.3 单一契约点)+ `Tape.hold`/`Tape.release`(默认释放 =
  grad 完成/退出, 嵌套保守至最外层)+ `quadrants.ad.is_buffer_pinned`;
  v1 = 强引用 + wrapper 身份键(池 C++ 内部不可判 → 池复用由构造排除,
  指针级 alive 查询留 P1, spec §6 如实标注)。
  ② **P0 契约+键+校验门 ✅** — `quadrants/lang/_graph_contract.py`
  (GraphBuilder/GraphExec Protocol + GraphBufferPinMismatchError +
  enroll/validate 面); `graph_buffer_pin` 键入 DeviceCapabilities 表
  (cuda/amdgpu=1, 其余 0; P1 转 query_int64 单源, §173 同模式);
  **launch 前持针校验门**接线 `Kernel.launch_kernel` 的 `use_graph`
  支(replay 起飞前 `validate_pinned_graph_launch()`, 悬垂 pin = 拒绝
  launch; 默认态无登记 exec = no-op, 未用图路径逐字不变)。CUDA 收编
  adapter 维持 P1 头不变; v1 校验门消费者 = 测试(exec 的
  pinned_buffers 测试构造 populate), mujoqo ② 试点起真实 populate
  (消费入口 = `validate_pinned_buffers`)。
  门: `test_tape_residual.py` 18P + `test_graph_contract.py` 13P
  (x64+cuda 双 arch, 每文件一进程/cgroup 20G 帽/隔离离线缓存)+
  test_ad_basics/test_custom_vjp 回归全绿。本窗自测门域 = 装轮态
  proxy(装轮 .so 533f7fe0 + 窗口触碰文件树版字节; tree python 全量
  ×装轮 .so 的不相容点在 kernel_impl.py — 触碰域之外, full-tree
  配对随重装轮窗收口)。

- **amd_support 战役窗交割行(2026-12-29, feat/amd-support)**:
  **DeviceCapabilities machine-model 层(P0-1 descriptor)✅** — 能力快照
  增补机器参数三字段(全部 Optional/None=保守未知, frozen dataclass
  纯增量, 既有消费面零破坏): `vgpr_limit`(NV sm_70+ 255 / gfx9x 256,
  occupancy 数学用)、`has_matrix_core`(MFMA/WMMA/mma 级, cuda cc≥80 /
  amdgpu 真)、`fp64_fp32_rate`(向量管 FP64:FP32 保守档位: NV 数据中心
  cc 显式集合 7.0/8.0/9.0/10.0=0.5 其余消费级=0.03125, CDNA=0.5 —
  映射单点 `_cuda_fp64_fp32_rate` 纯函数可无设备单测; gfx/设备级细分
  probe 挂账 P2)。派生**命名谓词**三枚供上层分支消费(替代 `arch ==`
  散判, 用户面 `qd.cfg.arch` 枚举不动): `wide_wave`(subgroup≥64,
  lane-per-element wave 布局资格)、`dense_fp64`(f64 有且 ≥1:4, 数据
  中心默认精度档资格)、`matrix_core`(tile matmul pattern 资格面)。
  三层分工: arch=用户面选栈口径 / 谓词=分支策略面 / 裸字段=引擎内部
  (由 arch 单源派生, 不进编译缓存键, §120 不变量延续)。本表已含
  amdgpu 臂先例(LDS 64KB/wave64/hipGraphExec pin=1)。门:
  `test_device_capabilities.py` 6 测试(纯表 5 无设备可跑 + cuda 臂 1
  经 @test 装饰器)。上层(23 处 arch 分支)迁移在 mujoqo 侧
  amd_support 分支跟进(P0-3)。
  **Headless amdgpu 编译管线(P0-2 期)✅** — 无 HIP runtime/驱动/设备的
  机器上交叉编译 DSL 内核到目标 gfx 的完整通路, 供编译门/资源账/CI 使用:
  - `QD_AMDGPU_MCPU=<gfx>`(如 gfx942): mcpu 解析旁路 — codegen 面
    (`jit_amdgpu` TargetMachine×2 + hsaco key、`llvm_context` shuffle 准备
    与 libdevice 链接)改经 `resolve_amdgpu_mcpu()`(新 `rhi/amdgpu/amdgpu_mcpu.h/.cpp`
    单源); 真机路径逐字节不变(单例值恒等)。
  - headless 语义: `is_rocm_api_available` 返回真(arch 选择不降级)、
    Program init 跳过设备探测/mempool/属性查询(保守默认 block_dim 1024)、
    hsaco `load` 退化为 null module(析构已有 null 守卫; launch 走 null
    module 首次即显式失败=编译门语义)。
  - `QD_AMDGPU_DUMP_DIR=<dir>`: headless 下每用户内核 hsaco 以 kernel_key
    落盘(资源账取数口; runtime 模块走 cache 路径不落)。
  - 伴生环境: `QD_LIB_DIR=<dir 含 runtime_rocm70/>`(ROCm 设备位码, 仓内
    `external/amdgpu_libdevice_rocm70/`)+ `ROCM_PATH=<prefix 含 llvm/bin/ld.lld>`
    (hsaco 链接步, 无 ROCm 机器用本机 lld prefix)。
  - 门: `test_amdgpu_headless_compile.py`(init 不降级 + trivial 内核
    compile→gfx942 ELF 落盘 + launch 显式拒飞三测); 资源账工具 =
    `scripts/amdgpu_resource_audit.py`(llvm-readobj notes 的 amdhsa
    msgpack 字段解析 + spill/LDS 红牌)。

**显式图物化器 + 图拓扑 dry-run golden(P1-5/P1-6 期)✅** — launch policy
ladder 第二机制全链(2026-12-30, feat/amd-support @ 18f08a90a):
- `GraphManager::ensure_built`(cuda/amdgpu 对称): try_launch 的建图半边
  (资格闸+arg 摊铺+建节点+instantiate+入缓存)剥离为独立入口, 不发射;
  try_launch = ensure_built + launch_cached_graph, 行为恒等。资格闸在
  graph-manager 层补 use_graph 检查 — 显式物化可被任意 kernel 调用,
  非图 kernel 不得被 graph 化。
- launcher 面: `KernelLauncher::materialize_graph` 虚口(基类默认 False=
  后端优雅不适用; cuda=register+ensure_built, 捕获窗内 False 同快车道
  闸; amdgpu=headless 编译机与 launch 同闸响亮异常 — 建图触 HIP driver)。
- python 面: `Kernel.materialize_graph(*args)`(launch_kernel 冷分支
  `_graph_materialize_only`, 终站停物化回传资格布尔, launch 语义零触碰;
  v1 口径=裸 positional, 不经 __call__ 的 fuse_args/Tensor 解包面) +
  `QuadrantsCallable` 透传(`@qd.kernel` 包装面可达)。
- 建图为纯 host 侧(节点构造+instantiate, 无 kernel 执行)→ "不发射件"
  可数据面判定: 全零输入经物化仍全零; 物化后的图普通发射即用(首发射
  不再隐付建图税)。
- P1-6 golden: `test_graph_materialize.py` — 物化期 node 数 == 发射期
  node 数(双/三 loop 两形状), 即拓扑=(offloaded_tasks, checkpoints) 的
  纯函数, 与建图触发路径无关; cuda vs amdgpu 跨后端对账挂 P2 云验收窗
  (同一测试文件, amdgpu 真机跑同断言)。
- 本机实证: amdgpu-only wheel 下 headless 门 4/4(新增第 4 测=graph
  materialize 响亮拒绝)+capabilities+materialize 资格闸全绿(10P/4S);
  ninja 70/70 零失败。cuda 侧行为 3 测(零执行/幂等/golden)随 CUDA
  wheel 构建后跑。
