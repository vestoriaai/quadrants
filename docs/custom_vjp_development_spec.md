# Custom VJP Registry(kernel 级自定义反向注册)开发规格

日期: 2026-12-26 | 状态: 阶段 1 交割(实现 + 测试 + 门全绿)
关联: mujoqo `docs/AD-用户面API与注册式VJP框架-立项.md`(registry 战役立项)、
`docs/a86-adstack-repair-plan.md`(tape 重放不变量 H1)、mujoqo ledger §174

## 0. 定位

autograd.Function 模式在 quadrants 的落地(阶段 1): 物理层只注册
`(primal, vjp)` 对, `qd.ad.Tape` 统一调度反向调用。求解器类 kernel 的
正确梯度 = IFT(一次伴随解), 数学上不可由链式法则自动微分生成 — 注册式
VJP 让这类 kernel 以用户自证伴随进入统一 tape 体系。

与既有机制的关系:

| 机制 | 粒度 | 残差 | 注册面 |
|---|---|---|---|
| 自动反向(Tape + kernel.grad) | kernel | adstack 快照(隐式) | 无需 |
| `grad_replaced` + `grad_for`(既有) | **python 函数** | 前/反向同 args | monkeypatch(primal.grad) |
| **`register_vjp`(本 spec)** | **kernel** | 前/反向同 args(显式) | **中央 registry(可查询/枚举)** |

## 1. 架构依据(A86 不变量的用户侧显式化)

tape 纯重放 + 可变状态之下, 反向核消费的每个前向值必须满足二者之一
(a86-adstack-repair-plan §1):
(i) 存储在 forward 写入后至 reverse 读取前未被改变;
(ii) forward 时被快照(adstack push)。
该判据对 tape 用法是必要非充分 — 静态分析原则上无法覆盖(重放变异集是
运行期信息)。**注册式 VJP 完全绕开该不变量**: 反向 = 用户手写 kernel,
残差生命周期由调用方显式持有(残差 buffer 在 primal 参数元组内, 前向写/
反向读 — 不变量(ii) 的显式形态), 引擎只管调度不假设生命周期。

## 2. API(quadrants.ad)

- `register_vjp(primal, vjp, *, replace=False)`: 注册。`primal` 必须为
  kernel(`@qd.kernel` 产物); `vjp` 为 kernel 或 host callable, **调用约定
  = 与 primal 完全相同的参数元组**(消费 `y.grad` 累加 `x.grad`, 与自动
  adjoint 的 `primal.grad(*args)` 同构); 重复注册拒(`ValueError`,
  `replace=True` 显式覆盖); `vjp` 非 callable / `primal` 不可 hash
  报 `TypeError`。
- `get_custom_vjp(primal)`: 单一查询点(返回 vjp 或 None; 不可 hash 对象
  返回 None 不抛)。**`Tape.grad()` 反放循环的唯一消费点**。
- `has_custom_vjp(primal)` / `unregister_vjp(primal)`(幂等) /
  `list_registered_primals()`(枚举 — 反向图 replay(阶段 4)枚举注册段用)。
- registry 强引用: kernel 为模块级 import 期产物, 条目随进程存续(文档注明)。

## 3. 调度语义

- `Tape.grad()` 反放循环(`_ad.py:295` 区)增加一行查询钩子: 注册段调
  `vjp(*args)`, 未注册走原 `hasattr(func,'grad')` → `func.grad(*args)`
  路径 — 未注册行为零变化。
- 与 `grad_replaced`/`grad_for` 共存: python 级 primal 不入 kernel registry
  (测试断言), 老路径零破坏。
- validation 模式(`Tape(validation=True)`): 注册段前向 kernel 照常
  VALIDATION 化(全局数据访问规则检查仍生效); 反向由用户 vjp 承接 —
  checkbit 伴随核对不覆盖注册段(用户自证面, 文档如实)。
- GradChecker(`grad_check=`): FD 重算走前向重放(`for func,args in calls:
  func(*args)`), 与注册段无冲突 — 注册 VJP 只改反向。

## 4. 门(全绿)

- 新增 `tests/python/test_custom_vjp.py`(每文件一进程, cgroup 20G 帽,
  AGENTS 内存纪律): **7 passed**(x64 + cuda 双 arch × 4 测试)
  ①注册 VJP == 自动 adjoint 数值对拍 ②kernel 级注册优先且可注销
  ③register 校验(dup/replace/TypeError/idempotent) ④grad_replaced 老路径
  共存零破坏。
- 既有面回归: `test_ad_basics.py` 108 passed + `test_ad_atomic.py` 2 passed
  — Tape 钩子零破坏实证。
- 装轮同步: 改动三文件覆写 venv site-packages(装轮拷贝惯例, mujoqo
  §173 判例同源)。

## 5. 战役阶段状态(2026-12-26 融合立项更新: A91① × GraphBuilder P0 并行)

> **融合立项落地**(backend_abstraction_and_graph_architecture_design.md §10.3):
> 本窗 P0(RHI GraphBuilder/GraphExec 契约 + capability 扩键 + CUDA 收编)∥
> A91①(tape-residual API)并行 — 文件域不相交。A91① 的残差退出释放 ×
> GraphExec 持针生命周期 = 单一语义契约(文档 §4.3), 两战役共享判据。

- **阶段 1(引擎 registry)✅ 交割**: `register_vjp` 中央 registry +
  `Tape.grad()` 单点查询钩子(本 spec §2-§4)。
- **阶段 2+3(mujoqo 全边界迁移)✅ 交割**: mujoqo 全部 `grad_for` 位点
  (ad_ift 12 + forward 2 + smooth 2 + ad_step_bridge 桥 1, 共 17)经
  `mujoco_qd/_src/_ad_registry.py::register_grad_for` 单行等价迁移至中央
  registry — 挂载方式从 `primal.grad = decorated` monkeypatch 改为
  registry 查询; 调用约定与语义逐字不变(primal.grad 不再被设置,
  Tape.grad() 反放走 registry 钩子)。桥单元(工厂内)运行时注册。
- **阶段 4(反向图 replay × registry)✅ 接线**: rev graph 捕获窗诊断枚举
  (ad_rev_graph `_dbg`: calls 中注册段计数 + registry 总数)。机理: rev
  graph 接管把 `tape.grad()` 整体跑进 RELAXED 捕获窗 — 注册段反向 kernel
  launch 与自动 adjoint 同构被窗记录进图, **天然打通零特判**; host 编排
  (快照/owner)由 calls_sig 守卫 + 参数烘焙等价承载(与 grad_for 老形态
  同构)。零行为差由门链实证(t3_gate hash 三档逐位 + steady 带内)。
- **残余(战役外, 挂账)**: 残差生命周期管理框架化(快照/池/流纪律上移
  引擎) — 大版本演进, 独立立项; mujoqo ad_ift 的衔接劳动(§174 立项
  §三②)待该立项消化。

## 6. A91① tape-residual 持针 API(`quadrants.ad.Tape.hold`/`release`, 2026-12-26 交割)

A86 不变量(i)("forward 写入后至 reverse 读取前未被改变")的**显式形态 =
持针**: 前向写/反向读的残差 buffer 由 tape 持强引用并登记进残差 pin
registry(`quadrants/ad/_tape_residual.py`)— 持针窗内 buffer 不可能死,
故不可能被回收/复用改写, "未被改变"由构造成立而非约定成立。该 registry
是 backend 设计文档 §4.3 的**单一契约点**: GraphExec 的 launch 前持针
校验门(P0 修订域, `quadrants/lang/_graph_contract.py`)消费同一 registry,
两件共享一套生命周期判据, 禁止各写一套。

API(`quadrants.ad` 公开面):

- `Tape.hold(*arrays)`: 登记残差 pin(立即生效)+ tape 持强引用。返回
  句柄 — 裸调用形态 = 默认持针, 释放于 `grad()` 成功完成与/或 tape
  退出; `with tape.hold(a, b):` 形态 = scoped, `with` 块退出即释放。
- `Tape.release(*arrays)`: 显式提前释放(无参 = 释放本 tape 全部持针);
  幂等, 未持针对象 no-op。
- 默认释放点(保守过持, 宁多不少): `grad()` 成功完成时(仅非嵌套 tape)
  与 tape `__exit__` 时(栈空即最外层, 全量清扫默认持针); **嵌套 tape:
  pin 存活至最外层 tape 退出**(内层退出不清扫)。
- 查询面: `quadrants.ad.is_buffer_pinned(buffer)`(§4.3 失配校验的判据
  单点)/ `list_pinned_buffers()`(诊断/测试)。

v1 边界(如实标注): 引擎设备内存池在 C++ 内部, python 不可达(无
alive-query/free-list 绑定面) — v1 判据 = wrapper 对象身份 + 强引用。
Ndarray 仅在 wrapper `__del__` 时归还池, 故持针窗内存储不可能回池,
ndarray 路径的池复用由构造排除; 指针级(allocator alive 查询)校验 =
同一契约的 P1 RHI adapter 面。registry 以对象身份为键且自身持强引用 —
pinned 对象的 id 在持针期内不可复用, 新分配复用已释放设备指针不可能
误命中旧 pin。

门: `tests/python/test_tape_residual.py` 18 passed(x64+cuda 双 arch,
每文件一进程/cgroup 20G 帽/隔离离线缓存)— 纯 registry 语义 4 +
引擎面 7×双 arch: hold 后 buffer 存活至反向读取 / grad 完成释放 /
scoped 上下文退出释放 / 嵌套保守至最外层 / release 幂等 / 未持针路径
零差 / 多 buffer 多 owner 独立追踪。

## 7. A91② tape 域快照 API(`Tape.snapshot`/`restore_snapshot`, 2026-12-27 交割)

A86 不变量(ii)("forward 时被快照")的**显式形态 = tape 域快照栈**: 求解器
逐步覆写的 scratch(overwrite-save 语义 — 本步反向需要的是本步出口值,
pin/hold 不适用, buffer 在快照后被合法改写)由
`quadrants/ad/_tape_snapshot.py` 统一承载: 孪生分配 + 抑制窗批量拷贝 +
**tape 实例域 LIFO 栈** + tape 强引用。栈随 tape 生死、嵌套 tape 各自独立
— 消灭调用方模块级 `id(data)` 全局键栈(§173 病类: 死 id 残留 × id 复用
混桶)的整个面。

API(`quadrants.ad` 公开面):

- `Tape.snapshot(*arrays)`: 分配同形状孪生 + 单发射逐对 device→device 拷贝
  (全程 no-tape 抑制窗 — 拷贝是状态保存不是图节点, 入带则反向重放会用事后
  值覆写孪生, A86 T=2 失效模式)+ 压栈; 返回 `TapeSnapshotFrame`
  (positionally 对齐的 `arrays`/`twins`)。tape 强持有帧与孪生至捕获窗关闭。
- `Tape.restore_snapshot()`: 弹栈顶 + 恢复(帧内 dst←src 批量), 返回弹出帧
  (空栈 None)— 纯引擎域 LIFO 形。
- `TapeSnapshotFrame.restore()`: 恢复**本帧**不弹栈 — 供自持 LIFO 通道的
  调用方(mujoqo plan/桥协议按自己的栈弹序驱动, 帧随其条目走)。
- 生命周期(保守过持, 与 A91① 同形): 非嵌套 tape `grad()` 成功完成即清扫;
  最外层 tape 退出全量清扫(嵌套过持至最外层); 已被调用方通道引用的帧不受
  清扫影响(清扫只解除 tape 栈持有)。
- v1 边界(如实标注): 孪生每次新分配(池化后置 — 旧 QD_A84_POOL 路径仍服务
  未迁移区); 拷贝逐对发射(无分段合批); 单数组孪生分配失败跳过该数组
  (与旧 per-array try/except 语义同)。孪生带 `_qd_a84_twin` 标记(mujoqo
  plan/桥孪生扫描契约: F-a pin/退役、DRY 钉扎照常识别; 引擎孪生不入池,
  池退役半边对其结构性 no-op)。

试点(mujoqo euler_solve_ift, 本窗): 前向五件套快照块(~45 行 → 10 行
`target_tape.snapshot(...)`)与反向恢复块(~36 行 → 8 行 `frame.restore()`)
迁移至引擎 API; snap 载体 = dict 子类 + 帧属性(所有 plan/桥 dict 消费者
逐字不变, 帧不入 items()); `_EULER_SNAP_STACK` 保留为 plan/桥通道
(F-a 归因 / 重放重推 / DRY 回推契约逐字), 反向弹栈 + observer 交付路径
不动。tape 未激活路径(RL rollout)行为逐字不变(快照本不发生)。

门: `tests/python/test_tape_snapshot.py` 18 passed(x64+cuda 双 arch) —
LIFO 弹序逐位 / 嵌套 tape 栈独立 / frame.restore 不弹栈 + twins 句柄形 /
调用方过滤形(qd_perstep 契约) / gc 跨越强引用 / grad 完成清扫 + 最外层
全量清扫 / 反向 VJP 消费恢复快照(frame 形 + pop 形)/ 未快照覆写腐蚀对照;
既有面回归 test_tape_residual 19P + test_custom_vjp 7P +
test_ad_basics 108P 零破坏。mujoqo 侧门(plan_ad_ift/plan_ad_reverse 逐位
+ t3 hash 三档 + bptt + constraint + smooth)见战役窗报告。

**引擎侧观察(A91① 遗留面, 如实入账)**: `register_vjp` 以 `@qd.kernel`
返回的 QuadrantsCallable 为键, 而 `Tape.grad()` 反放查询命中的是
`kernel.py` 插带的内层 Kernel 对象(`tape.calls` 实录 `func is
callable._primal`)— 裸 kernel 注册的 dispatch 在现构建**不命中**(auto
adjoint 兜底, 数学同值故 A91① 门未显红)。引擎测试键 `primal._primal`
可达真 dispatch; wrapper→Kernel 键归一为 A91③/P1 面挂账(非本窗修)。
