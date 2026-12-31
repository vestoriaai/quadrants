# metal_borrow_from_warp_metal — warp 生态 Metal 后端可借鉴清单(单向借鉴,不做基座切换)

立项 2026-12-31(mac 会话)。定位:统一 qd + mujoqo 决议下的**单向借鉴**清单——
语义/方法论/坑位抄进来,基座不换(理由与选型讨论见会话记录;官方 warp 对
macOS 长期 CPU-only,我们的 metal 是一等公民路线)。参照实现两枚:

- **CoderGangW/warp** `codergangw/metal-backend` 分支(RFC
  [NVIDIA/warp#2502](https://github.com/NVIDIA/warp/discussions/2502),2026-12-03,
  0 回应)+ 仓库内 `design/metal-backend.md`(机制/数字/编译器缺陷的权威来源)
  + **CoderGangW/metalwarp**(mjwarp/mjlab 上 metal 的补丁与脚本)。
- **innate-inc/warp-metal**(overlay wheel,版本制 pin warp-lang 1.17.x;声称
  支持 tapes/backward;要求 macOS 15+ / Metal 3.2)。

## A. metal graph(G3 缺口)的补法 —— 重编码式,ICB 档退役

- 机制:capture 期每个 launch/fill/copy 记一条 command(pipeline、grid、含 GPU
  地址的参数字节、引用 buffer 集合);replay 把命令按序**重新编码**进普通
  cmdbuf + 单次 commit。不依赖 Metal 原生图结构,codegen(SPIR-V→MSL)不动,
  工作面全在 runtime 记录/重放层——与重放阶梯的"重编码"臂一致
  (`docs/backend_abstraction_and_graph_architecture_design.md:93`),记录抽象
  可与 gfx(vulkan)的"重录"共用。
- **ICB 正式退役依据**(他们实测否决,与我们"ICB 意义不大"的预判互证):
  ICB 要 pipeline 为间接执行特编、参数必须搬进 buffer 不能内联、ICB 内命令
  可能并发必须手补 barrier;而收益端"跳过重编码"只占单 env 物理步图回放
  时间的约 1/6。
- 数字(校准收益上限):303 launch + 27 fill + 3 copy 的物理步,Python 直发
  6.9ms → 图回放 2.0–2.6ms(省的是**发射侧 host 开销**,不是 GPU 时间);
  4096 env 时两者持平;整图打包成单个 cmdbuf 提交反而更慢(单 env 7.3ms)。
- capture 语义(与我们已有机制同构,可互验):
  - capture 期分配的 buffer 所有权移交 graph(释放时 allocator 移交,防下一拍
    复用覆写)——与 A91 pin registry 同危害类。
  - capture 拒绝清单(host 内存操作、host fill/copy、capture_if/while 的条件
    读)与 QD_CAPTURE_IF"窗内响亮拒绝"同语义。
  - 他们的同步点遗漏事故(capture_if/while 条件读漏 sync → solver 多迭代,
    **静默错值**)与我们 metal AD 游走通道同形;其 WARP_METAL_SYNCHRONOUS=1
    二分旋钮 = 我们的 QD_METAL_ORDERING_EVENT=0 同款手法。
- Metal 特有限制:MTLCommandBuffer 一次性(commit 后不可重提交),所以"重编码"
  是每拍重发编码指令,不是 Vulkan 命令缓冲那种录一次提交 N 次;收益来自
  批提交 + 去 Python 逐发射开销。

## B. 发射与资源

- 非 tile launch 默认 block 128 线程(与我们 block_dim 惯例的对齐点)。
- threadgroup memory 预算红线:并发驻留推断 ~2.5MB;分解类 kernel 从 4.9KB
  →0.34ms 涨到 27.6KB→2.37ms(同 4096 blocks)。对照我们 metal tgmem 32KB/核
  (`python/quadrants/lang/device.py:202`)。
- allocator:按 exact size 复用;每在飞 cmdbuf 持其 buffer 引用直至完成;
  capture 期 buffer 归 graph(见 §A)。对照我们的池 + QD_ALLOC_LOG 对账面。
- 单 queue 设计获外部印证:他们拒绝 PyTorch MPS 共享,理由 = Metal 不保证
  跨 queue 顺序——与我们"多流"排除记录一致。

## C. 门禁方法论(直接可抄)

- **per-kernel CPU 对照 replay 检验**:CPU 步进产生输入 → 逐 kernel 在 metal
  重放 → 对拍输出(整数精确、浮点容差)。比整步 6-file 门更细,适合新
  op / campaign 加门。
- **发布 parity 门槛**:模型卡 DOF 阈值两侧(20/27/35/36/48 跨线程协作档)+
  81 DOF 必须报错;CPU vs metal 步进状态比对。他们曾以此在发布前抓到
  factorization bug。
- **缺陷修法随缺陷走**:每个编译器缺陷一个 reduced probe + 回归测试。

## D. Apple GPU 编译器缺陷目录(4 个已上报 Apple + 1 个服务崩溃)

reduced probe 在 CoderGangW design doc,引入时以该文档为准,此处立索引:

1. unrolled 循环嵌套丢 thread-local 数组的 store;
2. out-of-line 函数读到陈旧数组(workaround:大值传参函数 always_inline);
3. 常量下标读漏循环写入;
4. **变址读在 zero-fill 后漏读 store —— 静默错值**。与我们 metal AD 残余
   2–3% 通道假设("物理指针旁路 hazard tracking")形状一致,列为
   `darwin_local_bootstrap.md §6` 第一项战役的对照证据;
5. 编译器服务对 6x6 矩阵链崩溃;读回循环 `#pragma clang loop unroll(disable)`;
   32 分量上限。

## E. 稳定性 watchdog(整机重启风险)

- 事实:死循环 kernel 饿死 WindowServer → mac 约 **2 分钟自动重启**(他们
  在 mjwarp 测试套件上真实撞过一次)。
- 对策(其实现):设备侧 loop limit(每迭代计数,首个超限者 CAS 报告
  kernel id)+ host 等 GPU >30s 自杀退出。
- 我们的动作:门禁脚本先加进程级 `timeout` 包裹(机械);引擎侧 loop-limit
  形态随 metal builder P3 立项。

## F. 不借 / 已领先的部分(防止反向照抄)

- 反向模式(tape/AD):CoderGangW 明确 non-goal;我们 metal AD 双闸已落地
  (31e54de40)。innate 线声称支持 tapes,可对照其流/同步实现校验
  MTLSharedEvent 链,但基座不换。
- f64:双方都没有(SPIR-V 路径无 f64;warp-metal 同)。
- mjwarp/mjlab 补丁线(metalwarp):与我们无关——mujoqo 是 MuJoCo 语义的
  平行实现,无 fork 税。生态情报:mjw.step 官方包零修改可跑(只换 warp-lang
  wheel),mjlab/训练链要 fork 分支 patch(设备感知分配等两处通用件),上游未收。

## G. 触发条件与挂账

- **G1 metal builder P3 提级**(触发:metal 上出现发射开销占主导的真实工作
  负载,或 robostudio 明确要 mac 训练/整步回放路径)→ 按 §A 实施,设计文档
  metal 档删 ICB 留重编码。
- **G2 watchdog** → `darwin_local_bootstrap.md §6` 挂账(脚本级先行)。
- **G3 编译器缺陷 probe 集**(§D)→ metal AD 残余通道排查的对照工具。

## 背景校准(为什么是"借优化"不是"抄基座")

rod 2.01× mjwarp(台账 sg-capture-enable)**不是算子普适快**:humanoid 场景
qd 落后(台账 mmjlab 条目 0.077× 口径),单算子 mjwarp chol 0.068ms vs qd
tile_cholesky 0.175ms(`docs/gpu_primitives_p2p3_judgment.md`)。rod 优势 =
场景无接触(资格门可开整步图)× PCG 迭代帽 × 整步图的乘积,归因 A/B
(同场景关 mjwarp 迭代数对照)未做、如实记。算子层差距按 judgment doc 的
CFMA 微架构杠杆另行立项,与本清单正交。
