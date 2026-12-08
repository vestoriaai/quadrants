# D-B0/D-B1 libmathdx 集成实施任务书(2026-12-05, 协调人批准立项)

> 上游: docs/libmathdx_integration_feasibility.md(master, M6 评估书 — 可得性已证:
> warp wheel 捆绑 libmathdx 0.4.2 实测/EULA wheel 重分发先例/alpha/CUDA 13.x only
> 本机 nvcc 13.2 ✓/sm_86 ✓ M5 锚 0.1299ms 即本机实证)+ ledger §83.10/§83.11.1。
> 用户指令: 实施 D-B0(可得性与构建注入落地)+ D-B1(桥接), 射程 = blink/super/g1
> 三任务 chol 残差 +0.348/+0.298/+0.218。

## 定义
- **D-B0 可得性与构建注入落地**: 定位本机 libmathdx 0.4.2 产物(源 = 生产 venv 的
  warp 包捆绑, 先 `find .venv/site-packages/warp -name "*mathdx*"` + M6 评估书
  指引); 许可/EULA 复核(wheel 重分发条款); quadrants 构建注入(build.py/cmake
  增 include+link+codegen 头路径, 开关门隔离)。
- **D-B1 桥接最小可证路径**: C++ 侧最小桥 = 用 mathdx 生成的 chol solve 在真实
  系统数据上跑通并测速(BS=35/48 sparse, 目标每解 0.226→≤0.15ms; M5 锚 0.1299
  为上界参照)。完整 tile-op lowering/JIT 尾段合链 = 深水区, 本工单只做
  **桥接原型 + 实测数字**(证明射程), 全量 lowering 若时间不足则如实分阶段交付。

## 工作树/环境
- quadrants-cudabringwt(HEAD 82162a8, 22+ commits, 零未提交源文件); 你的新工作
  commit 在此分支。内存/GPU/锁纪律照旧(RSS>6GB 杀/单编译/flock)。
- 实验数据源: 生产 venv warp 包内的 mathdx 产物(只读引用 — **不得改生产 venv**);
  隔离验证 venv /tmp/venv_engine(54be39de)。
- 双锚制 waiver 预案: mathdx 态正典按门选择(先例: v3 双锚 0bd8124)。

## DoD
- [ ] D-B0: mathdx 产物定位+版本+许可结论 + quadrants 构建注入落地(门控) + 构建绿。
- [ ] D-B1: C++ 桥原型在真实 chol 数据(BS=35/48, nw=4096)上跑通 + 每解实测数字
      (对照 coop_rl 0.226 / M5 锚 0.1299) + 数值对拍(f64 参照包络)。
- [ ] ledger §84.1 草稿 + commit 链 + 终态 .so(如有)装 /tmp/venv_engine 并声明 md5。
- [ ] 若 D-B1 全量 lowering 不可达: 交付分阶段计划(剩余工程量清单) — 如实分阶段
      交付合法。
