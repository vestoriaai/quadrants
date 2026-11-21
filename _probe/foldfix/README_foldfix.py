# §一百一十九 刀2(foldfix)根因定位探针集 — 运行方式与结论摘要(脚本头注含各自用法).
#
# 根因定案(证据链, 详见台账跟进条目):
#   1. QD_LOGIC_FOLD 的 const-LHS 折叠本身不是越界写的根因——它只是重塑 CPU 反向 AD 的
#      adstack 布局(broadphase adjoint: 103→75 stack alloc / 294→221 push 位点, a5 IR diff 实证),
#      从而移动了"越界写落到哪个牺牲栈"的落点.
#   2. 真正根因 = 固定/自适应两形态下 adstack 容量上界被低估(或固定 ad_stack_size=256 直接
#      绕过 determine_ad_stack_size 分析), 而 release CPU codegen 的内联 push 无越界检查
#      (codegen_llvm.cpp visit(AdStackPushStmt) release 路径显式丢弃 n+1>max 检查):
#      kernel__nxn_broadphase_det / _next_position 的 reverse_grad 每线程 push 深度超 256,
#      slot 写越过本栈区间砸进同线程 slab 的相邻栈 → 反向 pass 后段 pop 出被污染值当索引用
#      → 远越界 float store(事故 lldb: str s0,[x13,w10,sxtw#2]) → flaky Bus error.
#   3. 生产路径实证: QD_ADSTACK_CHECK=1(本分支探针门, 见 adstack_census.py)在 debug=False
#      生产代码形态下双臂(fold 0/1)首 cycle 即触发 Adstack overflow; adaptive(ad_stack_size=0)
#      同样溢出 = 分析器低估, 非测试配置问题. debug 形态另见 transmission adjoint [0,21]
#      列越界(双臂同样存在, (8,21) 阵列内 flat-in-bounds, 通常无感).
#
# 探针:
#   loop_repro.sh [N]        - QD_LOGIC_FOLD=1 循环跑 contact_release 单测抓崩(今日 30 次未复现)
#   ir_dump_ab.py            - QD_DUMP_IR 双臂全 kernel IR dump 到 DUMP_DIR(双臂 diff 用)
#   debug_oob_hunt.py [N]    - debug=True 逐访存边界检查跑场景(首个 OOB 位点直接抛)
#   oob_census.py            - debug+QD_OOB_SOFT=1 软 OOB census(逐 cycle 捕获继续, 全位点清单)
#   adstack_census.py        - 生产形态(debug=False)+QD_ADSTACK_CHECK=1 adstack 越界 census
#   adstack_census_adaptive.py - 同上但 ad_stack_size=0(adaptive)
#   stress_loop.py [N]       - 生产形态同进程长循环(400 cycle bitwise 稳定实证)
# 运行目录: cd /Users/mini0/Code/mujoqo && QD_LOGIC_FOLD=<0|1> [QD_OOB_SOFT=1] \
#   _port.venv-vecsel/bin/python _probe/foldfix/<script>(需对应探针 wheel)
