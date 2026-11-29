# §一百二十二 adfix 刀(adstack 容量溢出修复)探针集 — 运行方式与结论摘要(脚本头注含各自用法).
#
# 结论摘要(证据链, 台账跟进见 mujoqo §一百二十二 adfix 条):
#   1. QD_ADSTACK_CHECK 探针忠实化: 原探针只门 push(走 heap-header helper), alloca 仍走 release
#      count_alloca 清零, pop 也不减 header → header 单调增长, 在 per-iteration 重置语义的核上
#      制造伪溢出(adaptive census offender _next_time allocated=required=[3,3,..] 即此伪影).
#      本刀把 alloca(含 lazy-float LCA stack_init)/pop/loadtop/acc-adjoint 全部门到 helper 路径
#      == debug 构建语义. 忠实化后: check 形态与 debug 形态(QD_OOB_SOFT=1 继续跑)溢出行为一致.
#   2. 生产(release)形态溢出实证: QD_ADSTACK_GUARD(默认开)冷路径信号(stack_push_guard_overflow)
#      在生产形态(无 check)下于 contact 场景 deterministic 抛出 — offender
#      kernel__nxn_broadphase_det_*_reverse_grad task#1(103 栈全 256), 容量 bisect 真实需求
#      512<need<=768(64k 干净). 基线(GUARD=0)的 bitwise-通过本身是无界写落点彩票(越界写进邻栈槽
#      再被 pop 回来, 布局运气好时逐位一致, 运气差时 = §一百二十二 flaky Bus error).
#   3. 分析器低估机理(治本输入, 已文档化未根治): determine_ad_stack_size 在 compile_to_offloads
#      内运行, 早于 offload_to_executable 的 per-task 变换 — broadphase reverse_grad IR push 位点
#      294(after_offload)→640(final LLVM), 后段变换(scalarize/segment 等)倍增 push 位点后 sizer
#      不再重跑. 另: CFG builder 对 offload 并行任务体不建迭代回边(build_cfg visit(OffloadedStmt)
#      只下钻不闭环), 跨 offload 区域(alloca 在区外+push 在并行体内)的栈被 phase-1 单遍 DP 低估 —
#      本刀已加"跨区域延迟到 phase-2 + OffloadedStmt trip 乘子"的声学性修复(transmission_while
#      在 adaptive 下从静默低估改为正确 hard-error).
#   4. QD_ADSTACK_GUARD=0 逐位回退(行为与基线全等, contact_release 测试回绿).
#
# 探针:
#   census.py [fixed|adaptive|both]   - QD_ADSTACK_CHECK=1 census(忠实化后), 全诊断输出
#   prod_census.py [size] [cycles]    - 生产形态(debug=False 无 check)+GUARD 冷路径信号 census
#   ir_probe.py                       - QD_DUMP_IR 场景全核 IR dump(DUMP_DIR 必设)
#   sha_one.py                        - 单臂 SHA(ADFIX_ARM=on|off), GUARD 0/1 数值对照
#   wall_one.py / wall_ab.sh          - 16rep x 2 快速交替 wall A/B(ADFIX_T/ADFIX_NCYC/ADFIX_REPS)
# 运行目录: cd /Users/mini0/Code/mujoqo && QD_LOGIC_FOLD=<0|1> [QD_ADSTACK_CHECK=1] \
#   _port.venv-vecsel/bin/python /Users/mini0/Code/quadrants/wt-adfix/_probe/adfix/<script>
