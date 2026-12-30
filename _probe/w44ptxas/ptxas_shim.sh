#!/bin/bash
# W44 R5 ptxas 计时 shim — QD_PTXAS 指向本脚本。
# 记录每次调用的起止墙钟 + argv 后原样 exec 真 ptxas(同输入同工具, 输出逐字节同)。
# 用途: Phase 0 冷编译预算分解(逐核 ptxas 耗时/时间线邻接结构) + A/B 门 PTX→cubin 段计时。
# 日志: $QD_PTXAS_SHIM_LOG, 行格式: END_NS START_NS RC <argv...>
# 并发安全: >> 单行 O_APPEND 原子写(<PIPE_BUF)。
REAL_PTXAS="/home/qwe/.local/cuda-13.2/bin/ptxas"
LOG="${QD_PTXAS_SHIM_LOG:?QD_PTXAS_SHIM_LOG must be set}"
T0=$(date +%s%N)
"$REAL_PTXAS" "$@"
RC=$?
T1=$(date +%s%N)
printf '%s %s %s %s' "$T1" "$T0" "$RC" >> "$LOG"
for a in "$@"; do printf ' %q' "$a" >> "$LOG"; done
printf '\n' >> "$LOG"
exit $RC
