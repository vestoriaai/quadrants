// quadrants/runtime/cuda/ptxas_pool.h
// W44 R5: ptxas 子进程并行池 — 按 kernel 粒度派发 PTX→cubin 汇编作业。
//
// 背景: W43B P0-1 起, 引擎冷编译对每个 kernel module 的 PTX 调一次官方
// ptxas 子进程 (JITSessionCUDA::load_or_build_cubin), 历史上逐核串行。
// 本池把 "spawn ptxas + 等待" 的执行位置从调用线程挪到 worker 池, 使多个
// kernel 的 ptxas 作业在结构上可以并行。每 kernel 独立输出 cubin 文件、
// 进程间零交互、同输入同工具输出逐字节同 — 并行化天然逐位安全。
//
// 旋钮 QD_PTXAS_JOBS:
//   未设/0      => 自动 = min(std::thread::hardware_concurrency(), 8)
//                  (上帽 8: 巨核 PTX 单次 ptxas RSS 可达 GB 级, 与 20G
//                  编译窗 cgroup 帽对齐)
//   1           => 退化为串行原路径 (调用线程内联 std::system, 与历史
//                  行为逐字等价)
//   N>1         => N 个 worker 的池
//
// 失败语义: 任务闭包返回的 rc / 抛出的异常原样透传给调用线程 (不吞错,
// 与现状等价; 无超时机制也与现状一致 — std::system 阻塞至子进程退出)。
#pragma once

#include <functional>

namespace quadrants::lang {

// 解析 QD_PTXAS_JOBS (会话内缓存一次)。
int ptxas_jobs_limit();

// 把一个 ptxas 作业提交到池。limit<=1 时在调用线程内联执行 (串行原路径);
// limit>1 时入队并阻塞至本作业完成, 返回其 rc (异常原样重抛)。
int run_ptxas_job(std::function<int()> task);

}  // namespace quadrants::lang
