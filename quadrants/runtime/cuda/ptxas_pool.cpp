// quadrants/runtime/cuda/ptxas_pool.cpp
// W44 R5: ptxas 子进程并行池 — 实现注记见 ptxas_pool.h 头注。
//
// 时序事实(Phase 0 实测, bench_artifacts/w44_ptxas_iter.log 2026-12-30):
// 现架构冷编译的 ptxas 调用处于 launch 序邻接路径 (python 等待本核 cubin
// 才能加载模块/解析函数句柄/发射, 然后才开始下一核的 LLVM 编译), 因此稳态
// 下池内同时至多 1 个在飞作业 — 池保留并行结构 (多生产者并发 add_module
// 时按 limit 并行), 但单线程发射流的墙钟不变。冷编译墙钟的主导项是串行
// LLVM/python 编译路径 (tunnel3 实测 78%), ptxas 段仅 17.4%。

#include "quadrants/runtime/cuda/ptxas_pool.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

#include "quadrants/common/logging.h"

namespace quadrants::lang {
namespace {

// 进程级单例 (有意泄漏, 永不析构): 避免静态析构序与 worker 线程销毁耦合
// (joinable std::thread 在静态析构时 terminate)。worker 池在首个 limit>1
// 的作业提交时惰性启动 — limit<=1 的机器/会话零线程开销。
class PtxasPool {
 public:
  static PtxasPool &instance() {
    static PtxasPool *pool = new PtxasPool();  // intentional leak
    return *pool;
  }

  void ensure_workers(int count) {
    std::lock_guard<std::mutex> lock(mu_);
    if (started_.load(std::memory_order_relaxed)) {
      return;
    }
    started_.store(true, std::memory_order_relaxed);
    for (int i = 0; i < count; ++i) {
      std::thread([this] { worker_loop(); }).detach();
    }
  }

  std::future<int> submit(std::function<int()> task) {
    auto job = std::make_shared<Job>();
    job->task = std::move(task);
    std::future<int> future = job->promise.get_future();
    {
      std::lock_guard<std::mutex> lock(mu_);
      queue_.push_back(std::move(job));
    }
    cv_.notify_one();
    return future;
  }

 private:
  PtxasPool() = default;

  struct Job {
    std::function<int()> task;
    std::promise<int> promise;
  };

  void worker_loop() {
    for (;;) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return !queue_.empty(); });
        job = std::move(queue_.front());
        queue_.pop_front();
      }
      int rc = 0;
      try {
        rc = job->task();
      } catch (...) {
        // 不吞错: 异常原样送回调用线程 (future.get 重抛)。
        job->promise.set_exception(std::current_exception());
        continue;
      }
      job->promise.set_value(rc);
    }
  }

  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Job>> queue_;
  std::atomic<bool> started_{false};
};

}  // namespace

int ptxas_jobs_limit() {
  static const int limit = [] {
    if (const char *v = std::getenv("QD_PTXAS_JOBS")) {
      if (v[0] != '\0') {
        const int n = std::atoi(v);
        if (n > 0) {
          return n;
        }
      }
    }
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) {
      hw = 1;
    }
    return static_cast<int>(std::min(hw, 8u));
  }();
  return limit;
}

int run_ptxas_job(std::function<int()> task) {
  const int limit = ptxas_jobs_limit();
  if (limit <= 1) {
    // 串行原路径: 与 W43B 逐字等价 (调用线程 std::system 阻塞)。
    return task();
  }
  // 池路径启用实证 (假配置跑判例纪律): 一次性启动日志, 之后零逐发噪音。
  static std::atomic<bool> announce{false};
  if (!announce.exchange(true, std::memory_order_relaxed)) {
    QD_INFO("QD_PTXAS_JOBS={} ptxas pool started ({} workers)", limit, limit);
  }
  PtxasPool::instance().ensure_workers(limit);
  std::future<int> future = PtxasPool::instance().submit(std::move(task));
  // 调用线程阻塞至本作业完成: add_module 的 cubin 获取时序与现状一致
  // (模块加载仍发生在 add_module 返回前, 消费者契约不变)。
  return future.get();
}

}  // namespace quadrants::lang
