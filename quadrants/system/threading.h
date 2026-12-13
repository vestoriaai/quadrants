/*******************************************************************************
    Copyright (c) The Quadrants Authors (2016- ). All Rights Reserved.
    The use of this software is governed by the LICENSE file.
*******************************************************************************/

#pragma once

#include "quadrants/common/core.h"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <thread>
#include <vector>

namespace quadrants {

using TaskFn = void(void *ctx, int thread_id, int task_id);
using ParallelFor = void(int n, int num_threads, void *, TaskFn task_fn);

class ThreadPool {
 public:
  std::vector<std::thread> threads;
  // Q1 wave-2 (pool sync herd, 2026-12-14): one condition variable per slave
  // seat plus a per-seat "blocked in wait" flag (guarded by |mutex|). The
  // old single shared cv + notify_all() woke every slave on every job - for a
  // single-task job with desired=32 the round trip measured 20.95us, almost
  // all of it 31 useless wakeups that bounce the pool mutex and re-sleep.
  // run() now wakes exactly the invited seats (thread_id < desired, itself
  // capped at the task count) and only the ones actually blocked; slaves
  // between jobs re-check the predicate under the mutex on cv entry, so a
  // notify is only ever an optimization, never the delivery mechanism.
  std::vector<std::condition_variable> slave_cvs;
  std::vector<char> slave_waiting;
  // Scratch for run()'s waiter snapshot before the post-unlock notify loop.
  // Only run() touches it; the pool is synchronous (one master at a time), so
  // reuse never races.
  std::vector<int> notify_scratch_;
  std::condition_variable master_cv;
  std::mutex mutex;
  std::atomic<int> task_head;
  int task_tail;
  int running_threads;
  int max_num_threads;
  int desired_num_threads;
  uint64 timestamp;
  uint64 last_finished;
  bool started;
  bool exiting;
  TaskFn *task_fn;
  // Opaque context passed to task_fn. LLVM runtime tasks use loop-specific helper contexts here, not
  // quadrants::lang::Context.
  void *task_context;
  int thread_counter;

  explicit ThreadPool(int max_num_threads);

  void run(int splits, int desired_num_threads, void *task_context, TaskFn *task_fn);

  static void static_run(ThreadPool *pool, int splits, int desired_num_threads, void *task_context, TaskFn *task_fn) {
    return pool->run(splits, desired_num_threads, task_context, task_fn);
  }

  void target();

  ~ThreadPool();
};

}  // namespace quadrants
