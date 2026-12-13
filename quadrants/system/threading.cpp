/*******************************************************************************
    Copyright (c) The Quadrants Authors (2016- ). All Rights Reserved.
    The use of this software is governed by the LICENSE file.
*******************************************************************************/

#include "quadrants/system/threading.h"

#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace quadrants {

bool test_threading() {
  auto tp = ThreadPool(20);
  for (int j = 0; j < 100; j++) {
    tp.run(10, j + 1, &j, [](void *j, int _thread_id, int i) {
      double ret = 0.0;
      for (int t = 0; t < 10000000; t++) {
        ret += t * 1e-20;
      }
      QD_P(int(i + ret + 10 * *(int *)j));
    });
  }
  return true;
}

ThreadPool::ThreadPool(int max_num_threads) : max_num_threads(max_num_threads) {
  exiting = false;
  started = false;
  running_threads = 0;
  timestamp = 1;
  last_finished = 0;
  task_head = 0;
  task_tail = 0;
  thread_counter = 0;
  // Q1 wave-2: the per-seat cvs must exist BEFORE any worker thread spawns -
  // target() indexes them by its seat id immediately after assigning one.
  slave_cvs = std::vector<std::condition_variable>((std::size_t)max_num_threads);
  slave_waiting.assign((std::size_t)max_num_threads, 0);
  threads.resize((std::size_t)max_num_threads);
  for (int i = 0; i < max_num_threads; i++) {
    threads[i] = std::thread([this] { this->target(); });
  }
}

void ThreadPool::run(int splits, int desired_num_threads, void *task_context, TaskFn *task_fn) {
  {
    std::lock_guard _(mutex);
    this->task_context = task_context;
    this->task_fn = task_fn;
    // Q1 wave-2 (pool sync herd): never invite more slaves than there are
    // tasks. The old code woke every seat on every job regardless; slaves
    // that find no task still bounce the pool mutex (started bookkeeping +
    // re-sleep), which is what made a single-task desired=32 round trip cost
    // 20.95us. Seat semantics are unchanged: a slave participates iff
    // thread_id < desired_num_threads, and splits tasks distributed over
    // min(desired, splits) slaves lose no parallelism (each invited slave can
    // grab at least one task).
    this->desired_num_threads =
        std::min(std::min(desired_num_threads, max_num_threads), std::max(splits, 1));
    QD_ASSERT(this->desired_num_threads > 0);
    started = false;
    task_head = 0;
    task_tail = splits;
    timestamp++;
    QD_ASSERT(timestamp < (1LL << 62));  // avoid overflowing here
  }
  if (splits <= 0) {
    // Empty task range: no slave needs to run. Safe to return without the
    // master wait - the pool is synchronous (run() only returns after
    // running_threads == 0), so no slave can be mid-task here; a slave that
    // re-checks its predicate mid-transition sees task_head >= task_tail and
    // idles back without touching anything the next run() would overwrite.
    QD_ASSERT(task_head >= task_tail);
    return;
  }
  // Q1 wave-2: wake ONLY the invited seats, and only the ones actually
  // blocked in their per-seat cv. A slave between jobs re-evaluates the
  // predicate under the mutex when it enters its cv wait, so state published
  // before it blocks is never lost; notifying a waiter is therefore an
  // optimization, not the delivery mechanism. Seats outside [0, desired)
  // keep sleeping (their predicate is false). In the steady back-to-back
  // launch regime the waiters set is empty (slaves are between jobs, not
  // blocked), so publishing a job costs zero futex syscalls; blocked seats
  // are notified AFTER the mutex is released so a woken slave never queues
  // behind the master's notify loop.
  {
    std::lock_guard _(mutex);
    notify_scratch_.clear();
    for (int i = 0; i < this->desired_num_threads; i++) {
      if (slave_waiting[i]) {
        notify_scratch_.push_back(i);
      }
    }
  }
  for (int seat : notify_scratch_) {
    slave_cvs[seat].notify_one();
  }
  {
    std::unique_lock<std::mutex> lock(mutex);
    // TODO: the workers may have finished before master waiting on master_cv
    master_cv.wait(lock, [this] { return started && running_threads == 0; });
  }
  QD_ASSERT(task_head >= task_tail);
}

void ThreadPool::target() {
  uint64 last_timestamp = 0;
  int thread_id;
  {
    std::lock_guard<std::mutex> lock(mutex);
    thread_id = thread_counter++;
  }
  while (true) {
    {
      std::unique_lock<std::mutex> lock(mutex);
      // Q1 wave-2: publish "blocked in this seat's cv" while holding the
      // mutex so the master's waiter snapshot (taken under the same mutex)
      // is always consistent with the predicate state. The flag is cleared
      // the moment the wait returns, before the predicate result is acted on.
      slave_waiting[thread_id] = 1;
      slave_cvs[thread_id].wait(lock, [this, last_timestamp, thread_id] {
        return (timestamp > last_timestamp && thread_id < desired_num_threads) || this->exiting;
      });
      slave_waiting[thread_id] = 0;
      last_timestamp = timestamp;
      if (exiting) {
        break;
      } else {
        if (last_finished >= last_timestamp) {
          continue;
          // This could happen when part of the desired threads wake up and
          // finish all the task, and then this thread wake up finding nothing
          // to do. Should skip this task directly.
        } else {
          started = true;
          running_threads++;
        }
      }
    }

    while (true) {
      // For a single parallel task
      int task_id;
      {
        task_id = task_head.fetch_add(1, std::memory_order_relaxed);
        if (task_id >= task_tail)
          break;
      }

      task_fn(this->task_context, thread_id, task_id);
    }

    bool all_finished = false;
    {
      std::lock_guard<std::mutex> lock(mutex);
      running_threads--;
      if (running_threads == 0) {
        all_finished = true;
        last_finished = last_timestamp;
      }
    }
    if (all_finished)
      master_cv.notify_one();
  }
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lg(mutex);
    exiting = true;
  }
  // Q1 wave-2: per-seat cvs - wake every seat (destruction invites everyone).
  for (auto &cv : slave_cvs)
    cv.notify_all();
  for (auto &th : threads)
    th.join();
}

}  // namespace quadrants
