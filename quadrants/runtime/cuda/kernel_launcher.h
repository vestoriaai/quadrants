#pragma once

#include <deque>
#include <string>
#include <vector>

#include "quadrants/codegen/llvm/compiled_kernel_data.h"
#include "quadrants/runtime/cuda/graph_manager.h"
#include "quadrants/runtime/llvm/kernel_launcher.h"

namespace quadrants::lang {
namespace cuda {

class KernelLauncher : public LLVM::KernelLauncher {
  using Base = LLVM::KernelLauncher;

  struct Context {
    JITModule *jit_module{nullptr};
    const std::vector<std::pair<int, Callable::Parameter>> *parameters;
    std::vector<OffloadedTask> offloaded_tasks;
    // Per-kernel-handle persistent scratch. See the matching AMDGPU `Context` struct in
    // `runtime/amdgpu/kernel_launcher.h` for the rationale: `publish_adstack_metadata`'s host-eval branch
    // recursively launches `snode_reader_*` kernels via this same launcher, and a launcher-global persistent
    // buffer would let those recursive launches overwrite the parent's `arg_buffer` / `RuntimeContext` before
    // the parent kernel reads them. Per-handle isolation prevents the cross-clobber.
    void *arg_buffer_dev_ptr{nullptr};
    std::size_t arg_buffer_capacity{0};
    void *runtime_context_dev_ptr{nullptr};
    // CPU-10 补充 26 (cuda bring-up capture line): pinned host staging. During
    // stream capture, pageable HtoD/DtoH are synchronous and therefore
    // forbidden — the per-launch arg/result staging used to be plain heap
    // (pageable), which both blocked capture and serialized every eager launch
    // (~222 pageable copies/step on the humanoid bench). Per-handle pinned
    // scratch keyed to ONE stream (stream change ⇒ ephemeral fallback, race
    // note above still applies). QD_LAUNCHER_PINNED=0 reverts.
    char *pinned_host_arg{nullptr};
    std::size_t pinned_host_arg_cap{0};
    char *pinned_host_result{nullptr};
    std::size_t pinned_host_result_cap{0};
    void *scratch_stream{nullptr};
    // perf/arg-skip (2026-12-02, AD 冲顶): 上次上传到 `arg_buffer_dev_ptr` 的参数
    // 字节影子。稳态仿真周期里绝大多数发射的参数块逐字节不变(模型常量 + 稳定
    // ndarray 指针), memcmp 命中即可跳过 host memcpy + H2D 上传(device scratch
    // 持有同样字节, 同流序内核读到相同内容)。精确 memcmp(非哈希) ⇒ 零误判面。
    // 仅 use_persistent_scratch 路径有效(ephemeral 每次新分配)。捕获路径已
    // 内建同样的 step-invariant 纪律(capture_arg_fast), 此处扩展到 eager。
    // QD_ARG_SKIP=0 回退。
    char *arg_shadow{nullptr};
    std::size_t arg_shadow_cap{0};
    bool arg_shadow_valid{false};
    // [M190] replay-channel arg-skip qualification: the (single) prebound ctx
    // object this handle's device scratch + shadow are valid for. Eager launches
    // use per-call ctx builders, so the eager path never matches (and never
    // steals) the slot; a byte mismatch at the shadow falls through to the full
    // path and re-qualifies. QD_LAUNCH_REPLAY_ARGFAST=0 reverts.
    void *argfast_ctx{nullptr};
    bool argfast_ok{false};
    // [M192] rotating pinned transfer staging (QD_LAUNCHER_PINNED_XFER): the
    // external-array transfer path issues H2DAsync straight from PAGEABLE host
    // buffers -- on the legacy stream that serializes the whole queue (M190a
    // nsys: ext_arr staging drains ~6ms/cycle). Four rotating pinned slots per
    // handle widen the overwrite-before-complete margin; grow to max transfer
    // size on demand. QD_LAUNCHER_PINNED_XFER=0 (default) reverts.
    void *xfer_pin[4]{nullptr, nullptr, nullptr, nullptr};
    std::size_t xfer_pin_cap{0};
    int xfer_pin_idx{0};
  };

 public:
  using Base::Base;

  void launch_llvm_kernel(Handle handle, LaunchContextBuilder &ctx) override;
  Handle register_llvm_kernel(const LLVM::CompiledKernelData &compiled) override;
  bool materialize_graph(const CompiledKernelData &compiled_kernel_data, LaunchContextBuilder &ctx) override;
  std::size_t get_graph_cache_size() const override {
    return graph_manager_.cache_size();
  }
  bool get_graph_cache_used_on_last_call() const override {
    return graph_manager_.used_on_last_call();
  }
  std::size_t get_graph_num_nodes_on_last_call() const override {
    return graph_manager_.num_nodes_on_last_call();
  }
  std::size_t get_graph_num_checkpoints_on_last_call() const override {
    return graph_manager_.num_checkpoints_on_last_call();
  }
  int get_graph_last_yield_cp_id_on_last_call() const override {
    return graph_manager_.last_yield_cp_id_on_last_call();
  }
  std::size_t get_graph_total_builds() const override {
    return graph_manager_.total_builds();
  }

 private:
  void launch_offloaded_tasks(LaunchContextBuilder &ctx,
                              JITModule *cuda_module,
                              const std::vector<OffloadedTask> &offloaded_tasks,
                              void *device_context_ptr,
                              void *host_ctx_override = nullptr);
  void launch_offloaded_tasks_with_do_while(LaunchContextBuilder &ctx,
                                            JITModule *cuda_module,
                                            const std::vector<OffloadedTask> &offloaded_tasks,
                                            void *device_context_ptr);

  // std::deque (not std::vector): `publish_adstack_metadata`'s host-eval branch recursively registers snode-reader
  // kernels via this same launcher, calling `contexts_.resize()` while a parent `launch_llvm_kernel` frame still
  // holds a reference into the container.  std::deque never invalidates references on push_back / resize, so the
  // parent's `launcher_ctx` reference survives the child's registration.
  std::deque<Context> contexts_;
  GraphManager graph_manager_;
  // `result_buffer` stays launcher-global: kernels write to it, the host reads it back synchronously before any
  // other kernel runs as a reader, so recursive snode-reader launches that reuse the buffer cannot smuggle stale
  // bytes into the parent's read path. Grown amortised-doubling. See `runtime/amdgpu/kernel_launcher.h` for the
  // matching scheme and the recursive-launch rationale this whole layout is designed around.
  void *persistent_result_buffer_dev_ptr_{nullptr};
  std::size_t persistent_result_buffer_capacity_{0};

 public:
  ~KernelLauncher() override;
};

}  // namespace cuda
}  // namespace quadrants::lang
