#include "quadrants/runtime/gfx/runtime.h"

#include <cstdio>
#include <cstdlib>

#include "quadrants/rhi/alloc_log_hook.h"
#include "quadrants/codegen/spirv/adstack_sizer_shader.h"
#include "quadrants/ir/adstack_size_expr_device.h"
#include "quadrants/program/adstack_size_expr_eval.h"
#include "quadrants/program/program.h"
#include "quadrants/program/launch_context_builder.h"
#include "quadrants/ir/type_factory.h"
#include "quadrants/common/exceptions.h"
#include "quadrants/common/filesystem.hpp"

#include <cstring>
#include <string>
#include <atomic>

// FIXME: (penguinliong) Special offer for `run_codegen`. Find a new home for it
// in the future.
#include "quadrants/codegen/spirv/spirv_codegen.h"

#include <chrono>
#include <array>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define QD_RUNTIME_HOST
#include "quadrants/program/context.h"
#undef QD_RUNTIME_HOST

namespace quadrants::lang {
namespace gfx {

namespace {

constexpr uint32_t kExtArrReadWrite =
    uint32_t(irpass::ExternalPtrAccess::READ) | uint32_t(irpass::ExternalPtrAccess::WRITE);

class HostDeviceContextBlitter {
 public:
  HostDeviceContextBlitter(const KernelContextAttributes *ctx_attribs,
                           LaunchContextBuilder &host_ctx,
                           Device *device,
                           DeviceAllocation *device_args_buffer,
                           DeviceAllocation *device_ret_buffer)
      : ctx_attribs_(ctx_attribs),
        host_ctx_(host_ctx),
        device_args_buffer_(device_args_buffer),
        device_ret_buffer_(device_ret_buffer),
        device_(device) {
  }

  void host_to_device(const std::unordered_map<int, DeviceAllocation> &ext_arrays,
                      const std::unordered_map<int, DeviceAllocation> &ext_array_grads,
                      const std::unordered_map<int, size_t> &ext_arr_size) {
    if (!ctx_attribs_->has_args()) {
      return;
    }

    void *device_base{nullptr};
    QD_ASSERT(device_->map(*device_args_buffer_, &device_base) == RhiResult::success);

    for (int i = 0; i < ctx_attribs_->args().size(); ++i) {
      const auto &arg_kv = ctx_attribs_->args()[i];
      const auto &indices = arg_kv.first;
      const auto &arg = arg_kv.second;
      if (arg.is_array) {
        QD_ASSERT(indices.size() == 1);
        int arg_id = indices[0];
        if (host_ctx_.device_allocation_type[arg_id] == LaunchContextBuilder::DevAllocType::kNone &&
            ext_arr_size.at(arg_id)) {
          // Only need to blit ext arrs (host array)
          auto access_it = std::find_if(ctx_attribs_->arr_access.begin(), ctx_attribs_->arr_access.end(),
                                        [indices](const auto &pair) -> bool { return pair.first == indices; });
          QD_ASSERT(access_it != ctx_attribs_->arr_access.end());
          uint32_t access = uint32_t(access_it->second);
          if (access & kExtArrReadWrite) {
            DeviceAllocation buffer = ext_arrays.at(arg_id);
            void *device_arr_ptr{nullptr};
            // `QD_ERROR_IF` (not `QD_ASSERT`) so the failure message names what was being mapped; a bare
            // `QD_ASSERT(... == RhiResult::success)` would throw but only surface the condition string, leaving
            // the user to guess which map call broke. `QD_ASSERT` is also always-on (not release-gated), so this
            // is purely a message-quality choice.
            QD_ERROR_IF(device_->map(buffer, &device_arr_ptr) != RhiResult::success,
                        "Failed to map ext arr data buffer for host_to_device blit "
                        "(arg_id={} size={} alloc_id={})",
                        arg_id, ext_arr_size.at(arg_id), buffer.alloc_id);
            ArgArrayPtrKey data_ptr_idx{arg_id, TypeFactory::DATA_PTR_POS_IN_NDARRAY};
            const void *host_ptr = host_ctx_.array_ptrs[data_ptr_idx];
            std::memcpy(device_arr_ptr, host_ptr, ext_arr_size.at(arg_id));
            device_->unmap(buffer);
          }
          // Mirror the host gradient buffer into the per-arg device allocation so the kernel can read/accumulate
          // into it. Reverse-mode AD issues an atomic-like read-modify-write via the grad_ptr slot, which on
          // Metal/Vulkan can only target device memory; dereferencing the host pointer directly silently writes
          // to unrelated memory and leaves host-side gradients at zero.
          //
          // The blit is gated on the grad-slot access bits computed by
          // `irpass::detect_external_ptr_grad_access_in_task` and published per-arg in
          // `ctx_attribs_->grad_arr_access`. We mirror whenever any task in the kernel either reads or writes
          // the grad slot: READ covers atomic read-modify-writes (the pre-launch device state must match the
          // host), WRITE covers plain non-atomic partial stores (`x.grad[i] = val` on a torch/numpy tensor) -
          // without the mirror, the device buffer would retain allocator garbage at indices the kernel did not
          // touch and the symmetric d2h readback below would silently overwrite the user's host `.grad` with
          // that garbage. A kernel that never touches `.grad` (the typical forward pass of a reverse-mode
          // kernel) has both bits clear and skips the per-dispatch map + memcpy + unmap entirely.
          auto grad_access_it = std::find_if(ctx_attribs_->grad_arr_access.begin(), ctx_attribs_->grad_arr_access.end(),
                                             [indices](const auto &pair) -> bool { return pair.first == indices; });
          uint32_t grad_access =
              (grad_access_it != ctx_attribs_->grad_arr_access.end()) ? uint32_t(grad_access_it->second) : 0;
          auto grad_it = ext_array_grads.find(arg_id);
          if (grad_it != ext_array_grads.end() && (grad_access & kExtArrReadWrite)) {
            DeviceAllocation grad_buffer = grad_it->second;
            void *device_grad_ptr{nullptr};
            QD_ERROR_IF(device_->map(grad_buffer, &device_grad_ptr) != RhiResult::success,
                        "Failed to map ext arr grad buffer for host_to_device blit");
            // `.at` (rather than operator[]) so we never default-insert a nullptr here; a missing grad_ptr_idx at
            // this point would be a bug (we only reach this branch when ext_array_grads already contains arg_id,
            // which in turn requires array_ptrs to carry a non-null entry for the same grad key).
            ArgArrayPtrKey grad_ptr_idx{arg_id, TypeFactory::GRAD_PTR_POS_IN_NDARRAY};
            const void *host_grad_ptr = host_ctx_.array_ptrs.at(grad_ptr_idx);
            std::memcpy(device_grad_ptr, host_grad_ptr, ext_arr_size.at(arg_id));
            device_->unmap(grad_buffer);
          }
        }
        // Substitute in the device address.

        if ((host_ctx_.device_allocation_type[arg_id] == LaunchContextBuilder::DevAllocType::kNone ||
             host_ctx_.device_allocation_type[arg_id] == LaunchContextBuilder::DevAllocType::kNdarray) &&
            device_->get_caps().get(DeviceCapability::spirv_has_physical_storage_buffer)) {
          ArgArrayPtrKey grad_ptr_idx{arg_id, TypeFactory::GRAD_PTR_POS_IN_NDARRAY};
          uint64_t addr = device_->get_memory_physical_pointer(ext_arrays.at(arg_id));
          auto grad_it = ext_array_grads.find(arg_id);
          uint64_t grad_addr = 0;
          if (grad_it != ext_array_grads.end()) {
            grad_addr = device_->get_memory_physical_pointer(grad_it->second);
          } else {
            auto host_grad_it = host_ctx_.array_ptrs.find(grad_ptr_idx);
            if (host_grad_it != host_ctx_.array_ptrs.end()) {
              grad_addr = (uint64_t)host_grad_it->second;
            }
          }
          host_ctx_.set_ndarray_ptrs(arg_id, addr, grad_addr);
        }
      }
    }

    std::memcpy(device_base, host_ctx_.get_context().arg_buffer, ctx_attribs_->args_bytes());

    device_->unmap(*device_args_buffer_);
  }

  bool device_to_host(CommandList *cmdlist,
                      const std::unordered_map<int, DeviceAllocation> &ext_arrays,
                      const std::unordered_map<int, DeviceAllocation> &ext_array_grads,
                      const std::unordered_map<int, size_t> &ext_arr_size) {
    if (ctx_attribs_->empty()) {
      return false;
    }

    bool require_sync = ctx_attribs_->rets().size() > 0;
    std::vector<DevicePtr> readback_dev_ptrs;
    std::vector<void *> readback_host_ptrs;
    std::vector<size_t> readback_sizes;

    for (int i = 0; i < ctx_attribs_->args().size(); ++i) {
      const auto &kv = ctx_attribs_->args()[i];
      const auto &indices = kv.first;
      const auto &arg = kv.second;
      if (arg.is_array) {
        QD_ASSERT(indices.size() == 1);
        int arg_id = indices[0];
        if (host_ctx_.device_allocation_type[arg_id] == LaunchContextBuilder::DevAllocType::kNone &&
            ext_arr_size.at(arg_id)) {
          auto access_it = std::find_if(ctx_attribs_->arr_access.begin(), ctx_attribs_->arr_access.end(),
                                        [indices](const auto &pair) -> bool { return pair.first == indices; });
          QD_ASSERT(access_it != ctx_attribs_->arr_access.end());
          uint32_t access = uint32_t(access_it->second);
          if (access & uint32_t(irpass::ExternalPtrAccess::WRITE)) {
            // Only need to blit ext arrs (host array)
            readback_dev_ptrs.push_back(ext_arrays.at(arg_id).get_ptr(0));
            readback_host_ptrs.push_back(host_ctx_.array_ptrs[{arg_id, TypeFactory::DATA_PTR_POS_IN_NDARRAY}]);
            readback_sizes.push_back(ext_arr_size.at(arg_id));
            require_sync = true;
            // Grad readback is gated on the grad-slot WRITE bit from `grad_arr_access`, mirroring the host_to_device
            // path's READ gate. A forward-only kernel with `arr_access.WRITE=1` but no grad touch would otherwise blit
            // an uninitialised device grad buffer back over the user's host `.grad`, silently corrupting initialised
            // gradients.
            auto grad_access_it =
                std::find_if(ctx_attribs_->grad_arr_access.begin(), ctx_attribs_->grad_arr_access.end(),
                             [indices](const auto &pair) -> bool { return pair.first == indices; });
            uint32_t grad_access =
                (grad_access_it != ctx_attribs_->grad_arr_access.end()) ? uint32_t(grad_access_it->second) : 0;
            auto grad_it = ext_array_grads.find(arg_id);
            if (grad_it != ext_array_grads.end() && (grad_access & uint32_t(irpass::ExternalPtrAccess::WRITE))) {
              readback_dev_ptrs.push_back(grad_it->second.get_ptr(0));
              // `.at` (rather than operator[]) so a missing grad_ptr_idx throws immediately instead of
              // default-inserting a nullptr that the readback below would treat as a destination address.
              // Matches the host_to_device path above.
              ArgArrayPtrKey grad_ptr_idx{arg_id, TypeFactory::GRAD_PTR_POS_IN_NDARRAY};
              readback_host_ptrs.push_back(host_ctx_.array_ptrs.at(grad_ptr_idx));
              readback_sizes.push_back(ext_arr_size.at(arg_id));
              require_sync = true;
            }
          }
        }
      }
    }

    if (require_sync) {
      if (readback_sizes.size()) {
        // `readback_data` internally allocates a staging buffer, records a `buffer_copy` cmdlist, and submits it via
        // `submit_synced` (which on every backend drains the compute stream's pending cmdbufs). Both Metal's
        // `command_sync` and Vulkan's `vkQueueWaitIdle` drain everything queued, so the kernel cmdlist submitted just
        // above completes as part of the same wait the readback already pays. A separate `wait_idle()` here would
        // double the host-GPU round-trip per readback launch with no extra correctness; the `command_complete_sema`
        // dependency edge is what the readback's submit honors on Vulkan, and Metal ignores `wait_semaphores` but
        // drains in submission order so the kernel still completes before the staging buffer's `buffer_copy` runs.
        StreamSemaphore command_complete_sema = device_->get_compute_stream()->submit(cmdlist);
        QD_ASSERT(device_->readback_data(readback_dev_ptrs.data(), readback_host_ptrs.data(), readback_sizes.data(),
                                         int(readback_sizes.size()), {command_complete_sema}) == RhiResult::success);
      } else {
        device_->get_compute_stream()->submit_synced(cmdlist);
      }

      if (!ctx_attribs_->has_rets()) {
        return true;
      }
    } else {
      return false;
    }

    void *device_base{nullptr};
    QD_ASSERT(device_->map(*device_ret_buffer_, &device_base) == RhiResult::success);

    void *ctx_result_buffer = host_ctx_.get_context().result_buffer;
    std::memcpy(ctx_result_buffer, device_base, ctx_attribs_->rets_bytes());

    device_->unmap(*device_ret_buffer_);

    return true;
  }

  static std::unique_ptr<HostDeviceContextBlitter> maybe_make(const KernelContextAttributes *ctx_attribs,
                                                              LaunchContextBuilder &host_ctx,
                                                              Device *device,
                                                              DeviceAllocation *device_args_buffer,
                                                              DeviceAllocation *device_ret_buffer) {
    if (ctx_attribs->empty()) {
      return nullptr;
    }
    return std::make_unique<HostDeviceContextBlitter>(ctx_attribs, host_ctx, device, device_args_buffer,
                                                      device_ret_buffer);
  }

 private:
  const KernelContextAttributes *const ctx_attribs_;
  LaunchContextBuilder &host_ctx_;
  DeviceAllocation *const device_args_buffer_;
  DeviceAllocation *const device_ret_buffer_;
  Device *const device_;
};

}  // namespace

constexpr size_t kGtmpBufferSize = 1024 * 1024;
constexpr size_t kListGenBufferSize = 32 << 20;

// Info for launching a compiled Quadrants kernel, which consists of a series of
// Unified Device API pipelines.

CompiledQuadrantsKernel::CompiledQuadrantsKernel(const Params &qd_params)
    : qd_kernel_attribs_(*qd_params.qd_kernel_attribs), device_(qd_params.device) {
  input_buffers_[BufferType::GlobalTmps] = qd_params.global_tmps_buffer;
  input_buffers_[BufferType::ListGen] = qd_params.listgen_buffer;

  // Compiled_structs can be empty if loading a kernel from an AOT module as
  // the SNode are not re-compiled/structured. In this case, we assume a
  // single root buffer size configured from the AOT module.
  for (int root = 0; root < qd_params.num_snode_trees; ++root) {
    BufferInfo buffer = {BufferType::Root, root};
    input_buffers_[buffer] = qd_params.root_buffers[root];
  }

  const auto arg_sz = qd_kernel_attribs_.ctx_attribs.args_bytes();
  const auto ret_sz = qd_kernel_attribs_.ctx_attribs.rets_bytes();

  args_buffer_size_ = arg_sz;
  ret_buffer_size_ = ret_sz;

  const auto &task_attribs = qd_kernel_attribs_.tasks_attribs;
  const auto &spirv_bins = qd_params.spirv_bins;
  QD_ASSERT(task_attribs.size() == spirv_bins.size());

  for (int i = 0; i < task_attribs.size(); ++i) {
    PipelineSourceDesc source_desc{PipelineSourceType::spirv_binary, (void *)spirv_bins[i].data(),
                                   spirv_bins[i].size() * sizeof(uint32_t)};
    auto [vp, res] =
        qd_params.device->create_pipeline_unique(source_desc, task_attribs[i].name, qd_params.backend_cache);
    QD_ERROR_IF(res != RhiResult::success,
                "Failed to create pipeline for kernel task '{}' (RhiResult={}). The SPIR-V shader was rejected by the "
                "backend driver; see the preceding RHI log for the underlying diagnostic. On Metal, a common cause is "
                "exceeding Apple's MSL per-thread Function-scope footprint in reverse-mode AD kernels that use the "
                "adstack pipeline.",
                task_attribs[i].name, int(res));
    pipelines_.push_back(std::move(vp));
  }
}

const QuadrantsKernelAttributes &CompiledQuadrantsKernel::qd_kernel_attribs() const {
  return qd_kernel_attribs_;
}

size_t CompiledQuadrantsKernel::num_pipelines() const {
  return pipelines_.size();
}

size_t CompiledQuadrantsKernel::get_args_buffer_size() const {
  return args_buffer_size_;
}

size_t CompiledQuadrantsKernel::get_ret_buffer_size() const {
  return ret_buffer_size_;
}

Pipeline *CompiledQuadrantsKernel::get_pipeline(int i) {
  return pipelines_[i].get();
}

GfxRuntime::GfxRuntime(const Params &params)
    : device_(params.device), profiler_(params.profiler), program_impl_(params.program_impl) {
  current_cmdlist_pending_since_ = high_res_clock::now();
  init_nonroot_buffers();

  // Read pipeline cache from disk if available.
  std::filesystem::path cache_path(get_repo_dir());
  cache_path /= "rhi_cache.bin";
  std::vector<char> cache_data;
  if (std::filesystem::exists(cache_path)) {
    QD_TRACE("Loading pipeline cache from {}", cache_path.generic_string());
    std::ifstream cache_file(cache_path, std::ios::binary);
    cache_data.assign(std::istreambuf_iterator<char>(cache_file), std::istreambuf_iterator<char>());
  } else {
    QD_TRACE("Pipeline cache not found at {}", cache_path.generic_string());
  }
  auto [cache, res] = device_->create_pipeline_cache_unique(cache_data.size(), cache_data.data());
  if (res == RhiResult::success) {
    backend_cache_ = std::move(cache);
  }
}

GfxRuntime::~GfxRuntime() {
  if (replay_launch_debug_enabled()) {
    std::fprintf(stderr,
                 "[QD_LAUNCH_REPLAY final] hits=%llu misses=%llu ineligible=%llu kneone=%llu entries=%zu "
                 "parked=%zuKB adstack: hits=%llu mdmiss=%llu bufdrift=%llu\n",
                 (unsigned long long)replay_fast_hits_, (unsigned long long)replay_fast_misses_,
                 (unsigned long long)replay_ineligible_, (unsigned long long)replay_cap_knone_,
                 replay_launch_cache_.size(), replay_launch_parked_bytes_ / 1024,
                 (unsigned long long)replay_adstack_hits_, (unsigned long long)replay_adstack_md_miss_,
                 (unsigned long long)replay_adstack_buf_drift_);
    std::fflush(stderr);
  }
  // Set `finalizing_` before synchronize() so the adstack-overflow QD_ERROR_IF there short-circuits: a throw
  // from this implicitly-noexcept destructor would call std::terminate(). See the field's declaration comment.
  finalizing_ = true;
  synchronize();

  // Write pipeline cache back to disk.
  if (backend_cache_) {
    uint8_t *cache_data = (uint8_t *)backend_cache_->data();
    size_t cache_size = backend_cache_->size();
    if (cache_data) {
      std::filesystem::path cache_path = std::filesystem::path(get_repo_dir()) / "rhi_cache.bin";
      std::ofstream cache_file(cache_path, std::ios::binary | std::ios::trunc);
      std::ostreambuf_iterator<char> output_iterator(cache_file);
      std::copy(cache_data, cache_data + cache_size, output_iterator);
    }
    backend_cache_.reset();
  }

  {
    decltype(qd_kernels_) tmp;
    tmp.swap(qd_kernels_);
  }
  global_tmps_buffer_.reset();
  listgen_buffer_.reset();
}

GfxRuntime::KernelHandle GfxRuntime::register_quadrants_kernel(GfxRuntime::RegisterParams reg_params) {
  CompiledQuadrantsKernel::Params params;
  params.qd_kernel_attribs = &(reg_params.kernel_attribs);
  params.num_snode_trees = reg_params.num_snode_trees;
  params.device = device_;
  params.root_buffers = {};
  for (int root = 0; root < root_buffers_.size(); ++root) {
    params.root_buffers.push_back(root_buffers_[root].get());
  }
  params.global_tmps_buffer = global_tmps_buffer_.get();
  params.listgen_buffer = listgen_buffer_.get();
  params.backend_cache = backend_cache_.get();

  for (int i = 0; i < reg_params.task_spirv_source_codes.size(); ++i) {
    const auto &spirv_src = reg_params.task_spirv_source_codes[i];

    // If we can reach here, we have succeeded. Otherwise
    // std::optional::value() would have killed us.
    params.spirv_bins.push_back(std::move(spirv_src));
  }
  KernelHandle res;
  res.set_launch_id(qd_kernels_.size());
  qd_kernels_.push_back(std::make_unique<CompiledQuadrantsKernel>(params));
  return res;
}

// [QD_LAUNCH_PROFILE] Per-launch phase timing for the QD_PLAN batch replay path.
// Enabled with QD_LAUNCH_PROFILE=1; aggregates per-phase microseconds and prints
// every 500 launches. Zero cost when disabled.
namespace {
struct LaunchPhaseAcc {
  double alloc{0}, blit_make{0}, argscan{0}, h2d{0}, adstack{0}, dispatch{0}, total{0};
  // [P3③] fast-path phases: lookup+validate, bookkeeping (bump_writes + in-use), dispatch encode
  double fast_lookup{0}, fast_book{0}, fast_dispatch{0};
  uint64_t fast_count{0};
  uint64_t count{0};
  bool enabled{std::getenv("QD_LAUNCH_PROFILE") != nullptr};
  static LaunchPhaseAcc &get() {
    static LaunchPhaseAcc inst;
    return inst;
  }
};
}  // namespace

void GfxRuntime::launch_kernel(KernelHandle handle, LaunchContextBuilder &host_ctx, int task_begin, int task_end) {
  auto &__lp = LaunchPhaseAcc::get();
  const bool __lp_on = __lp.enabled;
  auto __lp_now = [__lp_on] {
    return __lp_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  };
  auto __lp_t0 = __lp_now();
  // [P3④ QD_LAUNCH_TRACE] Per-launch one-line trace (A0/A1 ledger + acceptance
  // before/after accounting): channel (fast/full), adstack classification, elapsed µs.
  static const bool __lt_on = std::getenv("QD_LAUNCH_TRACE") != nullptr;
  const auto __lt_t0 = __lt_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  auto __lt_us = [&__lt_t0] {
    return __lt_on ? std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - __lt_t0).count()
                   : 0.0;
  };
  auto *qd_kernel = qd_kernels_[handle.get_launch_id()].get();
  // S1a diagnostics: monotonically increasing per-process launch ordinal, printed under
  // QD_DEBUG_ADSTACK so the overflow-flag poll trace can bracket which launch window a
  // foreign write (or a real overflow) landed in.
  static std::atomic<uint64_t> s1a_launch_seq{0};
  static const bool s1a_trace = std::getenv("QD_DEBUG_ADSTACK") != nullptr;
  const uint64_t s1a_seq = s1a_launch_seq.fetch_add(1) + 1;
  if (s1a_trace) {
    std::fprintf(stderr, "[launch_seq %llu] tasks=%d..%d\n", (unsigned long long)s1a_seq, task_begin,
                 task_end);
    std::fflush(stderr);
  }

#if defined(__APPLE__)
  // A72: this cap guards the Vulkan-style query-pool sampler path. Backends with
  // no query pools (metal: attribution is the per-buffer GPUStartTime/GPUEndTime
  // span, flushed per task below) report sampler count 0 and skip the cap, so
  // kernels with many tasks keep profiling instead of being aborted.
  if (profiler_ && device_->profiler_get_sampler_count() > 0) {
    const int apple_max_query_pool_count = 32;
    int task_count = qd_kernel->qd_kernel_attribs().tasks_attribs.size();
    if (task_count > apple_max_query_pool_count) {
      QD_WARN(
          "Cannot concurrently profile more than 32 tasks in a single "
          "Quadrants "
          "kernel. Profiling aborted.");
      profiler_ = nullptr;
    } else if (device_->profiler_get_sampler_count() + task_count > apple_max_query_pool_count) {
      flush();
      device_->profiler_sync();
    }
  }
#endif

  // [P3③ QD_LAUNCH_REPLAY_FAST] Verified-replay fast path: same LaunchContextBuilder
  // re-presented unchanged (plan/plan-AD prebound replay closures). On cache hit with
  // byte+map identity validation, reuse the parked encoded-args buffer and cached
  // per-task dispatch metadata; see runtime.h for the full safety contract.
  bool replay_fast_armed = false;
  // [P3④] Per-task adstack metadata buffers created by this launch's bind loop while
  // armed: held out of ctx_buffers_ so a successful replay capture can park them
  // (contents byte-validated on every later replay); a failed capture retires them
  // below, identical to the pre-P3④ path.
  std::vector<DeviceAllocationUnique> replay_pending_metadata_bufs;
  const bool replay_batch_channel =
      program_impl_ != nullptr && program_impl_->program != nullptr && program_impl_->program->batch_replay_depth() > 0;
  if (task_begin == 0 && task_end < 0 && profiler_ == nullptr && !host_ctx.has_graph_do_while() &&
      replay_batch_channel && replay_launch_fast_enabled()) {
    // [P3④] Bump the adstack write-set generations BEFORE validating the entry: the
    // full path's publish runs bump-then-check, so a kernel whose own size-exprs read
    // an array it writes must invalidate exactly like the full path would (validating
    // pre-bump would hand a fast hit to a launch the full path would have re-sized).
    // On a miss the full path below bumps again; generation counters are compared for
    // equality only, so the double bump is harmless.
    if (program_impl_ != nullptr) {
      bump_writes_for_kernel_spirv(program_impl_->program, &host_ctx, qd_kernel->qd_kernel_attribs().tasks_attribs,
                                   qd_kernel->qd_kernel_attribs().ctx_attribs.arr_access);
    }
    auto it = replay_launch_cache_.find(&host_ctx);
    if (it != replay_launch_cache_.end()) {
      auto &__facc = LaunchPhaseAcc::get();
      const bool __facc_on = __facc.enabled;
      auto __f_now = [__facc_on] {
        return __facc_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      };
      auto __f_t0 = __f_now();
      if (replay_launch_validate(it->second, handle.get_launch_id(), host_ctx)) {
        auto __f_t1 = __f_now();
        if (__facc_on) __facc.fast_lookup += std::chrono::duration<double, std::micro>(__f_t1 - __f_t0).count();
        replay_launch_dispatch(it->second, handle.get_launch_id(), host_ctx, qd_kernel);
        if (__facc_on) {
          auto __f_t2 = __f_now();
          __facc.fast_count++;
          __facc.total += std::chrono::duration<double, std::micro>(__f_t2 - __f_t0).count();
          if (__facc.fast_count % 500 == 0) {
            std::fprintf(stderr,
                         "[QD_LAUNCH_PROFILE_FAST] n=%llu avg/hit(us): total=%.1f lookup+validate=%.1f book=%.1f "
                         "encode=%.1f\n",
                         (unsigned long long)__facc.fast_count, __facc.total / __facc.fast_count,
                         __facc.fast_lookup / __facc.fast_count, __facc.fast_book / __facc.fast_count,
                         __facc.fast_dispatch / __facc.fast_count);
          }
        }
        replay_fast_hits_++;
        if (__lt_on) {
          std::fprintf(stderr, "[QD_LAUNCH_TRACE] ch=fast id=%d k=%s ads=%d us=%.1f\n", handle.get_launch_id(),
                       qd_kernel->qd_kernel_attribs().name.c_str(), (int)it->second.ad_stack.publish_mode, __lt_us());
          std::fflush(stderr);
        }
        if (replay_launch_debug_enabled() && replay_fast_hits_ % 2000 == 0) {
          std::fprintf(stderr,
                       "[QD_LAUNCH_REPLAY] hits=%llu misses=%llu ineligible=%llu entries=%zu parked=%zuKB\n",
                       (unsigned long long)replay_fast_hits_, (unsigned long long)replay_fast_misses_,
                       (unsigned long long)replay_ineligible_, replay_launch_cache_.size(),
                       replay_launch_parked_bytes_ / 1024);
          std::fflush(stderr);
        }
        return;
      }
      replay_launch_drop(&host_ctx);
      replay_fast_misses_++;
    }
    replay_fast_armed = true;  // full path below; capture an entry at retirement
  }

  std::unique_ptr<DeviceAllocationGuard> args_buffer{nullptr}, ret_buffer{nullptr};

  // [island-ctx-resident] QD_ARGS_FORENSIC=1: see GfxRuntime::args_forensic_verify.
  static const bool args_forensic_on = [] {
    const char *v = std::getenv("QD_ARGS_FORENSIC");
    return v != nullptr && std::string(v) == "1";
  }();
  const uint64_t args_forensic_marker = args_forensic_on ? ++args_forensic_seq_ : 0;

  // [R3b] Fetch args/ret buffers from the pool (first-fit >= size) before falling back
  // to a fresh allocation. Pooled buffers are GPU-idle by construction (they only enter
  // the pool at drain points), so the per-launch record-time host memcpy cannot race a
  // previous consumer.
  //
  // [island-ctx-resident] QD_ARGS_VA_RESERVE (default 0 = bit-identical old path; 1 =
  // study arm, NEGATIVE RESULT): placing fresh args/ret buffers in the QD_METAL_VA_RESERVE
  // heap made the island probe WORSE (deterministic whole-trial failures; Q0 forensics
  // 111->548 stale-args replay hits) -- the replay writer resolves through recycled
  // alloc_id SLOTS, not through stale VA values, so VA isolation does not keep it off
  // heap-placed args buffers while heap space reuse makes collisions likelier. The
  // operative fix for the §九十六 residual is QD_METAL_RETAINED_PARK_CTX (park-until-
  // drain under flush=1, see metal_retained_park_ctx). The env stays for bisect/study.
  static const bool args_va_reserve = [] {
    const char *v = std::getenv("QD_ARGS_VA_RESERVE");
    return v != nullptr && std::string(v) == "1";  // default off (negative result)
  }();
  auto fetch_args_buf = [this](size_t size, AllocUsage usage) -> DeviceAllocationUnique {
    static const bool args_va_reserve_local = [] {
      const char *v = std::getenv("QD_ARGS_VA_RESERVE");
      return v != nullptr && std::string(v) == "1";  // default off (negative result)
    }();
    for (auto it = args_buf_cache_.begin(); it != args_buf_cache_.end(); ++it) {
      if (it->size >= size) {
        DeviceAllocationUnique out = std::move(it->buf);
        args_buf_cache_bytes_ -= it->size;
        args_buf_cache_.erase(it);
        return out;
      }
    }
    Device::AllocParams params{};
    params.size = size;
    params.host_write = true;
    params.host_read = false;
    params.export_sharing = false;
    params.usage = usage;
    params.resident_class = args_va_reserve_local;
    auto [fresh, res] = device_->allocate_memory_unique(params);
    QD_ASSERT_INFO(res == RhiResult::success, "Failed to allocate args buffer");
    // C++17: structured bindings cannot be moved -- transfer ownership via the raw pointer.
    DeviceAllocationUnique out{fresh.get()};
    (void)fresh.release();
    return out;
  };

  if (qd_kernel->get_args_buffer_size()) {
    args_buffer = fetch_args_buf(qd_kernel->get_args_buffer_size(), AllocUsage::Uniform | AllocUsage::Storage);
    args_forensic_verify(args_buffer.get(), qd_kernel->get_args_buffer_size(), args_forensic_marker, "pool_fetch");
  }

  if (qd_kernel->get_ret_buffer_size()) {
    ret_buffer = fetch_args_buf(qd_kernel->get_ret_buffer_size(), AllocUsage::Storage);
    if (args_forensic_on && ret_buffer) {
      // Ret buffers are legitimately written by their kernel (ret outputs), so the
      // args-integrity watch must stop tracking a buffer that changes role.
      args_forensic_.erase(device_->get_memory_physical_pointer(*ret_buffer));
    }
  }
  auto __lp_t_alloc = __lp_now();
  if (__lp_on) { __lp.alloc += std::chrono::duration<double, std::micro>(__lp_t_alloc - __lp_t0).count(); }

  // Create context blitter
  auto ctx_blitter = HostDeviceContextBlitter::maybe_make(&qd_kernel->qd_kernel_attribs().ctx_attribs, host_ctx,
                                                          device_, args_buffer.get(), ret_buffer.get());
  auto __lp_t_bm = __lp_now();
  if (__lp_on) { __lp.blit_make += std::chrono::duration<double, std::micro>(__lp_t_bm - __lp_t_alloc).count(); }

  // `any_arrays` contain both external arrays and NDArrays
  std::unordered_map<int, DeviceAllocation> any_arrays;
  // Side-allocated device buffers that mirror host gradient tensors, keyed by ndarray arg_id. Populated only for
  // ext arrays whose corresponding torch tensor has requires_grad=True.
  std::unordered_map<int, DeviceAllocation> ext_array_grads;
  // `ext_array_size` only holds the size of external arrays (host arrays)
  // As buffer size information is only needed when it needs to be allocated
  // and transferred by the host
  std::unordered_map<int, size_t> ext_array_size;

  // Prepare context buffers & arrays
  if (ctx_blitter) {
    QD_ASSERT(qd_kernel->get_args_buffer_size() || qd_kernel->get_ret_buffer_size());

    const auto &args = qd_kernel->qd_kernel_attribs().ctx_attribs.args();
    for (auto &kv : args) {
      const auto &indices = kv.first;
      const auto &arg = kv.second;
      if (arg.is_array) {
        QD_ASSERT(indices.size() == 1);
        int arg_id = indices[0];
        if (host_ctx.device_allocation_type[arg_id] != LaunchContextBuilder::DevAllocType::kNone) {
          DeviceAllocation devalloc = kDeviceNullAllocation;
          // NDArray
          const ArgArrayPtrKey key{arg_id, TypeFactory::DATA_PTR_POS_IN_NDARRAY};
          if (host_ctx.array_ptrs.count(key)) {
            devalloc = *(DeviceAllocation *)(host_ctx.array_ptrs[key]);
          }

          // A1 移交①(perf/flush-island): 'H' 路由对账事件。a=alloc_id(槽位地址),
          // b=holder(宿主侧 DeviceAllocation 本体地址 = C++ Ndarray::ndarray_alloc_),
          // slot=arg_id, aux1=探针 (gen<<1)|live, aux2=0=primal/1=grad 通道。
          // 与 'C'(Ndarray 创建, 含创建代数)对账即可判定"本 launch 路由的 alloc_id
          // 在路由时刻是否已死/已被复用", 并经 holder 反查创建点 traceback → 持有者
          // 精确宿主结构(§五十二 挂账①)。QD_PTR_LOG=1 门, 钩子未注册 = no-op。
          static const bool h_route_log = [] {
            const char *v = std::getenv("QD_PTR_LOG");
            return v != nullptr && std::string(v) == "1";
          }();
          if (h_route_log && devalloc.device != nullptr && host_ctx.array_ptrs.count(key)) {
            unsigned long long probe = quadrants::lang::qd_alloc_probe(devalloc.alloc_id);
            quadrants::lang::qd_alloc_log_emit('H', devalloc.alloc_id,
                                               (unsigned long long)(uintptr_t)host_ctx.array_ptrs[key],
                                               (void *)(uintptr_t)arg_id, probe, 0);
          }

          if (host_ctx.device_allocation_type[arg_id] == LaunchContextBuilder::DevAllocType::kNdarray) {
            any_arrays[arg_id] = devalloc;
            ndarrays_in_use_.insert(devalloc.alloc_id);
            // Reverse-mode AD kernels bind the gradient ndarray through a separate StorageBuffer slot on
            // backends without physical_storage_buffer, so publish the grad device allocation alongside the
            // data one. Use `find` + non-null check rather than `count` + operator[]: earlier code paths on
            // the same LaunchContextBuilder may have read `(uint64)array_ptrs[grad_key]` via operator[],
            // which default-inserts a nullptr-valued entry if the key was missing. A subsequent `count` would
            // then return 1 and the downstream `*(DeviceAllocation *)` deref would segfault. Observed on
            // graph_do_while kernels whose LaunchContextBuilder is reused across iterations.
            const ArgArrayPtrKey grad_key{arg_id, TypeFactory::GRAD_PTR_POS_IN_NDARRAY};
            auto grad_it = host_ctx.array_ptrs.find(grad_key);
            if (grad_it != host_ctx.array_ptrs.end() && grad_it->second != nullptr) {
              DeviceAllocation grad_devalloc = *(DeviceAllocation *)(grad_it->second);
              if (h_route_log) {
                unsigned long long gprobe = quadrants::lang::qd_alloc_probe(grad_devalloc.alloc_id);
                quadrants::lang::qd_alloc_log_emit('H', grad_devalloc.alloc_id,
                                                   (unsigned long long)(uintptr_t)grad_it->second,
                                                   (void *)(uintptr_t)arg_id, gprobe, 1);
              }
              ext_array_grads[arg_id] = grad_devalloc;
              ndarrays_in_use_.insert(grad_devalloc.alloc_id);
            }
          } else {
            QD_NOT_IMPLEMENTED;
          }
        } else {
          ext_array_size[arg_id] = host_ctx.array_runtime_sizes[arg_id];
          // Alloc ext arr
          size_t alloc_size = std::max(size_t(32), ext_array_size.at(arg_id));
          // Every mirror is allocated host-visible (host_write=true), ALWAYS -- including
          // for args whose detected access is NONE (passed but unused by this kernel).
          // The blit/d2h gates in HostDeviceContextBlitter still key on the per-arg
          // access bits, so a dead arg never maps its own mirror; but at drain the
          // mirror lands in `ext_mirror_cache_`, which is keyed BY SIZE ONLY (the
          // [R3a] "one homogeneous buffer flavor" invariant). A non-host-visible
          // (Metal: Private) mirror that entered the pool made every later first-fit
          // fetch of it fail: `map()` on a Private buffer returns invalid_usage
          // forever, the buffer goes back to the pool, and the next fetch re-picks it
          // -- a STICKY, deterministic "Failed to map ext arr data buffer for
          // host_to_device blit" that no retry recovers (the cavity 4-group incident,
          // 2026-10-11: 4x287 MiB group kins carry kernels with unused large args;
          // their Private mirrors poisoned the pool and the mppi_coll rollout blits
          // died in clusters from ~10 launches into every fresh process).
          bool host_write = true;
          // [R3a] Reuse a pooled mirror when one fits (first-fit >=). Every mirror is the same flavor
          // (host-visible by construction above), so size is the only key.
          DeviceAllocationUnique allocated;
          for (auto it = ext_mirror_cache_.begin(); it != ext_mirror_cache_.end(); ++it) {
            if (it->size >= alloc_size) {
              allocated = std::move(it->buf);
              ext_mirror_cache_bytes_ -= it->size;
              ext_mirror_cache_.erase(it);
              break;
            }
          }
          if (!allocated) {
            auto [fresh, res] = device_->allocate_memory_unique(
                {alloc_size, host_write, false, /*export_sharing=*/false, AllocUsage::Storage});
            QD_ASSERT_INFO(res == RhiResult::success, "Failed to allocate ext arr buffer");
            allocated = std::move(fresh);
          }
          any_arrays[arg_id] = *allocated;
          ext_mirror_pending_ids_.emplace(allocated->alloc_id, alloc_size);
          ctx_buffers_.push_back(std::move(allocated));
          // Allocate a parallel device buffer for the gradient slot whenever the caller supplied a grad tensor.
          // Reverse-mode AD reads and writes into it, so we need both host_write and host_read to round-trip
          // host torch grads. `find` + non-null (instead of `count`) for the reason documented on the kNdarray
          // path above.
          const ArgArrayPtrKey grad_key{arg_id, TypeFactory::GRAD_PTR_POS_IN_NDARRAY};
          auto grad_it = host_ctx.array_ptrs.find(grad_key);
          if (grad_it != host_ctx.array_ptrs.end() && grad_it->second != nullptr) {
            auto [grad_alloc, grad_res] = device_->allocate_memory_unique(
                {alloc_size, /*host_write=*/true, /*host_read=*/true, /*export_sharing=*/false, AllocUsage::Storage});
            QD_ASSERT_INFO(grad_res == RhiResult::success, "Failed to allocate ext arr grad buffer");
            ext_array_grads[arg_id] = *grad_alloc.get();
            ctx_buffers_.push_back(std::move(grad_alloc));
          }
        }
      }
    }

    ctx_blitter->host_to_device(any_arrays, ext_array_grads, ext_array_size);
  }
  auto __lp_t_arg = __lp_now();
  if (__lp_on) { __lp.argscan += std::chrono::duration<double, std::micro>(__lp_t_arg - __lp_t_bm).count(); }

  // Record commands
  const auto &task_attribs = qd_kernel->qd_kernel_attribs().tasks_attribs;

  // Half-open task range to actually dispatch. `task_end == -1` means "all tasks" (the normal whole-kernel launch);
  // the graph_do_while host driver passes a single-task range to replay one loop-body task at a time.
  const int dispatch_task_begin = task_begin;
  const int dispatch_task_end = (task_end < 0) ? int(task_attribs.size()) : task_end;
  QD_ASSERT(dispatch_task_begin >= 0 && dispatch_task_end <= int(task_attribs.size()) &&
            dispatch_task_begin <= dispatch_task_end);

  // Adstack-cache invalidation bump - see `bump_writes_for_kernel_spirv` in `program/adstack_size_expr_eval.{h,cpp}`.
  if (program_impl_ != nullptr) {
    bump_writes_for_kernel_spirv(program_impl_->program, &host_ctx, task_attribs,
                                 qd_kernel->qd_kernel_attribs().ctx_attribs.arr_access);
  }

  // Max-reducer dispatch. Must precede `publish_adstack_metadata_spirv` so the per-spec substitution lands before the
  // sizer's tree walk. Gated on whether any task in this kernel has captured specs so forward-only and reverse-mode-
  // without-recognized-MaxOverRange kernels skip the call entirely and pay zero per-launch overhead. Mirrors the
  // `any_lazy_task` gate below on `dispatch_adstack_bound_reducers`; implementation lives in
  // `runtime/gfx/adstack_max_reducer_launch.cpp`.
  const bool any_max_reducer_task =
      std::any_of(task_attribs.begin(), task_attribs.end(),
                  [](const spirv::TaskAttributes &t) { return !t.ad_stack.max_reducer_specs.empty(); });
  quadrants::lang::MaxReducerResultMap max_reducer_results;
  // [P3⑤] Per-launch max-reducer ledger fields (zeroed here so launches without
  // max-reducer tasks do not inherit the previous launch's counts in the trace).
  last_max_reducer_cache_hits_ = 0;
  last_max_reducer_gpu_dispatches_ = 0;
  if (any_max_reducer_task) {
    max_reducer_results = dispatch_max_reducers(host_ctx, args_buffer.get(), any_arrays, task_attribs,
                                                qd_kernel->qd_kernel_attribs().name);
  }

  // Device-side adstack SizeExpr evaluation: every task with adstack allocas has its per-alloca `max_size` /
  // `offset` metadata resolved by a dedicated compute shader (see `quadrants/runtime/gfx/adstack_sizer_launch.cpp`
  // for the full mechanism). The helper internally early-returns (after seeding the per-task vector with
  // compile-time strides) when no task has adstack allocas, so forward-only kernels pay only the cheap pre-populate
  // pass; the actual sizer dispatch + `wait_idle()` only fires for reverse-mode kernels.
  std::vector<PerTaskAdStackRuntime> per_task_ad_stack = publish_adstack_metadata_spirv(
      host_ctx, args_buffer.get(), any_arrays, task_attribs, qd_kernel->qd_kernel_attribs().name, max_reducer_results);

  // Static-IR-bound sparse-adstack-heap reducer dispatch. Gated on whether any task in this kernel has a captured
  // `bound_expr` - the codegen routes such tasks through the lazy LCA-block atomic-rmw row claim that reads
  // `AdStackBoundRowCapacity[task_id]`; without any such task the reducer would unconditionally `flush() +
  // wait_idle()` an empty stream just to early-return. Forward-only and reverse-mode-without-bound-expr kernels
  // therefore pay zero overhead here. Tasks with a captured `bound_expr` get a generic reducer compute shader
  // dispatch that counts gate-passing threads; the count sizes the float adstack heap allocation exactly in the
  // bind path below, instead of the dispatched-threads worst case.
  const bool any_lazy_task = std::any_of(task_attribs.begin(), task_attribs.end(), [](const spirv::TaskAttributes &t) {
    return t.ad_stack.bound_expr.has_value();
  });
  auto __lp_t_ad = __lp_now();
  if (__lp_on) { __lp.adstack += std::chrono::duration<double, std::micro>(__lp_t_ad - __lp_t_arg).count(); }
  std::unordered_map<int, uint32_t> per_task_bound_count;
  if (any_lazy_task) {
    per_task_bound_count = dispatch_adstack_bound_reducers(host_ctx, args_buffer.get(), task_attribs);
  }

  // GPU-side per-checkpoint gating setup (Vulkan / Metal). Replaces an earlier per-task host-branch gating loop with
  // the design `reentrant.md` §6.2 specifies for non-CUDA-12.4 GPU backends: a small "gate" compute shader runs in the
  // same cmdlist before each checkpoint's body kernels and writes either `(active_gx, 1, 1)` or `(0, 0, 0)` into a
  // per-kernel dim3 slot; body kernels then dispatch via `CommandList::dispatch_indirect` so a skipped checkpoint
  // dispatches zero workgroups (no GPU work). After the body, an indirect-gated yield-check shader atomic-CASes the
  // cp_id into a shared `yield_signal` slot if the user's `yield_on=` ndarray flag is non-zero.
  //
  // The host reads `yield_signal` once at the end of the launch (single 8-byte D2H) and surfaces the first-yielder
  // cp_id through `last_yield_cp_id_on_last_call()`. No per-task host calls, no per- task D2H stalls. See
  // `runtime/gfx/checkpoint_launch.cpp` for the orchestration logic.
  //
  // group_x for each task is hoisted out of the per-task dispatch loop because the gate's params buffer needs to bake
  // the active dim for every body kernel up-front (first launch only). The value is a function of the kernel's
  // compile-time `advisory_total_num_threads` and the per-launch ndarray shape lookups; identical to the calculation
  // inlined in the dispatch loop. Stored as a dense `int[n_tasks]` (the full task list, not the dispatch sub-range) so
  // the gate params stay complete even when the nested graph_do_while driver dispatches one task at a time.
  std::vector<int> per_task_group_x(task_attribs.size(), 0);
  for (int i = 0; i < (int)task_attribs.size(); ++i) {
    const auto &attribs = task_attribs[i];
    // Cap `advisory_total_num_threads` to the ACTUAL iteration count when the codegen was able to extract the range end
    // as a product of ndarray-shape lookups (see `RangeForAttributes::end_shape_product`). Without this cap, a grad
    // kernel whose range is runtime-determined (`const_end = false`) inherits `kMaxNumThreadsGridStrideLoop = 131072`
    // from the codegen fallback, and the adstack-heap sizing below multiplies that by the per-thread stride to request
    // (e.g.) 48 GB for a 1-iteration B=1 workload - exceeding Metal's `maxBufferLength` and producing a hard RHI error.
    // The in-shader grid-stride loop handles any dispatched thread count >= 1 correctly; a tight cap just means each
    // dispatched thread processes fewer strides of idle work.
    int effective_advisory_threads = attribs.advisory_total_num_threads;
    if (attribs.range_for_attribs && !attribs.range_for_attribs->end_shape_product.empty()) {
      const auto &range = *attribs.range_for_attribs;
      // `const_begin` is asserted true at codegen whenever `end_stmt` is populated (see the
      // `QD_ASSERT(stmt->const_begin)` in the `if (stmt->end_stmt)` branch of `spirv_codegen.cpp`), so `range.begin` is
      // the literal begin value, not a gtmp offset.
      int64_t iter_end = 1;
      for (const auto &ref : range.end_shape_product) {
        std::vector<int> indices = ref.arg_id;
        indices.push_back(TypeFactory::SHAPE_POS_IN_NDARRAY);
        indices.push_back(ref.axis);
        iter_end *= int64_t(host_ctx.get_struct_arg<int32_t>(indices));
      }
      int64_t iter_count = std::max<int64_t>(0, iter_end - int64_t(range.begin));
      effective_advisory_threads =
          int(std::min<int64_t>(int64_t(effective_advisory_threads), std::max<int64_t>(1, iter_count)));
    }
    // M-line companion cap: range ends expressed as a product of scalar integer
    // kernel arguments (`RangeForAttributes::end_scalar_arg_product`, the
    // `range(__n0 * __n1)` launcher-arg pattern). Same rationale as the shape
    // cap above - a 21-iteration reverse-mode grad task otherwise inherits the
    // 131072 advisory fallback and the adstack-heap sizing below requests
    // rows(65536) x stride (14.36 GB for humanoid nw=1 at S=256, past Metal's
    // maxBufferLength). The values are read straight from the launch args
    // buffer (scalar args are host-visible in LaunchContextBuilder for SPIR-V
    // launches). `QD_ADSTACK_ARG_CAP=0` rolls back to the worst-case advisory
    // thread count (regression gate for this cap).
    if (attribs.range_for_attribs && !attribs.range_for_attribs->end_scalar_arg_product.empty()) {
      static const bool arg_cap_enabled = [] {
        const char *env = std::getenv("QD_ADSTACK_ARG_CAP");
        return !(env != nullptr && std::string(env) == "0");
      }();
      if (arg_cap_enabled) {
        const auto &range = *attribs.range_for_attribs;
        int64_t iter_end = 1;
        for (const auto &ref : range.end_scalar_arg_product) {
          if (ref.width == 8) {
            iter_end *= ref.is_signed ? int64_t(host_ctx.get_arg<int64_t>(ref.arg_id))
                                      : int64_t(host_ctx.get_arg<uint64_t>(ref.arg_id));
          } else {
            iter_end *= ref.is_signed ? int64_t(host_ctx.get_arg<int32_t>(ref.arg_id))
                                      : int64_t(host_ctx.get_arg<uint32_t>(ref.arg_id));
          }
        }
        int64_t iter_count = std::max<int64_t>(0, iter_end - int64_t(range.begin));
        effective_advisory_threads =
            int(std::min<int64_t>(int64_t(effective_advisory_threads), std::max<int64_t>(1, iter_count)));
      }
    }
    // Adstack-bearing tasks additionally cap at `kAdStackMaxConcurrentThreads`, matching the LLVM CUDA / AMDGPU
    // launchers' `kAdStackMaxConcurrentThreads = 65536` advisory cap. The per-thread int / float adstack heap rows
    // scale linearly with the dispatched thread count, so an uncapped 600k-thread MPM grid kernel would request
    // ~2.5 GB just for the int heap (`linear_thread_idx * stride_int_bytes`) on every reverse-mode launch - the same
    // kernel sizes to ~70 MB on LLVM thanks to that cap. SPIR-V's in-shader grid-stride loop handles the smaller
    // dispatch correctly: each launched invocation walks `i += grid_dim() * block_dim()` until it has covered the
    // full logical iteration count. Skip the cap on tasks without adstack allocas to keep forward-only and
    // adstack-free kernels at saturating throughput.
    constexpr int kAdStackMaxConcurrentThreads = 65536;
    if (!attribs.ad_stack.allocas.empty() && effective_advisory_threads > kAdStackMaxConcurrentThreads) {
      effective_advisory_threads = kAdStackMaxConcurrentThreads;
    }
    // S2 (perf/adstack-sizer): memory-aware dispatch cap for adstack-bearing tasks. The per-thread
    // int/float heap rows scale linearly with the dispatched thread count (`gl_GlobalInvocationID * stride`
    // eager mapping), so `threads x (stride_float + stride_int) x 4B` is the adstack heap footprint and a
    // 65536-row worst case requests multi-GB buffers that can exceed Metal's `maxBufferLength`. The
    // in-shader grid-stride loop (`loop_var += total_invocs`) makes any dispatched count >= 1 compute the
    // full logical iteration set correctly - the existing `kAdStackMaxConcurrentThreads` cap already relies
    // on this for iteration counts above 65536, and a thread's sequential logical iterations reuse its own
    // heap row (push/pop balanced per iteration), so capping dispatch further is a footprint knob, not a
    // correctness change. `QD_ADSTACK_HEAP_BUDGET_MB=0` rolls back to the uncapped dispatch (regression
    // gate for this cap).
    if (!attribs.ad_stack.allocas.empty()) {
      static const int heap_budget_mb = [] {
        const char *env = std::getenv("QD_ADSTACK_HEAP_BUDGET_MB");
        return env == nullptr ? 2048 : std::atoi(env);
      }();
      if (heap_budget_mb > 0) {
        const uint32_t stride_f = per_task_ad_stack[i].stride_float;
        const uint32_t stride_i = per_task_ad_stack[i].stride_int;
        const uint64_t per_row_bytes = (uint64_t(stride_f) + uint64_t(stride_i)) * 4u;
        if (per_row_bytes > 0) {
          const uint64_t budget_bytes = uint64_t(heap_budget_mb) * 1024ull * 1024ull;
          const uint64_t rows_cap = std::max<uint64_t>(1, budget_bytes / per_row_bytes);
          const int capped = int(std::min<uint64_t>(uint64_t(effective_advisory_threads), rows_cap));
          if (capped < effective_advisory_threads) {
            if (std::getenv("QD_DEBUG_ADSTACK")) {
              std::fprintf(stderr,
                           "[adstack_heapcap] task='%s' advisory=%d -> %d rows (stride_f=%u stride_i=%u "
                           "budget=%dMB)\n",
                           attribs.name.c_str(), effective_advisory_threads, capped, stride_f, stride_i,
                           heap_budget_mb);
              std::fflush(stderr);
            }
            effective_advisory_threads = std::max(capped, 1);
          }
        }
      }
    }
    per_task_group_x[i] = (effective_advisory_threads + attribs.advisory_num_threads_per_group - 1) /
                          attribs.advisory_num_threads_per_group;
  }

  bool kernel_has_checkpoints =
      ensure_checkpoint_state_for_handle(handle, task_attribs, host_ctx.checkpoint_yield_on_arg_ids, per_task_group_x);

  CheckpointLaunchPlan checkpoint_plan =
      prepare_checkpoint_launch_state(handle, host_ctx, task_attribs, any_arrays, kernel_has_checkpoints);
  const auto &slot_in_cp = checkpoint_plan.slot_in_cp;
  const auto &is_first_in_cp = checkpoint_plan.is_first_in_cp;
  const auto &is_last_in_cp = checkpoint_plan.is_last_in_cp;
  const auto &yield_on_devallocs = checkpoint_plan.yield_on_devallocs;

  ensure_current_cmdlist();

  // Dispatch only the requested task sub-range. A plain launch passes [0, num_tasks); the nested graph_do_while host
  // driver replays one task at a time via launch_kernel(handle, ctx, i, i + 1).
  for (int i = dispatch_task_begin; i < dispatch_task_end; ++i) {
    const auto &attribs = task_attribs[i];
    // GPU-side gating: cp_id >= 0 tasks dispatch via `dispatch_indirect` against a per-cp out_dims SSBO; the gate
    // shader (run inline below before this checkpoint's first body task) decides on GPU whether the grid is `(active,
    // 1, 1)` or `(0, 0, 0)`. No host skip - the loop dispatches every task into the cmdlist; skipped checkpoints
    // dispatch with zero workgroups and the hardware no-ops the entry. See `runtime/gfx/checkpoint_launch.cpp` for the
    // mechanism.
    if (kernel_has_checkpoints && is_first_in_cp[i]) {
      const auto &state = checkpoint_handle_states_[handle.get_launch_id()];
      dispatch_checkpoint_gate(current_cmdlist_.get(), state, attribs.checkpoint_id);
      current_cmdlist_->memory_barrier();
    }
    auto vp = qd_kernel->get_pipeline(i);

    // group_x for this task is the value baked into the gate's params buffer at first launch (for cp_id >= 0 tasks) or
    // used directly as the host-side dispatch dim (for cp_id < 0 tasks). Hoisted into `per_task_group_x` above; see
    // that block for the full derivation comment.
    const int group_x = per_task_group_x[i];
    // Adstack metadata (runtime-evaluated stride and per-alloca `(offset, max_size)` u32 table) precomputed
    // before the cmdlist opened - see the `per_task_ad_stack` loop above. Zero-length `metadata` means the
    // task has no adstacks; `stride_float` / `stride_int` are still populated from the compile-time values
    // (both zero in the no-adstack case, a non-zero sum from the cache-hit fallback when allocas exist but
    // none of them captured a symbolic bound).
    const auto &ad_stack_metadata = per_task_ad_stack[i].metadata;
    const uint32_t ad_stack_stride_float = per_task_ad_stack[i].stride_float;
    const uint32_t ad_stack_stride_int = per_task_ad_stack[i].stride_int;

    std::unique_ptr<ShaderResourceSet> bindings = device_->create_resource_set_unique();
    for (auto &bind : attribs.buffer_binds) {
      // We might have to bind a invalid buffer (this is fine as long as
      // shader don't do anything with it)
      if (bind.buffer.type == BufferType::ExtArr) {
        const auto &src = bind.buffer.is_grad ? ext_array_grads : any_arrays;
        auto it = src.find(bind.buffer.root_id);
        bindings->rw_buffer(bind.binding, it != src.end() ? it->second : kDeviceNullAllocation);
      } else if (bind.buffer.type == BufferType::AdStackOverflow) {
        // Two-slot u32 buffer: [overflow_signal, task_registry_id]. The SPIR-V codegen task-end emit
        // writes a non-zero `stack_id + 1` into slot 0 via OpAtomicUMax whenever any push site overflowed
        // its `max_size`, and `cmpxchg(0, registry_id)` into slot 1 to record the offending
        // `AdStackSizingInfo`'s `Program::adstack_sizing_info_registry_` id (only the FIRST overflowing
        // task's id sticks; subsequent threads' cmpxchg fails harmlessly). Host `synchronize()` reads
        // both slots, raises with `Program::diagnose_adstack_overflow_message(task_id)`, and zeros both
        // for the next window.
        if (!adstack_overflow_buffer_) {
          // P2 (perf/flush-revival): resident_class -- A1 定案的旗 buffer clobber 通道硬化(§五十二):
          // 旗 gpuAddress 在 QD_METAL_VA_RESERVE 门下来自独占 VA 堆, 短命 args/metadata VA 复用池
          // 不可能再与它交叠(陈旧 PSB 指针值路由外来写 → 旗值 16B {ptr,grad_ptr} 对的通道封死)。
          auto [buf, res] =
              device_->allocate_memory_unique({4 * sizeof(uint32_t), /*host_write=*/true, /*host_read=*/true,
                                               /*export_sharing=*/false, AllocUsage::Storage,
                                               /*bypass_pooled_allocator=*/false, /*resident_class=*/true});
          QD_ASSERT_INFO(res == RhiResult::success, "Failed to allocate adstack overflow buffer");
          adstack_overflow_buffer_ = std::move(buf);
          current_cmdlist_->buffer_fill(adstack_overflow_buffer_->get_ptr(0), kBufferSizeEntireSize, /*data=*/0);
          current_cmdlist_->buffer_barrier(*adstack_overflow_buffer_);
        }
        bindings->rw_buffer(bind.binding, *adstack_overflow_buffer_);
      } else if (bind.buffer.type == BufferType::AdStackRowCounter) {
        // Per-task atomic-counter array (`uint[num_tasks_in_kernel]`) that the SPIR-V codegen `OpAtomicIAdd`s into at
        // the LCA-block claim site, slot `task_id_in_kernel`. Read back by the codegen-emitted defense-in-depth bounds
        // clamp at the same LCA-block - never by the host - so each task's claim count must persist across all tasks in
        // this kernel's task loop (i.e. across the inner `i in 0..task_attribs.size()` binds below). The buffer is
        // cleared exactly once per kernel-launch (gated on `i == 0`, the first task) so the next kernel-launch starts
        // from zero on every slot. Sized to fit `task_attribs.size()` slots and grown lazily on launches that exceed
        // the prior allocation.
        const size_t needed_size = std::max<size_t>(task_attribs.size(), 1) * sizeof(uint32_t);
        if (!adstack_row_counter_buffer_ || adstack_row_counter_buffer_size_ < needed_size) {
          // P2 resident_class: 同旗 buffer 的 VA 预留硬化(QD_METAL_VA_RESERVE)。
          auto [buf, res] = device_->allocate_memory_unique({needed_size, /*host_write=*/true, /*host_read=*/true,
                                                             /*export_sharing=*/false, AllocUsage::Storage,
                                                             /*bypass_pooled_allocator=*/false,
                                                             /*resident_class=*/true});
          QD_ASSERT_INFO(res == RhiResult::success, "Failed to allocate adstack row counter buffer (needed_size={})",
                         needed_size);
          adstack_row_counter_buffer_ = std::move(buf);
          adstack_row_counter_buffer_size_ = needed_size;
        }
        if (i == 0) {
          // First task of this kernel-launch: zero every slot so every per-task atomic counter starts at 0. Subsequent
          // task binds in the same launch leave the buffer alone - this task's claim count must not be clobbered by a
          // later task's bind, and the per-slot indexing in the codegen guarantees no cross-task collision.
          current_cmdlist_->buffer_fill(adstack_row_counter_buffer_->get_ptr(0), kBufferSizeEntireSize, /*data=*/0);
          current_cmdlist_->buffer_barrier(*adstack_row_counter_buffer_);
        }
        bindings->rw_buffer(bind.binding, *adstack_row_counter_buffer_);
      } else if (bind.buffer.type == BufferType::AdStackBoundRowCapacity) {
        // Per-task row capacity array populated by `dispatch_adstack_bound_reducers` before the main task bind loop
        // opens (slot `ti` carries the reducer count for tasks with a captured `bound_expr`, UINT32_MAX otherwise). The
        // codegen-emitted defense-in-depth bounds check at the float Lowest Common Ancestor (LCA) block reads this slot
        // to detect a reducer / main divergence and signal UINT32_MAX into AdStackOverflow on mismatch; bindings here
        // just route the existing buffer onto the descriptor without clearing or growing (those happen in the reducer
        // launcher). Forward-only kernels never see an `AdStackBoundRowCapacity` binding because no float adstack push
        // exists; defensive null bind keeps the RHI happy if the codegen ever requests this buffer without the launcher
        // having populated it.
        if (adstack_bound_row_capacity_buffer_) {
          bindings->rw_buffer(bind.binding, *adstack_bound_row_capacity_buffer_);
        } else {
          bindings->rw_buffer(bind.binding, kDeviceNullAllocation);
        }
      } else if (bind.buffer.type == BufferType::AdStackTaskRegistryId) {
        // Per-task `Program::adstack_sizing_info_registry_` ids written by the SPIR-V launcher in
        // `publish_adstack_metadata_spirv` immediately after registering each adstack-bearing task; slot
        // `ti` holds the registry id for that task (0 for tasks without adstacks). The codegen-emitted
        // task-end overflow check reads slot `task_id_in_kernel_` and `OpAtomicCompareExchange`'s the
        // value into `AdStackOverflow[1]` when the latter is still 0 - recording the FIRST overflowing
        // task's identity. The codegen-side gate on `task_has_adstack_push_` ensures forward-only tasks
        // never request this binding, so the buffer is always allocated by `publish_adstack_metadata_
        // spirv` whenever it is requested. The defensive null bind keeps the assertion path intact if
        // a future codegen path requests the binding without the launcher having allocated.
        if (adstack_task_registry_id_buffer_) {
          bindings->rw_buffer(bind.binding, *adstack_task_registry_id_buffer_);
        } else {
          bindings->rw_buffer(bind.binding, kDeviceNullAllocation);
        }
      } else if (bind.buffer.type == BufferType::AdStackHeapFloat) {
        // SPIR-V adstack primal/adjoint storage for f32 adstacks. Sized for `effective_rows`: the count of threads the
        // static-IR-bound reducer pre-counted as passing the captured gate, when the task has a captured `bound_expr`
        // consumable by the reducer; otherwise the dispatched-threads worst case (which is `group_x * block_dim`, the
        // advisory rounded up to a workgroup multiple, so threads past the advisory -which still own an `invoc_id *
        // stride` slice on the eager fallback path - stay in-bounds even if they ever reach a push). Grown on demand
        // and reused across launches; contents do not need to persist across kernels. On empty rows (`effective_rows ==
        // 0`) no push/pop can execute, so bind a null allocation instead of asking the RHI for a zero-sized buffer
        // (which trips `RHI_ASSERT(params.size > 0)` on Vulkan and fails similarly on Metal). The stride used here is
        // the per-launch value produced by `evaluate_adstack_size_expr` over every alloca (stored in
        // `ad_stack_stride_float`), not the compile-time `attribs.ad_stack.per_thread_stride_float_compile_time`.
        size_t dispatched_threads = size_t(group_x) * size_t(attribs.advisory_num_threads_per_group);
        size_t effective_rows = dispatched_threads;
        auto bound_count_it = per_task_bound_count.find(i);
        if (bound_count_it != per_task_bound_count.end()) {
          effective_rows = bound_count_it->second;
          // Clip by the captured loop trip count. Each loop iteration claims at most one row at the LCA-block
          // (one `atomic_add` per gating iteration), so the heap needs at most `trip_count` rows regardless of
          // how many cells of the gating SNode the reducer counted; without this, an oversized SNode (1024-cell
          // `selector` paired with a 64-iter loop) inflates the float heap to the SNode's cell count even
          // though the loop can only claim 64 rows. Both trip-count sources are gated by the
          // `dispatched_threads` ceiling so a `dynamic_gpu_range_for` that exceeds the SPIR-V dispatch cap and
          // serialises iterations across threads (each thread reaches the LCA-block multiple times) does not
          // accidentally undersize the heap. See `clip_effective_rows_by_loop_trip_count` in
          // `program/adstack_size_expr_eval.cpp` for the shared implementation (LLVM mirrors the same call).
          if (attribs.ad_stack.bound_expr.has_value()) {
            clip_effective_rows_by_loop_trip_count(effective_rows, *attribs.ad_stack.bound_expr, dispatched_threads,
                                                   program_impl_ != nullptr ? program_impl_->program : nullptr,
                                                   &host_ctx);
          }
        } else if (attribs.ad_stack.bound_expr.has_value()) {
          // Reaching here means the bound reducer skipped this `bound_expr`-captured task and `per_task_bound_count`
          // has no entry for slot `i`. The reducer's skip paths in `dispatch_adstack_bound_reducers` are: PSB
          // capability missing, Int64 capability missing, or the per-task f64-on-no-f64 filter at
          // `adstack_bound_reducer_launch.cpp:165-170` dropping an f64-captured gate on a device without
          // `spirv_has_float64`. Continuing past this point with a heuristic heap size (`ceil(last_observed * 1.5)`,
          // possibly capped at `dispatched_threads` or at `lazy_claim_iter_count_upper_bound`) leaves a
          // workload-uplift OOB hole: any launch whose actual LCA-block claim count exceeds the heuristic silently
          // writes past the heap end, and the divergence overflow signal in `spirv_codegen.cpp`'s LCA-block claim
          // emission cannot help (it reads the inert UINT32_MAX-default capacity slot, never trips). Hard-error here
          // instead - every backend Quadrants targets advertises PSB, Int64, and Float64 today, so reaching this
          // branch on a real device is either an internal-consistency bug in the reducer's filter or running on a
          // hypothetical legacy device that this code does not support. The diagnostic prints which cap is missing
          // so the failure mode is unambiguous.
          QD_ASSERT_INFO(device_->get_caps().get(DeviceCapability::spirv_has_physical_storage_buffer),
                         "adstack heap-bind tertiary fallback for task '{}' on a device without "
                         "spirv_has_physical_storage_buffer: the static-bound reducer skipped its dispatch and there "
                         "is no safe heap-sizing path on this device. Adstack-bearing reverse-mode kernels require "
                         "PSB, Int64, and (for f64-captured gates) Float64; this device is not supported.",
                         attribs.name);
          QD_ASSERT_INFO(device_->get_caps().get(DeviceCapability::spirv_has_int64),
                         "adstack heap-bind tertiary fallback for task '{}' on a device without spirv_has_int64: "
                         "the static-bound reducer skipped its dispatch and there is no safe heap-sizing path on "
                         "this device. Adstack-bearing reverse-mode kernels require PSB, Int64, and (for "
                         "f64-captured gates) Float64; this device is not supported.",
                         attribs.name);
          // f64 gate captured but the device lacks `spirv_has_float64` - the per-task filter at
          // `adstack_bound_reducer_launch.cpp:165-170` drops these so the reducer never publishes a count, and
          // there is no safe heap-sizing path. Codegen at `spirv_ir_builder.cpp` hard-errors when emitting an
          // f64 type without the cap, so a kernel reaching this point on a no-f64 device implies an
          // internal-consistency bug in the codegen/cap negotiation; surface it cleanly.
          if (attribs.ad_stack.bound_expr->field_dtype_is_float && attribs.ad_stack.bound_expr->field_dtype_is_double) {
            QD_ASSERT_INFO(device_->get_caps().get(DeviceCapability::spirv_has_float64),
                           "adstack heap-bind tertiary fallback for task '{}' with an f64-captured gate on a "
                           "device without spirv_has_float64: the static-bound reducer filtered out the f64 arm "
                           "and there is no safe heap-sizing path. Adstack-bearing reverse-mode kernels with f64 "
                           "gates require Float64; this device is not supported.",
                           attribs.name);
          }
          QD_ERROR(
              "adstack heap-bind tertiary fallback fired for task '{}' on a device that has PSB, Int64, and Float64. "
              "The bound reducer should have matched this task; reaching here is an internal-consistency bug. File "
              "an issue with `QD_DUMP_IR=1 ...` output attached.",
              attribs.name);
        }
        // The shader uses u64 index arithmetic for `row_id * stride + offset + count` when the device has Int64;
        // without Int64 the shader falls back to u32 OpIMul, which silently wraps past 2^32 and aliases threads into
        // one another's heap slice. Assert at launch time rather than emit silent corruption. `effective_rows` is the
        // upper bound on the row index the kernel will produce (because the lazy LCA-block atomic claim hands out row
        // ids in [0, count) where count is exactly the value the reducer published into this task's slot before this
        // dispatch starts).
        QD_ASSERT_INFO(device_->get_caps().get(DeviceCapability::spirv_has_int64) ||
                           size_t(ad_stack_stride_float) * effective_rows <= std::numeric_limits<uint32_t>::max(),
                       "adstack f32 heap offset would overflow u32 on a device without Int64: "
                       "stride={} effective_rows={}",
                       ad_stack_stride_float, effective_rows);
        // Floor `effective_rows` at 1 when the codegen emitted a float-heap binding (`ad_stack_stride_float > 0`): the
        // bound-expr reducer can legitimately count 0 threads passing the gate (e.g. on a workload that exercises a
        // kernel whose gate never matches in the current scene), but Metal RHI rejects a null `DeviceAllocation` bind
        // on a slot the descriptor set declares - and the codegen still emits the slot for every task with float
        // adstacks, so we cannot route this through `kDeviceNullAllocation`. Allocating one unused row is correct: with
        // `effective_rows == 0` no thread ever reaches the LCA-block claim, so the row stays idle and incurs only
        // `stride_float * 4` bytes (typically a few hundred). For tasks without a float heap binding (`stride_float ==
        // 0`), the codegen does not emit this branch and we never get here.
        const size_t effective_rows_floored = std::max<size_t>(effective_rows, ad_stack_stride_float > 0 ? 1 : 0);
        size_t required = size_t(ad_stack_stride_float) * effective_rows_floored * sizeof(float);
        // `QD_DEBUG_ADSTACK=1` opt-in diagnostic. One line per task per launch describing the float heap-bind sizing
        // decision: which sizing source fired (`reducer_count` for tasks with a captured `bound_expr` whose reducer
        // populated `per_task_bound_count`, `worst_case_dispatched` otherwise) and the resulting required bytes.
        // Persistent so memory regressions can be debugged without re-instrumenting.
        if (std::getenv("QD_DEBUG_ADSTACK")) {
          const char *src = "worst_case_dispatched";
          if (bound_count_it != per_task_bound_count.end()) {
            src = "reducer_count";
          }
          std::fprintf(stderr,
                       "[adstack_heap] task='%s' kind=F src=%s effective_rows=%zu stride=%u required_bytes=%zu "
                       "(%.2f MB)\n",
                       attribs.name.c_str(), src, effective_rows, ad_stack_stride_float, required,
                       double(required) / (1024.0 * 1024.0));
          std::fflush(stderr);
        }
        if (required == 0) {
          bindings->rw_buffer(bind.binding, kDeviceNullAllocation);
        } else {
          if (!adstack_heap_buffer_float_ || adstack_heap_buffer_float_size_ < required) {
            // Amortized doubling: mirrors `LlvmRuntimeExecutor::ensure_adstack_heap`. Without it, a sequence of
            // launches with monotonically increasing dispatch sizes (e.g. BFS / frontier expansion) between
            // `synchronize()` calls would reallocate on every launch and leave every displaced buffer sitting in
            // `ctx_buffers_` until the next sync, accumulating O(K^2 * N) bytes of live-but-unused GPU memory. Doubling
            // bounds the reallocations at O(log K) and the live memory at O(K * N).
            size_t new_size = std::max(required, 2 * adstack_heap_buffer_float_size_);
            auto [buf, res] = device_->allocate_memory_unique(
                {new_size, /*host_write=*/false, /*host_read=*/false, /*export_sharing=*/false, AllocUsage::Storage});
            // Fallback when the amortized-doubling size overshoots a device limit (e.g. Metal's `maxBufferLength`
            // capping `2 * old_size` even when `required` alone would fit): retry at exactly `required` bytes before
            // aborting the process. Trade-off is losing amortization on the retry path; still correct because the next
            // grow will reset amortization against the new, smaller base.
            if (res != RhiResult::success && new_size > required) {
              new_size = required;
              std::tie(buf, res) = device_->allocate_memory_unique(
                  {new_size, /*host_write=*/false, /*host_read=*/false, /*export_sharing=*/false, AllocUsage::Storage});
            }
            QD_ASSERT_INFO(res == RhiResult::success, "Failed to allocate adstack heap float buffer (size={})",
                           new_size);
            // Defer the old buffer's free until the current cmdlist is submitted and synced: the previous launch
            // may still be in flight and referencing the old allocation, so freeing it synchronously here (via
            // `DeviceAllocationGuard`'s destructor, which runs on the `std::move` reassignment below) would
            // produce a GPU-side use-after-free. `ctx_buffers_` is cleared in `synchronize()` /
            // `device_to_host(...)` after the stream has drained, which is exactly the lifetime we need.
            if (adstack_heap_buffer_float_) {
              ctx_buffers_.push_back(std::move(adstack_heap_buffer_float_));
            }
            adstack_heap_buffer_float_ = std::move(buf);
            adstack_heap_buffer_float_size_ = new_size;
          }
          bindings->rw_buffer(bind.binding, *adstack_heap_buffer_float_);
        }
      } else if (bind.buffer.type == BufferType::AdStackHeapInt) {
        // SPIR-V adstack primal/adjoint storage for i32 and u1 adstacks. Same grow-on-demand policy and same
        // empty-dispatch guard as the float buffer above. Same u32-overflow guard as the float branch too. Uses
        // the per-launch `ad_stack_stride_int` (SizeExpr-evaluated) rather than the compile-time value.
        size_t dispatched_threads = size_t(group_x) * size_t(attribs.advisory_num_threads_per_group);
        QD_ASSERT_INFO(device_->get_caps().get(DeviceCapability::spirv_has_int64) ||
                           size_t(ad_stack_stride_int) * dispatched_threads <= std::numeric_limits<uint32_t>::max(),
                       "adstack i32/u1 heap offset would overflow u32 on a device without Int64: "
                       "stride={} dispatched_threads={}",
                       ad_stack_stride_int, dispatched_threads);
        size_t required = size_t(ad_stack_stride_int) * dispatched_threads * sizeof(int32_t);
        if (std::getenv("QD_DEBUG_ADSTACK")) {
          std::fprintf(stderr,
                       "[adstack_heap] task='%s' kind=I src=worst_case_dispatched dispatched_threads=%zu "
                       "stride=%u required_bytes=%zu (%.2f MB)\n",
                       attribs.name.c_str(), dispatched_threads, ad_stack_stride_int, required,
                       double(required) / (1024.0 * 1024.0));
          std::fflush(stderr);
        }
        if (required == 0) {
          bindings->rw_buffer(bind.binding, kDeviceNullAllocation);
        } else {
          if (!adstack_heap_buffer_int_ || adstack_heap_buffer_int_size_ < required) {
            // Same amortized-doubling rationale as the float heap above.
            size_t new_size = std::max(required, 2 * adstack_heap_buffer_int_size_);
            auto [buf, res] = device_->allocate_memory_unique(
                {new_size, /*host_write=*/false, /*host_read=*/false, /*export_sharing=*/false, AllocUsage::Storage});
            // Same amortized-doubling overshoot fallback as the float heap above (Metal `maxBufferLength`).
            if (res != RhiResult::success && new_size > required) {
              new_size = required;
              std::tie(buf, res) = device_->allocate_memory_unique(
                  {new_size, /*host_write=*/false, /*host_read=*/false, /*export_sharing=*/false, AllocUsage::Storage});
            }
            QD_ASSERT_INFO(res == RhiResult::success, "Failed to allocate adstack heap int buffer (size={})", new_size);
            if (adstack_heap_buffer_int_) {
              ctx_buffers_.push_back(std::move(adstack_heap_buffer_int_));
            }
            adstack_heap_buffer_int_ = std::move(buf);
            adstack_heap_buffer_int_size_ = new_size;
          }
          bindings->rw_buffer(bind.binding, *adstack_heap_buffer_int_);
        }
      } else if (bind.buffer.type == BufferType::AdStackMetadata) {
        // Per-dispatch u32 buffer carrying `[stride_float, stride_int, (offset_i, max_size_i)*]`. Populated
        // from `ad_stack_metadata` above (which evaluated each alloca's `SizeExpr`). Empty `allocas` means
        // the codegen never emitted a `BufferType::AdStackMetadata` bind in the first place, so this branch
        // is reached only when we have something to upload. A fresh device allocation is used per task
        // rather than a shared grow-on-demand slot: the bindings descriptor captures the buffer handle at
        // cmdlist record time, but the shader reads the contents at cmdlist submit+execute time. A shared
        // slot that is host-memcpy'd in this record-loop iteration would be overwritten by the next
        // iteration's host memcpy (record is host-synchronous, execute is deferred), so at submit time
        // every task's dispatch reads the LAST task's metadata - sibling stacks with smaller `max_size`
        // then appear to shrink earlier stacks' capacities and trip the in-kernel `count < max_size` guard
        // at unexpectedly low counts. Retire the per-task buffer into `ctx_buffers_` so it stays alive
        // until the next sync drains the cmdlist.
        QD_ASSERT_INFO(!ad_stack_metadata.empty(),
                       "AdStackMetadata bind requested for a task that recorded no adstack allocas");
        const size_t required = ad_stack_metadata.size() * sizeof(uint32_t);
        // [island-ctx-resident] Same per-launch short-lived ctx class as args/ret: place
        // in the QD_ARGS_VA_RESERVE heap so stale-VA replay writes cannot land on it
        // (§九十六 channel; see fetch_args_buf above).
        Device::AllocParams metadata_params{};
        metadata_params.size = required;
        metadata_params.host_write = true;
        metadata_params.host_read = false;
        metadata_params.export_sharing = false;
        metadata_params.usage = AllocUsage::Storage;
        metadata_params.resident_class = args_va_reserve;
        auto [metadata_buf, res] = device_->allocate_memory_unique(metadata_params);
        QD_ASSERT_INFO(res == RhiResult::success, "Failed to allocate adstack metadata buffer (size={})", required);
        void *mapped = nullptr;
        RhiResult map_res = device_->map_range(metadata_buf->get_ptr(0), required, &mapped);
        QD_ASSERT_INFO(map_res == RhiResult::success, "Failed to map adstack metadata buffer for host upload (size={})",
                       required);
        std::memcpy(mapped, ad_stack_metadata.data(), required);
        device_->unmap(*metadata_buf);
        bindings->rw_buffer(bind.binding, *metadata_buf);
        if (replay_fast_armed) {
          // [P3④] Hold for the replay capture below (park on success / retire on fail);
          // same deferred-free lifetime as ctx_buffers_ in both outcomes.
          replay_pending_metadata_bufs.push_back(std::move(metadata_buf));
        } else {
          ctx_buffers_.push_back(std::move(metadata_buf));
        }
      } else if (bind.buffer.type == BufferType::Args) {
        bindings->buffer(bind.binding, args_buffer ? *args_buffer : kDeviceNullAllocation);
      } else if (bind.buffer.type == BufferType::Rets) {
        bindings->rw_buffer(bind.binding, ret_buffer ? *ret_buffer : kDeviceNullAllocation);
      } else {
        DeviceAllocation *alloc = qd_kernel->get_buffer_bind(bind.buffer);
        bindings->rw_buffer(bind.binding, alloc ? *alloc : kDeviceNullAllocation);
      }
    }

    if (attribs.task_type == OffloadedTaskType::listgen) {
      for (auto &bind : attribs.buffer_binds) {
        if (bind.buffer.type == BufferType::ListGen) {
          // FIXME: properlly support multiple list
          current_cmdlist_->buffer_fill(qd_kernel->get_buffer_bind(bind.buffer)->get_ptr(0), kBufferSizeEntireSize,
                                        /*data=*/0);
          current_cmdlist_->buffer_barrier(*qd_kernel->get_buffer_bind(bind.buffer));
        }
      }
    }

    current_cmdlist_->bind_pipeline(vp);
    RhiResult status = current_cmdlist_->bind_shader_resources(bindings.get());
    QD_ERROR_IF(status != RhiResult::success, "Resource binding error : RhiResult({})", status);

    if (device_->get_caps().get(DeviceCapability::spirv_has_physical_storage_buffer)) {
      for (const auto &[arg_id, alloc] : any_arrays) {
        current_cmdlist_->track_physical_buffer(alloc);
      }
      for (const auto &[arg_id, alloc] : ext_array_grads) {
        current_cmdlist_->track_physical_buffer(alloc);
      }
    }

    if (profiler_) {
      current_cmdlist_->begin_profiler_scope(attribs.name);
    }

    // GPU-side gating: cp_id >= 0 tasks dispatch indirect off the per-cp out_dims SSBO slot the gate shader populated
    // above; cp_id < 0 tasks (work outside any `qd.checkpoint`) dispatch direct with the host-computed grid. The
    // indirect read of the per-kernel triple is fenced by the `memory_barrier()` the gate dispatch's caller emits
    // before this point.
    if (kernel_has_checkpoints && attribs.checkpoint_id >= 0) {
      const auto &state = checkpoint_handle_states_[handle.get_launch_id()];
      const auto &per_cp = state.per_cp[attribs.checkpoint_id];
      size_t slot_off = static_cast<size_t>(slot_in_cp[i]) * 3u * sizeof(uint32_t);
      // The out_dims buffer doubles as an indirect-dispatch source, so its prior writer (the gate shader) must be
      // barriered before the indirect read. The barrier was emitted in `is_first_in_cp` above; for subsequent body
      // tasks in the same checkpoint the previous task's `memory_barrier()` covers it. No extra barrier needed here.
      status = current_cmdlist_->dispatch_indirect(per_cp.out_dims->get_ptr(slot_off));
    } else {
      status = current_cmdlist_->dispatch(group_x);
    }

    if (profiler_) {
      current_cmdlist_->end_profiler_scope();
      if (profiler_ && device_->profiler_get_sampler_count() == 0) {
        // A72: on backends without in-list timestamps (metal) attribution is the
        // per-buffer GPUStartTime/GPUEndTime span, so each task must be the sole
        // content of its own command buffer. flush() nulls current_cmdlist_;
        // recreate it for the next task of this launch.
        flush();
        ensure_current_cmdlist();
      }
    }

    QD_ERROR_IF(status != RhiResult::success, "Dispatch error : RhiResult({})", status);
    current_cmdlist_->memory_barrier();

    // GPU-side yield-check: after the last body task of each yielding checkpoint, issue the yield-check shader indirect
    // off the trailing out_dims slot. A skipped checkpoint's yield-check is also gated to `(0, 0, 0)` by the same gate
    // dispatch above, so this runs in the cmdlist unconditionally and the hardware no-ops the skipped case at dispatch
    // issue.
    if (kernel_has_checkpoints && attribs.checkpoint_id >= 0 && is_last_in_cp[i]) {
      int cp = attribs.checkpoint_id;
      if ((std::size_t)cp < yield_on_devallocs.size() &&
          yield_on_devallocs[cp].alloc_id != kDeviceNullAllocation.alloc_id) {
        const auto &state = checkpoint_handle_states_[handle.get_launch_id()];
        dispatch_checkpoint_yield_check(current_cmdlist_.get(), state, cp, yield_on_devallocs[cp]);
        current_cmdlist_->memory_barrier();
      }
    }
  }

  finalize_checkpoint_readback(handle, host_ctx, kernel_has_checkpoints);

  // Keep context buffers used in this dispatch
  if (qd_kernel->get_args_buffer_size()) {
    if (args_forensic_on) {
      // Snapshot AFTER the last record-time write (host_to_device blit, max reducers,
      // adstack metadata all precede this point); execution has not happened yet.
      uint64_t va = device_->get_memory_physical_pointer(*args_buffer);
      uint64_t h = args_forensic_hash(args_buffer.get(), qd_kernel->get_args_buffer_size());
      args_forensic_[va] = {h, args_forensic_marker, args_buffer->alloc_id};
      // Encode-bytes log: on a later mismatch the corrupted bytes can be matched back to
      // the launch whose record produced them, identifying the writer by content.
      {
        void *mapped = nullptr;
        if (device_->map(*args_buffer, &mapped) == RhiResult::success) {
          const unsigned char *p = reinterpret_cast<const unsigned char *>(mapped);
          std::fprintf(stderr, "[args_forensic] ENCODE marker=%llu va=0x%llx size=%llu bytes:",
                       (unsigned long long)args_forensic_marker, (unsigned long long)va,
                       (unsigned long long)qd_kernel->get_args_buffer_size());
          for (size_t i = 0; i < std::min<size_t>(qd_kernel->get_args_buffer_size(), 32); ++i) {
            std::fprintf(stderr, " %02x", p[i]);
          }
          std::fprintf(stderr, "\n");
          std::fflush(stderr);
          device_->unmap(*args_buffer);
        }
      }
    }
    bool replay_captured = false;
    if (replay_fast_armed) {
      replay_captured = replay_launch_capture(handle.get_launch_id(), host_ctx, qd_kernel, args_buffer,
                                              any_arrays, ext_array_grads, per_task_group_x, per_task_ad_stack,
                                              std::move(replay_pending_metadata_bufs));
    }
    if (!replay_captured) {
      for (auto &md : replay_pending_metadata_bufs) {
        ctx_buffers_.push_back(std::move(md));
      }
      args_pending_ids_.emplace(args_buffer->alloc_id, qd_kernel->get_args_buffer_size());
      ctx_buffers_.push_back(std::move(args_buffer));
    }
  }
  if (qd_kernel->get_ret_buffer_size()) {
    args_pending_ids_.emplace(ret_buffer->alloc_id, qd_kernel->get_ret_buffer_size());
    ctx_buffers_.push_back(std::move(ret_buffer));
  }
  if (__lp_on) {
    auto __lp_end = __lp_now();
    __lp.dispatch += std::chrono::duration<double, std::micro>(__lp_end - __lp_t_ad).count();
    __lp.total += std::chrono::duration<double, std::micro>(__lp_end - __lp_t0).count();
    if (++__lp.count % 500 == 0) {
      std::fprintf(stderr,
                   "[QD_LAUNCH_PROFILE] n=%llu avg/launch(us): total=%.1f alloc=%.1f blit_make=%.1f "
                   "argscan=%.1f h2d=%.1f adstack=%.1f dispatch=%.1f\n",
                   (unsigned long long)__lp.count, __lp.total / __lp.count, __lp.alloc / __lp.count,
                   __lp.blit_make / __lp.count, __lp.argscan / __lp.count, __lp.h2d / __lp.count,
                   __lp.adstack / __lp.count, __lp.dispatch / __lp.count);
    }
  }

  // If we need to host sync, sync and remove in-flight references
  if (ctx_blitter) {
    if (ctx_blitter->device_to_host(current_cmdlist_.get(), any_arrays, ext_array_grads, ext_array_size)) {
      current_cmdlist_ = nullptr;
      // The readback path drained the stream, so parked mirrors are GPU-idle: recycle
      // them into the R3a pool instead of freeing.
      retire_ctx_buffers();
    }
  }

  submit_current_cmdlist_if_timeout();

  if (__lt_on) {
    // Cheap structural classification for the dispatch ledger (A0/A1 accounting).
    int n_tasks = (int)task_attribs.size(), n_allocas = 0, n_bound = 0, n_mr = 0, n_cp = 0, n_lg = 0;
    for (const auto &t : task_attribs) {
      n_allocas += t.ad_stack.allocas.empty() ? 0 : 1;
      n_bound += t.ad_stack.bound_expr.has_value() ? 1 : 0;
      n_mr += t.ad_stack.max_reducer_specs.empty() ? 0 : 1;
      n_cp += t.checkpoint_id >= 0 ? 1 : 0;
      n_lg += t.task_type == OffloadedTaskType::listgen ? 1 : 0;
    }
    // [P3⑤] sz = publish outcome for THIS launch (0 none / 1 host-resolvable /
    // 2 per-task cache hit / 3 sizer dispatched); mrH/mrD = max-reducer spec cache
    // hits / GPU dispatch levels this launch. Lets the ledger distinguish a cheap
    // cached publish from a real sizer round-trip (a mode=2 trace field alone says
    // only that the kernel is ExternalTensorRead-bearing, not that the sizer ran).
    std::fprintf(stderr,
                 "[QD_LAUNCH_TRACE] ch=%s id=%d k=%s tasks=%d ad=%d be=%d mr=%d cp=%d lg=%d ret=%d mode=%d sz=%d "
                 "mrH=%u mrD=%u us=%.1f\n",
                 replay_fast_armed ? "full-armed" : "full", handle.get_launch_id(),
                 qd_kernel->qd_kernel_attribs().name.c_str(), n_tasks, n_allocas, n_bound, n_mr, n_cp, n_lg,
                 qd_kernel->get_ret_buffer_size() != 0 ? 1 : 0, last_adstack_publish_mode_,
                 last_adstack_publish_outcome_, last_max_reducer_cache_hits_, last_max_reducer_gpu_dispatches_,
                 __lt_us());
    std::fflush(stderr);
    // [P3⑤] Cumulative sizer-infrastructure ledger, every 2000 full-path launches.
    // Steady-state replayed workloads expect publish hit/miss ratios pinned after
    // warm-up and stall-pair counts flat; growth in flight = genuine size drift.
    static uint64_t n_sizer_stats_printed = 0;
    if (++n_sizer_stats_printed % 2000 == 0) {
      std::fprintf(stderr,
                   "[QD_SIZER_STATS] publish[none/hostres/hit/sizer]=%llu/%llu/%llu/%llu mr_hit=%llu mr_dispatch=%llu "
                   "stall_pairs=%llu\n",
                   (unsigned long long)sizer_publish_outcome_counts_[0],
                   (unsigned long long)sizer_publish_outcome_counts_[1],
                   (unsigned long long)sizer_publish_outcome_counts_[2],
                   (unsigned long long)sizer_publish_outcome_counts_[3],
                   (unsigned long long)max_reducer_cache_hits_total_,
                   (unsigned long long)max_reducer_gpu_dispatches_total_,
                   (unsigned long long)sizer_gpu_stall_pairs_total_);
      std::fflush(stderr);
    }
  }
}

// [P3③ QD_LAUNCH_REPLAY_FAST] ---- verified-replay fast path (see runtime.h contract) ----

bool GfxRuntime::replay_launch_fast_enabled() {
  static const bool on = [] {
    const char *v = std::getenv("QD_LAUNCH_REPLAY_FAST");
    return !(v != nullptr && std::string(v) == "0");
  }();
  return on;
}

bool GfxRuntime::replay_launch_debug_enabled() {
  static const bool on = std::getenv("QD_LAUNCH_REPLAY_DEBUG") != nullptr;
  return on;
}

bool GfxRuntime::replay_launch_adstack_enabled() {
  // [P3④ QD_LAUNCH_REPLAY_ADSTACK] Sub-gate of the replay fast path for the adstack
  // safe subset (plain allocas + stable AdStack* binds); "0" rolls back to the P3③
  // conservative refusal. Runtime-only caching, no codegen difference, so (like
  // QD_LAUNCH_REPLAY_FAST) it does not enter the compilation cache key.
  static const bool on = [] {
    const char *v = std::getenv("QD_LAUNCH_REPLAY_ADSTACK");
    return !(v != nullptr && std::string(v) == "0");
  }();
  return on;
}

bool GfxRuntime::replay_launch_kernel_eligible(const CompiledQuadrantsKernel *kernel) {
  // Refusal-reason counters (QD_LAUNCH_REPLAY_DEBUG prints them every 5000 checks).
  static uint64_t n_rets = 0, n_adstack = 0, n_other = 0, n_ok = 0, n_printed = 0;
  const bool dbg = replay_launch_debug_enabled();
  bool ok = true, adstack = false;
  if (kernel->get_ret_buffer_size() != 0) {
    ok = false;  // ret buffers are per-launch outputs; parking them across in-flight launches races
    if (dbg) n_rets++;
  }
  (void)dbg;
  static const bool args_forensic_on = [] {
    const char *v = std::getenv("QD_ARGS_FORENSIC");
    return v != nullptr && std::string(v) == "1";
  }();
  if (args_forensic_on) {
    return false;  // forensic mode requires per-launch encode snapshots
  }
  const bool adstack_subset = replay_launch_adstack_enabled();
  const auto &task_attribs = kernel->qd_kernel_attribs().tasks_attribs;
  for (const auto &attribs : task_attribs) {
    if (!attribs.ad_stack.max_reducer_specs.empty() || attribs.ad_stack.bound_expr.has_value()) {
      // Data-dependent per-launch reducers (read live device data to size the heap /
      // substitute SizeExpr trees) stay refused under the adstack subset too.
      ok = false;
      adstack = true;
    } else if (!adstack_subset && !attribs.ad_stack.allocas.empty()) {
      // [P3④] With QD_LAUNCH_REPLAY_ADSTACK=0, roll back to the P3③ conservative
      // refusal for every adstack-bearing task.
      ok = false;
      adstack = true;
    }
    if (attribs.task_type == OffloadedTaskType::listgen) {
      ok = false;  // per-launch listgen zero-fill
    }
    if (attribs.checkpoint_id >= 0) {
      ok = false;  // checkpoint gate / yield-check shaders + readback state
    }
    for (const auto &bind : attribs.buffer_binds) {
      switch (bind.buffer.type) {
        case BufferType::Root:
        case BufferType::GlobalTmps:
        case BufferType::Args:
        case BufferType::Rets:
        case BufferType::ListGen:
        case BufferType::ExtArr:
          break;  // stable / caller-arg bindings only
        case BufferType::AdStackOverflow:
        case BufferType::AdStackRowCounter:
        case BufferType::AdStackTaskRegistryId:
        case BufferType::AdStackHeapFloat:
        case BufferType::AdStackHeapInt:
        case BufferType::AdStackMetadata:
          // [P3④] Cacheable AdStack* bind family: runtime-resident buffers whose
          // identity is re-validated per replay (see replay_launch_validate) plus
          // parked per-task metadata uploads (byte-validated per replay). Only
          // reachable for adstack-subset kernels: bound_expr tasks (the sole source of
          // AdStackBoundRowCapacity binds) are refused above, so that bind type falls
          // to the default refusal branch.
          if (!adstack_subset) {
            ok = false;
            adstack = true;
          }
          break;
        default:
          ok = false;
          adstack = true;  // AdStackBoundRowCapacity and any future per-launch buffer
      }
    }
  }
  if (dbg) {
    if (ok) {
      n_ok++;
    } else {
      (adstack ? n_adstack : n_other)++;
    }
  }
  if (dbg && (n_rets + n_adstack + n_other + n_ok) % 5000 == 0 && n_printed < 4) {
    n_printed++;
    std::fprintf(stderr, "[QD_LAUNCH_REPLAY_ELIG] ok=%llu rets=%llu adstack=%llu other=%llu\n",
                 (unsigned long long)n_ok, (unsigned long long)n_rets, (unsigned long long)n_adstack,
                 (unsigned long long)n_other);
    std::fflush(stderr);
  }
  return ok;
}

bool GfxRuntime::replay_launch_validate(const ReplayLaunchEntry &entry, int launch_id,
                                        const LaunchContextBuilder &host_ctx) {
  static uint64_t v_id = 0, v_struct = 0, v_bytes = 0, v_map = 0;
  const bool dbg = replay_launch_debug_enabled();
  if (entry.launch_id != launch_id) {
    if (dbg) v_id++;
    return false;
  }
  if (host_ctx.resume_from_checkpoint != -1 || host_ctx.has_graph_do_while()) {
    if (dbg) v_struct++;
    return false;
  }
  // (a) typed-args byte identity: covers scalars, shapes, array sizes and the pointer
  //     slots as last substituted by a completed launch's blitter. Any user-side
  //     set_arg/set_struct_arg between replays changes these bytes.
  const size_t nbytes = entry.args_snapshot.size();
  if (nbytes != 0 && std::memcmp(host_ctx.arg_bytes(), entry.args_snapshot.data(), nbytes) != 0) {
    if (dbg) {
      v_bytes++;
      static uint64_t dumped = 0;
      if (dumped < 4) {
        dumped++;
        std::fprintf(stderr, "[QD_LAUNCH_REPLAY_MISS] bytes differ (n=%zu):", nbytes);
        const char *cur = host_ctx.arg_bytes();
        int shown = 0;
        for (size_t i = 0; i < nbytes && shown < 8; i++) {
          if (cur[i] != entry.args_snapshot[i]) {
            std::fprintf(stderr, " off=%zu cur=%02x snap=%02x", i, (unsigned char)cur[i],
                         (unsigned char)entry.args_snapshot[i]);
            shown++;
          }
        }
        std::fprintf(stderr, " (id=%llu struct=%llu bytes=%llu map=%llu) kernel=%s ctx=%p\n",
                     (unsigned long long)v_id, (unsigned long long)v_struct, (unsigned long long)v_bytes,
                     (unsigned long long)v_map,
                     (launch_id >= 0 && launch_id < (int)qd_kernels_.size())
                         ? qd_kernels_[launch_id]->qd_kernel_attribs().name.c_str()
                         : "?",
                     (const void *)&host_ctx);
        std::fflush(stderr);
      }
    }
    return false;
  }
  // (b) binding-handle identity: catches the memcmp blind spot of rebinding a
  //     same-shaped ndarray (identical shape ints, different DeviceAllocation object).
  if (host_ctx.array_ptrs.size() != entry.array_ptrs_snapshot.size() ||
      host_ctx.device_allocation_type.size() != entry.dev_alloc_type_snapshot.size()) {
    if (dbg) v_map++;
    return false;
  }
  for (const auto &kv : host_ctx.array_ptrs) {
    auto it = entry.array_ptrs_snapshot.find(kv.first);
    if (it == entry.array_ptrs_snapshot.end() || it->second != kv.second) {
      return false;
    }
  }
  for (const auto &kv : host_ctx.device_allocation_type) {
    auto it = entry.dev_alloc_type_snapshot.find(kv.first);
    if (it == entry.dev_alloc_type_snapshot.end() || it->second != kv.second) {
      return false;
    }
  }
  // (c) [P3④] adstack safe subset: parked per-task metadata buffers plus the
  //     runtime-resident adstack buffers must still be the exact objects the capture
  //     bound (grow-on-demand reallocs by any other launch invalidate the entry), and
  //     the metadata the full path would publish right now must be byte-identical to
  //     the parked snapshot (generation-counter drift via AdStackCache ⇒ miss).
  if (entry.ad_stack.publish_mode != 0) {
    const auto same = [](const DeviceAllocationUnique &cur, const DeviceAllocation &snap) {
      const bool cur_valid = cur != nullptr;
      const bool snap_valid = snap.device != nullptr;
      if (cur_valid != snap_valid) {
        return false;
      }
      return !cur_valid || *cur == snap;
    };
    if (!same(adstack_heap_buffer_float_, entry.ad_stack.heap_float) ||
        adstack_heap_buffer_float_size_ != entry.ad_stack.heap_float_size ||
        !same(adstack_heap_buffer_int_, entry.ad_stack.heap_int) ||
        adstack_heap_buffer_int_size_ != entry.ad_stack.heap_int_size ||
        !same(adstack_row_counter_buffer_, entry.ad_stack.row_counter) ||
        adstack_row_counter_buffer_size_ != entry.ad_stack.row_counter_size ||
        !same(adstack_task_registry_id_buffer_, entry.ad_stack.task_registry_id) ||
        adstack_task_registry_id_buffer_size_ != entry.ad_stack.task_registry_id_size ||
        !same(adstack_overflow_buffer_, entry.ad_stack.overflow)) {
      replay_adstack_buf_drift_++;
      return false;
    }
    const auto *kern = (launch_id >= 0 && launch_id < (int)qd_kernels_.size()) ? qd_kernels_[launch_id].get() : nullptr;
    if (kern == nullptr) {
      return false;
    }
    if (!replay_adstack_metadata_matches(entry, const_cast<LaunchContextBuilder &>(host_ctx),
                                         kern->qd_kernel_attribs().tasks_attribs, entry.ad_stack.publish_mode)) {
      replay_adstack_md_miss_++;
      return false;
    }
  }
  return true;
}

void GfxRuntime::replay_launch_dispatch(const ReplayLaunchEntry &entry, int launch_id, LaunchContextBuilder &host_ctx,
                                        CompiledQuadrantsKernel *kernel) {
  auto &__facc = LaunchPhaseAcc::get();
  const bool __facc_on = __facc.enabled;
  auto __f_now = [__facc_on] {
    return __facc_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  };
  auto __f_t0 = __f_now();
  const auto &task_attribs = kernel->qd_kernel_attribs().tasks_attribs;
  // (The adstack write-set bump already ran in launch_kernel's fast-path arming block,
  // before entry validation -- see the ordering note there.)
  for (const auto &kv : entry.any_arrays) {
    ndarrays_in_use_.insert(kv.second.alloc_id);
  }
  for (const auto &kv : entry.ext_array_grads) {
    ndarrays_in_use_.insert(kv.second.alloc_id);
  }
  auto __f_t1 = __f_now();
  if (__facc_on) __facc.fast_book += std::chrono::duration<double, std::micro>(__f_t1 - __f_t0).count();
  ensure_current_cmdlist();
  // [P3④] adstack-subset per-launch device/host side effects, re-emitted byte-for-byte
  // as the full path would have done:
  //   - AdStackRowCounter zero-fill + barrier (the full path clears at task 0's bind,
  //     every launch; the in-kernel LCA-block atomic claims start from 0 each launch);
  //   - AdStackTaskRegistryId slot rewrite (registry ids are stable per compiled kernel,
  //     but the buffer is shared, so the full path rewrites this kernel's slots before
  //     dispatch -- mirror it to keep device-visible bytes identical).
  if (entry.ad_stack.publish_mode != 0) {
    replay_adstack_hits_++;
    if (entry.ad_stack.needs_row_counter_clear && adstack_row_counter_buffer_) {
      current_cmdlist_->buffer_fill(adstack_row_counter_buffer_->get_ptr(0), kBufferSizeEntireSize, /*data=*/0);
      current_cmdlist_->buffer_barrier(*adstack_row_counter_buffer_);
    }
    if (adstack_task_registry_id_buffer_) {
      const size_t needed_bytes = std::max<size_t>(task_attribs.size(), 1) * sizeof(uint32_t);
      void *mapped = nullptr;
      if (device_->map_range(adstack_task_registry_id_buffer_->get_ptr(0), needed_bytes, &mapped) ==
          RhiResult::success) {
        uint32_t *slots = reinterpret_cast<uint32_t *>(mapped);
        for (size_t ti = 0; ti < task_attribs.size(); ++ti) {
          slots[ti] = task_attribs[ti].ad_stack.registry_id;
        }
        device_->unmap(*adstack_task_registry_id_buffer_);
      }
    }
  }
  const bool psb = device_->get_caps().get(DeviceCapability::spirv_has_physical_storage_buffer);
  for (size_t i = 0; i < task_attribs.size(); ++i) {
    auto vp = kernel->get_pipeline((int)i);
    current_cmdlist_->bind_pipeline(vp);
    RhiResult status = current_cmdlist_->bind_shader_resources(entry.per_task_bindings[i].get());
    QD_ERROR_IF(status != RhiResult::success, "Resource binding error : RhiResult({})", (int)status);
    if (psb) {
      for (const auto &kv : entry.any_arrays) {
        current_cmdlist_->track_physical_buffer(kv.second);
      }
      for (const auto &kv : entry.ext_array_grads) {
        current_cmdlist_->track_physical_buffer(kv.second);
      }
    }
    status = current_cmdlist_->dispatch(entry.per_task_group_x[i]);
    QD_ERROR_IF(status != RhiResult::success, "Dispatch error : RhiResult({})", (int)status);
    current_cmdlist_->memory_barrier();
  }
  if (__facc_on) __facc.fast_dispatch += std::chrono::duration<double, std::micro>(__f_now() - __f_t1).count();
  submit_current_cmdlist_if_timeout();
}

bool GfxRuntime::replay_launch_capture(int launch_id, LaunchContextBuilder &host_ctx,
                                       CompiledQuadrantsKernel *kernel,
                                       std::unique_ptr<DeviceAllocationGuard> &args_buffer,
                                       const std::unordered_map<int, DeviceAllocation> &any_arrays,
                                       const std::unordered_map<int, DeviceAllocation> &ext_array_grads,
                                       const std::vector<int> &per_task_group_x,
                                       const std::vector<PerTaskAdStackRuntime> &per_task_ad_stack,
                                       std::vector<DeviceAllocationUnique> &&pending_metadata_bufs) {
  if (!replay_launch_kernel_eligible(kernel)) {
    replay_ineligible_++;
    if (replay_launch_debug_enabled()) {
      static std::set<std::string> bad;
      if (bad.insert(kernel->qd_kernel_attribs().name).second && bad.size() <= 3) {
        std::fprintf(stderr, "[QD_LAUNCH_REPLAY_CAP] ineligible: %s\n", kernel->qd_kernel_attribs().name.c_str());
      }
    }
    return false;
  }
  // External host-array args (DevAllocType::kNone) mirror live host bytes per launch;
  // only ndarray args and ZERO-SIZED external arrays (empty numpy arrays, e.g. tendon /
  // flex channels on models without them -- the h2d blit and d2h readback both no-op on
  // size 0, and the 32-byte placeholder mirror has no data dependency) are byte-stable.
  for (const auto &kv : host_ctx.device_allocation_type) {
    if (kv.second != LaunchContextBuilder::DevAllocType::kNdarray &&
        host_ctx.array_runtime_sizes[kv.first] != 0) {
      replay_ineligible_++;
      return false;
    }
  }
  const auto &task_attribs = kernel->qd_kernel_attribs().tasks_attribs;
  // [P3④] Adstack safe subset: park the per-task metadata buffers this launch just
  // uploaded (the launch_kernel bind loop held them in `pending_metadata_bufs` instead
  // of retiring to ctx_buffers_) and snapshot the runtime-resident adstack buffers'
  // identity + the publish mode for per-replay validation. Kernels without adstack
  // tasks take none of this (publish_mode stays 0).
  const bool any_adstack_task =
      std::any_of(task_attribs.begin(), task_attribs.end(),
                  [](const spirv::TaskAttributes &t) { return !t.ad_stack.allocas.empty(); });
  size_t parked_md_bytes = 0;
  std::vector<size_t> md_bind_task_indices;
  if (any_adstack_task) {
    size_t n_md = 0;
    for (size_t ti = 0; ti < task_attribs.size(); ++ti) {
      for (const auto &bind : task_attribs[ti].buffer_binds) {
        if (bind.buffer.type == BufferType::AdStackMetadata) {
          md_bind_task_indices.push_back(ti);
          n_md++;
          break;
        }
      }
    }
    if (n_md != pending_metadata_bufs.size()) {
      return false;  // structural mismatch vs the bind loop's hold; retire below
    }
    for (size_t k = 0; k < n_md; ++k) {
      if (pending_metadata_bufs[k] == nullptr || per_task_ad_stack[md_bind_task_indices[k]].metadata.empty()) {
        return false;
      }
      parked_md_bytes += per_task_ad_stack[md_bind_task_indices[k]].metadata.size() * sizeof(uint32_t);
    }
  } else if (!pending_metadata_bufs.empty()) {
    return false;
  }
  // Bounded cache (RSS gate): entries are tiny (a few maps + one parked args buffer of
  // typically <1KB), but cap the count and total parked bytes anyway.
  constexpr size_t kMaxEntries = 4096;
  constexpr size_t kMaxParkedBytes = 64ull << 20;
  const size_t args_sz = kernel->get_args_buffer_size();
  if (replay_launch_cache_.size() >= kMaxEntries ||
      replay_launch_parked_bytes_ + args_sz + parked_md_bytes > kMaxParkedBytes) {
    return false;
  }
  ReplayLaunchEntry entry;
  entry.launch_id = launch_id;
  entry.args_size = args_sz;
  if (args_sz != 0) {
    // Snapshot AFTER the full path's encode: the blitter already baked the substituted
    // device pointers into the host arg buffer, so these are the exact bytes the parked
    // device buffer holds.
    const char *bytes = host_ctx.arg_bytes();
    entry.args_snapshot.assign(bytes, bytes + args_sz);
  }
  entry.any_arrays = any_arrays;
  entry.ext_array_grads = ext_array_grads;
  entry.per_task_group_x = per_task_group_x;
  entry.per_task_ad_stack = per_task_ad_stack;
  if (any_adstack_task) {
    ReplayAdStackState &ads = entry.ad_stack;
    ads.per_task_metadata_bufs.resize(task_attribs.size());  // value-init: all nullptr
    for (size_t k = 0; k < md_bind_task_indices.size(); ++k) {
      const size_t ti = md_bind_task_indices[k];
      ads.per_task_metadata_bufs[ti] = std::move(pending_metadata_bufs[k]);
    }
    for (size_t ti = 0; ti < task_attribs.size(); ++ti) {
      for (const auto &bind : task_attribs[ti].buffer_binds) {
        if (bind.buffer.type == BufferType::AdStackRowCounter && ti == 0) {
          // Match the full path exactly: the zero-fill is emitted while processing
          // task 0's binds (`if (i == 0)` inside the bind branch), so only a row-
          // counter bind ON TASK 0 triggers it.
          ads.needs_row_counter_clear = true;
        }
      }
    }
    if (adstack_heap_buffer_float_) {
      ads.heap_float = *adstack_heap_buffer_float_;
      ads.heap_float_size = adstack_heap_buffer_float_size_;
    }
    if (adstack_heap_buffer_int_) {
      ads.heap_int = *adstack_heap_buffer_int_;
      ads.heap_int_size = adstack_heap_buffer_int_size_;
    }
    if (adstack_row_counter_buffer_) {
      ads.row_counter = *adstack_row_counter_buffer_;
      ads.row_counter_size = adstack_row_counter_buffer_size_;
    }
    if (adstack_task_registry_id_buffer_) {
      ads.task_registry_id = *adstack_task_registry_id_buffer_;
      ads.task_registry_id_size = adstack_task_registry_id_buffer_size_;
    }
    if (adstack_overflow_buffer_) {
      ads.overflow = *adstack_overflow_buffer_;
    }
    // Mode mirrors the branch publish_adstack_metadata_spirv actually took this launch
    // (recorded in last_adstack_publish_mode_): 1 = host-resolvable host eval, 2 =
    // per-task cache hit / device sizer. Structural, so it stays valid across replays.
    ads.publish_mode = last_adstack_publish_mode_;
  }
  // Populate the per-task resource sets with the SAME bind walk the full path
  // performed this launch (eligibility already excluded listgen / checkpoint bind
  // types; the adstack subset's AdStack* binds are served from the parked metadata
  // buffers / the runtime-resident members snapshot above). Runs BEFORE the args
  // buffer is parked so the Args slot binds the live allocation.
  {
    entry.per_task_bindings.reserve(task_attribs.size());
    for (size_t ti = 0; ti < task_attribs.size(); ++ti) {
      const auto &attribs = task_attribs[ti];
      std::unique_ptr<ShaderResourceSet> bindings = device_->create_resource_set_unique();
      for (const auto &bind : attribs.buffer_binds) {
        if (bind.buffer.type == BufferType::ExtArr) {
          const auto &src = bind.buffer.is_grad ? ext_array_grads : any_arrays;
          auto it = src.find(bind.buffer.root_id);
          bindings->rw_buffer(bind.binding, it != src.end() ? it->second : kDeviceNullAllocation);
        } else if (bind.buffer.type == BufferType::Args) {
          bindings->buffer(bind.binding, args_buffer ? *args_buffer : kDeviceNullAllocation);
        } else if (bind.buffer.type == BufferType::Rets) {
          bindings->rw_buffer(bind.binding, kDeviceNullAllocation);  // unreachable: rets refuse eligibility
        } else if (bind.buffer.type == BufferType::AdStackMetadata) {
          // Parked per-task buffer (null unreachable: capture refused on mismatch above).
          bindings->rw_buffer(bind.binding, entry.ad_stack.per_task_metadata_bufs[ti]
                                                ? *entry.ad_stack.per_task_metadata_bufs[ti]
                                                : kDeviceNullAllocation);
        } else if (bind.buffer.type == BufferType::AdStackHeapFloat) {
          bindings->rw_buffer(bind.binding,
                              adstack_heap_buffer_float_ ? *adstack_heap_buffer_float_ : kDeviceNullAllocation);
        } else if (bind.buffer.type == BufferType::AdStackHeapInt) {
          bindings->rw_buffer(bind.binding,
                              adstack_heap_buffer_int_ ? *adstack_heap_buffer_int_ : kDeviceNullAllocation);
        } else if (bind.buffer.type == BufferType::AdStackRowCounter) {
          bindings->rw_buffer(bind.binding,
                              adstack_row_counter_buffer_ ? *adstack_row_counter_buffer_ : kDeviceNullAllocation);
        } else if (bind.buffer.type == BufferType::AdStackOverflow) {
          bindings->rw_buffer(bind.binding,
                              adstack_overflow_buffer_ ? *adstack_overflow_buffer_ : kDeviceNullAllocation);
        } else if (bind.buffer.type == BufferType::AdStackTaskRegistryId) {
          bindings->rw_buffer(bind.binding, adstack_task_registry_id_buffer_ ? *adstack_task_registry_id_buffer_
                                                                             : kDeviceNullAllocation);
        } else {
          DeviceAllocation *alloc = kernel->get_buffer_bind(bind.buffer);
          bindings->rw_buffer(bind.binding, alloc ? *alloc : kDeviceNullAllocation);
        }
      }
      entry.per_task_bindings.push_back(std::move(bindings));
    }
  }
  if (args_sz != 0) {
    entry.args_buf = std::move(args_buffer);  // parked: never enters ctx_buffers_ / R3b pool
    replay_launch_parked_bytes_ += args_sz;
  }
  replay_launch_parked_bytes_ += parked_md_bytes;
  entry.array_ptrs_snapshot = host_ctx.array_ptrs;
  entry.dev_alloc_type_snapshot = host_ctx.device_allocation_type;
  replay_launch_cache_[&host_ctx] = std::move(entry);
  return true;
}

void GfxRuntime::replay_launch_drop(const LaunchContextBuilder *ctx) {
  auto it = replay_launch_cache_.find(ctx);
  if (it == replay_launch_cache_.end()) {
    return;
  }
  if (it->second.args_buf) {
    replay_launch_parked_bytes_ -= it->second.args_size;
    // Deferred free at the next drain point; no pending-id so it is freed (not pooled).
    ctx_buffers_.push_back(std::move(it->second.args_buf));
  }
  for (size_t ti = 0; ti < it->second.ad_stack.per_task_metadata_bufs.size(); ++ti) {
    auto &md = it->second.ad_stack.per_task_metadata_bufs[ti];
    if (md) {
      replay_launch_parked_bytes_ -= it->second.per_task_ad_stack[ti].metadata.size() * sizeof(uint32_t);
      ctx_buffers_.push_back(std::move(md));
    }
  }
  replay_launch_cache_.erase(it);
}

// [island-ctx-resident] QD_ARGS_FORENSIC=1 member helpers. Protocol: launch_kernel
// hashes the args buffer after its last record-time write and stores (hash, marker) in
// args_forensic_; every later observation (pool fetch, drain-point harvest) re-hashes
// and reports a mismatch as a 'G' event -- an args buffer has no legitimate writer
// between record and drain, so any mismatch is a foreign write in the
// (encode, execution] window.
uint64_t GfxRuntime::args_forensic_hash(DeviceAllocation *alloc, size_t size) {
  void *mapped = nullptr;
  // NOTE: map (not map_range): a pooled buffer may be larger than the caller's logical
  // args size but the assert inside map_range would fire on any (size > memory.size())
  // mismatch; hashing reads at most 128 bytes of a Shared-mode buffer, which is mapped
  // contiguously in the unified address space.
  if (device_->map(*alloc, &mapped) != RhiResult::success) {
    return 0xdeadULL;
  }
  uint64_t h = 1469598103934665603ULL;
  const unsigned char *p = reinterpret_cast<const unsigned char *>(mapped);
  for (size_t i = 0; i < std::min(size, size_t{128}); ++i) {
    h = (h ^ p[i]) * 1099511628211ULL;
  }
  device_->unmap(*alloc);
  return h;
}

void GfxRuntime::args_forensic_verify(DeviceAllocation *alloc, size_t size, uint64_t launch_seq_marker,
                                       const char *where) {
  static const bool on = [] {
    const char *v = std::getenv("QD_ARGS_FORENSIC");
    return v != nullptr && std::string(v) == "1";
  }();
  if (!on || alloc == nullptr) return;
  uint64_t va = device_->get_memory_physical_pointer(*alloc);
  auto it = args_forensic_.find(va);
  if (it == args_forensic_.end()) return;
  if (it->second.alloc_id != alloc->alloc_id) return;  // VA recycled to a different buffer
  uint64_t now = args_forensic_hash(alloc, size);
  if (now != it->second.hash) {
    quadrants::lang::qd_alloc_log_emit('G', va, size, (void *)(uintptr_t)it->second.marker, now, it->second.hash);
    std::fprintf(stderr,
                 "[args_forensic] MISMATCH %s encode_marker=%llu observed_marker=%llu va=0x%llx encode_hash=0x%llx now=0x%llx\n",
                 where, (unsigned long long)it->second.marker, (unsigned long long)launch_seq_marker,
                 (unsigned long long)va, (unsigned long long)it->second.hash, (unsigned long long)now);
    // Hex dump of the first 64 bytes to identify the writer by content pattern.
    {
      void *mapped = nullptr;
      if (device_->map(*alloc, &mapped) == RhiResult::success) {
        const unsigned char *p = reinterpret_cast<const unsigned char *>(mapped);
        std::fprintf(stderr, "[args_forensic]   bytes0_32:");
        for (size_t i = 0; i < 32; ++i) std::fprintf(stderr, " %02x", p[i]);
        std::fprintf(stderr, "\n[args_forensic]   bytes32_64:");
        for (size_t i = 32; i < 64; ++i) std::fprintf(stderr, " %02x", p[i]);
        std::fprintf(stderr, "\n");
        device_->unmap(*alloc);
      }
    }
    std::fflush(stderr);
    // Re-baseline so the same foreign write is not re-reported at every observation.
    it->second.hash = now;
    it->second.marker = launch_seq_marker;
  }
}

int GfxRuntime::get_num_tasks(KernelHandle handle) const {
  auto *qd_kernel = qd_kernels_[handle.get_launch_id()].get();
  return int(qd_kernel->qd_kernel_attribs().tasks_attribs.size());
}

int GfxRuntime::get_task_graph_do_while_level_id(KernelHandle handle, int task_idx) const {
  auto *qd_kernel = qd_kernels_[handle.get_launch_id()].get();
  return qd_kernel->qd_kernel_attribs().tasks_attribs[task_idx].graph_do_while_level_id;
}

void GfxRuntime::buffer_copy(DevicePtr dst, DevicePtr src, size_t size) {
  ensure_current_cmdlist();
  current_cmdlist_->buffer_barrier(src);
  // Earlier kernels may have read or written the destination before this copy overwrites it.
  current_cmdlist_->buffer_barrier(dst);
  current_cmdlist_->buffer_copy(dst, src, size);
  current_cmdlist_->buffer_barrier(dst);
}

// [R3a] See `ext_mirror_cache_` in runtime.h for the pool design and its drain invariant.
void GfxRuntime::retire_ctx_buffers() {
  if (!ext_mirror_pending_ids_.empty()) {
    for (auto &buf : ctx_buffers_) {
      auto it = ext_mirror_pending_ids_.find(buf->alloc_id);
      if (it == ext_mirror_pending_ids_.end()) {
        continue;
      }
      const size_t size = it->second;
      ext_mirror_pending_ids_.erase(it);
      // Capacity policy: keep total pooled bytes under the cap, evicting largest-first
      // to make room; buffers bigger than the cap itself are freed, not pooled.
      if (size > kExtMirrorCacheCapBytes) {
        continue;
      }
      while (!ext_mirror_cache_.empty() && ext_mirror_cache_bytes_ + size > kExtMirrorCacheCapBytes) {
        auto victim = std::max_element(ext_mirror_cache_.begin(), ext_mirror_cache_.end(),
                                       [](const ExtMirrorCacheEntry &a, const ExtMirrorCacheEntry &b) {
                                         return a.size < b.size;
                                       });
        ext_mirror_cache_bytes_ -= victim->size;
        ext_mirror_cache_.erase(victim);
      }
      ext_mirror_cache_bytes_ += size;
      ext_mirror_cache_.push_back({std::move(buf), size});
    }
  }
  // Defensive: device allocators may recycle alloc_ids after a free, so a stale pending
  // entry must never survive a harvest generation (it would misclassify a future
  // non-mirror ctx_buffer as a mirror).
  ext_mirror_pending_ids_.clear();

  // [R3b] Recycle parked args/ret buffers into the pool (same drain invariant as R3a).
  // NOTE: the mirror branch above std::moves entries out of `ctx_buffers_`, leaving
  // null unique_ptrs behind -- skip them.
  for (auto &buf : ctx_buffers_) {
    if (!buf) {
      continue;
    }
    auto it = args_pending_ids_.find(buf->alloc_id);
    if (it == args_pending_ids_.end()) {
      continue;
    }
    const size_t size = it->second;
    args_pending_ids_.erase(it);
    // [island-ctx-resident] Post-drain integrity check: the stream has drained, so a
    // mismatch vs the encode-time snapshot is a foreign write that landed inside the
    // (record, execution] window of the launch that encoded this buffer.
    args_forensic_verify(buf.get(), size, 0, "harvest");
    if (size > kArgsBufCacheCapBytes) {
      args_forensic_.erase(device_->get_memory_physical_pointer(*buf));
      continue;
    }
    while (!args_buf_cache_.empty() && args_buf_cache_bytes_ + size > kArgsBufCacheCapBytes) {
      auto victim = std::max_element(args_buf_cache_.begin(), args_buf_cache_.end(),
                                     [](const ArgsBufCacheEntry &a, const ArgsBufCacheEntry &b) {
                                       return a.size < b.size;
                                     });
      args_buf_cache_bytes_ -= victim->size;
      // [island-ctx-resident] Evicted buffers are freed; drop the forensic baseline so a
      // recycled VA (likely an ndarray that kernels legitimately write) is not reported.
      if (!args_forensic_.empty()) {
        args_forensic_.erase(device_->get_memory_physical_pointer(*victim->buf));
      }
      args_buf_cache_.erase(victim);
    }
    args_buf_cache_bytes_ += size;
    args_buf_cache_.push_back({std::move(buf), size});
  }
  args_pending_ids_.clear();
  ctx_buffers_.clear();
}

void GfxRuntime::synchronize() {
  flush();
  device_->wait_idle();
  // Profiler support
  if (profiler_) {
    device_->profiler_sync();
    auto sampled_records = device_->profiler_flush_sampled_time();
    for (auto &record : sampled_records) {
      profiler_->insert_record(record.first, record.second);
    }
  }
  // `wait_idle()` above drained the stream: mirrors parked in `ctx_buffers_` are
  // GPU-idle, so recycle them into the R3a pool instead of freeing.
  retire_ctx_buffers();
  ndarrays_in_use_.clear();
  pending_launches_since_sync_ = 0;
  // Async adstack-overflow report: every launch in this sync window that overflowed wrote a non-zero sentinel into the
  // shared flag buffer. Read it now, raise if any kernel overflowed, and zero it so the next sync window starts clean.
  // This mirrors the CUDA async-error pattern: the error surfaces on the next synchronize() rather than per launch. The
  // map() here must stay after the `wait_idle()` above; otherwise a future refactor could reorder and we would race
  // against pending GPU writes.
  if (adstack_overflow_buffer_ && !finalizing_) {
    uint32_t flag_val = 0;
    uint32_t task_id_val = 0;
    void *mapped = nullptr;
    QD_ASSERT(device_->map(*adstack_overflow_buffer_, &mapped) == RhiResult::success);
    auto *slots = reinterpret_cast<uint32_t *>(mapped);
    flag_val = slots[0];
    task_id_val = slots[1];
    // S1a diagnostics (QD_DEBUG_ADSTACK): slots 2/3 are host-owned canaries (launch sequence + magic).
    // Kernels only ever write slots 0/1; slot 2/3 changing between polls proves an external write to
    // this buffer's memory, and the seq mismatch brackets exactly which poll window it happened in.
    static const bool adstack_poll_trace = std::getenv("QD_DEBUG_ADSTACK") != nullptr;
    static uint64_t adstack_poll_seq = 0;
    static uint32_t adstack_poll_last_seq = 0;
    bool canary_ok = true;
    if (adstack_poll_trace) {
      constexpr uint32_t kCanaryMagic = 0xAD57ACC7u;
      canary_ok = (slots[3] == kCanaryMagic) && (slots[2] == adstack_poll_last_seq);
      // S1: 首轮 poll 前槽位尚为 buffer_fill 零, canary 必然未写 —— 首轮失败为良性, 标注 first=1。
      bool first_poll = adstack_poll_seq == 0;
      std::fprintf(stderr,
                   "[adstack_flag] poll#%llu first=%d seq_ok=%s slot0=%u slot1=%u canary=%s "
                   "slot2=%u flaggpu=%llu\n",
                   (unsigned long long)adstack_poll_seq, first_poll ? 1 : 0, canary_ok ? "y" : "NO", flag_val,
                   task_id_val, slots[3] == kCanaryMagic ? "y" : "NO", slots[2],
                   (unsigned long long)device_->get_memory_physical_pointer(*adstack_overflow_buffer_));
      std::fflush(stderr);
      slots[2] = static_cast<uint32_t>((adstack_poll_seq + 1) & 0xffffffffu);
      slots[3] = kCanaryMagic;
      adstack_poll_last_seq = slots[2];
      adstack_poll_seq += 1;
    }
    if (flag_val != 0) {
      slots[0] = 0;
      slots[1] = 0;
    }
    device_->unmap(*adstack_overflow_buffer_);
    (void)canary_ok;
    // UINT32_MAX is the dedicated sentinel the codegen-emitted defense-in-depth bounds check at the float Lowest
    // Common Ancestor (LCA) block writes via OpAtomicUMax when `claimed_row >= bound_row_capacity` for a captured
    // `bound_expr`. The bound is the exact reducer count (see `adstack_bound_reducer_launch.cpp`), so on a correct
    // codegen this branch is never taken; reaching it indicates the reducer's count diverged from the main pass's
    // actual LCA-block-reaching thread count - an internal-consistency bug, not a user-recoverable condition. Surface
    // a distinct actionable diagnostic so the failure is attributable to this exact mechanism rather than getting
    // confused with the per-stack `stack_id+1` overflow signal below (whose sentinel range tops out at `num_ad_stacks`
    // and cannot collide with UINT32_MAX in any realistic kernel).
    QD_ERROR_IF(flag_val == std::numeric_limits<uint32_t>::max(),
                "Internal: static-IR-bound sparse-adstack-heap reducer count diverged from main pass's actual "
                "LCA-block claim count. The bound is supposed to be exact by construction; reaching this signal "
                "means the reducer and the main pass observed different threads passing the captured gating "
                "predicate. File a bug with the kernel IR via `QD_DUMP_IR=1` and a minimal repro.");
    if (flag_val != 0) {
      Program *prog = (program_impl_ != nullptr) ? program_impl_->program : nullptr;
      std::string diagnostic;
      if (prog != nullptr) {
        auto diag = prog->adstack_cache().diagnose_adstack_overflow(task_id_val);
        diagnostic = std::move(diag.message);
        // See `LlvmRuntimeExecutor::check_adstack_overflow` for the rationale; only invalidate when the sizer rerun
        // confirmed a stale cache (DLPack-bypass) so a Quadrants pre-pass bug is not silently masked.
        if (diag.confirmed_invalid_cache) {
          prog->adstack_cache().invalidate_all_per_task();
        }
      }
      throw QuadrantsAssertionError(
          fmt::format("Adstack overflow: a reverse-mode autodiff kernel pushed more elements than the adstack "
                      "capacity allows. Raised at the next Quadrants Python entry rather than at the offending "
                      "kernel launch. Offending adstack index within the task: {}.\n{}",
                      flag_val - 1, diagnostic));
    }
  }
  fflush(stdout);
}

// A1 (metal launch model): on Metal the per-launch args/ret buffers are released at flush() instead of being
// parked until synchronize(), and the kMaxPendingLaunches valve commits instead of draining. Both rely on the
// standard MTLCommandBuffer retaining the resources its commands reference until completion. QD_METAL_RETAINED_FLUSH=1
// restores the pre-S2 default for bisecting.
//
// perf/adstack-sizer S2 DEFAULT FLIP (0 = safe park-until-drain model): the flush-time release is implicated as the
// trigger of the intermittent spurious `Adstack overflow` raises on the humanoid nw=64 T=3 metal arm. Evidence
// (QD_DEBUG_ADSTACK canary + poll trace, this line): the 2-slot overflow flag buffer gets an 8-16B foreign write
// whose content is GPU virtual addresses (slot0/slot1 = one u64 pointer with high word 0x100 across two independent
// events; the same event also clobbers slots 2/3, which no kernel writes by design), landing in the launch window of
// a plain forward-step kernel with no adstack tasks; flag values (422911 / 217855) exceed every task's alloca count
// (max 254) and the recorded task id (0x100) does not resolve in the sizing registry. With the retained-flush release
// active the corruption fires in ~40-60% of rounds; with the park-until-drain model (QD_METAL_RETAINED_FLUSH=0) 10/10
// rounds are clean. The retained-flush path is believed to recycle a buffer that in-flight command buffers still
// reference (MTLBuffer object lifetime is retained, but host-side mapping/slot reuse is not serialized against
// completion); the precise recycling site is not yet pinned - the default flips to the safe model here and the fast
// path stays available opt-in for bisecting/perf work.
static bool metal_retained_flush(const ProgramImpl *program_impl) {
  // Q2 (perf/island-ctx-resident, §九十六 残留收尾): DEFAULT FLIP 0 -> 1. The retained
  // fast path replaces the per-33-launch safety-valve GPU drain with a plain flush
  // (measured fwd 3.10 -> 2.63 ms/step at pendula nw=64 T=3 = 1.18x, metal_fwd/mjx_fwd
  // 1.81-1.84). The historical blocker -- the island ~1/30 silent wrong-physics residual
  // traced to the S2 release-at-flush recycling per-launch ctx buffers into the
  // stale-args replay window (see metal_retained_park_ctx) -- is closed by parking those
  // buffers until the drain-point harvest, verified by the island idempotency probe
  // (30 trials x 10 rounds zero failures under flush=1), flex trajectory 5 rounds x 2
  // clean, and the AD canary 10/10 x 3 (max_err 1.19e-07). QD_METAL_RETAINED_FLUSH=0
  // restores the drain-per-valve model bit-for-bit (rollback valve).
  static const bool enabled = [] {
    const char *v = std::getenv("QD_METAL_RETAINED_FLUSH");
    return v == nullptr || std::string(v) != "0";  // default on; =0 = rollback
  }();
  return enabled && program_impl != nullptr && program_impl->config != nullptr &&
         program_impl->config->arch == Arch::metal;
}

// [island-ctx-resident] QD_METAL_RETAINED_PARK_CTX (default 1; =0 restores the S2
// release-at-flush model bit-for-bit). Under flush=1 the S2 drop releases each launch's
// per-launch ctx args/ret/metadata buffers into the deferred-free chain at every flush;
// those frees fire at cmdbuf-completion handlers, and the freed VAs/slots recycle back
// into the allocator while stale holders (the §九十六 / §七十二 P0 stale-args replay
// channel, confirmed by QD_ARGS_FORENSIC) re-write old recorded-args bytes through the
// recycled identities. When a replay lands inside a live launch's (record, execution]
// window the kernel reads corrupted pointers/scalars -- the island ~1/30 residual
// (nefc transiently 0 / efc_type garbage, post-hoc buffers clean). Parking the ctx
// buffers until the drain-point harvest (`retire_ctx_buffers`, only reachable after the
// stream has drained) keeps them out of the mid-window free/recycle churn entirely --
// the same buffer lifecycle that flush=0 (park-until-drain) runs clean under, while
// retaining flush=1's no-per-flush-drain submit model (the perf point of the fast path).
// Memory cost: ctx_buffers_ grows by (launches-between-drains x per-launch ctx bytes)
// and is capped by the R3b/R3a pool harvest at the next drain.
static bool metal_retained_park_ctx() {
  static const bool enabled = [] {
    const char *v = std::getenv("QD_METAL_RETAINED_PARK_CTX");
    return v == nullptr || std::string(v) != "0";  // default on; =0 = S2 drop restored
  }();
  return enabled;
}

// S1 取证: 'R' 事件发射经 rhi/alloc_log_hook.h 的注册钩子(Metal RHI 在 QD_ALLOC_LOG 门下
// 注册; 未注册/无 QD_ALLOC_LOG = no-op)。与 Metal 侧 A/D/S/F 事件同一 seq-时间流。
static inline void qd_rt_log(char kind, uint64_t gpu_addr, size_t size, void *slot_id) {
  quadrants::lang::qd_alloc_log_emit(kind, (unsigned long long)gpu_addr, (unsigned long long)size, slot_id);
}

StreamSemaphore GfxRuntime::flush() {
  StreamSemaphore sema;
  if (current_cmdlist_) {
    static const bool retained_unsafe = [] {
      const char *v = std::getenv("QD_METAL_RETAINED_FLUSH_UNSAFE");
      return v != nullptr && std::string(v) == "1";
    }();
    const bool retained = metal_retained_flush(program_impl_);
    std::vector<std::unique_ptr<DeviceAllocationGuard>> keep;
    // S2 (perf/flush-serialize): release the per-launch args/ret/metadata/grad buffers
    // BEFORE submit, so the frees drained inside MetalStream::submit attach to the
    // completion handler of the very command buffer that references them. The post-submit
    // drop (pre-S2 behavior, kept behind QD_METAL_RETAINED_FLUSH_UNSAFE=1) released them
    // into the window between submit N and submit N+1, i.e. their recycling was ordered
    // only against the NEXT submit -- the ordering that the humanoid nw=64 repro shows to
    // be unsound (deterministic GPU-side corruption/hang at the same launch with
    // RETAINED_FLUSH=1, clean 3/3 with the safe park-until-drain model). Ext-array mirrors
    // stay parked either way (R3a pool inputs; reuse needs GPU idle).
    if (retained && !retained_unsafe && !metal_retained_park_ctx()) {
      for (auto &buf : ctx_buffers_) {
        if (ext_mirror_pending_ids_.count(buf->alloc_id)) {
          keep.push_back(std::move(buf));
          continue;
        }
        // S1 取证(QD_ALLOC_LOG 非空时生效): 'R' = retained-flush 期被丢弃的 ctx buffer
        // (args/ret/metadata/adstack-heap 旧代/ext-grad mirror)。gpuAddress + alloc_id
        // 落入与 QD_ALLOC_LOG 相同的有序流, 可与旗值/新分配地址对账钉死复用点。
        if (std::getenv("QD_ALLOC_LOG") != nullptr) {
          qd_rt_log('R', device_->get_memory_physical_pointer(*buf), 0, (void *)buf->alloc_id);
        }
        // [island-ctx-resident] Dropped buffers are freed at cmdbuf completion; retire the
        // forensic baseline so a recycled VA is not misreported later.
        if (!args_forensic_.empty()) {
          args_forensic_.erase(device_->get_memory_physical_pointer(*buf));
        }
      }
      ctx_buffers_.swap(keep);
    }
    sema = device_->get_compute_stream()->submit(current_cmdlist_.get());
    current_cmdlist_ = nullptr;
    // Do NOT clear ctx_buffers_ here: submit() returns as soon as the cmdlist is queued, not when the GPU has finished
    // executing. The deferred-free buffers in ctx_buffers_ (e.g. the old adstack heap buffer left over after a
    // grow-on-demand resize) may still be referenced by commands in flight. Only `synchronize()` clears the vector,
    // after `wait_idle()` has drained the stream.
    //
    // Metal exception: a standard (retained-references) MTLCommandBuffer holds every resource its encoded commands
    // reference until it completes, so dropping our DeviceAllocationGuard here only drops *our* reference -- the
    // MTLBuffer stays alive for the in-flight work. Releasing the per-launch args/ret buffers at submit time keeps
    // host-side state bounded without the drain the valve below used to force. Ext-array mirrors are kept parked:
    // the R3a pool recycles them for reuse, and reuse (unlike release) does need the GPU to be idle.
    //
    // UNSAFE 对照路径(QD_METAL_RETAINED_FLUSH_UNSAFE=1, 逐字回 pre-S2): submit 后再 drop,
    // frees 只挂到下一次提交的完成 handler 上 —— 即复现损坏的时序, 供 A/B 对照。
    if (retained && retained_unsafe) {
      for (auto &buf : ctx_buffers_) {
        if (ext_mirror_pending_ids_.count(buf->alloc_id)) {
          keep.push_back(std::move(buf));
          continue;
        }
        if (std::getenv("QD_ALLOC_LOG") != nullptr) {
          qd_rt_log('R', device_->get_memory_physical_pointer(*buf), 0, (void *)buf->alloc_id);
        }
      }
      ctx_buffers_.swap(keep);
    }
  } else {
    auto [cmdlist, res] = device_->get_compute_stream()->new_command_list_unique();
    QD_ASSERT(res == RhiResult::success);
    cmdlist->memory_barrier();
    sema = device_->get_compute_stream()->submit(cmdlist.get());
  }
  return sema;
}

Device *GfxRuntime::get_ti_device() const {
  return device_;
}

void GfxRuntime::ensure_current_cmdlist() {
  // Create new command list if current one is nullptr
  if (!current_cmdlist_) {
    current_cmdlist_pending_since_ = high_res_clock::now();
    auto [cmdlist, res] = device_->get_compute_stream()->new_command_list_unique();
    QD_ASSERT(res == RhiResult::success);
    current_cmdlist_ = std::move(cmdlist);
  }
}

void GfxRuntime::submit_current_cmdlist_if_timeout() {
  // If we have accumulated some work but does not require sync and if the accumulated cmdlist has been pending for some
  // time launch the cmdlist to start processing. When the MTLCommandQueue is shared with another framework, the cmdbuf
  // must reach the queue before any external op is enqueued for Metal's same-queue FIFO scheduling to order them, so
  // commit every launch unconditionally instead of waiting for the staleness threshold.
  if (current_cmdlist_) {
    static const int gpu_time_mode = std::getenv("QD_GPU_TIME") != nullptr ? std::atoi(std::getenv("QD_GPU_TIME")) : 0;
    bool force_flush = gpu_time_mode >= 2 ||
                       (program_impl_ != nullptr && program_impl_->config != nullptr &&
                        program_impl_->config->external_metal_command_queue != 0);
    constexpr uint64_t max_pending_time = 2000;  // 2000us = 2ms
    auto duration = high_res_clock::now() - current_cmdlist_pending_since_;
    if (force_flush || std::chrono::duration_cast<std::chrono::microseconds>(duration).count() > max_pending_time) {
      flush();
    }
  }
  // Safety valve against unbounded GPU-side tracking growth on tight kernel-launch loops without any
  // intervening Python-side observable (host readback, `to_numpy`, field get, ...). Normally every
  // Quadrants workload touches such an observable between launches and the implicit `synchronize()` those
  // paths trigger drains the queue. `VulkanStream::submit` pushes every submitted cmdbuffer into
  // `submitted_cmdbuffers_` with a fence; the vector is only cleared on `command_sync()` (i.e. `wait_idle`
  // -> `synchronize()`). Workloads that just push kernels and then read the final state at the end
  // (MPM88, iterative simulations) accumulate one deferred-free batch per flush and can reach hundreds of
  // live fences and cmdbuffers, at which point MoltenVK's encoder state tracker SIGSEGVs inside
  // `MVKCommandEncoder::encodeCommands` (the failure mode was a clean SIGSEGV on repeated launches of the
  // 3-task MPM88 substep kernel). Forcing a drain every `kMaxPendingLaunches` launches keeps the queue
  // bounded; the threshold is large enough that typical workloads (which already touch a host observable
  // every iteration) never reach it, so the periodic `wait_idle` does not become a measurable stall. A
  // non-blocking polling variant that checks individual fences via `vkGetFenceStatus` would retire sets as
  // they complete without blocking, but that requires an RHI public-surface change (`bool is_signaled()
  // const` on `StreamSemaphoreObject` and per-backend implementations) and the motivating workload only
  // needs a coarse-grained drain, not per-fence polling.
  constexpr size_t kMaxPendingLaunches = 32;
  pending_launches_since_sync_ += 1;
  if (pending_launches_since_sync_ > kMaxPendingLaunches) {
    if (metal_retained_flush(program_impl_)) {
      // Metal has no MoltenVK encoder tracker to protect, `MetalStream::submit` retires completed cmdbufs on every
      // submit, and flush() already released the args/ret buffers of the submitted cmdlist -- so a plain commit
      // bounds host-side state. The old `synchronize()` here drained the GPU every ~33 launches, which serialized
      // host and GPU (measured: 0.5-1.3 ms per drain even for trivial kernels, ~4 drains per mujoqo step).
      flush();
      pending_launches_since_sync_ = 0;
      // Only ext-array mirrors are still parked (R3a pool inputs). Workloads that stream external arrays without
      // ever touching a host observable could still grow that list; keep the coarse drain as a far backstop.
      // [island-ctx-resident] Under QD_METAL_RETAINED_PARK_CTX the per-launch ctx args/ret/metadata buffers
      // stay parked here too (see metal_retained_park_ctx) -- a 1024-entry cap would force a real drain
      // mid-cycle on launch-dense workloads (fwd ~645 launches x 2-3 ctx bufs > 1024) and give back the
      // fast path's whole point. Parked bytes are small (per-launch ctx buffers are 112B-1.4KB; 4096
      // entries ~= 0.5-6 MB) and every host observable (to_numpy / field get) drains and harvests the
      // list into the capped R3b pool, so 4096 bounds the growth without a GPU drain in practice.
      const size_t kMaxParkedCtxBuffers = metal_retained_park_ctx() ? size_t{4096} : size_t{1024};
      if (ctx_buffers_.size() > kMaxParkedCtxBuffers) {
        synchronize();
      }
    } else {
      synchronize();
    }
  }
}

void GfxRuntime::init_nonroot_buffers() {
  {
    Device::AllocParams params{kGtmpBufferSize,
                               /*host_write=*/false, /*host_read=*/false,
                               /*export_sharing=*/false, AllocUsage::Storage};
#ifdef __APPLE__
    // MoltenVK hang: VMA-backed 1MB+32MB DEVICE_LOCAL STORAGE+BDA churn under per-cycle device recreate; plain
    // vkAllocateMemory of the same sizes does not hang (standalone repro).
    params.bypass_pooled_allocator = true;
#endif
    auto [buf, res] = device_->allocate_memory_unique(params);
    QD_ASSERT_INFO(res == RhiResult::success, "gtmp allocation failed");
    global_tmps_buffer_ = std::move(buf);
  }

  {
    Device::AllocParams params{kListGenBufferSize,
                               /*host_write=*/false, /*host_read=*/false,
                               /*export_sharing=*/false, AllocUsage::Storage};
#ifdef __APPLE__
    params.bypass_pooled_allocator = true;
#endif
    auto [buf, res] = device_->allocate_memory_unique(params);
    QD_ASSERT_INFO(res == RhiResult::success, "listgen allocation failed");
    listgen_buffer_ = std::move(buf);
  }

  // Need to zero fill the buffers, otherwise there could be NaN.
  Stream *stream = device_->get_compute_stream();
  auto [cmdlist, res] = device_->get_compute_stream()->new_command_list_unique();
  QD_ASSERT(res == RhiResult::success);

  cmdlist->buffer_fill(global_tmps_buffer_->get_ptr(0), kBufferSizeEntireSize,
                       /*data=*/0);
  cmdlist->buffer_fill(listgen_buffer_->get_ptr(0), kBufferSizeEntireSize,
                       /*data=*/0);
  stream->submit_synced(cmdlist.get());

  // The RNG shader reads its seed from u32 element 1024 of this buffer.
  // Metal can't buffer_fill nonzero values, so upload instead.
  if (program_impl_ != nullptr && program_impl_->config != nullptr) {
    const uint32_t rand_seed_state = static_cast<uint32_t>(program_impl_->config->random_seed) * 1048391u;
    DevicePtr rand_state_ptr = global_tmps_buffer_->get_ptr(sizeof(uint32_t) * 1024);
    const void *rand_seed_data = &rand_seed_state;
    size_t rand_seed_size = sizeof(rand_seed_state);
    RhiResult upload_res = device_->upload_data(&rand_state_ptr, &rand_seed_data, &rand_seed_size);
    QD_ASSERT_INFO(upload_res == RhiResult::success, "failed to upload random seed to gtmp buffer");
  }
}

void GfxRuntime::add_root_buffer(size_t root_buffer_size) {
  if (root_buffer_size == 0) {
    root_buffer_size = 4;  // there might be empty roots
  }
  // P2 resident_class: root buffer 为 launch 间常驻对象(args 根结构); >1MB 的超限分配在
  // Metal 侧自动回退常规分配(metal_device.mm), 行为与旧版一致。
  auto [new_buffer, res_buffer] = device_->allocate_memory_unique({root_buffer_size,
                                                                   /*host_write=*/false, /*host_read=*/false,
                                                                   /*export_sharing=*/false, AllocUsage::Storage,
                                                                   /*bypass_pooled_allocator=*/false,
                                                                   /*resident_class=*/true});
  QD_ASSERT_INFO(res_buffer == RhiResult::success, "Failed to allocate root buffer");
  Stream *stream = device_->get_compute_stream();
  auto [cmdlist, res_cmdlist] = device_->get_compute_stream()->new_command_list_unique();
  QD_ASSERT(res_cmdlist == RhiResult::success);
  cmdlist->buffer_fill(new_buffer->get_ptr(0), kBufferSizeEntireSize,
                       /*data=*/0);
  stream->submit_synced(cmdlist.get());
  root_buffers_.push_back(std::move(new_buffer));
  // cache the root buffer size
  root_buffers_size_map_[root_buffers_.back().get()] = root_buffer_size;
}

DeviceAllocation *GfxRuntime::get_root_buffer(int id) const {
  if (id >= root_buffers_.size()) {
    QD_ERROR("root buffer id {} not found", id);
  }
  return root_buffers_[id].get();
}

size_t GfxRuntime::get_root_buffer_size(int id) const {
  auto it = root_buffers_size_map_.find(root_buffers_[id].get());
  if (id >= root_buffers_.size() || it == root_buffers_size_map_.end()) {
    QD_ERROR("root buffer id {} not found", id);
  }
  return it->second;
}

void GfxRuntime::enqueue_compute_op_lambda(std::function<void(Device *device, CommandList *cmdlist)> op,
                                           const std::vector<ComputeOpImageRef> &image_refs) {
  for (const auto &ref : image_refs) {
    QD_ASSERT(last_image_layouts_.find(ref.image.alloc_id) != last_image_layouts_.end());
  }

  ensure_current_cmdlist();
  op(device_, current_cmdlist_.get());

  for (const auto &ref : image_refs) {
    last_image_layouts_[ref.image.alloc_id] = ref.final_layout;
  }
}

GfxRuntime::RegisterParams run_codegen(Kernel *kernel,
                                       Arch arch,
                                       const DeviceCapabilityConfig &caps,
                                       const std::vector<CompiledSNodeStructs> &compiled_structs,
                                       const CompileConfig &compile_config) {
  const auto id = Program::get_kernel_id();
  const auto quadrants_kernel_name(fmt::format("{}_k{:04d}_vk", kernel->name, id));
  QD_TRACE("VK codegen for Quadrants kernel={}", quadrants_kernel_name);
  spirv::KernelCodegen::Params params;
  params.qd_kernel_name = quadrants_kernel_name;
  params.kernel = kernel;
  params.ir_root = kernel->ir.get();
  params.compiled_structs = compiled_structs;
  params.arch = arch;
  params.caps = caps;
  params.enable_spv_opt = compile_config.external_optimization_level > 0;
  params.compile_config = &compile_config;
  spirv::KernelCodegen codegen(params);
  GfxRuntime::RegisterParams res;
  codegen.run(res.kernel_attribs, res.task_spirv_source_codes);
  res.num_snode_trees = compiled_structs.size();
  return res;
}

std::pair<const lang::StructType *, size_t> GfxRuntime::get_struct_type_with_data_layout(const lang::StructType *old_ty,
                                                                                         const std::string &layout) {
  auto [new_ty, size, align] = get_struct_type_with_data_layout_impl(old_ty, layout);
  return {new_ty, size};
}

std::tuple<const lang::StructType *, size_t, size_t> GfxRuntime::get_struct_type_with_data_layout_impl(
    const lang::StructType *old_ty,
    const std::string &layout) {
  QD_TRACE("get_struct_type_with_data_layout: {}", layout);
  QD_ASSERT(layout.size() == 2);
  auto is_430 = layout[0] == '4';
  auto has_buffer_ptr = layout[1] == 'b';
  auto members = old_ty->elements();
  size_t bytes = 0;
  size_t align = 0;
  for (int i = 0; i < members.size(); i++) {
    auto &member = members[i];
    size_t member_align;
    size_t member_size;
    if (auto struct_type = member.type->cast<lang::StructType>()) {
      auto [new_ty, size, member_align_] = get_struct_type_with_data_layout_impl(struct_type, layout);
      members[i].type = new_ty;
      member_align = member_align_;
      member_size = size;
    } else if (auto tensor_type = member.type->cast<lang::TensorType>()) {
      size_t element_size = data_type_size_gfx(tensor_type->get_element_type());
      size_t num_elements = tensor_type->get_num_elements();
      if (!is_430) {
        if (num_elements == 2) {
          member_align = element_size * 2;
        } else {
          member_align = element_size * 4;
        }
        member_size = member_align;
      } else {
        member_align = element_size;
        member_size = tensor_type->get_num_elements() * element_size;
      }
    } else if (auto pointer_type = member.type->cast<PointerType>()) {
      if (has_buffer_ptr) {
        member_size = sizeof(uint64_t);
        member_align = member_size;
      } else {
        // Use u32 as placeholder
        member_size = sizeof(uint32_t);
        member_align = member_size;
      }
    } else {
      QD_ASSERT(member.type->is<PrimitiveType>());
      member_size = data_type_size_gfx(member.type);
      member_align = member_size;
    }
    bytes = align_up(bytes, member_align);
    members[i].offset = bytes;
    bytes += member_size;
    align = std::max(align, member_align);
  }

  if (!is_430) {
    align = align_up(align, sizeof(float) * 4);
    bytes = align_up(bytes, 4 * sizeof(float));
  }
  QD_TRACE("  total_bytes={}", bytes);
  return {TypeFactory::get_instance().get_struct_type(members, layout)->as<lang::StructType>(), bytes, align};
}

}  // namespace gfx
}  // namespace quadrants::lang
