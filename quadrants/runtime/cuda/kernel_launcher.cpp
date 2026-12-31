#include <map>

#include <cstring>
#include "llvm/IR/Constants.h"
#include "quadrants/runtime/cuda/kernel_launcher.h"
#include "quadrants/runtime/cuda/cuda_utils.h"
#include "quadrants/rhi/cuda/cuda_context.h"
#include "quadrants/rhi/common/host_memory_pool.h"
#include "quadrants/rhi/cuda/cuda_driver.h"
#include "quadrants/rhi/cuda/cuda_stream_pin.h"
#include "quadrants/runtime/llvm/llvm_runtime_executor.h"
#include "quadrants/runtime/cuda/jit_cuda.h"
#include "quadrants/program/adstack_size_expr_eval.h"
#include "quadrants/program/graph_do_while_driver.h"
#include "quadrants/program/program.h"

#include <vector>
#include <optional>
#include <limits>
#include <algorithm>
#include <unordered_map>
#include <mutex>

namespace quadrants::lang {
namespace cuda {

namespace {

// SPIR-V's `generate_struct_for_kernel` dispatches at most 65536 threads (`advisory_total_num_threads = 65536`, see
// `quadrants/codegen/spirv/spirv_codegen.cpp`) and grid-strides over the full element list inside the kernel body. The
// CUDA / AMDGPU launcher path inherits `current_task->grid_dim = saturating_grid_dim` (~9000 blocks, ~1.15M threads on
// a 144-SM Blackwell with `query_max_block_per_sm * 2`), giving the runtime kernel ~17x more concurrent thread slots
// than SPIR-V dispatches for the same workload. Per-thread adstack heap rows scale with that, so a bound_expr-less
// reverse kernel that fits in 1.2 GB on Metal balloons to ~20 GB worst case here. `gpu_parallel_struct_for` and
// `gpu_parallel_range_for` both grid-stride (`i += grid_dim()` / `idx += block_dim() * grid_dim()`) so reducing the
// concurrent thread count is correctness-equivalent; we capped to the same 65536 advisory total to track the SPIR-V
// backend's heap footprint.
constexpr std::size_t kAdStackMaxConcurrentThreads = 65536;

// T3-P3(2026-12-23): 捕获窗内上传去毒。含**任意** host 源 memcpy 节点的图,
// 在本机驱动(r580) + RTX3090 上整图退化为 host 逐节点派发 — 微基准双证:
// 同一 939 节点 exec, 含 337 个 H2D 节点时排队发射 11.5ms/次, D2D 化变体
// (设备镜像源) = 0.01ms/次。窗内 H2D 改写为: 同步 HtoD 灌入 arena 镜像
// (窗外执行 — RELAXED 窗内其他流操作合法且不入图) + 图内 D2D 节点
// (镜像→dst)。语义恒等: D2D 节点每次 replay 重灌捕获期字节, 与原 H2D
// 节点逐位一致; 镜像 = arena(设备生命周期), 无回收风险。
void t3_clean_h2d_capture(void *dst, const void *src, std::size_t nbytes, void *capture_stream) {
  auto &drv = CUDADriver::get_instance();
  void *mirror = drv.capture_arena_alloc(nbytes);
  if (mirror == nullptr) {
    // arena 预算不足 → 现状回退(图退化 host 派发, 正确性不变)
    drv.memcpy_host_to_device_async(dst, const_cast<void *>(src), nbytes, capture_stream);
    return;
  }
  // 同步灌镜像: src 生命期由调用点保证(private_pinned 停泊 / 数组 keep 存活)
  drv.memcpy_host_to_device(mirror, const_cast<void *>(src), nbytes);
  drv.memcpy_device_to_device_async(dst, mirror, nbytes, capture_stream);
}

// T3-P3 开关: 捕获窗内 H2D → arena 镜像 + 图内 D2D(语义恒等)。默认 ON,
// QD_T3_CLEAN_CAPTURE=0 回退捕获期 H2D 现状(对照臂)。
inline const bool t3_clean_capture = [] {
  const char *v = std::getenv("QD_T3_CLEAN_CAPTURE");
  return v == nullptr || v[0] != '0';
}();

// [cap-br] 诊断: 捕获窗内发射的参数缓冲全字 dump(仅 QD_CAPTURE_BACKTRACE).
// ndarray_to_ndarray 族全字打印, 其余只打前两字(量控).
inline void _capbr_dump(const char *branch, const char *kernel, std::size_t size, void *dev_ptr,
                        const void *host_bytes) {
  if (std::getenv("QD_CAPTURE_BACKTRACE") == nullptr) {
    return;
  }
  const bool full = std::strstr(kernel, "ndarray_to_ndarray") != nullptr || std::strstr(kernel, "_seg_") != nullptr;
  const std::size_t n = size / 8;
  std::fprintf(stderr, "[cap-br] %s kernel=%s size=%zu dev=%p launch_stream=%p words=[", branch, kernel, size,
               dev_ptr, (void *)CUDAContext::get_instance().get_stream());
  for (std::size_t i = 0; i < n && (full || i < 2); i++) {
    std::uint64_t w = 0;
    if (host_bytes != nullptr) {
      std::memcpy(&w, reinterpret_cast<const uint8_t *>(host_bytes) + i * 8, 8);
    }
    std::fprintf(stderr, "%s%016lx", i ? "," : "", static_cast<unsigned long>(w));
  }
  std::fprintf(stderr, "]\n");
}

// T3-P7(2026-12-23): R-DEF-1 skip 的尺寸缓存 — 窗内不做 capture-illegal DtoH
// 精化, 改用 eager 周期同 gtmp slot 的精化历史值。键 = (temporaries 基址,
// begin/end offset) — 同任务同 slot 跨周期恒值(nworld/nmax 等模型常量);
// 双观测稳定性门: 值漂移即标不稳定, 窗内退回保守 INT32_MAX(旧行为)。
// 病灶实录(§162): fused-camlight adjoint 未 demoted(offsets>=0) → 窗内 skip
// → end=INT32_MAX → iter 饱和 65536 行 → float-heap memset 1.9/11.7GB 节点
// 进图 → DEVICE_LAUNCH INVALID_VALUE / plain walk 段错误。
namespace {
struct RefineCacheEntry {
  std::int32_t begin;
  std::int32_t end;
  int seen;  // 连续同值观测数; >=2 = 稳定(窗内可用)
};
std::unordered_map<std::uint64_t, RefineCacheEntry> g_refine_cache;
std::mutex g_refine_cache_mu;

inline std::uint64_t refine_cache_key(const AdStackSizingInfo &info, LlvmRuntimeExecutor *executor) {
  const std::uint64_t base = reinterpret_cast<std::uintptr_t>(executor) & 0xffffffffffffULL;
  const std::uint64_t b = static_cast<std::uint64_t>(info.begin_offset_bytes) & 0x1fffffULL;
  const std::uint64_t e = static_cast<std::uint64_t>(info.end_offset_bytes) & 0x1fffffULL;
  return (base << 44) ^ (b << 22) ^ e;
}
}  // namespace

// Resolve the tight thread count for a task's adstack sizing. For dynamic-bound range_for the begin / end
// i32 values live in `runtime->temporaries` on device; the launcher fetches them via a 4-byte DtoH memcpy
// each (dominated by the kernel-launch overhead that follows and only paid for kernels that actually use an
// adstack under a dynamic iteration range). Const-bound range_for and non-range_for tasks use the codegen-
// computed `static_num_threads`.
std::size_t resolve_num_threads(const AdStackSizingInfo &info, LlvmRuntimeExecutor *executor,
                               const std::optional<std::int64_t> &demoted_end = std::nullopt) {
  std::size_t base = info.static_num_threads;
  if (info.dynamic_gpu_range_for) {
    std::int32_t begin = info.begin_const_value;
    std::int32_t end = info.end_const_value;
    const bool in_window = quadrants::lang::program_capture_depth() > 0 &&
                           (info.begin_offset_bytes >= 0 || info.end_offset_bytes >= 0);
    if (in_window) {
      // R-DEF-1 fix (2026-12-04, cuda-bringup; ledger §83.1.5): the DtoH +
      // stream_synchronize below is capture-illegal on the window stream
      // (CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED — aborts the whole capture,
      // probe_rev_graph3 launch 140/140 kern ws-reset grad: dynamic begin +
      // adstack). In-window, skip the fetch and fall back to the conservative
      // static sizing: heap rows are clamped to the launched thread count
      // anyway (`min(iter, static_num_threads)`), so skipping the refinement
      // is always memory-safe, never correctness-affecting. Outside capture
      // windows the DtoH refinement runs exactly as before.
      //
      // T3-P7(2026-12-23): 保守值从 INT32_MAX 升级为**同 slot eager 历史精化值**
      // (稳定双观测门)。INT32_MAX 曾使 iter 饱和 65536 行 — fused-camlight
      // adjoint(未 demoted)的 float-heap memset 达 1.9/11.7GB 进图 →
      // DEVICE_LAUNCH INVALID_VALUE / plain walk 段错误(§162)。缓存未命中
      // (首捕获前无 eager 历史)仍退 INT32_MAX — 但 capture 前必有 ≥3 个 warm
      // eager 周期, 实际总是命中。
      std::uint64_t ck = refine_cache_key(info, executor);
      {
        std::lock_guard<std::mutex> lk(g_refine_cache_mu);
        auto it = g_refine_cache.find(ck);
        if (it != g_refine_cache.end() && it->second.seen >= 2) {
          begin = it->second.begin;
          end = it->second.end;
        } else {
          begin = 0;
          end = std::numeric_limits<std::int32_t>::max();
        }
      }
    } else if (info.begin_offset_bytes >= 0 || info.end_offset_bytes >= 0) {
      auto *active_stream = CUDAContext::get_instance().get_stream();
      auto *temp_dev_ptr = reinterpret_cast<uint8_t *>(executor->get_runtime_temporaries_device_ptr());
      if (info.begin_offset_bytes >= 0) {
        CUDADriver::get_instance().memcpy_device_to_host_async(&begin, temp_dev_ptr + info.begin_offset_bytes,
                                                               sizeof(std::int32_t), active_stream);
      }
      if (info.end_offset_bytes >= 0) {
        CUDADriver::get_instance().memcpy_device_to_host_async(&end, temp_dev_ptr + info.end_offset_bytes,
                                                               sizeof(std::int32_t), active_stream);
      }
      CUDADriver::get_instance().stream_synchronize(active_stream);
      // T3-P7: eager 精化结果入缓存(双观测稳定性: 与上次同值 seen++, 异值
      // 即标不稳定并重置)。
      {
        std::uint64_t ck = refine_cache_key(info, executor);
        std::lock_guard<std::mutex> lk(g_refine_cache_mu);
        auto it = g_refine_cache.find(ck);
        if (it == g_refine_cache.end()) {
          g_refine_cache.emplace(ck, RefineCacheEntry{begin, end, 1});
        } else if (it->second.begin == begin && it->second.end == end) {
          if (it->second.seen < 64) {
            ++it->second.seen;
          }
        } else {
          it->second = RefineCacheEntry{begin, end, 1};
        }
      }
    } else if (demoted_end.has_value()) {
      // F7: demoted dynamic end - the gtmp slots were never allocated, so
      // both offsets are -1; the host-evaluated RPN end (range_bound) is the
      // authority. Without this the heap sizing collapses to zero rows and
      // adstack-bearing reverse tasks corrupt their save/restore slots.
      end = static_cast<std::int32_t>(std::clamp<std::int64_t>(*demoted_end, std::numeric_limits<std::int32_t>::min(),
                                                               std::numeric_limits<std::int32_t>::max()));
    }
    // Clamp the logical iteration count to the launched thread count: adstack slices are indexed by
    // `linear_thread_idx()` (`block_idx * block_dim + thread_idx`), so only `static_num_threads = grid_dim * block_dim`
    // slices can ever be touched concurrently. A logical range much larger than the launch size does not need more
    // heap than `static_num_threads * per_thread_stride`; allocating the logical count would over-commit memory and
    // trip OOM paths for no gain.
    std::size_t iter = end > begin ? static_cast<std::size_t>(end - begin) : 0;
    base = std::min(iter, info.static_num_threads);
  }
  // Match the SPIR-V advisory cap on adstack-bearing kernels so the heap footprint scales with
  // `kAdStackMaxConcurrentThreads * stride` instead of `saturating_grid_dim * block_dim * stride`.
  return std::min(base, kAdStackMaxConcurrentThreads);
}

// F7 (2026-12-04, cuda-bringup): host-evaluate the demoted dynamic range end
// (OffloadedTask::range_bound, post-order RPN serialized by codegen_cuda,
// see ledger §76.20) from the launch args. Sources mirror the SPIR-V
// launcher's end_shape_product / end_scalar_arg_product resolution: scalar
// kernel args and ndarray shape slots, read via get_struct_arg_host (host
// backing buffer - safe after the arg_buffer device swap in
// launch_llvm_kernel). Returns ok=false when the RPN cannot be evaluated
// (stack anomaly, div-by-zero, arg lookup failure) - the caller keeps the
// codegen grid and skips nothing.
std::int64_t eval_range_bound_ops(const std::vector<RangeBoundOp> &ops, LaunchContextBuilder &ctx, bool *ok) {
  std::vector<std::int64_t> stk;
  *ok = true;
  for (const auto &op : ops) {
    if (op.kind == 0) {  // Const
      stk.push_back(op.val);
      continue;
    }
    if (op.kind == 1) {  // ArgScalar(arg0 = arg id, arg1 = width bytes, val = is_signed)
      try {
        if (op.arg1 == 8) {
          stk.push_back(op.val ? ctx.get_struct_arg_host<std::int64_t>({op.arg0})
                               : static_cast<std::int64_t>(ctx.get_struct_arg_host<std::uint64_t>({op.arg0})));
        } else {
          stk.push_back(op.val ? static_cast<std::int64_t>(ctx.get_struct_arg_host<std::int32_t>({op.arg0}))
                               : static_cast<std::int64_t>(ctx.get_struct_arg_host<std::uint32_t>({op.arg0})));
        }
      } catch (...) {
        *ok = false;
        return 0;
      }
      continue;
    }
    if (op.kind == 2) {  // ArgShape(arg0 = arg id, arg1 = axis)
      try {
        stk.push_back(static_cast<std::int64_t>(ctx.get_struct_arg_host<std::int32_t>(
            {op.arg0, TypeFactory::SHAPE_POS_IN_NDARRAY, op.arg1})));
      } catch (...) {
        *ok = false;
        return 0;
      }
      continue;
    }
    // Binary op (kind-3: Mul Add Sub Max Min Shl Shr Sar And Or Div Floordiv Mod)
    if (stk.size() < 2) {
      *ok = false;
      return 0;
    }
    const std::int64_t r = stk.back();
    stk.pop_back();
    const std::int64_t l = stk.back();
    stk.pop_back();
    std::int64_t v = 0;
    switch (op.kind) {
      case 3:
        v = l * r;
        break;
      case 4:
        v = l + r;
        break;
      case 5:
        v = l - r;
        break;
      case 6:
        v = std::max(l, r);
        break;
      case 7:
        v = std::min(l, r);
        break;
      case 8:
        v = r >= 0 && r < 64 ? l << r : 0;
        break;
      case 9:
        v = r >= 0 && r < 64 ? static_cast<std::int64_t>(static_cast<std::uint64_t>(l) >> r) : 0;
        break;
      case 10:
        v = r >= 0 && r < 64 ? l >> r : 0;
        break;
      case 11:
        v = l & r;
        break;
      case 12:
        v = l | r;
        break;
      case 13:
        if (r == 0) {
          *ok = false;
          return 0;
        }
        v = l / r;
        break;
      case 14:  // floordiv (floor semantics)
        if (r == 0) {
          *ok = false;
          return 0;
        }
        v = l / r - ((l % r) != 0 && ((l < 0) != (r < 0)) ? 1 : 0);
        break;
      case 15:  // mod (floordiv-consistent remainder)
        if (r == 0) {
          *ok = false;
          return 0;
        }
        v = l - (l / r - ((l % r) != 0 && ((l < 0) != (r < 0)) ? 1 : 0)) * r;
        break;
      default:
        *ok = false;
        return 0;
    }
    stk.push_back(v);
  }
  if (stk.size() != 1) {
    *ok = false;
    return 0;
  }
  return stk.back();
}

}  // namespace

void KernelLauncher::launch_offloaded_tasks(LaunchContextBuilder &ctx,
                                            JITModule *cuda_module,
                                            const std::vector<OffloadedTask> &offloaded_tasks,
                                            void *device_context_ptr,
                                            void *host_ctx_override) {
  auto *executor = get_runtime_executor();
  // Two gates govern the per-launch adstack publish work, both opt-in by the kernel's IR shape. Forward-only kernels
  // skip both gates and pay zero adstack overhead; reverse-mode kernels without a captured `bound_expr` skip the
  // lazy-claim block, paying the per-task `publish_adstack_metadata` only.
  //   - `any_adstack`: at least one task has an `AdStackAllocaStmt`. Gates the per-task `publish_adstack_metadata`
  //     call (sets per-thread stride for the codegen heap-base addressing).
  //   - `any_lazy_task`: at least one task has a captured `bound_expr` (the codegen routes such tasks through the
  //     lazy LCA-block atomic-rmw row claim, which reads `runtime->adstack_row_counters[task_id]` and
  //     `runtime->adstack_bound_row_capacities[task_id]`). Gates `publish_adstack_lazy_claim_buffers` and the
  //     per-task reducer dispatch + DtoH heap sizing.
  const bool any_lazy_task = std::any_of(offloaded_tasks.begin(), offloaded_tasks.end(),
                                         [](const OffloadedTask &t) { return t.ad_stack.bound_expr.has_value(); });
  if (any_lazy_task) {
    // Allocate / reset the per-kernel lazy-claim arrays once before the first task. See the matching CPU launcher
    // block for rationale; on CUDA the same memcpy_host_to_device path through the cached field pointers publishes
    // the cleared counter and UINT32_MAX-defaulted capacity arrays.
    executor->publish_adstack_lazy_claim_buffers(offloaded_tasks.size());
  }
  // Max-reducer dispatch. Runs before the per-task loop so each `publish_adstack_metadata` call sees the result map via
  // the executor's `current_max_reducer_results_` and can substitute captured `MaxOverRange`s inside its encoder. Gated
  // on whether any task has captured specs so forward-only and reverse-mode-without-recognized-MaxOverRange kernels pay
  // zero per-launch overhead (the dispatch otherwise clears the transient map, walks `offloaded_tasks`, and constructs
  // a `CudaDefaultStreamPinGuard` RAII guard on every kernel launch). Mirrors the `any_lazy_task` gate above on
  // `publish_adstack_lazy_claim_buffers`.
  const bool any_max_reducer_task =
      std::any_of(offloaded_tasks.begin(), offloaded_tasks.end(),
                  [](const OffloadedTask &t) { return !t.ad_stack.max_reducer_specs.empty(); });
  if (any_max_reducer_task) {
    executor->dispatch_max_reducers_for_tasks(offloaded_tasks, &ctx, device_context_ptr);
  }

  // Per-task adstack setup + grid-dim capping. Shared by serial and stream-parallel paths.
  // F7: `demoted_end` (out) reports the host-evaluated dynamic range end and
  // `demoted_empty` whether the evaluated range is empty (serial path skips
  // the launch; group paths launch a single block - the prologue loop guard
  // makes that a no-op, and skipping mid-group would break fork/join
  // bookkeeping).
  auto prepare_task = [&](std::size_t task_index, const OffloadedTask &task,
                          std::optional<std::int64_t> *demoted_end = nullptr,
                          bool *demoted_empty = nullptr) -> int {
    int effective_grid_dim = task.grid_dim;
    if (demoted_empty != nullptr) {
      *demoted_empty = false;
    }
    std::optional<std::int64_t> f7_end;
    if (task.range_bound.valid && !task.range_bound.end_ops.empty() && task.range_bound.const_begin) {
      bool ok = false;
      const std::int64_t end = eval_range_bound_ops(task.range_bound.end_ops, ctx, &ok);
      if (ok) {
        f7_end = end;
        if (demoted_end != nullptr) {
          *demoted_end = end;
        }
        if (task.block_dim > 0) {
          // F7: compact grid from the host-evaluated iteration count (§21.13
          // 宿主紧凑 grid_dim). The prologue loop guard makes any grid >= 1
          // correct; this only right-sizes the dispatch.
          const std::int64_t iter = end - task.range_bound.begin_value;
          if (iter <= 0) {
            if (demoted_empty != nullptr) {
              *demoted_empty = true;
            }
            effective_grid_dim = 1;
          } else {
            const std::int64_t blocks = (iter + task.block_dim - 1) / task.block_dim;
            effective_grid_dim =
                static_cast<int>(std::min<std::int64_t>(static_cast<std::int64_t>(task.grid_dim),
                                                        std::max<std::int64_t>(1, blocks)));
          }
        }
      }
    }
    if (!task.ad_stack.allocas.empty()) {
      std::size_t n = resolve_num_threads(task.ad_stack, executor, f7_end);
      // Pass the device-side `RuntimeContext` pointer through to the adstack sizer kernel. Without it the sizer
      // launches with a host pointer and the next DtoH sync trips `CUDA_ERROR_ILLEGAL_ADDRESS ...
      // memcpy_device_to_host` on GPUs whose driver + kernel cannot coherently access pageable host memory (the HMM
      // capability gated below in `launch_llvm_kernel`). `nullptr` on HMM-capable setups keeps
      // `publish_adstack_metadata`'s host-pointer fast path.
      executor->publish_adstack_metadata(task.ad_stack, n, &ctx, device_context_ptr);
      if (task.ad_stack.bound_expr.has_value()) {
        // Device-side reducer for tasks with a captured ndarray-backed `bound_expr`: a single-thread CUDA kernel
        // walks the gating ndarray, counts gate-passing threads, writes the count into
        // `runtime->adstack_bound_row_capacities[task_index]`. The codegen-emitted clamp at the float LCA-block
        // claim site reads it back. Tasks without a captured gate keep the UINT32_MAX default and the clamp stays
        // inert.
        //
        // Reducer length is the gating ndarray's full flat element count, not `n`: the lazy row-claim atomic-rmw
        // fires once per LCA execution, and `gpu_parallel_struct_for` / `gpu_parallel_range_for` grid-stride (`i +=
        // grid_dim()`) so a single dispatched thread can hit the LCA many times across one launch when the logical
        // loop span exceeds the (capped) concurrent thread count. Walking the reducer over the full ndarray length
        // keeps `bound_row_capacities[task_index]` consistent with the total claim count, which the codegen-emitted
        // bounds clamp reads. Mirrors the CPU launcher's `bound_count_length` derivation.
        std::size_t bound_count_length = n;
        if (task.ad_stack.bound_expr->field_source_kind == StaticAdStackBoundExpr::FieldSourceKind::NdArray &&
            !task.ad_stack.bound_expr->ndarray_arg_id.empty() && task.ad_stack.bound_expr->ndarray_ndim > 0 &&
            ctx.args_type != nullptr) {
          // Length = product of shape entries via `args_type`. See `runtime/cpu/kernel_launcher.cpp` for the
          // unit-stability rationale; `array_runtime_sizes` carries different units depending on the dispatch entry
          // point and would undercount by `sizeof(elem)`x for `qd.ndarray` arguments.
          int64_t flat_len = 1;
          for (int axis = 0; axis < task.ad_stack.bound_expr->ndarray_ndim; ++axis) {
            std::vector<int> indices = task.ad_stack.bound_expr->ndarray_arg_id;
            indices.push_back(TypeFactory::SHAPE_POS_IN_NDARRAY);
            indices.push_back(axis);
            // get_struct_arg_host (NOT get_struct_arg): `launch_llvm_kernel` above has already swapped
            // `ctx_->arg_buffer` to a device pointer, so a plain `get_struct_arg` here would dereference device
            // memory from the host - SIGSEGV / CUDA_ERROR_ILLEGAL_ADDRESS on drivers without HMM, garbage
            // `flat_len` on HMM-capable setups. The host backing buffer (`arg_buffer_`) stays host-resident across
            // the swap and holds the same shape entries, so the host-safe variant is byte-equivalent here.
            flat_len *= int64_t(ctx.get_struct_arg_host<int32_t>(indices));
          }
          bound_count_length = static_cast<std::size_t>(std::max<int64_t>(0, flat_len));
        }
        executor->publish_per_task_bound_count_device(task_index, task.ad_stack, bound_count_length, &ctx,
                                                      device_context_ptr);
        // Size the float heap from the published gate-passing count (DtoH'd per task). Mirrors the CPU launcher's
        // post-reducer sizing call - this is what shrinks the float slab to `count * stride_float` instead of the
        // dispatched-threads worst case on sparse-grid workloads.
        executor->ensure_per_task_float_heap_post_reducer(task_index, task.ad_stack, n, &ctx);
      }
      // For adstack-bearing tasks, dispatch at most `kAdStackMaxConcurrentThreads` (matching the heap row count
      // resolved above). The runtime's grid-strided loop (`gpu_parallel_struct_for` / `gpu_parallel_range_for`,
      // `quadrants/runtime/llvm/runtime_module/runtime.cpp`) walks the full element list / range with
      // `i += grid_dim()`, so a smaller grid completes the same workload sequentially per slot. Tasks without an
      // adstack keep the codegen-emitted `task.grid_dim` (saturating_grid_dim) for max throughput.
      //
      // Floor division (not ceiling): the heap-row count `n` resolved by `resolve_num_threads` floors at
      // `kAdStackMaxConcurrentThreads`, so dispatching `cap_blocks * block_dim` threads must not exceed that count.
      // Ceiling division would over-dispatch by `block_dim - 1` threads when `block_dim` does not divide
      // `kAdStackMaxConcurrentThreads` evenly (e.g. `block_dim=192`: `ceil(65536/192)*192 = 65664`), and threads
      // with `linear_thread_idx >= 65536` would index past the heap end.
      if (task.block_dim > 0) {
        const std::size_t cap_blocks =
            std::max<std::size_t>(1u, kAdStackMaxConcurrentThreads / static_cast<std::size_t>(task.block_dim));
        effective_grid_dim =
            static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(task.grid_dim), cap_blocks));
        if (effective_grid_dim < 1) {
          effective_grid_dim = 1;
        }
      }
    }
    return effective_grid_dim;
  };

  auto *active_stream = CUDAContext::get_instance().get_stream();
  for (size_t i = 0; i < offloaded_tasks.size();) {
    const auto &task = offloaded_tasks[i];
    // CPU-10 补充 27: inside a whole-step capture window the fork/join pool
    // streams are NOT capturing — in RELAXED capture mode their launches would
    // run immediately, outside the graph, and a poisoned-window eager re-run
    // would then execute them twice. Serialize the group on the capture stream
    // instead: the captured graph keeps exactly-once semantics (serial order
    // is a superset of the fork/join ordering), at the cost of the section
    // overlap for this one captured launch.
    if (task.stream_parallel_group_id == 0 || quadrants::lang::program_capture_depth() > 0) {
      std::optional<std::int64_t> f7_demoted_end;
      bool f7_demoted_empty = false;
      int effective_grid_dim = prepare_task(i, task, &f7_demoted_end, &f7_demoted_empty);
      // F7 空区间跳过 (§21.13): host-evaluated empty range - the task has no
      // work; skip the dispatch entirely. Deterministic per launch args, so
      // capture-time and replay-time sequences stay identical.
      if (f7_demoted_empty) {
        i++;
        continue;
      }
      QD_TRACE("Launching kernel {}<<<{}, {}>>>", task.name, effective_grid_dim, task.block_dim);
      cuda_module->launch(task.name, effective_grid_dim, task.block_dim, task.dynamic_shared_array_bytes,
                          {host_ctx_override != nullptr ? host_ctx_override
                                                        : static_cast<void *>(&ctx.get_context())},
                          {});
      i++;
    } else {
      size_t group_start = i;
      // Bound the fork/join batch to a single qd.graph_parallel_context() region/level/checkpoint via the shared
      // boundary helper (next_stream_parallel_run in llvm_compiled_data.h), the same definition
      // GraphManager::build_level uses. Two regions written back-to-back carry distinct graph_parallel_region_id and
      // emit no serial task between them to break the run, so without this the second region's sections would fork
      // alongside -- and race -- the first's, dropping the inter-region join (region B could read region A's writes
      // early). This streaming path is the pre-SM 9.0 fallback and every graph_do_while iteration that streams.
      i = next_stream_parallel_run(offloaded_tasks, i, offloaded_tasks.size());

      // Run all per-task adstack setup on active_stream before recording the fence event, so that
      // publish_adstack_metadata's async H2D copies are covered by the event that pool streams wait on.
      std::vector<int> grid_dims(i - group_start);
      for (size_t j = group_start; j < i; j++) {
        grid_dims[j - group_start] = prepare_task(j, offloaded_tasks[j]);
      }

      // Record an event on the default stream so pool streams can wait for the arg_buffer upload and any per-task
      // metadata copies (memcpy_host_to_device_async on `active_stream`) without stalling the CPU.  Pool streams are
      // CU_STREAM_NON_BLOCKING and do not implicitly synchronize with the default stream.
      void *upload_event = nullptr;
      CUDADriver::get_instance().event_create(&upload_event, 0x2 /*CU_EVENT_DISABLE_TIMING*/);
      CUDADriver::get_instance().event_record(upload_event, active_stream);

      std::map<int, void *> stream_by_id;
      for (size_t j = group_start; j < i; j++) {
        int sid = offloaded_tasks[j].stream_parallel_group_id;
        if (stream_by_id.find(sid) == stream_by_id.end()) {
          stream_by_id[sid] = CUDAContext::get_instance().acquire_stream();
        }
      }

      try {
        for (auto &[sid, s] : stream_by_id) {
          CUDADriver::get_instance().stream_wait_event(s, upload_event, 0);
        }
        for (size_t j = group_start; j < i; j++) {
          const auto &t = offloaded_tasks[j];
          CUDAContext::get_instance().set_stream(stream_by_id[t.stream_parallel_group_id]);
          QD_TRACE("Launching kernel {}<<<{}, {}>>>", t.name, grid_dims[j - group_start], t.block_dim);
          cuda_module->launch(t.name, grid_dims[j - group_start], t.block_dim, t.dynamic_shared_array_bytes,
                              {host_ctx_override != nullptr ? host_ctx_override
                                                            : static_cast<void *>(&ctx.get_context())},
                              {});
        }

        // Join: record an event on each pool stream and make the default stream wait, so subsequent serial work on
        // active_stream orders after the parallel group without stalling the CPU.
        for (auto &[sid, s] : stream_by_id) {
          void *done = nullptr;
          CUDADriver::get_instance().event_create(&done, 0x2 /*CU_EVENT_DISABLE_TIMING*/);
          CUDADriver::get_instance().event_record(done, s);
          CUDADriver::get_instance().stream_wait_event(active_stream, done, 0);
          CUDADriver::get_instance().event_destroy(done);
        }
      } catch (...) {
        for (auto &[sid, s] : stream_by_id) {
          CUDAContext::get_instance().release_stream(s);
        }
        CUDADriver::get_instance().event_destroy(upload_event);
        CUDAContext::get_instance().set_stream(active_stream);
        throw;
      }
      for (auto &[sid, s] : stream_by_id) {
        CUDAContext::get_instance().release_stream(s);
      }
      CUDADriver::get_instance().event_destroy(upload_event);

      CUDAContext::get_instance().set_stream(active_stream);
    }
  }
}

void KernelLauncher::launch_offloaded_tasks_with_do_while(LaunchContextBuilder &ctx,
                                                          JITModule *cuda_module,
                                                          const std::vector<OffloadedTask> &offloaded_tasks,
                                                          void *device_context_ptr) {
  const auto &levels = ctx.graph_do_while_levels;
  auto read_flag = [&](int level) -> bool {
    int32_t counter_val = 0;
    auto *stream = CUDAContext::get_instance().get_stream();
    CUDADriver::get_instance().memcpy_device_to_host_async(&counter_val, levels[level].flag_dev_ptr, sizeof(int32_t),
                                                           stream);
    CUDADriver::get_instance().stream_synchronize(stream);
    return counter_val != 0;
  };

  std::vector<int> level_per_task(offloaded_tasks.size());
  for (size_t i = 0; i < offloaded_tasks.size(); i++) {
    level_per_task[i] = offloaded_tasks[i].graph_do_while_level_id;
  }
  const bool has_top_level_task =
      std::any_of(level_per_task.begin(), level_per_task.end(), [](int l) { return l < 0; });

  if (levels.size() == 1 && !has_top_level_task) {
    // Single loop with every task inside it: re-run the full task list (with stream-parallel groups / adstack) each
    // iteration. Kernels that mix the loop with plain top-level for-loops (which run once) fall through to the general
    // driver below.
    do {
      launch_offloaded_tasks(ctx, cuda_module, offloaded_tasks, device_context_ptr);
    } while (read_flag(0));
    return;
  }

  // Nested or for-loop-mixed graph_do_while host fallback (pre-SM 9.0 only; SM 9.0+ uses native conditional graph
  // nodes). Simple per-task dispatch driven by the per-task level tags; stream-parallel groups and reverse-mode adstack
  // are not combined with this path.
  auto launch_task = [&](int i) -> bool {
    const auto &task = offloaded_tasks[i];
    cuda_module->launch(task.name, task.grid_dim, task.block_dim, task.dynamic_shared_array_bytes, {&ctx.get_context()},
                        {});
    return true;
  };
  auto continue_level = [&](int level) -> bool { return read_flag(level); };
  run_graph_do_while((int)offloaded_tasks.size(), level_per_task, levels, launch_task, continue_level);
}

// P1-5 explicit graph materializer (amd_support 调研档 §11.6): build +
// instantiate the cached graph WITHOUT launching. Same eligibility gate as
// the launch path's graph fast lane (use_graph + outside any capture
// window), then the GraphManager build half only.
bool KernelLauncher::materialize_graph(const CompiledKernelData &compiled_kernel_data, LaunchContextBuilder &ctx) {
  const auto &cuda_ckd = dynamic_cast<const LLVM::CompiledKernelData &>(compiled_kernel_data);
  if (!ctx.use_graph || quadrants::lang::program_capture_depth() != 0) {
    return false;
  }
  auto handle = register_llvm_kernel(cuda_ckd);
  auto &lctx = contexts_[handle.get_launch_id()];
  const bool ok = graph_manager_.ensure_built(handle.get_launch_id(), ctx, ctx.has_graph_do_while(), lctx.jit_module,
                                              *lctx.parameters, lctx.offloaded_tasks, get_runtime_executor());
  if (!ok) {
    graph_manager_.mark_not_used();
  }
  return ok;
}

void KernelLauncher::launch_llvm_kernel(Handle handle, LaunchContextBuilder &ctx) {
  QD_ASSERT(handle.get_launch_id() < contexts_.size());

  // §165e: 捕获窗内禁用 graph 工厂快车道。graph=True kernel(qd.algorithms
  // seg-sort 家族等)的 try_launch 会探测外部参数指针(graph_manager.cpp:190
  // — host 指针探测失败路径经本窗 on_cuda_device 同步语义)+ 构建嵌套
  // kernel-graph(捕获流激活时 cuGraph* 均非法), 任一路径都废弃外层整步
  // 捕获窗(rod QD_STEP_GRAPH 整步会话静默失败实录)。捕获期回落普通发射
  // 路径: graph=True 仅为发射优化, kernel 本体按普通 offloaded task 记入
  // 外层图节点(等效捕获; graph=True 的 DSL do_while 在 sm86 本就走 host
  // read_flag 回退, 窗内形态与普通 kernel 一致)。
  if (ctx.use_graph && quadrants::lang::program_capture_depth() == 0) {
    auto &lctx = contexts_[handle.get_launch_id()];
    if (graph_manager_.try_launch(handle.get_launch_id(), ctx, lctx.jit_module, *lctx.parameters, lctx.offloaded_tasks,
                                  get_runtime_executor())) {
      return;
    }
  }
  graph_manager_.mark_not_used();

  // Mutable reference: per-handle persistent buffers grow on demand on first launch. See the matching comment
  // in `runtime/amdgpu/kernel_launcher.cpp` and the `Context` struct in `kernel_launcher.h` for why these have
  // to be per-handle (recursive launches from `publish_adstack_metadata` host-eval).
  auto &launcher_ctx = contexts_[handle.get_launch_id()];
  auto *executor = get_runtime_executor();
  auto *cuda_module = launcher_ctx.jit_module;
  const auto &parameters = *launcher_ctx.parameters;
  const auto &offloaded_tasks = launcher_ctx.offloaded_tasks;

  CUDAContext::get_instance().make_current();

  // |transfers| is only used for external arrays whose data is originally on
  // host. They are first transferred onto device and that device pointer is
  // stored in |device_ptrs| below. |transfers| saves its original pointer so
  // that we can copy the data back once kernel finishes. as well as the
  // temporary device allocations, which can be freed after kernel finishes. Key
  // is [arg_id, ptr_pos], where ptr_pos is TypeFactory::DATA_PTR_POS_IN_NDARRAY
  // for data_ptr and TypeFactory::GRAD_PTR_POS_IN_NDARRAY for grad_ptr. Value
  // is [host_ptr, temporary_device_alloc]. Invariant: temp_devallocs.size() !=
  // 0 <==> transfer happened.
  std::unordered_map<ArgArrayPtrKey, std::pair<void *, DeviceAllocation>, ArgArrayPtrKeyHasher> transfers;

  // |device_ptrs| stores pointers on device for all arrays args, including
  // external arrays and ndarrays, no matter whether the data is originally on
  // device or host.
  // This is the source of truth for us to look for device pointers used in CUDA
  // kernels.
  std::unordered_map<ArgArrayPtrKey, void *, ArgArrayPtrKeyHasher> device_ptrs;

  auto *active_stream = CUDAContext::get_instance().get_stream();

  // Default-stream fast path: every HtoD / DtoH / kernel-dispatch in this launcher already routes through
  // `active_stream`, so when entry `stream_ == nullptr` AND every offloaded task launches on the same `active_stream`
  // (i.e. `stream_parallel_group_id == 0`), the entire chain serialises on the legacy default stream. The
  // `stream_synchronize` barriers between phases collapse to no-ops the surrounding sync DtoH (host-blocking on
  // pageable host memory) already drains, and the `CudaDefaultStreamPinGuard` re-pins `CUDAContext::stream_` to
  // nullptr defensively across the launch in case an inner helper temporarily swaps it. Outside the fast path -
  // user-supplied stream OR any task on `stream_parallel_group_id != 0` (per-group acquired streams differ from
  // `active_stream`) - the cross-stream barriers below are load-bearing for HtoD / kernel / DtoH visibility and the
  // pin guard would silently override the user-requested stream at the kernel-launch site, so the guard stays
  // disengaged and main's sync semantics remain untouched. Closes the cross-stream-visibility break that
  // `cuMemAllocAsync`-pool buffers show on pre-Ampere hardware (Turing T4 faults at `cuLaunchKernel` with
  // `illegal-address` when consumer + producer streams differ) on the default-stream path.
  // CPU-10 补充 26: during whole-step stream capture the launcher's
  // cross-stream `stream_synchronize(active_stream)` calls are illegal
  // (synchronize while capturing). With all-sgid-zero single-stream launches
  // the same-stream ordering already guarantees HtoD→kernel visibility, so
  // the barrier is only load-bearing for the multi-stream group path.
  // CPU-10 补充 26: 进程级 capture 深度(program.cpp 全局), 不依赖
  // executor->get_program()(部分 launcher 路径 backref 为空)。
  const bool capture_guard = quadrants::lang::program_capture_depth() > 0;
  const bool single_stream_explicit = (active_stream != nullptr);
  static std::atomic<int> as_dbg{0};
  if (std::getenv("QD_CAPTURE_BACKTRACE") != nullptr) {
    if (quadrants::lang::program_capture_depth() > 0 && as_dbg++ < 3) {
      std::fprintf(stderr, "[launch-stream] active=%p capture=on\n", (void *)active_stream);
    }
  }
  const bool all_sgid_zero = std::all_of(offloaded_tasks.begin(), offloaded_tasks.end(),
                                         [](const OffloadedTask &t) { return t.stream_parallel_group_id == 0; });
  const bool default_stream_path = (active_stream == nullptr) && all_sgid_zero;
  CudaDefaultStreamPinGuard cuda_pin(/*engage=*/default_stream_path);

  char *device_result_buffer{nullptr};
  // Launcher-global persistent `result_buffer`. See `kernel_launcher.h` for why this one is shared across handles
  // (kernel writes + synchronous host readback before any other reader runs). `arg_buffer` and `runtime_context`
  // are per-handle (in `Context`) to avoid recursive snode-reader launches clobbering the parent's args.
  const std::size_t needed_result = std::max(ctx.result_buffer_size, sizeof(uint64));
  if (needed_result > persistent_result_buffer_capacity_) {
    if (persistent_result_buffer_dev_ptr_ != nullptr) {
      // CPU-10 补充 26: free/alloc on the ACTIVE stream (nullptr = legacy
      // stream, which stream capture rejects outright). Same-stream ordering
      // still guarantees prior launches finished reading the old buffer.
      const void *realloc_stream = active_stream;
      CUDADriver::get_instance().mem_free_async(persistent_result_buffer_dev_ptr_,
                                                const_cast<void *>(realloc_stream));
    }
    const std::size_t new_cap = std::max(needed_result, 2 * persistent_result_buffer_capacity_);
    if (std::getenv("QD_CAPTURE_BACKTRACE") != nullptr) {
      std::fprintf(stderr, "[malloc-site] result-realloc stream=%p\n", (void *)active_stream);
    }
    CUDADriver::get_instance().malloc_async(&persistent_result_buffer_dev_ptr_, new_cap, active_stream);
    persistent_result_buffer_capacity_ = new_cap;
  }
  device_result_buffer = static_cast<char *>(persistent_result_buffer_dev_ptr_);
  ctx.get_context().runtime = executor->get_llvm_runtime();

  // ---- [M190] persistent-scratch state hoisted above the parameter loop ----
  // (was below it; the replay arg-skip decision must run before the loop).
  static const bool pinned_enabled = [] {
    const char *v = std::getenv("QD_LAUNCHER_PINNED");
    return v == nullptr || std::string(v) != "0";
  }();
  static const bool persist_explicit_scratch = [] {
    const char *v = std::getenv("QD_LAUNCHER_PERSISTENT_SCRATCH");
    return v == nullptr || std::string(v) != "0";
  }();
  // Shadow maintenance: records `bytes` as the shared scratch's current
  // content. Call after EVERY upload into launcher_ctx.arg_buffer_dev_ptr.
  auto update_arg_shadow = [&](const void *bytes, std::size_t size) {
    if (launcher_ctx.arg_shadow_cap < size) {
      if (launcher_ctx.arg_shadow != nullptr) {
        HostMemoryPool::get_instance().release(launcher_ctx.arg_shadow_cap, launcher_ctx.arg_shadow);
        launcher_ctx.arg_shadow = nullptr;
      }
      const std::size_t new_cap = std::max<std::size_t>(size, 2 * launcher_ctx.arg_shadow_cap);
      launcher_ctx.arg_shadow =
          static_cast<char *>(HostMemoryPool::get_instance().allocate(new_cap, /*alignment=*/64));
      launcher_ctx.arg_shadow_cap = new_cap;
    }
    std::memcpy(launcher_ctx.arg_shadow, bytes, size);
    launcher_ctx.arg_shadow_valid = true;
  };
  auto invalidate_arg_shadow = [&]() { launcher_ctx.arg_shadow_valid = false; };
  bool use_persistent_scratch = (active_stream == nullptr) || persist_explicit_scratch;
  // CPU-10 补充 26 (cuda bring-up capture line): stream capture requires all
  // transfers to be from PINNED host memory (pageable async memcpy
  // synchronizes and is forbidden while capturing) and disallows the
  // per-launch ephemeral alloc/free churn for buffers allocated outside the
  // capture. Per-handle pinned staging + stream-keyed persistent scratch make
  // the explicit-stream path capture-safe — and convert the eager path's
  // ~222 pageable copies/step into true async copies. QD_LAUNCHER_PINNED /
  // QD_LAUNCHER_PERSISTENT_SCRATCH revert.
  if (use_persistent_scratch && launcher_ctx.scratch_stream != nullptr &&
      launcher_ctx.scratch_stream != static_cast<void *>(active_stream)) {
    use_persistent_scratch = false;  // stream change ⇒ ephemeral fallback (multi-stream race safety)
    invalidate_arg_shadow();  // shadow describes the old stream-keyed scratch
  }
  // ---- [M190] replay-channel arg-skip (QD_LAUNCH_REPLAY_ARGFAST, opt-in) ----
  // Wire the perf/arg-skip byte shadow (until now only capture windows consumed
  // it) into the non-capture replay channel. Under the QD_PLAN/QD_PLAN_AD
  // prebound pair ops (batch_replay_depth > 0), the same (launch_id, ctx) pair
  // replays every cycle with byte-identical args (plan-layer S3 pin + id
  // stability), so once this handle's device scratch holds the uploaded arg
  // bytes at the ctx's pointer fixpoint, a shadow-equal replay skips:
  //   (a) the parameter re-derivation loop (two unordered_map constructions +
  //       per-arg on_cuda_device probes + set_ndarray_ptrs writes -- all no-ops
  //       at the fixpoint), and
  //   (b) the pinned staging + H2D arg upload (zero queue nodes per replay).
  // Kernel dispatch (adstack publish machinery, per-task range eval,
  // cuLaunchKernel) unchanged. Eager launches (per-call ctx builders never
  // match the qualified slot) and capture windows keep their full paths.
  // Host-external transfers disqualify the entry: the shadow proves POINTER
  // stability only, external host DATA may change under a stable pointer.
  // QD_LAUNCH_REPLAY_ARGFAST=0 (default) reverts to the byte-exact full path.
  static const bool argfast_enabled = [] {
    const char *v = std::getenv("QD_LAUNCH_REPLAY_ARGFAST");
    return v != nullptr && std::string(v) != "0";
  }();
  // [M192] pinned external-array transfer staging (see the transfer branch).
  static const bool pinned_xfer_enabled = [] {
    const char *v = std::getenv("QD_LAUNCHER_PINNED_XFER");
    return v != nullptr && std::string(v) != "0";
  }();
  bool replay_argfast = false;
  if (argfast_enabled && !capture_guard && default_stream_path && use_persistent_scratch &&
      executor->get_program()->batch_replay_depth() > 0 && ctx.arg_buffer_size > 0 &&
      launcher_ctx.argfast_ok && launcher_ctx.argfast_ctx == static_cast<void *>(&ctx.get_context()) &&
      launcher_ctx.arg_buffer_dev_ptr != nullptr &&
      launcher_ctx.arg_buffer_capacity >= (std::size_t)ctx.arg_buffer_size &&
      launcher_ctx.arg_shadow_valid && launcher_ctx.arg_shadow != nullptr &&
      launcher_ctx.arg_shadow_cap >= (std::size_t)ctx.arg_buffer_size &&
      std::memcmp(launcher_ctx.arg_shadow, ctx.get_context().arg_buffer, ctx.arg_buffer_size) == 0) {
    replay_argfast = true;
  }

  if (!replay_argfast) {
  for (int i = 0; i < (int)parameters.size(); i++) {
    const auto &kv = parameters[i];
    const auto &arg_id = kv.first;
    const auto &parameter = kv.second;
    if (parameter.is_array) {
      const auto arr_sz = ctx.array_runtime_sizes[arg_id];
      // Note: both numpy and PyTorch support arrays/tensors with zeros
      // in shapes, e.g., shape=(0) or shape=(100, 0, 200). This makes
      // `arr_sz` zero.
      if (arr_sz == 0) {
        continue;
      }

      ArgArrayPtrKey data_ptr_idx{arg_id, TypeFactory::DATA_PTR_POS_IN_NDARRAY};
      ArgArrayPtrKey grad_ptr_idx{arg_id, TypeFactory::GRAD_PTR_POS_IN_NDARRAY};
      auto data_ptr = ctx.array_ptrs[data_ptr_idx];
      auto grad_ptr = ctx.array_ptrs[grad_ptr_idx];

      if (ctx.device_allocation_type[arg_id] == LaunchContextBuilder::DevAllocType::kNone) {
        // External array
        // Note: assuming both data & grad are on the same device
        if (on_cuda_device(data_ptr)) {
          // data_ptr is a raw ptr on CUDA device
          device_ptrs[data_ptr_idx] = data_ptr;
          device_ptrs[grad_ptr_idx] = grad_ptr;
        } else {
          DeviceAllocation devalloc = executor->allocate_memory_on_device(arr_sz, (uint64 *)device_result_buffer);
          device_ptrs[data_ptr_idx] = executor->get_device_alloc_info_ptr(devalloc);
          transfers[data_ptr_idx] = {data_ptr, devalloc};

          // [M192] QD_LAUNCHER_PINNED_XFER (default 0): stage the pageable
          // source through a rotating 4-slot per-handle pinned scratch before
          // the async H2D. Pageable H2DAsync on the legacy stream serializes
          // the whole queue (M190a nsys @4096x8: ext_arr staging drains
          // ~6ms/cycle -- the reverse replay's numpy staging bridges pay one
          // full forward-graph drain each). Host memcpy to pinned completes
          // before the H2D is issued; the rotating slots keep any earlier
          // still-pending H2D from reading an overwritten slot. Byte-exact:
          // the kernel reads the same source bytes through the same
          // stream-ordered copy. Capture windows excluded (transfers poison
          // the window anyway).
          if (pinned_xfer_enabled && !capture_guard && pinned_enabled) {
            if (launcher_ctx.xfer_pin_cap < arr_sz) {
              const std::size_t new_cap = std::max<std::size_t>(arr_sz, 2 * launcher_ctx.xfer_pin_cap);
              for (int _i = 0; _i < 4; _i++) {
                if (launcher_ctx.xfer_pin[_i] != nullptr) {
                  HostMemoryPool::get_instance().release(launcher_ctx.xfer_pin_cap, launcher_ctx.xfer_pin[_i]);
                }
                launcher_ctx.xfer_pin[_i] =
                    HostMemoryPool::get_instance().allocate(new_cap, /*alignment=*/128,
                                                            /*exclusive=*/true);
              }
              launcher_ctx.xfer_pin_cap = new_cap;
            }
            const int _slot = launcher_ctx.xfer_pin_idx++ & 3;
            std::memcpy(launcher_ctx.xfer_pin[_slot], data_ptr, arr_sz);
            CUDADriver::get_instance().memcpy_host_to_device_async((void *)device_ptrs[data_ptr_idx],
                                                                   launcher_ctx.xfer_pin[_slot], arr_sz,
                                                                   active_stream);
          } else {
            if (t3_clean_capture && capture_guard) {
              t3_clean_h2d_capture((void *)device_ptrs[data_ptr_idx], data_ptr, arr_sz, active_stream);
            } else {
              CUDADriver::get_instance().memcpy_host_to_device_async((void *)device_ptrs[data_ptr_idx], data_ptr, arr_sz,
                                                                     active_stream);
            }
          }
          if (grad_ptr != nullptr) {
            DeviceAllocation grad_devalloc =
                executor->allocate_memory_on_device(arr_sz, (uint64 *)device_result_buffer);
            device_ptrs[grad_ptr_idx] = executor->get_device_alloc_info_ptr(grad_devalloc);
            transfers[grad_ptr_idx] = {grad_ptr, grad_devalloc};

            if (pinned_xfer_enabled && !capture_guard && pinned_enabled) {
              const int _gslot = launcher_ctx.xfer_pin_idx++ & 3;
              std::memcpy(launcher_ctx.xfer_pin[_gslot], grad_ptr, arr_sz);
              CUDADriver::get_instance().memcpy_host_to_device_async((void *)device_ptrs[grad_ptr_idx],
                                                                     launcher_ctx.xfer_pin[_gslot], arr_sz,
                                                                     active_stream);
            } else {
              if (t3_clean_capture && capture_guard) {
                t3_clean_h2d_capture((void *)device_ptrs[grad_ptr_idx], grad_ptr, arr_sz, active_stream);
              } else {
                CUDADriver::get_instance().memcpy_host_to_device_async((void *)device_ptrs[grad_ptr_idx], grad_ptr,
                                                                       arr_sz, active_stream);
              }
            }
          } else {
            device_ptrs[grad_ptr_idx] = nullptr;
          }
        }

        ctx.set_ndarray_ptrs(arg_id, (uint64)device_ptrs[data_ptr_idx], (uint64)device_ptrs[grad_ptr_idx]);
        ctx.resolve_graph_do_while_flag(arg_id, device_ptrs[data_ptr_idx]);
      } else if (arr_sz > 0) {
        // Ndarray
        DeviceAllocation *ptr = static_cast<DeviceAllocation *>(data_ptr);
        // Unwrapped raw ptr on device
        device_ptrs[data_ptr_idx] = executor->get_device_alloc_info_ptr(*ptr);

        if (grad_ptr != nullptr) {
          ptr = static_cast<DeviceAllocation *>(grad_ptr);
          device_ptrs[grad_ptr_idx] = executor->get_device_alloc_info_ptr(*ptr);
        } else {
          device_ptrs[grad_ptr_idx] = nullptr;
        }

        ctx.set_ndarray_ptrs(arg_id, (uint64)device_ptrs[data_ptr_idx], (uint64)device_ptrs[grad_ptr_idx]);
        ctx.resolve_graph_do_while_flag(arg_id, device_ptrs[data_ptr_idx]);
      }
    }
  }
  }  // !replay_argfast: parameter re-derivation skipped at the pointer fixpoint
  // On the default-stream fast path the post-HtoD `stream_synchronize` is redundant: HtoD goes on the null stream and
  // the subsequent `cuda_module->launch` reads `CUDAContext::stream_` (pinned to nullptr) so the kernel dispatch
  // serialises with the HtoD by null-stream ordering. Outside the fast path the barrier remains load-bearing because
  // HtoD on `active_stream` is async and per-group launches read it from a different stream.
  // CPU-10 补充 27: host-resident transfers bake host pageable pointers into
  // graph memcpy nodes plus a stream-ordered temp free at the end — poison the
  // window so the segment re-runs eagerly (which handles them the normal way).
  if (capture_guard && transfers.size() > 0) {
    Program::step_capture_poison(fmt::format(
        "host-resident external-array transfer inside capture window (kernel '{}', {} transfer(s))",
        offloaded_tasks.empty() ? std::string("<none>") : std::string(offloaded_tasks[0].name), transfers.size()));
  }
  if (transfers.size() > 0 && !default_stream_path && !(capture_guard && single_stream_explicit)) {
    CUDADriver::get_instance().stream_synchronize(active_stream);
  }
  char *host_result_buffer = (char *)ctx.get_context().result_buffer;
  if (ctx.result_buffer_size > 0) {
    ctx.get_context().result_buffer = (uint64 *)device_result_buffer;
  }
  // When launching on an explicit stream (active_stream != nullptr), two calls to the same kernel on different streams
  // would race on the shared per-handle arg_buffer: the second call's memcpy can overwrite the buffer while the first
  // kernel is still reading it.  Allocate a per-call ephemeral buffer in that case; the stream-ordered free below
  // ensures the memory stays live until the kernel finishes.
  char *device_arg_buffer = nullptr;
  void *ephemeral_arg_buffer = nullptr;
  // CPU-10 补充 27 (whole-step graph capture): inside a capture window the
  // per-handle persistent device scratch ALREADY holds this launch's args —
  // every handle was warmed by eager launches, and graph replay relies on the
  // step-invariant arg content the plan-layer audit guarantees. Skipping the
  // pinned staging + H2D upload keeps the captured graph pure kernel nodes
  // (replay adds zero memcpy traffic per step).
  // F4 (2026-12-04, cuda-bringup; ledger §76.5 追踪七 re-implementation): a
  // COLD slot (scratch absent or undersized, e.g. a fresh arg signature first
  // seen inside the window) no longer poisons the capture. The launch is
  // serviced in-window: a graph-lifetime pinned staging (frozen arg bytes,
  // parked in g_capture_private_pinned) + a malloc_async graph-owned device
  // buffer on the capture stream (bakes a graph memory node; address is
  // stable across replays, storage is released when the graph exec is
  // destroyed) + a captured H2D memcpy node re-broadcasting the frozen bytes
  // before the kernel node every replay — identical to eager's serial
  // H2D→kernel pairing. launcher_ctx is deliberately NOT written back: the
  // per-handle scratch keeps its cold semantics and grows on eager launches.
  // F7/缺陷E fix (2026-12-04, cuda-bringup; ledger §81.2): fast reuse is now
  // gated on BYTE IDENTITY between this launch's args and the shared
  // scratch's last-uploaded content (host-side shadow, maintained below by
  // every path that uploads into the scratch). The previous warm-only gate
  // baked stale pointers into the graph whenever an in-window launch's args
  // differed from the last eager upload of the same handle (batched-copy seg
  // tables hold per-cycle twin pointers -> exactly one ndarray_to_ndarray
  // family node per graph read a stale table: euler_qacc snapshot copied
  // nothing and a stale-dst write trashed the warp scratch, probe_fg_twinprobe
  // 实录). A mismatching launch is serviced by the F4 per-launch path below
  // (graph-lifetime arena buffer + frozen pinned staging + captured H2D node
  // — replay-correct, self-contained).
  // The shadow doubles as the recovered arg-skip bookkeeping (kernel_launcher.h
  // arg_shadow fields, §76.16 lost feature): bytes equal ⇒ the skip is proven,
  // bytes differ ⇒ fall through instead of silently reusing.
  const bool capture_arg_fast =
      capture_guard && launcher_ctx.arg_buffer_dev_ptr != nullptr &&
      ctx.arg_buffer_size <= launcher_ctx.arg_buffer_capacity &&
      launcher_ctx.arg_shadow_valid && launcher_ctx.arg_shadow != nullptr &&
      launcher_ctx.arg_shadow_cap >= ctx.arg_buffer_size &&
      std::memcmp(launcher_ctx.arg_shadow, ctx.get_context().arg_buffer, ctx.arg_buffer_size) == 0;
  // 九召(G 线 ① arg-staging 税): env 门控诊断 — 每次捕获期发射记录路径判定
  // (FAST=字节门跳过 / PRIV=补28私有 / COLD=F4 冷槽), 非 FAST 时打印与 shadow
  // 的首差异字节偏移(定位时变字段)。仅 stderr, 生产零开销(getenv 一次缓存)。
  {
    static const int argstage_dbg = std::getenv("QD_ARGSTAGE_DEBUG") != nullptr ? 1 : 0;
    if (argstage_dbg && capture_guard && !offloaded_tasks.empty()) {
      const char *path = capture_arg_fast ? "FAST" : "SLOW";
      std::fprintf(stderr, "[argstage] task=%s size=%zu path=%s",
                   offloaded_tasks.empty() ? "<none>" : offloaded_tasks[0].name.c_str(),
                   (std::size_t)ctx.arg_buffer_size, path);
      if (!capture_arg_fast && launcher_ctx.arg_shadow_valid && launcher_ctx.arg_shadow != nullptr &&
          launcher_ctx.arg_shadow_cap >= ctx.arg_buffer_size) {
        for (std::size_t i = 0; i < ctx.arg_buffer_size; ++i) {
          if (launcher_ctx.arg_shadow[i] != ctx.get_context().arg_buffer[i]) {
            std::uint64_t cur = 0, shad = 0;
            std::memcpy(&cur, ctx.get_context().arg_buffer + i, std::min<std::size_t>(8, ctx.arg_buffer_size - i));
            std::memcpy(&shad, launcher_ctx.arg_shadow + i, std::min<std::size_t>(8, ctx.arg_buffer_size - i));
            std::fprintf(stderr, " first_diff@%zu (shadow=%#lx cur=%#lx)", i, (unsigned long)shad,
                         (unsigned long)cur);
            break;
          }
        }
      } else if (!capture_arg_fast) {
        std::fprintf(stderr, " no-shadow (valid=%d dev=%d)", (int)launcher_ctx.arg_shadow_valid,
                     (int)(launcher_ctx.arg_buffer_dev_ptr != nullptr));
      }
      std::fprintf(stderr, "\n");
    }
  }
  char *host_arg_staging = nullptr;  // pinned host copy of ctx args (may be null ⇒ copy from ctx directly)
  char *host_arg_buffer_saved = nullptr;
  // CPU-10 补充 28: per-launch PRIVATE args (see Program::capture_private_args).
  // The kernel was recorded as multi-launch-with-different-args, so the shared
  // per-handle device scratch cannot simply hold the last capture-time args:
  // every node of this kernel would read them. Instead, each such launch gets
  // its own graph-lifetime pinned staging (frozen args) plus a captured H2D
  // memcpy node into the SHARED per-handle device scratch — replay then
  // reproduces eager's serial H2D→kernel pairing exactly, with no device
  // allocation nodes (whose addresses are not stable across replays).
  // D6-R2(十一召): while-body 冻结模式 — 条件体拒绝 H2D memcpy 节点
  // (instantiate CUDA error 1, 实测)。字节不匹配的捕获发射改为: 同步 H2D
  // (非 async, 不进图; 构建期立即执行一次)+ shadow 刷新 + kernel 节点直读
  // scratch。同步上传即已执行(非延迟节点)→ shadow 刷新与 R-DEF-3 纪律一致。
  bool r2_body_frozen = false;
  char *r2_ctx_block = nullptr;
  if (ctx.arg_buffer_size > 0 && capture_guard && Program::step_while_body_capture()) {
    // §165e 条件体发射统一冻结(FAST/SLOW 一并): 为本发射分配 graph 生命周期
    // pinned host 块 [RuntimeContext][arg bytes](256 对齐), 填充在下方链之后
    // (arg bytes 需含 set_ndarray_ptrs 的最终 device 指针), kernel 发射参数
    // 换成块地址(host_ctx_override)。
    // 依据(§165e 实录链): kernelParams = {&builder.RuntimeContext} 经
    // cuLaunchKernel 直接下发(cuda_context.cpp launch → arg_pointers.data()),
    // kernel 在**执行期**解引用该地址;而 LaunchContextBuilder 的
    // arg_buffer_/RuntimeContext 是 per-launch make_unique 堆分配
    // (launch_context_builder.cpp:51), Python 侧 launch_kernel 返回后即析构
    // — 回放期节点解引用的是已释放堆, 字节稳定性纯靠分配器不复用该块的
    // 运气(humanoid 体全 FAST 未踩爆; rod 体 5 个 SLOW 发射(_mul_m/eff_mul_
    // 家族, 字节≠shadow)在 solve2 建图回放即 CUDA_ERROR_ILLEGAL_ADDRESS,
    // compute-sanitizer/gdb 实录)。
    // 统一冻结后: 回放读捕获期字节快照 — ARG-STABILITY 契约(D6 sig 守卫
    // 同源: 标量零动态 + ndarray 指针跨步稳定)下与 eager 逐位同; 同核
    // multi-launch 不同参数各持私有块, 互不覆写。pinned host 内存内核可
    // 直读(PAGEABLE_MEMORY_ACCESS=1 实测 attr100=0 走 fault-migrate 亦可),
    // 无需任何 device 侧节点(条件体拒绝 H2D memcpy 节点, d53a7db 实录
    // error 1)。a02d516 的 device arena 冻结 + ctx.arg_buffer swap 在此
    // 发射形态对 kernel 不可见(param 是 host 结构体地址), 且 swap 使本
    // 函数后续全部 host 侧读者(F4/普通 staging memcpy、F7
    // eval_range_bound_ops)把 device 内存当 host 解引用 → rod SIGSEGV
    // (gdb 两栈 kernel_launcher.cpp:907/:947, __len=120)。
    // 块由 capture_register_private_pinned 挂 Program finalize 释放
    // (与 CPU-10 补充 28 同管道)。
    const std::size_t ctx_align = 256;
    const std::size_t ctx_off =
        (sizeof(RuntimeContext) + ctx_align - 1) / ctx_align * ctx_align;
    r2_ctx_block = static_cast<char *>(
        HostMemoryPool::get_instance().allocate(ctx_off + ctx.arg_buffer_size, ctx_align));
    if (r2_ctx_block == nullptr) {
      Program::step_capture_poison(
          fmt::format("while-body frozen ctx block short (need={}+{})",
                      ctx_off, ctx.arg_buffer_size));
    } else {
      Program::capture_register_private_pinned(r2_ctx_block, ctx_off + ctx.arg_buffer_size);
      r2_body_frozen = true;
    }
  }
  char *private_pinned = nullptr;
  if (!r2_body_frozen && ctx.arg_buffer_size > 0 && capture_guard && capture_arg_fast &&
      Program::capture_private_args()) {
    if (std::getenv("QD_CAPTURE_BACKTRACE") != nullptr) {
      _capbr_dump("p28", offloaded_tasks.empty() ? "<none>" : offloaded_tasks[0].name.c_str(),
                  ctx.arg_buffer_size, launcher_ctx.arg_buffer_dev_ptr, ctx.get_context().arg_buffer);
    }
    private_pinned = static_cast<char *>(HostMemoryPool::get_instance().allocate(ctx.arg_buffer_size, /*alignment=*/128));
    std::memcpy(private_pinned, ctx.get_context().arg_buffer, ctx.arg_buffer_size);
    Program::capture_register_private_pinned(private_pinned, ctx.arg_buffer_size);
    if (t3_clean_capture) {
      t3_clean_h2d_capture(launcher_ctx.arg_buffer_dev_ptr, private_pinned, ctx.arg_buffer_size, active_stream);
    } else {
      CUDADriver::get_instance().memcpy_host_to_device_async(launcher_ctx.arg_buffer_dev_ptr, private_pinned,
                                                             ctx.arg_buffer_size, active_stream);
    }
    // R-DEF-3 fix (2026-12-04; ledger §83.1.5): deliberately NO shadow
    // update here. This H2D is a GRAPH NODE - deferred execution. Recording
    // the bytes as "already uploaded" while an ABORTED window's node never
    // runs desyncs the shadow from the scratch's real content -> the first
    // post-abort eager cycle fast-reuses against stale scratch bytes
    // (rel=1.653e-02 one-cycle corruption, R-line §83.1). The shadow keeps
    // tracking eager/serial-truth only; the one extra eager re-upload after
    // a replay cycle is the cost of that guarantee.
    device_arg_buffer = static_cast<char *>(launcher_ctx.arg_buffer_dev_ptr);
    host_arg_buffer_saved = ctx.get_context().arg_buffer;
    ctx.get_context().arg_buffer = device_arg_buffer;
  } else if (!r2_body_frozen && ctx.arg_buffer_size > 0 && capture_guard && !capture_arg_fast) {
    // F4 cold-slot fallback (see the 补27 comment above): service the launch
    // inside the window with a capture-arena device buffer (zero driver calls
    // in-window) + frozen pinned staging + captured H2D node. Deliberately no
    // launcher_ctx write-back — the handle scratch stays cold for eager
    // growth.
    //
    // Why the arena and not malloc_async on the capture stream: an in-capture
    // malloc_async bakes a graph MEMORY ALLOC node into the exec, and CUDA
    // forbids re-launching an exec with live alloc nodes (second
    // cuGraphLaunch = CUDA_ERROR_INVALID_VALUE, empirical 2026-12-04). The
    // capture arena (CudaDevice ctor pre-growth, cuMemAlloc outside any
    // window) is plain device memory: the graph records only the memcpy +
    // kernel nodes and re-launches freely; storage lives for the device's
    // lifetime (QD_CUDA_CAPTURE_RESERVE budget). Arena exhaustion (or arena
    // disabled) → poison, the pre-F4 behavior.
    void *cold_dev = CUDADriver::get_instance().capture_arena_alloc(ctx.arg_buffer_size);
    if (cold_dev == nullptr) {
      Program::step_capture_poison(
          fmt::format("arg scratch not warm (have={} need={} ptr={}) and capture arena short",
                      launcher_ctx.arg_buffer_capacity, ctx.arg_buffer_size, (void *)launcher_ctx.arg_buffer_dev_ptr));
    } else {
      if (std::getenv("QD_CAPTURE_BACKTRACE") != nullptr) {
        _capbr_dump("f4", offloaded_tasks.empty() ? "<none>" : offloaded_tasks[0].name.c_str(),
                    ctx.arg_buffer_size, cold_dev, ctx.get_context().arg_buffer);
      }
      char *cold_pinned =
          static_cast<char *>(HostMemoryPool::get_instance().allocate(ctx.arg_buffer_size, /*alignment=*/128));
      std::memcpy(cold_pinned, ctx.get_context().arg_buffer, ctx.arg_buffer_size);
      Program::capture_register_private_pinned(cold_pinned, ctx.arg_buffer_size);
      if (t3_clean_capture) {
        // dst = 窗内新 arena 槽(设备生命周期, bump 不复用) → 同步灌即终态,
        // 图内零节点; 无需自愈式重灌。
        CUDADriver::get_instance().memcpy_host_to_device(cold_dev, cold_pinned, ctx.arg_buffer_size);
      } else {
        CUDADriver::get_instance().memcpy_host_to_device_async(cold_dev, cold_pinned, ctx.arg_buffer_size, active_stream);
      }
      device_arg_buffer = static_cast<char *>(cold_dev);
      host_arg_buffer_saved = ctx.get_context().arg_buffer;
      ctx.get_context().arg_buffer = device_arg_buffer;
    }
  } else if (!r2_body_frozen && ctx.arg_buffer_size > 0 && capture_arg_fast) {
    if (std::getenv("QD_CAPTURE_BACKTRACE") != nullptr) {
      _capbr_dump("fast", offloaded_tasks.empty() ? "<none>" : offloaded_tasks[0].name.c_str(),
                  ctx.arg_buffer_size, launcher_ctx.arg_buffer_dev_ptr, ctx.get_context().arg_buffer);
    }
    device_arg_buffer = static_cast<char *>(launcher_ctx.arg_buffer_dev_ptr);
    host_arg_buffer_saved = ctx.get_context().arg_buffer;
    ctx.get_context().arg_buffer = device_arg_buffer;
  } else if (!r2_body_frozen && replay_argfast) {
    // [M190] replay arg-skip: the per-handle device scratch already holds these
    // exact arg bytes (shadow-verified above). Re-bind the RuntimeContext to
    // the scratch without staging/upload/shadow-update (bytes unchanged; zero
    // H2D queue nodes). Mirrors the capture_arg_fast arm's arg_buffer swap.
    device_arg_buffer = static_cast<char *>(launcher_ctx.arg_buffer_dev_ptr);
    host_arg_buffer_saved = ctx.get_context().arg_buffer;
    ctx.get_context().arg_buffer = device_arg_buffer;
  } else if (!r2_body_frozen && ctx.arg_buffer_size > 0) {
    // §165e: R2-body SLOW 接管时此臂同样跳过(arg_buffer 保持 host, 无需
    // pinned staging/upload;捕获窗内其 H2D 亦为条件体拒绝形态)。
    if (pinned_enabled && (use_persistent_scratch || active_stream != nullptr)) {
      if (launcher_ctx.pinned_host_arg_cap < ctx.arg_buffer_size) {
        if (launcher_ctx.pinned_host_arg != nullptr) {
          HostMemoryPool::get_instance().release(launcher_ctx.pinned_host_arg_cap, launcher_ctx.pinned_host_arg);
          launcher_ctx.pinned_host_arg = nullptr;
        }
        const std::size_t new_cap = std::max<std::size_t>(ctx.arg_buffer_size, 2 * launcher_ctx.pinned_host_arg_cap);
        launcher_ctx.pinned_host_arg =
            static_cast<char *>(HostMemoryPool::get_instance().allocate(new_cap, /*alignment=*/128));
        launcher_ctx.pinned_host_arg_cap = new_cap;
      }
      std::memcpy(launcher_ctx.pinned_host_arg, ctx.get_context().arg_buffer, ctx.arg_buffer_size);
      host_arg_staging = launcher_ctx.pinned_host_arg;
    }
    if (use_persistent_scratch) {
      if (ctx.arg_buffer_size > launcher_ctx.arg_buffer_capacity) {
        if (launcher_ctx.arg_buffer_dev_ptr != nullptr) {
          CUDADriver::get_instance().mem_free_async(launcher_ctx.arg_buffer_dev_ptr, active_stream);
        }
        const std::size_t new_cap = std::max<std::size_t>(ctx.arg_buffer_size, 2 * launcher_ctx.arg_buffer_capacity);
      if (std::getenv("QD_CAPTURE_BACKTRACE") != nullptr) {
      std::fprintf(stderr, "[malloc-site] arg-scratch-grow stream=%p\n", (void *)active_stream);
    }
      CUDADriver::get_instance().malloc_async(&launcher_ctx.arg_buffer_dev_ptr, new_cap, active_stream);
        launcher_ctx.arg_buffer_capacity = new_cap;
      }
      device_arg_buffer = static_cast<char *>(launcher_ctx.arg_buffer_dev_ptr);
    } else {
    if (std::getenv("QD_CAPTURE_BACKTRACE") != nullptr) {
      std::fprintf(stderr, "[malloc-site] arg-ephemeral stream=%p\n", (void *)active_stream);
    }
      CUDADriver::get_instance().malloc_async(&ephemeral_arg_buffer, ctx.arg_buffer_size, active_stream);
      device_arg_buffer = static_cast<char *>(ephemeral_arg_buffer);
    }
    CUDADriver::get_instance().memcpy_host_to_device_async(device_arg_buffer,
                                                           host_arg_staging != nullptr ? host_arg_staging
                                                                                       : ctx.get_context().arg_buffer,
                                                           ctx.arg_buffer_size, active_stream);
    if (use_persistent_scratch && device_arg_buffer == launcher_ctx.arg_buffer_dev_ptr) {
      // Shared-scratch upload: refresh the byte shadow the capture-window
      // fast-reuse gate compares against. The staged bytes == ctx bytes by
      // construction (staging copy or direct), so shadow from ctx directly.
      update_arg_shadow(ctx.get_context().arg_buffer, ctx.arg_buffer_size);
      // [M190] qualify the replay arg-skip slot for THIS ctx object: scratch
      // now holds the pointer-fixpoint bytes, shadow valid, no host-external
      // transfers on this launch. Batch channel only (eager ctx builders never
      // steal the slot); a byte mismatch at a later replay falls through and
      // re-qualifies.
      if (argfast_enabled && !capture_guard && default_stream_path && transfers.empty() &&
          executor->get_program()->batch_replay_depth() > 0) {
        launcher_ctx.argfast_ctx = static_cast<void *>(&ctx.get_context());
        launcher_ctx.argfast_ok = true;
      }
    }
    host_arg_buffer_saved = ctx.get_context().arg_buffer;
    ctx.get_context().arg_buffer = device_arg_buffer;
    if (use_persistent_scratch && active_stream != nullptr) {
      launcher_ctx.scratch_stream = static_cast<void *>(active_stream);
    }
  }

  // Stage a device-side copy of `RuntimeContext` for the adstack sizer kernel on GPUs that cannot dereference plain
  // host pointers (`malloc` / `new`) from device code. CUDA's UVA only covers pinned / managed allocations; the
  // `std::make_unique<RuntimeContext>()` backing is neither. On drivers + kernels that expose HMM / system-allocated
  // memory the sizer can read the host pointer directly and we keep the zero-staging fast path; everywhere else
  // (Turing without HMM, Windows, older Linux without an HMM-capable driver) the host-pointer read faults with
  // `CUDA_ERROR_ILLEGAL_ADDRESS` at the next DtoH sync, so we fall back to a per-launch device copy. Gate is the
  // `PAGEABLE_MEMORY_ACCESS` device attribute rather than a compute-capability threshold: HMM availability is a
  // property of the driver + kernel combo, not the GPU architecture (sm_70 / V100 with a current HMM driver is fine;
  // sm_90 / H100 on a Windows host or with a pre-535 Linux driver still needs the fallback). We additionally skip
  // the staging for forward-only launches (no task has an adstack alloca, so `publish_adstack_metadata` early-returns
  // and the staged buffer would be pure waste).
  bool needs_sizer_device_ctx = false;
  for (const auto &task : offloaded_tasks) {
    if (!task.ad_stack.allocas.empty()) {
      needs_sizer_device_ctx = true;
      break;
    }
  }
  // Gate the HMM-shortcut on whether the device walks host page tables directly (attribute 100). This is a sharper
  // predicate than `supports_pageable_memory_access` (attribute 88, which is also true on Turing-class HMM where
  // the legacy fault-and-migrate path is unsafe under multi-process pressure). On Ampere+ the device reads host
  // memory through host page tables and the staging is redundant; on Turing/Volta we always stage.
  needs_sizer_device_ctx = needs_sizer_device_ctx && !CUDAContext::get_instance().uses_host_page_tables();
  void *device_context_ptr = nullptr;
  void *ephemeral_context_ptr = nullptr;
  if (needs_sizer_device_ctx) {
    if (use_persistent_scratch) {
      if (launcher_ctx.runtime_context_dev_ptr == nullptr) {
    if (std::getenv("QD_CAPTURE_BACKTRACE") != nullptr) {
      std::fprintf(stderr, "[malloc-site] rtctx-scratch stream=%p\n", (void *)active_stream);
    }
        CUDADriver::get_instance().malloc_async(&launcher_ctx.runtime_context_dev_ptr, sizeof(RuntimeContext),
                                                active_stream);
      }
      device_context_ptr = launcher_ctx.runtime_context_dev_ptr;
    } else {
    if (std::getenv("QD_CAPTURE_BACKTRACE") != nullptr) {
      std::fprintf(stderr, "[malloc-site] rtctx-ephemeral stream=%p\n", (void *)active_stream);
    }
      CUDADriver::get_instance().malloc_async(&ephemeral_context_ptr, sizeof(RuntimeContext), active_stream);
      device_context_ptr = ephemeral_context_ptr;
    }
    CUDADriver::get_instance().memcpy_host_to_device_async(device_context_ptr, &ctx.get_context(),
                                                           sizeof(RuntimeContext), active_stream);
  }

  // Adstack-cache invalidation bump - see `bump_writes_for_kernel_llvm` in `program/adstack_size_expr_eval.{h,cpp}`.
  bump_writes_for_kernel_llvm(executor->get_program(), &ctx, offloaded_tasks);

  // §165e 条件体冻结块填充: 此点 arg bytes 已含 set_ndarray_ptrs 写入的最终
  // device 指针与 bump 后状态, 快照进块并把 kernel param 换成块地址。
  void *r2_ctx_override = nullptr;
  if (r2_body_frozen) {
    const std::size_t ctx_align = 256;
    const std::size_t ctx_off =
        (sizeof(RuntimeContext) + ctx_align - 1) / ctx_align * ctx_align;
    auto *rc = reinterpret_cast<RuntimeContext *>(r2_ctx_block);
    *rc = ctx.get_context();
    char *ab = r2_ctx_block + ctx_off;
    std::memcpy(ab, ctx.get_context().arg_buffer, ctx.arg_buffer_size);
    rc->arg_buffer = ab;
    r2_ctx_override = rc;
  }

  if (ctx.has_graph_do_while()) {
    for (const auto &level : ctx.graph_do_while_levels) {
      QD_ASSERT(level.flag_dev_ptr);
    }
    launch_offloaded_tasks_with_do_while(ctx, cuda_module, offloaded_tasks, device_context_ptr);
  } else {
    launch_offloaded_tasks(ctx, cuda_module, offloaded_tasks, device_context_ptr, r2_ctx_override);
  }
  // Persistent scratch (default-stream path): no per-launch free for the per-handle `arg_buffer` / `runtime_context`
  // or the launcher-global `result_buffer`. All live until launcher destruction; the dtor handles the final
  // `mem_free_async`.  Ephemeral buffers (explicit-stream path) are freed below.
  // CPU-10 补充 27: no result readback inside a capture window — kernels
  // with host-consumed results also hit the synchronize() poison guard, so
  // the window is discarded and the segment re-run eagerly either way.
  if (ctx.result_buffer_size > 0 && !capture_guard) {
    if (pinned_enabled) {
      // capture-safe + true-async on the device side; the final host-visible
      // copy out of pinned staging is a blocking DtoH (result kernels are a
      // tiny minority of launches).
      if (launcher_ctx.pinned_host_result_cap < ctx.result_buffer_size) {
        if (launcher_ctx.pinned_host_result != nullptr) {
          HostMemoryPool::get_instance().release(launcher_ctx.pinned_host_result_cap, launcher_ctx.pinned_host_result);
          launcher_ctx.pinned_host_result = nullptr;
        }
        const std::size_t new_cap = std::max<std::size_t>(ctx.result_buffer_size, 2 * launcher_ctx.pinned_host_result_cap);
        launcher_ctx.pinned_host_result =
            static_cast<char *>(HostMemoryPool::get_instance().allocate(new_cap, /*alignment=*/128));
        launcher_ctx.pinned_host_result_cap = new_cap;
      }
      CUDADriver::get_instance().memcpy_device_to_host_async(launcher_ctx.pinned_host_result, device_result_buffer,
                                                             ctx.result_buffer_size, active_stream);
    } else {
      CUDADriver::get_instance().memcpy_device_to_host_async(host_result_buffer, device_result_buffer,
                                                             ctx.result_buffer_size, active_stream);
    }
  }
  // Copy data back to host. On the default-stream fast path the kernel ran on the null stream, so a sync
  // `cuMemcpyDtoH` (host-blocking, on null stream) sees the kernel's writes without an explicit cross-stream barrier
  // and host-drains the prior async `memcpy_device_to_host_async(host_result_buffer, ...)` queued on the same null
  // stream - the explicit `stream_synchronize(nullptr)` calls collapse to no-ops. Outside the fast path the barriers
  // remain load-bearing for cross-stream visibility (per-group kernel writes vs `active_stream` DtoH).
  if (transfers.size() > 0) {
    const bool need_post_sync = !default_stream_path && !(capture_guard && single_stream_explicit);
    if (need_post_sync) {
      CUDADriver::get_instance().stream_synchronize(active_stream);
    }
    for (auto itr = transfers.begin(); itr != transfers.end(); itr++) {
      auto &idx = itr->first;
      if (default_stream_path) {
        CUDADriver::get_instance().memcpy_device_to_host(itr->second.first, (void *)device_ptrs[idx],
                                                         ctx.array_runtime_sizes[idx.arg_id]);
      } else {
        CUDADriver::get_instance().memcpy_device_to_host_async(itr->second.first, (void *)device_ptrs[idx],
                                                               ctx.array_runtime_sizes[idx.arg_id], active_stream);
      }
    }
    if (need_post_sync) {
      CUDADriver::get_instance().stream_synchronize(active_stream);
    }
    for (auto itr = transfers.begin(); itr != transfers.end(); itr++) {
      executor->deallocate_memory_on_device(itr->second.second);
    }
  } else if (ctx.result_buffer_size > 0 && !default_stream_path) {
    CUDADriver::get_instance().stream_synchronize(active_stream);
  }
  if (ctx.result_buffer_size > 0 && pinned_enabled && launcher_ctx.pinned_host_result != nullptr && !capture_guard) {
    std::memcpy(host_result_buffer, launcher_ctx.pinned_host_result, ctx.result_buffer_size);
  }
  // Free per-call ephemeral buffers (explicit-stream path).  The free is stream-ordered: it won't execute until all
  // preceding work on active_stream (including the kernel reads) has completed.
  if (ephemeral_arg_buffer != nullptr) {
    CUDADriver::get_instance().mem_free_async(ephemeral_arg_buffer, active_stream);
  }
  if (ephemeral_context_ptr != nullptr) {
    CUDADriver::get_instance().mem_free_async(ephemeral_context_ptr, active_stream);
  }
  // CPU-10 补充 25: restore the builder-visible RuntimeContext to host storage.
  // The result_buffer swap above has the same lifetime issue (left pointing at
  // the launcher-global device result buffer), so both fields are restored
  // here — a LaunchContextBuilder must stay launch-reusable: the plan-AD
  // replay path re-binds and re-launches recorded builders, and host-side
  // accessors (`copy()`, adstack size-expression evaluator via
  // `array_ptrs`, `get_struct_ret_*`) legitimately expect host storage.
  if (host_arg_buffer_saved != nullptr) {
    ctx.get_context().arg_buffer = host_arg_buffer_saved;
  }
  if (ctx.result_buffer_size > 0) {
    ctx.get_context().result_buffer = (uint64 *)host_result_buffer;
  }
}

KernelLauncher::~KernelLauncher() {
  // Free per-handle and launcher-global persistent scratch. `mem_free_async` queues behind any in-flight kernel
  // reads on the default stream, so the bytes stay valid until the launcher actually goes away.
  for (auto &launcher_ctx : contexts_) {
    if (launcher_ctx.arg_buffer_dev_ptr != nullptr) {
      CUDADriver::get_instance().mem_free_async(launcher_ctx.arg_buffer_dev_ptr, nullptr);
    }
    if (launcher_ctx.runtime_context_dev_ptr != nullptr) {
      CUDADriver::get_instance().mem_free_async(launcher_ctx.runtime_context_dev_ptr, nullptr);
    }
    if (launcher_ctx.pinned_host_arg != nullptr) {
      HostMemoryPool::get_instance().release(launcher_ctx.pinned_host_arg_cap, launcher_ctx.pinned_host_arg);
    }
    if (launcher_ctx.pinned_host_result != nullptr) {
      HostMemoryPool::get_instance().release(launcher_ctx.pinned_host_result_cap, launcher_ctx.pinned_host_result);
    }
  }
  if (persistent_result_buffer_dev_ptr_ != nullptr) {
    CUDADriver::get_instance().mem_free_async(persistent_result_buffer_dev_ptr_, nullptr);
  }
}

namespace {
// M120: per-kernel register cap (`qd.kernel(maxnreg=...)`). Codegen stamps the
// cap as an nvvm.annotations "maxnreg" entry on every task function of the
// kernel module; the annotation rides inside the (serialized) LLVM module, so
// offline-cache-restored kernels keep it without any CompiledKernelData format
// change. At module load we read it back and hand it to the driver JIT as
// CU_JIT_MAX_REGISTERS — the semantic register-cap channel (the annotation
// itself is honored by ptxas only when the NVPTX backend supports the key).
int extract_maxnreg_from_annotations(llvm::Module &module) {
  int max_reg = 0;
  if (auto *annotations = module.getNamedMetadata("nvvm.annotations")) {
    for (auto *op_node : annotations->operands()) {
      if (op_node->getNumOperands() != 3) {
        continue;
      }
      auto *key_md = llvm::dyn_cast<llvm::MDString>(op_node->getOperand(1));
      if (key_md == nullptr || key_md->getString() != "maxnreg") {
        continue;
      }
      auto *val_md = llvm::dyn_cast<llvm::ConstantAsMetadata>(op_node->getOperand(2));
      if (val_md == nullptr) {
        continue;
      }
      auto *val_ci = llvm::dyn_cast<llvm::ConstantInt>(val_md->getValue());
      if (val_ci != nullptr) {
        max_reg = std::max(max_reg, static_cast<int>(val_ci->getZExtValue()));
      }
    }
  }
  return max_reg;
}
}  // namespace

KernelLauncher::Handle KernelLauncher::register_llvm_kernel(const LLVM::CompiledKernelData &compiled) {
  QD_ASSERT(compiled.arch() == Arch::cuda);

  if (!compiled.get_handle()) {
    auto handle = make_handle();
    auto index = handle.get_launch_id();
    contexts_.resize(index + 1);

    auto &ctx = contexts_[index];
    auto *executor = get_runtime_executor();

    auto data = compiled.get_internal_data().compiled_data.clone();
    const int maxnreg = data.module ? extract_maxnreg_from_annotations(*data.module) : 0;
    const auto &ll_compiled = static_cast<const LLVM::CompiledKernelData &>(compiled);
    const std::string &kkey = ll_compiled.kernel_key();

    // Populate ctx
    if (data.module == nullptr) {
      // W43B P0-1b: direct-cubin registration — skip the whole LLVM reload
      // chain (parse .ll / CloneModule / module print / hash / NVPTX / driver
      // JIT). The manager only takes this route when the key-aliased cubin
      // exists and handed us its bytes; here we just load them.
      const std::string &cubin = ll_compiled.transient_cubin();
      QD_ASSERT(!cubin.empty());
      CUDAContext::get_instance().make_current();
      void *cuda_module = nullptr;
      {
        [[maybe_unused]] auto _ = CUDAContext::get_instance().get_lock_guard();
        CUDADriver::get_instance().module_load_data_ex(&cuda_module, cubin.c_str(), 0, nullptr, nullptr);
      }
      ctx.jit_module = new JITModuleCUDA(cuda_module);
      ctx.parameters = &compiled.get_internal_data().args;
      ctx.offloaded_tasks = std::move(data.tasks);
      compiled.set_handle(handle);
      return *compiled.get_handle();
    }

    auto *jit_module = executor->create_jit_module(std::move(data.module), maxnreg, kkey);

    ctx.jit_module = jit_module;
    ctx.parameters = &compiled.get_internal_data().args;
    ctx.offloaded_tasks = std::move(data.tasks);

    compiled.set_handle(handle);
  }
  return *compiled.get_handle();
}

}  // namespace cuda
}  // namespace quadrants::lang
