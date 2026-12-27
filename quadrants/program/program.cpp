// Program, context for Quadrants program execution

#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>
#include "program.h"

#include <mutex>

#include "quadrants/ir/adstack_size_expr.h"
#include "quadrants/program/adstack_size_expr_eval.h"
#include "quadrants/ir/statements.h"
#include "quadrants/ir/type_factory.h"
#include "quadrants/program/extension.h"
#include "quadrants/program/launch_context_builder.h"
#include "quadrants/codegen/cpu/codegen_cpu.h"
#include "quadrants/struct/struct.h"
#include "quadrants/runtime/program_impls/metal/metal_program.h"
#include "quadrants/platform/cuda/detect_cuda.h"
#include "quadrants/system/timeline.h"
#include "quadrants/ir/snode.h"
#include "quadrants/ir/frontend_ir.h"
#include "quadrants/program/snode_expr_utils.h"
#include "quadrants/math/arithmetic.h"
#include "quadrants/rhi/arch.h"
#include "quadrants/rhi/common/host_memory_pool.h"

#ifdef QD_WITH_LLVM
#include "quadrants/runtime/program_impls/llvm/llvm_program.h"
#include "quadrants/codegen/llvm/struct_llvm.h"
#endif

#ifdef QD_WITH_VULKAN
#include "quadrants/runtime/program_impls/vulkan/vulkan_program.h"
#include "quadrants/rhi/vulkan/vulkan_loader.h"
#endif
#ifdef QD_WITH_METAL
#include "quadrants/runtime/program_impls/metal/metal_program.h"
#include "quadrants/rhi/metal/metal_api.h"
#endif  // QD_WITH_METAL

#if defined(_M_X64) || defined(__x86_64)
// For _MM_SET_FLUSH_ZERO_MODE
#include <xmmintrin.h>
#if defined(QD_WITH_CUDA)
#include "quadrants/rhi/cuda/cuda_context.h"
// D6 (step-graph conditional iteration): the pre-built loop-control kernel
// fatbin + the CUDA-12.4 conditional-node param layout (GraphNodeParams) and
// the shared per-SM fatbin loader on GraphManager.
#include "quadrants/runtime/cuda/graph_manager.h"
#include "quadrants/runtime/cuda/graph_step_while_cond_fatbin.h"
#endif
#endif  // defined(_M_X64) || defined(__x86_64)

namespace quadrants::lang {
std::atomic<int> Program::num_instances_;

Program::Program(Arch desired_arch)
    : snode_rw_accessors_bank_(this), adstack_cache_(std::make_unique<AdStackCache>(this)) {
  QD_TRACE("Program initializing...");

  // For performance considerations and correctness of QuantFloatType operations, we force floating-point operations to
  // flush to zero on all backends (including CPUs).
#if defined(_M_X64) || defined(__x86_64)
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
#endif  // defined(_M_X64) || defined(__x86_64)
#if defined(__arm64__) || defined(__aarch64__)
  // Enforce flush to zero on arm64 CPUs
  // https://developer.arm.com/documentation/100403/0201/register-descriptions/advanced-simd-and-floating-point-registers/aarch64-register-descriptions/fpcr--floating-point-control-register?lang=en
  std::uint64_t fpcr;
  __asm__ __volatile__("");
  __asm__ __volatile__("MRS %0, FPCR" : "=r"(fpcr));
  __asm__ __volatile__("");
  __asm__ __volatile__("MSR FPCR, %0" : : "ri"(fpcr | (1 << 24)));  // Bit 24 is FZ
  __asm__ __volatile__("");
#endif  // defined(__arm64__) || defined(__aarch64__)
  auto &config = compile_config_;
  config = default_compile_config;
  config.arch = desired_arch;
  config.fit();
  stream_manager_ = StreamManager(config.arch);

  profiler = make_profiler(config.arch, config.kernel_profiler);
  if (arch_uses_llvm(config.arch)) {
#ifdef QD_WITH_LLVM
    program_impl_ = std::make_unique<LlvmProgramImpl>(config, profiler.get());
#else
    QD_ERROR("This quadrants is not compiled with LLVM");
#endif
  } else if (config.arch == Arch::metal) {
#ifdef QD_WITH_METAL
    QD_ASSERT(metal::is_metal_api_available());
    program_impl_ = std::make_unique<MetalProgramImpl>(config);
#else
    QD_ERROR("This quadrants is not compiled with Metal")
#endif
  } else if (config.arch == Arch::vulkan) {
#ifdef QD_WITH_VULKAN
    QD_ASSERT(vulkan::is_vulkan_api_available());
    program_impl_ = std::make_unique<VulkanProgramImpl>(config);
#else
    QD_ERROR("This quadrants is not compiled with Vulkan")
#endif
  } else {
    QD_NOT_IMPLEMENTED
  }

  // program_impl_ should be set in the if-else branch above
  QD_ASSERT(program_impl_);
  program_impl_->program = this;

  Device *compute_device = nullptr;
  compute_device = program_impl_->get_compute_device();
  // Must have handled all the arch fallback logic by this point.
  QD_ASSERT_INFO(num_instances_ == 0, "Only one instance at a time");
  total_compilation_time_ = 0;
  num_instances_ += 1;
  SNode::counter = 0;

  result_buffer = nullptr;
  finalized_ = false;

  if (!is_extension_supported(config.arch, Extension::assertion)) {
    if (config.check_out_of_bound) {
      QD_WARN("Out-of-bound access checking is not supported on arch={}", arch_name(config.arch));
      config.check_out_of_bound = false;
    }
  }

  Timelines::get_instance().set_enabled(config.timeline);

  QD_TRACE("Program ({}) arch={} initialized.", fmt::ptr(this), arch_name(config.arch));
}

TypeFactory &Program::get_type_factory() {
  QD_WARN(
      "Program::get_type_factory() will be deprecated, Please use "
      "TypeFactory::get_instance()");
  return TypeFactory::get_instance();
}

const CompiledKernelData *Program::load_fast_cache(const std::string &checksum,
                                                   const std::string &kernel_name,
                                                   const CompileConfig &compile_config,
                                                   const DeviceCapabilityConfig &device_caps) {
  auto &mgr = program_impl_->get_kernel_compilation_manager();
  return mgr.load_fast_cache(checksum, kernel_name, compile_config, device_caps);
}

Function *Program::create_function(const FunctionKey &func_key) {
  QD_TRACE("Creating function {}...", func_key.get_full_name());
  functions_.emplace_back(std::make_unique<Function>(this, func_key));
  QD_ASSERT(function_map_.count(func_key) == 0);
  function_map_[func_key] = functions_.back().get();
  return functions_.back().get();
}

Kernel &Program::create_kernel(const std::function<void(Kernel *)> &body,
                               const std::string &name,
                               AutodiffMode autodiff_mode) {
  auto func = std::make_unique<Kernel>(*this, body, name, autodiff_mode);
  kernels.push_back(std::move(func));
  return *kernels.back();
}

CompileResult Program::compile_kernel(const CompileConfig &compile_config,
                                      const DeviceCapabilityConfig &device_caps,
                                      const Kernel &kernel_def) {
  auto start_t = Time::get_time();
  QD_AUTO_PROF;
  auto &mgr = program_impl_->get_kernel_compilation_manager();
  CompileResult compile_result = mgr.load_or_compile(compile_config, device_caps, kernel_def);
  total_compilation_time_ += Time::get_time() - start_t;
  return compile_result;
}

void Program::launch_kernel_in_batch(const CompiledKernelData &compiled_kernel_data, LaunchContextBuilder &ctx) {
  // [R5c] See program.h. Skips: eager diagnose capture (batch captures once), the
  // per-launch overflow poll (batch polls once), and the LLVM debug runtime check.
  num_offloaded_tasks_on_last_call_ = compiled_kernel_data.num_tasks();
  // [P3③ QD_LAUNCH_REPLAY_FAST] Mark the replay channel for the gfx fast path.
  ++batch_replay_depth_;
  try {
    program_impl_->get_kernel_launcher().launch_kernel(compiled_kernel_data, ctx);
  } catch (...) {
    --batch_replay_depth_;
    throw;
  }
  --batch_replay_depth_;
}

void Program::launch_kernel(const CompiledKernelData &compiled_kernel_data, LaunchContextBuilder &ctx) {
  // CPU-10 补充 26 (capture diag): per-launch current-stream trace
#ifdef QD_WITH_CUDA
  if (std::getenv("QD_CAPTURE_BACKTRACE") != nullptr) {
    std::fprintf(stderr, "[lk] cur_stream=%p\n",
                 quadrants::lang::CUDAContext::get_instance().get_stream());
  }
#endif
  // Diagnose-snapshot capture strategy depends on when the overflow check fires relative to ctx lifetime:
  //   - SPIR-V backends poll the overflow flag at `synchronize()` time, by which point the launch ctx is
  //     long gone; capture eagerly here, before the CPU launcher's `set_host_accessible_ndarray_ptrs`
  //     overwrites `array_ptrs[(arg_id, DATA_PTR_POS)]` from the original `DeviceAllocation *` handle.
  //   - LLVM backends poll the overflow flag in `check_adstack_overflow_and_assert` below, while ctx is
  //     still in scope. Stash the pointer; the diagnose path captures lazily on the rare overflow case.
  const bool defer_to_overflow_path = arch_uses_llvm(compiled_kernel_data.arch());
  if (defer_to_overflow_path) {
    adstack_cache_->set_pending_launch_ctx(&ctx);
  } else {
    adstack_cache_->capture_diagnose_snapshot(ctx);
  }
  num_offloaded_tasks_on_last_call_ = compiled_kernel_data.num_tasks();
  program_impl_->get_kernel_launcher().launch_kernel(compiled_kernel_data, ctx);
  if (compile_config().debug && arch_uses_llvm(compiled_kernel_data.arch())) {
    program_impl_->check_runtime_error(result_buffer);
  }
  // Free per-launch poll on the pinned-host adstack overflow flag. Catches DLPack-bypass mutations and
  // pre-pass undersizing within one Quadrants Python entry of the offending launch, including in async
  // release loops that never call `qd.sync()`. SPIR-V backends' poll stays in `synchronize_and_assert()`
  // because their overflow buffer needs `wait_idle()` to be coherent.
  try {
    program_impl_->check_adstack_overflow_and_assert();
  } catch (...) {
    if (defer_to_overflow_path) {
      adstack_cache_->set_pending_launch_ctx(nullptr);
    }
    throw;
  }
  if (defer_to_overflow_path) {
    adstack_cache_->set_pending_launch_ctx(nullptr);
  }
}

void Program::materialize_runtime() {
  program_impl_->materialize_runtime(profiler.get(), &result_buffer);
}

static void remove_rw_accessor_cache(SNode *parent_snode, SNodeRwAccessorsBank *snode_rw_accessors_bank) {
  for (int i = 0; i < (int)parent_snode->ch.size(); i++) {
    auto child_snode = parent_snode->ch[i].get();
    if (child_snode->type == SNodeType::place) {
      snode_rw_accessors_bank->remove_cached_kernels(child_snode);
    }
    remove_rw_accessor_cache(child_snode, snode_rw_accessors_bank);
  }
}

void Program::destroy_snode_tree(SNodeTree *snode_tree) {
  QD_ASSERT(arch_uses_llvm(compile_config().arch) || compile_config().arch == Arch::vulkan);

  // When accessing a qd.field at Python scope, SNodeRwAccessorsBank creates a Quadrants Kernel to read/write the field
  // in a JIT manner, which caches the compiled JIT Kernel so as to avoid recompilation when accessing the same field.

  // This cache uses the place-SNode's address (SNode*) as the key, which becomes unsafe once the SNodeTree gets
  // destroyed and that place-SNode's address gets reused by another SNode. We have to remove all cached kernels upon
  // SNodeTree destruction.
  SNode *root = snode_tree->root();

  // Traverse SNodeTree to remove all cached RWAccessor kernels
  remove_rw_accessor_cache(root, &snode_rw_accessors_bank_);

  program_impl_->destroy_snode_tree(snode_tree);
  free_snode_tree_ids_.push(snode_tree->id());
  // The destroyed tree's `SNode *`s are about to be freed; cached entries pointing into them must go.
  snode_id_cache_.clear();
  // C0-S: same invalidation contract as add_snode_tree -- cached artifacts
  // referencing the destroyed tree must never be re-served (the python side
  // clears its kernel caches in SNodeTree.destroy(); the artifact cache must
  // not hand them back).
  program_impl_->get_kernel_compilation_manager().bump_cache_epoch();
}

SNodeTree *Program::add_snode_tree(std::unique_ptr<SNode> root, bool compile_only) {
  const int id = allocate_snode_tree_id();
  auto tree = std::make_unique<SNodeTree>(id, std::move(root));
  tree->root()->set_snode_tree_id(id);
  if (compile_only) {
    program_impl_->compile_snode_tree_types(tree.get());
  } else {
    program_impl_->materialize_snode_tree(tree.get(), result_buffer);
  }
  if (id < snode_trees_.size()) {
    snode_trees_[id] = std::move(tree);
  } else {
    QD_ASSERT(id == snode_trees_.size());
    snode_trees_.push_back(std::move(tree));
  }
  // Wipe so any negative `nullptr` entry in the cache does not shadow an snode id newly satisfiable by this tree.
  snode_id_cache_.clear();
  // C0-S: a second (or later) SNodeTree invalidates every compiled kernel's
  // field bindings on the LLVM backend (they bake tree ids).  Segment the
  // compilation cache so recompiles are forced; the python side clears its
  // kernel caches on the same event (FieldsBuilder._finalize), mirroring
  // SNodeTree.destroy().
  if (id >= 1) {
    program_impl_->get_kernel_compilation_manager().bump_cache_epoch();
  }
  return snode_trees_[id].get();
}

SNode *Program::get_snode_root(int tree_id) {
  return snode_trees_[tree_id]->root();
}

void Program::synchronize() {
  program_impl_->synchronize();
}

void Program::synchronize_and_assert() {
  program_impl_->synchronize_and_assert();
  // A53: kernel printf goes to std::cout when the PythonPrintBuffer is
  // disabled (no wrapped stdout) -- flush here so the documented
  // "prints take effect at qd.sync()" lands in capfd at the sync point
  // instead of whenever the C runtime buffer drains. The buffered path is
  // flushed by PyQuadrants.sync() (Python side); this flush is a no-op there.
  std::cout.flush();
  std::fflush(stdout);
}

void Program::check_adstack_overflow_and_assert() {
  // CPU-10 补充 26 (capture line): the overflow poll reads a device flag
  // (host-blocking synchronize) — illegal while a stream-capture window is
  // open. Skip the poll during capture; the flag stays pending and the next
  // post-capture poll reports it (at-most-one-batch delay, detector semantics
  // preserved).
  if (capture_active()) {
    return;
  }
  program_impl_->check_adstack_overflow_and_assert();
}

StreamSemaphore Program::flush() {
  return program_impl_->flush();
}

int Program::subgroup_size() const {
  // CUDA / AMDGPU / CPU have arch-fixed subgroup widths; ``subgroup_size(Arch)`` returns those constants directly so we
  // don't need to consult the device caps.
  if (compile_config_.arch == Arch::cuda) {
    return kCudaWarpSize;
  }
  if (compile_config_.arch == Arch::amdgpu) {
    return kAmdgpuWaveSize;
  }
  if (arch_is_cpu(compile_config_.arch)) {
    // CPU backend: every thread is its own subgroup (the "virtual subgroup" model documented in
    // ``qd.simt.subgroup``'s user guide) - all subgroup collectives degenerate to identities and
    // ``log2_group_size()`` (used as the ``log2_size`` template argument by the full-subgroup
    // wrappers) is 0, which every shuffle-butterfly unrolls to a no-op.
    return 1;
  }
  // Vulkan / Metal: read the value the device-creation path probed into ``DeviceCapability::spirv_subgroup_size``.
  // ``get_device_caps`` is a copy, but the call is cold (called from
  // ``qd.simt.subgroup.{group_size,log2_group_size}()`` at compile time, not per launch).  Fall back to 0 if the cap
  // hasn't been set yet (e.g. before runtime materialization); callers can re-query after init.
  auto caps = program_impl_->get_device_caps();
  return static_cast<int>(caps.get(DeviceCapability::spirv_subgroup_size));
}

namespace {

SNode *find_snode_by_id_recursive(SNode *root, int snode_id) {
  if (root == nullptr) {
    return nullptr;
  }
  if (root->id == snode_id) {
    return root;
  }
  for (auto &child : root->ch) {
    if (auto *hit = find_snode_by_id_recursive(child.get(), snode_id)) {
      return hit;
    }
  }
  return nullptr;
}

}  // namespace

SNode *Program::get_snode_by_id(int snode_id) {
  auto it = snode_id_cache_.find(snode_id);
  if (it != snode_id_cache_.end())
    return it->second;
  for (auto &tree : snode_trees_) {
    if (auto *hit = find_snode_by_id_recursive(tree->root(), snode_id)) {
      snode_id_cache_[snode_id] = hit;
      return hit;
    }
  }
  snode_id_cache_[snode_id] = nullptr;
  return nullptr;
}

int Program::get_snode_tree_size() {
  return snode_trees_.size();
}

Kernel &Program::get_snode_reader(SNode *snode) {
  QD_ASSERT(snode->type == SNodeType::place);
  auto kernel_name = fmt::format("snode_reader_{}", snode->id);
  auto &ker = create_kernel([snode, this](Kernel *kernel) {
    ExprGroup indices;
    for (int i = 0; i < snode->num_active_indices; i++) {
      auto argload_expr = Expr::make<ArgLoadExpression>(std::vector<int>{i}, PrimitiveType::i32);
      argload_expr->type_check(&this->compile_config());
      indices.push_back(std::move(argload_expr));
    }
    ASTBuilder &builder = kernel->context->builder();
    auto ret =
        Stmt::make<FrontendReturnStmt>(ExprGroup(builder.expr_subscript(Expr(snode_to_fields_.at(snode)), indices)));
    builder.insert(std::move(ret));
  });
  ker.name = kernel_name;
  ker.is_accessor = true;
  for (int i = 0; i < snode->num_active_indices; i++)
    ker.insert_scalar_param(PrimitiveType::i32);
  ker.insert_ret(snode->dt);
  ker.finalize_params();
  ker.finalize_rets();
  return ker;
}

Kernel &Program::get_snode_writer(SNode *snode) {
  QD_ASSERT(snode->type == SNodeType::place);
  auto kernel_name = fmt::format("snode_writer_{}", snode->id);
  auto &ker = create_kernel([snode, this](Kernel *kernel) {
    ExprGroup indices;
    for (int i = 0; i < snode->num_active_indices; i++) {
      auto argload_expr = Expr::make<ArgLoadExpression>(std::vector<int>{i}, PrimitiveType::i32);
      argload_expr->type_check(&this->compile_config());
      indices.push_back(std::move(argload_expr));
    }
    ASTBuilder &builder = kernel->context->builder();
    auto expr = builder.expr_subscript(Expr(snode_to_fields_.at(snode)), indices);
    expr.type_check(&this->compile_config());
    auto argload_expr =
        Expr::make<ArgLoadExpression>(std::vector<int>{snode->num_active_indices}, snode->dt->get_compute_type());
    argload_expr->type_check(&this->compile_config());
    builder.insert_assignment(expr, argload_expr, expr->dbg_info);
  });
  ker.name = kernel_name;
  ker.is_accessor = true;
  for (int i = 0; i < snode->num_active_indices; i++)
    ker.insert_scalar_param(PrimitiveType::i32);
  ker.insert_scalar_param(snode->dt);
  ker.finalize_params();
  ker.finalize_rets();
  return ker;
}

uint64 Program::fetch_result_uint64(int i) {
  return program_impl_->fetch_result_uint64(i, result_buffer);
}

void Program::dump_cache_data_to_disk() {
  program_impl_->dump_cache_data_to_disk();
}

void Program::run_need_finalizing() {
  program_impl_->run_need_finalizing();
}

// CPU-10 补充 28: graph-lifetime private pinned stagings (frozen arg bytes
// re-read by the replayed memcpy nodes). Declared before first use (finalize).
namespace {
std::vector<std::pair<void *, std::size_t>> g_capture_private_pinned;
}  // namespace

void Program::finalize() {
  if (finalized_) {
    return;
  }

  // Notify the backend that teardown has started before the two teardown syncs below. On LLVM this flips
  // `LlvmProgramImpl::finalizing_` so `check_adstack_overflow()` short-circuits: otherwise a pending overflow flag from
  // a kernel the user never synced explicitly would throw into the Program destructor path.
  program_impl_->pre_finalize();

  synchronize();
  QD_TRACE("Program finalizing...");

  synchronize();
  if (arch_uses_llvm(compile_config().arch)) {
    program_impl_->finalize();
  }

  Stmt::reset_counter();

#ifdef QD_WITH_CUDA
  if (compile_config_.arch == Arch::cuda) {
    // CPU-10 补充 27: release captured whole-step graph execs at teardown
    // (each wraps a cudaGraphExec; the capture stream itself is torn down
    // with the CUDA context).
    for (void *exec : step_graph_execs_) {
      if (exec != nullptr) {
        CUDAContext::get_instance().make_current();
        CUDADriver::get_instance().graph_exec_destroy(exec);
      }
    }
    step_graph_execs_.clear();
    // D6: release retained segment cuGraphs + while-wrapper graphs and their
    // device iteration counters.
    for (void *def : step_graph_defs_) {
      if (def != nullptr) {
        CUDAContext::get_instance().make_current();
        CUDADriver::get_instance().graph_destroy(def);
      }
    }
    step_graph_defs_.clear();
    for (auto &meta : step_graph_while_) {
      if (meta.graph != nullptr) {
        CUDAContext::get_instance().make_current();
        CUDADriver::get_instance().graph_destroy(meta.graph);
      }
      if (meta.iters_dev != nullptr) {
        CUDAContext::get_instance().make_current();
        CUDADriver::get_instance().mem_free(meta.iters_dev);
      }
    }
    step_graph_while_.clear();
    // CPU-10 补充 28: release the graph-lifetime private-args pinned stagings.
    // F4 fix (2026-12-04): the stagings come from HostMemoryPool (mmap-backed
    // sub-allocator), NOT cuMemAllocHost — releasing them via
    // CUDADriver::mem_free_host fails with CUDA_ERROR_INVALID_VALUE (observed
    // at finalize in the F4 cold-slot probe). Use the pool's own release,
    // matching the allocate() call site in kernel_launcher.cpp.
    for (auto &[ptr, bytes] : g_capture_private_pinned) {
      if (ptr != nullptr) {
        HostMemoryPool::get_instance().release(bytes, ptr);
      }
    }
    g_capture_private_pinned.clear();
  }
#endif

  finalized_ = true;
  num_instances_ -= 1;
  program_impl_->dump_cache_data_to_disk();
  program_impl_->run_need_finalizing();
  compile_config_ = default_compile_config;
  QD_TRACE("Program ({}) finalized_.", fmt::ptr(this));

  // Reset memory pool
  HostMemoryPool::get_instance().reset();
}

int Program::default_block_dim(const CompileConfig &config) {
  if (arch_is_cpu(config.arch)) {
    return config.cpu_fixed_block_dim;
  } else {
    return config.default_gpu_block_dim;
  }
}

void Program::print_memory_profiler_info() {
  program_impl_->print_memory_profiler_info(snode_trees_, result_buffer);
}

std::size_t Program::get_snode_num_dynamically_allocated(SNode *snode) {
  return program_impl_->get_snode_num_dynamically_allocated(snode, result_buffer);
}

Ndarray *Program::create_ndarray(const DataType type,
                                 const std::vector<int> &shape,
                                 ExternalArrayLayout layout,
                                 bool zero_fill,
                                 const DebugInfo &dbg_info,
                                 bool host_visible) {
  auto arr = std::make_unique<Ndarray>(this, type, shape, layout, dbg_info, host_visible);
  if (zero_fill) {
    Arch arch = compile_config().arch;
    // CPU-10 补充 32: on CUDA the allocation path (CudaDevice::allocate_memory) already
    // sync-memsets every fresh buffer to zero, so the extra fill here was a redundant
    // second managed-memory memset per creation (~2µs driver work each; the AD twin
    // pool allocates ~291 buffers/cycle → measurable). Keep the explicit fill on
    // cpu/amdgpu where the allocation path does not guarantee zeroed memory.
    if (arch == Arch::cuda) {
      adstack_cache_->bump_ndarray_data_gen(&arr->ndarray_alloc_);
    } else if (arch_is_cpu(arch) || arch == Arch::amdgpu) {
      fill_ndarray_fast_u32(arr.get(), /*data=*/0);  // NOLINT
    } else {
      Stream *stream = program_impl_->get_compute_device()->get_compute_stream();
      auto [cmdlist, res] = stream->new_command_list_unique();
      QD_ASSERT(res == RhiResult::success);
      cmdlist->buffer_fill(arr->ndarray_alloc_.get_ptr(0), arr->get_element_size() * arr->get_nelement(),
                           /*data=*/0);
      stream->submit_synced(cmdlist.get());
    }
  }
  auto arr_ptr = arr.get();
  ndarrays_.insert({arr_ptr, std::move(arr)});
  return arr_ptr;
}

std::atomic<int> g_program_capture_depth{0};
void *g_program_capture_stream{nullptr};

bool program_capture_depth() {
  return g_program_capture_depth.load(std::memory_order_relaxed) > 0;
}

void *program_capture_stream() {
  return g_program_capture_stream;
}

void Program::reset_current_cuda_stream() {
  // CPU-10 补充 26 (capture line): during a stream-capture window the reset
  // would yank every launch off the capturing stream (kernel.py's per-launch
  // finally calls this) — keep launches ON the capture stream so they are
  // recorded; the window's own teardown restores stream state.
  if (program_capture_depth() > 0) {
    return;
  }
  stream_manager().set_current_stream(reinterpret_cast<uint64>(default_stream_));  // 0 ⇒ legacy null stream
}

void Program::set_default_cuda_stream(uint64 stream_handle) {
  default_stream_ = reinterpret_cast<void *>(stream_handle);
  // the default stream IS the launch stream from this moment (whole-step
  // stream capture sets it once; every qd_stream=None launch inherits it)
  stream_manager().set_current_stream(reinterpret_cast<uint64>(stream_handle));
}

void Program::capture_begin() {
  ++g_program_capture_depth;
}

void Program::capture_begin(uint64 stream_handle) {
  g_program_capture_stream = reinterpret_cast<void *>(stream_handle);
  ++g_program_capture_depth;
}

void Program::capture_end() {
  QD_ASSERT(g_program_capture_depth.load() > 0);
  if (--g_program_capture_depth == 0 && !capture_deferred_erases_.empty()) {
    // CPU-10 补充 26 (capture line): the parked Ndarrays were created INSIDE
    // the capture window — their device memory is graph memory nodes
    // (malloc_async/memset on the capture stream). Freeing them at
    // capture_end would (a) free stream-ordered memory with a mismatched
    // free path (INVALID_VALUE) and (b) pull memory out from under the
    // instantiated graph. They stay resident with the graph; the entries
    // are reclaimed at program teardown (ndarrays_ map destruction).
    // Productized graph lifecycle will tie them to the graph exec release.
    capture_deferred_erases_.clear();
    capture_deferred_erases_.shrink_to_fit();
    g_program_capture_stream = nullptr;
  }
}

// ---------------------------------------------------------------------------
// CPU-10 补充 27: whole-step CUDA graph (segment capture + replay).
//
// A recorded launch segment re-issued inside cuStreamBeginCapture materializes
// as one cudaGraph; each later step replays it with one cuGraphLaunch. The
// launcher keeps per-launch host work but routes the dispatches to the capture
// stream (program default stream) and SKIPS the per-launch H2D arg upload /
// DtoH result readback: the per-handle persistent device scratch already holds
// the args (written by the warmup eager steps), and graph replay relies on the
// step-invariant arg content the plan-layer audit guarantees.
// ---------------------------------------------------------------------------

namespace {
// Poison flag for the OPEN capture window. Process-global like
// g_program_capture_depth because the launcher's capture guards are
// process-global too (kernel_launcher.cpp reads program_capture_depth()).
std::atomic<bool> g_step_capture_poisoned{false};
// CPU-10 补充 28: per-launch private-args mode for the open window. The
// Python record layer detects kernels launched MULTIPLE times per step with
// different args and toggles this around their capture-time launches: the
// per-HANDLE persistent arg scratch is shared by every node of that kernel,
// so a graph replay would feed all its nodes the LAST written args (eager is
// serial-safe; graph nodes all read the frozen content). Private-args launches
// get their own graph-lifetime pinned+device buffers instead.
std::atomic<bool> g_capture_private_args{false};
}  // namespace

// D6-R2: while-body 捕获 pending 状态(进程全局 — 与捕获窗口 poison 同纪律;
// 单线程求解会话下等价于 per-program 语义)。
Program::StepWhilePending Program::step_while_pending_{};
void *Program::freeze_upload_stream_{nullptr};

void *Program::freeze_upload_stream() {
  return freeze_upload_stream_;
}

void Program::set_capture_private_args(bool on) {
  g_capture_private_args.store(on, std::memory_order_relaxed);
}

bool Program::capture_private_args() {
  return g_capture_private_args.load(std::memory_order_relaxed);
}

void Program::capture_register_private_pinned(void *ptr, std::size_t bytes) {
  g_capture_private_pinned.push_back({ptr, bytes});
}

void Program::step_capture_poison(const std::string &reason) {
  if (!g_step_capture_poisoned.exchange(true, std::memory_order_relaxed)) {
    QD_WARN("step-graph capture poisoned: {}", reason);
  }
}

bool Program::capture_poisoned() {
  return g_step_capture_poisoned.load(std::memory_order_relaxed);
}



namespace {
// cuStreamBeginCaptureToGraph 的 CUgraphEdgeData(CUDA 13 头布局: 3 x u8 + 5
// 保留字节)。零初始化 = CU_GRAPH_DEPENDENCY_TYPE_DEFAULT = 两节点标准全
// 序列化 + 内存可见性 — nested_end 恢复整步捕获时 WHILE→post 依赖边的语义。
struct GraphEdgeData {
  unsigned char from_port{0};
  unsigned char to_port{0};
  unsigned char type{0};
  unsigned char reserved[5] = {0, 0, 0, 0, 0};
};
static_assert(sizeof(GraphEdgeData) == 8, "CUgraphEdgeData layout");
}  // namespace

bool Program::step_capture_begin() {
#ifdef QD_WITH_CUDA
  if (compile_config_.arch != Arch::cuda) {
    return false;
  }
  // 新窗口不含 nested WHILE(除非本窗口内再次走 step_while_nested_end)
  step_while_nested_captured_ = false;
  // feat/capture-if: 新窗口无悬挂的 IF 分支账目(防御: 前一窗口异常退出遗留)
  capture_if_pending_ = {};
  step_capture_resume_seed_ = nullptr;
  if (program_capture_depth() > 0) {
    step_capture_poison("nested step_capture_begin");
    return false;
  }
  CUDAContext::get_instance().make_current();
  if (step_capture_stream_ == nullptr) {
    // Dedicated non-blocking stream: capture forbids the legacy null stream,
    // and a private stream keeps the window isolated from torch's streams.
    step_capture_stream_ = reinterpret_cast<void *>(stream_manager().create_stream());
    if (step_capture_stream_ == nullptr) {
      return false;
    }
  }
  g_step_capture_poisoned.store(false, std::memory_order_relaxed);
  // Make every qd_stream=None launch inherit the capture stream, and remember
  // it as the default so reset_current_cuda_stream() keeps launches on-stream.
  set_default_cuda_stream(reinterpret_cast<uint64>(step_capture_stream_));
  capture_begin(reinterpret_cast<uint64>(step_capture_stream_));
  // RELAXED: an unsafe op on ANOTHER stream (torch allocator etc.) must not
  // abort our window; ops on the capture stream itself are still all captured.
  constexpr uint32 CU_STREAM_CAPTURE_MODE_RELAXED = 2;
  auto err = CUDADriver::get_instance().stream_begin_capture.call(step_capture_stream_, CU_STREAM_CAPTURE_MODE_RELAXED);
  if (err != 0) {
    capture_end();
    default_stream_ = nullptr;
    stream_manager().set_current_stream(0);
    QD_WARN("cuStreamBeginCapture failed: {}", CUDADriver::get_instance().stream_begin_capture.get_error_message(err));
    return false;
  }
  return true;
#else
  return false;
#endif
}

// M194 (2026-12-22): unified instantiate front-end. QD_GRAPH_INSTANTIATE_FLAGS
// (integer/hex) switches every graph instantiate to cuGraphInstantiateWithParams
// — escape hatch for the driver-595 capture-window instantiate segfault
// (M194 pair-hunt: overflow-rev + camlight kern-rev in one graph segfaults the
// default cuGraphInstantiate walk on 595.99.02; CUDA 13 flags: 2 = UPLOAD,
// 4 = DEVICE_LAUNCH — either dodges the default-path walk). The upload stream
// is the CURRENT context stream so the materialization is stream-ordered
// against the first graph launch (no sync escape). Unset keeps the classic
// 5-arg form bit-for-bit.
struct GraphInstantiateParams {
  unsigned long long flags;
  void *upload_stream;
  void *err_node_out;
  int result_out;
};

// [[maybe_unused]]: 非 CUDA 构建下两个调用点(942/1006)随 #ifdef 裁剪, 无条件
// Python 绑定 instantiate_graph_external 的 #else 分支也不经此函数。
[[maybe_unused]] static uint32_t graph_instantiate_any(void **exec, void *graph) {
#ifdef QD_WITH_CUDA
  static const unsigned long long flags = [] {
    const char *v = std::getenv("QD_GRAPH_INSTANTIATE_FLAGS");
    if (v == nullptr || v[0] == '\0') {
      return 0ULL;
    }
    return strtoull(v, nullptr, 0);
  }();
  auto &driver = CUDADriver::get_instance();
  if (flags != 0) {
    GraphInstantiateParams params{};
    params.flags = flags;
    params.upload_stream = CUDAContext::get_instance().get_stream();
    return driver.graph_instantiate_with_params.call(exec, graph, &params);
  }
  return driver.graph_instantiate.call(exec, graph, nullptr, nullptr, 0);
#else
  *exec = nullptr;
  return 0;
#endif
}

void *Program::instantiate_graph_external(void *graph, unsigned long long flags) {
#ifdef QD_WITH_CUDA
  CUDAContext::get_instance().make_current();
  // 旗标经 graph_instantiate_any 的一次性静态读, 无法按调用传 — 环境变量
  // 在进程首次实例化前设置即可(与 fwd 图同旋钮同值)。
  (void)flags;
  void *exec = nullptr;
  graph_instantiate_any(&exec, graph);
  return exec;
#else
  (void)graph;
  (void)flags;
  return nullptr;
#endif
}

// A90 归因窗 (QD_GRAPH_DUMP, default-off): 整步捕获图只读拓扑 dump。
// 枚举 cuGraphGetNodes + cuGraphGetDependencies + cuGraphNodeGetType/GetName,
// 递归条件体一层。定位 A90: whole-form 回放对 pre 段发射序列/节点数敏感 —
// 敏感/不敏感两形态的图结构 diff(节点清单/依赖边/条件体嵌套)取证工具。
// 产物: 每图一段文本(QD_GRAPH_DUMP=<path> 追加写; 否则 stderr)。
// ---------------------------------------------------------------------------
namespace {
[[maybe_unused]] void qd_a90_dump_graph_recursive(void *graph, const char *label, int depth, FILE *out) {
  auto &driver = CUDADriver::get_instance();
  std::size_t nnodes = 0;
  if (driver.graph_get_nodes.call(graph, nullptr, &nnodes) != 0) {
    std::fprintf(out, "[qd-graph-dump] %s depth=%d GetNodes(size) FAILED\n", label, depth);
    return;
  }
  std::vector<void *> nodes(nnodes == 0 ? 0 : nnodes);
  if (nnodes > 0) {
    driver.graph_get_nodes.call(graph, nodes.data(), &nnodes);
  }
  std::size_t nedges = 0;
  driver.graph_get_edges.call(graph, nullptr, nullptr, &nedges);
  std::vector<void *> from(nedges == 0 ? 0 : nedges), to(nedges == 0 ? 0 : nedges);
  if (nedges > 0) {
    driver.graph_get_edges.call(graph, from.data(), to.data(), &nedges);
  }
  std::fprintf(out, "[qd-graph-dump] graph=%p label=%s depth=%d nodes=%zu edges=%zu\n",
               graph, label, depth, nnodes, nedges);
  std::unordered_map<void *, int> idx;
  static const char *kTypeNames[] = {"kernel", "memcpy", "memset", "host", "graph-child",
                                     "empty", "event-record", "event-wait", "mem-alloc",
                                     "mem-free", "batch-memop", "type11", "type12",
                                     "CONDITIONAL"};
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    idx[nodes[i]] = (int)i;
    int ntype = -1;
    driver.graph_node_get_type.call(nodes[i], &ntype);
    const char *tn = (ntype >= 0 && ntype <= 13) ? kTypeNames[ntype] : "unknown";
    char nname[192] = {0};
    uint32 name_err = 1;
    if (ntype == 0) {
      // kernel 节点: KernelNodeGetParams 首字段 = CUfunction (布局跨版本稳定,
      // 128B 零垫接收 v1/v2 变体), 经 cuFuncGetName 取核名 (本驱动不导出
      // cuGraphNodeGetName)。
      unsigned char kparams[128];
      std::memset(kparams, 0, sizeof(kparams));
      if (driver.graph_kernel_node_get_params.call(nodes[i], kparams) == 0) {
        void *func = *reinterpret_cast<void **>(kparams);
        std::size_t nlen = sizeof(nname) - 1;
        name_err = driver.func_get_name.call(func, nname, &nlen);
      }
    }
    if (ntype == 13) {
      std::fprintf(out, "  n[%03zu] %-13s <conditional>\n", i, tn);
    } else {
      std::fprintf(out, "  n[%03zu] %-13s %s\n", i, tn,
                   name_err == 0 ? nname : "<noname>");
    }
  }
  for (std::size_t e = 0; e < nedges; ++e) {
    auto fi = idx.find(from[e]);
    auto ti = idx.find(to[e]);
    std::fprintf(out, "  e[%03zu] n[%03d] -> n[%03d]\n", e,
                 fi == idx.end() ? -1 : fi->second, ti == idx.end() ? -1 : ti->second);
  }
  std::fflush(out);
}
}  // namespace

int64 Program::step_capture_end() {
#ifdef QD_WITH_CUDA
  QD_ASSERT(step_capture_stream_ != nullptr);
  CUDAContext::get_instance().make_current();
  // §102 层1: nested-while(整步单图)窗口由本调用关闭 → 物化后引擎侧发射一次
  // 完成该步(消费后即复位; 任何失败路径同样不保留, 避免污染后续普通窗口)。
  const bool whole_window = std::exchange(step_while_nested_captured_, false);
  // feat/capture-if: insert 后未 resume = 调用方违约(体捕获缺失) — 不物化。
  // WHILE 体会话期不析构主图(= WHILE 体图, 归 while 分支/abort 回链)。
  if (capture_if_pending_.active) {
    step_capture_poison("step_capture_end: capture_if pending (resume skipped)");
    if (!step_while_pending_.active && capture_if_pending_.main_graph != nullptr) {
      CUDADriver::get_instance().graph_destroy(capture_if_pending_.main_graph);
    }
    capture_if_pending_ = {};
  }
  step_capture_resume_seed_ = nullptr;
  void *graph = nullptr;
  auto err = CUDADriver::get_instance().stream_end_capture.call(step_capture_stream_, &graph);
  // Restore stream state before any failure return: the post-window eager
  // path must launch on the legacy stream again.
  capture_end();
  default_stream_ = nullptr;
  stream_manager().set_current_stream(0);
  if (err != 0 || graph == nullptr) {
    QD_WARN("cuStreamEndCapture failed (poisoned window?): {}",
            CUDADriver::get_instance().stream_end_capture.get_error_message(err));
    return -1;
  }
  if (g_step_capture_poisoned.load(std::memory_order_relaxed)) {
    CUDADriver::get_instance().graph_destroy(graph);
    return -1;
  }
  // A90 归因窗: QD_GRAPH_DUMP 非空 = dump 本窗口物化前的捕获图拓扑
  // (G_whole + 条件体一层)。default-off; 仅读, 不改行为。
  // [w43 汇合适配] 体图来源 = step_while_pending_.body_graph(本点 pending
  // 尚未消费; diag 原块的 step_while_last_body_graph_ 已被 capture_if 机制
  // 取代, 其复位职责归 HEAD 后段流程)。
  {
    static const char *dump_path = std::getenv("QD_GRAPH_DUMP");
    if (dump_path != nullptr) {
      static int dump_seq = 0;
      FILE *out = dump_path[0] != '\0' ? std::fopen(dump_path, "a") : stderr;
      if (out != nullptr) {
        std::fprintf(out, "=== step-capture #%d (whole_window=%d) ===\n", dump_seq,
                     (int)whole_window);
        qd_a90_dump_graph_recursive(graph, "whole", 0, out);
        void *while_body =
            step_while_pending_.active ? step_while_pending_.body_graph : nullptr;
        if (while_body != nullptr) {
          qd_a90_dump_graph_recursive(while_body, "while-body", 1, out);
        }
        if (out != stderr) {
          std::fclose(out);
        }
        ++dump_seq;
      }
    }
  }
  void *exec = nullptr;
  graph_instantiate_any(&exec, graph);
  CUDADriver::get_instance().graph_destroy(graph);
  if (exec == nullptr) {
    return -1;
  }
  // T3-P4(2026-12-23): 捕获实例化的 exec 在本机驱动(r580+3090)未经物化 =
  // 执行期逐节点 host 处理(8 张 fwd 图 ≈ 8.3ms/cycle 藏进读回 sync; traced
  // 下 CUPTI 强制提前处理而观测迁移 — 守恒式假象)。cuGraphUpload = 官方
  // 预上传原语, 触发设备派发路径(mode-5 clone+SetParams 触碰同效实证:
  // rev exec launch+sync 11.1ms 单执行, 发射 0.01ms)。失败 = 现状回退。
  {
    auto up = CUDADriver::get_instance().graph_upload.call(exec, CUDAContext::get_instance().get_stream());
    if (up != 0) {
      QD_WARN("cuGraphUpload failed: {} (回退执行期处理)",
              CUDADriver::get_instance().graph_upload.get_error_message(up));
    }
  }
  step_graph_execs_.push_back(exec);
  step_graph_defs_.push_back(nullptr);
  step_graph_while_.push_back({});
  if (whole_window) {
    // 捕获 pass 从不执行捕获 ops — 与 3 段形态(pre/iter/post 显式
    // step_graph_launch 序列)不同, whole 形态无调用方发射; 此处单次发射即
    // 捕获调用的那一步(exactly-once: 捕获窗内 ops 未执行过)。
    CUDADriver::get_instance().graph_launch(exec, CUDAContext::get_instance().get_stream());
  }
  return static_cast<int64>(step_graph_execs_.size()) - 1;
#else
  return -1;
#endif
}

int64 Program::step_capture_end_retained() {
#ifdef QD_WITH_CUDA
  QD_ASSERT(step_capture_stream_ != nullptr);
  CUDAContext::get_instance().make_current();
  // retained 关闭路径不属于 nested-whole 流程; 清除防跨窗口误发射
  step_while_nested_captured_ = false;
  // feat/capture-if: insert 后未 resume = 调用方违约 — 不物化(同 step_capture_end)
  if (capture_if_pending_.active) {
    step_capture_poison("step_capture_end_retained: capture_if pending (resume skipped)");
    if (!step_while_pending_.active && capture_if_pending_.main_graph != nullptr) {
      CUDADriver::get_instance().graph_destroy(capture_if_pending_.main_graph);
    }
    capture_if_pending_ = {};
  }
  step_capture_resume_seed_ = nullptr;
  void *graph = nullptr;
  auto err = CUDADriver::get_instance().stream_end_capture.call(step_capture_stream_, &graph);
  // Restore stream state before any failure return: the post-window eager
  // path must launch on the legacy stream again.
  capture_end();
  default_stream_ = nullptr;
  stream_manager().set_current_stream(0);
  if (err != 0 || graph == nullptr) {
    QD_WARN("cuStreamEndCapture failed (poisoned window?): {}",
            CUDADriver::get_instance().stream_end_capture.get_error_message(err));
    return -1;
  }
  if (g_step_capture_poisoned.load(std::memory_order_relaxed)) {
    CUDADriver::get_instance().graph_destroy(graph);
    return -1;
  }
  void *exec = nullptr;
  graph_instantiate_any(&exec, graph);
  if (exec == nullptr) {
    CUDADriver::get_instance().graph_destroy(graph);
    return -1;
  }
  // D6: unlike step_capture_end, the materialized cuGraph is retained so
  // step_graph_wrap_while can inject it as a child graph node.
  step_graph_execs_.push_back(exec);
  step_graph_defs_.push_back(graph);
  step_graph_while_.push_back({});
  return static_cast<int64>(step_graph_execs_.size()) - 1;
#else
  return -1;
#endif
}

void Program::step_capture_abort() {
#ifdef QD_WITH_CUDA
  // 窗口作废: 若曾计划 nested-whole 自动发射, 一并取消(调用方全步 eager 重跑)
  step_while_nested_captured_ = false;
  // feat/capture-if: 独立窗会话(insert 未嵌在 WHILE 体内)的暂停态主图(物化
  // 未执行)须显式析构 — abort 的通用 EndCapture 只覆盖"打开的捕获"(体捕期
  // 返回体图并 discard, 暂停期失败=null), 主图两种情形下都不在其手。体图为
  // 主图条件节点子体, 随主图回收。WHILE 体会话期(pending.main_graph = WHILE
  // 体图)不析构 — 图链归下方 step_while 分支回收, 只清账目。
  if (capture_if_pending_.active && !step_while_pending_.active) {
    if (program_capture_depth() > 0 && step_capture_stream_ != nullptr) {
      void *discard = nullptr;
      CUDAContext::get_instance().make_current();
      if (CUDADriver::get_instance().stream_end_capture.call(step_capture_stream_, &discard) ==
              CUDA_SUCCESS &&
          discard != nullptr) {
        CUDADriver::get_instance().graph_destroy(discard);
      }
    }
    if (capture_if_pending_.main_graph != nullptr) {
      CUDAContext::get_instance().make_current();
      CUDADriver::get_instance().graph_destroy(capture_if_pending_.main_graph);
    }
    capture_if_pending_ = {};
  }
  if (capture_if_pending_.active) {
    capture_if_pending_ = {};
  }
  step_capture_resume_seed_ = nullptr;
  if (step_while_pending_.active) {
    // D6-R2: 异常路径(except → abort)丢弃 body 捕获 + 暂停中的 G_main, 释放
    // R2 资源; 其后通用 abort 逻辑关闭窗口簿记。
    auto &p = step_while_pending_;
    CUDAContext::get_instance().make_current();
    auto &driver = CUDADriver::get_instance();
    if (step_capture_stream_ != nullptr && program_capture_depth() > 0) {
      void *discard = nullptr;
      driver.stream_end_capture.call(step_capture_stream_, &discard);
      if (discard != nullptr) {
        driver.graph_destroy.call(discard);
      }
    }
    if (p.main_graph != nullptr) {
      driver.graph_destroy.call(p.main_graph);
    }
    if (p.iters_dev != nullptr) {
      driver.mem_free.call(p.iters_dev);
    }
    if (p.dbg_dev != nullptr) {
      driver.mem_free.call(p.dbg_dev);
    }
    step_while_pending_ = {};
  }
  if (program_capture_depth() == 0) {
    return;
  }
  if (step_capture_stream_ != nullptr) {
    CUDAContext::get_instance().make_current();
    // End the capture and discard the graph (ops recorded in an aborted
    // capture are never executed, so the caller re-runs the segment eagerly).
    void *graph = nullptr;
    CUDADriver::get_instance().stream_end_capture.call(step_capture_stream_, &graph);
    if (graph != nullptr) {
      CUDADriver::get_instance().graph_destroy(graph);
    }
  }
  capture_end();
  default_stream_ = nullptr;
  stream_manager().set_current_stream(0);
#endif
}

void Program::step_graph_launch(int64 handle) {
#ifdef QD_WITH_CUDA
  if (handle < 0 || (std::size_t)handle >= step_graph_execs_.size() || step_graph_execs_[handle] == nullptr) {
    QD_WARN("step_graph_launch: bad handle {}", handle);
    return;
  }
  CUDAContext::get_instance().make_current();
  CUDADriver::get_instance().graph_launch(step_graph_execs_[handle], CUDAContext::get_instance().get_stream());
#endif
}

void Program::step_graph_destroy(int64 handle) {
#ifdef QD_WITH_CUDA
  if (handle < 0 || (std::size_t)handle >= step_graph_execs_.size()) {
    return;
  }
  if (step_graph_execs_[handle] != nullptr) {
    CUDAContext::get_instance().make_current();
    CUDADriver::get_instance().graph_exec_destroy(step_graph_execs_[handle]);
    step_graph_execs_[handle] = nullptr;
  }
  if ((std::size_t)handle < step_graph_defs_.size() && step_graph_defs_[handle] != nullptr) {
    // D6: retained segment graph (step_capture_end_retained) not consumed by
    // a wrap — release it with the handle.
    CUDAContext::get_instance().make_current();
    CUDADriver::get_instance().graph_destroy(step_graph_defs_[handle]);
    step_graph_defs_[handle] = nullptr;
  }
  if ((std::size_t)handle < step_graph_while_.size() && step_graph_while_[handle].graph != nullptr) {
    // D6: while wrapper — release the root graph + the owned device counter.
    // (The consumed iter segment's exec/graph were destroyed at wrap time.)
    auto &meta = step_graph_while_[handle];
    CUDAContext::get_instance().make_current();
    CUDADriver::get_instance().graph_destroy(meta.graph);
    meta.graph = nullptr;
    if (meta.iters_dev != nullptr) {
      CUDADriver::get_instance().mem_free(meta.iters_dev);
      meta.iters_dev = nullptr;
    }
  }
#endif
}

bool Program::step_graph_is_while(int64 handle) const {
  return handle >= 0 && (std::size_t)handle < step_graph_while_.size() &&
         step_graph_while_[handle].graph != nullptr;
}

std::vector<int32_t> Program::step_graph_while_dbg_read(int64 handle) {
  intptr_t ptr = step_graph_while_dbg(handle);
  if (ptr == 0) {
    return {};
  }
#ifdef QD_WITH_CUDA
  CUDAContext::get_instance().make_current();
  int32_t host[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  CUDADriver::get_instance().memcpy_device_to_host.call(host, reinterpret_cast<void *>(ptr), sizeof(host));
  return std::vector<int32_t>(host, host + 8);
#else
  return {};
#endif
}

bool Program::step_while_body_capture() {
  return step_while_pending_.active;
}

bool Program::step_while_capture_begin(void *cond_array_dev, int32_t max_iterations) {
#ifdef QD_WITH_CUDA
  if (step_while_pending_.active) {
    QD_WARN("step_while_capture_begin: previous R2 capture not closed");
    return false;
  }
  if (compile_config_.arch != Arch::cuda) {
    return false;
  }
  if (program_capture_depth() > 0) {
    return false;  // 拒绝不 poison 外层窗口(M 线套件安全纪律)
  }
  if (max_iterations <= 0 || cond_array_dev == nullptr) {
    QD_WARN("step_while_capture_begin: bad args (max={} cond={})", max_iterations, cond_array_dev != nullptr);
    return false;
  }
  CUDAContext::get_instance().make_current();
  if (freeze_upload_stream_ == nullptr) {
    freeze_upload_stream_ = reinterpret_cast<void *>(stream_manager().create_stream());
  }
  ensure_step_while_kernels_loaded();
  if (step_while_reset_func_ == nullptr) {
    return false;
  }
  auto &driver = CUDADriver::get_instance();
  void *iters_dev = nullptr;
  if (driver.malloc.call(&iters_dev, sizeof(int32_t)) != CUDA_SUCCESS || iters_dev == nullptr) {
    return false;
  }
  void *dbg_dev = nullptr;
  if (driver.malloc.call(&dbg_dev, 8 * sizeof(int32_t)) != CUDA_SUCCESS || dbg_dev == nullptr) {
    driver.mem_free.call(iters_dev);
    return false;
  }
  // dbg 清零必须在捕获开始前(sync H2D 在捕获流上是非法节点)
  int32_t dbg_zero[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  driver.memcpy_host_to_device.call(dbg_dev, dbg_zero, 8 * sizeof(int32_t));

  // ---- 窗口簿记(与 step_capture_begin 同款) ----
  if (step_capture_stream_ == nullptr) {
    step_capture_stream_ = reinterpret_cast<void *>(stream_manager().create_stream());
    if (step_capture_stream_ == nullptr) {
      driver.mem_free.call(iters_dev);
      driver.mem_free.call(dbg_dev);
      return false;
    }
  }
  g_step_capture_poisoned.store(false, std::memory_order_relaxed);
  set_default_cuda_stream(reinterpret_cast<uint64>(step_capture_stream_));
  capture_begin(reinterpret_cast<uint64>(step_capture_stream_));
  constexpr uint32 CU_STREAM_CAPTURE_MODE_RELAXED = 2;
  if (driver.stream_begin_capture.call(step_capture_stream_, CU_STREAM_CAPTURE_MODE_RELAXED) != CUDA_SUCCESS) {
    capture_end();
    default_stream_ = nullptr;
    stream_manager().set_current_stream(0);
    driver.mem_free.call(iters_dev);
    driver.mem_free.call(dbg_dev);
    QD_WARN("step_while_capture_begin: cuStreamBeginCapture failed");
    return false;
  }

  auto fail_mid = [&](const char *why, bool capture_open) {
    if (capture_open) {
      void *discard = nullptr;
      driver.stream_end_capture.call(step_capture_stream_, &discard);
      if (discard != nullptr) {
        driver.graph_destroy.call(discard);
      }
      capture_end();
      default_stream_ = nullptr;
      stream_manager().set_current_stream(0);
    }
    driver.mem_free.call(iters_dev);
    driver.mem_free.call(dbg_dev);
    QD_WARN("step_while_capture_begin: {}", why);
    return false;
  };

  // 节点 1: reset(captured → G_main root)。句柄值还未创建, reset 不需要。
  void *reset_arg = &iters_dev;
  void *reset_args[1] = {reset_arg};
  if (driver.launch_kernel.call(step_while_reset_func_, 1, 1, 1, 1, 1, 1, 0, step_capture_stream_,
                                reset_args, nullptr) != CUDA_SUCCESS) {
    return fail_mid("reset kernel capture failed", true);
  }
  // GetCaptureInfo → G_main + frontier=[reset]
  uint32_t cap_status = 0;
  unsigned long long cap_id = 0;
  void *g_main = nullptr;
  void **deps = nullptr;
  std::size_t ndeps = 0;
  if (driver.stream_get_capture_info_v2.call(step_capture_stream_, &cap_status, &cap_id, &g_main, &deps,
                                             &ndeps) != CUDA_SUCCESS ||
      g_main == nullptr) {
    return fail_mid("GetCaptureInfo failed (no graph)", true);
  }
  // 句柄: default=1 + ASSIGN_DEFAULT(八召 relaunch-stability 判定)
  void *cu_ctx = CUDAContext::get_instance().get_context();
  unsigned long long cond_handle = 0;
  if (driver.graph_conditional_handle_create.call(&cond_handle, g_main, cu_ctx,
                                                  /*defaultLaunchValue=*/1,
                                                  /*flags=*/1) != CUDA_SUCCESS ||
      cond_handle == 0) {
    return fail_mid("conditional handle create failed", true);
  }
  // 节点 2: cond_init(captured, dep=frontier)。参数句柄值已就绪。
  void *handle_arg = &cond_handle;
  void *nsolving_arg = &cond_array_dev;
  void *iters_arg = &iters_dev;
  int32_t max_it = max_iterations;
  void *max_arg = &max_it;
  void *dbg_arg = &dbg_dev;
  void *init_args[5] = {handle_arg, nsolving_arg, iters_arg, max_arg, dbg_arg};
  if (driver.launch_kernel.call(step_while_cond_init_func_, 1, 1, 1, 1, 1, 1, 0, step_capture_stream_,
                                init_args, nullptr) != CUDA_SUCCESS) {
    return fail_mid("cond_init kernel capture failed", true);
  }
  // GetCaptureInfo → frontier=[cond_init]
  deps = nullptr;
  ndeps = 0;
  if (driver.stream_get_capture_info_v2.call(step_capture_stream_, &cap_status, &cap_id, &g_main, &deps,
                                             &ndeps) != CUDA_SUCCESS ||
      deps == nullptr || ndeps == 0) {
    return fail_mid("GetCaptureInfo(2) failed", true);
  }
  // pause: EndCapture(G_main)。G_main = reset -> cond_init。
  void *ended = nullptr;
  if (driver.stream_end_capture.call(step_capture_stream_, &ended) != CUDA_SUCCESS || ended != g_main) {
    return fail_mid("pause EndCapture mismatch", false);  // capture already ended by driver
  }
  if (g_step_capture_poisoned.load(std::memory_order_relaxed)) {
    driver.graph_destroy.call(g_main);
    return fail_mid("poisoned during prelude capture", false);
  }
  // 显式 WHILE 节点(dep = cond_init 前沿) → body graph out
  quadrants::lang::cuda::GraphNodeParams cond_node_params{};
  cond_node_params.type = 13;  // CU_GRAPH_NODE_TYPE_CONDITIONAL
  cond_node_params.handle = cond_handle;
  cond_node_params.condType = 1;  // CU_GRAPH_COND_TYPE_WHILE
  cond_node_params.size = 1;
  cond_node_params.phGraph_out = nullptr;
  cond_node_params.ctx = cu_ctx;
  void *n_cond = nullptr;
  if (driver.graph_add_node.call(&n_cond, g_main, deps, ndeps, &cond_node_params) != CUDA_SUCCESS ||
      n_cond == nullptr) {
    driver.graph_destroy.call(g_main);
    driver.mem_free.call(iters_dev);
    driver.mem_free.call(dbg_dev);
    QD_WARN("step_while_capture_begin: WHILE node add failed");
    return false;
  }
  void **body_graphs = (void **)cond_node_params.phGraph_out;
  if (body_graphs == nullptr || body_graphs[0] == nullptr) {
    driver.graph_destroy.call(g_main);
    driver.mem_free.call(iters_dev);
    driver.mem_free.call(dbg_dev);
    QD_WARN("step_while_capture_begin: conditional node produced no body graph");
    return false;
  }
  void *body_graph = body_graphs[0];
  // 切换捕获目标: body graph 直接捕获(无 child 间接 — R2 核心)
  if (driver.stream_begin_capture_to_graph.call(step_capture_stream_, body_graph, nullptr, nullptr, 0,
                                                CU_STREAM_CAPTURE_MODE_RELAXED) != CUDA_SUCCESS) {
    driver.graph_destroy.call(g_main);
    driver.mem_free.call(iters_dev);
    driver.mem_free.call(dbg_dev);
    QD_WARN("step_while_capture_begin: BeginCaptureToGraph(body) failed");
    return false;
  }
  step_while_pending_ = StepWhilePending{true, g_main,  body_graph, cond_handle,
                                         cond_array_dev, max_it, iters_dev, dbg_dev};
  return true;
#else
  return false;
#endif
}

int64 Program::step_while_capture_end() {
#ifdef QD_WITH_CUDA
  if (!step_while_pending_.active) {
    QD_WARN("step_while_capture_end: no pending R2 capture");
    return -1;
  }
  auto p = step_while_pending_;
  CUDAContext::get_instance().make_current();
  auto &driver = CUDADriver::get_instance();
  auto release = [&]() {
    if (p.main_graph != nullptr) {
      driver.graph_destroy.call(p.main_graph);
    }
    driver.mem_free.call(p.iters_dev);
    driver.mem_free.call(p.dbg_dev);
    step_while_pending_ = {};
  };
  // 体尾条件节点(captured into body; 参数在发射时被驱动快照)
  void *handle_arg = &p.handle;
  void *nsolving_arg = &p.cond_dev;
  void *iters_arg = &p.iters_dev;
  int32_t max_it = p.max_iterations;
  void *max_arg = &max_it;
  void *dbg_arg = &p.dbg_dev;
  void *tail_args[5] = {handle_arg, nsolving_arg, iters_arg, max_arg, dbg_arg};
  if (driver.launch_kernel.call(step_while_cond_tail_func_, 1, 1, 1, 1, 1, 1, 0, step_capture_stream_,
                                tail_args, nullptr) != CUDA_SUCCESS) {
    // 捕获仍开: 双保险收尾(discard body + 簿记)后释放
    void *discard = nullptr;
    driver.stream_end_capture.call(step_capture_stream_, &discard);
    if (discard != nullptr) {
      driver.graph_destroy.call(discard);
    }
    capture_end();
    default_stream_ = nullptr;
    stream_manager().set_current_stream(0);
    release();
    QD_WARN("step_while_capture_end: tail kernel capture failed");
    return static_cast<int64>(-1);
  }
  void *ended = nullptr;
  uint32_t end_err = driver.stream_end_capture.call(step_capture_stream_, &ended);
  // 两相捕获到此全部结束: 窗口簿记关闭(单次)
  capture_end();
  default_stream_ = nullptr;
  stream_manager().set_current_stream(0);
  if (end_err != CUDA_SUCCESS || ended == nullptr || ended != p.body_graph) {
    QD_WARN("step_while_capture_end: body EndCapture mismatch (err {})", end_err);
    release();
    return static_cast<int64>(-1);
  }
  if (g_step_capture_poisoned.load(std::memory_order_relaxed)) {
    QD_WARN("step_while_capture_end: poisoned window");
    release();
    return static_cast<int64>(-1);
  }
  void *exec = nullptr;
  uint32_t inst_err = graph_instantiate_any(&exec, p.main_graph);
  if (inst_err != CUDA_SUCCESS || exec == nullptr) {
    QD_WARN("step_while_capture_end: instantiate failed (CUDA error {})", inst_err);
    release();
    return static_cast<int64>(-1);
  }
  step_graph_execs_.push_back(exec);
  step_graph_defs_.push_back(nullptr);
  step_graph_while_.push_back({p.main_graph, p.iters_dev, p.dbg_dev});
  step_while_pending_ = {};
  int64 handle = static_cast<int64>(step_graph_execs_.size()) - 1;
  QD_TRACE("step_while_capture_end: R2 wrapper handle {}", handle);
  return handle;
#else
  return static_cast<int64>(-1);
#endif
}

// ---------------------------------------------------------------------------
// §92 整步单图(E-F5): 嵌套 WHILE —— 在已开启的整步 capture 窗口内插入
// device 条件迭代节点(pre → WHILE(iter body) → post = 单图单发射)。
// 三个方法: alloc(开窗前同步分配 iters/dbg)、begin(在整步窗内:
// reset→handle→cond_init→EndCapture 暂停→AddWhileNode→切换 body 捕获)、
// end(cond_tail→EndCapture(body)→恢复整步捕获)。
// ---------------------------------------------------------------------------

bool Program::step_while_nested_alloc(void *cond_array_dev, int32_t max_iterations) {
#ifdef QD_WITH_CUDA
  if (compile_config_.arch != Arch::cuda) {
    return false;
  }
  // 必须在整步开窗前调用(同步 malloc/memset 在捕获窗内非法)
  if (program_capture_depth() > 0) {
    return false;
  }
  if (max_iterations <= 0 || cond_array_dev == nullptr) {
    QD_WARN("step_while_nested_alloc: bad args (max={} cond={})", max_iterations,
            cond_array_dev != nullptr);
    return false;
  }
  if (step_while_nested_.alloc_done) {
    return false;
  }
  CUDAContext::get_instance().make_current();
  ensure_step_while_kernels_loaded();
  if (step_while_reset_func_ == nullptr) {
    return false;
  }
  auto &driver = CUDADriver::get_instance();
  void *iters_dev = nullptr;
  if (driver.malloc.call(&iters_dev, sizeof(int32_t)) != CUDA_SUCCESS || iters_dev == nullptr) {
    return false;
  }
  void *dbg_dev = nullptr;
  if (driver.malloc.call(&dbg_dev, 8 * sizeof(int32_t)) != CUDA_SUCCESS || dbg_dev == nullptr) {
    driver.mem_free.call(iters_dev);
    return false;
  }
  // dbg 清零必须在捕获开始前(sync H2D 在捕获流上是非法节点)
  int32_t dbg_zero[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  driver.memcpy_host_to_device.call(dbg_dev, dbg_zero, 8 * sizeof(int32_t));
  step_while_nested_ = StepWhileNested{true, iters_dev, dbg_dev,
                                       cond_array_dev, max_iterations};
  QD_TRACE("step_while_nested_alloc: iters/dbg staged (max={})", max_iterations);
  return true;
#else
  return false;
#endif
}

bool Program::step_while_nested_begin() {
#ifdef QD_WITH_CUDA
  // 前置: 整步 capture 窗口已开启(step_capture_begin)且 pre ops 已入图
  if (!step_while_nested_.alloc_done || step_capture_stream_ == nullptr ||
      program_capture_depth() == 0) {
    QD_WARN("step_while_nested_begin: window/precondition missing (alloc={} stream={} depth={})",
            step_while_nested_.alloc_done, step_capture_stream_ != nullptr,
            program_capture_depth());
    return false;
  }
  auto &driver = CUDADriver::get_instance();
  constexpr uint32_t CU_STREAM_CAPTURE_MODE_RELAXED = 2;
  // 统一失败收尾: EndCapture(若仍在捕获)→ discard 析构 → 窗口簿记关闭 →
  // 调用方全步 eager 重跑(捕获 ops 从未执行 — exactly-once)。
  auto fail_nested = [&](const char *why) {
    void *discard = nullptr;
    if (driver.stream_end_capture.call(step_capture_stream_, &discard) == CUDA_SUCCESS &&
        discard != nullptr) {
      driver.graph_destroy.call(discard);
    }
    capture_end();
    default_stream_ = nullptr;
    stream_manager().set_current_stream(0);
    step_while_pending_ = {};
    step_while_nested_ = StepWhileNested{};
    QD_WARN("step_while_nested_begin: {} (whole-step window discarded, eager fallback)", why);
    return false;
  };
  // 节点 1: reset(iters 清零; dep = pre 前沿 — 同流顺序天然依赖)
  void *reset_arg = &step_while_nested_.iters_dev;
  void *reset_args[1] = {reset_arg};
  if (driver.launch_kernel.call(step_while_reset_func_, 1, 1, 1, 1, 1, 1, 0,
                                step_capture_stream_, reset_args, nullptr) != CUDA_SUCCESS) {
    return fail_nested("reset capture failed");
  }
  // GetCaptureInfo → g_whole + frontier=[reset]
  uint32_t cap_status = 0;
  unsigned long long cap_id = 0;
  void *g_whole = nullptr;
  void **deps = nullptr;
  std::size_t ndeps = 0;
  if (driver.stream_get_capture_info_v2.call(step_capture_stream_, &cap_status, &cap_id, &g_whole,
                                             &deps, &ndeps) != CUDA_SUCCESS ||
      g_whole == nullptr) {
    return fail_nested("GetCaptureInfo failed (no graph)");
  }
  // 句柄: default=1 + ASSIGN_DEFAULT(八召 relaunch-stability 判定)
  void *cu_ctx = CUDAContext::get_instance().get_context();
  unsigned long long cond_handle = 0;
  if (driver.graph_conditional_handle_create.call(&cond_handle, g_whole, cu_ctx,
                                                  /*defaultLaunchValue=*/1,
                                                  /*flags=*/1) != CUDA_SUCCESS ||
      cond_handle == 0) {
    return fail_nested("conditional handle create failed");
  }
  // 节点 2: cond_init(dep=frontier)
  void *handle_arg = &cond_handle;
  void *nsolving_arg = &step_while_nested_.cond_dev;
  void *iters_arg = &step_while_nested_.iters_dev;
  int32_t max_it = step_while_nested_.max_iterations;
  void *max_arg = &max_it;
  void *dbg_arg = &step_while_nested_.dbg_dev;
  void *init_args[5] = {handle_arg, nsolving_arg, iters_arg, max_arg, dbg_arg};
  if (driver.launch_kernel.call(step_while_cond_init_func_, 1, 1, 1, 1, 1, 1, 0,
                                step_capture_stream_, init_args, nullptr) != CUDA_SUCCESS) {
    return fail_nested("cond_init capture failed");
  }
  // GetCaptureInfo → frontier2=[cond_init]
  deps = nullptr;
  ndeps = 0;
  if (driver.stream_get_capture_info_v2.call(step_capture_stream_, &cap_status, &cap_id, &g_whole,
                                             &deps, &ndeps) != CUDA_SUCCESS ||
      deps == nullptr || ndeps == 0) {
    return fail_nested("GetCaptureInfo(2) failed");
  }
  // EndCapture 暂停整步捕获(G_whole = pre + reset + cond_init)
  void *ended = nullptr;
  if (driver.stream_end_capture.call(step_capture_stream_, &ended) != CUDA_SUCCESS ||
      ended != g_whole) {
    QD_WARN("step_while_nested_begin: pause EndCapture mismatch ({} vs {})",
            (void *)ended, g_whole);
    if (ended != nullptr) {
      driver.graph_destroy.call(ended);
    }
    step_while_nested_ = StepWhileNested{};
    capture_end();
    default_stream_ = nullptr;
    stream_manager().set_current_stream(0);
    return false;
  }
  if (g_step_capture_poisoned.load(std::memory_order_relaxed)) {
    driver.graph_destroy.call(g_whole);
    step_while_nested_ = StepWhileNested{};
    capture_end();
    default_stream_ = nullptr;
    stream_manager().set_current_stream(0);
    QD_WARN("step_while_nested_begin: poisoned during pre capture");
    return false;
  }
  // 显式 WHILE 节点(dep = frontier2) → body graph out
  quadrants::lang::cuda::GraphNodeParams cond_node_params{};
  cond_node_params.type = 13;  // CU_GRAPH_NODE_TYPE_CONDITIONAL
  cond_node_params.handle = cond_handle;
  cond_node_params.condType = 1;  // CU_GRAPH_COND_TYPE_WHILE
  cond_node_params.size = 1;
  cond_node_params.phGraph_out = nullptr;
  cond_node_params.ctx = cu_ctx;
  void *n_cond = nullptr;
  if (driver.graph_add_node.call(&n_cond, g_whole, deps, ndeps, &cond_node_params) != CUDA_SUCCESS ||
      n_cond == nullptr) {
    driver.graph_destroy.call(g_whole);
    step_while_nested_ = StepWhileNested{};
    capture_end();
    default_stream_ = nullptr;
    stream_manager().set_current_stream(0);
    QD_WARN("step_while_nested_begin: WHILE node add failed");
    return false;
  }
  void **body_graphs = (void **)cond_node_params.phGraph_out;
  if (body_graphs == nullptr || body_graphs[0] == nullptr) {
    driver.graph_destroy.call(g_whole);
    step_while_nested_ = StepWhileNested{};
    capture_end();
    default_stream_ = nullptr;
    stream_manager().set_current_stream(0);
    QD_WARN("step_while_nested_begin: conditional node produced no body graph");
    return false;
  }
  void *body_graph = body_graphs[0];
  // 切换捕获目标: body graph 直接捕获(无 child 间接 — R2 核心)
  if (driver.stream_begin_capture_to_graph.call(step_capture_stream_, body_graph, nullptr, nullptr, 0,
                                                CU_STREAM_CAPTURE_MODE_RELAXED) != CUDA_SUCCESS) {
    driver.graph_destroy.call(g_whole);
    step_while_nested_ = StepWhileNested{};
    capture_end();
    default_stream_ = nullptr;
    stream_manager().set_current_stream(0);
    QD_WARN("step_while_nested_begin: BeginCaptureToGraph(body) failed");
    return false;
  }
  // 复用 StepWhilePending: body 激活期 launcher 的 in-body 冻结/直读分支生效;
  // n_cond 供 nested_end 恢复整步捕获时作上游依赖种子。
  step_while_pending_ = StepWhilePending{true, g_whole, body_graph, cond_handle,
                                         step_while_nested_.cond_dev,
                                         step_while_nested_.max_iterations,
                                         step_while_nested_.iters_dev,
                                         step_while_nested_.dbg_dev,
                                         n_cond};
  // 恢复种子账目: 体捕期若无 capture_if, nested_end 恒以 WHILE 节点为种子;
  // capture_if_insert 会升级它(见 capture_if_development_spec.md §4.1)。
  step_capture_resume_seed_ = n_cond;
  QD_TRACE("step_while_nested_begin: WHILE node embedded (body capture active)");
  return true;
#else
  return false;
#endif
}

void Program::step_while_nested_end() {
#ifdef QD_WITH_CUDA
  if (!step_while_pending_.active) {
    QD_WARN("step_while_nested_end: no active nested while");
    return;
  }
  CUDAContext::get_instance().make_current();
  auto &driver = CUDADriver::get_instance();
  constexpr uint32_t CU_STREAM_CAPTURE_MODE_RELAXED = 2;
  // 体尾条件节点(captured into body; 参数在发射时被驱动快照)
  void *handle_arg = &step_while_pending_.handle;
  void *nsolving_arg = &step_while_pending_.cond_dev;
  void *iters_arg = &step_while_pending_.iters_dev;
  int32_t max_it = step_while_pending_.max_iterations;
  void *max_arg = &max_it;
  void *dbg_arg = &step_while_pending_.dbg_dev;
  void *tail_args[5] = {handle_arg, nsolving_arg, iters_arg, max_arg, dbg_arg};
  if (driver.launch_kernel.call(step_while_cond_tail_func_, 1, 1, 1, 1, 1, 1, 0,
                                step_capture_stream_, tail_args, nullptr) != CUDA_SUCCESS) {
    // 捕获仍开(body): 双保险收尾(discard body)后由调用方回落 eager
    void *discard = nullptr;
    driver.stream_end_capture.call(step_capture_stream_, &discard);
    if (discard != nullptr) {
      driver.graph_destroy.call(discard);
    }
    // 整步窗口已死: 关闭簿记, nested 状态复位(调用方收到 QD_WARN 后自行回落)
    capture_end();
    default_stream_ = nullptr;
    stream_manager().set_current_stream(0);
    driver.mem_free.call(step_while_pending_.iters_dev);
    driver.mem_free.call(step_while_pending_.dbg_dev);
    step_while_pending_ = {};
    step_while_nested_ = StepWhileNested{};
    QD_WARN("step_while_nested_end: tail kernel capture failed");
    return;
  }
  void *ended = nullptr;
  uint32_t end_err = driver.stream_end_capture.call(step_capture_stream_, &ended);
  if (end_err != CUDA_SUCCESS || ended == nullptr || ended != step_while_pending_.body_graph) {
    QD_WARN("step_while_nested_end: body EndCapture mismatch (err {})", end_err);
    // 同上: body 捕获已死, 整步窗口关闭, 回落 eager
    capture_end();
    default_stream_ = nullptr;
    stream_manager().set_current_stream(0);
    driver.mem_free.call(step_while_pending_.iters_dev);
    driver.mem_free.call(step_while_pending_.dbg_dev);
    step_while_pending_ = {};
    step_while_nested_ = StepWhileNested{};
    return;
  }
  // 恢复整步捕获: post ops 继续入 G_whole。必须以 WHILE 条件节点为上游种子
  // (cuStreamBeginCaptureToGraph 的 dependencies 只描述捕获期首个节点的上游;
  // 不传 = post 段成为无上游 root, 回放期与整个 solver 环并发 — §102 层2
  // 结构性竞态)。零初始化 edge data = 标准全序列化 + 内存可见性。
  // feat/capture-if: 种子经 step_capture_resume_seed_ 账目 — capture_if 嵌在
  // WHILE 体内时种子升级为其最后一个 IF 节点(传递性支配 body 前沿), 无
  // capture_if 时恒 = cond_node(nested_begin 成功路径置位)。
  GraphEdgeData resume_edge{};  // zero = CU_GRAPH_DEPENDENCY_TYPE_DEFAULT, full serialization
  const void *resume_deps[1] = {step_capture_resume_seed_ != nullptr ? step_capture_resume_seed_
                                                                     : step_while_pending_.cond_node};
  if (driver.stream_begin_capture_to_graph.call(step_capture_stream_, step_while_pending_.main_graph,
                                                resume_deps, &resume_edge, 1,
                                                CU_STREAM_CAPTURE_MODE_RELAXED) != CUDA_SUCCESS) {
    QD_WARN("step_while_nested_end: resume BeginCaptureToGraph(G_whole) failed");
    capture_end();
    default_stream_ = nullptr;
    stream_manager().set_current_stream(0);
    driver.mem_free.call(step_while_pending_.iters_dev);
    driver.mem_free.call(step_while_pending_.dbg_dev);
    step_while_pending_ = {};
    step_while_nested_ = StepWhileNested{};
    return;
  }
  // 整步单图窗口将由此后的 step_capture_end 物化并自动发射一次(§102 层1)
  step_while_nested_captured_ = true;
  // iters/dbg 的生命周期移交 finalize(step_graph_while_ 条目, graph=null 不重复析构)
  step_graph_while_.push_back({nullptr, step_while_pending_.iters_dev, step_while_pending_.dbg_dev});
  step_while_pending_ = {};
  step_while_nested_ = StepWhileNested{};
  QD_TRACE("step_while_nested_end: body complete, whole-step capture resumed (dep=WHILE node seeded)");
#endif
}

// ---------------------------------------------------------------------------
// feat/capture-if: wp.capture_if 对齐物 — 活动捕获窗内的 device 条件分支节点
// (docs/capture_if_development_spec.md)。与 step_while_nested 同一条条件节点
// 管线(同 fatbin 模块/type-13 节点), 差异 = condType=IF + 无循环簿记 scratch。
// 失败纪律: poison 窗(捕获 ops 从未执行 — exactly-once), 调用方整段 eager
// 重跑; 前置违例(非 cuda/无窗/参数坏)不 poison 外层窗(house 纪律)。
// ---------------------------------------------------------------------------

bool Program::capture_if_kernels_loaded() {
#ifdef QD_WITH_CUDA
  if (compile_config_.arch != Arch::cuda) {
    return false;
  }
  ensure_step_while_kernels_loaded();
  return capture_if_set_func_ != nullptr && capture_if_set_neg_func_ != nullptr &&
         capture_if_set_two_func_ != nullptr;
#else
  return false;
#endif
}

bool Program::capture_if_insert(intptr_t cond_array_dev, bool has_true, bool has_false,
                                int64 *body_true_out, int64 *body_false_out) {
#ifdef QD_WITH_CUDA
  if (body_true_out != nullptr) {
    *body_true_out = -1;
  }
  if (body_false_out != nullptr) {
    *body_false_out = -1;
  }
  // 前置守卫: 违例 = 响亮拒绝且不 poison 外层窗(调用方保持保守态)。
  if (compile_config_.arch != Arch::cuda) {
    QD_WARN("capture_if_insert: non-cuda arch");
    return false;
  }
  if (program_capture_depth() == 0 || step_capture_stream_ == nullptr) {
    QD_WARN("capture_if_insert: no active step_capture window");
    return false;
  }
  if (capture_poisoned()) {
    return false;
  }
  if (capture_if_pending_.active) {
    // 上一次 insert 未 resume: 捕获账目已不一致(主图暂停中又来一次)。
    step_capture_poison("capture_if_insert: previous insert not resumed");
    return false;
  }
  void *cond_dev = reinterpret_cast<void *>(cond_array_dev);
  if (cond_dev == nullptr || (!has_true && !has_false)) {
    QD_WARN("capture_if_insert: bad args (cond={} has_true={} has_false={})", cond_dev != nullptr,
            has_true, has_false);
    return false;
  }
  if (!capture_if_kernels_loaded()) {
    QD_WARN("capture_if_insert: IF set kernels unavailable (fatbin load failed; "
            "conditional-node path unavailable on this device)");
    return false;
  }
  CUDAContext::get_instance().make_current();
  auto &driver = CUDADriver::get_instance();
  constexpr uint32_t CU_STREAM_CAPTURE_MODE_RELAXED = 2;
  // 失败收尾: poison + warn + false。暂停前失败 = 捕获仍开, 调用方 abort 的
  // 通用 EndCapture 会 discard 图; 暂停后失败 = capture_if_pending_.active
  // (下方 EndCapture 成功即置位), abort 显式析构物化主图 — pending 在任何
  // 失败路径都保持, 由 abort 统一清盘(捕获 ops 从未执行 — exactly-once)。
  auto fail_insert = [&](const char *why) {
    step_capture_poison(why);
    QD_WARN("capture_if_insert: {}", why);
    return false;
  };

  // GetCaptureInfo → 宿主图 + 当前前沿
  uint32_t cap_status = 0;
  unsigned long long cap_id = 0;
  void *g_main = nullptr;
  void **deps = nullptr;
  std::size_t ndeps = 0;
  if (driver.stream_get_capture_info_v2.call(step_capture_stream_, &cap_status, &cap_id, &g_main,
                                             &deps, &ndeps) != CUDA_SUCCESS ||
      g_main == nullptr) {
    return fail_insert("GetCaptureInfo failed (no graph)");
  }
  // 句柄: default=0 + 无 flag — IF 无循环重入, set kernel 恒为条件节点上游
  // 依赖, 句柄值每次发射必被刷新(warp 对齐: 默认 Create 形态)。
  void *cu_ctx = CUDAContext::get_instance().get_context();
  unsigned long long handle_true = 0;
  unsigned long long handle_false = 0;
  if (has_true && (driver.graph_conditional_handle_create.call(&handle_true, g_main, cu_ctx,
                                                               /*defaultLaunchValue=*/0,
                                                               /*flags=*/0) != CUDA_SUCCESS ||
                   handle_true == 0)) {
    return fail_insert("conditional handle create failed (true)");
  }
  if (has_false && (driver.graph_conditional_handle_create.call(&handle_false, g_main, cu_ctx,
                                                                /*defaultLaunchValue=*/0,
                                                                /*flags=*/0) != CUDA_SUCCESS ||
                    handle_false == 0)) {
    return fail_insert("conditional handle create failed (false)");
  }
  // set kernel(捕获, dep=当前前沿 — 同流顺序天然依赖): 读条件数组[0],
  // 写句柄值(单线程发射 — cudaGraphSetConditional 并发 UB 约束)。
  void *handle_true_arg = &handle_true;
  void *handle_false_arg = &handle_false;
  void *cond_arg = &cond_dev;
  if (has_true && has_false) {
    void *set_args[3] = {handle_true_arg, handle_false_arg, cond_arg};
    if (driver.launch_kernel.call(capture_if_set_two_func_, 1, 1, 1, 1, 1, 1, 0, step_capture_stream_,
                                  set_args, nullptr) != CUDA_SUCCESS) {
      return fail_insert("set_two kernel capture failed");
    }
  } else if (has_true) {
    void *set_args[2] = {handle_true_arg, cond_arg};
    if (driver.launch_kernel.call(capture_if_set_func_, 1, 1, 1, 1, 1, 1, 0, step_capture_stream_,
                                  set_args, nullptr) != CUDA_SUCCESS) {
      return fail_insert("set kernel capture failed");
    }
  } else {
    void *set_args[2] = {handle_false_arg, cond_arg};
    if (driver.launch_kernel.call(capture_if_set_neg_func_, 1, 1, 1, 1, 1, 1, 0,
                                  step_capture_stream_, set_args, nullptr) != CUDA_SUCCESS) {
      return fail_insert("set_neg kernel capture failed");
    }
  }
  // GetCaptureInfo → 前沿2 = [set kernel]
  deps = nullptr;
  ndeps = 0;
  if (driver.stream_get_capture_info_v2.call(step_capture_stream_, &cap_status, &cap_id, &g_main,
                                             &deps, &ndeps) != CUDA_SUCCESS ||
      deps == nullptr || ndeps == 0) {
    return fail_insert("GetCaptureInfo(2) failed");
  }
  // EndCapture 暂停(g_main = 前序 + set kernel; 捕获账目 = launcher 深度不变)。
  // 此后 g_main 物化且无流属主 — 立即挂入 pending, 后续任何失败路径都由
  // 调用方 abort 析构它(abort 见 step_capture_abort 的 capture_if 块)。
  void *ended = nullptr;
  if (driver.stream_end_capture.call(step_capture_stream_, &ended) != CUDA_SUCCESS ||
      ended != g_main) {
    return fail_insert("pause EndCapture mismatch");
  }
  if (g_step_capture_poisoned.load(std::memory_order_relaxed)) {
    capture_if_pending_ = CaptureIfPending{true, g_main, nullptr};
    return fail_insert("poisoned during capture_if insert");
  }
  // IF 条件节点(单体; 双分支两节点 — false 节点依 true 节点, CUDA 12.8/12.9
  // 多体 reparent bug 回避形态, 同 warp)。体图 = g_main 条件节点子体,
  // 析构 g_main 一并回收。
  auto add_if_node = [&](unsigned long long handle, void **upstream, std::size_t n_upstream,
                         void **node_out) -> void * {
    quadrants::lang::cuda::GraphNodeParams params{};
    params.type = 13;  // CU_GRAPH_NODE_TYPE_CONDITIONAL
    params.handle = handle;
    params.condType = 0;  // CU_GRAPH_COND_TYPE_IF
    params.size = 1;
    params.phGraph_out = nullptr;  // driver 回填体图数组指针
    params.ctx = cu_ctx;
    void *node = nullptr;
    if (driver.graph_add_node.call(&node, g_main, upstream, n_upstream, &params) != CUDA_SUCCESS ||
        node == nullptr) {
      return nullptr;
    }
    void **body_graphs = (void **)params.phGraph_out;
    if (body_graphs == nullptr || body_graphs[0] == nullptr) {
      return nullptr;
    }
    *node_out = node;
    return body_graphs[0];
  };
  void *node_true = nullptr;
  void *node_false = nullptr;
  void *body_true = nullptr;
  void *body_false = nullptr;
  if (has_true) {
    body_true = add_if_node(handle_true, deps, ndeps, &node_true);
    if (body_true == nullptr) {
      return fail_insert("IF(true) node add failed");
    }
  }
  if (has_false) {
    void **upstream = has_true ? &node_true : deps;
    std::size_t n_upstream = has_true ? 1 : ndeps;
    body_false = add_if_node(handle_false, upstream, n_upstream, &node_false);
    if (body_false == nullptr) {
      return fail_insert("IF(false) node add failed");
    }
  }
  capture_if_pending_ =
      CaptureIfPending{true, g_main, has_false ? node_false : node_true};
  // 恢复种子账目: 若本 insert 发生在 WHILE 体内, nested_end 的恢复种子升级
  // 为本节点(传递性支配 body 前沿 — 否则 post 段与 IF 分支结构性并发)。
  step_capture_resume_seed_ = capture_if_pending_.seed_node;
  if (body_true_out != nullptr) {
    *body_true_out = has_true ? static_cast<int64>(reinterpret_cast<intptr_t>(body_true)) : 0;
  }
  if (body_false_out != nullptr) {
    *body_false_out = has_false ? static_cast<int64>(reinterpret_cast<intptr_t>(body_false)) : 0;
  }
  QD_TRACE("capture_if_insert: IF nodes embedded (main paused, branches pending)");
  return true;
#else
  return false;
#endif
}

bool Program::capture_if_body_capture_begin(int64 body_graph) {
#ifdef QD_WITH_CUDA
  if (!capture_if_pending_.active || body_graph <= 0) {
    QD_WARN("capture_if_body_capture_begin: no pending insert or bad body handle");
    return false;
  }
  CUDAContext::get_instance().make_current();
  auto &driver = CUDADriver::get_instance();
  constexpr uint32_t CU_STREAM_CAPTURE_MODE_RELAXED = 2;
  void *body = reinterpret_cast<void *>(static_cast<intptr_t>(body_graph));
  if (driver.stream_begin_capture_to_graph.call(step_capture_stream_, body, nullptr, nullptr, 0,
                                                CU_STREAM_CAPTURE_MODE_RELAXED) != CUDA_SUCCESS) {
    // pending 保持: abort 依据它析构物化主图(体图为主图条件节点子体)。
    step_capture_poison("capture_if_body_capture_begin: BeginCaptureToGraph(body) failed");
    QD_WARN("capture_if_body_capture_begin: BeginCaptureToGraph(body) failed");
    return false;
  }
  return true;
#else
  return false;
#endif
}

bool Program::capture_if_body_capture_end(int64 body_graph) {
#ifdef QD_WITH_CUDA
  if (!capture_if_pending_.active || body_graph <= 0) {
    QD_WARN("capture_if_body_capture_end: no pending insert or bad body handle");
    return false;
  }
  CUDAContext::get_instance().make_current();
  auto &driver = CUDADriver::get_instance();
  void *body = reinterpret_cast<void *>(static_cast<intptr_t>(body_graph));
  void *ended = nullptr;
  uint32_t end_err = driver.stream_end_capture.call(step_capture_stream_, &ended);
  if (end_err != CUDA_SUCCESS || ended == nullptr || ended != body) {
    step_capture_poison("capture_if_body_capture_end: EndCapture mismatch");
    QD_WARN("capture_if_body_capture_end: EndCapture mismatch (err {})", end_err);
    return false;
  }
  if (g_step_capture_poisoned.load(std::memory_order_relaxed)) {
    QD_WARN("capture_if_body_capture_end: poisoned window");
    return false;
  }
  // 体图非空判定(warp check_conditional_body 对齐): 空体 = 调用方分支没发射
  // 任何 kernel — 回放期该分支是 no-op, 与调用方语义不符, 响亮拒绝。
  std::size_t n_nodes = 0;
  if (driver.graph_get_nodes.call(body, nullptr, &n_nodes) != CUDA_SUCCESS || n_nodes == 0) {
    step_capture_poison("capture_if_body_capture_end: empty conditional body");
    QD_WARN("capture_if_body_capture_end: empty conditional body ({} nodes)", n_nodes);
    return false;
  }
  return true;
#else
  return false;
#endif
}

bool Program::capture_if_resume() {
#ifdef QD_WITH_CUDA
  if (!capture_if_pending_.active) {
    QD_WARN("capture_if_resume: no pending insert");
    return false;
  }
  CUDAContext::get_instance().make_current();
  auto &driver = CUDADriver::get_instance();
  constexpr uint32_t CU_STREAM_CAPTURE_MODE_RELAXED = 2;
  // 恢复宿主捕获: post ops 依赖种子 = 最后加入的 IF 节点(传递性支配暂停前
  // 全部前沿)。零初始化 edge data = 标准全序列化(nested_end 同款)。
  GraphEdgeData resume_edge{};
  const void *resume_deps[1] = {capture_if_pending_.seed_node};
  if (driver.stream_begin_capture_to_graph.call(step_capture_stream_, capture_if_pending_.main_graph,
                                                resume_deps, &resume_edge, 1,
                                                CU_STREAM_CAPTURE_MODE_RELAXED) != CUDA_SUCCESS) {
    // pending 保持: abort 依据它析构物化主图。
    step_capture_poison("capture_if_resume: BeginCaptureToGraph(main) failed");
    QD_WARN("capture_if_resume: BeginCaptureToGraph(main) failed");
    return false;
  }
  capture_if_pending_ = {};
  QD_TRACE("capture_if_resume: host capture resumed (dep=last IF node seeded)");
  return true;
#else
  return false;
#endif
}

intptr_t Program::step_graph_while_dbg(int64 handle) {
  if (handle < 0 || (std::size_t)handle >= step_graph_while_.size() ||
      step_graph_while_[handle].dbg_dev == nullptr) {
    return 0;
  }
  return reinterpret_cast<intptr_t>(step_graph_while_[handle].dbg_dev);
}

void Program::step_graph_launch_while(int64 handle) {
  step_graph_launch(handle);
}

void Program::ensure_step_while_kernels_loaded() {
  if (step_while_reset_func_ != nullptr) {
    return;
  }
#ifdef QD_WITH_CUDA
  static_assert(kStepWhileKernelFatbinCount > 0,
                "Step-while condition kernel fatbin table is empty -- regenerate with "
                "scripts/build_step_while_cond_fatbin.py");
  auto &driver = CUDADriver::get_instance();
  uint32_t ret = quadrants::lang::cuda::GraphManager::load_first_matching_fatbin(kStepWhileKernelFatbins, kStepWhileKernelFatbinCount,
                                                         &step_while_module_);
  if (ret != CUDA_SUCCESS) {
    // Expected on GPUs/driver floors the bundled table does not cover (the
    // table ships sm_86 first; see the build script). The caller reports -1
    // and the solver falls back to the eager loop.
    QD_WARN("step-graph while: condition kernel fatbin load failed (CUDA error {}); "
            "graph-conditional solver loop unavailable on this device (SM {})",
            ret, CUDAContext::get_instance().get_compute_capability());
    return;
  }
  driver.module_get_function.call(&step_while_reset_func_, step_while_module_, "_qd_step_while_reset");
  driver.module_get_function.call(&step_while_cond_init_func_, step_while_module_, "_qd_step_while_cond_init");
  driver.module_get_function.call(&step_while_cond_tail_func_, step_while_module_, "_qd_step_while_cond_tail");
  // feat/capture-if: IF 分支 set kernels(同模块; 缺失 = 旧 fatbin 表 → IF 路径
  // 不可用, insert 响亮拒绝, WHILE 路径不受影响)。
  driver.module_get_function.call(&capture_if_set_func_, step_while_module_, "_qd_capture_if_set");
  driver.module_get_function.call(&capture_if_set_neg_func_, step_while_module_, "_qd_capture_if_set_neg");
  driver.module_get_function.call(&capture_if_set_two_func_, step_while_module_, "_qd_capture_if_set_two");
  QD_TRACE("Loaded step-while condition kernels from pre-built fatbin");
#endif
}

int64 Program::step_graph_wrap_while(int64 iter_handle, void *cond_array_dev, int32_t max_iterations) {
#ifdef QD_WITH_CUDA
  if (iter_handle < 0 || (std::size_t)iter_handle >= step_graph_execs_.size() ||
      (std::size_t)iter_handle >= step_graph_defs_.size()) {
    QD_WARN("step_graph_wrap_while: bad iter handle {}", iter_handle);
    return -1;
  }
  void *iter_exec = step_graph_execs_[iter_handle];
  void *iter_graph = step_graph_defs_[iter_handle];
  if (iter_exec == nullptr || iter_graph == nullptr) {
    QD_WARN("step_graph_wrap_while: iter handle {} is not a retained segment "
            "(capture with step_capture_end_retained, or already consumed)", iter_handle);
    return -1;
  }
  if (step_graph_while_[iter_handle].graph != nullptr) {
    QD_WARN("step_graph_wrap_while: iter handle {} is itself a while wrapper", iter_handle);
    return -1;
  }
  if (max_iterations <= 0) {
    QD_WARN("step_graph_wrap_while: max_iterations must be positive, got {}", max_iterations);
    return -1;
  }
  if (cond_array_dev == nullptr) {
    QD_WARN("step_graph_wrap_while: cond_array_dev is null");
    return -1;
  }
  CUDAContext::get_instance().make_current();
  ensure_step_while_kernels_loaded();
  if (step_while_reset_func_ == nullptr) {
    return -1;
  }

  auto &driver = CUDADriver::get_instance();
  // Per-wrapper device iteration counter (the E2 cap guard reads and
  // increments it; the reset node zeroes it on every wrapper launch).
  void *iters_dev = nullptr;
  if (driver.malloc.call(&iters_dev, sizeof(int32_t)) != CUDA_SUCCESS || iters_dev == nullptr) {
    QD_WARN("step_graph_wrap_while: failed to allocate the device iteration counter");
    return -1;
  }
  // D6 debug scratch: [0]=init runs [1]=entry iters [2]=max [3]=*nsolving
  // [4]=tail runs [5]=last done [6]=last *nsolving. Zeroed here and re-zeroed
  // on every wrapper launch by the reset node's sibling (the dbg init write is
  // inclusive-OR'd by the kernels via atomicAdd on slots 0/4 only).
  void *dbg_dev = nullptr;
  if (driver.malloc.call(&dbg_dev, 8 * sizeof(int32_t)) != CUDA_SUCCESS || dbg_dev == nullptr) {
    driver.mem_free.call(iters_dev);
    driver.mem_free.call(dbg_dev);
    QD_WARN("step_graph_wrap_while: failed to allocate the debug scratch");
    return -1;
  }
  int32_t dbg_zero[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  driver.memcpy_host_to_device.call(dbg_dev, dbg_zero, 8 * sizeof(int32_t));

  void *wrapper_graph = nullptr;
  if (driver.graph_create.call(&wrapper_graph, 0) != CUDA_SUCCESS || wrapper_graph == nullptr) {
    driver.mem_free.call(iters_dev);
    driver.mem_free.call(dbg_dev);
    QD_WARN("step_graph_wrap_while: cuGraphCreate failed");
    return -1;
  }

  // Warp-form handle protocol (docs/D6_conditional_iteration_立项.md §5.1):
  // default 0 with NO CU_GRAPH_COND_ASSIGN_DEFAULT flag — the entry condition
  // kernel evaluates the strict loop-entry state, and every body iteration's
  // tail kernel re-writes the handle (loop continuation is fully device-side
  // state, no launch-time re-arm dependency). This also nests safely (the
  // R1 lesson: ASSIGN_DEFAULT only re-arms at top-level launch).
  void *cu_ctx = CUDAContext::get_instance().get_context();
  unsigned long long cond_handle = 0;
  // Handle protocol (prototype-proven form, _probe/d6_conditional_graph/
  // semantics_suite "5x relaunch stability"): defaultLaunchValue=1 +
  // CU_GRAPH_COND_ASSIGN_DEFAULT — the driver re-arms the handle to 1 at
  // every graph launch; the entry condition kernel then immediately overrides
  // it with the strict cap evaluation (reset -> cond_init is the first
  // dependency edge, so no body iteration observes the pre-override 1), and
  // the tail kernel rewrites the handle per body iteration. NOTE: the 立项
  // doc §5.1 recommended the flags=0 warp-form; empirically that form does
  // not re-arm on relaunch of a single exec (unit probe [4]/[4b] anomalies)
  // while the ASSIGN_DEFAULT form is relaunch-stable. Nesting is out of scope:
  // the wrapper is always a top-level launch, where ASSIGN_DEFAULT is exactly
  // the documented semantics.
  if (driver.graph_conditional_handle_create.call(&cond_handle, wrapper_graph, cu_ctx,
                                             /*defaultLaunchValue=*/1,
                                             /*flags=*/1 /* CU_GRAPH_COND_ASSIGN_DEFAULT */) != CUDA_SUCCESS ||
      cond_handle == 0) {
    driver.graph_destroy.call(wrapper_graph);
    driver.mem_free.call(iters_dev);
    driver.mem_free.call(dbg_dev);
    driver.mem_free.call(dbg_dev);
    QD_WARN("step_graph_wrap_while: conditional handle create failed");
    return -1;
  }

  // Node 1: reset (iters = 0). Root node, no deps.
  void *reset_arg = &iters_dev;
  void *reset_args[1] = {reset_arg};
  quadrants::lang::cuda::CudaKernelNodeParams reset_params{};
  reset_params.func = step_while_reset_func_;
  reset_params.gridDimX = 1;
  reset_params.gridDimY = 1;
  reset_params.gridDimZ = 1;
  reset_params.blockDimX = 1;
  reset_params.blockDimY = 1;
  reset_params.blockDimZ = 1;
  reset_params.sharedMemBytes = 0;
  reset_params.kernelParams = reset_args;
  reset_params.extra = nullptr;
  void *n_reset = nullptr;
  if (driver.graph_add_kernel_node.call(&n_reset, wrapper_graph, nullptr, 0, &reset_params) != CUDA_SUCCESS ||
      n_reset == nullptr) {
    driver.graph_destroy.call(wrapper_graph);
    driver.mem_free.call(iters_dev);
    driver.mem_free.call(dbg_dev);
    driver.mem_free.call(dbg_dev);
    QD_WARN("step_graph_wrap_while: reset kernel node add failed");
    return -1;
  }

  // Node 2: entry condition kernel. Loop entry is governed by the cap only
  // (the eager loop's first iteration runs unconditionally; nsolving enters
  // the tail condition from iteration 2 on, matching the eager
  // run-body-then-check-break semantics).
  void *handle_arg = &cond_handle;
  void *nsolving_arg = &cond_array_dev;
  void *iters_arg = &iters_dev;
  int32_t max_it = max_iterations;
  void *max_arg = &max_it;
  void *dbg_arg = &dbg_dev;
  void *init_args[5] = {handle_arg, nsolving_arg, iters_arg, max_arg, dbg_arg};
  quadrants::lang::cuda::CudaKernelNodeParams init_params{};
  init_params.func = step_while_cond_init_func_;
  init_params.gridDimX = 1;
  init_params.gridDimY = 1;
  init_params.gridDimZ = 1;
  init_params.blockDimX = 1;
  init_params.blockDimY = 1;
  init_params.blockDimZ = 1;
  init_params.sharedMemBytes = 0;
  init_params.kernelParams = init_args;
  init_params.extra = nullptr;
  void *n_init = nullptr;
  if (driver.graph_add_kernel_node.call(&n_init, wrapper_graph, &n_reset, 1, &init_params) != CUDA_SUCCESS ||
      n_init == nullptr) {
    driver.graph_destroy.call(wrapper_graph);
    driver.mem_free.call(iters_dev);
    driver.mem_free.call(dbg_dev);
    driver.mem_free.call(dbg_dev);
    QD_WARN("step_graph_wrap_while: cond_init kernel node add failed");
    return -1;
  }

  // Node 3: the conditional WHILE node (body graph read back from phGraph_out).
  quadrants::lang::cuda::GraphNodeParams cond_node_params{};
  cond_node_params.type = 13;  // CU_GRAPH_NODE_TYPE_CONDITIONAL
  cond_node_params.handle = cond_handle;
  cond_node_params.condType = 1;  // CU_GRAPH_COND_TYPE_WHILE
  cond_node_params.size = 1;
  cond_node_params.phGraph_out = nullptr;  // CUDA replaces this with its owned array
  cond_node_params.ctx = cu_ctx;
  void *n_cond = nullptr;
  if (driver.graph_add_node.call(&n_cond, wrapper_graph, &n_init, 1, &cond_node_params) != CUDA_SUCCESS ||
      n_cond == nullptr) {
    driver.graph_destroy.call(wrapper_graph);
    driver.mem_free.call(iters_dev);
    driver.mem_free.call(dbg_dev);
    driver.mem_free.call(dbg_dev);
    QD_WARN("step_graph_wrap_while: conditional node add failed (driver < CUDA 12.4 "
            "or unsupported graph form?)");
    return -1;
  }
  void **body_graphs = (void **)cond_node_params.phGraph_out;
  if (body_graphs == nullptr || body_graphs[0] == nullptr) {
    driver.graph_destroy.call(wrapper_graph);
    driver.mem_free.call(iters_dev);
    driver.mem_free.call(dbg_dev);
    driver.mem_free.call(dbg_dev);
    QD_WARN("step_graph_wrap_while: conditional node produced no body graph");
    return -1;
  }
  void *body_graph = body_graphs[0];

  // Body node 1: the captured iteration segment, injected as a child graph
  // node (clone semantics: the source graph may be destroyed afterwards).
  void *n_child = nullptr;
  if (driver.graph_add_child_node.call(&n_child, body_graph, nullptr, 0, iter_graph) != CUDA_SUCCESS ||
      n_child == nullptr) {
    driver.graph_destroy.call(wrapper_graph);
    driver.mem_free.call(iters_dev);
    driver.mem_free.call(dbg_dev);
    driver.mem_free.call(dbg_dev);
    QD_WARN("step_graph_wrap_while: child graph node add failed");
    return -1;
  }

  // Body node 2 (tail): the E2 cap + convergence condition kernel. Runs after
  // every completed iteration: cont = (nsolving != 0) && (done < cap).
  void *tail_args[5] = {handle_arg, nsolving_arg, iters_arg, max_arg, dbg_arg};
  quadrants::lang::cuda::CudaKernelNodeParams tail_params{};
  tail_params.func = step_while_cond_tail_func_;
  tail_params.gridDimX = 1;
  tail_params.gridDimY = 1;
  tail_params.gridDimZ = 1;
  tail_params.blockDimX = 1;
  tail_params.blockDimY = 1;
  tail_params.blockDimZ = 1;
  tail_params.sharedMemBytes = 0;
  tail_params.kernelParams = tail_args;
  tail_params.extra = nullptr;
  void *n_tail = nullptr;
  if (driver.graph_add_kernel_node.call(&n_tail, body_graph, &n_child, 1, &tail_params) != CUDA_SUCCESS ||
      n_tail == nullptr) {
    driver.graph_destroy.call(wrapper_graph);
    driver.mem_free.call(iters_dev);
    driver.mem_free.call(dbg_dev);
    driver.mem_free.call(dbg_dev);
    QD_WARN("step_graph_wrap_while: cond_tail kernel node add failed");
    return -1;
  }

  void *exec = nullptr;
  uint32_t inst_err = graph_instantiate_any(&exec, wrapper_graph);
  if (inst_err != CUDA_SUCCESS || exec == nullptr) {
    driver.graph_destroy.call(wrapper_graph);
    driver.mem_free.call(iters_dev);
    driver.mem_free.call(dbg_dev);
    QD_WARN("step_graph_wrap_while: instantiate failed (CUDA error {}; single-instance "
            "limit? destroy the previous wrapper first)", inst_err);
    return -1;
  }

  // The wrap consumes the iter segment: its exec is superseded by the wrapper
  // (replays go through the wrapper only) and the child node cloned the graph
  // content. Drain the slots so the handle cannot be launched/wrapped again.
  driver.graph_exec_destroy.call(iter_exec);
  driver.graph_destroy.call(iter_graph);
  step_graph_execs_[iter_handle] = nullptr;
  step_graph_defs_[iter_handle] = nullptr;

  step_graph_execs_.push_back(exec);
  step_graph_defs_.push_back(nullptr);
  step_graph_while_.push_back({wrapper_graph, iters_dev, dbg_dev});
  int64 handle = static_cast<int64>(step_graph_execs_.size()) - 1;
  QD_TRACE("step_graph_wrap_while: wrapper handle {} (cap={}, iter segment {} consumed)",
           handle, max_iterations, iter_handle);
  return handle;
#else
  return -1;
#endif
}

void Program::delete_ndarray(Ndarray *ndarray) {
  // CPU-10 补充 26 (capture line): name the array being freed when a capture
  // window is suspected — QD_CAPTURE_BACKTRACE=1 prints shape/dtype/ptr.
  if (std::getenv("QD_CAPTURE_BACKTRACE") != nullptr) {
    const auto &shape = ndarray->shape;
    std::string shape_s;
    for (int d : shape)
      shape_s += fmt::format("{}x", d);
    std::size_t total = 1;
    for (int d : shape)
      total *= (std::size_t)std::max(d, 0);
    fmt::print(stderr, "[del-ndarray] alloc_id={} shape={} total_elems={}\n", ndarray->ndarray_alloc_.alloc_id,
               shape_s, total);
  }
  // [Note] Ndarray memory deallocation Ndarray's memory allocation is managed by Quadrants and Python can control this
  // via Quadrants indirectly. For example, when an ndarray is GC-ed in Python, it signals Quadrants to free its memory
  // allocation. But Quadrants will make sure **no pending kernels to be executed needs the ndarray** before it actually
  // frees the memory. When `qd.reset()` is called, all ndarrays allocated in this program should be gone and no longer
  // valid in Python. This isn't the best implementation, ndarrays should be managed by quadrants runtime instead of
  // this giant program and it should be freed when: - Python GC signals quadrants that it's no longer useful - All
  // kernels using it are executed.
  if (capture_active()) {
    // capture window open: park the MAP ENTRY — erasing it now would destroy
    // the Ndarray and run its mem_free_async device free, which is illegal
    // while capturing. The entry is erased at capture_end instead.
    capture_deferred_erases_.push_back(ndarray);
    return;
  }
  if (ndarrays_.count(ndarray) && !program_impl_->used_in_kernel(ndarray->ndarray_alloc_.alloc_id)) {
    ndarrays_.erase(ndarray);
  }
}

// R5 host-visible readback fast path. The ndarray was allocated host-mappable
// (Metal: MTLStorageModeShared), so the bridge-kernel copy (ndarray_to_ext_arr /
// ext_arr_to_ndarray) is unnecessary: drain the stream, then map + memcpy.
// Visibility contract is the one MetalDevice::readback_data (R2) already relies
// on: `contents` are valid after waitUntilCompleted; host writes made before a
// command buffer is enqueued are visible to it.
// [launch-batching] Epoch-gated drain for the R5 host-visible bridges. The unconditional
// per-call `synchronize()` costs a full submit->drain round trip on Metal (~300µs measured
// for one tiny in-flight kernel, ~2.6ms when the drain wakes an idle GPU); the reverse
// chain's host units cross this bridge per `to_numpy`/`from_numpy` call, so the RTT recurs
// ~100x per BPTT cycle and dominates the adj wall's host gap.
//
// Epoch invariant (GfxRuntime): `ndarrays_in_use_` accumulates the DeviceAllocationId of
// every ndarray + grad allocation each launch binds (any_arrays / ext_array_grads - the
// same set PSB address publishing derives from) and is cleared only inside
// GfxRuntime::synchronize(), i.e. exactly after wait_idle completes. Therefore
// "allocation not in the set" <=> no kernel submitted since the last completed drain
// binds this allocation <=> no in-flight GPU work can be reading or writing its Shared
// memory, and the host-side map+memcpy cannot race the device. Touched allocations keep
// the full drain. `delete_ndarray` already defers erasure while `used_in_kernel`, so an
// in-flight allocation can never be recycled into a fresh ndarray that would then pass
// the epoch check unsoundly. Restrict the elision to the async-queue gfx backends that
// implement the epoch (metal/vulkan); CUDA/AMDGPU/CPU keep the unconditional drain.
// QD_BRIDGE_DRAIN_ELIDE=0 restores the per-call drain bit-for-bit.
namespace {
bool bridge_drain_elide_enabled(const Arch arch) {
  static const bool env_on = [] {
    const char *v = std::getenv("QD_BRIDGE_DRAIN_ELIDE");
    return !(v != nullptr && std::string(v) == "0");
  }();
  return env_on && (arch == Arch::metal || arch == Arch::vulkan);
}
}  // namespace

void Program::ndarray_copy_to_host(const Ndarray *ndarray, void *dst, std::size_t dst_bytes) {
  const std::size_t nbytes = ndarray->get_element_size() * ndarray->get_nelement();
  if (dst == nullptr || dst_bytes != nbytes) {
    throw QuadrantsRuntimeError("ndarray_copy_to_host: dst_bytes=" + std::to_string(dst_bytes) +
                                " != ndarray size " + std::to_string(nbytes) + " bytes");
  }
  if (!ndarray->is_host_visible()) {
    throw QuadrantsRuntimeError(
        "ndarray_copy_to_host requires an ndarray created with host_visible=True (default ndarrays are "
        "GPU-private on Metal and need the bridge-kernel readback)");
  }
  const DeviceAllocation alloc = ndarray->get_device_allocation();
  if (!bridge_drain_elide_enabled(compile_config().arch) ||
      program_impl_->used_in_kernel(alloc.alloc_id)) {
    synchronize();
  }
  void *mapped{nullptr};
  RhiResult res = alloc.device->map_range(alloc.get_ptr(0), nbytes, &mapped);
  if (res != RhiResult::success || mapped == nullptr) {
    throw QuadrantsRuntimeError("ndarray_copy_to_host: failed to map host-visible ndarray buffer");
  }
  memcpy(dst, mapped, nbytes);
  alloc.device->unmap(alloc);
}

void Program::ndarray_copy_from_host(Ndarray *ndarray, const void *src, std::size_t src_bytes) {
  const std::size_t nbytes = ndarray->get_element_size() * ndarray->get_nelement();
  if (src == nullptr || src_bytes != nbytes) {
    throw QuadrantsRuntimeError("ndarray_copy_from_host: src_bytes=" + std::to_string(src_bytes) +
                                " != ndarray size " + std::to_string(nbytes) + " bytes");
  }
  if (!ndarray->is_host_visible()) {
    throw QuadrantsRuntimeError(
        "ndarray_copy_from_host requires an ndarray created with host_visible=True (default ndarrays are "
        "GPU-private on Metal and need the bridge-kernel upload)");
  }
  // Drain only when an in-flight kernel can race the host write into this buffer
  // ([launch-batching] epoch gate - see ndarray_copy_to_host above); the subsequent
  // map+memcpy lands in Shared memory that every later-recorded kernel observes.
  const DeviceAllocation alloc = ndarray->get_device_allocation();
  if (!bridge_drain_elide_enabled(compile_config().arch) ||
      program_impl_->used_in_kernel(alloc.alloc_id)) {
    synchronize();
  }
  void *mapped{nullptr};
  RhiResult res = alloc.device->map_range(alloc.get_ptr(0), nbytes, &mapped);
  if (res != RhiResult::success || mapped == nullptr) {
    throw QuadrantsRuntimeError("ndarray_copy_from_host: failed to map host-visible ndarray buffer");
  }
  memcpy(mapped, src, nbytes);
  alloc.device->unmap(alloc);
}

intptr_t Program::get_ndarray_data_ptr_as_int(const Ndarray *ndarray) {
  uint64_t *data_ptr{nullptr};
  if (arch_is_cpu(compile_config().arch) || compile_config().arch == Arch::cuda ||
      compile_config().arch == Arch::amdgpu) {
    // For the LLVM backends, device allocation is a physical pointer.
    data_ptr = program_impl_->get_device_alloc_info_ptr(ndarray->ndarray_alloc_);
  }

  return reinterpret_cast<intptr_t>(data_ptr);
}

void Program::fill_ndarray_fast_u32(Ndarray *ndarray, uint32_t val) {
  // This is a temporary solution to bypass device api. Should be moved to CommandList once available in CUDA.
  program_impl_->fill_ndarray(ndarray->ndarray_alloc_,
                              ndarray->get_nelement() * ndarray->get_element_size() / sizeof(uint32_t), val);
  // Host-issued device fill mutates the ndarray contents without going through a quadrants kernel, so
  // `bump_writes_for_kernel_*` will not cover it. Bump explicitly using the same `&ndarray_alloc_` key the
  // kernel launchers use, so any cached adstack-sizer metadata depending on this ndarray is evicted.
  adstack_cache_->bump_ndarray_data_gen(&ndarray->ndarray_alloc_);
}

void Program::zero_fill_ndarray_batch(const std::vector<Ndarray *> &ndarrays) {
  if (ndarrays.empty()) {
    return;
  }
  Arch arch = compile_config().arch;
  if (arch_is_cpu(arch) || arch == Arch::cuda || arch == Arch::amdgpu) {
    // Same fast path (and same all-zero bytes) as one `.fill(0)` per array on the
    // LLVM backends; also bumps the adstack-sizer data generation per array exactly
    // like fill_ndarray_fast_u32.
    for (Ndarray *arr : ndarrays) {
      fill_ndarray_fast_u32(arr, /*val=*/0);  // NOLINT
    }
    return;
  }
  Stream *stream = program_impl_->get_compute_device()->get_compute_stream();
  auto [cmdlist, res] = stream->new_command_list_unique();
  QD_ASSERT(res == RhiResult::success);
  for (Ndarray *arr : ndarrays) {
    cmdlist->buffer_fill(arr->ndarray_alloc_.get_ptr(0), arr->get_element_size() * arr->get_nelement(),
                         /*data=*/0);
    // Mirror fill_ndarray_fast_u32's sizer-cache eviction for host-issued fills.
    adstack_cache_->bump_ndarray_data_gen(&arr->ndarray_alloc_);
  }
  // Async submit: the fills are ordered on the compute stream after everything
  // previously submitted (e.g. the SNode clear_gradients kernel) and before any
  // later launches, matching the per-array `fill_ndarray` kernel ordering. No
  // sync is introduced at the wipe point; the buffers stay alive in `ndarrays_`.
  stream->submit(cmdlist.get());
}

std::pair<const StructType *, size_t> Program::get_struct_type_with_data_layout(const StructType *old_ty,
                                                                                const std::string &layout) {
  return program_impl_->get_struct_type_with_data_layout(old_ty, layout);
}

Program::~Program() {
  finalize();
}

DeviceCapabilityConfig translate_devcaps(const std::vector<std::string> &device_caps) {
  // Each device capability assignment uses an encoded integer (e.g. 0x10500 for SPIR-V 1.5, passed as decimal text),
  // or a flag such as `spirv_has_int8`.
  DeviceCapabilityConfig cfg{};
  for (const std::string &cap : device_caps) {
    std::string_view key;
    uint32_t value;
    size_t ieq = cap.find('=');
    if (ieq == std::string::npos) {
      key = cap;
      value = 1;
    } else {
      key = std::string_view(cap.c_str(), ieq);
      value = (uint32_t)std::atol(cap.c_str() + ieq + 1);
    }
    DeviceCapability devcap = str2devcap(key);
    cfg.set(devcap, value);
  }

  // Assign default device_caps (that always present).
  if (!cfg.contains(DeviceCapability::spirv_version)) {
    cfg.set(DeviceCapability::spirv_version, 0x10500);
  }
  return cfg;
}

int Program::allocate_snode_tree_id() {
  if (free_snode_tree_ids_.empty()) {
    return snode_trees_.size();
  } else {
    int id = free_snode_tree_ids_.top();
    free_snode_tree_ids_.pop();
    return id;
  }
}

void Program::enqueue_compute_op_lambda(std::function<void(Device *device, CommandList *cmdlist)> op,
                                        const std::vector<ComputeOpImageRef> &image_refs) {
  program_impl_->enqueue_compute_op_lambda(op, image_refs);
}

}  // namespace quadrants::lang
