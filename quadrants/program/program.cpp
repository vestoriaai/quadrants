// Program, context for Quadrants program execution

#include <iostream>
#include <cstdio>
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
  if (std::getenv("QD_CAPTURE_BACKTRACE") != nullptr) {
    std::fprintf(stderr, "[lk] cur_stream=%p\n",
                 quadrants::lang::CUDAContext::get_instance().get_stream());
  }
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

bool Program::step_capture_begin() {
#ifdef QD_WITH_CUDA
  if (compile_config_.arch != Arch::cuda) {
    return false;
  }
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

int64 Program::step_capture_end() {
#ifdef QD_WITH_CUDA
  QD_ASSERT(step_capture_stream_ != nullptr);
  CUDAContext::get_instance().make_current();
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
  CUDADriver::get_instance().graph_instantiate(&exec, graph, nullptr, nullptr, 0);
  CUDADriver::get_instance().graph_destroy(graph);
  if (exec == nullptr) {
    return -1;
  }
  step_graph_execs_.push_back(exec);
  return static_cast<int64>(step_graph_execs_.size()) - 1;
#else
  return -1;
#endif
}

void Program::step_capture_abort() {
#ifdef QD_WITH_CUDA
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
