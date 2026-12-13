#include "quadrants/codegen/cpu/codegen_cpu.h"

#include "quadrants/runtime/program_impls/llvm/llvm_program.h"
#include "quadrants/common/core.h"
#include "quadrants/util/io.h"
#include "quadrants/util/lang_util.h"
#include "quadrants/util/file_sequence_writer.h"
#include "quadrants/program/program.h"
#include "quadrants/ir/ir.h"
#include "quadrants/ir/statements.h"
#include "quadrants/ir/transforms.h"
#include "quadrants/ir/analysis.h"
#include "quadrants/analysis/offline_cache_util.h"

#include "llvm/TargetParser/Host.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Transforms/IPO.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/StandardInstrumentations.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"

namespace quadrants::lang {

namespace {

class TaskCodeGenCPU : public TaskCodeGenLLVM {
 public:
  using IRVisitor::visit;

  TaskCodeGenCPU(int id, const CompileConfig &config, QuadrantsLLVMContext &tlctx, const Kernel *kernel, IRNode *ir)
      : TaskCodeGenLLVM(id, config, tlctx, kernel, ir, nullptr) {
    QD_AUTO_PROF
  }

  void create_offload_range_for(OffloadedStmt *stmt) override {
    int step = 1;

    // In parallel for-loops reversing the order doesn't make sense.
    // However, we may need to support serial offloaded range for's in the
    // future, so it still makes sense to reverse the order here.
    if (stmt->reversed) {
      step = -1;
    }

    auto *tls_prologue = create_xlogue(stmt->tls_prologue);

    // The loop body
    llvm::Function *body;
    {
      auto guard =
          get_function_creation_guard({llvm::PointerType::get(get_runtime_type("RuntimeContext"), 0),
                                       llvm::PointerType::getUnqual(*llvm_context), tlctx->get_data_type<int>()});

      auto loop_var = create_entry_block_alloca(PrimitiveType::i32);
      loop_vars_llvm[stmt].push_back(loop_var);
      builder->CreateStore(get_arg(2), loop_var);
      stmt->body->accept(this);

      body = guard.body;
    }

    llvm::Value *epilogue = create_xlogue(stmt->tls_epilogue);

    auto [begin, end] = get_range_for_bounds(stmt);

    // Q1 (launch floor): allow the runtime's small-range inline fast path only
    // for tasks that kept their original user bounds. The per-worker rewrite
    // (make_cpu_per_worker_range_for) reshapes plain range-fors into an outer
    // [0, cpu_max_num_threads) loop whose [begin, end) no longer describes the
    // user iteration count — inlining those would silently serialize every
    // kernel (the CPU-2 regression).
    // Q1 wave-2 (cut 2): the rewrite now stamps an authoritative
    // `cpu_per_worker_rewritten` marker plus the pre-rewrite bound kinds and
    // values, so the runtime can recover the true user iteration count for
    // rewritten tasks too (constant bounds carried verbatim; dynamic bounds
    // via the same global-tmp offsets the rewritten body loads). Dynamic
    // small kernels then inline on the submitting thread and large ones pool
    // with a desired-thread count capped at the true nonempty-chunk count.
    const bool per_worker_rewritten = stmt->cpu_per_worker_rewritten;
    call("cpu_parallel_range_for", get_arg(0), tlctx->get_constant(stmt->num_cpu_threads), begin, end,
         tlctx->get_constant(step), tlctx->get_constant(stmt->block_dim), tls_prologue, body, epilogue,
         tlctx->get_constant(stmt->tls_size),
         tlctx->get_constant(per_worker_rewritten ? 0 : 1),
         tlctx->get_constant(per_worker_rewritten ? 1 : 0),
         tlctx->get_constant(stmt->user_const_begin ? 1 : 0),
         tlctx->get_constant(stmt->user_const_end ? 1 : 0),
         tlctx->get_constant((int64)(stmt->user_const_begin ? (int64)stmt->user_begin_value
                                                            : (int64)stmt->begin_offset)),
         tlctx->get_constant((int64)(stmt->user_const_end ? (int64)stmt->user_end_value
                                                          : (int64)stmt->end_offset)),
         tlctx->get_constant(compile_config.cpu_per_worker_min_block_dim));
  }

  void create_offload_mesh_for(OffloadedStmt *stmt) override {
    auto *tls_prologue = create_mesh_xlogue(stmt->tls_prologue);

    llvm::Function *body;
    {
      auto guard =
          get_function_creation_guard({llvm::PointerType::get(get_runtime_type("RuntimeContext"), 0),
                                       llvm::PointerType::getUnqual(*llvm_context), tlctx->get_data_type<int>()});

      for (int i = 0; i < stmt->mesh_prologue->size(); i++) {
        auto &s = stmt->mesh_prologue->statements[i];
        s->accept(this);
      }

      if (stmt->bls_prologue) {
        stmt->bls_prologue->accept(this);
      }

      auto loop_test_bb = llvm::BasicBlock::Create(*llvm_context, "loop_test", func);
      auto loop_body_bb = llvm::BasicBlock::Create(*llvm_context, "loop_body", func);
      auto func_exit = llvm::BasicBlock::Create(*llvm_context, "func_exit", func);
      auto loop_index = create_entry_block_alloca(llvm::Type::getInt32Ty(*llvm_context));
      builder->CreateStore(tlctx->get_constant(0), loop_index);
      builder->CreateBr(loop_test_bb);

      {
        builder->SetInsertPoint(loop_test_bb);
        auto *loop_index_load = builder->CreateLoad(builder->getInt32Ty(), loop_index);
        auto cond = builder->CreateICmp(llvm::CmpInst::Predicate::ICMP_SLT, loop_index_load,
                                        llvm_val[stmt->owned_num_local.find(stmt->major_from_type)->second]);
        builder->CreateCondBr(cond, loop_body_bb, func_exit);
      }

      {
        builder->SetInsertPoint(loop_body_bb);
        loop_vars_llvm[stmt].push_back(loop_index);
        for (int i = 0; i < stmt->body->size(); i++) {
          auto &s = stmt->body->statements[i];
          s->accept(this);
        }
        auto *loop_index_load = builder->CreateLoad(builder->getInt32Ty(), loop_index);
        builder->CreateStore(builder->CreateAdd(loop_index_load, tlctx->get_constant(1)), loop_index);
        builder->CreateBr(loop_test_bb);
        builder->SetInsertPoint(func_exit);
      }

      if (stmt->bls_epilogue) {
        stmt->bls_epilogue->accept(this);
      }

      body = guard.body;
    }

    llvm::Value *epilogue = create_mesh_xlogue(stmt->tls_epilogue);

    call("cpu_parallel_mesh_for", get_arg(0), tlctx->get_constant(stmt->num_cpu_threads),
         tlctx->get_constant(stmt->mesh->num_patches), tlctx->get_constant(stmt->block_dim), tls_prologue, body,
         epilogue, tlctx->get_constant(stmt->tls_size));
  }

  void create_bls_buffer(OffloadedStmt *stmt) {
    auto type = llvm::ArrayType::get(llvm::Type::getInt8Ty(*llvm_context), stmt->bls_size);
    bls_buffer = new llvm::GlobalVariable(*module, type, false, llvm::GlobalValue::ExternalLinkage, nullptr,
                                          "bls_buffer", nullptr, llvm::GlobalVariable::LocalExecTLSModel, 0);
    /* module->getOrInsertGlobal("bls_buffer", type);
    bls_buffer = module->getNamedGlobal("bls_buffer");
    bls_buffer->setAlignment(llvm::MaybeAlign(8));*/ // TODO(changyu): Fix JIT session error: Symbols not found: [ __emutls_get_address ] in python 3.10

    // initialize the variable with an undef value to ensure it is added to the
    // symbol table
    bls_buffer->setInitializer(llvm::UndefValue::get(type));
  }

  // CPU block-tier ("virtual block") dispatch: tasks whose body uses a `qd.simt.block.SharedArray`
  // or a `qd.simt.block.sync()` / `mem_fence()` run through `cpu_block_parallel_for` (runtime.cpp),
  // which realizes the GPU block contract literally - one block's `block_dim` virtual threads run
  // concurrently (one std::thread each, `vt` = `block.thread_idx()`), the block barrier converges
  // them, and the addrspace(0) globals `TaskCodeGenLLVM::visit(AllocaStmt)` emits for shared
  // allocas act as the per-block shared-memory window (blocks never overlap in time).
  void create_offload_block_range_for(OffloadedStmt *stmt) {
    int step = stmt->reversed ? -1 : 1;

    auto *tls_prologue = create_xlogue(stmt->tls_prologue);

    // The loop body - identical shape to `create_offload_range_for`: a function
    // (RuntimeContext *, tls, loop_var) called once per (block, virtual thread) pair.
    llvm::Function *body;
    {
      auto guard =
          get_function_creation_guard({llvm::PointerType::get(get_runtime_type("RuntimeContext"), 0),
                                       llvm::PointerType::getUnqual(*llvm_context), tlctx->get_data_type<int>()});

      auto loop_var = create_entry_block_alloca(PrimitiveType::i32);
      loop_vars_llvm[stmt].push_back(loop_var);
      builder->CreateStore(get_arg(2), loop_var);
      stmt->body->accept(this);

      body = guard.body;
    }

    llvm::Value *epilogue = create_xlogue(stmt->tls_epilogue);

    auto [begin, end] = get_range_for_bounds(stmt);

    call("cpu_block_parallel_for", get_arg(0), begin, end, tlctx->get_constant(step),
         tlctx->get_constant(stmt->block_dim), tls_prologue, body, epilogue, tlctx->get_constant(stmt->tls_size));
  }

  void visit(OffloadedStmt *stmt) override {
    QD_ASSERT(current_offload == nullptr);
    current_offload = stmt;
    if (stmt->bls_size > 0)
      create_bls_buffer(stmt);
    using Type = OffloadedStmt::TaskType;
    // Block-tier classification + last-resort contract guards. The authoritative validation
    // runs on the main compile thread at the end of `irpass::compile_to_offloads` (errors
    // thrown from this per-task codegen run on a `ParallelExecutor` worker, where a throw
    // cannot reach Python); anything that still reaches this point is a pipeline invariant
    // violation.
    const bool block_tier = stmt->uses_block_tier_ops();
    if (block_tier) {
      if (stmt->task_type != Type::range_for) {
        QD_ERROR(
            "CPU block-tier ops (qd.simt.block.SharedArray / block.sync / block.mem_fence) require a top-level "
            "`for` annotated with qd.loop_config(block_dim=N); this task is a {}",
            OffloadedStmt::task_type_name(stmt->task_type));
      } else if (stmt->uses_rand_stmt()) {
        QD_ERROR(
            "qd.random inside a CPU block-tier loop is not supported: rand states are indexed by the pool thread id, "
            "which block-tier virtual threads (up to block_dim-1) would index out of bounds");
      } else if (stmt->block_dim <= 0 || stmt->block_dim > 1024) {
        QD_ERROR(
            "CPU block-tier loops need qd.loop_config(block_dim=N) with 1 <= N <= 1024 (one std::thread per virtual "
            "thread per block; N must be a power of two), but block_dim is {}",
            stmt->block_dim);
      }
    }
    auto offloaded_task_name = init_offloaded_task_function(stmt);
    if (compile_config.kernel_profiler && arch_is_cpu(compile_config.arch)) {
      call("LLVMRuntime_profiler_start", get_runtime(), builder->CreateGlobalStringPtr(offloaded_task_name));
    }
    if (stmt->task_type == Type::serial) {
      stmt->body->accept(this);
    } else if (stmt->task_type == Type::range_for) {
      if (block_tier) {
        create_offload_block_range_for(stmt);
      } else {
        create_offload_range_for(stmt);
      }
    } else if (stmt->task_type == Type::mesh_for) {
      create_offload_mesh_for(stmt);
    } else if (stmt->task_type == Type::struct_for) {
      stmt->block_dim = std::min(stmt->snode->parent->max_num_elements(), (int64)stmt->block_dim);
      create_offload_struct_for(stmt);
    } else if (stmt->task_type == Type::listgen) {
      emit_list_gen(stmt);
    } else if (stmt->task_type == Type::gc) {
      emit_gc(stmt);
    } else {
      QD_NOT_IMPLEMENTED
    }
    if (compile_config.kernel_profiler && arch_is_cpu(compile_config.arch)) {
      llvm::IRBuilderBase::InsertPointGuard guard(*builder);
      builder->SetInsertPoint(final_block);
      call("LLVMRuntime_profiler_stop", get_runtime());
    }
    finalize_offloaded_task_function();
    // Host-side adstack sizing: on CPU the adstack slot is indexed by `cpu_thread_id` in
    // [0, num_cpu_threads), so sizing is independent of iteration count. Serial tasks run on the
    // launcher with `cpu_thread_id == 0`. Dynamic offsets stay -1 because CPU never reads begin/end
    // from gtmps for sizing - the thread pool bound is always tight.
    if (current_task->ad_stack.per_thread_stride > 0) {
      int cpu_threads = 1;
      if (stmt->task_type != OffloadedStmt::TaskType::serial && stmt->num_cpu_threads > 0) {
        cpu_threads = stmt->num_cpu_threads;
      }
      // Block-tier virtual threads run with cpu_thread_id = vt in [0, block_dim), so the
      // per-thread adstack slot space must cover the block width, not just the pool size.
      if (stmt->uses_block_tier_ops()) {
        cpu_threads = std::max(cpu_threads, stmt->block_dim);
      }
      current_task->ad_stack.static_num_threads = static_cast<std::size_t>(cpu_threads);
    }
    // Propagate qd.checkpoint id off the offloaded stmt onto the codegen task so the CPU KernelLauncher can implement
    // host-branch gating (slice 6). Matches the equivalent lines in `codegen_cuda.cpp` / `codegen_amdgpu.cpp`. Without
    // this assignment every task ends up with `checkpoint_id == -1` ("no checkpoint") and the launcher's resume / yield
    // logic can't tell which tasks belong to which `qd.checkpoint(...)` block.
    current_task->checkpoint_id = stmt->checkpoint_id;
    offloaded_tasks.push_back(*current_task);
    current_task = nullptr;
    current_offload = nullptr;
  }

  void visit(ExternalFuncCallStmt *stmt) override {
    if (stmt->type == ExternalFuncCallStmt::BITCODE) {
      TaskCodeGenLLVM::visit_call_bitcode(stmt);
    } else if (stmt->type == ExternalFuncCallStmt::SHARED_OBJECT) {
      TaskCodeGenLLVM::visit_call_shared_object(stmt);
    } else {
      QD_NOT_IMPLEMENTED
    }
  }

 private:
  std::tuple<llvm::Value *, llvm::Value *> get_spmd_info() override {
    auto thread_idx = tlctx->get_constant(0);
    auto block_dim = tlctx->get_constant(1);
    return std::make_tuple(thread_idx, block_dim);
  }
};

static llvm::Triple get_host_target_triple() {
  auto expected_jtmb = llvm::orc::JITTargetMachineBuilder::detectHost();
  if (!expected_jtmb) {
    QD_ERROR("LLVM TargetMachineBuilder has failed.");
  }
  return expected_jtmb->getTargetTriple();
}

}  // namespace

#ifdef QD_WITH_LLVM
LLVMCompiledTask KernelCodeGenCPU::compile_task(int task_codegen_id,
                                                const CompileConfig &config,
                                                std::unique_ptr<llvm::Module> &&module,
                                                IRNode *block) {
  TaskCodeGenCPU gen(task_codegen_id, config, get_quadrants_llvm_context(), kernel, block);
  return gen.run_compilation();
}

void KernelCodeGenCPU::optimize_module(llvm::Module *module) {
  QD_AUTO_PROF
  const auto &compile_config = get_compile_config();
  auto triple = get_host_target_triple();

  std::string err_str;
  const llvm::Target *target = llvm::TargetRegistry::lookupTarget(triple.str(), err_str);
  QD_ERROR_UNLESS(target, err_str);

  llvm::TargetOptions options;
  if (compile_config.fast_math) {
    options.AllowFPOpFusion = llvm::FPOpFusion::Fast;
    options.NoInfsFPMath = 1;
    options.NoNaNsFPMath = 1;
  } else {
    options.AllowFPOpFusion = llvm::FPOpFusion::Strict;
    options.NoInfsFPMath = 0;
    options.NoNaNsFPMath = 0;
  }
  // qdfp-cpu (Q8): per-kernel fp_contract=false pins backend fusion off for
  // this kernel's module (AllowFPOpFusion::Strict), mirroring the 386347b CUDA
  // PTX-emission semantics; belt-and-braces alongside the builder-level
  // AllowContract suppression in TaskCodeGenLLVM::initialize_context. true /
  // unset keep the config-derived setting above (default path untouched).
  if (kernel != nullptr && kernel->compile_options.fp_contract.has_value() && !*kernel->compile_options.fp_contract) {
    options.AllowFPOpFusion = llvm::FPOpFusion::Strict;
  }
  options.NoZerosInBSS = false;
  options.GuaranteedTailCallOpt = false;

  llvm::StringRef mcpu = llvm::sys::getHostCPUName();
  std::unique_ptr<llvm::TargetMachine> target_machine(target->createTargetMachine(
      triple, mcpu.str(), "", options, llvm::Reloc::PIC_, llvm::CodeModel::Small, llvm::CodeGenOptLevel::Aggressive));

  QD_ERROR_UNLESS(target_machine.get(), "Could not allocate target machine!");

  module->setDataLayout(target_machine->createDataLayout());

  llvm::LoopAnalysisManager lam;
  llvm::FunctionAnalysisManager fam;
  llvm::CGSCCAnalysisManager cgam;
  llvm::ModuleAnalysisManager mam;

  llvm::PassBuilder pb(target_machine.get());
  pb.registerModuleAnalyses(mam);
  pb.registerCGSCCAnalyses(cgam);
  pb.registerFunctionAnalyses(fam);
  pb.registerLoopAnalyses(lam);
  pb.crossRegisterProxies(lam, fam, cgam, mam);

  llvm::ModulePassManager mpm = pb.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O3);

  mpm.run(*module, mam);

  llvm::legacy::PassManager legacy_pm;
  legacy_pm.add(llvm::createTargetTransformInfoWrapperPass(target_machine->getTargetIRAnalysis()));
  legacy_pm.add(llvm::createLoopStrengthReducePass());
  legacy_pm.add(llvm::createSeparateConstOffsetFromGEPPass(false));
  legacy_pm.add(llvm::createEarlyCSEPass(true));

  {
    QD_PROFILER("llvm_module_pass");
    legacy_pm.run(*module);
  }

  llvm::SmallString<8> outstr;
  llvm::raw_svector_ostream ostream(outstr);
  ostream.SetUnbuffered();
  if (compile_config.print_kernel_asm) {
    llvm::legacy::PassManager asm_pm;
    target_machine->addPassesToEmitFile(asm_pm, ostream, nullptr, llvm::CodeGenFileType::AssemblyFile);
    asm_pm.run(*module);
  }

  if (compile_config.print_kernel_asm) {
    static FileSequenceWriter writer("quadrants_kernel_cpu_llvm_ir_optimized_asm_{:04d}.s",
                                     "optimized assembly code (CPU)");
    std::string buffer(outstr.begin(), outstr.end());
    writer.write(buffer);
  }

  if (compile_config.print_kernel_llvm_ir_optimized) {
    if (false) {
      QD_INFO("Functions with > 100 instructions in optimized LLVM IR:");
      QuadrantsLLVMContext::print_huge_functions(module);
    }
    static FileSequenceWriter writer("quadrants_kernel_cpu_llvm_ir_optimized_{:04d}.ll", "optimized LLVM IR (CPU)");
    writer.write(module);
  }
}

#endif  // QD_WITH_LLVM
}  // namespace quadrants::lang
