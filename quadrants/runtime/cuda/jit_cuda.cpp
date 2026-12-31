#include <chrono>
#include <random>
#include <fstream>
#include <atomic>
#include <sys/stat.h>
#include <unistd.h>
#include <glob.h>

#include "quadrants/runtime/cuda/jit_cuda.h"
#include "quadrants/runtime/cuda/ptxas_pool.h"
#include "quadrants/runtime/llvm/llvm_context.h"
#include "quadrants/codegen/ir_dump.h"
#include "quadrants/util/environ_config.h"
#include "quadrants/util/io.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/Transforms/Scalar/LoopStrengthReduce.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "llvm/Transforms/Scalar/IndVarSimplify.h"
#include "llvm/Transforms/Utils.h"

namespace quadrants::lang {

#if defined(QD_WITH_CUDA)

bool module_has_runtime_initialize(const llvm::Module::FunctionListType &function_list) {
  for (auto &func : function_list) {
    if (func.getName() == "runtime_initialize") {
      return true;
    }
  }
  return false;
}

std::string moduleToDumpName(llvm::Module *const M) {
  const auto &function_list = M->getFunctionList();
  if (!function_list.empty() && !module_has_runtime_initialize(function_list)) {
    return function_list.front().getName().str();
  }
  return M->getName().str();
}

JITModuleCUDA::JITModuleCUDA(void *module) : module_(module) {
}

void *JITModuleCUDA::lookup_function(const std::string &name) {
  // TODO: figure out why using the guard leads to wrong tests results
  // auto context_guard = CUDAContext::get_instance().get_guard();
  CUDAContext::get_instance().make_current();
  void *func = nullptr;
  auto t = Time::get_time();
  auto err = CUDADriver::get_instance().module_get_function.call_with_warning(&func, module_, name.c_str());
  if (err) {
    QD_ERROR("Cannot look up function {}", name);
  }
  t = Time::get_time() - t;
  QD_TRACE("CUDA module_get_function {} costs {} ms", name, t * 1000);
  QD_ASSERT(func != nullptr);
  return func;
}

void JITModuleCUDA::call(const std::string &name,
                         const std::vector<void *> &arg_pointers,
                         const std::vector<int> &arg_sizes) {
  launch(name, 1, 1, 0, arg_pointers, arg_sizes);
}

void JITModuleCUDA::launch(const std::string &name,
                           std::size_t grid_dim,
                           std::size_t block_dim,
                           std::size_t dynamic_shared_mem_bytes,
                           const std::vector<void *> &arg_pointers,
                           const std::vector<int> &arg_sizes) {
  auto func = lookup_function(name);
  CUDAContext::get_instance().launch(func, name, arg_pointers, arg_sizes, grid_dim, block_dim,
                                     dynamic_shared_mem_bytes);
}

bool JITModuleCUDA::direct_dispatch() const {
  return false;
}

JITSessionCUDA::JITSessionCUDA(QuadrantsLLVMContext *tlctx,
                               const CompileConfig &config,
                               llvm::DataLayout data_layout,
                               ProgramImpl *program_impl)
    : JITSession(tlctx, config), data_layout(data_layout), program_impl_(program_impl), config_(config) {
  PtxCache::Config ptx_cache_config;
  ptx_cache_config.offline_cache_path = config.offline_cache_file_path;
  int compute_capability = CUDAContext::get_instance().get_compute_capability();
  ptx_cache_ = std::make_unique<PtxCache>(ptx_cache_config, config, compute_capability);
  // W43B P0-1: sibling directory of the ptx cache, keyed by the same PTX hash
  // (plus the register-cap axis, see load_or_build_cubin).
  cubin_cache_dir_ = join_path(config.offline_cache_file_path,
                               fmt::format("cubin_cache_sm_{}", compute_capability));

  finalizer_ = std::make_unique<Finalizer>(ptx_cache_.get());
  program_impl_->register_needs_finalizing(finalizer_.get());
}

JITModule *JITSessionCUDA::add_module(std::unique_ptr<llvm::Module> M, int max_reg, bool /*cache*/,
                                      const std::string &kernel_key) {
  // Read through get_environ_config, as codegen_llvm.cpp does for QD_DUMP_IR and QD_LOAD_IR, so that a value of 0
  // turns the variable off here too rather than only its absence.
  const bool dump_ir = get_environ_config(DUMP_IR_ENV.data()) != 0;
  const bool load_ptx_from_dump = get_environ_config(LOAD_PTX_ENV.data()) != 0;

  // Capture the dump name before compile_module_to_ptx renames functions via convert().
  std::string dump_name;
  if (dump_ir || load_ptx_from_dump) {
    dump_name = moduleToDumpName(M.get());
  }

  if (dump_ir && !dump_name.empty()) {
    std::filesystem::path ir_dump_dir = config_.debug_dump_path;
    std::filesystem::create_directories(ir_dump_dir);
    std::filesystem::path filename = ir_dump_dir / (dump_name + "_before_ptx.ll");
    std::error_code EC;
    llvm::raw_fd_ostream dest_file(filename.string(), EC);
    if (!EC) {
      M->print(dest_file, nullptr);
    } else {
      std::cout << "problem dumping file " << filename.string() << ": " << EC.message() << std::endl;
      QD_ERROR("Failed to dump LLVM IR to file: {}", filename.string());
    }
  }

  std::string ptx_cache_key;  // W43B P0-1: filled by compile_module_to_ptx
  auto ptx = compile_module_to_ptx(M, &ptx_cache_key);
  if (this->config_.print_kernel_asm) {
    static FileSequenceWriter writer("quadrants_kernel_nvptx_{:04d}.ptx", "module NVPTX");
    writer.write(ptx);
  }

  if (dump_ir && !dump_name.empty()) {
    std::filesystem::path ir_dump_dir = config_.debug_dump_path;
    std::filesystem::create_directories(ir_dump_dir);
    std::filesystem::path ptx_path = ir_dump_dir / (dump_name + ".ptx");
    if (std::ofstream out_file(ptx_path); out_file.is_open()) {
      out_file << ptx << std::endl;
      std::cout << "PTX dumped to: " << ptx_path.string() << std::endl;
    }
  }

  if (load_ptx_from_dump && !dump_name.empty()) {
    std::filesystem::path ir_dump_dir = config_.debug_dump_path;
    std::filesystem::path ptx_path = ir_dump_dir / (dump_name + ".ptx");
    std::ifstream in_file(ptx_path);
    if (in_file.is_open()) {
      QD_INFO("Loading PTX from file: {}", ptx_path.string());
      std::ostringstream ptx_stream;
      std::string line;
      while (std::getline(in_file, line)) {
        ptx_stream.write(line.c_str(), line.size());
        ptx_stream.write("\n", 1);
      }
      ptx_stream.write("\0", 1);  // Null-terminate the stream
      ptx = ptx_stream.str();
      in_file.close();
    } else {
      QD_WARN("Failed to open PTX file for loading: {}", ptx_path.string());
    }
  }

  // TODO: figure out why using the guard leads to wrong tests results
  // auto context_guard = CUDAContext::get_instance().get_guard();
  CUDAContext::get_instance().make_current();
  // Create module for object
  void *cuda_module;
  QD_TRACE("PTX size: {:.2f}KB", ptx.size() / 1024.0);
  auto t = Time::get_time();
  QD_TRACE("Loading module...");
  [[maybe_unused]] auto _ = CUDAContext::get_instance().get_lock_guard();

  if (max_reg == 0) {
    // perf/chol-regcap (2026-12-02): 80-register cap for Cholesky SIMD kernels.
    // nvcc native A/B showed 0.0635 -> 0.0580 ms (RTX 3090, 4096x27x27), but the
    // cap measured NEUTRAL on the qd-codegen kernel (0.175 ms both arms) — the
    // qd PTX spills at 80 regs, eating the occupancy gain. Default OFF; set
    // QD_CUDA_CHOL_MAX_REG=80 to opt in for experimentation.
    static const int chol_max_reg = [] {
      const char *v = std::getenv("QD_CUDA_CHOL_MAX_REG");
      if (v != nullptr) return std::atoi(v);
      return 0;
    }();
    if (chol_max_reg > 0 && ptx.find("cholesky") != std::string::npos) {
      max_reg = chol_max_reg;
    }
  }

  // W43B P0-1 (cubin fast path): bypass the in-driver JIT (ptxas inside
  // cuModuleLoadDataEx) by loading a cached precompiled cubin. Engaged only
  // when offline_cache is on (disk-backed caches exist), QD_CUBIN_CACHE != 0
  // (default on), and either a cached cubin exists or a usable ptxas was
  // found. ANY failure falls through to the legacy PTX load below, so a
  // machine without the toolchain runs byte-for-byte the old path. Note the
  // register-cap axis (max_reg) participates in the cubin cache key, matching
  // the CU_JIT_MAX_REGISTERS semantics of the driver-JIT path.
  bool cubin_loaded = false;
  // Kernel-key cubin alias path (P0-1b). Computed once; empty when this
  // module carries no artifact key (e.g. the runtime module).
  const std::string kernel_alias_path =
      kernel_key.empty()
          ? std::string()
          : cubin_path_for_kernel(config_.offline_cache_file_path,
                                  CUDAContext::get_instance().get_compute_capability(), kernel_key);
  if (this->config_.offline_cache && get_environ_config("QD_CUBIN_CACHE", 1) != 0) {
    std::string cubin = load_or_build_cubin(ptx_cache_key, ptx, max_reg);
    if (!cubin.empty()) {
      CUDADriver::get_instance().module_load_data_ex(&cuda_module, cubin.c_str(), 0, nullptr, nullptr);
      cubin_loaded = true;
      // P0-1b: alias the cubin under the ARTIFACT's offline-cache key so the
      // next process can register straight from key -> cubin (no LLVM).
      //
      // P0-1b FIX (mmjlab lookup failure): the kernel name baked into the IR
      // carries a session-scoped ordinal ("..._<n>_kernel_0_range_for", the
      // per-program kernel counter) while kernel_key hashes only
      // config+caps+AST and is ordinal-free. Two sessions with different
      // assembly shapes therefore build DIFFERENT IR/cubins under the SAME
      // key, and the qdc dump is last-writer-wins — so a first-writer-wins
      // alias desyncs from the qdc IR, and a warm direct-load then fails
      // lookup_function (mmjlab humanoid w4096: qdc said `_7`, alias held
      // `_5`). ALWAYS overwrite here: this same session dumps the qdc with
      // this same module's IR at exit, keeping the pair consistent.
      if (!kernel_alias_path.empty()) {
        quadrants::create_directories(cubin_cache_dir_);
        std::ofstream ofs(kernel_alias_path, std::ios::out | std::ios::binary | std::ios::trunc);
        if (ofs.is_open()) {
          ofs.write(cubin.data(), (std::streamsize)cubin.size());
        } else {
          QD_WARN("QD_CUBIN_CACHE: cannot write kernel cubin alias '{}'", kernel_alias_path);
        }
      }
      QD_TRACE("Loaded cached cubin for {} ({}B)", ptx_cache_key, cubin.size());
    }
  }
  if (!cubin_loaded && !kernel_alias_path.empty() && cubin_file_exists(kernel_alias_path)) {
    // This session registered the kernel through the legacy driver JIT (cubin
    // cache disabled, or ptxas missing/failed) while an alias from an older
    // session sits on disk — its content no longer matches the qdc IR this
    // session will dump. Invalidate it so future direct-loads fall back to
    // the always-correct full LLVM load instead of a stale-name lookup.
    ::unlink(kernel_alias_path.c_str());
  }

  // P0-1b: direct-cubin registration — a metadata-only artifact (no LLVM
  // module) MUST come with its transient cubin (staged by the manager).
  if (!cubin_loaded && M == nullptr) {
    QD_ERROR("add_module: metadata-only artifact without cubin (kernel_key={})", kernel_key);
    return nullptr;
  }

  if (!cubin_loaded) {
    constexpr int max_num_options = 8;
    int num_options = 0;
    uint32 options[max_num_options];
    void *option_values[max_num_options];

    // Insert options
    if (max_reg != 0) {
      options[num_options] = CU_JIT_MAX_REGISTERS;
      // Driver contract (cuda.h CU_JIT_MAX_REGISTERS "Option type: unsigned int",
      // consumed via cuModuleLoadDataEx): optionValues entries are POINTERS to the
      // values (upstream Taichi semantics). A previous round passed the value as
      // the pointer, which the driver silently ignored — keep &max_reg.
      option_values[num_options] = &max_reg;
      num_options++;
    }

    QD_ASSERT(num_options <= max_num_options);

    CUDADriver::get_instance().module_load_data_ex(&cuda_module, ptx.c_str(), num_options, options, option_values);
  }
  QD_TRACE("CUDA module load time : {}ms", (Time::get_time() - t) * 1000);
  // cudaModules.push_back(cudaModule);
  modules.push_back(std::make_unique<JITModuleCUDA>(cuda_module));
  return modules.back().get();
}

llvm::DataLayout JITSessionCUDA::get_data_layout() {
  return data_layout;
}

std::string convert(std::string new_name) {
  // Evil C++ mangling on Windows will lead to "unsupported characters in
  // symbol" error in LLVM PTX printer. Convert here.
  for (int i = 0; i < (int)new_name.size(); i++) {
    if (new_name[i] == '@') {
      new_name.replace(i, 1, "_at_");
    } else if (new_name[i] == '?') {
      new_name.replace(i, 1, "_qm_");
    } else if (new_name[i] == '$') {
      new_name.replace(i, 1, "_dl_");
    } else if (new_name[i] == '<') {
      new_name.replace(i, 1, "_lb_");
    } else if (new_name[i] == '>') {
      new_name.replace(i, 1, "_rb_");
    } else if (!std::isalpha(new_name[i]) && !std::isdigit(new_name[i]) && new_name[i] != '_' && new_name[i] != '.') {
      new_name.replace(i, 1, "_xx_");
    }
  }
  if (!new_name.empty())
    QD_ASSERT(isalpha(new_name[0]) || new_name[0] == '_' || new_name[0] == '.');
  return new_name;
}

std::string JITSessionCUDA::compile_module_to_ptx(std::unique_ptr<llvm::Module> &module,
                                                  std::string *cache_key_out) {
  QD_AUTO_PROF
  // Part of this function is borrowed from Halide::CodeGen_PTX_Dev.cpp
  if (llvm::verifyModule(*module, &llvm::errs())) {
    module->print(llvm::errs(), nullptr);
    QD_ERROR("LLVM Module broken");
  }

  using namespace llvm;

  if (this->config_.print_kernel_llvm_ir) {
    static FileSequenceWriter writer("quadrants_kernel_cuda_llvm_ir_{:04d}.ll", "unoptimized LLVM IR (CUDA)");
    writer.write(module.get());
  }

  std::string llvm_ir_str;
  llvm::raw_string_ostream llvm_ir_stream(llvm_ir_str);
  module->print(llvm_ir_stream, nullptr);
  llvm_ir_stream.flush();
  // M120: per-kernel fast-math override — modules compiled from a kernel with
  // `qd.kernel(fast_math=...)` carry the effective value as a module flag; the
  // flag is only attached on override, so default modules keep the config value
  // and their cache keys unchanged. The flag MUST participate in the PTX cache
  // key: fast-math changes PTX through the LLVM TargetOptions below without
  // touching the pre-pipeline IR text (A/B cache cross-contamination guard).
  bool fast_math_effective = this->config_.fast_math;
  if (auto *fm_flag = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(
          module->getModuleFlag("qd.fast_math"))) {
    fast_math_effective = fm_flag->getZExtValue() != 0;
  }
  // qdfp: per-kernel FP contraction override (`qd.kernel(fp_contract=...)`) -
  // same module-flag channel as fast_math above. false = FPOpFusion::Strict
  // at the TargetOptions below, i.e. the backend never contracts mul+add into
  // fma regardless of fast_math (which keeps owning reassoc/nsz/intrinsic
  // selection). nullopt keeps the historical behavior, and the value MUST
  // participate in the PTX cache key (contraction changes PTX through
  // TargetOptions without touching the pre-pipeline IR text - A/B cache
  // cross-contamination guard, same reasoning as the fast_math flag).
  std::optional<bool> fp_contract_override;
  if (auto *fc_flag = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(
          module->getModuleFlag("qd.fp_contract"))) {
    fp_contract_override = fc_flag->getZExtValue() != 0;
  }
  std::string ptx_cache_key =
      ptx_cache_->make_cache_key(llvm_ir_str, fast_math_effective, fp_contract_override);
  if (cache_key_out != nullptr) {
    *cache_key_out = ptx_cache_key;  // W43B P0-1: cubin cache rides the same key
  }
  std::optional<std::string> maybe_ptx = ptx_cache_->load_ptx(ptx_cache_key);
  if (maybe_ptx.has_value()) {
    QD_TRACE("Loaded PTX from cache for module {}", module->getName().str());
    return maybe_ptx.value();
  }

  for (auto &f : module->globals())
    f.setName(convert(f.getName().str()));
  for (auto &f : *module)
    f.setName(convert(f.getName().str()));

  llvm::Triple triple(module->getTargetTriple());

  // Allocate target machine

  std::string err_str;
  const llvm::Target *target = TargetRegistry::lookupTarget(triple.str(), err_str);
  QD_ERROR_UNLESS(target, err_str);

  TargetOptions options;
  if (fp_contract_override.has_value() && !*fp_contract_override) {
    // qdfp: contraction OFF wins over fast_math's Fast fusion - the kernel is
    // pinned to the text-order two-rounding form so its numerics no longer
    // depend on the read-path context (global vs SharedArray staging).
    options.AllowFPOpFusion = FPOpFusion::Strict;
    options.NoInfsFPMath = fast_math_effective ? 1 : 0;
    options.NoNaNsFPMath = fast_math_effective ? 1 : 0;
    options.NoSignedZerosFPMath = fast_math_effective ? 1 : 0;
    options.NoTrappingFPMath = fast_math_effective ? 1 : 0;
  } else if (fast_math_effective) {
    options.AllowFPOpFusion = FPOpFusion::Fast;
    // UnsafeFPMath was removed in LLVM 22; set the individual flags it implied
    options.NoInfsFPMath = 1;
    options.NoNaNsFPMath = 1;
    options.NoSignedZerosFPMath = 1;
    options.NoTrappingFPMath = 1;
  } else {
    options.AllowFPOpFusion = FPOpFusion::Strict;
    options.NoInfsFPMath = 0;
    options.NoNaNsFPMath = 0;
    options.NoSignedZerosFPMath = 0;
    options.NoTrappingFPMath = 0;
  }
  options.HonorSignDependentRoundingFPMathOption = 0;
  options.NoZerosInBSS = 0;
  options.GuaranteedTailCallOpt = 0;

  std::unique_ptr<TargetMachine> target_machine(
      target->createTargetMachine(triple, CUDAContext::get_instance().get_mcpu(), "", options, llvm::Reloc::PIC_,
                                  llvm::CodeModel::Small, CodeGenOptLevel::Aggressive));

  QD_ERROR_UNLESS(target_machine.get(), "Could not allocate target machine!");

  module->setDataLayout(target_machine->createDataLayout());

  QuadrantsLLVMContext::strip_nvvmir_version(module.get());

  // Set up passes
  llvm::SmallString<8> outstr;
  raw_svector_ostream ostream(outstr);
  ostream.SetUnbuffered();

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

  // NVidia's libdevice library uses a __nvvm_reflect to choose
  // how to handle denormalized numbers. (The pass replaces calls
  // to __nvvm_reflect with a constant via a map lookup. The inliner
  // pass then resolves these situations to fast code, often a single
  // instruction per decision point.)
  //
  // The default is (more) IEEE like handling. FTZ mode flushes them
  // to zero. (This may only apply to single-precision.)
  //
  // The libdevice documentation covers other options for math accuracy
  // such as replacing division with multiply by the reciprocal and
  // use of fused-multiply-add, but they do not seem to be controlled
  // by this __nvvvm_reflect mechanism and may be flags to earlier compiler
  // passes.
  const auto kFTZDenorms = 1;

  // Insert a module flag for the FTZ handling.
  module->addModuleFlag(llvm::Module::Override, "nvvm-reflect-ftz", kFTZDenorms);

  if (kFTZDenorms) {
    for (llvm::Function &fn : *module) {
      /* nvptx-f32ftz was deprecated.
       *
       * https://github.com/llvm/llvm-project/commit/a4451d88ee456304c26d552749aea6a7f5154bde#diff-6fda74ef428299644e9f49a2b0994c0d850a760b89828f655030a114060d075a
       */
      fn.addFnAttr("denormal-fp-math-f32", "preserve-sign");

      // Use unsafe fp math for sqrt.approx instead of sqrt.rn
      fn.addFnAttr("unsafe-fp-math", "true");
    }
  }

  mpm.run(*module, mam);

  llvm::legacy::PassManager legacy_pm;
  legacy_pm.add(createTargetTransformInfoWrapperPass(target_machine->getTargetIRAnalysis()));

  // Override default to generate verbose assembly.
  target_machine->Options.MCOptions.AsmVerbose = true;

  legacy_pm.add(llvm::createLoopStrengthReducePass());
  legacy_pm.add(llvm::createSeparateConstOffsetFromGEPPass(false));
  legacy_pm.add(llvm::createEarlyCSEPass(true));

  // Ask the target to add backend passes as necessary.
  bool fail =
      target_machine->addPassesToEmitFile(legacy_pm, ostream, nullptr, llvm::CodeGenFileType::AssemblyFile, true);

  QD_ERROR_IF(fail, "Failed to set up passes to emit PTX source\n");

  {
    QD_PROFILER("llvm_module_pass");
    legacy_pm.run(*module);
  }

  if (this->config_.print_kernel_llvm_ir_optimized) {
    static FileSequenceWriter writer("quadrants_kernel_cuda_llvm_ir_optimized_{:04d}.ll", "optimized LLVM IR (CUDA)");
    writer.write(module.get());
  }

  std::string buffer(outstr.begin(), outstr.end());
  append_compute_cache_bypass_nonce_if_disabled(buffer, this->config_);

  // Null-terminate the ptx source
  buffer.push_back(0);
  ptx_cache_->store_ptx(ptx_cache_key, buffer);
  return buffer;
}

void append_compute_cache_bypass_nonce_if_disabled(std::string &ptx, const CompileConfig &compile_config) {
  // CUDA_CACHE_DISABLE is captured at libcuda init time so it cannot be toggled mid-process; appending a per-session
  // comment shifts the PTX hash that the driver compute cache uses, forcing ptxas to re-run cold. The nonce is
  // `static` so that within one process every call sees the same value: two kernels in the same run that produce
  // identical PTX still hit the driver cache and skip a second ptxas invocation, while only cross-process reuse is
  // broken - the property needed for clean cold-cache measurements when offline_cache=false. We mix a high-resolution
  // timestamp with a random_device draw so back-to-back processes (CI matrix runs, `for i in {1..N}; do ./bench`)
  // cannot collide on the same wall-clock second the way std::time(nullptr) would.
  if (compile_config.offline_cache) {
    return;
  }
  static const std::string session_nonce = []() {
    auto now = std::chrono::system_clock::now().time_since_epoch().count();
    auto entropy = std::random_device{}();
    return fmt::format("\n// quadrants-session-nonce: {}-{:08x}\n", static_cast<int64_t>(now), entropy);
  }();
  ptx.append(session_nonce);
}

// W43B P0-1: locate a usable ptxas binary. Priority: QD_PTXAS env override,
// then well-known toolkit locations (highest CUDA-* version wins for the
// ~/.local glob), then Triton's bundled ptxas next to the quadrants package.
// Returns "" when nothing executable is found (=> legacy driver-JIT path).
static std::string resolve_ptxas_path() {
  auto is_exec = [](const std::string &p) {
    return ::access(p.c_str(), X_OK) == 0;
  };
  if (const char *v = std::getenv("QD_PTXAS")) {
    if (v[0] != '\0' && is_exec(v)) {
      return v;
    }
  }
  constexpr const char *kFixedCandidates[] = {
      "/usr/local/cuda/bin/ptxas",
      "/usr/local/cuda/bin/ptxas-13",
      "/usr/local/cuda-13/bin/ptxas",
      "/usr/local/cuda-12/bin/ptxas",
  };
  for (const auto *c : kFixedCandidates) {
    if (is_exec(c)) {
      return c;
    }
  }
  // ~/.local/cuda-*/bin/ptxas — pick the highest version string.
  std::string home_glob = std::string(std::getenv("HOME") ? std::getenv("HOME") : "") + "/.local/cuda-*/bin/ptxas";
  glob_t g;
  std::memset(&g, 0, sizeof(g));
  if (::glob(home_glob.c_str(), 0, nullptr, &g) == 0 && g.gl_pathc > 0) {
    std::string best;
    for (size_t i = 0; i < g.gl_pathc; ++i) {
      std::string p = g.gl_pathv[i];
      if (is_exec(p) && p > best) {
        best = p;
      }
    }
    ::globfree(&g);
    if (!best.empty()) {
      return best;
    }
  }
  // Triton's bundled ptxas, if quadrants is installed next to it.
  if (const char *pkg = std::getenv("QD_PYTHON_PACKAGE_DIR")) {
    std::string cand = fmt::format("{}/../triton/backends/nvidia/bin/ptxas", pkg);
    if (is_exec(cand)) {
      return cand;
    }
  }
  return "";
}

std::string JITSessionCUDA::load_or_build_cubin(const std::string &ptx_cache_key,
                                                const std::string &ptx,
                                                int max_reg) {
  // The register cap changes SASS, so it joins the key (mirrors the
  // CU_JIT_MAX_REGISTERS option of the driver-JIT path).
  std::string full_key = ptx_cache_key;
  if (max_reg != 0) {
    full_key += fmt::format("_r{}", max_reg);
  }
  const std::string cubin_path = join_path(cubin_cache_dir_, full_key + ".cubin");
  {
    // 1. Disk hit
    std::ifstream ifs(cubin_path, std::ios::in | std::ios::binary);
    if (ifs.is_open()) {
      std::string cubin((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
      if (!cubin.empty()) {
        return cubin;
      }
    }
  }
  // 2. Build with a bundled ptxas. Session-cached state so a broken/missing
  // toolchain costs exactly one resolution and one failed spawn, not one per
  // kernel.
  static std::string ptxas_path = resolve_ptxas_path();
  static int ptxas_state = 0;  // 0=untested, 1=ok, -1=broken
  if (ptxas_path.empty()) {
    return "";
  }
  if (ptxas_state == 0) {
    std::string probe_cmd = fmt::format("'{}' --version > /dev/null 2>&1", ptxas_path);
    ptxas_state = (std::system(probe_cmd.c_str()) == 0) ? 1 : -1;
    if (ptxas_state == -1) {
      QD_WARN("QD_CUBIN_CACHE: ptxas at '{}' failed --version; falling back to driver JIT", ptxas_path);
    }
  }
  if (ptxas_state != 1) {
    return "";
  }

  quadrants::create_directories(cubin_cache_dir_);
  const std::string tmp_ptx = cubin_path + ".tmp.ptx";
  const std::string tmp_cubin = cubin_path + ".tmp.cubin";
  {
    // The in-memory engine PTX carries the trailing NUL the driver contract
    // expects (compile_module_to_ptx pushes '\0'); the ptxas CLI reads a FILE
    // and treats an embedded NUL as premature EOF — strip it for the file.
    std::string_view clean(ptx);
    while (!clean.empty() && clean.back() == '\0') {
      clean.remove_suffix(1);
    }
    std::ofstream ofs(tmp_ptx, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
      return "";
    }
    ofs.write(clean.data(), (std::streamsize)clean.size());
    ofs.close();
    if (!ofs) {
      ::unlink(tmp_ptx.c_str());
      return "";
    }
  }
  int compute_capability = CUDAContext::get_instance().get_compute_capability();
  std::string regcap;
  if (max_reg != 0) {
    regcap = fmt::format("--maxrregcount={} ", max_reg);
  }
  const std::string err_path = tmp_ptx + ".err";
  std::string cmd = fmt::format("'{}' -arch=sm_{} {}-o '{}' '{}' 2>'{}'", ptxas_path, compute_capability, regcap,
                                tmp_cubin, tmp_ptx, err_path);
  // W44 R5: ptxas 子进程池派发 (ptxas_pool.h)。QD_PTXAS_JOBS=1 时内联执行 =
  // 原串行路径逐字等价; >1 时作业入池 (与其它在飞 ptxas 作业并行, 调用线程
  // 阻塞至本作业完成) — add_module 的 cubin 获取/模块加载时序与现状一致。
  // cmd 以值捕获 (作业可能晚于本行执行, 不得悬垂引用调用栈帧)。
  const int rc = run_ptxas_job([cmd]() -> int { return std::system(cmd.c_str()); });
  std::string cubin;
  if (rc == 0) {
    std::ifstream ifs(tmp_cubin, std::ios::in | std::ios::binary);
    if (ifs.is_open()) {
      cubin = std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    }
  }
  ::unlink(tmp_ptx.c_str());
  if (rc != 0 || cubin.size() < 1024) {  // ELF header alone is never this small
    // Keep the failure bounded: first 3 failures warn with the retained
    // .err path so a toolchain/PTX-dialect mismatch is diagnosable without
    // flooding the log on a 200-kernel scenario.
    static std::atomic<int> warn_left{3};
    if (warn_left.fetch_sub(1) > 0) {
      std::string err_head;
      {
        std::ifstream efs(err_path, std::ios::in | std::ios::binary);
        char buf[256] = {0};
        efs.read(buf, sizeof(buf) - 1);
        err_head = std::string(buf, (size_t)efs.gcount());
      }
      for (auto &ch : err_head) {
        if (ch == '\n') {
          ch = ' ';
        }
      }
      QD_WARN("QD_CUBIN_CACHE: ptxas rc={} size={} key={} err: {}", rc, cubin.size(), full_key, err_head);
    }
    ::unlink(tmp_cubin.c_str());
    ::unlink(err_path.c_str());
    return "";  // fall through to legacy driver-JIT path
  }
  ::unlink(err_path.c_str());
  // Publish atomically-ish: rename into place so concurrent readers never see
  // a truncated cubin.
  if (::rename(tmp_cubin.c_str(), cubin_path.c_str()) != 0) {
    // Keep the in-memory copy usable for this session even if the publish
    // fails (read-only cache dir etc.).
    ::unlink(tmp_cubin.c_str());
  }
  return cubin;
}

std::string cubin_path_for_kernel(const std::string &offline_cache_path, int compute_capability,
                                  const std::string &kernel_key) {
  return join_path(offline_cache_path, fmt::format("cubin_cache_sm_{}", compute_capability),
                   fmt::format("k_{}.cubin", kernel_key));
}

bool cubin_file_exists(const std::string &path) {
  std::ifstream ifs(path, std::ios::in | std::ios::binary);
  return ifs.is_open();
}

std::string cubin_file_read(const std::string &path) {
  std::ifstream ifs(path, std::ios::in | std::ios::binary);
  if (!ifs.is_open()) {
    return "";
  }
  return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

std::unique_ptr<JITSession> create_llvm_jit_session_cuda(QuadrantsLLVMContext *tlctx,
                                                         const CompileConfig &config,
                                                         Arch arch,
                                                         ProgramImpl *program_impl) {
  QD_ASSERT(arch == Arch::cuda);
  // https://docs.nvidia.com/cuda/nvvm-ir-spec/index.html#data-layout
  auto data_layout = QuadrantsLLVMContext::get_data_layout(arch);
  return std::make_unique<JITSessionCUDA>(tlctx, config, data_layout, program_impl);
}
#else
std::unique_ptr<JITSession> create_llvm_jit_session_cuda(QuadrantsLLVMContext *tlctx,
                                                         const CompileConfig &config,
                                                         Arch arch const ProgramImpl *program_impl) {
  QD_NOT_IMPLEMENTED
}
#endif

}  // namespace quadrants::lang
