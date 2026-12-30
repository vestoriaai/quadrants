#include <memory>

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Scalar.h"
#include "llvm/Transforms/Scalar/GVN.h"
#include "llvm/Transforms/IPO.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/StandardInstrumentations.h"
#include "llvm/Analysis/LoopAnalysisManager.h"

#include "quadrants/rhi/cuda/cuda_context.h"
#include "quadrants/rhi/cuda/cuda_driver.h"
#include "quadrants/jit/jit_session.h"
#include "quadrants/util/lang_util.h"
#include "quadrants/program/program.h"
#include "quadrants/system/timer.h"
#include "quadrants/util/file_sequence_writer.h"
#include "quadrants/runtime/cuda/ptx_cache.h"
#include "quadrants/program/program_impl.h"

#define QD_RUNTIME_HOST
#include "quadrants/program/context.h"
#undef QD_RUNTIME_HOST

namespace quadrants::lang {

#if defined(QD_WITH_CUDA)
class JITModuleCUDA : public JITModule {
 private:
  void *module_;

 public:
  explicit JITModuleCUDA(void *module);
  void *lookup_function(const std::string &name) override;
  void call(const std::string &name,
            const std::vector<void *> &arg_pointers,
            const std::vector<int> &arg_sizes) override;
  void launch(const std::string &name,
              std::size_t grid_dim,
              std::size_t block_dim,
              std::size_t dynamic_shared_mem_bytes,
              const std::vector<void *> &arg_pointers,
              const std::vector<int> &arg_sizes) override;
  bool direct_dispatch() const override;
};

class JITSessionCUDA : public JITSession {
 public:
  llvm::DataLayout data_layout;

  JITSessionCUDA(QuadrantsLLVMContext *tlctx,
                 const CompileConfig &config,
                 llvm::DataLayout data_layout,
                 ProgramImpl *program_impl);
  JITModule *add_module(std::unique_ptr<llvm::Module> M, int max_reg, bool cache = false,
                        const std::string &kernel_key = "") override;
  llvm::DataLayout get_data_layout() override;

 private:
  class Finalizer : public ProgramImpl::NeedsFinalizing {
   public:
    explicit Finalizer(PtxCache *ptx_cache) : ptx_cache_(ptx_cache) {
    }
    void finalize() override {
      ptx_cache_->dump();
    }
    ~Finalizer() override = default;

   private:
    PtxCache *ptx_cache_;
  };

  std::string compile_module_to_ptx(std::unique_ptr<llvm::Module> &module,
                                    std::string *cache_key_out = nullptr);
  // W43B P0-1 (cubin fast path): given the PTX-cache key and the PTX text,
  // return the final SASS image for `cuModuleLoadDataEx`, bypassing the
  // in-driver JIT (ptxas). Order: (1) disk cubin cache hit; (2) invoke a
  // bundled ptxas (QD_PTXAS / well-known locations) to precompile and cache,
  // dispatched through the W44 R5 subprocess pool (QD_PTXAS_JOBS, see
  // ptxas_pool.h — =1 keeps the legacy inline serial call);
  // (3) empty string => caller falls back to the legacy PTX driver-JIT path.
  // Cache key = PTX cache key (sm + fast_math + fp_contract + IR text) plus
  // the register-cap axis, since a CU_JIT_MAX_REGISTERS equivalent
  // (--maxrregcount) changes SASS.
  std::string load_or_build_cubin(const std::string &ptx_cache_key,
                                  const std::string &ptx,
                                  int max_reg);
  std::unique_ptr<PtxCache> ptx_cache_;
  ProgramImpl *program_impl_;
  std::unique_ptr<Finalizer> finalizer_;
  const CompileConfig &config_;
  std::string cubin_cache_dir_;
};

// W43B P0-1b: direct-cubin registration helpers — the manager (metadata-only
// load) and the CUDA launcher (module-less registration) both key the cubin
// alias by the ARTIFACT's offline-cache key.
std::string cubin_path_for_kernel(const std::string &offline_cache_path, int compute_capability,
                                  const std::string &kernel_key);
bool cubin_file_exists(const std::string &path);
std::string cubin_file_read(const std::string &path);

// Append a per-process nonce comment to `ptx` when `compile_config.offline_cache` is disabled, so the NVIDIA driver
// compute cache (~/.nv/ComputeCache) - keyed by PTX content hash - cannot serve stale SASS across runs. The nonce is
// constant within a single process, which preserves intra-run cache hits between kernels with identical PTX while
// busting cross-run hits. PTX comments do not affect SASS codegen. No-op when offline_cache is true.
void append_compute_cache_bypass_nonce_if_disabled(std::string &ptx, const CompileConfig &compile_config);

#endif

std::unique_ptr<JITSession> create_llvm_jit_session_cuda(QuadrantsLLVMContext *tlctx,
                                                         const CompileConfig &config,
                                                         Arch arch,
                                                         ProgramImpl *program_impl);

}  // namespace quadrants::lang
