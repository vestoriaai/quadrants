#pragma once

#include "quadrants/util/lang_util.h"
#include "quadrants/ir/snode.h"
#include "quadrants/ir/ir.h"
#include "quadrants/rhi/arch.h"
#include "quadrants/program/callable.h"
#include "quadrants/program/ndarray.h"
#include "quadrants/program/launch_context_builder.h"

#include <optional>

namespace quadrants::lang {

class Program;

// M120: per-kernel compile options (`qd.kernel(fast_math=..., block_dim=...,
// min_blocks=..., maxnreg=...)`). All fields nullopt = inherit the Program-level
// CompileConfig: codegen and cache behavior are identical to before this struct
// existed, and nothing is serialized into offline-cache keys unless at least one
// option is set (default-path cache keys stay byte-identical).
struct KernelCompileOptions {
  // ① Per-kernel fast-math override (CUDA backend). nullopt = inherit
  // CompileConfig::fast_math. Consumed at codegen (intrinsic selection
  // __nv_fast_* vs __nv_*) and at PTX emission (LLVM TargetOptions FMA fusion /
  // NoInfs/NoNaNs/NoSignedZeros; carried on the module as the `qd.fast_math`
  // module flag and folded into the PTX cache key).
  std::optional<bool> fast_math;
  // ② Kernel-level default launch bounds: applies to top-level range_fors that
  // have no explicit qd.loop_config(block_dim=) (consumed at the offload
  // default-fill sites). Emitted as .maxntid (as before) plus .minnctapersm.
  std::optional<int> block_dim;
  // `__launch_bounds__` second parameter (.minnctapersm); engine default when
  // unset stays 2 (the previous hard-coded value).
  std::optional<int> min_blocks;
  // Per-kernel register cap: nvvm.annotations "maxnreg" plus
  // CU_JIT_MAX_REGISTERS at module load (the module is already per-kernel).
  std::optional<int> maxnreg;
  // ⑤ Per-kernel FP contraction override (CUDA backend, qdfp line). nullopt =
  // inherit the historical behavior (Fast fusion under fast_math, which lets
  // the NVPTX DAGCombiner contract mul+add into fma at its own discretion -
  // the contraction form is then context-dependent: the same expression over
  // global loads vs SharedArray loads fuses differently and drifts ulps,
  // probe _probe/qdfp_contract_repro.py). false = FPOpFusion::Strict at PTX
  // emission (no backend contraction; IR builder flags are untouched, so
  // reassoc/nsz/intrinsic selection keep following fast_math) - the text-order
  // two-rounding form, deterministic across read-path contexts. Carried on the
  // module as the `qd.fp_contract` module flag and folded into the PTX cache
  // key. CPU (qdfp-cpu, Q8): honored — false suppresses the builder
  // AllowContract flag (QD_CPU_FMA_CONTRACT §12.54/§12.56 default ON) and pins
  // AllowFPOpFusion::Strict at the CPU TargetMachine; true forces contraction
  // regardless of the env. Explicit per-kernel override wins over the env;
  // unset keeps default codegen byte-identical. metal/amdgpu: accepted and
  // ignored.
  std::optional<bool> fp_contract;

  bool any_set() const {
    return fast_math.has_value() || block_dim.has_value() || min_blocks.has_value() || maxnreg.has_value() ||
        fp_contract.has_value();
  }
};

class QD_DLL_EXPORT Kernel : public Callable {
 public:
  std::vector<SNode *> no_activate;

  bool is_accessor{false};

  // M120 per-kernel compile options (see struct comment). Set from Python right
  // after kernel materialization, before first compile; never mutated later.
  KernelCompileOptions compile_options{};

  Kernel(Program &program,
         const std::function<void()> &func,
         const std::string &name = "",
         AutodiffMode autodiff_mode = AutodiffMode::kNone);

  Kernel(Program &program,
         const std::function<void(Kernel *)> &func,
         const std::string &name = "",
         AutodiffMode autodiff_mode = AutodiffMode::kNone);

  Kernel(Program &program,
         std::unique_ptr<IRNode> &&ir,
         const std::string &name = "",
         AutodiffMode autodiff_mode = AutodiffMode::kNone);

  bool ir_is_ast() const {
    return ir_is_ast_;
  }

  std::string to_string() const;

  LaunchContextBuilder make_launch_context();

  template <typename T>
  T fetch_ret(DataType dt, int i);

  [[nodiscard]] std::string get_name() const override;

  void set_kernel_key_for_cache(const std::string &kernel_key) const {
    kernel_key_ = kernel_key;
  }

  const std::string &get_cached_kernel_key() const {
    return kernel_key_;
  }

 private:
  void init(Program &program,
            const std::function<void()> &func,
            const std::string &name = "",
            AutodiffMode autodiff_mode = AutodiffMode::kNone);

  // True if |ir| is a frontend AST. False if it's already offloaded to CHI IR.
  bool ir_is_ast_{false};
  mutable std::string kernel_key_;
};

}  // namespace quadrants::lang
