#include "quadrants/codegen/codegen.h"
#include "quadrants/ir/analysis.h"
#include "quadrants/ir/transforms.h"

#include "quadrants/codegen/llvm/kernel_compiler.h"
#include <cstdio>
#include "quadrants/codegen/llvm/compiled_kernel_data.h"

namespace quadrants::lang {
namespace LLVM {

KernelCompiler::KernelCompiler(Config config) : config_(std::move(config)) {
}

namespace {
// M120: per-kernel fast-math override (`qd.kernel(fast_math=...)`). Returns a
// copy of the Program config with the kernel's effective flag applied, so every
// downstream consumer (IR passes alg_simp / binary_op_simplify via
// full_simplify, offload, LLVM codegen) sees the per-kernel value without
// mutating the shared Program-level config. Only fast_math is overridable here:
// the launch-bounds options (block_dim / min_blocks / maxnreg) are consumed at
// offload / codegen time directly from Kernel::compile_options.
CompileConfig make_effective_config(const CompileConfig &compile_config, const Kernel &kernel_def) {
  CompileConfig effective = compile_config;
  if (kernel_def.compile_options.fast_math.has_value()) {
    effective.fast_math = *kernel_def.compile_options.fast_math;
  }
  return effective;
}
}  // namespace

KernelCompiler::IRNodePtr KernelCompiler::compile(const CompileConfig &compile_config, const Kernel &kernel_def) const {
  const CompileConfig &effective_config = make_effective_config(compile_config, kernel_def);
  auto ir = irpass::analysis::clone(kernel_def.ir.get());
  if (const char *fr_dbg = std::getenv("QD_FR_DEBUG")) {
    if (std::string(fr_dbg) == "1") {
      std::printf("[FRDBG] compile_to_offloads tree root=%p kernel=%s\n", (void *)ir.get(),
                  kernel_def.get_name().c_str());
    }
  }
  bool verbose = effective_config.print_ir;
  if (kernel_def.is_accessor && !effective_config.print_accessor_ir) {
    verbose = false;
  }
  bool use_ad_stack = effective_config.ad_stack_experimental_enabled;
  irpass::compile_to_offloads(ir.get(), effective_config, &kernel_def,
                              /*verbose=*/verbose,
                              /*autodiff_mode=*/kernel_def.autodiff_mode,
                              /*ad_use_stack=*/use_ad_stack,
                              /*start_from_ast=*/kernel_def.ir_is_ast());
  return ir;
}

KernelCompiler::CKDPtr KernelCompiler::compile(const CompileConfig &compile_config,
                                               const DeviceCapabilityConfig &device_caps,
                                               const Kernel &kernel_def,
                                               IRNode &chi_ir) const {
  LLVM::CompiledKernelData::InternalData data;
  const CompileConfig &effective_config = make_effective_config(compile_config, kernel_def);
  auto codegen = KernelCodeGen::create(effective_config, &kernel_def, &chi_ir, *config_.tlctx);
  data.compiled_data = codegen->compile_kernel_to_module();
  data.args.reserve(kernel_def.nested_parameters.size());
  for (const auto &p : kernel_def.nested_parameters)
    data.args.push_back(p);
  data.rets = kernel_def.rets;
  data.args_type = kernel_def.args_type;
  data.args_size = kernel_def.args_size;
  data.ret_type = kernel_def.ret_type;
  data.ret_size = kernel_def.ret_size;
  return std::make_unique<LLVM::CompiledKernelData>(compile_config.arch, data);
}

}  // namespace LLVM
}  // namespace quadrants::lang
