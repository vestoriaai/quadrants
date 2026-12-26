#include "compile_config.h"

#include <thread>
#include <cstdlib>
#include "quadrants/common/logging.h"
#include "quadrants/rhi/arch.h"
#include "quadrants/util/offline_cache.h"

namespace quadrants::lang {

CompileConfig::CompileConfig() {
  arch = host_arch();
  simd_width = default_simd_width(arch);
  opt_level = 1;
  external_optimization_level = 3;
  print_ir = false;
  print_preprocessed_ir = false;
  print_accessor_ir = false;
  demote_dense_struct_fors = true;
  advanced_optimization = true;
  constant_folding = true;
  max_vector_width = 8;
  debug = false;
  cfg_optimization = true;
  cfg_auto_skip_threshold = 50000;
  advanced_optimization_auto_skip_threshold = 150000;
  // W43B P1-1: env knob for the advanced-optimization (simplify/CSE/
  // extract_constant fixpoint) auto-skip threshold. DEFAULT UNCHANGED (150000)
  // — the knob exists so the cold-compile vs steady-state perf trade can be
  // measured without a rebuild; any default flip is a user-visible decision
  // pending the A/B data. The threshold participates in the offline-cache key
  // (offline_cache_util.cpp), so different knob values never cross-contaminate
  // cached artifacts.
  if (const char *v = std::getenv("QD_ADV_OPT_AUTO_SKIP_THRESHOLD")) {
    const long n = std::atol(v);
    if (n >= 0) {
      advanced_optimization_auto_skip_threshold = (std::size_t)n;
    }
  }
  check_out_of_bound = false;
  serial_schedule = false;
  move_loop_invariant_outside_if = false;
  default_fp = PrimitiveType::f32;
  default_ip = PrimitiveType::i32;
  default_up = PrimitiveType::u32;
  kernel_profiler = false;
  cpu_fixed_block_dim = 32;
  default_gpu_block_dim = 128;
  fast_math = true;
  flatten_if = false;
  make_thread_local = true;
  make_block_local = true;
  detect_read_only = true;
  real_matrix_scalarize = true;
  // CPU-10 (mujoqo §12.18): QD_REAL_MATRIX_SCALARIZE=0 opts out — tensor
  // values then emit LLVM VectorType (the value-level vector IR lever);
  // correctness is defined by the battery+parity gates.
  if (const char *rms = std::getenv("QD_REAL_MATRIX_SCALARIZE"))
    real_matrix_scalarize = (strcmp(rms, "0") != 0);
  force_scalarize_matrix = false;
  half2_vectorization = false;
  cpu_work_scheduling = CPUWorkScheduling::PER_WORKER;

  saturating_grid_dim = 0;
  max_block_dim = 0;
  cpu_max_num_threads = std::thread::hardware_concurrency();
  cpu_per_worker_min_block_dim = 512;
  random_seed = 0;

  // LLVM backend options:
  print_struct_llvm_ir = false;
  print_kernel_llvm_ir = false;
  print_kernel_asm = false;
  print_kernel_amdgcn = false;
  print_kernel_llvm_ir_optimized = false;

  // CUDA/AMDGPU backend options:
  device_memory_GB = 1;  // by default, preallocate 1 GB GPU memory
  device_memory_fraction = 0.0;
}

void CompileConfig::fit() {
  QD_ERROR_IF(cpu_fixed_block_dim < 1, "cpu_fixed_block_dim must be >= 1, but got {}.", cpu_fixed_block_dim);
  QD_ERROR_IF(cpu_per_worker_min_block_dim < 1, "cpu_per_worker_min_block_dim must be >= 1, but got {}.",
              cpu_per_worker_min_block_dim);
  if (debug) {
    // TODO: allow users to run in debug mode without out-of-bound checks
    check_out_of_bound = true;
  }
  if (arch_uses_spirv(arch)) {
    demote_dense_struct_fors = true;
  }
}

}  // namespace quadrants::lang
