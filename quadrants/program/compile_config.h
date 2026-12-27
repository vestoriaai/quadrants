#pragma once

#include "quadrants/common/commit_hash.h"
#include "quadrants/rhi/arch.h"
#include "quadrants/util/lang_util.h"

namespace quadrants::lang {

enum class CPUWorkScheduling { PER_WORKER, FIXED_SIZE };

struct CompileConfig {
  Arch arch;
  bool debug;
  bool cfg_optimization;
  // A24 Phase 1: skip the cfg pass for kernels whose IR statement count exceeds
  // this threshold (its data structures scale superlinearly on huge kernels).
  // 0 disables the skip. Default 50000 (A54 recalibration): the 150000 of
  // Phase 1 let a 143k-statement scalarized SPIR-V kernel (ccd_hfield) through,
  // where the pass held 9 GB; typical kernels are a few thousand statements.
  std::size_t cfg_auto_skip_threshold;
  // A54: same guard for the whole advanced-optimization simplify loop. Its
  // passes (constant fold / die / alg_simp / LICM / simplify / CSE) iterated to
  // a fixpoint also scale superlinearly; on a 150k+-statement scalarized SPIR-V
  // kernel they held several GB for minutes. Above the threshold the light
  // path runs instead (semantics identical, less optimized). 0 disables.
  std::size_t advanced_optimization_auto_skip_threshold;
  bool check_out_of_bound;
  bool validate_autodiff;
  int simd_width;
  int opt_level;
  int external_optimization_level;
  int max_vector_width;
  bool raise_on_templated_floats{false};
  bool print_preprocessed_ir;
  bool print_ir;
  bool print_accessor_ir;
  bool print_ir_dbg_info{false};
  bool serial_schedule;
  bool move_loop_invariant_outside_if;
  // Load-bearing optimization on contact-heavy solves (e.g. duck_in_box). The pass caches a loop-invariant global
  // load into a local, which is only sound when a global's read and write pointers are the same statement. Under
  // per-task CSE that unification is restored by merge_global_ptrs (pre-offload, fields) and cse_offloaded_tasks
  // (post-offload, ndarrays) -- see compile_to_offloads.cpp -- so this pass itself is unchanged from upstream.
  bool cache_loop_invariant_global_vars{true};
  bool demote_dense_struct_fors;
  bool advanced_optimization;
  bool constant_folding;
  bool kernel_profiler;
  bool timeline{false};
  bool fast_math;
  bool flatten_if;
  bool make_thread_local;
  bool make_block_local;
  bool detect_read_only;
  bool real_matrix_scalarize;
  bool force_scalarize_matrix;
  bool half2_vectorization;
  CPUWorkScheduling cpu_work_scheduling;
  DataType default_fp;
  DataType default_ip;
  DataType default_up;
  int cpu_fixed_block_dim;
  int default_gpu_block_dim;
  bool ad_stack_experimental_enabled{false};
  int ad_stack_size{0};  // 0 = adaptive
  // Conservative-heap threshold (in bytes) below which a kernel keeps the eager `linear_thread_idx * stride` adstack
  // heap addressing instead of paying the per-launch reducer dispatch + per-task DtoH the `bound_expr`-driven sparse
  // heap sizing costs. Above the threshold the static analyser captures the gating predicate and routes the task
  // through the lazy LCA-block atomic-rmw row claim, sizing the float adstack heap from the runtime-counted gate-
  // passing-thread count rather than `dispatched_threads * stride * sizeof(float)`. Default 100 MiB; set to 0 to
  // always capture (force the sparse path - useful for tests that pin the reducer-backed sizing) or to a very large
  // value to always disable it.
  std::size_t ad_stack_sparse_threshold_bytes{100u * 1024u * 1024u};

  // C2 (mujocoqd/spirv-vectorize): SIMD-within-thread vectorization of serial
  // innermost loops on the SPIR-V backends. When on, an innermost runtime
  // `range` loop whose memory accesses are provably stride-1 on ndarray args
  // is rewritten at SPIR-V emission into [scalar align-up prologue] +
  // [float4 vector main loop] + [scalar remainder]; loop-carried reductions
  // keep a sequential scalar accumulator so results stay bitwise identical to
  // the scalar path. Metal/Vulkan only; physical-storage-buffer devices only.
  bool spirv_vectorize{false};

  // mujocoqd/reassociate-flag: opt-in FP reassociation of the loop-carried
  // scalar reduction accumulators inside the C2 vector main loop. When on,
  // qualifying reductions (add/mul on either side, or sub with the
  // accumulator on the LHS) become k=4 partial sums (stride-4) with a tree
  // merge at loop exit, and the order-barrier inner lane loop is dropped for
  // them: results are NO longer bitwise identical to the scalar path
  // (probe-measured payoff 1.5-2.8x on under-occupied long-chain solver
  // shapes; worst rel-err vs an f64 reference ~1e-6, inside the 1e-5 physics
  // gate). Implies spirv_vectorize: the mechanism only exists inside the C2
  // vector path, so a bare reassociate=true silently enabling nothing would
  // be a footgun. Metal/Vulkan only.
  bool reassociate{false};

  int saturating_grid_dim;
  int max_block_dim;
  int cpu_max_num_threads;
  int cpu_per_worker_min_block_dim;
  int random_seed;

  // Debugging options:
  bool print_struct_llvm_ir;
  bool print_kernel_llvm_ir;
  bool print_kernel_llvm_ir_optimized;
  bool print_kernel_asm;
  bool print_kernel_amdgcn;
  std::string debug_dump_path{"/tmp/ir/"};

  // CUDA/AMDGPU backend options:
  float64 device_memory_GB;
  float64 device_memory_fraction;

  bool quant_opt_store_fusion{true};
  bool quant_opt_atomic_demotion{true};

  // Mesh related.
  // MeshQuadrants options
  bool make_mesh_block_local{true};
  bool optimize_mesh_reordered_mapping{true};
  bool mesh_localize_to_end_mapping{true};
  bool mesh_localize_from_end_mapping{false};
  bool mesh_localize_all_attr_mappings{false};
  bool demote_no_access_mesh_fors{true};
  bool experimental_auto_mesh_local{false};
  int auto_mesh_local_default_occupacy{4};

  // Offline cache options
  bool offline_cache{false};
  // 跨 wheel 构建隔离(2026-12-27, metal AD 反放游走错值归因): 版本门禁 Version=
  // uint16[3]{0,1,0} 对全部 dev 构建相同, 而 cache key 未含二进制内容
  // (cpu_head_state spec 记录在案)——两枚不同 wheel(如 dev102/dev114)共享同一
  // qdcache 时, 旧构建编译的 .qdc 以同键服务新进程, ABI 失配呈游走式非确定错值
  // (本机混装期实测 6-file 门禁批次 ~20% 挂, 失败用例逐轮漂移)。目录按
  // QD_COMMIT_HASH(逐构建由 CMake 配置生成)命名空间化, 跨构建结构性隔离;
  // 旧共享目录 qdcache 不再读写(留盘不删), 同 commit 的多次构建仍共享缓存。
  std::string offline_cache_file_path{get_repo_dir() + "qdcache-g" +
                                      std::string(QD_COMMIT_HASH).substr(0, 12)};
  std::string offline_cache_cleaning_policy{"lru"};        // "never"|"version"|"lru"|"fifo"
  int offline_cache_max_size_of_files{100 * 1024 * 1024};  // bytes, default: 100MB
  double offline_cache_cleaning_factor{0.25};              // [0.f, 1.f]

  int num_compile_threads{4};

  size_t cuda_stack_limit{0};

  // Metal backend: if non-zero, use this as an externally-owned MTLCommandQueue* instead of creating a new one.
  // The queue is borrowed (not retained) — the caller must keep it alive for the lifetime of the Quadrants runtime.
  uint64_t external_metal_command_queue{0};

  // When true, the external_metal_command_queue is PyTorch MPS's queue, so Quadrants can skip explicit cross-framework
  // synchronisation at interop points (to_torch / from_torch).
  bool external_metal_command_queue_is_torch_queue{false};

  CompileConfig();

  void fit();
};

extern QD_DLL_EXPORT CompileConfig default_compile_config;

}  // namespace quadrants::lang
