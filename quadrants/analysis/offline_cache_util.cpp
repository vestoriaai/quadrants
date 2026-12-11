#include "offline_cache_util.h"

#include "quadrants/common/core.h"
#include "quadrants/common/serialization.h"
#include "quadrants/ir/snode.h"
#include "quadrants/ir/transforms.h"
#include "quadrants/program/compile_config.h"
#include "quadrants/program/kernel.h"
#include "quadrants/rhi/device_capability.h"

#include "picosha2.h"

#include <dlfcn.h>
#include <fstream>

#include <vector>

namespace quadrants::lang {

static std::vector<std::uint8_t> get_offline_cache_key_of_parameter_list(
    const std::vector<CallableBase::Parameter> &parameter_list) {
  BinaryOutputSerializer serializer;
  serializer.initialize();
  serializer(parameter_list);
  serializer.finalize();
  return serializer.data;
}

static std::vector<std::uint8_t> get_offline_cache_key_of_rets(const std::vector<CallableBase::Ret> &ret_list) {
  BinaryOutputSerializer serializer;
  serializer.initialize();
  serializer(ret_list);
  serializer.finalize();
  return serializer.data;
}

// A28: fingerprint the loaded quadrants shared object into the offline cache
// key. Cached artifacts are compiled by THIS binary; a different wheel (new
// codegen, different flags, different build type) must not reuse them even
// when the Python sources and config are identical. Hashed once per process.
static std::string get_loaded_lib_fingerprint() {
  static const std::string fingerprint = [] {
    Dl_info info{};
    if (dladdr(reinterpret_cast<void *>(&get_loaded_lib_fingerprint), &info) == 0 ||
        info.dli_fname == nullptr) {
      return std::string("unavailable");
    }
    std::ifstream lib_file(info.dli_fname, std::ios::binary);
    if (!lib_file) {
      return std::string("unavailable");
    }
    std::string content((std::istreambuf_iterator<char>(lib_file)),
                        std::istreambuf_iterator<char>());
    return picosha2::hash256_hex_string(content);
  }();
  return fingerprint;
}

// Codegen-relevant QD_* environment variables, hashed into the offline cache
// key. These envs gate IR passes (scalarize exemptions, vector adstack slots,
// adjoint-SSA collapse, dead-push elimination) that change the compiled kernel
// for an otherwise identical config, and they are NOT part of CompileConfig.
// Without them in the key, a cache dir shared across A/B arms silently reuses
// binaries compiled under a different env combination - the documented
// "env not in cache key" false-positive class (house history: invalidated
// verification results twice, and the §84 real-patient NaN handoff traced to
// the same mechanism). Curated list on purpose: hashing the whole environment
// would defeat the cache with unrelated vars (shell noise, tmp paths).
// Runtime-only knobs (QD_DEBUG_ADSTACK diagnostics, QD_ADSTACK_HEAP_BUDGET_MB
// dispatch footprint, QD_DUMP_IR) are deliberately excluded - they never
// change the compiled binary.
//
// Read per call, NOT cached in a static: most gating sites in the transforms
// read these envs per compile (transforms/scalarize.cpp QD_VECTOR_ADSTACK /
// QD_ADJOINT_SSA / QD_VEC_EXEMPT_CMP / QD_VEC_EXEMPT_KEEP_STORE,
// eliminate_recomputable_pushes.cpp QD_ELIM_MULTIPUSH_DEADPUSH), and the
// python L1 config_hasher mirror reads them per call too. A static-once
// snapshot (as introduced in 182f17313) diverges from both whenever an env
// flips mid-process: the artifact compiled under the *new* value gets stored
// under the *stale* fingerprint, so a later process that boots with the
// original env silently loads that wrong binary - the exact cross-env reuse
// class this fingerprint exists to prevent. Only called per kernel
// cache-key computation, so the getenv cost is negligible.
static std::string get_codegen_env_fingerprint() {
  static const std::vector<std::string> codegen_envs = {
      "QD_SCALARIZE_VEC_EXEMPT", "QD_VECTOR_ADSTACK",    "QD_ADJOINT_SSA",
      "QD_VEC_EXEMPT_MAXW",      "QD_VEC_EXEMPT_CMP",    "QD_VEC_EXEMPT_KEEP_STORE",
      "QD_ELIM_MULTIPUSH_DEADPUSH",
      // perf/vec-selective (P2a): flips the whole family above per kernel
      // class, so it changes the compiled binary for an identical config.
      "QD_VEC_SELECTIVE",
      // perf/adstack-meta-lift: moves the per-alloca AdStackMetadata loads to
      // the task entry block in SPIR-V codegen, so it changes the compiled
      // binary for an identical config.
      "QD_ADSTACK_META_LIFT",
      // perf/seg-grid-const: scalar-int-arg range ends skip the global-tmp
      // device roundtrip (prep serial task + volatile read-back).
      "QD_SEG_GRID_CONST",
      // const-LHS logical fold split off after the flaky CPU-side OOB store
      // incident; controls the fold independently of the demote.
      "QD_LOGIC_FOLD",
      // §一百二十二 adfix: saturating adstack push bound check on the release
      // inline push (LLVM) and the SPIR-V push/pop. Changes the compiled
      // kernel on both backends; =0 restores the unguarded instruction
      // sequence.
      "QD_ADSTACK_GUARD",
      // P2b LSE-2/LSE-3 (§一百二十八): IR-layer adstack transforms at the tail
      // of offload_to_executable (push->load-top SSA relay; per-lane stack quad
      // fusion into Tensor[4] slots). Both change the compiled kernel.
      "QD_ADSTACK_LSE2",
      "QD_ADSTACK_LSE3",
      // M1 tensor-native form gate (素材-tensor-native-迁移评估 §4.1): per-kernel
      // reverse-compile form channel (stackless make_adjoint + residual plan +
      // scalarize exempt arm). A different whitelist value is a different
      // binary for the same config, so the raw env must reach the key.
      "QD_TN_NATIVE",
      // [row-map] (§一百六十二⑤①) int atomic claim-counter reset in make_adjoint;
      // =0 rollback arm compiles a different reverse kernel, so the raw env
      // must reach the key (§一百五十七 unfingerprinted-arm cache-alias lesson).
      "QD_ROWMAP",
  };
  BinaryOutputSerializer serializer;
  serializer.initialize();
  for (const auto &name : codegen_envs) {
    const char *val = std::getenv(name.c_str());
    serializer(name);
    serializer(val == nullptr ? std::string("<unset>") : std::string(val));
  }
  serializer.finalize();
  return picosha2::hash256_hex_string(serializer.data);
}

static std::vector<std::uint8_t> get_offline_cache_key_of_compile_config(const CompileConfig &config) {
  BinaryOutputSerializer serializer;
  serializer.initialize();
  serializer(get_loaded_lib_fingerprint());
  serializer(get_codegen_env_fingerprint());
  serializer(config.arch);
  serializer(config.debug);
  serializer(config.cfg_optimization);
  serializer(config.cfg_auto_skip_threshold);
  serializer(config.advanced_optimization_auto_skip_threshold);
  serializer(config.check_out_of_bound);
  serializer(config.opt_level);
  serializer(config.external_optimization_level);
  serializer(config.move_loop_invariant_outside_if);
  serializer(config.demote_dense_struct_fors);
  serializer(config.advanced_optimization);
  serializer(config.constant_folding);
  serializer(config.kernel_profiler);
  serializer(config.fast_math);
  serializer(config.flatten_if);
  serializer(config.make_thread_local);
  serializer(config.make_block_local);
  serializer(config.detect_read_only);
  serializer(config.default_fp->to_string());
  serializer(config.default_ip.to_string());
  if (arch_is_cpu(config.arch)) {
    serializer(config.cpu_fixed_block_dim);
    serializer(config.cpu_work_scheduling);
    serializer(config.cpu_per_worker_min_block_dim);
    serializer(config.cpu_max_num_threads);
  } else if (arch_is_gpu(config.arch)) {
    serializer(config.default_gpu_block_dim);
    serializer(config.saturating_grid_dim);
    serializer(config.cpu_max_num_threads);
    // Mix the per-arch subgroup / warp / wave size into the cache key so cached kernels are invalidated whenever the
    // constant changes (e.g. flipping AMDGPU between wave32 and wave64). Today CUDA is fixed at 32 and AMDGPU is fixed
    // at 64 (see kAmdgpuWaveSize in rhi/arch.h); this serialization path future-proofs the cache against any later
    // toggle. SPIR-V (Vulkan / Metal) returns ``0`` here — the device-probed ``DeviceCapability::spirv_subgroup_size``
    // is part of ``DeviceCapabilityConfig::devcaps`` and gets mixed into the key via
    // ``get_offline_cache_key_of_device_caps`` below, so wave32 vs wave64 SPIR-V devices already get distinct cache
    // entries without needing to plumb the value through here.
    serializer(subgroup_size(config.arch));
  }
  serializer(config.ad_stack_experimental_enabled);
  serializer(config.ad_stack_size);
  serializer(config.ad_stack_sparse_threshold_bytes);
  serializer(config.spirv_vectorize);
  serializer(config.reassociate);
  serializer(config.random_seed);
  serializer(config.make_mesh_block_local);
  serializer(config.optimize_mesh_reordered_mapping);
  serializer(config.mesh_localize_to_end_mapping);
  serializer(config.mesh_localize_from_end_mapping);
  serializer(config.mesh_localize_all_attr_mappings);
  serializer(config.demote_no_access_mesh_fors);
  serializer(config.experimental_auto_mesh_local);
  serializer(config.auto_mesh_local_default_occupacy);
  serializer(config.real_matrix_scalarize);
  serializer(config.force_scalarize_matrix);
  serializer(config.half2_vectorization);
  serializer.finalize();

  return serializer.data;
}

static std::vector<std::uint8_t> get_offline_cache_key_of_device_caps(const DeviceCapabilityConfig &caps) {
  BinaryOutputSerializer serializer;
  serializer.initialize();
  serializer(caps.devcaps);
  serializer.finalize();
  return serializer.data;
}

static void get_offline_cache_key_of_snode_impl(const SNode *snode,
                                                BinaryOutputSerializer &serializer,
                                                std::unordered_set<int> &visited) {
  if (auto iter = visited.find(snode->id); iter != visited.end()) {
    serializer(snode->id);  // Use snode->id as placeholder to identify a snode
    return;
  }

  visited.insert(snode->id);
  for (auto &c : snode->ch) {
    get_offline_cache_key_of_snode_impl(c.get(), serializer, visited);
  }
  for (int i = 0; i < quadrants_max_num_indices; ++i) {
    auto &extractor = snode->extractors[i];
    serializer(extractor.num_elements_from_root);
    serializer(extractor.shape);
    serializer(extractor.acc_shape);
    serializer(extractor.active);
  }
  serializer(snode->index_offsets);
  serializer(snode->num_active_indices);
  serializer(snode->physical_index_position);
  serializer(snode->id);
  serializer(snode->depth);
  serializer(snode->name);
  serializer(snode->num_cells_per_container);
  serializer(snode->chunk_size);
  serializer(snode->cell_size_bytes);
  serializer(snode->offset_bytes_in_parent_cell);
  serializer(snode->dt->to_string());
  serializer(snode->has_ambient);
  if (!snode->ambient_val.dt->is_primitive(PrimitiveTypeID::unknown)) {
    serializer(snode->ambient_val.stringify());
  }
  if (snode->grad_info && !snode->grad_info->is_primal()) {
    if (auto *adjoint_snode = snode->grad_info->adjoint_snode()) {
      get_offline_cache_key_of_snode_impl(adjoint_snode, serializer, visited);
    }
    if (auto *dual_snode = snode->grad_info->dual_snode()) {
      get_offline_cache_key_of_snode_impl(dual_snode, serializer, visited);
    }
  }
  if (snode->physical_type) {
    serializer(snode->physical_type->to_string());
  }
  serializer(snode->id_in_bit_struct);
  serializer(snode->is_bit_level);
  serializer(snode->is_path_all_dense);
  serializer(snode->node_type_name);
  serializer(snode->type);
  serializer(snode->_morton);
  serializer(snode->get_snode_tree_id());
}

std::string get_hashed_offline_cache_key_of_snode(const SNode *snode) {
  QD_ASSERT(snode);

  BinaryOutputSerializer serializer;
  serializer.initialize();
  {
    std::unordered_set<int> visited;
    get_offline_cache_key_of_snode_impl(snode, serializer, visited);
  }
  serializer.finalize();

  picosha2::hash256_one_by_one hasher;
  hasher.process(serializer.data.begin(), serializer.data.end());
  hasher.finish();

  return picosha2::get_hash_hex_string(hasher);
}

std::string get_hashed_offline_cache_key(const CompileConfig &config,
                                         const DeviceCapabilityConfig &caps,
                                         Kernel *kernel) {
  std::vector<std::uint8_t> kernel_params_string, kernel_rets_string;
  std::string kernel_body_string;
  if (kernel) {  // param_list, rets, body
    kernel_params_string = get_offline_cache_key_of_parameter_list(kernel->parameter_list);
    kernel_rets_string = get_offline_cache_key_of_rets(kernel->rets);
    std::ostringstream oss;
    gen_offline_cache_key(kernel->ir.get(), &oss);
    kernel_body_string = oss.str();
  }

  auto compile_config_key = get_offline_cache_key_of_compile_config(config);
  auto device_caps_key = get_offline_cache_key_of_device_caps(caps);
  std::string autodiff_mode = std::to_string(static_cast<std::size_t>(kernel->autodiff_mode));
  // M120: per-kernel compile options (`qd.kernel(fast_math=, block_dim=,
  // min_blocks=, maxnreg=)`). Appended ONLY when at least one option is set so
  // default-path keys stay byte-identical with pre-M120 cache entries (the
  // cache is shared across venvs); a set option changes codegen, so A/B
  // variants must not collide (cache cross-contamination guard).
  std::string kernel_options_key;
  if (kernel != nullptr && kernel->compile_options.any_set()) {
    const auto &opts = kernel->compile_options;
    std::ostringstream opts_oss;
    opts_oss << "kopts:";
    opts_oss << "fast_math=" << (opts.fast_math.has_value() ? (*opts.fast_math ? "1" : "0") : "-") << ";";
    opts_oss << "block_dim=" << opts.block_dim.value_or(-1) << ";";
    opts_oss << "min_blocks=" << opts.min_blocks.value_or(-1) << ";";
    opts_oss << "maxnreg=" << opts.maxnreg.value_or(-1) << ";";
    // qdfp: per-kernel FP contraction override (CUDA FPOpFusion::Strict on
    // false) - changes PTX without touching the pre-pipeline IR text, so it
    // must split the cache key (A/B cross-contamination guard, same as
    // fast_math above).
    opts_oss << "fp_contract="
             << (opts.fp_contract.has_value() ? (*opts.fp_contract ? "1" : "0") : "-");
    kernel_options_key = opts_oss.str();
  }
  // §161c: CUDA default-path codegen changed — arg desc loads now carry
  // alias.scope tags (arg-alias-scope extension, see codegen_llvm.cpp). The
  // artifacts differ from pre-§161c compiles of identical keys, so stamp the
  // key for CUDA to prevent warm caches from silently reusing tag-less
  // artifacts (perf-only staleness, but it would hide the fix). CPU keys stay
  // byte-identical (CPU-3 semantics unchanged).
  std::string cuda_codegen_stamp;
  if (kernel != nullptr && config.arch == Arch::cuda)
    cuda_codegen_stamp = "cuda-arg-alias-scope-161c";
  picosha2::hash256_one_by_one hasher;
  hasher.process(compile_config_key.begin(), compile_config_key.end());
  hasher.process(device_caps_key.begin(), device_caps_key.end());
  hasher.process(kernel_params_string.begin(), kernel_params_string.end());
  hasher.process(kernel_rets_string.begin(), kernel_rets_string.end());
  hasher.process(kernel_body_string.begin(), kernel_body_string.end());
  hasher.process(autodiff_mode.begin(), autodiff_mode.end());
  hasher.process(kernel_options_key.begin(), kernel_options_key.end());
  hasher.process(cuda_codegen_stamp.begin(), cuda_codegen_stamp.end());
  hasher.finish();

  auto res = picosha2::get_hash_hex_string(hasher);
  res.insert(res.begin(), 'T');  // The key must start with a letter
  return res;
}

std::string get_hashed_offline_cache_key_of_device_caps(const DeviceCapabilityConfig &caps) {
  auto device_caps_key = get_offline_cache_key_of_device_caps(caps);
  picosha2::hash256_one_by_one hasher;
  hasher.process(device_caps_key.begin(), device_caps_key.end());
  hasher.finish();
  auto res = picosha2::get_hash_hex_string(hasher);
  res.insert(res.begin(), 'T');  // The key must start with a letter
  return res;
}

}  // namespace quadrants::lang
