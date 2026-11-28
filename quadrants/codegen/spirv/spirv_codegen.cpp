#include "quadrants/codegen/spirv/spirv_codegen.h"

#include <string>
#include <string_view>
#include <vector>
#include <variant>
#include <filesystem>

#include "spirv/unified1/GLSL.std.450.h"
#include "quadrants/codegen/codegen_utils.h"
#include "quadrants/program/program.h"
#include "quadrants/program/kernel.h"
#include "quadrants/program/adstack_size_expr_eval.h"
#include "quadrants/ir/statements.h"
#include "quadrants/ir/ir.h"
#include "quadrants/util/line_appender.h"
#include "quadrants/util/vec_selective.h"
#include "quadrants/codegen/spirv/kernel_utils.h"
#include "quadrants/codegen/spirv/spirv_ir_builder.h"
#include "quadrants/codegen/spirv/detail/spirv_codegen.h"
#include "quadrants/codegen/spirv/spirv_shared_array_retyping.h"
#include "quadrants/ir/analysis.h"
#include "quadrants/ir/transforms.h"
#include "quadrants/ir/snode.h"
#include "quadrants/math/arithmetic.h"
#include "quadrants/codegen/ir_dump.h"

#include <spirv-tools/libspirv.hpp>
#include <spirv-tools/optimizer.hpp>

namespace quadrants::lang {
namespace spirv {

constexpr char kRootBufferName[] = "root_buffer";
constexpr char kGlobalTmpsBufferName[] = "global_tmps_buffer";
constexpr char kArgsBufferName[] = "args_buffer";
constexpr char kRetBufferName[] = "ret_buffer";
constexpr char kListgenBufferName[] = "listgen_buffer";
constexpr char kExtArrBufferName[] = "ext_arr_buffer";
constexpr char kAdStackOverflowBufferName[] = "adstack_overflow_buffer";
constexpr char kAdStackRowCounterBufferName[] = "adstack_row_counter_buffer";
constexpr char kAdStackBoundRowCapacityBufferName[] = "adstack_bound_row_capacity_buffer";
constexpr char kAdStackTaskRegistryIdBufferName[] = "adstack_task_registry_id_buffer";
constexpr char kAdStackHeapFloatBufferName[] = "adstack_heap_float_buffer";
constexpr char kAdStackHeapIntBufferName[] = "adstack_heap_int_buffer";
constexpr char kAdStackMetadataBufferName[] = "adstack_metadata_buffer";

constexpr int kMaxNumThreadsGridStrideLoop = 65536 * 2;

// perf/adstack-meta-lift: DEFAULT ON; QD_ADSTACK_META_LIFT=0 restores per-alloca-site
// `(offset, max_size)` metadata emission bit-for-bit. Read fresh per TaskCodegen construction
// (= per compiled task) so an env flip mid-process cannot leave later compiles on the stale arm;
// the env is folded into both cache-key fingerprints (offline_cache_util.cpp +
// config_hasher.py), so a shared cache dir never reuses a binary across arms.
bool env_adstack_meta_lift_enabled() {
  const char *env = std::getenv("QD_ADSTACK_META_LIFT");
  return !(env != nullptr && std::string(env) == "0");
}

using BufferType = TaskAttributes::BufferType;
using namespace detail;

// ---- perf/spirv-vector: vector VALUE emission for the scalarize vec-exempt class ----
// When QD_SCALARIZE_VEC_EXEMPT=1 (and the QD_VECTOR_ADSTACK / QD_ADJOINT_SSA siblings for the stack /
// cmp pieces), 1-D TensorType[3|4] x f32 statements survive `scalarize` un-split and reach SPIR-V
// codegen as whole-tensor values. These helpers map them onto SPIR-V OpTypeVector values
// (OpTypeFloat x N), mirroring what CPU LLVM codegen types as <3|4 x float>. The predicates mirror
// `is_exempt_vec_type` in transforms/scalarize.cpp and `is_vector_adstack_slot_dtype` in
// ir/statements.h (both env-gated upstream, arch-independent); no additional SPIR-V-side env gate is
// needed because demand here is driven purely by IR content that only exists when those envs are on.

// perf/metal-slotw: the >4-lane extension of the vec-exempt value class is gated on the SAME
// upstream lever that admits such tensors into whole-tensor form (QD_SCALARIZE_VEC_EXEMPT=1,
// optionally widened by QD_VEC_EXEMPT_MAXW). Without that env, width-[5..16] tensors can still
// reach SPIR-V codegen through non-exempt routes (observed: the plain-arith Tensor(6) forward on
// the metal arm, which the {3,4}-window code handled through its scalar/array paths); admitting
// them into the chunked VALUE class there would silently type statements whose consumers (per-lane
// MatrixPtr addressing) only exist in the exempt whole-tensor form. Gate restores byte-identical
// env-off behaviour; {3,4} stays demand-driven exactly as in perf/spirv-vector.
bool wide_vec_value_class_enabled() {
  static const bool enabled = [] {
    const char *env = std::getenv("QD_SCALARIZE_VEC_EXEMPT");
    return env != nullptr && std::string(env) == "1";
  }();
  // M1 tensor-native form (QD_TN_NATIVE): listed kernels' reverse compiles
  // keep exempt-class values whole, so the >4-lane SPIR-V chunked value class
  // must admit them with the global env unset (per-call bit, outside the
  // static-once lambda above). Widths stay bounded by scalarize's window -
  // QD_VEC_EXEMPT_MAXW, plus the M2 per-kernel tn lift (max(env, 6), see
  // exempt_window_max_width in transforms/scalarize.cpp) - nothing wider
  // than that reaches codegen.
  const bool armed = enabled || vecsel::tn_native_for_current_kernel();
  // perf/vec-selective (P2a): per-kernel suppression so a shuffle-class
  // reverse kernel compiles exactly as it would with the env unset.
  return armed && !vecsel::suppressed_for_current_kernel();
}

// True for the exempt vec class: 1-D Tensor[3..16] x f32. Widths 3 and 4 map
// to a single OpTypeVector value (perf/spirv-vector); widths 5..16
// (perf/metal-slotw, admitted upstream by QD_VEC_EXEMPT_MAXW>4) are carried
// as CHUNKED values (struct of <=4-lane vectors) because Vulkan forbids the
// Vector16 capability - spirv-val rejects any OpTypeVector wider than 4
// ("requires the Vector16 capability") and that capability is not allowed by
// any Vulkan environment (MoltenVK included).
int vec_value_tensor_width(const DataType &dt) {
  auto p = dt.ptr_removed();
  if (!p->is<TensorType>()) {
    return 0;
  }
  auto *tensor = p->cast<TensorType>();
  if (tensor->get_shape().size() != 1) {
    return 0;
  }
  const int n = tensor->get_num_elements();
  if (n < 3 || n > 16) {
    return 0;
  }
  if (n > 4 && !wide_vec_value_class_enabled()) {
    return 0;
  }
  if (tensor->get_element_type() != PrimitiveType::f32) {
    return 0;
  }
  return n;
}

bool is_vec_value_tensor(const DataType &dt) {
  return vec_value_tensor_width(dt) != 0;
}

// True for whole-tensor compare results: 1-D Tensor[3..16] x u1 (adjoint-scatter cmp exemption). These
// map to OpTypeVector<bool> for widths <=4 or a chunked struct of bool vectors for widths >4 - both
// legal as OpFOrd* comparison results and as OpSelect conds.
bool is_vec_bool_tensor(const DataType &dt) {
  auto p = dt.ptr_removed();
  if (!p->is<TensorType>()) {
    return false;
  }
  auto *tensor = p->cast<TensorType>();
  if (tensor->get_shape().size() != 1) {
    return false;
  }
  const int n = tensor->get_num_elements();
  if (n < 3 || n > 16) {
    return false;
  }
  if (n > 4 && !wide_vec_value_class_enabled()) {
    return false;
  }
  return tensor->get_element_type() == PrimitiveType::u1;
}

// perf/metal-slotw: chunk layout for a wide (>4-lane) exempt value. Every
// chunk is a legal Vulkan vector width (2..4) and the chunk count equals the
// heap-slot vec4-granule count ceil(n/4), so chunk i lives in heap granule i.
// Widths that are 1 mod 4 (5, 9, 13) borrow one lane from the previous chunk
// (last two chunks become 3+2) because 1-lane vectors are illegal in SPIR-V.
std::vector<uint32_t> wide_chunk_widths(uint32_t n) {
  QD_ASSERT(n >= 5 && n <= 16);
  std::vector<uint32_t> chunks;
  uint32_t remaining = n;
  while (remaining > 0) {
    uint32_t take = remaining > 4 ? 4 : remaining;
    if (remaining - take == 1) {
      take -= 1;  // leave 2 lanes for the final chunk instead of an illegal 1
    }
    chunks.push_back(take);
    remaining -= take;
  }
  return chunks;
}

// Extract chunk `i` of a wide (chunked-struct) value.
spirv::Value wide_chunk_extract(spirv::IRBuilder &ir, spirv::Value v, uint32_t chunk_width, uint32_t i) {
  spirv::SType chunk_type = ir.get_vector_type(ir.f32_type(), chunk_width);
  return ir.make_value(spv::OpCompositeExtract, chunk_type, v, i);
}

// Extract chunk `i` of a wide BOOL (chunked-struct) value.
spirv::Value wide_bool_chunk_extract(spirv::IRBuilder &ir, spirv::Value v, uint32_t chunk_width, uint32_t i) {
  spirv::SType chunk_type = ir.get_vector_type(ir.bool_type(), chunk_width);
  return ir.make_value(spv::OpCompositeExtract, chunk_type, v, i);
}

// Assemble a wide value from its chunk values.
spirv::Value wide_chunk_construct(spirv::IRBuilder &ir, const std::vector<spirv::Value> &chunks) {
  std::vector<spirv::SType> member_types;
  member_types.reserve(chunks.size());
  for (const auto &c : chunks) {
    member_types.push_back(c.stype);
  }
  return ir.composite_construct(ir.get_chunked_vector_struct_type(member_types), chunks);
}

// Resolve the SPIR-V SType for a statement value type. Primitives map exactly as
// `get_primitive_type` (including its loud error for anything unexpected); the two vec-window tensor
// classes map to OpTypeVector (widths <=4, `dt` carrying the component primitive so the scalar
// arithmetic helpers' is_real/is_integral dispatch keeps working component-wise) or, for widths >4,
// to a chunked struct of <=4-lane vectors (see `wide_chunk_widths`).
spirv::SType value_stype_for(spirv::IRBuilder &ir, const DataType &dt) {
  auto p = dt.ptr_removed();
  if (is_vec_value_tensor(p)) {
    const uint32_t n = uint32_t(p->cast<TensorType>()->get_num_elements());
    if (n <= 4) {
      return ir.get_vector_type(ir.f32_type(), n);
    }
    std::vector<spirv::SType> members;
    for (uint32_t w : wide_chunk_widths(n)) {
      members.push_back(ir.get_vector_type(ir.f32_type(), w));
    }
    return ir.get_chunked_vector_struct_type(members);
  }
  if (is_vec_bool_tensor(p)) {
    const uint32_t n = uint32_t(p->cast<TensorType>()->get_num_elements());
    if (n <= 4) {
      return ir.get_vector_type(ir.bool_type(), n);
    }
    std::vector<spirv::SType> members;
    for (uint32_t w : wide_chunk_widths(n)) {
      members.push_back(ir.get_vector_type(ir.bool_type(), w));
    }
    return ir.get_chunked_vector_struct_type(members);
  }
  return ir.get_primitive_type(dt);
}

// The padded heap-slot width in f32 elems for an adstack whose element type is a vec-window tensor.
// Widths 3|4 pad to one vec4 granule (perf/spirv-vector, unchanged); wider values occupy
// ceil(n/4) vec4 granules (perf/metal-slotw) - one granule per chunk of the chunked value
// representation. Mirrors the CPU side's `adstack_element_llvm_bytes` pow2 pad in spirit (MSL buffer
// members of float3 occupy 16B) but without the pow2 round-up: the heap view stays vec4-granular, so
// any multiple of 4 is directly addressable (n=10 costs 12 elems, not the CPU-side 16).
uint32_t vec_slot_padded_width(const DataType &elem_dt) {
  QD_ASSERT(is_vec_value_tensor(elem_dt));
  const uint32_t n = uint32_t(vec_value_tensor_width(elem_dt));
  return n <= 4 ? 4u : 4u * ((n + 3u) / 4u);
}

// F32-element width of one vec4 GRANULE of the float-heap vec4 view (perf/metal-slotw: a vector
// adstack heap slot now spans `vec_slot_padded_width / kVecSlotWidthF32Elems` granules - 1 for
// n<=4, ceil(n/4) for wider values). This is the width of the heap's vec4 VIEW type and of the
// per-granule pad/narrow below; the per-SLOT width is `vec_slot_padded_width`.
constexpr uint32_t kVecSlotWidthF32Elems = 4;

// Pad a vector value up to the padded slot width (missing lanes become undef via the 0xffffffff
// shuffle selector; the adjoint half is zero-initialised so the padded lane stays 0 there).
spirv::Value vec_pad_to_slot_width(spirv::IRBuilder &ir, spirv::Value v, uint32_t padded_width) {
  if (v.stype.vector_width == padded_width) {
    return v;
  }
  QD_ASSERT(v.stype.flag == TypeKind::kVector && v.stype.vector_width < padded_width);
  spirv::SType wide = ir.get_vector_type(ir.f32_type(), padded_width);
  std::vector<uint32_t> lanes;
  for (uint32_t i = 0; i < padded_width; i++) {
    lanes.push_back(i < v.stype.vector_width ? i : 0xffffffff);
  }
  return ir.vector_shuffle(wide, v, v, lanes);
}

// Narrow a padded slot-width vector back to the value width.
spirv::Value vec_narrow_from_slot_width(spirv::IRBuilder &ir, spirv::Value v, uint32_t narrow_width) {
  if (v.stype.vector_width == narrow_width) {
    return v;
  }
  QD_ASSERT(v.stype.flag == TypeKind::kVector && v.stype.vector_width > narrow_width);
  spirv::SType narrow = ir.get_vector_type(ir.f32_type(), narrow_width);
  std::vector<uint32_t> lanes;
  for (uint32_t i = 0; i < narrow_width; i++) {
    lanes.push_back(i);
  }
  return ir.vector_shuffle(narrow, v, v, lanes);
}

// Pad a vector up to the slot width with explicit 0.0 lanes (used at adjoint-accumulate sites where
// undef lanes would keep re-poisoning the stored slot on every accumulate).
spirv::Value vec_pad_zero_to_slot_width(spirv::IRBuilder &ir, spirv::Value v, uint32_t padded_width) {
  if (v.stype.vector_width == padded_width) {
    return v;
  }
  spirv::SType wide = ir.get_vector_type(ir.f32_type(), padded_width);
  spirv::Value zero = ir.float_immediate_number(ir.f32_type(), 0.0, /*cache=*/true);
  std::vector<spirv::Value> lanes;
  for (uint32_t i = 0; i < padded_width; i++) {
    if (i < v.stype.vector_width) {
      lanes.push_back(ir.make_value(spv::OpCompositeExtract, ir.f32_type(), v, i));
    } else {
      lanes.push_back(zero);
    }
  }
  return ir.composite_construct(wide, lanes);
}

std::string buffer_instance_name(BufferInfo b) {
  // https://www.khronos.org/opengl/wiki/Interface_Block_(GLSL)#Syntax
  switch (b.type) {
    case BufferType::Root:
      return std::string(kRootBufferName) + "_" + std::to_string(b.root_id);
    case BufferType::GlobalTmps:
      return kGlobalTmpsBufferName;
    case BufferType::Args:
      return kArgsBufferName;
    case BufferType::Rets:
      return kRetBufferName;
    case BufferType::ListGen:
      return kListgenBufferName;
    case BufferType::ExtArr:
      return std::string(kExtArrBufferName) + "_" + std::to_string(b.root_id) + (b.is_grad ? "_grad" : "");
    case BufferType::AdStackOverflow:
      return kAdStackOverflowBufferName;
    case BufferType::AdStackRowCounter:
      return kAdStackRowCounterBufferName;
    case BufferType::AdStackBoundRowCapacity:
      return kAdStackBoundRowCapacityBufferName;
    case BufferType::AdStackTaskRegistryId:
      return kAdStackTaskRegistryIdBufferName;
    case BufferType::AdStackHeapFloat:
      return kAdStackHeapFloatBufferName;
    case BufferType::AdStackHeapInt:
      return kAdStackHeapIntBufferName;
    case BufferType::AdStackMetadata:
      return kAdStackMetadataBufferName;
    default:
      QD_NOT_IMPLEMENTED;
      break;
  }
  return {};
}

TaskCodegen::TaskCodegen(const Params &params)
    : arch_(params.arch),
      caps_(params.caps),
      compile_config_(params.compile_config),
      task_id_in_kernel_(params.task_id_in_kernel),
      task_ir_(params.task_ir),
      compiled_structs_(params.compiled_structs),
      ctx_attribs_(params.ctx_attribs),
      task_name_(params.task_ir->loop_name.empty()
                     ? fmt::format("{}_t{:02d}", params.qd_kernel_name, params.task_id_in_kernel)
                     : fmt::format("{}_t{:02d}_{}",
                                   params.qd_kernel_name,
                                   params.task_id_in_kernel,
                                   params.task_ir->loop_name)) {
  allow_undefined_visitor = true;
  invoke_default_visitor = true;

  fill_snode_to_root();
  ir_ = std::make_shared<spirv::IRBuilder>(arch_, caps_);
  ops_ = std::make_unique<spirv::SpirvOperations>(*ir_);
  // Workaround for Metal/MoltenVK shader compiler bug: the compiler
  // incorrectly hoists storage buffer loads out of loops (LICM), causing
  // stale reads when a buffer is written and re-read within the same loop.
  // Marking buffer accesses as Volatile prevents this optimization.
  use_volatile_buffer_access_ = (arch_ == Arch::metal);
  // perf/adstack-meta-lift: see the doc on `preload_ad_stack_metadata_entries`.
  ad_stack_meta_lift_enabled_ = env_adstack_meta_lift_enabled();
}

void TaskCodegen::fill_snode_to_root() {
  for (int root = 0; root < compiled_structs_.size(); ++root) {
    for (auto &[node_id, node] : compiled_structs_[root].snode_descriptors) {
      snode_to_root_[node_id] = root;
    }
  }
}

// Replace the wild '%' in the format string with "%%".
std::string TaskCodegen::sanitize_format_string(std::string const &str) {
  std::string sanitized_str;
  for (char c : str) {
    if (c == '%') {
      sanitized_str += "%%";
    } else {
      sanitized_str += c;
    }
  }
  return sanitized_str;
}

struct Result {
  std::vector<uint32_t> spirv_code;
  TaskAttributes task_attribs;
  std::unordered_map<std::vector<int>, irpass::ExternalPtrAccess, hashing::Hasher<std::vector<int>>> arr_access;
};

TaskCodegen::Result TaskCodegen::run() {
  ir_->init_header();
  kernel_function_ = ir_->new_function();  // void main();
  ir_->debug_name(spv::OpName, kernel_function_, "main");
  scan_shared_atomic_allocs(task_ir_->body.get(), shared_float_allocas_with_atomic_rmw_);

  // Run the shared static-adstack analysis over the task body. Returns the LCA of every f32 push/load-top site, the set
  // of autodiff-bootstrap const-init pushes the codegen must skip the slot store for, the per-thread strides, and an
  // optional `StaticBoundExpr` capturing the gating predicate when the LCA-to-root chain has a single recognized gate.
  // The SNode descriptor resolver below turns the SPIR-V backend's `compiled_structs_` / `snode_to_root_` state into
  // the generic `SNodeFieldDescriptor` the analysis consumes; ndarray-backed gates are recognized without the resolver.
  auto snode_descriptor_resolver = [this](const SNode *leaf,
                                          const SNode *dense) -> std::optional<SNodeFieldDescriptor> {
    if (leaf == nullptr || dense == nullptr || dense->parent == nullptr) {
      return std::nullopt;
    }
    auto root_it = snode_to_root_.find(dense->parent->id);
    if (root_it == snode_to_root_.end()) {
      return std::nullopt;
    }
    const int root_id = root_it->second;
    const auto &snode_descs = compiled_structs_[root_id].snode_descriptors;
    auto leaf_desc_it = snode_descs.find(leaf->id);
    auto dense_desc_it = snode_descs.find(dense->id);
    if (leaf_desc_it == snode_descs.end() || dense_desc_it == snode_descs.end()) {
      return std::nullopt;
    }
    SNodeFieldDescriptor desc;
    desc.root_id = root_id;
    // Combined byte offset: dense's offset within its single root cell plus the leaf's offset within the dense's
    // per-cell layout. Both come from the snode descriptor's compile-time prefix-sum so the captured value is stable
    // across launches.
    desc.byte_base_offset = static_cast<uint32_t>(dense_desc_it->second.mem_offset_in_parent_cell +
                                                  leaf_desc_it->second.mem_offset_in_parent_cell);
    desc.byte_cell_stride = static_cast<uint32_t>(dense_desc_it->second.cell_stride);
    desc.iter_count = static_cast<uint32_t>(dense_desc_it->second.total_num_cells_from_root);
    return desc;
  };
  auto adstack_analysis = analyze_adstack_static_bounds(task_ir_, snode_descriptor_resolver,
                                                        compile_config_->ad_stack_sparse_threshold_bytes);
  ad_stack_heap_per_thread_stride_float_ = adstack_analysis.per_thread_stride_float;
  ad_stack_heap_per_thread_stride_int_ = adstack_analysis.per_thread_stride_int;
  num_ad_stacks_ = adstack_analysis.num_ad_stacks;
  ad_stack_lca_block_float_ = adstack_analysis.lca_block_float;
  ad_stack_bootstrap_pushes_ = std::move(adstack_analysis.bootstrap_pushes);
  if (adstack_analysis.bound_expr.has_value()) {
    task_attribs_.ad_stack.bound_expr = *adstack_analysis.bound_expr;
  }

  // perf/spirv-vector: tensor adstack pre-scan correction. The shared analysis classifies allocas by
  // exact primitive ret_type, so the vector-adstack class (1-D Tensor[3|4] x f32, only present when
  // QD_VECTOR_ADSTACK=1 lets it survive scalarize) is invisible to it: its count / stride / LCA
  // numbers exclude vector slots. Correct all three locally (rather than changing the shared
  // analysis, whose CPU consumers already validated their own tensor handling on top of it):
  //   - num_ad_stacks_ also counts vector slots (the shared Function-scope count array is sized by
  //     it);
  //   - each vector slot contributes `2 * max_size * 4` f32 elems of float-heap stride (primal +
  //     adjoint halves of a padded vec4 slot; the publishers below advance by the same width);
  //   - the float LCA folds in every vector push/load-top block, because
  //     `get_ad_stack_heap_thread_base_float()` unconditionally loads `ad_stack_row_id_var_float_`,
  //     which only exists when an LCA block claim/init was emitted - a vector-only task would
  //     otherwise reference an unallocated id, and a vector push outside the scalar-derived LCA
  //     would observe a stale row id.
  {
    std::vector<Block *> vec_push_blocks;
    bool task_has_vec_slots = false;
    auto lca_of = [](Block *a, Block *b) -> Block * {
      if (a == b) {
        return a;
      }
      std::unordered_set<Block *> a_ancestors;
      for (Block *cur = a; cur != nullptr; cur = cur->parent_block()) {
        a_ancestors.insert(cur);
      }
      for (Block *cur = b; cur != nullptr; cur = cur->parent_block()) {
        if (a_ancestors.count(cur)) {
          return cur;
        }
      }
      QD_ASSERT_INFO(false, "no common dominator block for float adstack LCA fold");
      return nullptr;
    };
    // Aligned re-walk of the float-heap layout in IR (visit) order, mirroring the
    // align-then-advance rule the publishers apply, so `per_thread_stride_float_compile_time`
    // reflects the vector-slot layout. Only recomputed (and only differs from the shared analysis)
    // when the task actually has a vector slot; a scalar-only task keeps the analysis value
    // byte-identical.
    uint32_t aligned_stride_f = 0;
    std::function<void(IRNode *)> scan = [&](IRNode *node) {
      if (auto *blk = dynamic_cast<Block *>(node)) {
        for (auto &s : blk->statements) {
          scan(s.get());
        }
      } else if (auto *alloca = dynamic_cast<AdStackAllocaStmt *>(node)) {
        if (is_vector_adstack_slot_dtype(alloca->ret_type)) {
          num_ad_stacks_++;
          task_has_vec_slots = true;
          aligned_stride_f = (aligned_stride_f + 3u) & ~3u;
          aligned_stride_f += 2u * uint32_t(alloca->max_size) * vec_slot_padded_width(alloca->ret_type);
          // Tensor stacks never join the bootstrap set: the shared analysis's bootstrap matcher is
          // scalar-typed, and an unrecognized bootstrap push executing outside the LCA would write
          // through an unclaimed row id. Folding its block into the LCA below keeps it safe at the
          // cost of the (small) heap savings bootstrap elision would have given.
        } else if (alloca->ret_type == PrimitiveType::f32 || alloca->ret_type == PrimitiveType::f64) {
          aligned_stride_f += 2u * uint32_t(alloca->max_size);
        }
      } else if (auto *p = dynamic_cast<AdStackPushStmt *>(node)) {
        auto *sa = p->stack ? p->stack->cast<AdStackAllocaStmt>() : nullptr;
        if (sa && is_vector_adstack_slot_dtype(sa->ret_type)) {
          vec_push_blocks.push_back(p->parent);
        }
      } else if (auto *l = dynamic_cast<AdStackLoadTopStmt *>(node)) {
        auto *sa = l->stack ? l->stack->cast<AdStackAllocaStmt>() : nullptr;
        if (sa && is_vector_adstack_slot_dtype(sa->ret_type)) {
          vec_push_blocks.push_back(l->parent);
        }
      } else if (auto *l = dynamic_cast<AdStackLoadTopAdjStmt *>(node)) {
        auto *sa = l->stack ? l->stack->cast<AdStackAllocaStmt>() : nullptr;
        if (sa && is_vector_adstack_slot_dtype(sa->ret_type)) {
          vec_push_blocks.push_back(l->parent);
        }
      } else if (auto *if_stmt = dynamic_cast<IfStmt *>(node)) {
        if (if_stmt->true_statements)
          scan(if_stmt->true_statements.get());
        if (if_stmt->false_statements)
          scan(if_stmt->false_statements.get());
      } else if (auto *range_for = dynamic_cast<RangeForStmt *>(node)) {
        scan(range_for->body.get());
      } else if (auto *struct_for = dynamic_cast<StructForStmt *>(node)) {
        scan(struct_for->body.get());
      } else if (auto *while_stmt = dynamic_cast<WhileStmt *>(node)) {
        scan(while_stmt->body.get());
      }
    };
    scan(task_ir_->body.get());
    if (task_has_vec_slots) {
      // The vec4 view's `>> 2` row-base addressing needs `row * stride` 4-elem aligned.
      ad_stack_heap_per_thread_stride_float_ = (aligned_stride_f + 3u) & ~3u;
    }
    for (Block *b : vec_push_blocks) {
      ad_stack_lca_block_float_ = (ad_stack_lca_block_float_ == nullptr) ? b : lca_of(ad_stack_lca_block_float_, b);
    }
  }

  // Carry the (possibly nested) graph_do_while loop level through to the SPIR-V task attributes so the GFX host-side
  // do-while driver can reconstruct the loop nesting from the flat task list (mirrors the LLVM OffloadedTask tag).
  task_attribs_.graph_do_while_level_id = task_ir_->graph_do_while_level_id;

  if (task_ir_->task_type == OffloadedTaskType::serial) {
    generate_serial_kernel(task_ir_);
  } else if (task_ir_->task_type == OffloadedTaskType::range_for) {
    // struct_for is automatically lowered to ranged_for for dense snodes
    generate_range_for_kernel(task_ir_);
  } else if (task_ir_->task_type == OffloadedTaskType::struct_for) {
    generate_struct_for_kernel(task_ir_);
  } else {
    QD_ERROR("Unsupported offload type={} on SPIR-V codegen", task_ir_->task_name());
  }
  // Headers need global information, so it has to be delayed after visiting
  // the task IR.
  emit_headers();

  task_attribs_.ad_stack.per_thread_stride_float_compile_time = ad_stack_heap_per_thread_stride_float_;
  task_attribs_.ad_stack.per_thread_stride_int_compile_time = ad_stack_heap_per_thread_stride_int_;
  // recognize `MaxOverRange` nodes the runtime can reduce in parallel via the dedicated max-reducer dispatch instead of
  // letting the per-thread sizer enumerate. Indexing matches `task_attribs_.ad_stack.allocas` (each entry's `size_expr`
  // is the per-stack tree captured above).
  {
    std::vector<SerializedSizeExpr> per_stack_size_exprs;
    per_stack_size_exprs.reserve(task_attribs_.ad_stack.allocas.size());
    for (const auto &a : task_attribs_.ad_stack.allocas) {
      per_stack_size_exprs.push_back(a.size_expr);
    }
    task_attribs_.ad_stack.max_reducer_specs = recognize_adstack_max_reducer_specs(per_stack_size_exprs);
  }

  // Snodes the task body mutates (any `GlobalStore` or `AtomicOp` whose dest resolves to a
  // `GlobalPtrStmt`). Persisted on `task_attribs_.snode_writes` so the SPIR-V launcher can bump
  // `Program::snode_write_gen_` for each id on every `launch_kernel` call - that is the precise signal
  // the per-task adstack metadata cache uses to invalidate when a prior kernel may have changed a
  // value an enclosing `size_expr::FieldLoad` reads. Stored as raw int ids (not `SNode *`) so the
  // field round-trips through the offline cache without resolving the pointer at serialise time.
  auto snode_rw = irpass::analysis::gather_snode_read_writes(task_ir_);
  task_attribs_.snode_writes.reserve(snode_rw.second.size());
  for (auto *s : snode_rw.second) {
    if (s != nullptr) {
      task_attribs_.snode_writes.push_back(s->id);
    }
  }
  std::sort(task_attribs_.snode_writes.begin(), task_attribs_.snode_writes.end());
  task_attribs_.snode_writes.erase(std::unique(task_attribs_.snode_writes.begin(), task_attribs_.snode_writes.end()),
                                   task_attribs_.snode_writes.end());

  Result res;
  res.spirv_code = ir_->finalize();
  res.task_attribs = std::move(task_attribs_);
  res.arr_access = irpass::detect_external_ptr_access_in_task(task_ir_);
  res.grad_arr_access = irpass::detect_external_ptr_grad_access_in_task(task_ir_);

  return res;
}

void TaskCodegen::visit(OffloadedStmt *) {
  QD_ERROR("This codegen is supposed to deal with one offloaded task");
}

void TaskCodegen::visit(Block *stmt) {
  // Sparse adstack heap: when codegen enters the float Lowest Common Ancestor (LCA) block of every f32-typed
  // AdStackPushStmt / AdStackLoadTopStmt / AdStackLoadTopAdjStmt in this task, atomically claim a heap row id for this
  // thread and store it into the Function-scope `ad_stack_row_id_var_float_`. The claim runs exactly once per thread
  // per task: every thread that reaches a float push / load-top must first pass through this block (by definition of
  // LCA), and a thread that does not pass through this block also never reaches a float push or load-top, so the
  // unclaimed row_id_var (UINT32_MAX) is observable only at sites that are guaranteed not to execute. The store happens
  // BEFORE any of this block's statements are codegen'd so all descendant push / load-top sites observe the claimed
  // value. Both the `row_id_var` allocation and its UINT32_MAX-initialisation live on the same block-entry hook so that
  // when the float LCA is the task body root (typical for kernels without a predicate gating all f32 pushes), the init
  // store dominates the atomic claim. `alloca_variable` hoists the OpVariable to the SPIR-V function entry block
  // regardless of where it is called from, but the OpStore lands here in the LCA block and reaches all descendant sites
  // by SPIR-V dominance. The int heap path is intentionally NOT routed through this row claim: int adstacks back
  // loop-index recovery and if-branch flags that the autodiff pass emits unconditionally at the offload body root, and
  // `get_ad_stack_heap_thread_base_int()` keeps the eager `gl_GlobalInvocationID * stride_int` per-thread layout
  // instead of consulting any row_id_var.
  if (stmt == ad_stack_lca_block_float_ && ad_stack_lca_block_float_ != nullptr) {
    QD_ASSERT(ad_stack_row_id_var_float_.id == 0);
    ad_stack_row_id_var_float_ = ir_->alloca_variable(ir_->u32_type());
    ir_->store_variable(ad_stack_row_id_var_float_, ir_->uint_immediate_number(ir_->u32_type(), UINT32_MAX));
  }
  // Tasks without a captured `bound_expr` do not have a host-published row capacity and the float heap is sized at
  // `dispatched_threads * stride_float` worst case. Emitting the LCA-block atomic-rmw claim in that case lets
  // `claimed_row` exceed `dispatched_threads` whenever the kernel's iteration count exceeds the SPIR-V advisory cap
  // (`advisory_total_num_threads = 65536` for struct_for, `<= 131072` for range_for) and the kernel grid-strides via
  // `loop_var += total_invocs`, because every iteration that reaches the LCA increments the counter and the inert
  // UINT32_MAX-capacity clamp does not bring the row back in-bounds. Fall back to the eager `gl_GlobalInvocationID *
  // stride_float` mapping by storing the invocation id into `row_id_var_float` directly; downstream
  // `get_ad_stack_heap_thread_base_float()` reads it and produces the same per-thread addressing the int heap uses.
  if (stmt == ad_stack_lca_block_float_ && ad_stack_lca_block_float_ != nullptr &&
      !task_attribs_.ad_stack.bound_expr.has_value()) {
    spirv::Value invoc_id = ops_->get_global_invocation_id(0);
    ir_->store_variable(ad_stack_row_id_var_float_, invoc_id);
  } else if (stmt == ad_stack_lca_block_float_ && ad_stack_lca_block_float_ != nullptr) {
    if (ad_stack_row_counter_buffer_.id == 0) {
      ad_stack_row_counter_buffer_ = get_buffer_value({BufferType::AdStackRowCounter}, PrimitiveType::u32);
    }
    // Per-task slot: the host allocates the counter buffer as `uint[num_tasks_in_kernel]`, clears it once at the start
    // of each kernel-launch (not between tasks), so each task's atomic claims accumulate in its own slot and survive
    // until the post-launch host readback at `synchronize()`. Without per-task slots a single shared slot would have
    // the next task's bind-time clear destroy this task's count before the host can observe it, and the heap-sizing
    // path would only ever see the LAST task's claim count - useless for tasks that come earlier in a multi-task kernel
    // and have wildly different work patterns.
    spirv::Value counter_ptr = ir_->struct_array_access(
        ir_->u32_type(), ad_stack_row_counter_buffer_, ir_->uint_immediate_number(ir_->i32_type(), task_id_in_kernel_));
    spirv::Value claimed_row =
        ir_->make_value(spv::OpAtomicIAdd, ir_->u32_type(), counter_ptr,
                        /*scope=*/ir_->const_i32_one_,
                        /*semantics=*/ir_->const_i32_zero_, ir_->uint_immediate_number(ir_->u32_type(), 1));
    ir_->store_variable(ad_stack_row_id_var_float_, claimed_row);

    // Defense-in-depth bounds check. The host writes the per-task row capacity into
    // `BufferType::AdStackBoundRowCapacity[task_id]` before this dispatch starts: for tasks with a captured
    // `bound_expr`, the value is the exact reducer count; for every other task the value is
    // UINT32_MAX so this check is inert. When `claimed_row >= capacity` we OpAtomicUMax UINT32_MAX into the existing
    // AdStackOverflow buffer; the synchronize() readback recognises that sentinel and raises a clear actionable error
    // rather than letting the kernel silently OOB-write the heap. UINT32_MAX cannot collide with the existing per-stack
    // `stack_id+1` overflow signal because `stack_id+1 <= num_ad_stacks << UINT32_MAX` in every realistic kernel.
    // Expected behaviour on legitimate workloads: this branch is taken zero times. If it fires, the reducer's count
    // diverged from the main pass's actual LCA-block-reaching thread count, which means an internal-consistency bug
    // (non-determinism between reducer and main), not a user-recoverable condition. The clamp via OpSelect keeps the
    // stored row id in-bounds at `capacity-1` when the over-claim happens, so downstream push / load-top sites in this
    // overshooting thread do not write past the heap end.
    if (ad_stack_bound_row_capacity_buffer_.id == 0) {
      ad_stack_bound_row_capacity_buffer_ = get_buffer_value({BufferType::AdStackBoundRowCapacity}, PrimitiveType::u32);
    }
    spirv::Value capacity_ptr =
        ir_->struct_array_access(ir_->u32_type(), ad_stack_bound_row_capacity_buffer_,
                                 ir_->uint_immediate_number(ir_->i32_type(), task_id_in_kernel_));
    spirv::Value capacity = ir_->load_variable(capacity_ptr, ir_->u32_type());
    // Guard the `capacity - 1` clamp upper bound against `capacity == 0`: a naive `sub(capacity, 1)` wraps in u32 to
    // UINT32_MAX, the `UMin(claimed_row, UINT32_MAX)` returns `claimed_row` unchanged for any realistic value, and the
    // clamp goes inert. Clamp the upper bound to row 0 in that case (the launcher floors the heap allocation at one row
    // precisely so the single-slot fallback is always backed by real storage). Mirrors the LLVM-side `select(capacity
    // == 0, 0, capacity - 1)`.
    spirv::Value zero_u32 = ir_->uint_immediate_number(ir_->u32_type(), 0);
    spirv::Value one_u32 = ir_->uint_immediate_number(ir_->u32_type(), 1);
    spirv::Value capacity_is_zero = ops_->eq(capacity, zero_u32);
    spirv::Value capacity_minus_one_raw = ops_->sub(capacity, one_u32);
    spirv::Value clamp_upper = ops_->select(capacity_is_zero, zero_u32, capacity_minus_one_raw);
    spirv::Value clamped_row = ir_->call_glsl450(ir_->u32_type(), GLSLstd450UMin, claimed_row, clamp_upper);
    ir_->store_variable(ad_stack_row_id_var_float_, clamped_row);
    spirv::Value overflow_signal =
        ops_->select(ops_->ge(claimed_row, capacity), ir_->uint_immediate_number(ir_->u32_type(), UINT32_MAX),
                     ir_->uint_immediate_number(ir_->u32_type(), 0));
    spirv::Value overflow_buf = get_buffer_value(BufferType::AdStackOverflow, PrimitiveType::u32);
    spirv::Value overflow_ptr =
        ir_->struct_array_access(ir_->u32_type(), overflow_buf, ir_->uint_immediate_number(ir_->i32_type(), 0));
    ir_->make_value(spv::OpAtomicUMax, ir_->u32_type(), overflow_ptr, /*scope=*/ir_->const_i32_one_,
                    /*semantics=*/ir_->const_i32_zero_, overflow_signal);
  }
  for (auto &s : stmt->statements) {
    if (offload_loop_motion_.find(s.get()) == offload_loop_motion_.end()) {
      s->accept(this);
    }
  }
}

void TaskCodegen::visit(FuncCallStmt *stmt) {
  // A1 (mujocoqd/compiler-line): non-inlined real_func calls are unimplemented in the SPIR-V
  // backend (cpu/llvm implements FuncCallStmt). Fail loudly with an actionable message
  // instead of silently skipping the call and dying downstream on
  // `query_value: Value "tmp" does not yet exist`.
  QD_ERROR(
      "real_func calls (non-inlined) are not supported on this backend (SPIR-V: metal/"
      "vulkan). Use an inlined @qd.func instead, or @qd.func(early_return=True) for "
      "guard-clause style code (mujocoqd/compiler-line M2).");
}

void TaskCodegen::visit(PrintStmt *stmt) {
  if (!caps_->get(DeviceCapability::spirv_has_non_semantic_info)) {
    return;
  }

  std::string formats;
  std::vector<Value> vals;

  for (auto i = 0; i < stmt->contents.size(); ++i) {
    auto const &content = stmt->contents[i];
    auto const &format = stmt->formats[i];
    if (std::holds_alternative<Stmt *>(content)) {
      auto arg_stmt = std::get<Stmt *>(content);
      QD_ASSERT(!arg_stmt->ret_type->is<TensorType>());

      auto value = ir_->query_value(arg_stmt->raw_name());
      vals.push_back(value);

      auto &&merged_format = merge_printf_specifier(format, data_type_format(arg_stmt->ret_type));
      // Vulkan doesn't support length, flags, or width specifier, except for
      // unsigned long.
      // https://vulkan.lunarg.com/doc/view/1.3.204.1/windows/debug_printf.html
      auto &&[format_flags, format_width, format_precision, format_length, format_conversion] =
          parse_printf_specifier(merged_format);
      if (!format_flags.empty()) {
        QD_WARN(
            "The printf flags '{}' are not supported in Vulkan, "
            "and will be discarded.",
            format_flags);
        format_flags.clear();
      }
      if (!format_width.empty()) {
        QD_WARN(
            "The printf width modifier '{}' is not supported in Vulkan, "
            "and will be discarded.",
            format_width);
        format_width.clear();
      }
      if (!format_length.empty() && !(format_length == "l" && (format_conversion == "u" || format_conversion == "x"))) {
        QD_WARN(
            "The printf length modifier '{}' is not supported in Vulkan, "
            "and will be discarded.",
            format_length);
        format_length.clear();
      }
      formats += "%" + format_precision.append(format_length).append(format_conversion);
    } else {
      auto arg_str = std::get<std::string>(content);
      formats += sanitize_format_string(arg_str);
    }
  }
  ops_->call_debugprintf(formats, vals);
}

void TaskCodegen::visit(ConstStmt *const_stmt) {
  auto get_const = [&](const TypedConstant &const_val) {
    auto dt = const_val.dt.ptr_removed();
    spirv::SType stype = ir_->get_primitive_type(dt);

    if (dt->is_primitive(PrimitiveTypeID::f32)) {
      return ir_->float_immediate_number(stype, static_cast<double>(const_val.val_f32), false);
    } else if (dt->is_primitive(PrimitiveTypeID::f16)) {
      // Ref: See quadrants::lang::TypedConstant::TypedConstant()
      // FP16 is stored as FP32 on host side,
      // as some CPUs does not have native FP16 (and no libc support)
      return ir_->float_immediate_number(stype, static_cast<double>(const_val.val_f32), false);
    } else if (dt->is_primitive(PrimitiveTypeID::i32)) {
      return ir_->int_immediate_number(stype, static_cast<int64_t>(const_val.val_i32), false);
    } else if (dt->is_primitive(PrimitiveTypeID::i64)) {
      return ir_->int_immediate_number(stype, static_cast<int64_t>(const_val.val_i64), false);
    } else if (dt->is_primitive(PrimitiveTypeID::f64)) {
      return ir_->float_immediate_number(stype, static_cast<double>(const_val.val_f64), false);
    } else if (dt->is_primitive(PrimitiveTypeID::i8)) {
      return ir_->int_immediate_number(stype, static_cast<int64_t>(const_val.val_i8), false);
    } else if (dt->is_primitive(PrimitiveTypeID::i16)) {
      return ir_->int_immediate_number(stype, static_cast<int64_t>(const_val.val_i16), false);
    } else if (dt->is_primitive(PrimitiveTypeID::u1)) {
      return ir_->uint_immediate_number(stype, static_cast<uint64_t>(const_val.val_u1), false);
    } else if (dt->is_primitive(PrimitiveTypeID::u8)) {
      return ir_->uint_immediate_number(stype, static_cast<uint64_t>(const_val.val_u8), false);
    } else if (dt->is_primitive(PrimitiveTypeID::u16)) {
      return ir_->uint_immediate_number(stype, static_cast<uint64_t>(const_val.val_u16), false);
    } else if (dt->is_primitive(PrimitiveTypeID::u32)) {
      return ir_->uint_immediate_number(stype, static_cast<uint64_t>(const_val.val_u32), false);
    } else if (dt->is_primitive(PrimitiveTypeID::u64)) {
      return ir_->uint_immediate_number(stype, static_cast<uint64_t>(const_val.val_u64), false);
    } else {
      QD_P(data_type_name(dt));
      QD_NOT_IMPLEMENTED
      return spirv::Value();
    }
  };

  spirv::Value val = get_const(const_stmt->val);
  ir_->register_value(const_stmt->raw_name(), val);
}

void TaskCodegen::visit(MatrixInitStmt *stmt) {
  // perf/spirv-vector: whole-tensor construct of the scalarize vec-exempt class. The lanes are
  // scalar f32 values (ConstStmt or loads); OpCompositeConstruct with N scalar constituents builds
  // the OpTypeVector value. Non-vec-window MatrixInits never reach here (scalarize lowers them).
  // perf/metal-slotw: widths >4 construct per chunk (each chunk an OpTypeVector of <=4 lanes) and
  // assemble the chunked struct - a single wide OpTypeVector is illegal under Vulkan (no Vector16).
  QD_ASSERT_INFO(is_vec_value_tensor(stmt->ret_type) || is_vec_bool_tensor(stmt->ret_type),
                 "SPIR-V codegen: MatrixInitStmt of non-exempt tensor type {} reached codegen; the "
                 "scalarize pass should have lowered it. QD_SCALARIZE_VEC_EXEMPT=1 requires the "
                 "SPIR-V vector emission path for every surviving tensor statement.",
                 stmt->ret_type->to_string());
  spirv::SType vec_type = value_stype_for(*ir_, stmt->ret_type);
  std::vector<spirv::Value> lanes;
  lanes.reserve(stmt->values.size());
  for (const auto *lane : stmt->values) {
    lanes.push_back(ir_->query_value(lane->raw_name()));
  }
  if (vec_type.flag == TypeKind::kStruct) {
    // Chunked assembly: chunk i takes lanes [offset, offset+w).
    const uint32_t n = uint32_t(stmt->values.size());
    bool bool_result = is_vec_bool_tensor(stmt->ret_type);
    std::vector<spirv::Value> chunks;
    uint32_t lane_off = 0;
    for (uint32_t w : wide_chunk_widths(n)) {
      spirv::SType chunk_type =
          bool_result ? ir_->get_vector_type(ir_->bool_type(), w) : ir_->get_vector_type(ir_->f32_type(), w);
      chunks.push_back(ir_->composite_construct(chunk_type, std::vector<spirv::Value>(
                                                                 lanes.begin() + lane_off,
                                                                 lanes.begin() + lane_off + w)));
      lane_off += w;
    }
    ir_->register_value(stmt->raw_name(), wide_chunk_construct(*ir_, chunks));
    return;
  }
  spirv::Value ret = ir_->composite_construct(vec_type, lanes);
  ir_->register_value(stmt->raw_name(), ret);
}

void TaskCodegen::visit(AllocaStmt *alloca) {
  spirv::Value ptr_val;
  // alloca->ret_type is a pointer to the stored type; ptr_removed() gives the
  // stored type itself (e.g. TensorType<32 x f32> for a 32-element array).
  auto alloca_type = alloca->ret_type.ptr_removed();
  // Shared array is always modeled as a tensor type, i.e. an array of scalars.
  if (auto tensor_type = alloca_type->cast<TensorType>()) {
    // perf/spirv-vector: a non-shared alloca of the exempt vec class is a whole-vector VALUE slot,
    // not an array - a single OpVariable of OpTypeVector<f32, N> with an explicit zero-init store
    // (mirrors the CPU `<3|4 x float>` alloca; the zero-init matters for loop-carried slots whose
    // first read can precede the first write in the reverse pass). Shared arrays keep the array
    // layout below: workgroup memory vector layout under MSL is a separate concern (see the
    // metal tensor-shared write blocker) and is out of scope for the vec-value path.
    if (!alloca->is_shared && is_vec_value_tensor(alloca_type) && vec_value_tensor_width(alloca_type) <= 4) {
      spirv::SType vec_type = value_stype_for(*ir_, alloca_type);
      ptr_val = ir_->alloca_variable(vec_type);
      ir_->store_variable(ptr_val, ir_->get_composite_zero(vec_type));
      ir_->register_value(alloca->raw_name(), ptr_val);
      return;
    }
    // Do NOT initialize elem_num/elem_type here - the helper flattens nested
    // tensor types (e.g. vec3 -> 3xf32) before computing them. Pre-initializing
    // with get_primitive_type(tensor_type->get_element_type()) would crash on
    // nested tensor types like Tensor(3) f32.
    int elem_num;
    spirv::SType elem_type;
    maybe_retype_alloca(*ir_, *caps_, alloca, tensor_type, shared_float_allocas_with_atomic_rmw_,
                        uint_backed_shared_float_ptr_stmts_, elem_num, elem_type);
    // Use `get_function_array_type` rather than `get_array_type`: the resulting array type backs an
    // `OpVariable` in either `Workgroup` (shared) or `Function` storage class, neither of which is a
    // storage-buffer / PSB / Uniform interface, so the `ArrayStride` decoration `get_array_type` adds
    // would be illegal per `VUID-StandaloneSpirv-None-10684` and Blackwell-class NVIDIA Vulkan drivers
    // refuse the resulting compute pipeline. Older drivers tolerated the over-decoration.
    spirv::SType arr_type = ir_->get_function_array_type(elem_type, elem_num);
    if (alloca->is_shared) {  // for shared memory / workgroup memory
      ptr_val = ir_->alloca_workgroup_array(arr_type);
      shared_array_binds_.push_back(ptr_val);
    } else {  // for function memory
      ptr_val = ir_->alloca_variable(arr_type);
    }
  } else {
    // Alloca for a single variable
    spirv::SType src_type = ir_->get_primitive_type(alloca_type);
    ptr_val = ir_->alloca_variable(src_type);
    ir_->store_variable(ptr_val, ir_->get_zero(src_type));
  }
  ir_->register_value(alloca->raw_name(), ptr_val);
}

void TaskCodegen::visit(MatrixPtrStmt *stmt) {
  spirv::Value ptr_val;
  spirv::Value origin_val = ir_->query_value(stmt->origin->raw_name());
  spirv::Value offset_val = ir_->query_value(stmt->offset->raw_name());
  auto dt = stmt->element_type().ptr_removed();
  if (stmt->offset_used_as_index()) {
    // Origin is a local/shared array allocation or a derived pointer from one
    // - use OpAccessChain or OpPtrAccessChain respectively.
    if (stmt->origin->is<AllocaStmt>() || origin_val.stype.flag == TypeKind::kPtr) {
      maybe_retype_derived_ptr(*ir_, stmt->origin, stmt, dt, uint_backed_shared_float_ptr_stmts_);
      spirv::SType ptr_type = ir_->get_pointer_type(ir_->get_primitive_type(dt), origin_val.stype.storage_class);
      auto op = stmt->origin->is<AllocaStmt>() ? spv::OpAccessChain : spv::OpPtrAccessChain;
      ptr_val = ir_->make_value(op, ptr_type, origin_val, offset_val);
      if (auto *a = stmt->origin->cast<AllocaStmt>(); a && a->is_shared) {
        ptr_to_buffers_[stmt] = ptr_to_buffers_[stmt->origin];
      }
    } else if (stmt->origin->is<GlobalTemporaryStmt>()) {
      spirv::Value dt_bytes = ir_->int_immediate_number(ir_->i32_type(), ir_->get_primitive_type_size(dt), false);
      spirv::Value offset_bytes = ops_->mul(dt_bytes, offset_val);
      ptr_val = ops_->add(origin_val, offset_bytes);
      ptr_to_buffers_[stmt] = ptr_to_buffers_[stmt->origin];
    } else {
      QD_NOT_IMPLEMENTED;
    }
  } else {  // offset used as bytes
    ptr_val = ops_->add(origin_val, ops_->cast(origin_val.stype, offset_val));
    ptr_to_buffers_[stmt] = ptr_to_buffers_[stmt->origin];
  }
  ir_->register_value(stmt->raw_name(), ptr_val);
}

void TaskCodegen::visit(LocalLoadStmt *stmt) {
  auto ptr = stmt->src;
  spirv::Value ptr_val = ir_->query_value(ptr->raw_name());
  spirv::Value val;
  if (uint_backed_shared_float_ptr_stmts_.count(ptr)) {
    val = load_uint_backed_shared_float(*ir_, ptr_val, stmt->element_type());
  } else if (ptr->is<AllocaStmt>() && !ptr->cast<AllocaStmt>()->is_shared &&
             vec_value_tensor_width(stmt->element_type()) > 4) {
    // perf/metal-slotw: a wide (chunked) value alloca is laid out as a plain f32[n] Function
    // array (see visit(AllocaStmt)); a whole-tensor load assembles the chunked-struct value with
    // per-lane constant-index loads (per-lane MatrixPtr access stays a single dynamic
    // OpAccessChain on the same array and needs no special casing).
    const uint32_t n = uint32_t(vec_value_tensor_width(stmt->element_type()));
    spirv::SType ptr_f32 = ir_->get_pointer_type(ir_->f32_type(), spv::StorageClassFunction);
    std::vector<spirv::Value> chunks;
    uint32_t lane = 0;
    for (uint32_t w : wide_chunk_widths(n)) {
      std::vector<spirv::Value> lanes;
      for (uint32_t l = 0; l < w; l++, lane++) {
        spirv::Value idx = ir_->uint_immediate_number(ir_->i32_type(), lane);
        spirv::Value lane_ptr = ir_->make_value(spv::OpAccessChain, ptr_f32, ptr_val, idx);
        lanes.push_back(ir_->load_variable(lane_ptr, ir_->f32_type()));
      }
      chunks.push_back(ir_->composite_construct(ir_->get_vector_type(ir_->f32_type(), w), lanes));
    }
    val = wide_chunk_construct(*ir_, chunks);
  } else {
    // perf/spirv-vector: a whole-tensor load of a vec-window slot loads the full OpTypeVector value
    // (the exempt class's whole-load/store keep the tensor intact through scalarize).
    val = ir_->load_variable(ptr_val, value_stype_for(*ir_, stmt->element_type()));
  }
  ir_->register_value(stmt->raw_name(), val);
}

void TaskCodegen::visit(LocalStoreStmt *stmt) {
  spirv::Value ptr_val = ir_->query_value(stmt->dest->raw_name());
  spirv::Value val = ir_->query_value(stmt->val->raw_name());
  if (uint_backed_shared_float_ptr_stmts_.count(stmt->dest)) {
    val = float_to_shared_uint(*ir_, val, stmt->val->element_type());
  } else if (stmt->dest->is<AllocaStmt>() && !stmt->dest->cast<AllocaStmt>()->is_shared &&
             vec_value_tensor_width(stmt->dest->ret_type.ptr_removed()) > 4) {
    // perf/metal-slotw: whole-tensor store into the f32[n] array backing of a wide value alloca -
    // per-lane constant-index stores, disassembling the chunked-struct value.
    const uint32_t n = uint32_t(vec_value_tensor_width(stmt->dest->ret_type.ptr_removed()));
    spirv::SType ptr_f32 = ir_->get_pointer_type(ir_->f32_type(), spv::StorageClassFunction);
    uint32_t lane = 0;
    uint32_t chunk_i = 0;
    for (uint32_t w : wide_chunk_widths(n)) {
      spirv::Value chunk = wide_chunk_extract(*ir_, val, w, chunk_i++);
      for (uint32_t l = 0; l < w; l++, lane++) {
        spirv::Value idx = ir_->uint_immediate_number(ir_->i32_type(), lane);
        spirv::Value lane_ptr = ir_->make_value(spv::OpAccessChain, ptr_f32, ptr_val, idx);
        ir_->store_variable(lane_ptr,
                            ir_->make_value(spv::OpCompositeExtract, ir_->f32_type(), chunk, l));
      }
    }
    return;
  }
  ir_->store_variable(ptr_val, val);
}

void TaskCodegen::visit(GetRootStmt *stmt) {
  const int root_id = snode_to_root_.at(stmt->root()->id);
  root_stmts_[root_id] = stmt;
  // get_buffer_value({BufferType::Root, root_id}, PrimitiveType::u32);
  spirv::Value root_val = make_pointer(0);
  ir_->register_value(stmt->raw_name(), root_val);
}

void TaskCodegen::visit(GetChStmt *stmt) {
  // TODO: GetChStmt -> GetComponentStmt ?
  const int root = snode_to_root_.at(stmt->input_snode->id);

  const auto &snode_descs = compiled_structs_[root].snode_descriptors;
  auto *out_snode = stmt->output_snode;
  QD_ASSERT(snode_descs.at(stmt->input_snode->id).get_child(stmt->chid) == out_snode);

  const auto &desc = snode_descs.at(out_snode->id);

  spirv::Value input_ptr_val = ir_->query_value(stmt->input_ptr->raw_name());
  spirv::Value offset = make_pointer(desc.mem_offset_in_parent_cell);
  spirv::Value val = ops_->add(input_ptr_val, offset);
  ir_->register_value(stmt->raw_name(), val);

  if (out_snode->is_place()) {
    QD_ASSERT(ptr_to_buffers_.count(stmt) == 0);
    ptr_to_buffers_[stmt] = BufferInfo(BufferType::Root, root);
  }
}

enum class ActivationOp { activate, deactivate, query };

spirv::Value TaskCodegen::bitmasked_activation(ActivationOp op,
                                               spirv::Value parent_ptr,
                                               int root_id,
                                               const SNode *sn,
                                               spirv::Value input_index) {
  spirv::SType ptr_dt = parent_ptr.stype;
  const auto &snode_descs = compiled_structs_[root_id].snode_descriptors;
  const auto &desc = snode_descs.at(sn->id);

  auto bitmask_word_index =
      ir_->make_value(spv::OpShiftRightLogical, ptr_dt, input_index, ir_->uint_immediate_number(ptr_dt, 5));
  auto bitmask_bit_index =
      ir_->make_value(spv::OpBitwiseAnd, ptr_dt, input_index, ir_->uint_immediate_number(ptr_dt, 31));
  auto bitmask_mask = ir_->make_value(spv::OpShiftLeftLogical, ptr_dt, ir_->const_i32_one_, bitmask_bit_index);

  auto buffer = get_buffer_value(BufferInfo(BufferType::Root, root_id), PrimitiveType::u32);
  auto bitmask_word_ptr = ir_->make_value(spv::OpShiftLeftLogical, ptr_dt, bitmask_word_index,
                                          ir_->uint_immediate_number(ir_->u32_type(), 2));
  bitmask_word_ptr = ops_->add(bitmask_word_ptr, make_pointer(desc.cell_stride * desc.snode->num_cells_per_container));
  bitmask_word_ptr = ops_->add(parent_ptr, bitmask_word_ptr);
  bitmask_word_ptr = ir_->make_value(spv::OpShiftRightLogical, ir_->u32_type(), bitmask_word_ptr,
                                     ir_->uint_immediate_number(ir_->u32_type(), 2));
  bitmask_word_ptr = ir_->struct_array_access(ir_->u32_type(), buffer, bitmask_word_ptr);

  if (op == ActivationOp::activate) {
    return ir_->make_value(spv::OpAtomicOr, ir_->u32_type(), bitmask_word_ptr,
                           /*scope=*/ir_->const_i32_one_,
                           /*semantics=*/ir_->const_i32_zero_, bitmask_mask);
  } else if (op == ActivationOp::deactivate) {
    bitmask_mask = ir_->make_value(spv::OpNot, ir_->u32_type(), bitmask_mask);
    return ir_->make_value(spv::OpAtomicAnd, ir_->u32_type(), bitmask_word_ptr,
                           /*scope=*/ir_->const_i32_one_,
                           /*semantics=*/ir_->const_i32_zero_, bitmask_mask);
  } else {
    auto bitmask_val = ir_->load_variable(bitmask_word_ptr, ir_->u32_type());
    auto bit = ir_->make_value(spv::OpShiftRightLogical, ir_->u32_type(), bitmask_val, bitmask_bit_index);
    bit = ir_->make_value(spv::OpBitwiseAnd, ir_->u32_type(), bit, ir_->uint_immediate_number(ir_->u32_type(), 1));
    return ir_->make_value(spv::OpUGreaterThan, ir_->bool_type(), bit, ir_->uint_immediate_number(ir_->u32_type(), 0));
  }
}

void TaskCodegen::visit(SNodeOpStmt *stmt) {
  const int root_id = snode_to_root_.at(stmt->snode->id);
  std::string parent = stmt->ptr->raw_name();
  spirv::Value parent_val = ir_->query_value(parent);

  if (stmt->snode->type == SNodeType::bitmasked) {
    spirv::Value input_index_val = ops_->cast(parent_val.stype, ir_->query_value(stmt->val->raw_name()));

    if (stmt->op_type == SNodeOpType::is_active) {
      auto is_active = bitmasked_activation(ActivationOp::query, parent_val, root_id, stmt->snode, input_index_val);
      is_active = ops_->cast(ir_->get_primitive_type(stmt->ret_type), is_active);
      is_active = ir_->make_value(spv::OpSNegate, is_active.stype, is_active);
      ir_->register_value(stmt->raw_name(), is_active);
    } else if (stmt->op_type == SNodeOpType::deactivate) {
      bitmasked_activation(ActivationOp::deactivate, parent_val, root_id, stmt->snode, input_index_val);
    } else if (stmt->op_type == SNodeOpType::activate) {
      bitmasked_activation(ActivationOp::activate, parent_val, root_id, stmt->snode, input_index_val);
    } else {
      QD_NOT_IMPLEMENTED;
    }
  } else {
    QD_NOT_IMPLEMENTED;
  }
}

void TaskCodegen::visit(SNodeLookupStmt *stmt) {
  // TODO: SNodeLookupStmt -> GetSNodeCellStmt ?
  bool is_root{false};  // Eliminate first root snode access
  const int root_id = snode_to_root_.at(stmt->snode->id);
  std::string parent;

  if (stmt->input_snode) {
    parent = stmt->input_snode->raw_name();
  } else {
    QD_ASSERT(root_stmts_.at(root_id) != nullptr);
    parent = root_stmts_.at(root_id)->raw_name();
  }
  const auto *sn = stmt->snode;

  spirv::Value parent_val = ir_->query_value(parent);

  if (stmt->activate) {
    if (sn->type == SNodeType::dense) {
      // Do nothing
    } else if (sn->type == SNodeType::bitmasked) {
      spirv::Value input_index_val = ir_->query_value(stmt->input_index->raw_name());
      bitmasked_activation(ActivationOp::activate, parent_val, root_id, sn, input_index_val);
    } else {
      QD_NOT_IMPLEMENTED;
    }
  }

  spirv::Value val;
  if (is_root) {
    val = parent_val;  // Assert Root[0] access at first time
  } else {
    const auto &snode_descs = compiled_structs_[root_id].snode_descriptors;
    const auto &desc = snode_descs.at(sn->id);

    spirv::Value input_index_val = ops_->cast(parent_val.stype, ir_->query_value(stmt->input_index->raw_name()));
    spirv::Value stride = make_pointer(desc.cell_stride);
    spirv::Value offset = ops_->mul(input_index_val, stride);
    val = ops_->add(parent_val, offset);
  }
  ir_->register_value(stmt->raw_name(), val);
}

void TaskCodegen::visit(RandStmt *stmt) {
  spirv::Value val;
  spirv::Value global_tmp = get_buffer_value(BufferType::GlobalTmps, PrimitiveType::u32);
  if (stmt->element_type()->is_primitive(PrimitiveTypeID::i32)) {
    val = ops_->rand_i32(global_tmp);
  } else if (stmt->element_type()->is_primitive(PrimitiveTypeID::u32)) {
    val = ops_->rand_u32(global_tmp);
  } else if (stmt->element_type()->is_primitive(PrimitiveTypeID::f32)) {
    val = ops_->rand_f32(global_tmp);
  } else if (stmt->element_type()->is_primitive(PrimitiveTypeID::f16)) {
    auto highp_val = ops_->rand_f32(global_tmp);
    val = ops_->cast(ir_->f16_type(), highp_val);
  } else {
    QD_ERROR("rand only support 32-bit type");
  }
  ir_->register_value(stmt->raw_name(), val);
}

void TaskCodegen::visit(LinearizeStmt *stmt) {
  spirv::Value val = ir_->const_i32_zero_;
  for (size_t i = 0; i < stmt->inputs.size(); ++i) {
    spirv::Value strides_val = ir_->int_immediate_number(ir_->i32_type(), stmt->strides[i]);
    spirv::Value input_val = ir_->query_value(stmt->inputs[i]->raw_name());
    val = ops_->add(ops_->mul(val, strides_val), input_val);
  }
  ir_->register_value(stmt->raw_name(), val);
}

void TaskCodegen::visit(LoopIndexStmt *stmt) {
  const auto stmt_name = stmt->raw_name();
  if (stmt->loop->is<OffloadedStmt>()) {
    const auto type = stmt->loop->as<OffloadedStmt>()->task_type;
    if (type == OffloadedTaskType::range_for) {
      QD_ASSERT(stmt->index == 0);
      spirv::Value loop_var = ir_->query_value("ii");
      // spirv::Value val = ops_->add(loop_var, ir_->const_i32_zero_);
      ir_->register_value(stmt_name, loop_var);
    } else {
      QD_NOT_IMPLEMENTED;
    }
  } else if (stmt->loop->is<RangeForStmt>()) {
    QD_ASSERT(stmt->index == 0);
    spirv::Value loop_var = ir_->query_value(stmt->loop->raw_name());
    spirv::Value val = ops_->add(loop_var, ir_->const_i32_zero_);
    ir_->register_value(stmt_name, val);
  } else {
    QD_NOT_IMPLEMENTED;
  }
}

void TaskCodegen::visit(GlobalStoreStmt *stmt) {
  spirv::Value val = ir_->query_value(stmt->val->raw_name());

  store_buffer(stmt->dest, val);
}

void TaskCodegen::visit(GlobalLoadStmt *stmt) {
  auto dt = stmt->element_type();

  auto val = load_buffer(stmt->src, dt, stmt->is_volatile);

  ir_->register_value(stmt->raw_name(), val);
}

void TaskCodegen::visit(ArgLoadStmt *stmt) {
  const auto arg_id = stmt->arg_id;
  const std::vector<int> indices_l(stmt->arg_id.begin(), stmt->arg_id.begin());
  const std::vector<int> indices_r(stmt->arg_id.begin(), stmt->arg_id.end());
  const auto arg_type = ctx_attribs_->args_type()->get_element_type(arg_id);
  if (arg_type->is<PointerType>() ||
      (arg_type->is<lang::StructType>() && arg_type->as<lang::StructType>()->elements().size() >= 2 &&
       arg_type->as<lang::StructType>()->get_element_type(std::array<int, 1>{1})->is<PointerType>())) {
    // Do not shift! We are indexing the buffers at byte granularity.
    // spirv::Value val =
    //    ir_->int_immediate_number(ir_->i32_type(), offset_in_mem);
    // ir_->register_value(stmt->raw_name(), val);
  } else {
    spirv::Value buffer_val, buffer_value;
    bool is_bool = arg_type->is_primitive(PrimitiveTypeID::u1);
    // `val_type` must be assigned after `get_buffer_value` because
    // `args_struct_types_` needs to be initialized by `get_buffer_value`.
    SType val_type;

    buffer_value = get_buffer_value(BufferType::Args, PrimitiveType::i32);
    val_type = is_bool ? ir_->i32_type() : args_struct_types_[arg_id];
    buffer_val =
        ir_->make_access_chain(ir_->get_pointer_type(val_type, spv::StorageClassUniform), buffer_value, arg_id);
    buffer_val.flag = ValueKind::kVariablePtr;
    if (!stmt->create_load) {
      ir_->register_value(stmt->raw_name(), buffer_val);
      return;
    }
    spirv::Value val = ir_->load_variable(buffer_val, val_type);
    if (is_bool) {
      val = ir_->make_value(spv::OpINotEqual, ir_->bool_type(), val, ir_->int_immediate_number(ir_->i32_type(), 0));
    }
    ir_->register_value(stmt->raw_name(), val);
  }
}

void TaskCodegen::visit(GetElementStmt *stmt) {
  spirv::Value val = ir_->query_value(stmt->src->raw_name());
  const auto val_type = ir_->get_primitive_type(stmt->element_type());
  const auto val_type_ptr = ir_->get_pointer_type(val_type, spv::StorageClassUniform);
  val = ir_->make_access_chain(val_type_ptr, val, stmt->index);
  val = ir_->load_variable(val, val_type);
  ir_->register_value(stmt->raw_name(), val);
}

void TaskCodegen::visit(ReturnStmt *stmt) {
  QD_ASSERT(ctx_attribs_->has_rets());
  // The `PrimitiveType::i32` in this function call is a placeholder.
  auto buffer_value = get_buffer_value(BufferType::Rets, PrimitiveType::i32);
  // Function to store variable using indices provided by
  // `calc_indices_and_store`.
  auto store_variable = [&](int index, const std::vector<int> &indices) {
    auto dt = stmt->element_types()[index];
    auto val_type = ir_->get_primitive_type(dt);
    // Extend u1 values to i32 to be passed to the host.
    if (dt->is_primitive(PrimitiveTypeID::u1))
      val_type = ir_->i32_type();
    spirv::Value buffer_val;
    // Accessing based on `indices` using OpAccessChain.
    buffer_val = ir_->make_access_chain(ir_->get_storage_pointer_type(val_type), buffer_value, indices);
    buffer_val.flag = ValueKind::kVariablePtr;
    spirv::Value val = ir_->query_value(stmt->values[index]->raw_name());
    // Extend u1 values to i32 to be passed to the host.
    if (dt->is_primitive(PrimitiveTypeID::u1))
      val = ops_->select(val, ir_->const_i32_one_, ir_->const_i32_zero_);
    ir_->store_variable(buffer_val, val);
  };
  // Function to traverse struct tree in depth-first order recursively to
  // calculate AccessChain indices.
  std::function<void(const quadrants::lang::Type *, int &, std::vector<int> &)> calc_indices_and_store =
      [&](const quadrants::lang::Type *type, int &index, std::vector<int> &indices) {
        if (auto struct_type = type->cast<quadrants::lang::StructType>()) {
          for (int i = 0; i < struct_type->elements().size(); ++i) {
            indices.push_back(i);
            calc_indices_and_store(struct_type->elements()[i].type, index, indices);
            indices.pop_back();
          }
        } else if (auto tensor_type = type->cast<quadrants::lang::TensorType>()) {
          int num = tensor_type->get_num_elements();
          for (int i = 0; i < num; ++i) {
            indices.push_back(i);
            store_variable(index++, indices);
            indices.pop_back();
          }
        } else {
          store_variable(index++, indices);
        }
      };
  // Launch depth-first traversal using `calc_indices_and_store` on return
  // struct.
  std::vector<int> indices;
  int index = 0;
  for (int i = 0; i < ctx_attribs_->rets_type()->elements().size(); ++i) {
    indices.push_back(i);
    calc_indices_and_store(ctx_attribs_->rets_type()->elements()[i].type, index, indices);
    indices.pop_back();
  }
}

void TaskCodegen::visit(GlobalTemporaryStmt *stmt) {
  spirv::Value val = ir_->int_immediate_number(ir_->i32_type(), stmt->offset,
                                               false);  // Named Constant
  ir_->register_value(stmt->raw_name(), val);
  ptr_to_buffers_[stmt] = BufferType::GlobalTmps;
}

void TaskCodegen::visit(ExternalTensorShapeAlongAxisStmt *stmt) {
  const auto name = stmt->raw_name();
  const auto arg_id = stmt->arg_id;
  const auto axis = stmt->axis;

  spirv::Value var_ptr;
  QD_ASSERT(ctx_attribs_->args_type()->get_element_type(arg_id)->is<lang::StructType>());
  std::vector<int> indices = arg_id;
  indices.push_back(TypeFactory::SHAPE_POS_IN_NDARRAY);
  indices.push_back(axis);
  var_ptr = ir_->make_access_chain(ir_->get_pointer_type(ir_->i32_type(), spv::StorageClassUniform),
                                   get_buffer_value(BufferType::Args, PrimitiveType::i32), indices);
  spirv::Value var = ir_->load_variable(var_ptr, ir_->i32_type());

  ir_->register_value(name, var);
}

void TaskCodegen::visit(ExternalPtrStmt *stmt) {
  // Used mostly for transferring data between host (e.g. numpy array) and
  // device.
  spirv::Value linear_offset = ir_->int_immediate_number(ir_->i32_type(), 0);
  const auto *argload = stmt->base_ptr->as<ArgLoadStmt>();
  const auto arg_id = argload->arg_id;
  {
    const int num_indices = stmt->indices.size();
    std::vector<std::string> size_var_names;
    const auto &element_shape = stmt->element_shape;
    const size_t element_shape_index_offset = num_indices - element_shape.size();
    for (int i = 0; i < num_indices - element_shape.size(); i++) {
      std::string var_name = fmt::format("{}_size{}_", stmt->raw_name(), i);
      std::vector<int> indices = arg_id;
      indices.push_back(TypeFactory::SHAPE_POS_IN_NDARRAY);
      indices.push_back(i);
      spirv::Value var_ptr = ir_->make_access_chain(ir_->get_pointer_type(ir_->i32_type(), spv::StorageClassUniform),
                                                    get_buffer_value(BufferType::Args, PrimitiveType::i32), indices);
      spirv::Value var = ir_->load_variable(var_ptr, ir_->i32_type());
      ir_->register_value(var_name, var);
      size_var_names.push_back(std::move(var_name));
    }
    int size_var_names_idx = 0;
    for (int i = 0; i < num_indices; i++) {
      spirv::Value size_var;
      // Use immediate numbers to flatten index for element shapes.
      if (i >= element_shape_index_offset && i < element_shape_index_offset + element_shape.size()) {
        size_var = ir_->uint_immediate_number(ir_->i32_type(), element_shape[i - element_shape_index_offset]);
      } else {
        size_var = ir_->query_value(size_var_names[size_var_names_idx++]);
      }
      spirv::Value indices = ir_->query_value(stmt->indices[i]->raw_name());
      linear_offset = ops_->mul(linear_offset, size_var);
      linear_offset = ops_->add(linear_offset, indices);
    }
    size_t type_size = ir_->get_primitive_type_size(stmt->ret_type.ptr_removed());
    linear_offset = ir_->make_value(spv::OpShiftLeftLogical, ir_->i32_type(), linear_offset,
                                    ir_->int_immediate_number(ir_->i32_type(), log2int(type_size)));
    if (caps_->get(DeviceCapability::spirv_has_no_integer_wrap_decoration)) {
      ir_->decorate(spv::OpDecorate, linear_offset, spv::DecorationNoSignedWrap);
    }
  }
  if (caps_->get(DeviceCapability::spirv_has_physical_storage_buffer)) {
    std::vector<int> indices = arg_id;
    // Pick the data or gradient pointer slot of the ndarray argument struct. Without this, reverse-mode AD kernels
    // accumulate into x.data instead of x.grad and host-side gradients stay at zero.
    indices.push_back(stmt->is_grad ? TypeFactory::GRAD_PTR_POS_IN_NDARRAY : TypeFactory::DATA_PTR_POS_IN_NDARRAY);
    spirv::Value addr_ptr = ir_->make_access_chain(ir_->get_pointer_type(ir_->u64_type(), spv::StorageClassUniform),
                                                   get_buffer_value(BufferType::Args, PrimitiveType::i32), indices);
    spirv::Value base_addr = ir_->load_variable(addr_ptr, ir_->u64_type());
    spirv::Value addr = ops_->add(base_addr, ir_->make_value(spv::OpSConvert, ir_->u64_type(), linear_offset));
    ir_->register_value(stmt->raw_name(), addr);

    // Save decomposed base pointer and element index so at_buffer() can
    // emit OpConvertUToPtr on the base address once and use OpPtrAccessChain
    // for element access.  This avoids a Metal shader compiler bug where
    // per-element reinterpret_cast from ulong arithmetic is miscompiled
    // when the stored value is loop-invariant.
    size_t type_size = ir_->get_primitive_type_size(stmt->ret_type.ptr_removed());
    spirv::Value elem_index = ir_->make_value(spv::OpShiftRightLogical, ir_->i32_type(), linear_offset,
                                              ir_->int_immediate_number(ir_->i32_type(), log2int(type_size)));
    physical_ptr_components_[stmt] = {base_addr, elem_index};
  } else {
    ir_->register_value(stmt->raw_name(), linear_offset);
  }

  if (ctx_attribs_->arg_at(arg_id).is_array) {
    QD_ASSERT(arg_id.size() == 1);
    ptr_to_buffers_[stmt] = {BufferType::ExtArr, arg_id[0], stmt->is_grad};
  } else {
    ptr_to_buffers_[stmt] = BufferType::Args;
  }
}

void TaskCodegen::visit(DecorationStmt *stmt) {
}

void TaskCodegen::visit(UnaryOpStmt *stmt) {
  const auto operand_name = stmt->operand->raw_name();

  const auto src_dt = stmt->operand->element_type();
  const auto dst_dt = stmt->element_type();
  // perf/spirv-vector: vector-capable unary ops on the exempt class (mirrors scalarize's F2 window:
  // neg / floor / ceil / round). Everything else on tensors is loudly rejected by the scalar chain
  // exactly as before.
  const bool vec_unary = is_vec_value_tensor(src_dt) && is_vec_value_tensor(dst_dt);
  if (vec_unary &&
      (stmt->op_type == UnaryOpType::neg || stmt->op_type == UnaryOpType::floor ||
       stmt->op_type == UnaryOpType::ceil || stmt->op_type == UnaryOpType::round)) {
    spirv::SType vec_type = value_stype_for(*ir_, dst_dt);
    spirv::Value operand_val = ir_->query_value(operand_name);
    // perf/metal-slotw: wide (>4-lane) values unroll per chunk; a struct-typed FNegate/GLSL
    // extension call does not exist.
    if (vec_type.flag == TypeKind::kStruct) {
      const uint32_t n = uint32_t(vec_value_tensor_width(dst_dt));
      std::vector<spirv::Value> chunks;
      uint32_t i = 0;
      for (uint32_t w : wide_chunk_widths(n)) {
        spirv::Value c = wide_chunk_extract(*ir_, operand_val, w, i++);
        spirv::SType ct = ir_->get_vector_type(ir_->f32_type(), w);
        if (stmt->op_type == UnaryOpType::neg) {
          c = ir_->make_value(spv::OpFNegate, ct, c);
        } else if (stmt->op_type == UnaryOpType::floor) {
          c = ir_->call_glsl450(ct, GLSLstd450Floor, c);
        } else if (stmt->op_type == UnaryOpType::ceil) {
          c = ir_->call_glsl450(ct, GLSLstd450Ceil, c);
        } else {
          c = ir_->call_glsl450(ct, GLSLstd450Round, c);
        }
        chunks.push_back(c);
      }
      ir_->register_value(stmt->raw_name(), wide_chunk_construct(*ir_, chunks));
      return;
    }
    spirv::Value val = spirv::Value();
    if (stmt->op_type == UnaryOpType::neg) {
      val = ir_->make_value(spv::OpFNegate, vec_type, operand_val);
    } else if (stmt->op_type == UnaryOpType::floor) {
      val = ir_->call_glsl450(vec_type, GLSLstd450Floor, operand_val);
    } else if (stmt->op_type == UnaryOpType::ceil) {
      val = ir_->call_glsl450(vec_type, GLSLstd450Ceil, operand_val);
    } else {
      val = ir_->call_glsl450(vec_type, GLSLstd450Round, operand_val);
    }
    ir_->register_value(stmt->raw_name(), val);
    return;
  }
  spirv::SType src_type = ir_->get_primitive_type(src_dt);
  spirv::SType dst_type;
  if (dst_dt.is_pointer()) {
    auto stype = dst_dt.ptr_removed()->as<lang::StructType>();
    std::vector<std::tuple<SType, std::string, size_t>> components;
    for (int i = 0; i < stype->elements().size(); i++) {
      components.push_back({ir_->get_primitive_type(stype->get_element_type(std::array{i})),
                            fmt::format("element{}", i), stype->get_element_offset(std::array{i})});
    }
    dst_type = ir_->create_struct_type(components);
  } else {
    dst_type = ir_->get_primitive_type(dst_dt);
  }
  spirv::Value operand_val = ir_->query_value(operand_name);
  spirv::Value val = spirv::Value();

  if (stmt->op_type == UnaryOpType::logic_not) {
    spirv::Value zero = ir_->get_zero(src_type);  // Math zero type to left hand side
    if (is_integral(src_dt)) {
      if (is_signed(src_dt)) {
        zero = ir_->int_immediate_number(src_type, 0);
      } else {
        zero = ir_->uint_immediate_number(src_type, 0);
      }
    } else if (is_real(src_dt)) {
      zero = ir_->float_immediate_number(src_type, 0);
    } else {
      QD_NOT_IMPLEMENTED
    }
    val = ops_->cast(dst_type, ops_->eq(operand_val, zero));
  } else if (stmt->op_type == UnaryOpType::neg) {
    operand_val = ops_->cast(dst_type, operand_val);
    if (is_integral(dst_dt)) {
      if (is_signed(dst_dt)) {
        val = ir_->make_value(spv::OpSNegate, dst_type, operand_val);
      } else {
        QD_NOT_IMPLEMENTED
      }
    } else if (is_real(dst_dt)) {
      val = ir_->make_value(spv::OpFNegate, dst_type, operand_val);
    } else {
      QD_NOT_IMPLEMENTED
    }
  } else if (stmt->op_type == UnaryOpType::rsqrt) {
    const uint32_t InverseSqrt_id = 32;
    if (is_real(src_dt)) {
      val = ir_->call_glsl450(src_type, InverseSqrt_id, operand_val);
      val = ops_->cast(dst_type, val);
    } else {
      QD_NOT_IMPLEMENTED
    }
  } else if (stmt->op_type == UnaryOpType::sgn) {
    const uint32_t FSign_id = 6;
    const uint32_t SSign_id = 7;
    if (is_integral(src_dt)) {
      if (is_signed(src_dt)) {
        val = ir_->call_glsl450(src_type, SSign_id, operand_val);
      } else {
        QD_NOT_IMPLEMENTED
      }
    } else if (is_real(src_dt)) {
      val = ir_->call_glsl450(src_type, FSign_id, operand_val);
    } else {
      QD_NOT_IMPLEMENTED
    }
    val = ops_->cast(dst_type, val);
  } else if (stmt->op_type == UnaryOpType::bit_not) {
    operand_val = ops_->cast(dst_type, operand_val);
    if (is_integral(dst_dt)) {
      val = ir_->make_value(spv::OpNot, dst_type, operand_val);
    } else {
      QD_NOT_IMPLEMENTED
    }
  } else if (stmt->op_type == UnaryOpType::cast_value) {
    val = ops_->cast(dst_type, operand_val);
  } else if (stmt->op_type == UnaryOpType::cast_bits) {
    if (data_type_bits(src_dt) == data_type_bits(dst_dt)) {
      val = ir_->make_value(spv::OpBitcast, dst_type, operand_val);
    } else {
      QD_ERROR("bit_cast is only supported between data type with same size");
    }
  } else if (stmt->op_type == UnaryOpType::abs) {
    const uint32_t FAbs_id = 4;
    const uint32_t SAbs_id = 5;
    if (src_type.id == dst_type.id) {
      if (is_integral(src_dt)) {
        if (is_signed(src_dt)) {
          val = ir_->call_glsl450(src_type, SAbs_id, operand_val);
        } else {
          QD_NOT_IMPLEMENTED
        }
      } else if (is_real(src_dt)) {
        val = ir_->call_glsl450(src_type, FAbs_id, operand_val);
      } else {
        QD_NOT_IMPLEMENTED
      }
    } else {
      QD_NOT_IMPLEMENTED
    }
  } else if (stmt->op_type == UnaryOpType::inv) {
    if (is_real(dst_dt)) {
      val = ops_->div(ir_->float_immediate_number(dst_type, 1), operand_val);
    } else {
      QD_NOT_IMPLEMENTED
    }
  } else if (stmt->op_type == UnaryOpType::frexp) {
    // FrexpStruct is the same type of the first member.
    val = ir_->alloca_variable(dst_type);
    auto v = ir_->call_glsl450(dst_type, 52, operand_val);
    ir_->store_variable(val, v);
  } else if (stmt->op_type == UnaryOpType::popcnt) {
    // OpBitCount returns the operand's type, so for a u64 input it produces a u64 result. type_check normalises
    // the stmt's ret_type to i32 across every backend (CUDA / AMDGPU already do this in hardware), so we cast
    // the OpBitCount result down to dst_type (== i32) here. For an i32 / u32 input the cast is a free OpBitcast.
    val = ops_->cast(dst_type, ops_->popcnt(operand_val));
  } else if (stmt->op_type == UnaryOpType::clz) {
    // Use FindUMsb (75) rather than FindSMsb (74): clz() must count leading zeros over the unsigned bit pattern,
    // i.e. clz(0xFFFFFFFF) == 0. FindSMsb returns -1 for negative inputs (it finds the MSB of the absolute value's
    // bit pattern, ignoring the sign bit), which would yield clz(-1) == 32. CUDA's __nv_clz and the LLVM ctlz
    // intrinsic both operate on the unsigned bit pattern; FindUMsb gives matching semantics.
    //
    // All arithmetic happens in i32 regardless of the operand's signedness or width, then the result is cast
    // to dst_type at the very end. This keeps i32 / u32 / i64 / u64 inputs on the same code path: dispatch on
    // bit width only.
    uint32_t FindUMsb_id = 75;
    auto i32_t = ir_->i32_type();
    spirv::Value clz_i32;
    if (data_type_bits(src_dt) == 64) {
      // GLSL.std.450 FindUMsb is defined for 32-bit integers only. Synthesise the 64-bit case
      // by splitting the operand into hi/lo i32 halves, calling FindUMsb on each, and selecting:
      //   if hi != 0:  clz = 31 - FindUMsb(hi)        in [0, 31]
      //   else:        clz = 32 + (31 - FindUMsb(lo)) in [32, 64]
      // FindUMsb returns -1 on a zero input, so the "all-zero" cases fall out naturally:
      //   hi == 0, lo == 0 -> 32 + (31 - (-1)) = 64
      //   hi == 0, lo != 0 -> 32 + (31 - FindUMsb(lo))
      //   hi != 0          -> 31 - FindUMsb(hi)
      auto u64_t = ir_->u64_type();
      auto val_u64 = ops_->cast(u64_t, operand_val);
      auto thirty_two_u64 = ir_->uint_immediate_number(u64_t, 32);
      auto hi_u64 = ir_->make_value(spv::OpShiftRightLogical, u64_t, val_u64, thirty_two_u64);
      auto hi = ops_->cast(i32_t, hi_u64);
      auto lo = ops_->cast(i32_t, val_u64);
      auto hi_msb = ir_->call_glsl450(i32_t, FindUMsb_id, hi);
      auto lo_msb = ir_->call_glsl450(i32_t, FindUMsb_id, lo);
      auto bit31 = ir_->int_immediate_number(i32_t, 31);
      auto bit63 = ir_->int_immediate_number(i32_t, 63);
      auto zero_i32 = ir_->int_immediate_number(i32_t, 0);
      auto hi_clz = ops_->sub(bit31, hi_msb);
      auto lo_clz_full = ops_->sub(bit63, lo_msb);
      auto hi_zero = ops_->eq(hi, zero_i32);
      clz_i32 = ops_->select(hi_zero, lo_clz_full, hi_clz);
    } else if (data_type_bits(src_dt) == 32) {
      // Cast operand to i32 so FindUMsb's result type matches our i32 arithmetic. For i32 input this is a
      // no-op; for u32 input cast() emits an OpBitcast.
      auto val_i32 = ops_->cast(i32_t, operand_val);
      auto msb = ir_->call_glsl450(i32_t, FindUMsb_id, val_i32);
      auto bit31 = ir_->int_immediate_number(i32_t, 31);
      clz_i32 = ops_->sub(bit31, msb);
    } else {
      QD_NOT_IMPLEMENTED
    }
    // dst_type is i32 across every backend (set by type_check for popcnt / clz / ffs), so this cast is a
    // no-op for the i32 result we just computed; ops_->cast() returns the value unchanged when types match.
    val = ops_->cast(dst_type, clz_i32);
  } else if (stmt->op_type == UnaryOpType::ffs) {
    // ffs(x): 1-indexed position of the lowest set bit in x; 0 when x == 0 (CUDA __ffs convention).
    // GLSL.std.450 FindILsb (id 73) returns the 0-indexed lowest set bit, or -1 on a zero input. We map:
    //   ffs(x) = (x == 0) ? 0 : FindILsb(x) + 1
    // All arithmetic in i32, then cast back to dst_type. 64-bit inputs are synthesised by inspecting the
    // low half first (since "first" = lowest-indexed bit); if the low half is zero we use the high half
    // offset by 32. The bias has to be 32 (not 33) when applied to FindILsb(hi) directly, since +1 is
    // built into the lo-half arm via `lo_lsb + 1`; for the hi-half arm we use `hi_lsb + 33`.
    uint32_t FindILsb_id = 73;
    auto i32_t = ir_->i32_type();
    auto zero_i32 = ir_->int_immediate_number(i32_t, 0);
    auto one_i32 = ir_->int_immediate_number(i32_t, 1);
    spirv::Value ffs_i32;
    if (data_type_bits(src_dt) == 64) {
      auto u64_t = ir_->u64_type();
      auto val_u64 = ops_->cast(u64_t, operand_val);
      auto thirty_two_u64 = ir_->uint_immediate_number(u64_t, 32);
      auto hi_u64 = ir_->make_value(spv::OpShiftRightLogical, u64_t, val_u64, thirty_two_u64);
      auto hi = ops_->cast(i32_t, hi_u64);
      auto lo = ops_->cast(i32_t, val_u64);
      auto lo_lsb = ir_->call_glsl450(i32_t, FindILsb_id, lo);
      auto hi_lsb = ir_->call_glsl450(i32_t, FindILsb_id, hi);
      auto thirty_three_i32 = ir_->int_immediate_number(i32_t, 33);
      auto lo_plus_one = ops_->add(lo_lsb, one_i32);
      auto hi_plus_thirty_three = ops_->add(hi_lsb, thirty_three_i32);
      auto lo_zero = ops_->eq(lo, zero_i32);
      auto hi_zero = ops_->eq(hi, zero_i32);
      auto both_zero = ops_->logical_and(lo_zero, hi_zero);
      auto half_pos = ops_->select(lo_zero, hi_plus_thirty_three, lo_plus_one);
      ffs_i32 = ops_->select(both_zero, zero_i32, half_pos);
    } else if (data_type_bits(src_dt) == 32) {
      // Cast operand to i32 so FindILsb's result type matches our i32 arithmetic. For i32 input this is a
      // no-op; for u32 input cast() emits an OpBitcast.
      auto val_i32 = ops_->cast(i32_t, operand_val);
      auto lsb = ir_->call_glsl450(i32_t, FindILsb_id, val_i32);
      auto lsb_plus_one = ops_->add(lsb, one_i32);
      auto is_zero = ops_->eq(val_i32, zero_i32);
      ffs_i32 = ops_->select(is_zero, zero_i32, lsb_plus_one);
    } else {
      QD_NOT_IMPLEMENTED
    }
    // dst_type is i32 across every backend (set by type_check for popcnt / clz / ffs), so this cast is a
    // no-op for the i32 result we just computed.
    val = ops_->cast(dst_type, ffs_i32);
  }
#define UNARY_OP_TO_SPIRV(op, instruction, instruction_id, max_bits)                           \
  else if (stmt->op_type == UnaryOpType::op) {                                                 \
    const uint32_t instruction = instruction_id;                                               \
    if (is_real(src_dt)) {                                                                     \
      if (data_type_bits(src_dt) > max_bits) {                                                 \
        QD_ERROR("Instruction {}({}) does not {}bits operation", #instruction, instruction_id, \
                 data_type_bits(src_dt));                                                      \
      }                                                                                        \
      val = ir_->call_glsl450(src_type, instruction, operand_val);                             \
    } else {                                                                                   \
      QD_NOT_IMPLEMENTED                                                                       \
    }                                                                                          \
  }
  UNARY_OP_TO_SPIRV(round, Round, 1, 64)
  UNARY_OP_TO_SPIRV(floor, Floor, 8, 64)
  UNARY_OP_TO_SPIRV(ceil, Ceil, 9, 64)
  UNARY_OP_TO_SPIRV(sin, Sin, 13, 32)
  UNARY_OP_TO_SPIRV(asin, Asin, 16, 32)
  UNARY_OP_TO_SPIRV(cos, Cos, 14, 32)
  UNARY_OP_TO_SPIRV(acos, Acos, 17, 32)
  UNARY_OP_TO_SPIRV(tan, Tan, 15, 32)
  UNARY_OP_TO_SPIRV(tanh, Tanh, 21, 32)
  UNARY_OP_TO_SPIRV(exp, Exp, 27, 32)
  UNARY_OP_TO_SPIRV(log, Log, 28, 32)
  UNARY_OP_TO_SPIRV(sqrt, Sqrt, 31, 64)
#undef UNARY_OP_TO_SPIRV
  else {QD_NOT_IMPLEMENTED} ir_->register_value(stmt->raw_name(), val);
}

void TaskCodegen::generate_overflow_branch(const spirv::Value &cond_v, const std::string &op, const std::string &tb) {
  spirv::Value cond = ops_->ne(cond_v, ops_->cast(cond_v.stype, ir_->const_i32_zero_));
  spirv::Label then_label = ir_->new_label();
  spirv::Label merge_label = ir_->new_label();
  ir_->make_inst(spv::OpSelectionMerge, merge_label, spv::SelectionControlMaskNone);
  ir_->make_inst(spv::OpBranchConditional, cond, then_label, merge_label);
  // then block
  ir_->start_label(then_label);
  // `bin->get_tb()` carries the Python traceback that surfaced the binary op - file path, line number,
  // and a copy of the source line - and we want it in the runtime diagnostic. But the SPIR-V debug-printf
  // format string flows verbatim into MoltenVK's SPIRV-Cross -> MSL translator, which embeds it as an MSL
  // string literal; a `"`, `\n`, or `\r` terminates the literal mid-parse and the downstream MSL compile
  // fails with `use of undeclared identifier '<path fragment>'`. A raw `%` is equally hazardous: the
  // concatenated string is the printf-style format with an empty args vector, so an unescaped `%` in the
  // source line (e.g. `a % b`, `"%d" % x`, a `%20` URL-escape) surfaces as a format specifier with no
  // matching argument - undefined behaviour on the validation-layer debug-printf path and on MoltenVK's
  // MSL translation. Escape all four so the printed traceback is preserved byte-for-byte on native Vulkan
  // drivers and still round-trips cleanly through MSL on Apple Silicon. The `%` handling mirrors
  // `sanitize_format_string` above.
  std::string safe_tb;
  safe_tb.reserve(tb.size());
  for (char c : tb) {
    if (c == '"') {
      safe_tb += "\\\"";
    } else if (c == '\n' || c == '\r') {
      safe_tb += ' ';
    } else if (c == '%') {
      safe_tb += "%%";
    } else {
      safe_tb += c;
    }
  }
  ops_->call_debugprintf(op + " overflow detected in " + safe_tb, {});
  ir_->make_inst(spv::OpBranch, merge_label);
  // merge label
  ir_->start_label(merge_label);
}

spirv::Value TaskCodegen::generate_uadd_overflow(const spirv::Value &a, const spirv::Value &b, const std::string &tb) {
  std::vector<std::tuple<spirv::SType, std::string, size_t>> struct_components_;
  struct_components_.emplace_back(a.stype, "result", 0);
  struct_components_.emplace_back(a.stype, "carry", ir_->get_primitive_type_size(a.stype.dt));
  auto struct_type = ir_->create_struct_type(struct_components_);
  auto add_carry = ir_->make_value(spv::OpIAddCarry, struct_type, a, b);
  auto result = ir_->make_value(spv::OpCompositeExtract, a.stype, add_carry, 0);
  auto carry = ir_->make_value(spv::OpCompositeExtract, a.stype, add_carry, 1);
  generate_overflow_branch(carry, "Addition", tb);
  return result;
}

spirv::Value TaskCodegen::generate_usub_overflow(const spirv::Value &a, const spirv::Value &b, const std::string &tb) {
  std::vector<std::tuple<spirv::SType, std::string, size_t>> struct_components_;
  struct_components_.emplace_back(a.stype, "result", 0);
  struct_components_.emplace_back(a.stype, "borrow", ir_->get_primitive_type_size(a.stype.dt));
  auto struct_type = ir_->create_struct_type(struct_components_);
  auto add_carry = ir_->make_value(spv::OpISubBorrow, struct_type, a, b);
  auto result = ir_->make_value(spv::OpCompositeExtract, a.stype, add_carry, 0);
  auto borrow = ir_->make_value(spv::OpCompositeExtract, a.stype, add_carry, 1);
  generate_overflow_branch(borrow, "Subtraction", tb);
  return result;
}

spirv::Value TaskCodegen::generate_sadd_overflow(const spirv::Value &a, const spirv::Value &b, const std::string &tb) {
  // overflow iff (sign(a) == sign(b)) && (sign(a) != sign(result))
  auto result = ir_->make_value(spv::OpIAdd, a.stype, a, b);
  auto zero = ir_->int_immediate_number(a.stype, 0);
  auto a_sign = ir_->make_value(spv::OpSLessThan, ir_->bool_type(), a, zero);
  auto b_sign = ir_->make_value(spv::OpSLessThan, ir_->bool_type(), b, zero);
  auto r_sign = ir_->make_value(spv::OpSLessThan, ir_->bool_type(), result, zero);
  auto a_eq_b = ir_->make_value(spv::OpLogicalEqual, ir_->bool_type(), a_sign, b_sign);
  auto a_neq_r = ir_->make_value(spv::OpLogicalNotEqual, ir_->bool_type(), a_sign, r_sign);
  auto overflow = ir_->make_value(spv::OpLogicalAnd, ir_->bool_type(), a_eq_b, a_neq_r);
  generate_overflow_branch(overflow, "Addition", tb);
  return result;
}

spirv::Value TaskCodegen::generate_ssub_overflow(const spirv::Value &a, const spirv::Value &b, const std::string &tb) {
  // overflow iff (sign(a) != sign(b)) && (sign(a) != sign(result))
  auto result = ir_->make_value(spv::OpISub, a.stype, a, b);
  auto zero = ir_->int_immediate_number(a.stype, 0);
  auto a_sign = ir_->make_value(spv::OpSLessThan, ir_->bool_type(), a, zero);
  auto b_sign = ir_->make_value(spv::OpSLessThan, ir_->bool_type(), b, zero);
  auto r_sign = ir_->make_value(spv::OpSLessThan, ir_->bool_type(), result, zero);
  auto a_neq_b = ir_->make_value(spv::OpLogicalNotEqual, ir_->bool_type(), a_sign, b_sign);
  auto a_neq_r = ir_->make_value(spv::OpLogicalNotEqual, ir_->bool_type(), a_sign, r_sign);
  auto overflow = ir_->make_value(spv::OpLogicalAnd, ir_->bool_type(), a_neq_b, a_neq_r);
  generate_overflow_branch(overflow, "Subtraction", tb);
  return result;
}

spirv::Value TaskCodegen::generate_umul_overflow(const spirv::Value &a, const spirv::Value &b, const std::string &tb) {
  // overflow iff high bits != 0
  std::vector<std::tuple<spirv::SType, std::string, size_t>> struct_components_;
  struct_components_.emplace_back(a.stype, "low", 0);
  struct_components_.emplace_back(a.stype, "high", ir_->get_primitive_type_size(a.stype.dt));
  auto struct_type = ir_->create_struct_type(struct_components_);
  auto mul_ext = ir_->make_value(spv::OpUMulExtended, struct_type, a, b);
  auto low = ir_->make_value(spv::OpCompositeExtract, a.stype, mul_ext, 0);
  auto high = ir_->make_value(spv::OpCompositeExtract, a.stype, mul_ext, 1);
  generate_overflow_branch(high, "Multiplication", tb);
  return low;
}

spirv::Value TaskCodegen::generate_smul_overflow(const spirv::Value &a, const spirv::Value &b, const std::string &tb) {
  // overflow if high bits are not all sign bit (0 if positive, -1 if
  // negative) or the sign bit of the low bits is not the expected sign bit.
  std::vector<std::tuple<spirv::SType, std::string, size_t>> struct_components_;
  struct_components_.emplace_back(a.stype, "low", 0);
  struct_components_.emplace_back(a.stype, "high", ir_->get_primitive_type_size(a.stype.dt));
  auto struct_type = ir_->create_struct_type(struct_components_);
  auto mul_ext = ir_->make_value(spv::OpSMulExtended, struct_type, a, b);
  auto low = ir_->make_value(spv::OpCompositeExtract, a.stype, mul_ext, 0);
  auto high = ir_->make_value(spv::OpCompositeExtract, a.stype, mul_ext, 1);
  auto zero = ir_->int_immediate_number(a.stype, 0);
  auto minus_one = ir_->int_immediate_number(a.stype, -1);
  auto a_sign = ir_->make_value(spv::OpSLessThan, ir_->bool_type(), a, zero);
  auto b_sign = ir_->make_value(spv::OpSLessThan, ir_->bool_type(), b, zero);
  auto a_not_zero = ops_->ne(a, zero);
  auto b_not_zero = ops_->ne(b, zero);
  auto a_b_not_zero = ir_->make_value(spv::OpLogicalAnd, ir_->bool_type(), a_not_zero, b_not_zero);
  auto low_sign = ir_->make_value(spv::OpSLessThan, ir_->bool_type(), low, zero);
  auto expected_sign = ir_->make_value(spv::OpLogicalNotEqual, ir_->bool_type(), a_sign, b_sign);
  expected_sign = ir_->make_value(spv::OpLogicalAnd, ir_->bool_type(), expected_sign, a_b_not_zero);
  auto not_expected_sign = ops_->ne(low_sign, expected_sign);
  auto expected_high = ops_->select(expected_sign, minus_one, zero);
  auto not_expected_high = ops_->ne(high, expected_high);
  auto overflow = ir_->make_value(spv::OpLogicalOr, ir_->bool_type(), not_expected_high, not_expected_sign);
  generate_overflow_branch(overflow, "Multiplication", tb);
  return low;
}

spirv::Value TaskCodegen::generate_ushl_overflow(const spirv::Value &a, const spirv::Value &b, const std::string &tb) {
  // overflow iff a << b >> b != a
  auto result = ir_->make_value(spv::OpShiftLeftLogical, a.stype, a, b);
  auto restore = ir_->make_value(spv::OpShiftRightLogical, a.stype, result, b);
  auto overflow = ops_->ne(a, restore);
  generate_overflow_branch(overflow, "Shift left", tb);
  return result;
}

spirv::Value TaskCodegen::generate_sshl_overflow(const spirv::Value &a, const spirv::Value &b, const std::string &tb) {
  // overflow iff a << b >> b != a
  auto result = ir_->make_value(spv::OpShiftLeftLogical, a.stype, a, b);
  auto restore = ir_->make_value(spv::OpShiftRightArithmetic, a.stype, result, b);
  auto overflow = ops_->ne(a, restore);
  generate_overflow_branch(overflow, "Shift left", tb);
  return result;
}

void TaskCodegen::visit(BinaryOpStmt *bin) {
  const auto lhs_name = bin->lhs->raw_name();
  const auto rhs_name = bin->rhs->raw_name();
  const auto bin_name = bin->raw_name();
  const auto op_type = bin->op_type;

  // perf/spirv-vector: resolve the dst type through the vec-window resolver. For primitives this is
  // exactly `get_primitive_type`; for the exempt tensor classes it yields the OpTypeVector SType whose
  // `dt` is the component primitive, so every downstream `is_real/is_integral(dst_type.dt)` dispatch
  // in this visitor (incl. the arithmetic macros' builder helpers) behaves component-wise.
  const bool dst_is_vector = is_vec_value_tensor(bin->element_type()) || is_vec_bool_tensor(bin->element_type());
  spirv::SType dst_type = value_stype_for(*ir_, bin->element_type());
  spirv::Value lhs_value = ir_->query_value(lhs_name);
  spirv::Value rhs_value = ir_->query_value(rhs_name);
  spirv::Value bin_value = spirv::Value();

  QD_WARN_IF(lhs_value.stype.id != rhs_value.stype.id, "${} type {} != ${} type {}\n{}", lhs_name,
             lhs_value.stype.dt->to_string(), rhs_name, rhs_value.stype.dt->to_string(), bin->get_tb());

  // Vector pre-branch: component-wise compare / min / max / logical ops on OpTypeVector operands.
  // The scalar macro chain below hardcodes scalar-bool compare results (t_bool_) and consults
  // `is_real(bin->element_type())` on the TENSOR type (false), so vectors must be emitted here.
  // OpFOrd* / GLSLstd450 FMin/FMax / OpLogicalAnd are all component-wise per SPIR-V / GLSL.450.
  if (dst_is_vector) {
    // perf/metal-slotw: wide (>4-lane) chunked operands unroll every component-wise op per chunk -
    // the macro chain below and the single-OpTypeVector paths assume one vector SType.
    if (dst_type.flag == TypeKind::kStruct) {
      const bool result_is_bool = is_vec_bool_tensor(bin->element_type());
      const bool operands_are_bool = result_is_bool && !is_comparison(op_type);
      const uint32_t n = uint32_t(bin->element_type().ptr_removed()->cast<TensorType>()->get_num_elements());
      const std::vector<uint32_t> widths = wide_chunk_widths(n);
      const uint32_t nchunks = uint32_t(widths.size());
      std::vector<spirv::Value> result_chunks;
      for (uint32_t i = 0; i < nchunks; i++) {
        const uint32_t w = widths[i];
        spirv::Value lc = operands_are_bool ? wide_bool_chunk_extract(*ir_, lhs_value, w, i)
                                            : wide_chunk_extract(*ir_, lhs_value, w, i);
        spirv::Value rc = operands_are_bool ? wide_bool_chunk_extract(*ir_, rhs_value, w, i)
                                            : wide_chunk_extract(*ir_, rhs_value, w, i);
        // Operand chunks of a compare are f32; the result chunk is bool.
        spirv::Value out = spirv::Value();
        spirv::SType chunk_res_type =
            is_comparison(op_type) ? ir_->get_vector_type(ir_->bool_type(), w) : lc.stype;
        switch (op_type) {
          case BinaryOpType::cmp_lt:
            out = ir_->make_value(spv::OpFOrdLessThan, chunk_res_type, lc, rc);
            break;
          case BinaryOpType::cmp_le:
            out = ir_->make_value(spv::OpFOrdLessThanEqual, chunk_res_type, lc, rc);
            break;
          case BinaryOpType::cmp_gt:
            out = ir_->make_value(spv::OpFOrdGreaterThan, chunk_res_type, lc, rc);
            break;
          case BinaryOpType::cmp_ge:
            out = ir_->make_value(spv::OpFOrdGreaterThanEqual, chunk_res_type, lc, rc);
            break;
          case BinaryOpType::cmp_eq:
            out = ir_->make_value(spv::OpFOrdEqual, chunk_res_type, lc, rc);
            break;
          case BinaryOpType::cmp_ne:
            out = ir_->make_value(spv::OpFOrdNotEqual, chunk_res_type, lc, rc);
            break;
          case BinaryOpType::min:
            out = ir_->call_glsl450(lc.stype, GLSLstd450FMin, lc, rc);
            break;
          case BinaryOpType::max:
            out = ir_->call_glsl450(lc.stype, GLSLstd450FMax, lc, rc);
            break;
          case BinaryOpType::add:
            out = ops_->add(lc, rc);
            break;
          case BinaryOpType::sub:
            out = ops_->sub(lc, rc);
            break;
          case BinaryOpType::mul:
            out = ops_->mul(lc, rc);
            break;
          case BinaryOpType::div:
          case BinaryOpType::truediv:
            out = ops_->div(lc, rc);
            break;
          case BinaryOpType::logical_and:
            out = ir_->make_value(spv::OpLogicalAnd, lc.stype, lc, rc);
            break;
          case BinaryOpType::logical_or:
            out = ir_->make_value(spv::OpLogicalOr, lc.stype, lc, rc);
            break;
          default:
            QD_ERROR_IF(true, "SPIR-V codegen: wide vec-exempt BinaryOp op_type {} is not implemented.",
                        int(op_type));
            break;
        }
        result_chunks.push_back(out);
      }
      ir_->register_value(bin_name, wide_chunk_construct(*ir_, result_chunks));
      return;
    }
    auto make_vec_cmp = [&](spv::Op op) {
      spirv::SType bool_vec = ir_->get_vector_type(ir_->bool_type(), dst_type.vector_width);
      return ir_->make_value(op, bool_vec, lhs_value, rhs_value);
    };
    if (op_type == BinaryOpType::cmp_lt) {
      bin_value = make_vec_cmp(spv::OpFOrdLessThan);
    } else if (op_type == BinaryOpType::cmp_le) {
      bin_value = make_vec_cmp(spv::OpFOrdLessThanEqual);
    } else if (op_type == BinaryOpType::cmp_gt) {
      bin_value = make_vec_cmp(spv::OpFOrdGreaterThan);
    } else if (op_type == BinaryOpType::cmp_ge) {
      bin_value = make_vec_cmp(spv::OpFOrdGreaterThanEqual);
    } else if (op_type == BinaryOpType::cmp_eq) {
      bin_value = make_vec_cmp(spv::OpFOrdEqual);
    } else if (op_type == BinaryOpType::cmp_ne) {
      bin_value = make_vec_cmp(spv::OpFOrdNotEqual);
    } else if (op_type == BinaryOpType::min) {
      bin_value = ir_->call_glsl450(dst_type, GLSLstd450FMin, lhs_value, rhs_value);
    } else if (op_type == BinaryOpType::max) {
      bin_value = ir_->call_glsl450(dst_type, GLSLstd450FMax, lhs_value, rhs_value);
    } else if (op_type == BinaryOpType::logical_and && is_vec_bool_tensor(bin->element_type())) {
      bin_value = ir_->make_value(spv::OpLogicalAnd, dst_type, lhs_value, rhs_value);
    } else if (op_type == BinaryOpType::logical_or && is_vec_bool_tensor(bin->element_type())) {
      bin_value = ir_->make_value(spv::OpLogicalOr, dst_type, lhs_value, rhs_value);
    }
    if (bin_value.id != 0) {
      ir_->register_value(bin_name, bin_value);
      return;
    }
    // add/sub/mul/div (and the scalar-cond select path in visit(TernaryOpStmt)) fall through to the
    // macro chain below, which works on vector operands because dst_type.dt is the f32 component.
  }

  bool debug = caps_->get(DeviceCapability::spirv_has_non_semantic_info);

  if (debug && op_type == BinaryOpType::add && is_integral(dst_type.dt)) {
    if (is_unsigned(dst_type.dt)) {
      bin_value = generate_uadd_overflow(lhs_value, rhs_value, bin->get_tb());
    } else {
      bin_value = generate_sadd_overflow(lhs_value, rhs_value, bin->get_tb());
    }
    bin_value = ops_->cast(dst_type, bin_value);
  } else if (debug && op_type == BinaryOpType::sub && is_integral(dst_type.dt)) {
    if (is_unsigned(dst_type.dt)) {
      bin_value = generate_usub_overflow(lhs_value, rhs_value, bin->get_tb());
    } else {
      bin_value = generate_ssub_overflow(lhs_value, rhs_value, bin->get_tb());
    }
    bin_value = ops_->cast(dst_type, bin_value);
  } else if (debug && op_type == BinaryOpType::mul && is_integral(dst_type.dt)) {
    if (is_unsigned(dst_type.dt)) {
      bin_value = generate_umul_overflow(lhs_value, rhs_value, bin->get_tb());
    } else {
      bin_value = generate_smul_overflow(lhs_value, rhs_value, bin->get_tb());
    }
    bin_value = ops_->cast(dst_type, bin_value);
  }
#define BINARY_OP_TO_SPIRV_ARTHIMATIC(op, func)   \
  else if (op_type == BinaryOpType::op) {         \
    bin_value = ops_->func(lhs_value, rhs_value); \
    bin_value = ops_->cast(dst_type, bin_value);  \
  }

  BINARY_OP_TO_SPIRV_ARTHIMATIC(add, add)
  BINARY_OP_TO_SPIRV_ARTHIMATIC(sub, sub)
  BINARY_OP_TO_SPIRV_ARTHIMATIC(mul, mul)
  BINARY_OP_TO_SPIRV_ARTHIMATIC(div, div)
  BINARY_OP_TO_SPIRV_ARTHIMATIC(mod, mod)
#undef BINARY_OP_TO_SPIRV_ARTHIMATIC

#define BINARY_OP_TO_SPIRV_BITWISE(op, sym)                                \
  else if (op_type == BinaryOpType::op) {                                  \
    bin_value = ir_->make_value(spv::sym, dst_type, lhs_value, rhs_value); \
  }

  else if (debug && op_type == BinaryOpType::bit_shl) {
    if (is_unsigned(dst_type.dt)) {
      bin_value = generate_ushl_overflow(lhs_value, rhs_value, bin->get_tb());
    } else {
      bin_value = generate_sshl_overflow(lhs_value, rhs_value, bin->get_tb());
    }
  }
  BINARY_OP_TO_SPIRV_BITWISE(bit_and, OpBitwiseAnd)
  BINARY_OP_TO_SPIRV_BITWISE(bit_or, OpBitwiseOr)
  BINARY_OP_TO_SPIRV_BITWISE(bit_xor, OpBitwiseXor)
  BINARY_OP_TO_SPIRV_BITWISE(bit_shl, OpShiftLeftLogical)
  // NOTE: `OpShiftRightArithmetic` will treat the first bit as sign bit even
  // it's the unsigned type
  else if (op_type == BinaryOpType::bit_sar) {
    bin_value = ir_->make_value(is_unsigned(dst_type.dt) ? spv::OpShiftRightLogical : spv::OpShiftRightArithmetic,
                                dst_type, lhs_value, rhs_value);
  }
#undef BINARY_OP_TO_SPIRV_BITWISE

#define BINARY_OP_TO_SPIRV_LOGICAL(op, func)      \
  else if (op_type == BinaryOpType::op) {         \
    bin_value = ops_->func(lhs_value, rhs_value); \
    bin_value = ops_->cast(dst_type, bin_value);  \
  }

  BINARY_OP_TO_SPIRV_LOGICAL(cmp_lt, lt)
  BINARY_OP_TO_SPIRV_LOGICAL(cmp_le, le)
  BINARY_OP_TO_SPIRV_LOGICAL(cmp_gt, gt)
  BINARY_OP_TO_SPIRV_LOGICAL(cmp_ge, ge)
  BINARY_OP_TO_SPIRV_LOGICAL(cmp_eq, eq)
  BINARY_OP_TO_SPIRV_LOGICAL(cmp_ne, ne)
  BINARY_OP_TO_SPIRV_LOGICAL(logical_and, logical_and)
  BINARY_OP_TO_SPIRV_LOGICAL(logical_or, logical_or)
#undef BINARY_OP_TO_SPIRV_LOGICAL

#define FLOAT_BINARY_OP_TO_SPIRV_FLOAT_FUNC(op, instruction, instruction_id, max_bits)                            \
  else if (op_type == BinaryOpType::op) {                                                                         \
    const uint32_t instruction = instruction_id;                                                                  \
    if (is_real(bin->element_type())) {                                                                           \
      if (data_type_bits(bin->element_type()) > max_bits) {                                                       \
        QD_ERROR("[glsl450] the operand type of instruction {}({}) must <= {}bits", #instruction, instruction_id, \
                 max_bits);                                                                                       \
      }                                                                                                           \
      bin_value = ir_->call_glsl450(dst_type, instruction, lhs_value, rhs_value);                                 \
    } else {                                                                                                      \
      QD_NOT_IMPLEMENTED                                                                                          \
    }                                                                                                             \
  }

  FLOAT_BINARY_OP_TO_SPIRV_FLOAT_FUNC(atan2, Atan2, 25, 32)
  FLOAT_BINARY_OP_TO_SPIRV_FLOAT_FUNC(pow, Pow, 26, 32)
#undef FLOAT_BINARY_OP_TO_SPIRV_FLOAT_FUNC

#define BINARY_OP_TO_SPIRV_FUNC(op, S_inst, S_inst_id, U_inst, U_inst_id, F_inst, F_inst_id) \
  else if (op_type == BinaryOpType::op) {                                                    \
    const uint32_t S_inst = S_inst_id;                                                       \
    const uint32_t U_inst = U_inst_id;                                                       \
    const uint32_t F_inst = F_inst_id;                                                       \
    const auto dst_dt = bin->element_type();                                                 \
    if (is_integral(dst_dt)) {                                                               \
      if (is_signed(dst_dt)) {                                                               \
        bin_value = ir_->call_glsl450(dst_type, S_inst, lhs_value, rhs_value);               \
      } else {                                                                               \
        bin_value = ir_->call_glsl450(dst_type, U_inst, lhs_value, rhs_value);               \
      }                                                                                      \
    } else if (is_real(dst_dt)) {                                                            \
      bin_value = ir_->call_glsl450(dst_type, F_inst, lhs_value, rhs_value);                 \
    } else {                                                                                 \
      QD_NOT_IMPLEMENTED                                                                     \
    }                                                                                        \
  }

  BINARY_OP_TO_SPIRV_FUNC(min, SMin, 39, UMin, 38, FMin, 37)
  BINARY_OP_TO_SPIRV_FUNC(max, SMax, 42, UMax, 41, FMax, 40)
#undef BINARY_OP_TO_SPIRV_FUNC
  else if (op_type == BinaryOpType::truediv) {
    lhs_value = ops_->cast(dst_type, lhs_value);
    rhs_value = ops_->cast(dst_type, rhs_value);
    bin_value = ops_->div(lhs_value, rhs_value);
  }
  else {QD_NOT_IMPLEMENTED} ir_->register_value(bin_name, bin_value);
}

void TaskCodegen::visit(TernaryOpStmt *tri) {
  QD_ASSERT(tri->op_type == TernaryOpType::select);
  spirv::Value op1 = ir_->query_value(tri->op1->raw_name());
  spirv::Value op2 = ir_->query_value(tri->op2->raw_name());
  spirv::Value op3 = ir_->query_value(tri->op3->raw_name());
  // perf/spirv-vector: vector select. OpSelect accepts a vector-bool cond natively (SPIR-V 3.37:
  // "Condition must be a scalar or vector of boolean type"); a scalar bool cond over vector arms is
  // broadcast with OpCompositeConstruct, mirroring CPU's CreateVectorSplat(<n x i1>).
  const bool arms_are_vector =
      op2.stype.flag == TypeKind::kVector && op3.stype.flag == TypeKind::kVector && op2.stype.id == op3.stype.id;
  // perf/metal-slotw: wide (>4-lane) chunked arms - OpSelect does not exist on structs, so the
  // select unrolls per chunk (cond chunk when the cond is itself a wide compare result, splatted
  // per chunk when the cond is a scalar bool).
  const bool arms_are_wide =
      op2.stype.flag == TypeKind::kStruct && op3.stype.flag == TypeKind::kStruct && op2.stype.id == op3.stype.id;
  if (arms_are_wide) {
    const uint32_t n = uint32_t(tri->element_type().ptr_removed()->cast<TensorType>()->get_num_elements());
    const std::vector<uint32_t> widths = wide_chunk_widths(n);
    std::vector<spirv::Value> out_chunks;
    for (uint32_t i = 0; i < widths.size(); i++) {
      const uint32_t w = widths[i];
      spirv::Value a = wide_chunk_extract(*ir_, op2, w, i);
      spirv::Value b = wide_chunk_extract(*ir_, op3, w, i);
      spirv::Value cond;
      if (op1.stype.flag == TypeKind::kStruct) {
        cond = wide_bool_chunk_extract(*ir_, op1, w, i);
      } else {
        QD_ASSERT(op1.stype.id == ir_->bool_type().id);
        spirv::SType cond_vec_type = ir_->get_vector_type(ir_->bool_type(), w);
        cond = ir_->composite_construct(cond_vec_type, std::vector<spirv::Value>(w, op1));
      }
      out_chunks.push_back(ir_->make_value(spv::OpSelect, a.stype, cond, a, b));
    }
    ir_->register_value(tri->raw_name(), wide_chunk_construct(*ir_, out_chunks));
    return;
  }
  if (arms_are_vector && op1.stype.flag == TypeKind::kVector && op1.stype.vector_width == op2.stype.vector_width) {
    spirv::Value tri_val = ir_->make_value(spv::OpSelect, op2.stype, op1, op2, op3);
    ir_->register_value(tri->raw_name(), tri_val);
    return;
  }
  if (arms_are_vector && op1.stype.id == ir_->bool_type().id) {
    std::vector<spirv::Value> cond_lanes(op2.stype.vector_width, op1);
    spirv::Value cond_vec = ir_->composite_construct(ir_->get_vector_type(ir_->bool_type(), op2.stype.vector_width),
                                                     cond_lanes);
    spirv::Value tri_val = ir_->make_value(spv::OpSelect, op2.stype, cond_vec, op2, op3);
    ir_->register_value(tri->raw_name(), tri_val);
    return;
  }
  spirv::Value tri_val = ops_->cast(ir_->get_primitive_type(tri->element_type()),
                                    ops_->select(ops_->cast(ir_->bool_type(), op1), op2, op3));
  ir_->register_value(tri->raw_name(), tri_val);
}

inline bool TaskCodegen::ends_with(std::string const &value, std::string const &ending) {
  if (ending.size() > value.size())
    return false;
  return std::equal(ending.rbegin(), ending.rend(), value.rbegin());
}

void TaskCodegen::visit(InternalFuncStmt *stmt) {
  spirv::Value val;

  // Note: the SPIR-V-only `subgroupAdd` / `subgroupMul` / `subgroupMin` / `subgroupMax` / `subgroupAnd` /
  // `subgroupOr` / `subgroupXor` reductions have been removed.  Likewise the
  // `subgroupInclusive{Add,Mul,Min,Max,And,Or,Xor}` ops are gone: all seven are implemented as portable ``@qd.func``
  // Hillis-Steele scans over `subgroupShuffleUp` in Python, so the SPIR-V codegen branch and the matching internal-op
  // registrations have been removed.  An ``InternalFuncStmt`` carrying one of those removed names would fall through
  // the dispatcher below and hit the final ``QD_ERROR``, surfacing the mismatch instead of registering a
  // default-constructed ``spirv::Value`` and producing invalid SPIR-V at run time.

  const std::unordered_set<std::string> shuffle_ops{"subgroupShuffleDown", "subgroupShuffleUp", "subgroupShuffle"};

  if (stmt->func_name == "composite_extract_0") {
    val = ir_->make_value(spv::OpCompositeExtract, ir_->f32_type(), ir_->query_value(stmt->args[0]->raw_name()), 0);
  } else if (stmt->func_name == "composite_extract_1") {
    val = ir_->make_value(spv::OpCompositeExtract, ir_->f32_type(), ir_->query_value(stmt->args[0]->raw_name()), 1);
  } else if (stmt->func_name == "composite_extract_2") {
    val = ir_->make_value(spv::OpCompositeExtract, ir_->f32_type(), ir_->query_value(stmt->args[0]->raw_name()), 2);
  } else if (stmt->func_name == "composite_extract_3") {
    val = ir_->make_value(spv::OpCompositeExtract, ir_->f32_type(), ir_->query_value(stmt->args[0]->raw_name()), 3);
  } else if (stmt->func_name == "workgroupBarrier") {
    ir_->make_inst(spv::OpControlBarrier, ir_->int_immediate_number(ir_->i32_type(), spv::ScopeWorkgroup),
                   ir_->int_immediate_number(ir_->i32_type(), spv::ScopeWorkgroup),
                   ir_->int_immediate_number(ir_->i32_type(), spv::MemorySemanticsWorkgroupMemoryMask |
                                                                  spv::MemorySemanticsAcquireReleaseMask));
    val = ir_->const_i32_zero_;
  } else if (stmt->func_name == "workgroupId") {
    val = ops_->cast(ir_->i32_type(), ops_->get_work_group_id(0));
  } else if (stmt->func_name == "localInvocationId") {
    val = ops_->cast(ir_->i32_type(), ops_->get_local_invocation_id(0));
  } else if (stmt->func_name == "globalInvocationId") {
    val = ops_->cast(ir_->i32_type(), ops_->get_global_invocation_id(0));
  } else if (stmt->func_name == "workgroupMemoryBarrier") {
    ir_->make_inst(spv::OpMemoryBarrier, ir_->int_immediate_number(ir_->i32_type(), spv::ScopeWorkgroup),
                   ir_->int_immediate_number(ir_->i32_type(), spv::MemorySemanticsWorkgroupMemoryMask |
                                                                  spv::MemorySemanticsAcquireReleaseMask));
    val = ir_->const_i32_zero_;
  } else if (stmt->func_name == "gridMemoryBarrier") {
    // Device-scope memory fence (orders memory ops across the entire grid). On Vulkan this lowers to an
    // `OpMemoryBarrier(ScopeDevice, ...)` with acquire-release semantics on workgroup + uniform (= storage-buffer in
    // Vulkan's mapping) memory; that is sufficient for the canonical use cases (decoupled look-back scan, inter-block
    // flag publishing). MoltenVK translates this to MSL `atomic_thread_fence(metal::memory_scope_device)` (MSL 2.0+,
    // macOS 10.13+ / iOS 11+); on pre-A11 Apple GPUs / very old macOS Intel GPUs the cross-workgroup ordering
    // guarantees are weaker and users should validate empirically.
    ir_->make_inst(spv::OpMemoryBarrier, ir_->int_immediate_number(ir_->i32_type(), spv::ScopeDevice),
                   ir_->int_immediate_number(ir_->i32_type(), spv::MemorySemanticsUniformMemoryMask |
                                                                  spv::MemorySemanticsWorkgroupMemoryMask |
                                                                  spv::MemorySemanticsAcquireReleaseMask));
    val = ir_->const_i32_zero_;
  } else if (stmt->func_name == "subgroupElect") {
    val = ir_->make_value(spv::OpGroupNonUniformElect, ir_->bool_type(),
                          ir_->int_immediate_number(ir_->i32_type(), spv::ScopeSubgroup));
    val = ops_->cast(ir_->i32_type(), val);
  } else if (stmt->func_name == "subgroupBarrier") {
    ir_->make_inst(spv::OpControlBarrier, ir_->int_immediate_number(ir_->i32_type(), spv::ScopeSubgroup),
                   ir_->int_immediate_number(ir_->i32_type(), spv::ScopeSubgroup), ir_->const_i32_zero_);
    val = ir_->const_i32_zero_;
  } else if (stmt->func_name == "subgroupMemoryBarrier") {
    // The Memory Semantics operand of OpMemoryBarrier must include both an ordering bit (Acquire / Release /
    // AcquireRelease / SequentiallyConsistent) and at least one storage class (UniformMemory / WorkgroupMemory /
    // ImageMemory / ...).  The previous emission used 0 for Semantics, which is invalid SPIR-V and behaves as a no-op
    // on drivers that accept it.  Match the pattern used for `workgroupMemoryBarrier` above: AcquireRelease with the
    // storage classes Quadrants kernels actually touch (uniform buffers + workgroup-shared memory).
    ir_->make_inst(spv::OpMemoryBarrier, ir_->int_immediate_number(ir_->i32_type(), spv::ScopeSubgroup),
                   ir_->int_immediate_number(ir_->i32_type(), spv::MemorySemanticsUniformMemoryMask |
                                                                  spv::MemorySemanticsWorkgroupMemoryMask |
                                                                  spv::MemorySemanticsAcquireReleaseMask));
    val = ir_->const_i32_zero_;
  } else if (stmt->func_name == "subgroupInvocationId") {
    val = ops_->cast(ir_->i32_type(), ops_->get_subgroup_invocation_id());
  } else if (stmt->func_name == "subgroupBroadcast") {
    auto value = ir_->query_value(stmt->args[0]->raw_name());
    auto index = ir_->query_value(stmt->args[1]->raw_name());
    val = ir_->make_value(spv::OpGroupNonUniformBroadcast, value.stype,
                          ir_->int_immediate_number(ir_->i32_type(), spv::ScopeSubgroup), value, index);
  } else if (stmt->func_name == "subgroupBallotU32") {
    // ``OpGroupNonUniformBallot`` produces a uvec4 of 128 ballot bits.  Component 0 covers lanes 0..31, which is
    // exactly what the ``u32`` ballot form ( ``ballot_first_n``) advertises; lanes 32..63 (on wave64 backends) are not
    // represented in the u32 result, matching the AMDGPU / CUDA u32 forms.
    auto predicate = ir_->query_value(stmt->args[0]->raw_name());
    auto pred_bool =
        ir_->make_value(spv::OpINotEqual, ir_->bool_type(), predicate, ir_->int_immediate_number(ir_->i32_type(), 0));
    auto ballot_vec = ir_->make_value(spv::OpGroupNonUniformBallot, ir_->v4_u32_type(),
                                      ir_->int_immediate_number(ir_->i32_type(), spv::ScopeSubgroup), pred_bool);
    val = ir_->make_value(spv::OpCompositeExtract, ir_->u32_type(), ballot_vec, 0);
  } else if (stmt->func_name == "subgroupBallotU64") {
    // For the full-subgroup u64 form we extract components 0 and 1 (lanes 0..31 and 32..63 respectively) and pack
    // them into a single u64: ``u64(hi) << 32 | u64(lo)``.  On wave32 component 1 is naturally zero (no lanes 32+
    // exist), so the high half of the result is zero and the API is uniform across wavefront modes.
    auto predicate = ir_->query_value(stmt->args[0]->raw_name());
    auto pred_bool =
        ir_->make_value(spv::OpINotEqual, ir_->bool_type(), predicate, ir_->int_immediate_number(ir_->i32_type(), 0));
    auto ballot_vec = ir_->make_value(spv::OpGroupNonUniformBallot, ir_->v4_u32_type(),
                                      ir_->int_immediate_number(ir_->i32_type(), spv::ScopeSubgroup), pred_bool);
    auto lo = ir_->make_value(spv::OpCompositeExtract, ir_->u32_type(), ballot_vec, 0);
    auto hi = ir_->make_value(spv::OpCompositeExtract, ir_->u32_type(), ballot_vec, 1);
    auto lo64 = ops_->cast(ir_->u64_type(), lo);
    auto hi64 = ops_->cast(ir_->u64_type(), hi);
    auto shift = ir_->uint_immediate_number(ir_->u64_type(), 32u);
    auto hi_shifted = ir_->make_value(spv::OpShiftLeftLogical, ir_->u64_type(), hi64, shift);
    val = ir_->make_value(spv::OpBitwiseOr, ir_->u64_type(), lo64, hi_shifted);
  } else if (shuffle_ops.find(stmt->func_name) != shuffle_ops.end()) {
    auto arg0 = ir_->query_value(stmt->args[0]->raw_name());
    auto arg1 = ir_->query_value(stmt->args[1]->raw_name());
    auto stype = ir_->get_primitive_type(stmt->args[0]->ret_type);
    spv::Op spv_op;

    if (ends_with(stmt->func_name, "Down")) {
      spv_op = spv::OpGroupNonUniformShuffleDown;
    } else if (ends_with(stmt->func_name, "Up")) {
      spv_op = spv::OpGroupNonUniformShuffleUp;
    } else if (ends_with(stmt->func_name, "Shuffle")) {
      spv_op = spv::OpGroupNonUniformShuffle;
    } else {
      QD_ERROR("Unsupported operation: {}", stmt->func_name);
    }

    val = ir_->make_value(spv_op, stype, ir_->int_immediate_number(ir_->i32_type(), spv::ScopeSubgroup), arg0, arg1);
  } else if (stmt->func_name == "spirv_clock_i64") {
    // OpReadClockKHR returns a 64-bit unsigned integer
    // Scope: Device (1) for device-wide clock
    if (caps_->get(DeviceCapability::spirv_has_shader_clock) && caps_->get(DeviceCapability::spirv_has_int64)) {
      spirv::Value clock_val = ir_->make_value(spv::OpReadClockKHR, ir_->u64_type(),
                                               ir_->uint_immediate_number(ir_->u32_type(), spv::ScopeDevice));
      // Cast u64 to i64 as the return type is i64
      val = ir_->make_value(spv::OpBitcast, ir_->i64_type(), clock_val);
    } else {
      // Return 0 if shader clock is not supported
      val = ir_->int_immediate_number(ir_->i64_type(), 0);
    }
  } else {
    QD_ERROR("Unsupported InternalFuncStmt for SPIR-V codegen: {}", stmt->func_name);
  }
  ir_->register_value(stmt->raw_name(), val);
}

void TaskCodegen::visit(AtomicOpStmt *stmt) {
  const auto dt = stmt->dest->element_type().ptr_removed();

  spirv::Value data = ir_->query_value(stmt->val->raw_name());
  spirv::Value val;
  bool use_subgroup_reduction = false;

  if (stmt->is_reduction && caps_->get(DeviceCapability::spirv_has_subgroup_arithmetic)) {
    spv::Op atomic_op = spv::OpNop;
    bool negation = false;
    if (is_integral(dt)) {
      if (stmt->op_type == AtomicOpType::add) {
        atomic_op = spv::OpGroupIAdd;
      } else if (stmt->op_type == AtomicOpType::sub) {
        atomic_op = spv::OpGroupIAdd;
        negation = true;
      } else if (stmt->op_type == AtomicOpType::min) {
        atomic_op = is_signed(dt) ? spv::OpGroupSMin : spv::OpGroupUMin;
      } else if (stmt->op_type == AtomicOpType::max) {
        atomic_op = is_signed(dt) ? spv::OpGroupSMax : spv::OpGroupUMax;
      }
    } else if (is_real(dt)) {
      if (stmt->op_type == AtomicOpType::add) {
        atomic_op = spv::OpGroupFAdd;
      } else if (stmt->op_type == AtomicOpType::sub) {
        atomic_op = spv::OpGroupFAdd;
        negation = true;
      } else if (stmt->op_type == AtomicOpType::min) {
        atomic_op = spv::OpGroupFMin;
      } else if (stmt->op_type == AtomicOpType::max) {
        atomic_op = spv::OpGroupFMax;
      }
    }

    if (atomic_op != spv::OpNop) {
      spirv::Value scope_subgroup = ir_->int_immediate_number(ir_->i32_type(), 3);
      spirv::Value operation_reduce = ir_->const_i32_zero_;
      if (negation) {
        if (is_integral(dt)) {
          data = ir_->make_value(spv::OpSNegate, data.stype, data);
        } else {
          data = ir_->make_value(spv::OpFNegate, data.stype, data);
        }
      }
      data = ir_->make_value(atomic_op, ir_->get_primitive_type(dt), scope_subgroup, operation_reduce, data);
      val = data;
      use_subgroup_reduction = true;
    }
  }

  spirv::Label then_label;
  spirv::Label merge_label;

  if (use_subgroup_reduction) {
    spirv::Value subgroup_id = ops_->get_subgroup_invocation_id();
    spirv::Value cond = ir_->make_value(spv::OpIEqual, ir_->bool_type(), subgroup_id, ir_->const_i32_zero_);

    then_label = ir_->new_label();
    merge_label = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, merge_label, spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, cond, then_label, merge_label);
    ir_->start_label(then_label);
  }

  spirv::Value addr_ptr;
  spirv::Value dest_val = ir_->query_value(stmt->dest->raw_name());
  // Shared arrays already have a pointer from OpAccessChain (dest_is_ptr=true).
  // at_buffer() looks up ptr_to_buffers_ to find the StorageBuffer and compute
  // a byte offset - shared/workgroup arrays aren't in ptr_to_buffers_, so
  // at_buffer() would fail on them.
  const bool dest_is_ptr = dest_val.stype.flag == TypeKind::kPtr;
  // The native-add branches originally called at_buffer() directly, but shared
  // arrays can now reach this path, so all branches need the dest_is_ptr guard.
  if (dt->is_primitive(PrimitiveTypeID::f64)) {
    if (caps_->get(DeviceCapability::spirv_has_atomic_float64_add) && stmt->op_type == AtomicOpType::add) {
      addr_ptr = dest_is_ptr ? dest_val : at_buffer(stmt->dest, dt);
    } else {
      addr_ptr = dest_is_ptr ? dest_val : at_buffer(stmt->dest, ir_->get_quadrants_uint_type(dt));
    }
  } else if (dt->is_primitive(PrimitiveTypeID::f32)) {
    if (caps_->get(DeviceCapability::spirv_has_atomic_float_add) && stmt->op_type == AtomicOpType::add) {
      addr_ptr = dest_is_ptr ? dest_val : at_buffer(stmt->dest, dt);
    } else {
      addr_ptr = dest_is_ptr ? dest_val : at_buffer(stmt->dest, ir_->get_quadrants_uint_type(dt));
    }
  } else if (dt->is_primitive(PrimitiveTypeID::f16)) {
    // f16 needs the same uint-typed pointer as f32/f64 for the CAS path.
    // Without this, at_buffer returns pointer-to-f16 but the CAS loop uses
    // OpAtomicLoad(u16, ...) causing a SPIR-V type mismatch.
    if (caps_->get(DeviceCapability::spirv_has_atomic_float16_add) && stmt->op_type == AtomicOpType::add) {
      addr_ptr = dest_is_ptr ? dest_val : at_buffer(stmt->dest, dt);
    } else {
      addr_ptr = dest_is_ptr ? dest_val : at_buffer(stmt->dest, ir_->get_quadrants_uint_type(dt));
    }
  } else {
    addr_ptr = dest_is_ptr ? dest_val : at_buffer(stmt->dest, dt);
  }

  auto ret_type = ir_->get_primitive_type(dt);

  if (is_real(dt)) {
    // Only initialized for add (the only op with native float atomic support).
    // Safe: use_native_atomics is only true when op_type == add.
    spv::Op atomic_fp_op = spv::OpNop;
    if (stmt->op_type == AtomicOpType::add) {
      atomic_fp_op = spv::OpAtomicFAddEXT;
    }

    bool use_native_atomics = false;

    if (dt->is_primitive(PrimitiveTypeID::f64)) {
      if (caps_->get(DeviceCapability::spirv_has_atomic_float64_add) && stmt->op_type == AtomicOpType::add) {
        use_native_atomics = true;
      }
    } else if (dt->is_primitive(PrimitiveTypeID::f32)) {
      if (caps_->get(DeviceCapability::spirv_has_atomic_float_add) && stmt->op_type == AtomicOpType::add) {
        use_native_atomics = true;
      }
    } else if (dt->is_primitive(PrimitiveTypeID::f16)) {
      if (caps_->get(DeviceCapability::spirv_has_atomic_float16_add) && stmt->op_type == AtomicOpType::add) {
        use_native_atomics = true;
      }
    }
    // The checks above use buffer capabilities. For shared pointers, override
    // with shared capabilities (buffer and shared support are independent).
    if (dest_is_ptr && stmt->op_type == AtomicOpType::add) {
      use_native_atomics = has_native_float_atomic_add(*caps_, dt, true);
    }
    // Uint-retyped shared arrays have a uint pointer - native float atomics
    // would produce invalid SPIR-V on them.
    if (uint_backed_shared_float_ptr_stmts_.count(stmt->dest)) {
      use_native_atomics = false;
    }

    if (stmt->op_type == AtomicOpType::xchg && !dest_is_ptr && !dt->is_primitive(PrimitiveTypeID::f16)) {
      // Float xchg: route through OpAtomicExchange on the uint-backed buffer pointer (already established by
      // the addr_ptr block above when no native float-atomic-add cap is in play). OpAtomicExchange supports
      // float operands per the SPIR-V spec, but going through uint avoids any spirv_has_atomic_float_* cap
      // dependency and works on every backend (including MoltenVK / spirv-cross-msl on Apple Silicon).
      // Shared (workgroup) float xchg and f16 xchg are not yet covered -- they would need uint-backing
      // analogous to the add CAS path; out of scope for the initial xchg landing.
      auto uint_dt = ir_->get_quadrants_uint_type(dt);
      auto uint_ret_type = ir_->get_primitive_type(uint_dt);
      auto uint_data = ir_->make_value(spv::OpBitcast, uint_ret_type, data);
      val = ir_->make_value(spv::OpAtomicExchange, uint_ret_type, addr_ptr,
                            /*scope=*/ir_->const_i32_one_,
                            /*semantics=*/ir_->const_i32_zero_, uint_data);
      val = ir_->make_value(spv::OpBitcast, ret_type, val);
    } else if (use_native_atomics) {
      val = ir_->make_value(atomic_fp_op, ir_->get_primitive_type(dt), addr_ptr,
                            /*scope=*/ir_->const_i32_one_,
                            /*semantics=*/ir_->const_i32_zero_, data);
    } else if (dest_is_ptr) {
      // Shared float arrays use uint-backed CAS (width-aware for f16->u32).
      // Integer shared atomics don't need this - they use native OpAtomicIAdd
      // etc. directly on the shared pointer.
      QD_ASSERT_INFO(stmt->op_type != AtomicOpType::xchg,
                     "atomic_exchange on shared (workgroup) float arrays is not yet implemented for SPIR-V; would "
                     "need uint-backing analogous to the shared float-add CAS path");
      val = shared_float_atomic(*ir_, *ops_, stmt->op_type, addr_ptr, data, dt);
    } else {
      // Global f16 xchg falls through here because the uint-bitcast xchg branch above explicitly excludes f16
      // (it would need a width-mismatched bitcast, same as the f16 atomic-add CAS path). float_atomic itself has
      // no xchg case and would otherwise abort with a generic QD_NOT_IMPLEMENTED -- promote to a clearer message.
      QD_ASSERT_INFO(stmt->op_type != AtomicOpType::xchg,
                     "atomic_exchange on f16 (global memory) is not yet implemented for SPIR-V; would need a "
                     "width-mismatched uint-backed bitcast analogous to the f16 atomic-add CAS path");
      val = ops_->float_atomic(stmt->op_type, addr_ptr, data, dt);
    }
  } else if (is_integral(dt)) {
    if (stmt->op_type == AtomicOpType::cas) {
      // OpAtomicCompareExchange takes (scope, sem_eq, sem_neq, value, comparator) and returns the value
      // originally at `addr_ptr`. We surface that prior value to the user; success is recovered with
      // `(returned == expected)`. Matches CUDA atomicCAS semantics. Uses Relaxed semantics like every other
      // atomic op in this file - if surrounding-memory ordering is needed, the user pairs the CAS with
      // qd.simt.block.mem_fence() / qd.simt.grid.mem_fence() the same way they would for atomic_add.
      QD_ASSERT(stmt->expected != nullptr);
      spirv::Value expected_val = ir_->query_value(stmt->expected->raw_name());
      val = ir_->make_value(spv::OpAtomicCompareExchange, ret_type, addr_ptr,
                            /*scope=*/ir_->const_i32_one_,
                            /*semantics if equal=*/ir_->const_i32_zero_,
                            /*semantics if unequal=*/ir_->const_i32_zero_, data, expected_val);
      ir_->register_value(stmt->raw_name(), val);
      return;
    }
    bool use_native_atomics = false;
    spv::Op op;
    if (stmt->op_type == AtomicOpType::add) {
      op = spv::OpAtomicIAdd;
      use_native_atomics = true;
    } else if (stmt->op_type == AtomicOpType::sub) {
      op = spv::OpAtomicISub;
      use_native_atomics = true;
    } else if (stmt->op_type == AtomicOpType::mul) {
      // dest_is_ptr guard needed here too - at_buffer would crash on shared
      // integer arrays (same reason as the float branches above).
      addr_ptr = dest_is_ptr ? dest_val : at_buffer(stmt->dest, ir_->get_quadrants_uint_type(dt));
      val = ops_->integer_atomic(stmt->op_type, addr_ptr, data, dt);
      use_native_atomics = false;
    } else if (stmt->op_type == AtomicOpType::min) {
      op = is_signed(dt) ? spv::OpAtomicSMin : spv::OpAtomicUMin;
      use_native_atomics = true;
    } else if (stmt->op_type == AtomicOpType::max) {
      op = is_signed(dt) ? spv::OpAtomicSMax : spv::OpAtomicUMax;
      use_native_atomics = true;
    } else if (stmt->op_type == AtomicOpType::bit_or) {
      op = spv::OpAtomicOr;
      use_native_atomics = true;
    } else if (stmt->op_type == AtomicOpType::bit_and) {
      op = spv::OpAtomicAnd;
      use_native_atomics = true;
    } else if (stmt->op_type == AtomicOpType::bit_xor) {
      op = spv::OpAtomicXor;
      use_native_atomics = true;
    } else if (stmt->op_type == AtomicOpType::xchg) {
      op = spv::OpAtomicExchange;
      use_native_atomics = true;
    } else {
      QD_NOT_IMPLEMENTED
    }

    if (use_native_atomics) {
      auto uint_type = ir_->get_primitive_uint_type(dt);

      if (data.stype.id != addr_ptr.stype.element_type_id) {
        data = ir_->make_value(spv::OpBitcast, ret_type, data);
      }

      // Pick the SPIR-V `Scope` and `MemorySemantics` memory-class flag based on the storage class of the atomic's
      // target pointer. Workgroup (shared) memory atomics need `Workgroup` scope and `WorkgroupMemory` semantics;
      // device-buffer atomics need `Device` + `UniformMemory`. Without this distinction MoltenVK / SPIRV-Cross
      // translates a workgroup-storage `OpAtomicOr` with `Device` scope to MSL
      // `atomic_fetch_or_explicit(..., memory_scope_device)` on a `threadgroup atomic_int`, which is mismatched and
      // silently does not update the threadgroup-shared slot. This surfaced as
      // `block.sync_{any,all,count}_nonzero` returning the initialiser value on Metal even though the same emulation
      // works on Vulkan (whose drivers happen to tolerate the over-strong scope).
      const bool is_workgroup = addr_ptr.stype.storage_class == spv::StorageClassWorkgroup;
      const auto scope_const =
          ir_->int_immediate_number(ir_->i32_type(), is_workgroup ? spv::ScopeWorkgroup : spv::ScopeDevice);
      const auto memory_class_mask =
          is_workgroup ? spv::MemorySemanticsWorkgroupMemoryMask : spv::MemorySemanticsUniformMemoryMask;
      ir_->make_inst(
          spv::OpMemoryBarrier, scope_const,
          ir_->uint_immediate_number(ir_->u32_type(), spv::MemorySemanticsAcquireReleaseMask | memory_class_mask));
      val = ir_->make_value(op, ret_type, addr_ptr,
                            /*scope=*/scope_const,
                            /*semantics=*/ir_->const_i32_zero_, data);

      if (val.stype.id != ret_type.id) {
        val = ir_->make_value(spv::OpBitcast, ret_type, val);
      }
    }
  } else {
    QD_NOT_IMPLEMENTED
  }

  if (use_subgroup_reduction) {
    ir_->make_inst(spv::OpBranch, merge_label);
    ir_->start_label(merge_label);
  }

  ir_->register_value(stmt->raw_name(), val);
}

void TaskCodegen::visit(IfStmt *if_stmt) {
  spirv::Value cond_v = ops_->cast(ir_->bool_type(), ir_->query_value(if_stmt->cond->raw_name()));
  spirv::Value cond = ops_->ne(cond_v, ops_->cast(ir_->bool_type(), ir_->const_i32_zero_));
  spirv::Label then_label = ir_->new_label();
  spirv::Label merge_label = ir_->new_label();
  spirv::Label else_label = ir_->new_label();
  ir_->make_inst(spv::OpSelectionMerge, merge_label, spv::SelectionControlMaskNone);
  ir_->make_inst(spv::OpBranchConditional, cond, then_label, else_label);
  // then block
  ir_->start_label(then_label);
  if (if_stmt->true_statements) {
    if_stmt->true_statements->accept(this);
  }
  // ContinueStmt must be in IfStmt
  if (gen_label_) {  // Skip OpBranch, because ContinueStmt already generated
                     // one
    gen_label_ = false;
  } else {
    ir_->make_inst(spv::OpBranch, merge_label);
  }
  // else block
  ir_->start_label(else_label);
  if (if_stmt->false_statements) {
    if_stmt->false_statements->accept(this);
  }
  if (gen_label_) {
    gen_label_ = false;
  } else {
    ir_->make_inst(spv::OpBranch, merge_label);
  }
  // merge label
  ir_->start_label(merge_label);
}

void TaskCodegen::visit(RangeForStmt *for_stmt) {
  // perf/adstack-meta-lift: emit this loop's bucketed AdStackMetadata loads at the current
  // insertion point = the loop's preheader (dominates the whole loop). Guard-replay loops of
  // reverse-grad kernels carry their alloca sites in-body; without this the blanket-volatile
  // metadata loads re-execute every iteration (see preload_ad_stack_metadata_entries). The
  // vectorized-emit path below never carries adstacks (vec_analyze rejects them), so emitting
  // before the try costs at most dead loads a fallback never adopts.
  emit_ad_stack_meta_lift_bucket(for_stmt);
  // C2 (mujocoqd/spirv-vectorize): an innermost serial range loop with
  // provably stride-1 ndarray accesses is re-emitted as
  // [align-up scalar prologue] + [float4 vector main loop] + [scalar
  // remainder] with bitwise-identical semantics. Falls back to the plain
  // scalar path below unless every safety rule of `vec_analyze` holds.
  if (try_emit_vectorized_range_for(for_stmt)) {
    return;
  }
  auto loop_var_name = for_stmt->raw_name();
  // Must get init label after making value(to make sure they are correct)
  spirv::Label init_label = ir_->current_label();
  spirv::Label head_label = ir_->new_label();
  spirv::Label body_label = ir_->new_label();
  spirv::Label continue_label = ir_->new_label();
  spirv::Label merge_label = ir_->new_label();

  spirv::Value begin_ = ir_->query_value(for_stmt->begin->raw_name());
  spirv::Value end_ = ir_->query_value(for_stmt->end->raw_name());
  spirv::Value init_value;
  spirv::Value extent_value;
  if (!for_stmt->reversed) {
    init_value = begin_;
    extent_value = end_;
  } else {
    // reversed for loop
    init_value = ops_->sub(end_, ir_->const_i32_one_);
    extent_value = begin_;
  }
  ir_->make_inst(spv::OpBranch, head_label);

  // Loop head
  ir_->start_label(head_label);
  spirv::PhiValue loop_var = ir_->make_phi(init_value.stype, 2);
  loop_var.set_incoming(0, init_value, init_label);
  spirv::Value loop_cond;
  if (!for_stmt->reversed) {
    loop_cond = ops_->lt(loop_var, extent_value);
  } else {
    loop_cond = ops_->ge(loop_var, extent_value);
  }
  ir_->make_inst(spv::OpLoopMerge, merge_label, continue_label, spv::LoopControlMaskNone);
  ir_->make_inst(spv::OpBranchConditional, loop_cond, body_label, merge_label);

  // loop body
  ir_->start_label(body_label);
  push_loop_control_labels(continue_label, merge_label);
  ir_->register_value(loop_var_name, spirv::Value(loop_var));
  for_stmt->body->accept(this);
  pop_loop_control_labels();
  ir_->make_inst(spv::OpBranch, continue_label);

  // loop continue
  ir_->start_label(continue_label);
  spirv::Value next_value;
  if (!for_stmt->reversed) {
    next_value = ops_->add(loop_var, ir_->const_i32_one_);
  } else {
    next_value = ops_->sub(loop_var, ir_->const_i32_one_);
  }
  loop_var.set_incoming(1, next_value, ir_->current_label());
  ir_->make_inst(spv::OpBranch, head_label);
  // loop merge
  ir_->start_label(merge_label);
}

// ============================================================================
// C2: SPIR-V inner-loop vectorization (SIMD-within-thread).
//
// An innermost runtime `range` loop whose body is straight-line and whose
// ndarray accesses are provably stride-1 (element-unit coefficient of the loop
// index == 1) is emitted as three sequential loops over the same iteration
// space:
//
//   [scalar prologue, <4 iters: aligns the group base addresses to 16B]
//   [vector main loop: float4 loads/stores + lane-wise compute, step 4]
//   [scalar remainder]
//
// Bitwise-equality contract vs the scalar path:
//   * every element is touched by exactly one of the three loops, in the
//     original order, with the same per-element instruction sequence;
//   * loop-carried reductions keep a single SCALAR accumulator updated in
//     lane order inside the vector loop, so the floating-point evaluation
//     order is identical;
//   * non-carried locals are computed lane-wise on vectors; their final
//     lane-3 value is spilled to the scalar alloca after the loop, which is
//     exactly the "last scalar iteration wins" semantics;
//   * vector arithmetic ops are the same opcodes as the scalar ones
//     (OpFAdd/OpFMul/... on <4 x float>), so per-lane rounding is identical.
//
// Safety rules (any violation -> the loop stays scalar):
//   * body whitelist: Const / Alloca / LocalLoad / LocalStore / BinaryOp /
//     UnaryOp / GlobalLoad / GlobalStore / LoopIndex / ExternalPtr /
//     ExternalTensorShapeAlongAxis / ArgLoad (as ext-ptr base only);
//   * no if / while / atomics / random / nested loops / continue / casts;
//   * f32 elements, scalar ndarrays (no element_shape), i32 loop bounds;
//   * physical-storage-buffer devices only (Metal on Apple silicon; the
//     buffer-binding path stays scalar);
//   * stores must be stride-1 (loop-invariant stores rejected);
//   * two access sites on the SAME ndarray arg are only allowed when all
//     their bases are structurally equal (same element per iteration,
//     program order preserved); different args are assumed not to alias,
//     matching the LLVM backend's assumption;
//   * reduction allocas: the accumulator may only be loaded by its own
//     accumulate op and must not be consumed as a lane-varying value;
//   * body values may not escape the loop (cross-block SSA uses).
//
// Reassociate mode (mujocoqd/reassociate-flag, compile_config `reassociate`,
// default OFF; implies spirv_vectorize): with the flag on, qualifying
// reductions (add/mul on either side, or sub with the accumulator on the
// LHS; operand DAG reproducible by scalarize_static) drop the order-barrier
// and keep their accumulator in k=4 partial-sum phis through the vector main
// loop (stride-4), with a tree merge after the scalar remainder. The
// bitwise-equality contract above applies to the flag-OFF path only; the ON
// path reassociates by definition (accuracy contract: within the 1e-5
// physics gate vs an f64 reference). See vec_rea_qualifies / VecReassoc.
// ============================================================================

static constexpr int64_t kVecMaxAffineCoeff = 1 << 20;

static int64_t vec_const_i64(const ConstStmt *c) {
  const auto &v = c->val;
  if (v.dt->is_primitive(PrimitiveTypeID::i32))
    return v.val_i32;
  if (v.dt->is_primitive(PrimitiveTypeID::u32))
    return (int64_t)v.val_u32;
  if (v.dt->is_primitive(PrimitiveTypeID::i64))
    return v.val_i64;
  if (v.dt->is_primitive(PrimitiveTypeID::i16))
    return v.val_i16;
  if (v.dt->is_primitive(PrimitiveTypeID::u16))
    return v.val_u16;
  if (v.dt->is_primitive(PrimitiveTypeID::i8))
    return v.val_i8;
  if (v.dt->is_primitive(PrimitiveTypeID::u8))
    return v.val_u8;
  return 0;
}

bool TaskCodegen::spirv_vectorize_enabled() const {
  // `reassociate` implies `spirv_vectorize`: its mechanism only exists inside
  // the C2 vector path (see compile_config.h).
  if (compile_config_ == nullptr || !(compile_config_->spirv_vectorize || compile_config_->reassociate))
    return false;
  if (arch_ != Arch::metal && arch_ != Arch::vulkan)
    return false;
  if (for_stmt_guard_)
    return false;  // re-entrant visit of a nested loop inside vector emission
  return caps_->get(DeviceCapability::spirv_has_physical_storage_buffer) != 0;
}

bool TaskCodegen::vec_reassociate_enabled() const {
  return compile_config_ != nullptr && compile_config_->reassociate;
}

// mujocoqd/reassociate-flag: does this reduction decompose into k=4 stride-4
// partial sums + an exit tree merge? Two conditions:
//   * the accumulation must be a partial-sum decomposition: add/mul on either
//     side, or sub with the accumulator on the LHS (`x - acc` alternates the
//     sign every element -- not a partial-sum form -- so it keeps the
//     order-barrier);
//   * the accumulated operand DAG must be reproducible lane-wise by
//     scalarize_static (add/sub/mul/div + neg/abs over env leaves). Anything
//     else keeps the existing fast / order-barrier emission.
bool TaskCodegen::vec_rea_qualifies(const VecReduction &r) const {
  if (r.binop == BinaryOpType::sub && !r.load_is_lhs)
    return false;
  std::function<bool(const Stmt *)> dag_ok = [&](const Stmt *n) -> bool {
    if (auto *b = n->cast<BinaryOpStmt>()) {
      switch (b->op_type) {
        case BinaryOpType::add:
        case BinaryOpType::sub:
        case BinaryOpType::mul:
        case BinaryOpType::div:
        case BinaryOpType::truediv:
          break;
        default:
          return false;
      }
      return dag_ok(b->lhs) && dag_ok(b->rhs);
    }
    if (auto *u = n->cast<UnaryOpStmt>())
      return (u->op_type == UnaryOpType::neg || u->op_type == UnaryOpType::abs) && dag_ok(u->operand);
    return true;  // leaf: global load / const / shadow load -- all present in env
  };
  const Stmt *x = r.load_is_lhs ? r.op->rhs : r.op->lhs;
  return dag_ok(x);
}

// Structural equality of two pure-integer expressions with respect to the
// candidate loop (the loop index counts as "equal to itself"). Used for the
// same-arg base-conflict rule.
static bool vec_struct_eq(const Stmt *a_, const Stmt *b_, const RangeForStmt *loop) {
  auto *a = const_cast<Stmt *>(a_);
  auto *b = const_cast<Stmt *>(b_);
  if (a == b)
    return true;
  if (a->type() != b->type())
    return false;
  if (auto *ca = a->cast<ConstStmt>()) {
    auto *cb = b->cast<ConstStmt>();
    return ca->val.dt == cb->val.dt && ca->val.value_bits == cb->val.value_bits;
  }
  if (auto *ba = a->cast<BinaryOpStmt>()) {
    auto *bb = b->cast<BinaryOpStmt>();
    return ba->op_type == bb->op_type && vec_struct_eq(ba->lhs, bb->lhs, loop) &&
           vec_struct_eq(ba->rhs, bb->rhs, loop);
  }
  if (auto *ua = a->cast<UnaryOpStmt>()) {
    auto *ub = b->cast<UnaryOpStmt>();
    return ua->op_type == ub->op_type && vec_struct_eq(ua->operand, ub->operand, loop);
  }
  if (auto *la = a->cast<LoopIndexStmt>()) {
    auto *lb = b->cast<LoopIndexStmt>();
    return la->loop == lb->loop && la->index == lb->index;
  }
  if (auto *sa = a->cast<ExternalTensorShapeAlongAxisStmt>()) {
    auto *sb = b->cast<ExternalTensorShapeAlongAxisStmt>();
    return sa->arg_id == sb->arg_id && sa->axis == sb->axis;
  }
  return false;
}

bool TaskCodegen::vec_affine_coeff(const Stmt *stmt, const RangeForStmt *loop, int64_t *coeff) const {
  if (auto *li = stmt->cast<LoopIndexStmt>()) {
    if (li->loop == loop) {
      *coeff = 1;
      return true;
    }
    if (li->index == 0)
      *coeff = 0;
    return li->index == 0;
  }
  if (auto *c = stmt->cast<ConstStmt>()) {
    const auto &v = c->val.dt;
    if (!is_integral(v))
      return false;
    *coeff = 0;
    return true;
  }
  if (stmt->is<ExternalTensorShapeAlongAxisStmt>()) {
    *coeff = 0;
    return true;
  }
  if (auto *b = stmt->cast<BinaryOpStmt>()) {
    int64_t cl = 0, cr = 0;
    if (!vec_affine_coeff(b->lhs, loop, &cl) || !vec_affine_coeff(b->rhs, loop, &cr))
      return false;
    switch (b->op_type) {
      case BinaryOpType::add:
        *coeff = cl + cr;
        break;
      case BinaryOpType::sub:
        *coeff = cl - cr;
        break;
      case BinaryOpType::mul: {
        if (cl == 0 && cr == 0) {
          *coeff = 0;
        } else if (cl == 0) {
          auto *lc = b->lhs->cast<ConstStmt>();
          if (lc == nullptr || !is_integral(lc->val.dt))
            return false;
          *coeff = vec_const_i64(lc) * cr;
        } else if (cr == 0) {
          auto *rc = b->rhs->cast<ConstStmt>();
          if (rc == nullptr || !is_integral(rc->val.dt))
            return false;
          *coeff = cl * vec_const_i64(rc);
        } else {
          return false;
        }
        break;
      }
      default:
        return false;
    }
    *coeff = std::min<int64_t>(std::max<int64_t>(*coeff, -kVecMaxAffineCoeff), kVecMaxAffineCoeff);
    return true;
  }
  if (auto *u = stmt->cast<UnaryOpStmt>()) {
    if (u->op_type != UnaryOpType::neg)
      return false;
    int64_t co = 0;
    if (!vec_affine_coeff(u->operand, loop, &co))
      return false;
    *coeff = -co;
    return true;
  }
  return false;
}

bool TaskCodegen::vec_emit_affine(const Stmt *stmt, const RangeForStmt *loop, spirv::Value subst_j,
                                  spirv::Value *out) {
  auto i32t = ir_->i32_type();
  if (auto *li = stmt->cast<LoopIndexStmt>()) {
    if (li->loop == loop) {
      *out = subst_j;
      return true;
    }
    // Outer loop index: replicate visit(LoopIndexStmt) without registering a
    // name (the scalar loops re-visit this stmt and register their own copy).
    if (li->loop->is<OffloadedStmt>()) {
      *out = ir_->query_value("ii");
    } else if (li->loop->is<RangeForStmt>()) {
      *out = ops_->add(ir_->query_value(li->loop->raw_name()), ir_->const_i32_zero_);
    } else {
      return false;
    }
    return true;
  }
  if (auto *c = stmt->cast<ConstStmt>()) {
    *out = ir_->int_immediate_number(i32t, vec_const_i64(c));
    return true;
  }
  if (auto *shp = stmt->cast<ExternalTensorShapeAlongAxisStmt>()) {
    // Replicate visit(ExternalTensorShapeAlongAxisStmt) without registering.
    std::vector<int> indices = shp->arg_id;
    indices.push_back(TypeFactory::SHAPE_POS_IN_NDARRAY);
    indices.push_back(shp->axis);
    spirv::Value var_ptr = ir_->make_access_chain(ir_->get_pointer_type(i32t, spv::StorageClassUniform),
                                                  get_buffer_value(BufferType::Args, PrimitiveType::i32), indices);
    var_ptr.flag = ValueKind::kVariablePtr;
    *out = ir_->load_variable(var_ptr, i32t);
    return true;
  }
  if (auto *b = stmt->cast<BinaryOpStmt>()) {
    spirv::Value l, r;
    if (!vec_emit_affine(b->lhs, loop, subst_j, &l) || !vec_emit_affine(b->rhs, loop, subst_j, &r))
      return false;
    switch (b->op_type) {
      case BinaryOpType::add:
        *out = ops_->add(l, r);
        return true;
      case BinaryOpType::sub:
        *out = ops_->sub(l, r);
        return true;
      case BinaryOpType::mul:
        *out = ops_->mul(l, r);
        return true;
      default:
        return false;
    }
  }
  if (auto *u = stmt->cast<UnaryOpStmt>()) {
    if (u->op_type != UnaryOpType::neg)
      return false;
    spirv::Value o;
    if (!vec_emit_affine(u->operand, loop, subst_j, &o))
      return false;
    *out = ir_->make_value(spv::OpSNegate, i32t, o);
    return true;
  }
  return false;
}

// Replicates the element-unit linearization of `visit(ExternalPtrStmt)` for a
// scalar-shape f32 ndarray, with the candidate loop index replaced by
// `subst_j`. Scalar ndarrays only (element_shape empty).
bool TaskCodegen::vec_emit_linear_elem(ExternalPtrStmt *ep, const RangeForStmt *loop, spirv::Value subst_j,
                                       spirv::Value *out) {
  const int num_indices = (int)ep->indices.size();
  if (!ep->element_shape.empty())
    return false;
  spirv::Value linear = ir_->int_immediate_number(ir_->i32_type(), 0);
  for (int i = 0; i < num_indices; i++) {
    std::vector<int> shape_idx = ep->base_ptr->cast<ArgLoadStmt>()->arg_id;
    shape_idx.push_back(TypeFactory::SHAPE_POS_IN_NDARRAY);
    shape_idx.push_back(i);
    spirv::Value size_ptr = ir_->make_access_chain(ir_->get_pointer_type(ir_->i32_type(), spv::StorageClassUniform),
                                                   get_buffer_value(BufferType::Args, PrimitiveType::i32), shape_idx);
    size_ptr.flag = ValueKind::kVariablePtr;
    spirv::Value size_var = ir_->load_variable(size_ptr, ir_->i32_type());
    spirv::Value idx;
    if (!vec_emit_affine(ep->indices[i], loop, subst_j, &idx))
      return false;
    linear = ops_->add(ops_->mul(linear, size_var), idx);
  }
  *out = linear;
  return true;
}

void TaskCodegen::vec_emit_scalar_range_loop(spirv::Value begin_val, spirv::Value end_val, RangeForStmt *for_stmt,
                                             Block *body, spirv::Value *loop_var_out) {
  auto loop_var_name = for_stmt->raw_name();
  spirv::Label init_label = ir_->current_label();
  spirv::Label head_label = ir_->new_label();
  spirv::Label body_label = ir_->new_label();
  spirv::Label continue_label = ir_->new_label();
  spirv::Label merge_label = ir_->new_label();

  ir_->make_inst(spv::OpBranch, head_label);
  ir_->start_label(head_label);
  spirv::PhiValue loop_var = ir_->make_phi(begin_val.stype, 2);
  loop_var.set_incoming(0, begin_val, init_label);
  spirv::Value loop_cond = ops_->lt(loop_var, end_val);
  ir_->make_inst(spv::OpLoopMerge, merge_label, continue_label, spv::LoopControlMaskNone);
  ir_->make_inst(spv::OpBranchConditional, loop_cond, body_label, merge_label);

  ir_->start_label(body_label);
  push_loop_control_labels(continue_label, merge_label);
  ir_->register_value(loop_var_name, spirv::Value(loop_var));
  body->accept(this);
  pop_loop_control_labels();
  ir_->make_inst(spv::OpBranch, continue_label);

  ir_->start_label(continue_label);
  spirv::Value next_value = ops_->add(loop_var, ir_->const_i32_one_);
  loop_var.set_incoming(1, next_value, ir_->current_label());
  ir_->make_inst(spv::OpBranch, head_label);
  ir_->start_label(merge_label);
  if (loop_var_out != nullptr)
    *loop_var_out = loop_var;
}

void TaskCodegen::vec_emit_vector_loop(
    const RangeForStmt *for_stmt,
    Block *body,
    const std::vector<VecMemGroup> &groups,
    const std::vector<VecReduction> &reductions,
    const std::unordered_map<const Stmt *, VecRole> &roles,
    spirv::Value e_val,
    spirv::Value start,
    spirv::Value n_vec,
    const std::unordered_map<ExternalPtrStmt *, spirv::Value> &g0_vec,
    const std::unordered_map<ExternalPtrStmt *, spirv::Value> &base_b0,
    const std::unordered_map<int, spirv::Value> &base_u64_by_arg,
    const std::unordered_map<int, spirv::Value> &scalar_base_by_arg,
    std::vector<std::pair<AllocaStmt *, std::pair<spirv::Value, bool>>> *spills,
    std::vector<VecReassoc> *reassoc) {
  auto i32t = ir_->i32_type();
  auto f32t = ir_->f32_type();
  auto v4t = ir_->v4_f32_type();
  auto v4ptr = ir_->get_pointer_type(v4t, spv::StorageClassPhysicalStorageBuffer);
  auto f32ptr = ir_->get_pointer_type(f32t, spv::StorageClassPhysicalStorageBuffer);
  auto arg_key = [&](ExternalPtrStmt *ep) {
    return ep->base_ptr->cast<ArgLoadStmt>()->arg_id[0] * 2 + (ep->is_grad ? 1 : 0);
  };

  // ---- reassociate (opt-in): load each qualifying reduction's pre-loop
  // accumulator once, here in the preheader (the scalar prologue left it in
  // the alloca). ----
  struct ReaInit {
    const VecReduction *r;
    spirv::Value init;
  };
  std::vector<ReaInit> rea_init;
  if (vec_reassociate_enabled()) {
    for (const auto &r : reductions) {
      if (!vec_rea_qualifies(r))
        continue;
      rea_init.push_back({&r, ir_->load_variable(ir_->query_value(r.alloca_stmt->raw_name()), f32t)});
    }
  }

  // ---- loop skeleton: for (w4 = 0; w4 < n_vec; w4++) ----
  spirv::Label init_label = ir_->current_label();
  spirv::Label head_label = ir_->new_label();
  spirv::Label body_label = ir_->new_label();
  spirv::Label continue_label = ir_->new_label();
  spirv::Label merge_label = ir_->new_label();
  ir_->make_inst(spv::OpBranch, head_label);
  ir_->start_label(head_label);
  spirv::PhiValue w4 = ir_->make_phi(i32t, 2);
  w4.set_incoming(0, ir_->const_i32_zero_, init_label);
  // ---- reassociate: k=4 partial-sum phis (loop header = phis lead the
  // block). Index map for the body walk lives in rea_idx. ----
  reassoc->clear();
  reassoc->reserve(rea_init.size());
  std::unordered_map<const VecReduction *, int> rea_idx;
  for (const auto &ri : rea_init) {
    const spirv::Value identity = ir_->float_immediate_number(
        f32t, ri.r->binop == BinaryOpType::mul ? 1.0 : 0.0);
    rea_idx[ri.r] = (int)reassoc->size();
    reassoc->push_back(VecReassoc{ri.r->alloca_stmt, ri.r->binop, {}, {}});
    VecReassoc &rs = reassoc->back();
    for (int lane = 0; lane < 4; ++lane) {
      rs.acc[lane] = ir_->make_phi(f32t, 2);
      rs.acc[lane].set_incoming(0, (lane == 0) ? ri.init : identity, init_label);
    }
  }
  spirv::Value loop_cond = ops_->lt(w4, n_vec);
  ir_->make_inst(spv::OpLoopMerge, merge_label, continue_label, spv::LoopControlMaskNone);
  ir_->make_inst(spv::OpBranchConditional, loop_cond, body_label, merge_label);
  ir_->start_label(body_label);
  push_loop_control_labels(continue_label, merge_label);
  // Loop-varying float4 address: element-group index = g0_vec + w4, byte
  // address computed explicitly (see the OpPtrAccessChain note above).
  auto arg_key2 = [&](ExternalPtrStmt *ep) {
    return ep->base_ptr->cast<ArgLoadStmt>()->arg_id[0] * 2 + (ep->is_grad ? 1 : 0);
  };
  auto vec4_ptr = [&](ExternalPtrStmt *ep) {
    spirv::Value elem4 = ops_->add(g0_vec.at(ep), spirv::Value(w4));
    spirv::Value byte_off =
        ir_->make_value(spv::OpShiftLeftLogical, i32t, elem4, ir_->int_immediate_number(i32t, 4));
    spirv::Value addr =
        ops_->add(base_u64_by_arg.at(arg_key2(ep)), ir_->make_value(spv::OpSConvert, ir_->u64_type(), byte_off));
    spirv::Value p = ir_->make_value(spv::OpConvertUToPtr, v4ptr, addr);
    p.flag = ValueKind::kPhysicalPtr;
    return p;
  };

  spirv::Value e_ = e_val, start_ = start;
  std::unordered_map<const Stmt *, spirv::Value> env;
  std::unordered_map<const AllocaStmt *, spirv::Value> shadow;
  // Resolve a DAG leaf that may live OUTSIDE the vectorized body: scalar
  // kernel-arg loads, loop-invariant global loads and pure arithmetic over
  // them hoisted out of the loop by cache-loop-invariant-global-vars (they
  // are loop-invariant by SSA def-before-use order). The plain task walk
  // already emitted those before entering this loop and registered them by
  // raw_name, so reuse by name; re-emitting would trip register_value's
  // duplicate guard, and a raw env.at() here was the arg-in-DAG
  // unordered_map::at crash (mujocoqd/c2-emitter-fixes defect 1).
  std::function<spirv::Value(const Stmt *)> env_lookup = [&](const Stmt *s) -> spirv::Value {
    auto it = env.find(s);
    if (it != env.end())
      return it->second;
    if (ir_->check_value_existence(s->raw_name()))
      return ir_->query_value(s->raw_name());
    // Not reachable today (body defs precede uses; outside defs are
    // pre-registered): emit on demand as a scalar and memoize.
    const_cast<Stmt *>(s)->accept(this);
    spirv::Value v = ir_->query_value(s->raw_name());
    env.emplace(s, v);
    return v;
  };
  // Static-lane scalarized view (fast path): same DAG with
  // OpCompositeExtract at the vector leaves.
  std::unordered_map<uint64_t, spirv::Value> scalarized_static;
  std::function<spirv::Value(const Stmt *, uint32_t)> scalarize_static =
      [&](const Stmt *stmt, uint32_t lane) -> spirv::Value {
    const uint64_t key = (uint64_t)(uintptr_t)stmt * 4 + lane;
    auto it = scalarized_static.find(key);
    if (it != scalarized_static.end())
      return it->second;
    spirv::Value v;
    if (auto *b = stmt->cast<BinaryOpStmt>()) {
      spirv::Value l = scalarize_static(b->lhs, lane);
      spirv::Value r2 = scalarize_static(b->rhs, lane);
      switch (b->op_type) {
        case BinaryOpType::add:
          v = ops_->add(l, r2);
          break;
        case BinaryOpType::sub:
          v = ops_->sub(l, r2);
          break;
        case BinaryOpType::mul:
          v = ops_->mul(l, r2);
          break;
        case BinaryOpType::div:
        case BinaryOpType::truediv:
          v = ops_->div(l, r2);
          break;
        default:
          QD_ASSERT(false && "unexpected scalarized op");
      }
    } else if (auto *u = stmt->cast<UnaryOpStmt>()) {
      spirv::Value o = scalarize_static(u->operand, lane);
      if (u->op_type == UnaryOpType::neg)
        v = ir_->make_value(spv::OpFNegate, ir_->f32_type(), o);
      else
        v = ir_->call_glsl450(ir_->f32_type(), GLSLstd450FAbs, o);
    } else {
      spirv::Value leaf = env_lookup(stmt);
      v = (leaf.stype.id == v4t.id) ? ir_->extract_lane_f32(leaf, lane) : leaf;
    }
    scalarized_static.emplace(key, v);
    return v;
  };

  // Dynamic-lane scalarized view of the vector values feeding a reduction:
  // the same pure-arithmetic DAG with OpVectorExtractDynamic at the vector
  // leaves. The reduction accumulator must be updated by the EXACT scalar op
  // sequence of the scalar path (bitwise contract), and an exposed 4-lane
  // chain gets reassociated by Apple's MSL compiler under fast-math
  // (measured 1-2 ulp drift). Loop-carried chains are NOT reassociated by
  // this toolchain, so the lane updates run in an inner loop with a
  // runtime bound (see ReductionStore below).
  std::function<spirv::Value(const Stmt *, spirv::Value)> scalarize_dyn =
      [&](const Stmt *stmt, spirv::Value lane) -> spirv::Value {
    if (auto *b = stmt->cast<BinaryOpStmt>()) {
      spirv::Value l = scalarize_dyn(b->lhs, lane);
      spirv::Value r = scalarize_dyn(b->rhs, lane);
      switch (b->op_type) {
        case BinaryOpType::add:
          return ops_->add(l, r);
        case BinaryOpType::sub:
          return ops_->sub(l, r);
        case BinaryOpType::mul:
          return ops_->mul(l, r);
        case BinaryOpType::div:
        case BinaryOpType::truediv:
          return ops_->div(l, r);
        default:
          QD_ASSERT(false && "unexpected scalarized op");
      }
    }
    if (auto *u = stmt->cast<UnaryOpStmt>()) {
      spirv::Value o = scalarize_dyn(u->operand, lane);
      if (u->op_type == UnaryOpType::neg)
        return ir_->make_value(spv::OpFNegate, ir_->f32_type(), o);
      return ir_->call_glsl450(ir_->f32_type(), GLSLstd450FAbs, o);
    }
    spirv::Value leaf = env_lookup(stmt);
    if (leaf.stype.id == v4t.id) {
      return ir_->make_value(spv::OpVectorExtractDynamic, ir_->f32_type(), leaf, lane);
    }
    return leaf;
  };
  std::unordered_map<const AllocaStmt *, std::pair<spirv::Value, bool>> shadow_final;
  std::unordered_map<ExternalPtrStmt *, spirv::Value> load_cache;
  std::unordered_map<const Stmt *, const VecReduction *> red_by_store;
  for (const auto &r : reductions) {
    red_by_store[r.store] = &r;
  }
  std::unordered_map<const Stmt *, const VecReduction *> red_by_load;
  for (const auto &r : reductions) {
    red_by_load[r.load] = &r;
  }

  for (const auto &stmt_up : body->statements) {
    Stmt *stmt = stmt_up.get();
    auto it = roles.find(stmt);
    VecRole role = (it == roles.end()) ? VecRole::Inert : it->second;
    switch (role) {
      case VecRole::Inert:
        break;
      case VecRole::ScalarCompute: {
        stmt->accept(this);
        env[stmt] = ir_->query_value(stmt->raw_name());
        break;
      }
      case VecRole::VectorCompute: {
        if (auto *b = stmt->cast<BinaryOpStmt>()) {
          // env_lookup: an operand may be a loop-invariant value defined
          // outside the body (task-level scalar arg load / hoisted invariant
          // arithmetic) -- splat it below like any scalar operand.
          spirv::Value va = env_lookup(b->lhs);
          spirv::Value vb = env_lookup(b->rhs);
          if (va.stype.id != v4t.id)
            va = ir_->splat_f32(va);
          if (vb.stype.id != v4t.id)
            vb = ir_->splat_f32(vb);
          spv::Op op = spv::OpFAdd;
          if (b->op_type == BinaryOpType::add)
            op = spv::OpFAdd;
          else if (b->op_type == BinaryOpType::sub)
            op = spv::OpFSub;
          else if (b->op_type == BinaryOpType::mul)
            op = spv::OpFMul;
          else if (b->op_type == BinaryOpType::div || b->op_type == BinaryOpType::truediv)
            op = spv::OpFDiv;
          else
            QD_ASSERT(false && "unexpected vector op");
          env[stmt] = ir_->vec_f32_bin_op(op, va, vb);
        } else if (auto *u = stmt->cast<UnaryOpStmt>()) {
          spirv::Value vo = env_lookup(u->operand);
          env[stmt] = (u->op_type == UnaryOpType::neg) ? ir_->vec_f32_neg(vo) : ir_->vec_f32_abs(vo);
        } else {
          QD_ASSERT(false && "unexpected vector stmt");
        }
        break;
      }
      case VecRole::VecLoad: {
        auto *gls = stmt->cast<GlobalLoadStmt>();
        auto *ep = gls->src->cast<ExternalPtrStmt>();
        auto cached = load_cache.find(ep);
        if (cached == load_cache.end()) {
          cached = load_cache.emplace(
                ep, ir_->load_variable_aligned(vec4_ptr(ep), v4t, 16, use_volatile_buffer_access_)).first;
        }
        env[stmt] = cached->second;
        break;
      }
      case VecRole::ScalarMemLoad: {
        auto *gls = stmt->cast<GlobalLoadStmt>();
        auto *ep = gls->src->cast<ExternalPtrStmt>();
        // coeff == 0: the element index is loop-invariant; reuse the j=b0
        // evaluation hoisted before the loops.
        spirv::Value elem = base_b0.at(ep);
        spirv::Value base = scalar_base_by_arg.at(arg_key(ep));
        spirv::Value p = ir_->make_value(spv::OpPtrAccessChain, f32ptr, base, elem);
        p.flag = ValueKind::kPhysicalPtr;
        spirv::Value v = ir_->load_variable_aligned(p, f32t, 4, use_volatile_buffer_access_);
        ir_->register_value(stmt->raw_name(), v);
        env[stmt] = v;
        break;
      }
      case VecRole::VecStore: {
        auto *gss = stmt->cast<GlobalStoreStmt>();
        auto *ep = gss->dest->cast<ExternalPtrStmt>();
        spirv::Value val = env_lookup(gss->val);
        if (val.stype.id != v4t.id)
          val = ir_->splat_f32(val);
        ir_->store_variable_aligned(vec4_ptr(ep), val, 16);
        break;
      }
      case VecRole::ReductionLoad: {
        auto *ll = stmt->cast<LocalLoadStmt>();
        // reassociate: the accumulator lives in the k=4 partial-sum phis;
        // the in-loop alloca round-trip disappears.
        if (rea_idx.count(red_by_load.at(ll)))
          break;
        env[stmt] = ir_->load_variable(ir_->query_value(ll->src->raw_name()), f32t);
        break;
      }
      case VecRole::ReductionOp:
        break;  // combined at the store
      case VecRole::ReductionStore: {
        auto *ls = stmt->cast<LocalStoreStmt>();
        const VecReduction *r = red_by_store.at(ls);
        // reassociate (opt-in): k=4 partial sums, static lane unroll. The
        // lane values ride the phis (no in-loop alloca store); the exit
        // sequence (park sum 0 -> scalar remainder -> tree merge) runs in
        // try_emit_vectorized_range_for.
        {
          auto rit = rea_idx.find(r);
          if (rit != rea_idx.end()) {
            VecReassoc &rs = (*reassoc)[rit->second];
            const bool load_lhs = (r->op->lhs == r->load);
            QD_ASSERT(r->binop != BinaryOpType::sub || load_lhs);
            const Stmt *x_stmt_full = load_lhs ? r->op->rhs : r->op->lhs;
            for (uint32_t lane = 0; lane < 4; ++lane) {
              spirv::Value x = scalarize_static(x_stmt_full, lane);
              switch (r->binop) {
                case BinaryOpType::add:
                  rs.next[lane] = load_lhs ? ops_->add(rs.acc[lane], x) : ops_->add(x, rs.acc[lane]);
                  break;
                case BinaryOpType::sub:
                  rs.next[lane] = ops_->sub(rs.acc[lane], x);
                  break;
                case BinaryOpType::mul:
                  rs.next[lane] = load_lhs ? ops_->mul(rs.acc[lane], x) : ops_->mul(x, rs.acc[lane]);
                  break;
                default:
                  QD_ASSERT(false && "unexpected reassociated reduction op");
              }
            }
            break;
          }
        }
        spirv::Value acc = env_lookup(r->load);
        spirv::Value acc0 = acc;
        const bool load_lhs = (r->op->lhs == r->load);
        const Stmt *x_stmt_full = load_lhs ? r->op->rhs : r->op->lhs;
        if (r->fast) {
          // Fast path: unrolled static lane extraction. The DAG is pure
          // add/mul over loads, which the Apple MSL compiler keeps in program
          // order (verified bitwise on the physics shapes: min_dot, K1, K3,
          // K4 all match the scalar path bit-for-bit).
          for (uint32_t lane = 0; lane < 4; ++lane) {
            spirv::Value x = scalarize_static(x_stmt_full, lane);
            switch (r->binop) {
              case BinaryOpType::add:
                acc = load_lhs ? ops_->add(acc, x) : ops_->add(x, acc);
                break;
              case BinaryOpType::sub:
                acc = load_lhs ? ops_->sub(acc, x) : ops_->sub(x, acc);
                break;
              case BinaryOpType::mul:
                acc = load_lhs ? ops_->mul(acc, x) : ops_->mul(x, acc);
                break;
              default:
                QD_ASSERT(false && "unexpected reduction op");
            }
          }
          ir_->store_variable(ir_->query_value(r->alloca_stmt->raw_name()), acc);
          break;
        }
        // The accumulated operand may carry an explicit neg node (the
        // frontend lowers `s -= X` to `s + neg(X)`); scalarize_dyn
        // reproduces it verbatim as an OpFNegate per lane.
        const Stmt *x_stmt = x_stmt_full;
        // Order barrier: Apple's MSL compiler reassociates an exposed 4-op
        // accumulator chain under fast-math (measured 1-2 ulp drift on
        // `s -= a*b` and `s += x*c` shapes), but leaves loop-carried chains
        // in program order. The lane updates therefore run in an inner loop
        // with a RUNTIME bound (always 4 here: the vector loop only covers
        // full groups, but that is not provable from the bound expression),
        // so the chain stays loop-carried => bitwise-identical order.
        spirv::Value eb = ops_->sub(e_, start_);
        eb = ops_->sub(eb, ops_->mul(spirv::Value(w4), ir_->int_immediate_number(i32t, 4)));
        spirv::Value bound = ir_->call_glsl450(i32t, GLSLstd450SMin, eb, ir_->int_immediate_number(i32t, 4));
        spirv::Label ih = ir_->new_label(), ib = ir_->new_label(), ic = ir_->new_label(), im = ir_->new_label();
        spirv::Label prehead = ir_->current_label();
        ir_->make_inst(spv::OpBranch, ih);
        ir_->start_label(ih);
        spirv::PhiValue lane_phi = ir_->make_phi(i32t, 2);
        spirv::PhiValue acc_phi = ir_->make_phi(ir_->f32_type(), 2);
        lane_phi.set_incoming(0, ir_->const_i32_zero_, prehead);
        acc_phi.set_incoming(0, acc0, prehead);
        spirv::Value lane_cond = ops_->lt(lane_phi, bound);
        ir_->make_inst(spv::OpLoopMerge, im, ic, spv::LoopControlMaskNone);
        ir_->make_inst(spv::OpBranchConditional, lane_cond, ib, im);
        ir_->start_label(ib);
        push_loop_control_labels(ic, im);
        spirv::Value x = scalarize_dyn(x_stmt, spirv::Value(lane_phi));
        spirv::Value acc_next;
        switch (r->binop) {
          case BinaryOpType::add:
            acc_next = load_lhs ? ops_->add(acc_phi, x) : ops_->add(x, acc_phi);
            break;
          case BinaryOpType::sub:
            acc_next = load_lhs ? ops_->sub(acc_phi, x) : ops_->sub(x, acc_phi);
            break;
          case BinaryOpType::mul:
            acc_next = load_lhs ? ops_->mul(acc_phi, x) : ops_->mul(x, acc_phi);
            break;
          default:
            QD_ASSERT(false && "unexpected reduction op");
        }
        pop_loop_control_labels();
        ir_->make_inst(spv::OpBranch, ic);
        ir_->start_label(ic);
        spirv::Value lane_next = ops_->add(lane_phi, ir_->const_i32_one_);
        lane_phi.set_incoming(1, lane_next, ir_->current_label());
        acc_phi.set_incoming(1, acc_next, ir_->current_label());
        ir_->make_inst(spv::OpBranch, ih);
        ir_->start_label(im);
        // The loop exits from the head (condition false); the merge's only
        // predecessor carries the head phi.
        spirv::PhiValue acc_out = ir_->make_phi(ir_->f32_type(), 1);
        acc_out.set_incoming(0, spirv::Value(acc_phi), ih);
        acc = acc_out;
        ir_->store_variable(ir_->query_value(r->alloca_stmt->raw_name()), acc);
        break;
      }
      case VecRole::ShadowStore: {
        auto *ls = stmt->cast<LocalStoreStmt>();
        auto *al = ls->dest->cast<AllocaStmt>();
        spirv::Value v = env.at(ls->val);
        shadow[al] = v;
        shadow_final[al] = {v, v.stype.id == v4t.id};
        break;
      }
      case VecRole::ShadowLoad: {
        auto *ll = stmt->cast<LocalLoadStmt>();
        spirv::Value v = shadow.at(ll->src->cast<AllocaStmt>());
        if (v.stype.id != v4t.id) {
          // Scalar shadow values may feed plain scalar consumers through the
          // normal visitor, which queries by name.
          if (!ir_->check_value_existence(stmt->raw_name()))
            ir_->register_value(stmt->raw_name(), v);
        }
        env[stmt] = v;
        break;
      }
    }
  }

  pop_loop_control_labels();
  ir_->make_inst(spv::OpBranch, continue_label);
  ir_->start_label(continue_label);
  spirv::Value next_value = ops_->add(w4, ir_->const_i32_one_);
  w4.set_incoming(1, next_value, ir_->current_label());
  // reassociate: wire the per-lane partial sums as the phi backedges.
  for (auto &rs : *reassoc)
    for (int lane = 0; lane < 4; ++lane)
      rs.acc[lane].set_incoming(1, rs.next[lane], ir_->current_label());
  ir_->make_inst(spv::OpBranch, head_label);
  ir_->start_label(merge_label);
  // reassociate: park partial sum 0 in the alloca so the scalar remainder
  // (emitted next by the caller) keeps chaining onto it -- probe-exact
  // association prologue -> lane 0 -> tail -> tree merge.
  for (const auto &rs : *reassoc)
    ir_->store_variable(ir_->query_value(rs.alloca_stmt->raw_name()), rs.acc[0]);

  for (const auto &[al, val_and_vec] : shadow_final) {
    spills->emplace_back(const_cast<AllocaStmt *>(al), val_and_vec);
  }
}

bool TaskCodegen::try_emit_vectorized_range_for(RangeForStmt *for_stmt) {
  if (!spirv_vectorize_enabled())
    return false;

  std::vector<VecMemGroup> groups;
  std::vector<VecReduction> reductions;
  std::unordered_map<const Stmt *, VecRole> roles;
  std::string why;
  if (!vec_analyze(for_stmt, &groups, &reductions, &roles, &why)) {
    QD_DEBUG("spirv-vectorize: loop {} not vectorized: {}", for_stmt->raw_name(), why);
    return false;
  }
  Block *body = for_stmt->body.get();
  auto i32t = ir_->i32_type();
  spirv::Value b0 = ir_->query_value(for_stmt->begin->raw_name());
  spirv::Value e = ir_->query_value(for_stmt->end->raw_name());

  // Guard against re-entrant vectorization attempts (the plain visitors we
  // reuse may walk nested RangeForStmts of the SAME loop body -- there are
  // none after vec_analyze, but stay defensive).
  for_stmt_guard_ = true;
  struct GuardReset {
    TaskCodegen *self;
    ~GuardReset() { self->for_stmt_guard_ = false; }
  } guard_reset{this};

  // ---- hoisted invariants (name scope shared with the prologue loop) ----
  ir_->push_value_scope();

  // Physical-storage-buffer base pointers per ndarray arg (loop-invariant).
  std::unordered_map<int, spirv::Value> vec_base_by_arg, scalar_base_by_arg, base_u64_by_arg;
  auto ensure_bases = [&](ExternalPtrStmt *ep) {
    auto *al = ep->base_ptr->cast<ArgLoadStmt>();
    const int key = al->arg_id[0] * 2 + (ep->is_grad ? 1 : 0);
    if (vec_base_by_arg.count(key))
      return;
    std::vector<int> indices = al->arg_id;
    indices.push_back(ep->is_grad ? TypeFactory::GRAD_PTR_POS_IN_NDARRAY : TypeFactory::DATA_PTR_POS_IN_NDARRAY);
    spirv::Value addr_ptr = ir_->make_access_chain(ir_->get_pointer_type(ir_->u64_type(), spv::StorageClassUniform),
                                                   get_buffer_value(BufferType::Args, PrimitiveType::i32), indices);
    addr_ptr.flag = ValueKind::kVariablePtr;
    spirv::Value base_u64 = ir_->load_variable(addr_ptr, ir_->u64_type());
    spirv::Value vbase = ir_->make_value(
        spv::OpConvertUToPtr, ir_->get_pointer_type(ir_->v4_f32_type(), spv::StorageClassPhysicalStorageBuffer),
        base_u64);
    vbase.flag = ValueKind::kPhysicalPtr;
    spirv::Value sbase = ir_->make_value(
        spv::OpConvertUToPtr, ir_->get_pointer_type(ir_->f32_type(), spv::StorageClassPhysicalStorageBuffer),
        base_u64);
    sbase.flag = ValueKind::kPhysicalPtr;
    vec_base_by_arg.emplace(key, vbase);
    scalar_base_by_arg.emplace(key, sbase);
    // NOTE: vec4-typed PhysicalStorageBuffer pointers must NOT be consumed via
    // OpPtrAccessChain: SPIRV-Cross scales the chain index by 1 (bytes), not
    // by sizeof(float4). Vector addressing computes the byte address
    // explicitly and converts per access; only the scalar base keeps the
    // proven base+OpPtrAccessChain shape.
    base_u64_by_arg.emplace(key, base_u64);
  };
  for (const auto &g : groups) ensure_bases(g.ptr);

  // Element-index bases and ABSOLUTE alignment classes.
  // Alignment must be judged on the absolute address (data_ptr + 4*elem):
  // ndarray mirrors come out of a sub-allocating pool, so the data pointer
  // itself may be 4-byte but not 16-byte aligned. For each arg the required
  // element residue is t = ((16 - (data_ptr & 15)) & 15) >> 2 (the pointer
  // is always element-aligned for f32); a group is alignable when all
  // groups' residues (elem_base - t) agree mod 4, and k lanes are skipped
  // so that start hits the residue.
  std::unordered_map<ExternalPtrStmt *, spirv::Value> g0_vec, base_b0;
  spirv::Value first_delta{};  // (elem_base_class - t) mod 4 of the first contiguous group
  spirv::Value same_bool{};
  auto arg_t_residue = [&](int key) -> spirv::Value {
    spirv::Value base_u64 = base_u64_by_arg.at(key);
    spirv::Value ptr_low =
        ir_->make_value(spv::OpBitcast, i32t,
                        ir_->make_value(spv::OpBitwiseAnd, ir_->u64_type(), base_u64,
                                        ir_->uint_immediate_number(ir_->u64_type(), 15)));
    // t = ((16 - ptr_low) & 15) >> 2
    spirv::Value t16 = ops_->sub(ir_->int_immediate_number(i32t, 16), ptr_low);
    t16 = ir_->make_value(spv::OpBitwiseAnd, i32t, t16, ir_->int_immediate_number(i32t, 15));
    return ir_->make_value(spv::OpShiftRightLogical, i32t, t16, ir_->int_immediate_number(i32t, 2));
  };
  for (const auto &g : groups) {
    spirv::Value base;
    if (!vec_emit_linear_elem(g.ptr, for_stmt, b0, &base))
      return false;  // validated during analysis; must not fail
    base_b0.emplace(g.ptr, base);
    if (g.coeff == 1) {
      const int key = g.ptr->base_ptr->cast<ArgLoadStmt>()->arg_id[0] * 2 + (g.ptr->is_grad ? 1 : 0);
      spirv::Value cls = ir_->make_value(spv::OpBitwiseAnd, i32t, base, ir_->int_immediate_number(i32t, 3));
      spirv::Value tv = arg_t_residue(key);
      // delta = (cls - t) & 3
      // k must satisfy (base + k) == t (mod 4) => delta = (t - cls) & 3.
      spirv::Value delta = ops_->sub(tv, cls);
      delta = ir_->make_value(spv::OpBitwiseAnd, i32t, delta, ir_->int_immediate_number(i32t, 3));
      if (!same_bool.id) {
        first_delta = delta;
        same_bool = ops_->eq(delta, delta);  // constant true
      } else {
        same_bool = ops_->logical_and(same_bool, ops_->eq(delta, first_delta));
      }
    }
  }

  // k = lanes to skip so that every group base is 16B-aligned at loop start;
  // if the group residues disagree at runtime, fall back to fully scalar by
  // making the vector loop empty.
  spirv::Value eb0 = ops_->sub(e, b0);
  spirv::Value k = ops_->select(same_bool, first_delta, eb0);
  k = ir_->call_glsl450(i32t, GLSLstd450SMin, k, eb0);
  spirv::Value start = ops_->add(b0, k);
  spirv::Value n_vec =
      ir_->make_value(spv::OpShiftRightLogical, i32t, ops_->sub(e, start), ir_->int_immediate_number(i32t, 2));
  for (const auto &g : groups) {
    if (g.coeff == 1) {
      spirv::Value g0 = ops_->add(base_b0.at(g.ptr), k);
      g0_vec.emplace(g.ptr, ir_->make_value(spv::OpShiftRightLogical, i32t, g0, ir_->int_immediate_number(i32t, 2)));
    }
  }

  // ---- [1] scalar prologue [b0, start) ----
  vec_emit_scalar_range_loop(b0, start, const_cast<RangeForStmt *>(for_stmt), body, nullptr);
  ir_->pop_value_scope();

  // ---- [2] vector main loop [start, start + 4*n_vec) ----
  // Scope the vector walk's name registrations (ScalarMemLoad loads and
  // ScalarCompute re-emissions): the remainder walk below re-visits the very
  // same statements and must register them fresh; leaking the vector walk's
  // entries tripped register_value's duplicate guard on the first in-body
  // scalar-valued statement ("tmpNN already exists",
  // mujocoqd/c2-emitter-fixes defect 2). Everything the post-loop code needs
  // by name (allocas, task-level values) was registered before this push.
  ir_->push_value_scope();
  std::vector<std::pair<AllocaStmt *, std::pair<spirv::Value, bool>>> spills;
  std::vector<VecReassoc> reassoc;
  vec_emit_vector_loop(for_stmt, body, groups, reductions, roles, e, start, n_vec, g0_vec, base_b0,
                       base_u64_by_arg, scalar_base_by_arg, &spills, &reassoc);
  ir_->pop_value_scope();

  // ---- [3] scalar remainder [start + 4*n_vec, e) ----
  spirv::Value main_end = ops_->add(start, ir_->make_value(spv::OpShiftLeftLogical, i32t, n_vec,
                                                          ir_->int_immediate_number(i32t, 2)));
  ir_->push_value_scope();
  spirv::Value rem_var;
  vec_emit_scalar_range_loop(main_end, e, const_cast<RangeForStmt *>(for_stmt), body, &rem_var);
  ir_->pop_value_scope();
  // Keep the loop-variable name alive after the loop (mirrors the single-loop
  // baseline where the phi stays registered).
  ir_->register_value(for_stmt->raw_name(), rem_var);

  // ---- [3b] reassociate exit: tree-merge the partial sums onto the
  // post-remainder accumulator. Sum 0 carries prologue + lane-0 + remainder
  // contributions; sums 1..3 seed from the op identity, so an empty main
  // loop or empty remainder degenerates to the exact input value. ----
  for (const auto &rs : reassoc) {
    spirv::Value ptr = ir_->query_value(rs.alloca_stmt->raw_name());
    spirv::Value t = ir_->load_variable(ptr, ir_->f32_type());
    spirv::Value lo = (rs.binop == BinaryOpType::mul) ? ops_->mul(t, rs.acc[1]) : ops_->add(t, rs.acc[1]);
    spirv::Value hi =
        (rs.binop == BinaryOpType::mul) ? ops_->mul(rs.acc[2], rs.acc[3]) : ops_->add(rs.acc[2], rs.acc[3]);
    ir_->store_variable(ptr, (rs.binop == BinaryOpType::mul) ? ops_->mul(lo, hi) : ops_->add(lo, hi));
  }

  // ---- spills: non-carried locals keep "last iteration (lane 3)" semantics ----
  for (const auto &[al, val_and_vec] : spills) {
    spirv::Value ptr;
    if (al->parent == body) {
      ptr = ir_->alloca_variable(ir_->f32_type());
    } else {
      ptr = ir_->query_value(al->raw_name());
    }
    spirv::Value v = val_and_vec.second ? ir_->extract_lane_f32(val_and_vec.first, 3) : val_and_vec.first;
    ir_->store_variable(ptr, v);
    if (al->parent == body)
      ir_->register_value(al->raw_name(), ptr);
  }
  return true;
}

bool TaskCodegen::vec_analyze(RangeForStmt *for_stmt, std::vector<VecMemGroup> *groups,
                              std::vector<VecReduction> *reductions,
                              std::unordered_map<const Stmt *, VecRole> *roles, std::string *why) const {
  *why = "ok";
  Block *body = for_stmt->body.get();
  if (for_stmt->reversed) {
    *why = "reversed";
    return false;
  }
  if (for_stmt->is_bit_vectorized || for_stmt->strictly_serialized) {
    *why = "special loop flags";
    return false;
  }

  // -- 0. statement whitelist --
  for (const auto &s_up : body->statements) {
    Stmt *s = s_up.get();
    bool ok = s->is<ConstStmt>() || s->is<AllocaStmt>() || s->is<LocalLoadStmt>() || s->is<LocalStoreStmt>() ||
              s->is<BinaryOpStmt>() || s->is<UnaryOpStmt>() || s->is<GlobalLoadStmt>() || s->is<GlobalStoreStmt>() ||
              s->is<LoopIndexStmt>() || s->is<ExternalPtrStmt>() || s->is<ExternalTensorShapeAlongAxisStmt>() ||
              s->is<ArgLoadStmt>();
    if (!ok) {
      *why = fmt::format("stmt type {} not whitelisted", s->raw_name());
      return false;
    }
  }

  // -- 1. memory groups --
  auto group_coeff = [&](ExternalPtrStmt *ep, int *coeff) -> bool {
    if (!ep->element_shape.empty())
      return false;
    if (ep->indices.size() > 4)
      return false;
    auto *al = ep->base_ptr->cast<ArgLoadStmt>();
    if (al == nullptr)
      return false;
    int64_t last = 0;
    for (int i = 0; i < (int)ep->indices.size(); i++) {
      int64_t c = 0;
      if (!vec_affine_coeff(ep->indices[i], for_stmt, &c))
        return false;
      if (i + 1 == (int)ep->indices.size())
        last = c;
      else if (c != 0)
        return false;
    }
    *coeff = (int)last;
    return *coeff == 0 || *coeff == 1;
  };

  for (const auto &s_up : body->statements) {
    Stmt *s = s_up.get();
    Stmt *mem = nullptr;
    bool is_store = false;
    if (auto *gl = s->cast<GlobalLoadStmt>()) {
      mem = gl;
      if (gl->src->cast<ExternalPtrStmt>() == nullptr) {
        *why = "load from non-ext-ptr";
        return false;
      }
    } else if (auto *gs = s->cast<GlobalStoreStmt>()) {
      mem = gs;
      is_store = true;
      if (gs->dest->cast<ExternalPtrStmt>() == nullptr) {
        *why = "store to non-ext-ptr";
        return false;
      }
    } else {
      continue;
    }
    auto *ep = is_store ? s->cast<GlobalStoreStmt>()->dest->cast<ExternalPtrStmt>()
                        : s->cast<GlobalLoadStmt>()->src->cast<ExternalPtrStmt>();
    // NOTE: mem->element_type() is only meaningful for GlobalLoadStmt; a
    // GlobalStoreStmt produces no value, so its ret_type stays unset
    // (unknown) and used to reject EVERY store-bearing inner loop as
    // "non-f32 memory access" -- reduction loops (no in-body store)
    // vectorized while elementwise loops never did (mujocoqd/c2-emitter-fixes
    // defect 3). Judge the dtype on the ext-ptr pointee, which both loads
    // and stores carry.
    auto dt = ep->element_type().ptr_removed();
    if (!dt->is_primitive(PrimitiveTypeID::f32)) {
      *why = "non-f32 memory access";
      return false;
    }
    int coeff = 0;
    if (!group_coeff(ep, &coeff)) {
      *why = "non-affine or strided access";
      return false;
    }
    if (is_store && coeff != 1) {
      *why = "loop-invariant or strided store";
      return false;
    }
    VecMemGroup g;
    g.ptr = ep;
    g.coeff = coeff;
    if (is_store)
      g.store = s->cast<GlobalStoreStmt>();
    else
      g.load = s->cast<GlobalLoadStmt>();
    g.arg_id = ep->base_ptr->cast<ArgLoadStmt>()->arg_id[0];
    groups->push_back(g);
  }
  bool have_contig = false;
  for (auto &g : *groups)
    have_contig |= (g.coeff == 1);
  if (!have_contig) {
    *why = "no stride-1 group";
    return false;
  }

  // -- 2. same-arg conflict rule --
  {
    std::unordered_map<int, const VecMemGroup *> representative;
    for (const auto &g : *groups) {
      auto it = representative.find(g.arg_id);
      if (it == representative.end()) {
        representative[g.arg_id] = &g;
        continue;
      }
      const VecMemGroup &r = *it->second;
      bool any_store = (g.store != nullptr) || (r.store != nullptr);
      if (!any_store)
        continue;  // two reads of the same array: always fine
      if (g.coeff != r.coeff) {
        *why = "mixed stride on stored arg";
        return false;
      }
      if (g.coeff == 0) {
        *why = "invariant store overlaps another access";
        return false;
      }
      // coeff == 1 both: require structurally equal bases (index exprs with
      // the loop index treated as equal-to-itself).
      if (g.ptr->indices.size() != r.ptr->indices.size()) {
        *why = "rank mismatch on stored arg";
        return false;
      }
      for (int i = 0; i < (int)g.ptr->indices.size(); i++) {
        if (!vec_struct_eq(g.ptr->indices[i], r.ptr->indices[i], for_stmt)) {
          *why = "phase-offset overlap on stored arg";
          return false;
        }
      }
    }
  }

  // -- 3. affine set (offset-expression DAG) and user map --
  std::unordered_set<const Stmt *> affine_set;
  std::function<void(const Stmt *)> collect_affine = [&](const Stmt *n) {
    if (affine_set.count(n))
      return;
    if (n->is<LoopIndexStmt>() || n->is<ConstStmt>() || n->is<ExternalTensorShapeAlongAxisStmt>()) {
      affine_set.insert(n);
      return;
    }
    if (auto *b = n->cast<BinaryOpStmt>()) {
      int64_t c = 0;
      if (!vec_affine_coeff(b, for_stmt, &c))
        return;  // not an affine node after all (leave out; user rule will not involve it)
      affine_set.insert(n);
      collect_affine(b->lhs);
      collect_affine(b->rhs);
      return;
    }
    if (auto *u = n->cast<UnaryOpStmt>()) {
      int64_t c = 0;
      if (!vec_affine_coeff(u, for_stmt, &c))
        return;
      affine_set.insert(n);
      collect_affine(u->operand);
    }
  };
  for (const auto &g : *groups) {
    for (auto *idx : g.ptr->indices)
      collect_affine(idx);
  }
  std::unordered_multimap<const Stmt *, const Stmt *> users;
  {
    auto all = irpass::analysis::gather_statements(task_ir_, [](Stmt *) { return true; });
    for (Stmt *st : all) {
      for (Stmt *op : st->get_operands()) {
        users.emplace(op, st);
      }
    }
  }
  auto user_in_body = [&](const Stmt *s) {
    auto range = users.equal_range(const_cast<Stmt *>(s));
    for (auto it = range.first; it != range.second; ++it) {
      if (it->second->parent != body)
        return false;
    }
    return true;
  };
  auto user_ok = [&](const Stmt *s, const std::function<bool(const Stmt *)> &pred) {
    auto range = users.equal_range(const_cast<Stmt *>(s));
    for (auto it = range.first; it != range.second; ++it)
      if (!pred(it->second))
        return false;
    return true;
  };

  // Body values must not escape the loop (allocas may: spill handles them).
  for (const auto &s_up : body->statements) {
    Stmt *s = s_up.get();
    if (s->is<AllocaStmt>())
      continue;
    if (!user_in_body(s)) {
      *why = "value escapes the loop";
      return false;
    }
  }
  // Loop-index / shape / affine nodes may only feed offset expressions.
  for (const auto &s_up : body->statements) {
    Stmt *s = s_up.get();
    if (!(s->is<LoopIndexStmt>() || s->is<ExternalTensorShapeAlongAxisStmt>() || affine_set.count(s)))
      continue;
    if (!user_ok(s, [&](const Stmt *u) {
          return affine_set.count(u) > 0 || u->is<ExternalPtrStmt>();
        })) {
      *why = "loop-dependent value used outside offset expressions";
      return false;
    }
  }
  // ArgLoads only feed ExternalPtrs.
  for (const auto &s_up : body->statements) {
    Stmt *s = s_up.get();
    if (!s->is<ArgLoadStmt>())
      continue;
    if (!user_ok(s, [](const Stmt *u) { return u->is<ExternalPtrStmt>(); })) {
      *why = "argload used as value";
      return false;
    }
  }

  // -- 4. allocas: reductions / shadows / invariant loads --
  std::unordered_map<AllocaStmt *, std::vector<LocalStoreStmt *>> stores_of;
  std::unordered_map<AllocaStmt *, std::vector<std::pair<int, LocalLoadStmt *>>> loads_of;  // (pos, stmt)
  std::unordered_map<Stmt *, int> pos;
  for (int i = 0; i < (int)body->statements.size(); i++) {
    Stmt *s = body->statements[i].get();
    pos[s] = i;
    if (auto *ls = s->cast<LocalStoreStmt>()) {
      auto *al = ls->dest->cast<AllocaStmt>();
      if (al == nullptr) {
        *why = "store to non-alloca local";
        return false;
      }
      stores_of[al].push_back(ls);
    } else if (auto *ll = s->cast<LocalLoadStmt>()) {
      auto *al = ll->src->cast<AllocaStmt>();
      if (al == nullptr) {
        *why = "load from non-alloca local";
        return false;
      }
      loads_of[al].push_back({i, ll});
    }
  }
  std::unordered_map<const Stmt *, VecRole> &role = *roles;
  std::unordered_set<const AllocaStmt *> reduction_allocas;
  for (auto &[al, ls] : stores_of) {
    const bool inside = (al->parent == body);
    if (ls.size() == 1 && loads_of[al].size() == 1) {
      auto *st = ls[0];
      auto *ld = loads_of[al][0].second;
      auto *bin = st->val->cast<BinaryOpStmt>();
      if (bin != nullptr && bin->element_type()->is_primitive(PrimitiveTypeID::f32) &&
          (bin->op_type == BinaryOpType::add || bin->op_type == BinaryOpType::sub ||
           bin->op_type == BinaryOpType::mul)) {
        bool lhs_is_load = (bin->lhs == ld);
        bool rhs_is_load = (bin->rhs == ld);
        if (lhs_is_load || rhs_is_load) {
          if (ld->src->cast<AllocaStmt>() == al) {
            VecReduction r;
            r.alloca_stmt = al;
            r.load = ld;
            r.op = bin;
            r.store = st;
            r.binop = bin->op_type;
            r.load_is_lhs = lhs_is_load;
            // fast iff the accumulated operand DAG is add/mul over stride-1
            // IN-BODY loads only (no neg/sub nodes, no constant factors --
            // both shapes are reassociated by the Apple MSL compiler, see
            // ReductionStore). A loop-invariant uniform leaf (a load hoisted
            // out of the loop by cache-loop-invariant-global-vars, or an
            // in-body coeff-0 load) is common to all four lane products and
            // gets refolded by Apple's MSL fast-math into (x0+x1+x2+x3)*c,
            // which reorders the accumulation (measured ~2 ulp on
            // `s += x[j] * c`): those reductions keep the order-barrier lane
            // loop, which stays loop-carried hence program-ordered.
            std::function<bool(const Stmt *)> fast_dag = [&](const Stmt *n) -> bool {
              if (auto *nb = n->cast<BinaryOpStmt>()) {
                if (nb->op_type != BinaryOpType::add && nb->op_type != BinaryOpType::mul)
                  return false;
                return fast_dag(nb->lhs) && fast_dag(nb->rhs);
              }
              if (auto *nl = n->cast<GlobalLoadStmt>()) {
                if (nl->parent != body)
                  return false;  // hoisted invariant load: uniform across lanes
                for (auto &g : *groups)
                  if (g.load == nl)
                    return g.coeff == 1;  // coeff-0: uniform across lanes
                return false;
              }
              return false;
            };
            const Stmt *xd = lhs_is_load ? bin->rhs : bin->lhs;
            r.fast = fast_dag(xd);
            reductions->push_back(r);
            role[ld] = VecRole::ReductionLoad;
            role[bin] = VecRole::ReductionOp;
            role[st] = VecRole::ReductionStore;
            reduction_allocas.insert(al);
            continue;
          }
        }
      }
    }
    // shadow: every load must be preceded by a store of the same alloca
    int first_store = 1 << 30;
    for (auto *st : ls)
      first_store = std::min(first_store, pos[st]);
    for (auto &[p, ld] : loads_of[al]) {
      if (p < first_store) {
        *why = "local read before write (cross-iteration value)";
        return false;
      }
      role[ld] = VecRole::ShadowLoad;
    }
    for (auto *st : ls)
      role[st] = VecRole::ShadowStore;
    (void)inside;
  }
  // Reduction loads may only feed their own accumulate op.
  for (const auto &r : *reductions) {
    if (!user_ok(r.load, [&](const Stmt *u) { return u == r.op; })) {
      *why = "reduction accumulator leaks";
      return false;
    }
    // and the accumulate op may only feed its store
    if (!user_ok(r.op, [&](const Stmt *u) { return u == r.store; })) {
      *why = "accumulate op value reused";
      return false;
    }
  }

  // -- 5. value kinds and compute-role assignment --
  std::unordered_map<const Stmt *, int> kind;  // 0 scalar, 1 vector
  for (const auto &s_up : body->statements) {
    Stmt *s = s_up.get();
    if (role.count(s))
      continue;
    if (s->is<ConstStmt>()) {
      role[s] = VecRole::ScalarCompute;
      kind[s] = 0;
    } else if (s->is<LoopIndexStmt>() || s->is<ExternalPtrStmt>() || s->is<ExternalTensorShapeAlongAxisStmt>() ||
               s->is<AllocaStmt>()) {
      role[s] = VecRole::Inert;
    } else if (auto *al = s->cast<ArgLoadStmt>()) {
      // Scalar uniform args: loop-invariant values (pointer ArgLoads stay
      // Inert -- they only ever feed ExternalPtrs, enforced above).
      role[s] = al->create_load ? VecRole::ScalarCompute : VecRole::Inert;
      kind[s] = 0;
    } else if (s->is<LocalLoadStmt>()) {
      // Load of an alloca never stored inside the loop: loop-invariant scalar.
      role[s] = VecRole::ScalarCompute;
      kind[s] = 0;
    } else if (auto *gl = s->cast<GlobalLoadStmt>()) {
      int coeff = -1;
      for (auto &g : *groups)
        if (g.load == gl)
          coeff = g.coeff;
      if (coeff == 1) {
        role[s] = VecRole::VecLoad;
        kind[s] = 1;
      } else {
        role[s] = VecRole::ScalarMemLoad;
        kind[s] = 0;
      }
    } else if (s->is<GlobalStoreStmt>()) {
      role[s] = VecRole::VecStore;
    } else if (auto *b = s->cast<BinaryOpStmt>()) {
      int kl = 0, kr = 0;
      auto lit = kind.find(b->lhs);
      auto rit = kind.find(b->rhs);
      kl = (lit == kind.end()) ? 0 : lit->second;
      kr = (rit == kind.end()) ? 0 : rit->second;
      if (kl == 1 || kr == 1) {
        if (!b->element_type()->is_primitive(PrimitiveTypeID::f32) ||
            !(b->op_type == BinaryOpType::add || b->op_type == BinaryOpType::sub ||
              b->op_type == BinaryOpType::mul || b->op_type == BinaryOpType::div ||
              b->op_type == BinaryOpType::truediv)) {
          *why = "unsupported vector binary op";
          return false;
        }
        role[s] = VecRole::VectorCompute;
        kind[s] = 1;
      } else {
        role[s] = VecRole::ScalarCompute;
        kind[s] = 0;
      }
    } else if (auto *u = s->cast<UnaryOpStmt>()) {
      int ko = 0;
      auto oit = kind.find(u->operand);
      ko = (oit == kind.end()) ? 0 : oit->second;
      if (ko == 1) {
        if (!u->element_type()->is_primitive(PrimitiveTypeID::f32) ||
            !(u->op_type == UnaryOpType::neg || u->op_type == UnaryOpType::abs)) {
          *why = "unsupported vector unary op";
          return false;
        }
        role[s] = VecRole::VectorCompute;
        kind[s] = 1;
      } else {
        role[s] = VecRole::ScalarCompute;
        kind[s] = 0;
      }
    } else {
      *why = "unclassified stmt";
      return false;
    }
  }
  return true;
}

void TaskCodegen::visit(WhileStmt *stmt) {
  // perf/adstack-meta-lift: this loop's bucketed AdStackMetadata loads at the preheader (the
  // current insertion point, before the OpBranch into the loop head) - see
  // preload_ad_stack_metadata_entries.
  emit_ad_stack_meta_lift_bucket(stmt);
  spirv::Label head_label = ir_->new_label();
  spirv::Label body_label = ir_->new_label();
  spirv::Label continue_label = ir_->new_label();
  spirv::Label merge_label = ir_->new_label();
  ir_->make_inst(spv::OpBranch, head_label);

  // Loop head
  ir_->start_label(head_label);
  ir_->make_inst(spv::OpLoopMerge, merge_label, continue_label, spv::LoopControlMaskNone);
  ir_->make_inst(spv::OpBranch, body_label);

  // loop body
  ir_->start_label(body_label);
  push_loop_control_labels(continue_label, merge_label);
  stmt->body->accept(this);
  pop_loop_control_labels();
  ir_->make_inst(spv::OpBranch, continue_label);

  // loop continue
  ir_->start_label(continue_label);
  ir_->make_inst(spv::OpBranch, head_label);

  // loop merge
  ir_->start_label(merge_label);
}

void TaskCodegen::visit(WhileControlStmt *stmt) {
  spirv::Value cond_v = ops_->cast(ir_->bool_type(), ir_->query_value(stmt->cond->raw_name()));
  spirv::Value cond = ops_->eq(cond_v, ops_->cast(ir_->bool_type(), ir_->const_i32_zero_));
  spirv::Label then_label = ir_->new_label();
  spirv::Label merge_label = ir_->new_label();

  ir_->make_inst(spv::OpSelectionMerge, merge_label, spv::SelectionControlMaskNone);
  ir_->make_inst(spv::OpBranchConditional, cond, then_label, merge_label);
  ir_->start_label(then_label);
  ir_->make_inst(spv::OpBranch, current_merge_label());  // break;
  ir_->start_label(merge_label);
}

void TaskCodegen::visit(ContinueStmt *stmt) {
  auto stmt_in_off_for = [stmt]() {
    QD_ASSERT(stmt->scope != nullptr);
    if (auto *offl = stmt->scope->cast<OffloadedStmt>(); offl) {
      QD_ASSERT(offl->task_type == OffloadedStmt::TaskType::range_for ||
                offl->task_type == OffloadedStmt::TaskType::struct_for);
      return true;
    }
    return false;
  };
  if (stmt_in_off_for()) {
    // Return means end THIS main loop and start next loop, not exit kernel
    ir_->make_inst(spv::OpBranch, return_label());
  } else {
    ir_->make_inst(spv::OpBranch, current_continue_label());
  }
  gen_label_ = true;  // Only ContinueStmt will cause duplicate OpBranch,
                      // which should be eliminated
}

void TaskCodegen::emit_headers() {
  /*
  for (int root = 0; root < compiled_structs_.size(); ++root) {
    get_buffer_value({BufferType::Root, root});
  }
  */
  std::array<int, 3> group_size = {task_attribs_.advisory_num_threads_per_group, 1, 1};
  ops_->set_work_group_size(group_size);
  std::vector<spirv::Value> buffers = shared_array_binds_;
  // One buffer can be bound to different bind points, but every variable must occur only once in the
  // OpEntryPoint interface.
  std::unordered_set<spirv::Value, spirv::ValueHasher> entry_point_values;
  for (const auto &bb : task_attribs_.buffer_binds) {
    for (auto &it : buffer_value_map_) {
      if (it.first.first == bb.buffer) {
        entry_point_values.insert(it.second);
      }
    }
  }
  buffers.insert(buffers.end(), entry_point_values.begin(), entry_point_values.end());
  ir_->commit_kernel_function(kernel_function_, "main", buffers,
                              group_size);  // kernel entry
}

void TaskCodegen::generate_serial_kernel(OffloadedStmt *stmt) {
  task_attribs_.name = task_name_;
  task_attribs_.task_type = OffloadedTaskType::serial;
  task_attribs_.advisory_total_num_threads = 1;
  task_attribs_.advisory_num_threads_per_group = 1;
  // Slice 4 (Vulkan / Metal): propagate the `qd.checkpoint(...)` id off the offloaded statement onto the SPIR-V task
  // attribs so `GfxRuntime::launch_kernel`'s host-branch gating loop can skip / yield-check this task. Mirrors
  // `current_task->checkpoint_id = stmt->checkpoint_id;` in the LLVM codegen paths; without this every Vulkan/Metal
  // task would carry the field's `-1` default and every checkpoint body would run unconditionally on those backends.
  task_attribs_.checkpoint_id = stmt->checkpoint_id;

  // The computation for a single work is wrapped inside a function, so that
  // we can do grid-strided loop.
  ir_->start_function(kernel_function_);
  // Initialise the adstack overflow-signal accumulator before any user code so the zero-init dominates
  // every push site and the task-end read. See `ensure_any_overflow_signal_var` doc for details.
  ensure_any_overflow_signal_var();
  preload_ad_stack_metadata_strides();
  preload_ad_stack_metadata_entries();
  spirv::Value cond = ops_->eq(ops_->get_global_invocation_id(0),
                               ir_->uint_immediate_number(ir_->u32_type(), 0));  // if (gl_GlobalInvocationID.x > 0)
  spirv::Label then_label = ir_->new_label();
  spirv::Label merge_label = ir_->new_label();
  kernel_return_label_ = merge_label;

  ir_->make_inst(spv::OpSelectionMerge, merge_label, spv::SelectionControlMaskNone);
  ir_->make_inst(spv::OpBranchConditional, cond, then_label, merge_label);
  ir_->start_label(then_label);

  // serial kernel
  stmt->body->accept(this);

  ir_->make_inst(spv::OpBranch, merge_label);
  ir_->start_label(merge_label);
  emit_adstack_task_end_overflow_check();
  ir_->make_inst(spv::OpReturn);       // return;
  ir_->make_inst(spv::OpFunctionEnd);  // } Close kernel

  task_attribs_.buffer_binds = get_buffer_binds();
}

void TaskCodegen::gen_array_range(Stmt *stmt) {
  /* Fix issue 7493
   *
   * Prevent repeated range generation for the same array
   * when loop range has multiple dimensions.
   */
  if (ir_->check_value_existence(stmt->raw_name())) {
    return;
  }
  int num_operands = stmt->num_operands();
  for (int i = 0; i < num_operands; i++) {
    gen_array_range(stmt->operand(i));
  }
  offload_loop_motion_.insert(stmt);
  stmt->accept(this);
}

void TaskCodegen::generate_range_for_kernel(OffloadedStmt *stmt) {
  task_attribs_.name = task_name_;
  task_attribs_.task_type = OffloadedTaskType::range_for;
  // See `generate_serial_kernel`'s `checkpoint_id` comment.
  task_attribs_.checkpoint_id = stmt->checkpoint_id;

  task_attribs_.range_for_attribs = TaskAttributes::RangeForAttributes();
  auto &range_for_attribs = task_attribs_.range_for_attribs.value();
  range_for_attribs.const_begin = stmt->const_begin;
  range_for_attribs.const_end = stmt->const_end;
  range_for_attribs.begin = (stmt->const_begin ? stmt->begin_value : stmt->begin_offset);
  range_for_attribs.end = (stmt->const_end ? stmt->end_value : stmt->end_offset);

  ir_->start_function(kernel_function_);
  ensure_any_overflow_signal_var();
  preload_ad_stack_metadata_strides();
  preload_ad_stack_metadata_entries();
  const std::string total_elems_name("total_elems");
  spirv::Value total_elems;
  spirv::Value begin_expr_value;
  if (range_for_attribs.const_range()) {
    const int num_elems = range_for_attribs.end - range_for_attribs.begin;
    begin_expr_value = ir_->int_immediate_number(ir_->i32_type(), stmt->begin_value, false);  // Named Constant
    total_elems = ir_->int_immediate_number(ir_->i32_type(), num_elems,
                                            false);  // Named Constant
    task_attribs_.advisory_total_num_threads = num_elems;
  } else {
    spirv::Value end_expr_value;
    if (stmt->end_stmt) {
      // Range from args
      QD_ASSERT(stmt->const_begin);
      begin_expr_value = ir_->int_immediate_number(ir_->i32_type(), stmt->begin_value, false);
      gen_array_range(stmt->end_stmt);
      end_expr_value = ir_->query_value(stmt->end_stmt->raw_name());
    } else {
      // Range from gtmp / constant
      if (!stmt->const_begin) {
        spirv::Value begin_idx = ir_->make_value(spv::OpShiftRightArithmetic, ir_->i32_type(),
                                                 ir_->int_immediate_number(ir_->i32_type(), stmt->begin_offset),
                                                 ir_->int_immediate_number(ir_->i32_type(), 2));
        begin_expr_value = ir_->load_variable(
            ir_->struct_array_access(ir_->i32_type(), get_buffer_value(BufferType::GlobalTmps, PrimitiveType::i32),
                                     begin_idx),
            ir_->i32_type());
      } else {
        begin_expr_value = ir_->int_immediate_number(ir_->i32_type(), stmt->begin_value, false);  // Named Constant
      }
      if (!stmt->const_end) {
        spirv::Value end_idx = ir_->make_value(spv::OpShiftRightArithmetic, ir_->i32_type(),
                                               ir_->int_immediate_number(ir_->i32_type(), stmt->end_offset),
                                               ir_->int_immediate_number(ir_->i32_type(), 2));
        end_expr_value = ir_->load_variable(
            ir_->struct_array_access(ir_->i32_type(), get_buffer_value(BufferType::GlobalTmps, PrimitiveType::i32),
                                     end_idx),
            ir_->i32_type());
      } else {
        end_expr_value = ir_->int_immediate_number(ir_->i32_type(), stmt->end_value, true);
      }
    }
    total_elems = ops_->sub(end_expr_value, begin_expr_value);
    task_attribs_.advisory_total_num_threads = kMaxNumThreadsGridStrideLoop;

    // Try to extract `end_stmt` as a product of ExternalTensorShapeAlongAxisStmt so the runtime can compute the
    // actual iteration bound from the launch-time ndarray shapes and avoid dispatching `kMaxNumThreadsGridStrideLoop`
    // threads. Handles `end_stmt` itself being one shape-lookup, a BinaryOpStmt(Mul, ...) tree of shape-lookups, or
    // the same with ConstStmt(value=1) identity factors (Unit factors are common when `ndrange` has a batch dimension
    // of 1). Anything else -> leave the list empty and the advisory fallback keeps current behavior.
    //
    // M-line extension: scalar integer kernel arguments are accepted as leaves
    // too (`for __t in range(__n0 * __n1)` - the launcher-arg materialization
    // pattern mujoco_qd emits for every materialized kernel, including the
    // reverse-mode grad tasks whose ranges the frontend derives from the same
    // args). Each ArgLoadStmt leaf lands in `end_scalar_arg_product`; the
    // runtime multiplies the launch-time values. Without this, a 21-iteration
    // grad task inherits the 131072 advisory fallback and the per-thread
    // adstack heap sizing below requests `rows(65536) x stride(S * slots)` -
    // e.g. 14.36 GB for humanoid nw=1 at S=256, past Metal's maxBufferLength.
    std::function<bool(Stmt *, std::vector<TaskAttributes::RangeForAttributes::ArgShapeRef> &,
                       std::vector<TaskAttributes::RangeForAttributes::ArgScalarRef> &)>
        walk = [&](Stmt *s, std::vector<TaskAttributes::RangeForAttributes::ArgShapeRef> &refs,
                   std::vector<TaskAttributes::RangeForAttributes::ArgScalarRef> &scalar_refs) -> bool {
      if (!s)
        return false;
      if (auto *shape = s->cast<ExternalTensorShapeAlongAxisStmt>()) {
        TaskAttributes::RangeForAttributes::ArgShapeRef ref;
        ref.arg_id = shape->arg_id;
        ref.axis = shape->axis;
        refs.push_back(std::move(ref));
        return true;
      }
      if (auto *arg = s->cast<ArgLoadStmt>()) {
        // Scalar integer args only: single-level index, not a pointer load,
        // integer ret_type. The launch-arg index equals `arg_id[0]` here, so
        // the runtime reads it with `get_arg<intN_t>({arg_id[0]})`.
        if (arg->is_ptr || arg->arg_id.size() != 1)
          return false;
        const DataType &dt = arg->ret_type;
        if (!is_integral(dt))
          return false;
        TaskAttributes::RangeForAttributes::ArgScalarRef ref;
        ref.arg_id = arg->arg_id;
        ref.width = data_type_size(dt) == 8 ? 8 : 4;
        ref.is_signed = is_signed(dt) ? 1 : 0;
        scalar_refs.push_back(std::move(ref));
        return true;
      }
      if (auto *c = s->cast<ConstStmt>()) {
        return c->val.val_int32() == 1;  // identity factor only
      }
      if (auto *binop = s->cast<BinaryOpStmt>()) {
        // Mul distributes: cap is the product of children, each of which must itself reduce to a shape.
        if (binop->op_type == BinaryOpType::mul) {
          return walk(binop->lhs, refs, scalar_refs) && walk(binop->rhs, refs, scalar_refs);
        }
        // `qd.ndrange` wraps each axis in `max(X, 1)` to guarantee a positive iteration count even when
        // the shape is zero. For capping purposes `max(X, 1)` is safe to approximate as just X: when X >= 1
        // the max is X (exact), and when X == 0 the max is 1 (we overcap by one thread, which still
        // dispatches a single-iteration kernel rather than 131072 idle threads). So if one operand is a
        // ConstStmt(value=1), walk the other and accept.
        if (binop->op_type == BinaryOpType::max) {
          // `qd.ndrange` lowers each axis to `max(0, shape)` (and sometimes `max(1, shape)` on other code
          // paths) to guarantee a non-negative iteration count - ndarray shapes are always >= 0, so
          // max(0|1, X) == X on any input that actually reaches codegen. Treat either identity as
          // pass-through so we can keep capping through the guard.
          auto *lhs_const = binop->lhs->cast<ConstStmt>();
          auto *rhs_const = binop->rhs->cast<ConstStmt>();
          auto is_max_identity = [](ConstStmt *c) {
            if (!c)
              return false;
            int v = c->val.val_int32();
            return v == 0 || v == 1;
          };
          if (is_max_identity(lhs_const))
            return walk(binop->rhs, refs, scalar_refs);
          if (is_max_identity(rhs_const))
            return walk(binop->lhs, refs, scalar_refs);
        }
        return false;
      }
      return false;
    };
    if (stmt->end_stmt) {
      std::vector<TaskAttributes::RangeForAttributes::ArgShapeRef> refs;
      std::vector<TaskAttributes::RangeForAttributes::ArgScalarRef> scalar_refs;
      if (walk(stmt->end_stmt, refs, scalar_refs)) {
        if (!refs.empty()) {
          range_for_attribs.end_shape_product = std::move(refs);
        }
        if (!scalar_refs.empty()) {
          range_for_attribs.end_scalar_arg_product = std::move(scalar_refs);
        }
      }
    } else if (!stmt->const_end) {
      // M-line: gtmp-form range end. `cache_loop_invariant_global_vars` hoists
      // the original `range(arg * arg)` end into a leading serial task
      // (`global store [GlobalTmps(offset) <- mul-tree of ArgLoads]`) and the
      // range-for reads it back - so `end_stmt` is null here even though the
      // bound is launch-args-derivable. Scan the kernel root block's earlier
      // tasks for the store to this exact offset and reuse the same walker on
      // its value. First matching store wins (task order is the execution
      // order; the hoisted writer always runs before the range task).
      Block *root = stmt->parent;
      if (root != nullptr) {
        for (auto &task : root->statements) {
          if (task.get() == stmt)
            break;  // only tasks scheduled before the range task
          auto *offloaded = task->cast<OffloadedStmt>();
          if (offloaded == nullptr || offloaded->body == nullptr)
            continue;
          bool found = false;
          for (auto &s : offloaded->body->statements) {
            auto *store = s->cast<GlobalStoreStmt>();
            if (store == nullptr)
              continue;
            auto *dest = store->dest ? store->dest->cast<GlobalTemporaryStmt>() : nullptr;
            if (dest == nullptr || dest->offset != stmt->end_offset)
              continue;
            std::vector<TaskAttributes::RangeForAttributes::ArgShapeRef> refs;
            std::vector<TaskAttributes::RangeForAttributes::ArgScalarRef> scalar_refs;
            if (walk(store->val, refs, scalar_refs)) {
              if (!scalar_refs.empty()) {
                range_for_attribs.end_scalar_arg_product = std::move(scalar_refs);
                found = true;
              }
            }
            break;  // first store to this offset in this task decides
          }
          if (found)
            break;
        }
      }
    }
  }
  task_attribs_.advisory_num_threads_per_group = stmt->block_dim;
  ir_->debug_name(spv::OpName, begin_expr_value, "begin_expr_value");
  ir_->debug_name(spv::OpName, total_elems, total_elems_name);

  spirv::Value begin_ = ops_->add(ops_->cast(ir_->i32_type(), ops_->get_global_invocation_id(0)), begin_expr_value);
  ir_->debug_name(spv::OpName, begin_, "begin_");
  spirv::Value end_ = ops_->add(total_elems, begin_expr_value);
  ir_->debug_name(spv::OpName, end_, "end_");
  const std::string total_invocs_name = "total_invocs";
  // For now, |total_invocs_name| is equal to |total_elems|. Once we support
  // dynamic range, they will be different.
  // https://www.khronos.org/opengl/wiki/Compute_Shader#Inputs

  // HLSL & WGSL cross compilers do not support this builtin
  spirv::Value total_invocs = ops_->cast(
      ir_->i32_type(),
      ops_->mul(ops_->get_num_work_groups(0),
                ir_->uint_immediate_number(ir_->u32_type(), task_attribs_.advisory_num_threads_per_group, true)));
  /*
  const int group_x = (task_attribs_.advisory_total_num_threads +
                        task_attribs_.advisory_num_threads_per_group - 1) /
                      task_attribs_.advisory_num_threads_per_group;
  spirv::Value total_invocs = ir_->uint_immediate_number(
      ir_->i32_type(), group_x * task_attribs_.advisory_num_threads_per_group,
      false);
      */

  ir_->debug_name(spv::OpName, total_invocs, total_invocs_name);

  // Must get init label after making value(to make sure they are correct)
  spirv::Label init_label = ir_->current_label();
  spirv::Label head_label = ir_->new_label();
  spirv::Label body_label = ir_->new_label();
  spirv::Label continue_label = ir_->new_label();
  spirv::Label merge_label = ir_->new_label();
  ir_->make_inst(spv::OpBranch, head_label);

  // loop head
  ir_->start_label(head_label);
  spirv::PhiValue loop_var = ir_->make_phi(begin_.stype, 2);
  ir_->register_value("ii", loop_var);
  loop_var.set_incoming(0, begin_, init_label);
  spirv::Value loop_cond = ops_->lt(loop_var, end_);
  ir_->make_inst(spv::OpLoopMerge, merge_label, continue_label, spv::LoopControlMaskNone);
  ir_->make_inst(spv::OpBranchConditional, loop_cond, body_label, merge_label);

  // loop body
  ir_->start_label(body_label);
  push_loop_control_labels(continue_label, merge_label);

  // loop kernel
  stmt->body->accept(this);
  pop_loop_control_labels();
  ir_->make_inst(spv::OpBranch, continue_label);

  // loop continue
  ir_->start_label(continue_label);
  spirv::Value next_value = ops_->add(loop_var, total_invocs);
  loop_var.set_incoming(1, next_value, ir_->current_label());
  ir_->make_inst(spv::OpBranch, head_label);

  // loop merge
  ir_->start_label(merge_label);

  emit_adstack_task_end_overflow_check();
  ir_->make_inst(spv::OpReturn);
  ir_->make_inst(spv::OpFunctionEnd);

  task_attribs_.buffer_binds = get_buffer_binds();
}

void TaskCodegen::generate_struct_for_kernel(OffloadedStmt *stmt) {
  task_attribs_.name = task_name_;
  task_attribs_.task_type = OffloadedTaskType::struct_for;
  // See `generate_serial_kernel`'s `checkpoint_id` comment.
  task_attribs_.checkpoint_id = stmt->checkpoint_id;
  task_attribs_.advisory_total_num_threads = 65536;
  task_attribs_.advisory_num_threads_per_group = 128;

  // The computation for a single work is wrapped inside a function, so that
  // we can do grid-strided loop.
  ir_->start_function(kernel_function_);
  ensure_any_overflow_signal_var();
  preload_ad_stack_metadata_strides();
  preload_ad_stack_metadata_entries();

  auto listgen_buffer = get_buffer_value(BufferType::ListGen, PrimitiveType::u32);
  auto listgen_count_ptr = ir_->struct_array_access(ir_->u32_type(), listgen_buffer, ir_->const_i32_zero_);
  auto listgen_count = ir_->load_variable(listgen_count_ptr, ir_->u32_type());

  auto invoc_index = ops_->get_global_invocation_id(0);

  spirv::Label loop_head = ir_->new_label();
  spirv::Label loop_body = ir_->new_label();
  spirv::Label loop_merge = ir_->new_label();

  auto loop_index_var = ir_->alloca_variable(ir_->u32_type());
  ir_->store_variable(loop_index_var, invoc_index);

  ir_->make_inst(spv::OpBranch, loop_head);
  ir_->start_label(loop_head);
  // for (; index < list_size; index += gl_NumWorkGroups.x *
  // gl_WorkGroupSize.x)
  auto loop_index = ir_->load_variable(loop_index_var, ir_->u32_type());
  auto loop_cond = ir_->make_value(spv::OpULessThan, ir_->bool_type(), loop_index, listgen_count);
  ir_->make_inst(spv::OpLoopMerge, loop_merge, loop_body, spv::LoopControlMaskNone);
  ir_->make_inst(spv::OpBranchConditional, loop_cond, loop_body, loop_merge);
  {
    ir_->start_label(loop_body);
    auto listgen_index_ptr = ir_->struct_array_access(
        ir_->u32_type(), listgen_buffer, ops_->add(ir_->uint_immediate_number(ir_->u32_type(), 1), loop_index));
    auto listgen_index = ir_->load_variable(listgen_index_ptr, ir_->u32_type());

    // kernel
    ir_->register_value("ii", listgen_index);
    stmt->body->accept(this);

    // continue
    spirv::Value total_invocs = ops_->cast(
        ir_->u32_type(),
        ops_->mul(ops_->get_num_work_groups(0),
                  ir_->uint_immediate_number(ir_->u32_type(), task_attribs_.advisory_num_threads_per_group, true)));
    auto next_index = ops_->add(loop_index, total_invocs);
    ir_->store_variable(loop_index_var, next_index);
    ir_->make_inst(spv::OpBranch, loop_head);
  }
  ir_->start_label(loop_merge);

  emit_adstack_task_end_overflow_check();
  ir_->make_inst(spv::OpReturn);       // return;
  ir_->make_inst(spv::OpFunctionEnd);  // } Close kernel

  task_attribs_.buffer_binds = get_buffer_binds();
}

// Return the address in device memory for a global/storage-buffer access.
// Only works for device-buffer-backed pointers (via ptr_to_buffers_), not
// workgroup arrays - those already have a pointer from OpAccessChain.
spirv::Value TaskCodegen::at_buffer(const Stmt *ptr, DataType dt) {
  spirv::Value ptr_val = ir_->query_value(ptr->raw_name());

  if (ptr_val.stype.dt == PrimitiveType::u64) {
    auto elem_type = ir_->get_primitive_type(dt);
    auto ptr_elem_type = ir_->get_pointer_type(elem_type, spv::StorageClassPhysicalStorageBuffer);

    // Prefer base-pointer + OpPtrAccessChain when we have decomposed
    // components.  This makes SPIRV-Cross emit  base[index]  instead of
    // per-element  reinterpret_cast<device T*>(ulong_expr)  which
    // triggers a Metal shader compiler miscompilation bug when the stored
    // value is loop-invariant.
    auto comp_it = physical_ptr_components_.find(ptr);
    if (comp_it != physical_ptr_components_.end()) {
      auto &comp = comp_it->second;
      spirv::Value base_ptr = ir_->make_value(spv::OpConvertUToPtr, ptr_elem_type, comp.base_ptr);
      spirv::Value elem_ptr = ir_->make_value(spv::OpPtrAccessChain, ptr_elem_type, base_ptr, comp.element_index);
      elem_ptr.flag = ValueKind::kPhysicalPtr;
      return elem_ptr;
    }

    // Fallback: wrap in a single-member struct so that OpAccessChain
    // produces an lvalue.  SPIRV-Cross emits &expr for atomic operations;
    // without this wrapper the bare OpConvertUToPtr rvalue produces
    // invalid MSL on Metal.
    std::vector<std::tuple<spirv::SType, std::string, size_t>> members = {{elem_type, "_m0", 0}};
    auto wrapper_struct = ir_->create_struct_type(members);
    auto ptr_struct_type = ir_->get_pointer_type(wrapper_struct, spv::StorageClassPhysicalStorageBuffer);
    spirv::Value struct_ptr = ir_->make_value(spv::OpConvertUToPtr, ptr_struct_type, ptr_val);

    spirv::Value elem_ptr = ir_->make_value(spv::OpAccessChain, ptr_elem_type, struct_ptr, ir_->const_i32_zero_);
    elem_ptr.flag = ValueKind::kPhysicalPtr;
    return elem_ptr;
  }

  QD_ERROR_IF(!is_integral(ptr_val.stype.dt), "at_buffer failed, `ptr_val.stype.dt` is not integral. Stmt = {} : {}",
              ptr->name(), ptr->type_hint());

  spirv::Value buffer = get_buffer_value(ptr_to_buffers_.at(ptr), dt);
  size_t width = ir_->get_primitive_type_size(dt);
  spirv::Value idx_val = ir_->make_value(spv::OpShiftRightLogical, ptr_val.stype, ptr_val,
                                         ir_->uint_immediate_number(ptr_val.stype, size_t(std::log2(width))));
  spirv::Value ret = ir_->struct_array_access(ir_->get_primitive_type(dt), buffer, idx_val);
  return ret;
}

// For primitive float types, access the storage buffer through the native type view instead of
// the uint-punned view. SPIR-V / Vulkan treats each (descriptor_set, binding) as a distinct
// variable; `at_buffer` creates a new binding per (buffer, element_type) pair, so the u32 view
// of a buffer and its f32 view are different variables pointing to the same memory. Without an
// `Aliased` decoration the driver / SPIRV-Tools is free to assume they do not alias, meaning a
// plain `OpLoad` through the u32 view is not ordered against a preceding `OpAtomicFAddEXT` on
// the f32 view at the same address. The reverse-mode pattern `m.grad[i][j,k] += loss.grad;
// tmp = m.grad[i][j,k]; m.grad[i][j,k] = 0; n.grad += tmp * factor` hits this: the load reads
// the stale zero initial value, `tmp = 0`, and the adjoint never propagates (`test_ad_dynamic_index.py::
// test_matrix_non_constant_index[arch=vulkan]` asserts `0.0 == 1.0`). Using the native f32 view
// for plain load/store keeps them on the same binding as the atomic and removes the aliasing
// question entirely. Integer types (i32/u32/i16/u16/i8/u8) already route through their own uint
// view which matches the atomic path, so those stay as-is. `u1` stays on u8 because u1 has no
// native SPIR-V storage representation.
static DataType pick_buffer_access_type(DataType dt, const spirv::Value &ptr_val, spirv::IRBuilder &ir) {
  if (dt->is_primitive(PrimitiveTypeID::u1)) {
    return PrimitiveType::u8;
  }
  if (ptr_val.stype.dt == PrimitiveType::u64) {
    return dt;
  }
  // Explicit whitelist of the real primitives we route natively, replacing the prior open-ended `is_real(dt)`
  // predicate. Any future real-like primitive (e.g. a bfloat16, or an fp8 variant) would not have an audited SPIR-V
  // storage-capability story yet - rather than silently fall into the native-view branch, it must be added here
  // deliberately after the storage-capability plumbing for its bit width is confirmed (see the
  // `CapabilityStorageBuffer{8,16}BitAccess` emissions in `spirv_ir_builder.cpp`).
  if (dt->is_primitive(PrimitiveTypeID::f16) || dt->is_primitive(PrimitiveTypeID::f32) ||
      dt->is_primitive(PrimitiveTypeID::f64)) {
    return dt;
  }
  return ir.get_quadrants_uint_type(dt);
}

spirv::Value TaskCodegen::load_buffer(const Stmt *ptr, DataType dt, bool is_volatile) {
  spirv::Value ptr_val = ir_->query_value(ptr->raw_name());

  DataType qd_buffer_type = pick_buffer_access_type(dt, ptr_val, *ir_);

  auto buf_ptr = at_buffer(ptr, qd_buffer_type);
  // The Metal-global `use_volatile_buffer_access_` flag (set on every buffer in the constructor) marks the storage
  // *buffer* as volatile, which protects against MoltenVK's coarse-grained LICM bug.  `is_volatile` here is a
  // per-load opt-in for `qd.volatile_load`: the OpLoad itself carries the `Volatile` `MemoryAccess` mask so the
  // SPIR-V optimiser cannot forward / merge this specific read with prior reads of the same address, even when
  // the surrounding buffer is not blanket-decorated.
  //
  // A5 (mujocoqd/compiler-line): the blanket *variable-level* Volatile decoration alone does not stop
  // MoltenVK/SPIRV-Cross from caching an element load across a loop-carried read-modify-write when the RMW sits
  // inside a branch (conditional accumulate into one array element loses every iteration but the last; cpu is
  // correct on the identical code).  The per-*access* `Volatile` mask does propagate into MSL as a re-read on
  // every use, so on Metal every buffer load takes the volatile path.  Perf: re-read semantics only block
  // load caching; measure with the usual bench suite and revisit by restricting to aliases-of-written buffers
  // if it regresses.
  const bool volatile_access = is_volatile || use_volatile_buffer_access_;
  auto val_bits = volatile_access ? ir_->load_variable_volatile(buf_ptr, ir_->get_primitive_type(qd_buffer_type))
                                  : ir_->load_variable(buf_ptr, ir_->get_primitive_type(qd_buffer_type));
  if (dt->is_primitive(PrimitiveTypeID::u1))
    return ops_->cast(ir_->bool_type(), val_bits);
  return qd_buffer_type == dt ? val_bits : ir_->make_value(spv::OpBitcast, ir_->get_primitive_type(dt), val_bits);
}

void TaskCodegen::store_buffer(const Stmt *ptr, spirv::Value val) {
  spirv::Value ptr_val = ir_->query_value(ptr->raw_name());

  DataType qd_buffer_type = pick_buffer_access_type(val.stype.dt, ptr_val, *ir_);
  if (val.stype.dt->is_primitive(PrimitiveTypeID::u1)) {
    // Stores go through i8 (matching the original path) so a signed i1 narrowing is preserved.
    qd_buffer_type = PrimitiveType::i8;
  }

  auto buf_ptr = at_buffer(ptr, qd_buffer_type);
  spirv::Value val_bits;
  if (val.stype.dt == qd_buffer_type) {
    val_bits = val;
  } else if (val.stype.dt->is_primitive(PrimitiveTypeID::u1)) {
    // SPIR-V `OpBitcast` rejects bool operands (spec: operand must be numerical scalar / vector or pointer). A direct
    // `OpBitcast %char %bool_val` for a `u1` field / ndarray store would validate as `Expected input to be a pointer or
    // int or float vector or scalar: Bitcast`; most drivers ignore that and crash inside the pipeline compiler
    // (observed on Mesa RADV: a hard SIGSEGV inside `libvulkan_radeon.so::create_compute_pipeline` the moment the
    // offending kernel is registered). Route through `SpirvOperations::cast`, which lowers `bool -> int` to `OpSelect`
    // picking `1` or `0` of the target type - the canonical spec-compliant way to widen a bool, matching what
    // `load_buffer` already does on the reverse path and keeping the "bool serialises as 0 / 1" behaviour every user of
    // `to_numpy()` / `from_numpy()` depends on.
    val_bits = ops_->cast(ir_->get_primitive_type(qd_buffer_type), val);
  } else {
    val_bits = ir_->make_value(spv::OpBitcast, ir_->get_primitive_type(qd_buffer_type), val);
  }
  ir_->store_variable(buf_ptr, val_bits);
}

spirv::Value TaskCodegen::get_buffer_value(BufferInfo buffer, DataType dt) {
  return get_buffer_value(buffer, ir_->get_primitive_type(dt));
}

// perf/spirv-vector: SType-keyed variant so a `BufferType::AdStackHeapFloat` view can be declared
// with a vector element type (rt_array<vec4>) while the scalar f32 view stays untouched. The
// (BufferInfo, type-id) key / Aliased-decoration machinery is shared verbatim.
spirv::Value TaskCodegen::get_buffer_value(BufferInfo buffer, const spirv::SType &type) {
  auto key = std::make_pair(buffer, type.id);

  const auto it = buffer_value_map_.find(key);
  if (it != buffer_value_map_.end()) {
    return it->second;
  }

  if (buffer.type == BufferType::Args) {
    compile_args_struct();

    buffer_binding_map_[key] = 0;
    buffer_value_map_[key] = args_buffer_value_;
    return args_buffer_value_;
  }

  if (buffer.type == BufferType::Rets) {
    compile_ret_struct();

    buffer_binding_map_[key] = 1;
    buffer_value_map_[key] = ret_buffer_value_;
    return ret_buffer_value_;
  }

  // Binding head starts at 2, so we don't break args and rets
  int binding = binding_head_++;
  buffer_binding_map_[key] = binding;

  spirv::Value buffer_value = ir_->buffer_argument(type, 0, binding, buffer_instance_name(buffer));
  if (use_volatile_buffer_access_) {
    ir_->decorate(spv::OpDecorate, buffer_value, spv::DecorationVolatile);
  }
  buffer_value_map_[key] = buffer_value;

  // Type-punned views of the same underlying `VkBuffer` need an explicit `Aliased` decoration. Every
  // `(BufferInfo, element_type)` pair here gets its own `OpVariable` with a fresh `DescriptorSet` /
  // `Binding`, so a field read through the `u32` view and a preceding `OpAtomicFAddEXT` through the
  // `f32` view are separate SPIR-V variables pointing to the same memory. Without `Aliased` the
  // driver is spec-free to assume they don't alias, and the plain load is not ordered against the
  // atomic write -- the load reads the stale zero initial value and the reverse-mode adjoint silently
  // drops to zero (`test_ad_dynamic_index.py::test_matrix_non_constant_index[arch=vulkan]` reproduces
  // this on every device that exposes `shaderBufferFloat32AtomicAdd`).
  //
  // The aliasing hazard applies across every pairing of views on the same buffer, not just
  // (native-float atomic, plain load): the CAS-emulation atomic path on devices without
  // `shaderBufferFloat32AtomicAdd` routes float atomics through the `u32` view while other sites may
  // emit atomics min / max / mul directly against the `u32` view -- each such pairing against a
  // plain-load-through-any-view needs the same decoration. Decorating here rather than at first
  // `at_buffer` call keeps the fix independent of which call site happens to introduce the second
  // view.
  //
  // Decorate lazily: a single-view buffer stays un-decorated (no perf cost from disabled
  // cross-variable scheduling optimizations), and only when a buffer gets its second distinct view do
  // we retroactively decorate every view -- existing ones through the id-set guard below, and the new
  // one unconditionally in the same sweep.
  auto &views = buffer_views_by_buffer_[buffer];
  views.push_back(buffer_value);
  if (views.size() >= 2) {
    for (const auto &v : views) {
      if (aliased_decorated_buffer_ids_.insert(v.id).second) {
        ir_->decorate(spv::OpDecorate, v, spv::DecorationAliased);
      }
    }
  }
  QD_TRACE("buffer name = {}, value = {}", buffer_instance_name(buffer), buffer_value.id);

  return buffer_value;
}

spirv::Value TaskCodegen::make_pointer(size_t offset) {
  if (use_64bit_pointers) {
    // This is hacky, should check out how to encode uint64 values in spirv
    return ir_->uint_immediate_number(ir_->u64_type(), offset);
  } else {
    return ir_->uint_immediate_number(ir_->u32_type(), uint32_t(offset));
  }
}

void TaskCodegen::compile_args_struct() {
  if (!ctx_attribs_->has_args())
    return;

  // Generate struct IR
  tinyir::Block blk;
  std::unordered_map<std::vector<int>, const tinyir::Type *, hashing::Hasher<std::vector<int>>> element_types;
  std::unordered_map<std::vector<int>, const quadrants::lang::Type *, hashing::Hasher<std::vector<int>>>
      element_quadrants_types;
  std::vector<const tinyir::Type *> root_element_types;
  bool has_buffer_ptr = caps_->get(DeviceCapability::spirv_has_physical_storage_buffer);
  std::function<void(const std::vector<int> &indices, const Type *type)> add_types_to_element_types =
      [&](const std::vector<int> &indices, const Type *type) {
        auto spirv_type = translate_ti_type(blk, type, has_buffer_ptr);
        if (auto struct_type = type->cast<quadrants::lang::StructType>()) {
          for (int j = 0; j < struct_type->elements().size(); ++j) {
            std::vector<int> indices_copy = indices;
            indices_copy.push_back(j);
            add_types_to_element_types(indices_copy, struct_type->elements()[j].type);
          }
        }
        element_quadrants_types[indices] = type;
        element_types[indices] = spirv_type;
      };
  for (int i = 0; i < ctx_attribs_->args_type()->elements().size(); i++) {
    auto *type = ctx_attribs_->args_type()->elements()[i].type;
    auto spirv_type = translate_ti_type(blk, type, has_buffer_ptr);
    element_types[{i}] = spirv_type;
    element_quadrants_types[{i}] = type;
    root_element_types.push_back(spirv_type);
    if (auto struct_type = type->cast<quadrants::lang::StructType>()) {
      for (int j = 0; j < struct_type->elements().size(); ++j) {
        add_types_to_element_types({i, j}, struct_type->elements()[j].type);
      }
    }
  }
  const tinyir::Type *struct_type = blk.emplace_back<StructType>(root_element_types);

  // Reduce struct IR
  std::unordered_map<const tinyir::Type *, const tinyir::Type *> old2new;
  auto reduced_blk = ir_reduce_types(&blk, old2new);
  struct_type = old2new[struct_type];

  for (auto &element : root_element_types) {
    element = old2new[element];
  }
  for (auto &element : element_types) {
    element.second = old2new[element.second];
  }

  // Layout & translate to SPIR-V
  STD140LayoutContext layout_ctx;
  auto ir2spirv_map = ir_translate_to_spirv(reduced_blk.get(), layout_ctx, ir_.get());
  args_struct_type_.id = ir2spirv_map[struct_type];

  // Must use the same type in ArgLoadStmt as in the args struct,
  // otherwise the validation will fail.
  for (auto &element : element_types) {
    spirv::SType spirv_type;
    spirv_type.id = ir2spirv_map.at(element.second);
    spirv_type.dt = element_quadrants_types[element.first];
    args_struct_types_[element.first] = spirv_type;
  }

  args_buffer_value_ = ir_->uniform_struct_argument(args_struct_type_, 0, 0, "args");
}

void TaskCodegen::compile_ret_struct() {
  if (!ctx_attribs_->has_rets())
    return;

  // Generate struct IR
  tinyir::Block blk;
  std::vector<const tinyir::Type *> element_types;
  bool has_buffer_ptr = caps_->get(DeviceCapability::spirv_has_physical_storage_buffer);
  for (auto &element : ctx_attribs_->rets_type()->elements()) {
    element_types.push_back(translate_ti_type(blk, element.type, has_buffer_ptr));
  }
  const tinyir::Type *struct_type = blk.emplace_back<StructType>(element_types);

  // Reduce struct IR
  std::unordered_map<const tinyir::Type *, const tinyir::Type *> old2new;
  auto reduced_blk = ir_reduce_types(&blk, old2new);
  struct_type = old2new[struct_type];

  for (auto &element : element_types) {
    element = old2new[element];
  }

  // Layout & translate to SPIR-V
  STD430LayoutContext layout_ctx;
  auto ir2spirv_map = ir_translate_to_spirv(reduced_blk.get(), layout_ctx, ir_.get());
  ret_struct_type_.id = ir2spirv_map[struct_type];

  rets_struct_types_.resize(element_types.size());
  for (int i = 0; i < element_types.size(); i++) {
    rets_struct_types_[i].id = ir2spirv_map.at(element_types[i]);
    if (i < ctx_attribs_->rets_type()->elements().size()) {
      rets_struct_types_[i].dt = ctx_attribs_->rets_type()->get_element_type(std::array{i});
    } else {
      rets_struct_types_[i].dt = PrimitiveType::i32;
    }
  }

  ret_buffer_value_ = ir_->buffer_struct_argument(ret_struct_type_, 0, 1, "rets");
}

std::vector<BufferBind> TaskCodegen::get_buffer_binds() {
  std::vector<BufferBind> result;
  for (auto &[key, val] : buffer_binding_map_) {
    result.push_back(BufferBind{key.first, int(val)});
  }
  return result;
}

// --- AdStack (autodiff local-variable history stack) for SPIR-V ---
// Primal and adjoint history lives in two per-dispatch StorageBuffers: one of Array<f32> bound as
// BufferType::AdStackHeapFloat (for f32-valued adstacks) and one of Array<i32> bound as BufferType::AdStackHeapInt
// (for i32 and u1 adstacks; u1 is stored as i32 because OpTypeBool has no defined storage layout and
// `get_array_type` already applies the same bool->int remap on the Function-scope path). Each SPIR-V invocation
// owns a contiguous slice sized at `ad_stack_heap_per_thread_stride_*` elements of the respective type; within
// that slice, each adstack holds `max_size` primals followed by `max_size` adjoints. The runtime reads
// `task_attribs.ad_stack_heap_per_thread_stride_(float|int)` and multiplies by the dispatched invocation count
// to size each buffer at launch. `count_var` stays in Function-scope because it is just one u32 per adstack and
// is hot on every push/pop, so keeping it on-chip avoids a device-memory round-trip per push.
//
// Heap storage is required on Metal/MoltenVK because the per-thread shader private-memory budget (a few dozen
// KB per invocation) is too small for deeply nested reverse-mode kernels. A kernel that declares on the order
// of 100+ u1/i32 adstack slots at default capacity 256 easily exceeds that budget (e.g. ~130 KB per thread),
// so all such adstacks must live in device memory, not on-chip.
//
// Other primitive types (f64, i64, ...) are rejected outright by `visit(AdStackAllocaStmt)`. Add dedicated
// f64/i64 heap buffers if support for those element types becomes necessary.

spirv::Value TaskCodegen::get_ad_stack_heap_buffer_float() {
  if (ad_stack_heap_buffer_float_.id == 0) {
    ad_stack_heap_buffer_float_ = get_buffer_value({BufferType::AdStackHeapFloat}, PrimitiveType::f32);
  }
  return ad_stack_heap_buffer_float_;
}

spirv::Value TaskCodegen::get_ad_stack_metadata_buffer() {
  if (ad_stack_metadata_buffer_.id == 0) {
    ad_stack_metadata_buffer_ = get_buffer_value({BufferType::AdStackMetadata}, PrimitiveType::u32);
  }
  return ad_stack_metadata_buffer_;
}

spirv::Value TaskCodegen::get_ad_stack_metadata_stride_float() {
  if (ad_stack_metadata_stride_float_.id == 0) {
    spirv::Value buf = get_ad_stack_metadata_buffer();
    spirv::Value ptr = ir_->struct_array_access(ir_->u32_type(), buf, ir_->uint_immediate_number(ir_->i32_type(), 0));
    ad_stack_metadata_stride_float_ = ir_->load_variable(ptr, ir_->u32_type());
  }
  return ad_stack_metadata_stride_float_;
}

spirv::Value TaskCodegen::get_ad_stack_metadata_stride_int() {
  if (ad_stack_metadata_stride_int_.id == 0) {
    spirv::Value buf = get_ad_stack_metadata_buffer();
    spirv::Value ptr = ir_->struct_array_access(ir_->u32_type(), buf, ir_->uint_immediate_number(ir_->i32_type(), 1));
    ad_stack_metadata_stride_int_ = ir_->load_variable(ptr, ir_->u32_type());
  }
  return ad_stack_metadata_stride_int_;
}

// Seed the two memoized stride loads at the task entry block so the cached SSA ids dominate every adstack heap
// access in the body. The getters above memoize the OpLoad emitted at their first call site; without this preload
// the first f32 (or i32) heap access of the task can sit inside a conditional block - e.g. one arm of an `if`
// whose sibling arm also hits the heap - and every access in a sibling block would then reuse an SSA id that does
// not dominate it. `spirv-val` rejects such a module (SPIR-V section 2.16), and SPIRV-Cross silently emits the
// reused id as a plain uninitialized MSL variable: the per-thread heap base `row_id * stride` collapses to
// whatever the garbage register holds (typically 0), racing every thread of the dispatch onto the same heap row
// and corrupting reverse-mode gradients on Metal. Gated on the pre-pass adstack count so tasks without adstacks
// do not bind the AdStackMetadata buffer at all; tasks with adstacks always read it anyway, so the preload adds
// no binding and at most one dead u32 load when only one of the two heaps is used.
void TaskCodegen::preload_ad_stack_metadata_strides() {
  if (num_ad_stacks_ == 0) {
    return;
  }
  get_ad_stack_metadata_stride_float();
  get_ad_stack_metadata_stride_int();
}

// perf/adstack-meta-lift (QD_ADSTACK_META_LIFT): pre-scan the task body in the exact IR order
// `visit(AdStackAllocaStmt)` will see (Block statements in order; IfStmt true-then-false;
// Range/Struct/While bodies), accept exactly the visitor's alloca type set (vector slot OR
// f32/i32/u1), and bucket each accepted alloca under its OUTERMOST enclosing loop statement
// (nullptr bucket = no loop ancestor = task entry). Bucket loads are emitted by
// `emit_ad_stack_meta_lift_bucket` at the loop's preheader (visitor entry of the loop statement)
// or at the task entry, so every later `visit(AdStackAllocaStmt)` adopts the preheader-cached SSA
// ids (which dominate all use sites by construction) instead of emitting the loads at the alloca's
// IR position - which in reverse-grad kernels sits inside the guard-replay loops: there the
// blanket-volatile metadata buffer (metal) re-reads device memory on every iteration for
// dispatch-constant values (~2240 loads / world / launch on kinematics_tree reverse, §一百一十六).
// The buffer is immutable during the main kernel (host-published per launch; the on-device sizer
// runs on its own `submit_synced` cmdlist before the main kernel is recorded), so the lifted
// loads read identical values - numerics are bitwise unchanged, only the load count drops.
//
// Fail-safes: (1) the scan-accepted set is a subset of the visitor-accepted set (identical
// predicate), so scan-assigned metadata indices are always in bounds; (2) `visit(AdStackAllocaStmt)`
// adopts a preloaded entry only when the stmt is found, its bucket was actually emitted
// (`offset_val.id != 0`), and the scan-assigned stack_id matches the visitor's own - any drift
// (container kinds the scan misses, order divergence) falls back to site-local
// `ensure_ad_stack_metadata_loaded`; orphaned loads stay dead code the backend discards.
void TaskCodegen::preload_ad_stack_metadata_entries() {
  if (!ad_stack_meta_lift_enabled_ || num_ad_stacks_ == 0) {
    return;
  }
  uint32_t scan_stack_id = 0;
  std::vector<const Stmt *> loop_stack;
  std::function<void(IRNode *)> scan = [&](IRNode *node) {
    if (auto *blk = dynamic_cast<Block *>(node)) {
      for (auto &s : blk->statements) {
        scan(s.get());
      }
    } else if (auto *alloca = dynamic_cast<AdStackAllocaStmt *>(node)) {
      // Mirror visit(AdStackAllocaStmt)'s accepted-type dispatch exactly. Unsupported dtypes would
      // QD_ERROR in the visitor; the scan simply skips them so the entry-load count can never
      // exceed the count the visitor will actually allocate metadata indices for.
      const bool vec_slot = is_vector_adstack_slot_dtype(alloca->ret_type);
      const bool scalar_ok = alloca->ret_type == PrimitiveType::f32 ||
                             alloca->ret_type == PrimitiveType::i32 || alloca->ret_type == PrimitiveType::u1;
      if (vec_slot || scalar_ok) {
        // stack_id numbering must count EVERY visitor-accepted alloca in pre-order (root ones
        // included) or every later id shifts and the visitor's cross-check rejects them all.
        const uint32_t my_scan_stack_id = scan_stack_id++;
        // Root-level allocas (no IR loop ancestor) keep site-local emission: their loads already
        // execute once per thread (the codegen grid-stride wrapper iterates ~once per thread), so
        // lifting buys nothing and only extends live ranges - measured +33% ktime on
        // next_activation reverse (282 root allocas) when lifted unconditionally. Allocas inside
        // at least one IR loop (guard-replay loops) are the dynamic-amplification case the lift
        // targets.
        if (loop_stack.empty()) {
          return;
        }
        AdStackMetaLiftVals vals;
        vals.scan_stack_id = my_scan_stack_id;
        ad_stack_meta_lift_vals_[alloca] = vals;
        ad_stack_meta_lift_buckets_[loop_stack.front()].push_back(alloca);
      }
    } else if (auto *if_stmt = dynamic_cast<IfStmt *>(node)) {
      if (if_stmt->true_statements)
        scan(if_stmt->true_statements.get());
      if (if_stmt->false_statements)
        scan(if_stmt->false_statements.get());
    } else if (auto *range_for = dynamic_cast<RangeForStmt *>(node)) {
      loop_stack.push_back(range_for);
      scan(range_for->body.get());
      loop_stack.pop_back();
    } else if (auto *struct_for = dynamic_cast<StructForStmt *>(node)) {
      loop_stack.push_back(struct_for);
      scan(struct_for->body.get());
      loop_stack.pop_back();
    } else if (auto *while_stmt = dynamic_cast<WhileStmt *>(node)) {
      loop_stack.push_back(while_stmt);
      scan(while_stmt->body.get());
      loop_stack.pop_back();
    }
  };
  scan(task_ir_->body.get());
}

// Emit the metadata load pair (+ derived adjoint offset) for every alloca bucketed under
// `loop_stmt` at the CURRENT insertion point. Callers place the insertion point at a loop
// statement's visitor entry - i.e. the loop's preheader - so the emitted ids dominate every use
// site of the bucket. Safe to call twice for the same bucket (second call is a no-op). Root
// allocas are never bucketed (site-local; see the scan above).
void TaskCodegen::emit_ad_stack_meta_lift_bucket(const Stmt *loop_stmt) {
  if (!ad_stack_meta_lift_enabled_) {
    return;
  }
  auto bucket_it = ad_stack_meta_lift_buckets_.find(loop_stmt);
  if (bucket_it == ad_stack_meta_lift_buckets_.end()) {
    return;
  }
  spirv::Value buf = get_ad_stack_metadata_buffer();
  for (const AdStackAllocaStmt *alloca : bucket_it->second) {
    AdStackMetaLiftVals &vals = ad_stack_meta_lift_vals_[alloca];
    if (vals.offset_val.id != 0) {
      continue;  // already emitted (duplicate visitor entry / re-walked loop)
    }
    const uint32_t stack_id = vals.scan_stack_id;
    const uint32_t header = 2;  // slots 0, 1 are the two strides
    spirv::Value off_idx = ir_->uint_immediate_number(ir_->i32_type(), header + 2u * stack_id);
    spirv::Value max_idx = ir_->uint_immediate_number(ir_->i32_type(), header + 2u * stack_id + 1);
    spirv::Value off_ptr = ir_->struct_array_access(ir_->u32_type(), buf, off_idx);
    spirv::Value max_ptr = ir_->struct_array_access(ir_->u32_type(), buf, max_idx);
    vals.offset_val = ir_->load_variable(off_ptr, ir_->u32_type());
    vals.max_size_val = ir_->load_variable(max_ptr, ir_->u32_type());
    // Adjacent-offset derivation identical to ensure_ad_stack_metadata_loaded: float-heap slots
    // only; vector slots advance the adjoint half by max_size * padded slot width.
    const bool vec_slot = is_vector_adstack_slot_dtype(alloca->ret_type);
    const bool is_float_heap = vec_slot || alloca->ret_type == PrimitiveType::f32;
    if (is_float_heap) {
      if (vec_slot) {
        vals.adjoint_offset_val =
            ops_->add(vals.offset_val, ops_->mul(vals.max_size_val,
                                               ir_->uint_immediate_number(
                                                   ir_->u32_type(), vec_slot_padded_width(alloca->ret_type))));
      } else {
        vals.adjoint_offset_val = ops_->add(vals.offset_val, vals.max_size_val);
      }
    }
  }
}

spirv::Value TaskCodegen::get_ad_stack_heap_thread_base_float() {
  // `row_id * per_thread_stride`. `row_id` is loaded fresh at every call from the Function-scope
  // `ad_stack_row_id_var_float_` (declared at the first alloca visit, written at the float Lowest Common Ancestor (LCA)
  // block claim site), and the resulting OpIMul lives in the call-site's basic block. Re-emitting per call site (rather
  // than caching one `row_id * stride` SSA at the alloca site and reusing it at every push / load-top) is mandatory:
  // `row_id` is a Function-scope variable load, so every load yields a fresh SSA whose definition lives in the loading
  // block; reusing one SSA across sibling blocks of the LCA would violate SPIR-V section 2.16 dominance. The cost is
  // cheap (one OpLoad + one OpIMul per push / load-top) and spirv-opt / spirv-cross can still hoist or CSE redundant
  // loads within a single basic block. Widened to u64 when the device has Int64 because `row_id * stride` can wrap u32
  // on deeply-allocated kernels and a silent wrap aliases threads into one another's heap slice.
  spirv::Value row_id = ir_->load_variable(ad_stack_row_id_var_float_, ir_->u32_type());
  spirv::Value stride_u32 = get_ad_stack_metadata_stride_float();
  if (caps_->get(DeviceCapability::spirv_has_int64)) {
    // `make_value(OpUConvert, ...)` directly rather than `ops_->cast()`: `cast()` between two unsigned integer types of
    // different widths emits `OpUConvert` followed by `OpBitcast` to `dst_type`, and with widening u32->u64 both sides
    // are already unsigned, so the trailing `OpBitcast(u64, u64)` has identical operand and result types - which SPIR-V
    // section 3.42.16 forbids; `spirv-val` rejects the shader and MoltenVK may silently refuse to compile it.
    spirv::Value row_id_u64 = ir_->make_value(spv::OpUConvert, ir_->u64_type(), row_id);
    spirv::Value stride_u64 = ir_->make_value(spv::OpUConvert, ir_->u64_type(), stride_u32);
    return ops_->mul(row_id_u64, stride_u64);
  }
  return ops_->mul(row_id, stride_u32);
}

spirv::Value TaskCodegen::ad_stack_heap_float_ptr(spirv::Value slot_offset, spirv::Value count) {
  spirv::Value base = get_ad_stack_heap_thread_base_float();
  spirv::SType idx_type = caps_->get(DeviceCapability::spirv_has_int64) ? ir_->u64_type() : ir_->u32_type();
  // `slot_offset` is a u32 load from the metadata buffer; widen it to the index type alongside `count`. See
  // `get_ad_stack_heap_thread_base_float` for why we widen via `OpUConvert` directly.
  spirv::Value offset_idx = caps_->get(DeviceCapability::spirv_has_int64)
                                ? ir_->make_value(spv::OpUConvert, idx_type, slot_offset)
                                : slot_offset;
  spirv::Value count_idx =
      caps_->get(DeviceCapability::spirv_has_int64) ? ir_->make_value(spv::OpUConvert, idx_type, count) : count;
  spirv::Value heap_index = ops_->add(ops_->add(base, offset_idx), count_idx);
  return ir_->struct_array_access(ir_->f32_type(), get_ad_stack_heap_buffer_float(), heap_index);
}

// perf/spirv-vector: the vec4-granular view of the SAME float-heap buffer. All index arithmetic
// stays in f32-elem units (identical to `ad_stack_heap_float_ptr`, with `count` scaled by the
// slot's f32-elem width); the final `>> 2` converts to a vec4 index. The shift is exact because
// every operand is a multiple of 4 by construction: the per-thread stride folds only 1-elem scalar
// slots (addressed through the f32 view, never this one) and vector slots whose width is a whole
// number of 4-elem vec4 granules (`vec_slot_padded_width`), and vector slot offsets are prefix
// sums of those same 4-multiple advances on the publisher side. perf/metal-slotw: the per-slot
// width is now a parameter - wide (>4-lane) slots span ceil(n/4) vec4 granules and the caller
// addresses individual granules through `extra_elem_offset` (a multiple of 4).
spirv::Value TaskCodegen::get_ad_stack_heap_buffer_vec4() {
  if (ad_stack_heap_buffer_vec4_.id == 0) {
    spirv::SType vec4 = ir_->get_vector_type(ir_->f32_type(), kVecSlotWidthF32Elems);
    ad_stack_heap_buffer_vec4_ = get_buffer_value({BufferType::AdStackHeapFloat}, vec4);
  }
  return ad_stack_heap_buffer_vec4_;
}

spirv::Value TaskCodegen::ad_stack_heap_vec4_ptr(spirv::Value slot_offset,
                                                 spirv::Value slot_count,
                                                 uint32_t slot_width_elems,
                                                 uint32_t extra_elem_offset) {
  spirv::Value base = get_ad_stack_heap_thread_base_float();
  spirv::SType idx_type = caps_->get(DeviceCapability::spirv_has_int64) ? ir_->u64_type() : ir_->u32_type();
  spirv::Value offset_idx = caps_->get(DeviceCapability::spirv_has_int64)
                                ? ir_->make_value(spv::OpUConvert, idx_type, slot_offset)
                                : slot_offset;
  spirv::Value count_idx = caps_->get(DeviceCapability::spirv_has_int64)
                               ? ir_->make_value(spv::OpUConvert, idx_type, slot_count)
                               : slot_count;
  // f32-elem address: base + offset + count * slot_width + extra.
  spirv::Value width = ir_->uint_immediate_number(idx_type, slot_width_elems);
  spirv::Value scaled = ops_->mul(count_idx, width);
  if (extra_elem_offset != 0) {
    scaled = ops_->add(scaled, ir_->uint_immediate_number(idx_type, extra_elem_offset));
  }
  spirv::Value heap_index = ops_->add(ops_->add(base, offset_idx), scaled);
  // vec4-granular index (exact: every term is 4-elem aligned, see the comment above).
  spirv::Value shift = ir_->uint_immediate_number(idx_type, 2);
  spirv::Value vec4_index = ir_->make_value(spv::OpShiftRightLogical, idx_type, heap_index, shift);
  return ir_->struct_array_access(ir_->get_vector_type(ir_->f32_type(), kVecSlotWidthF32Elems),
                                  get_ad_stack_heap_buffer_vec4(), vec4_index);
}

spirv::Value TaskCodegen::get_ad_stack_heap_buffer_int() {
  if (ad_stack_heap_buffer_int_.id == 0) {
    ad_stack_heap_buffer_int_ = get_buffer_value({BufferType::AdStackHeapInt}, PrimitiveType::i32);
  }
  return ad_stack_heap_buffer_int_;
}

spirv::Value TaskCodegen::get_ad_stack_heap_thread_base_int() {
  // Eager `gl_GlobalInvocationID * stride_int` per-thread layout. The int heap backs loop-index recovery and if-branch
  // flag adstacks, which the autodiff pass emits unconditionally at the offload body root for reverse-pass control-flow
  // replay; folding those root-level pushes into the float lazy-row-claim Lowest Common Ancestor (LCA) block
  // computation would pull the LCA up to the offload root and eliminate the float-heap savings. Per-thread layout is
  // correctness-equivalent to the prior single-counter mechanism for the int heap and keeps the heap allocation
  // trivially predictable at `dispatched_threads * stride_int * sizeof(i32)` - small enough not to matter (per-thread
  // int strides typically stay in the tens of i32 entries, two orders of magnitude below the float strides whose
  // worst-case footprint motivated this change). The same u64 widening rule applies for the same wrap-aliasing reason
  // as the float counterpart.
  spirv::Value row_id = ops_->get_global_invocation_id(0);
  spirv::Value stride_u32 = get_ad_stack_metadata_stride_int();
  if (caps_->get(DeviceCapability::spirv_has_int64)) {
    spirv::Value row_id_u64 = ir_->make_value(spv::OpUConvert, ir_->u64_type(), row_id);
    spirv::Value stride_u64 = ir_->make_value(spv::OpUConvert, ir_->u64_type(), stride_u32);
    return ops_->mul(row_id_u64, stride_u64);
  }
  return ops_->mul(row_id, stride_u32);
}

spirv::Value TaskCodegen::ad_stack_heap_int_ptr(spirv::Value slot_offset, spirv::Value count) {
  spirv::Value base = get_ad_stack_heap_thread_base_int();
  spirv::SType idx_type = caps_->get(DeviceCapability::spirv_has_int64) ? ir_->u64_type() : ir_->u32_type();
  spirv::Value offset_idx = caps_->get(DeviceCapability::spirv_has_int64)
                                ? ir_->make_value(spv::OpUConvert, idx_type, slot_offset)
                                : slot_offset;
  spirv::Value count_idx =
      caps_->get(DeviceCapability::spirv_has_int64) ? ir_->make_value(spv::OpUConvert, idx_type, count) : count;
  spirv::Value heap_index = ops_->add(ops_->add(base, offset_idx), count_idx);
  return ir_->struct_array_access(ir_->i32_type(), get_ad_stack_heap_buffer_int(), heap_index);
}

// Lazily load the per-alloca `(offset, max_size)` pair for `info` from the AdStackMetadata buffer and cache the
// SSA ids on `info`. The metadata buffer layout is `[stride_float, stride_int, offset_0, max_size_0, offset_1,
// max_size_1, ...]` so slot i lives at buffer indices `2 + 2*i` and `2 + 2*i + 1`. The AllocaStmt visitor calls
// this eagerly at the alloca site so the OpLoads dominate every sibling push / load-top / load-top-adj body; the
// two shared stride words are seeded even earlier, at the task entry block, by `preload_ad_stack_metadata_strides`.
// The adjoint offset for f32 adstacks is a derived `OpIAdd` rather than an extra buffer load - mirrors the host
// launcher's `offset + max_size` prefix-sum layout for the primal/adjoint pair.
// Allocate the per-task overflow-signal accumulator at the function entry block and zero-initialize it.
// Holds the maximum `stack_id + 1` value seen across all overflowing push sites in this thread; 0 means no
// overflow. Read + conditionally atomic-max'd to the host-visible AdStackOverflow buffer at task-end.
// Called eagerly from each `generate_*_kernel` at task start so the init-store dominates every push site
// and every task-end read; lazy alloc + init at the first push site would put the store inside whatever
// conditional block the first push happened to live in, leaving the var undefined on paths that bypass it.
spirv::Value TaskCodegen::ensure_any_overflow_signal_var() {
  if (any_overflow_signal_var_.id != 0) {
    return any_overflow_signal_var_;
  }
  any_overflow_signal_var_ = ir_->alloca_variable(ir_->u32_type());
  ir_->store_variable(any_overflow_signal_var_, ir_->uint_immediate_number(ir_->u32_type(), 0));
  return any_overflow_signal_var_;
}

// Emit the task-end overflow check at the current insertion point, just before the kernel's `OpReturn`.
// Reads `any_overflow_signal_var_`; if non-zero, atomic-max'es it into slot 0 of the host-visible
// AdStackOverflow buffer. The buffer is host-readable (Apple Silicon shared memory; Vulkan
// HOST_VISIBLE | HOST_COHERENT), so the host polls slot 0 directly without any DtoH or sync drain. No-op
// when the task has no adstack push sites (the var is unallocated).
void TaskCodegen::emit_adstack_task_end_overflow_check() {
  // Skip the entire emit (including the AdStackOverflow / AdStackTaskRegistryId buffer accesses) when
  // the task body never visited an `AdStackPushStmt`. Forward-only tasks would otherwise force the
  // launcher's bind path to wire AdStackTaskRegistryId for kernels where
  // `publish_adstack_metadata_spirv` never allocated the buffer (no task in the kernel has adstacks),
  // crashing Metal's `rw_buffer` device-equality assertion on the kDeviceNullAllocation fallback.
  if (!task_has_adstack_push_ || any_overflow_signal_var_.id == 0) {
    return;
  }
  spirv::Value zero = ir_->uint_immediate_number(ir_->u32_type(), 0);
  spirv::Value cur = ir_->load_variable(any_overflow_signal_var_, ir_->u32_type());
  spirv::Value has_overflow = ops_->ne(cur, zero);
  spirv::Label then_label = ir_->new_label();
  spirv::Label merge_label = ir_->new_label();
  ir_->make_inst(spv::OpSelectionMerge, merge_label, spv::SelectionControlMaskNone);
  ir_->make_inst(spv::OpBranchConditional, has_overflow, then_label, merge_label);
  ir_->start_label(then_label);
  {
    spirv::Value overflow_buffer = get_buffer_value(BufferType::AdStackOverflow, PrimitiveType::u32);
    spirv::Value overflow_signal_ptr =
        ir_->struct_array_access(ir_->u32_type(), overflow_buffer, ir_->uint_immediate_number(ir_->i32_type(), 0));
    ir_->make_value(spv::OpAtomicUMax, ir_->u32_type(), overflow_signal_ptr,
                    /*scope=*/ir_->const_i32_one_,
                    /*semantics=*/ir_->const_i32_zero_, cur);
    // Record the offending task's `Program::adstack_sizing_info_registry_` id into slot 1 via
    // `cmpxchg(0, registry_id)`. The launcher pre-writes the registry id into
    // `AdStackTaskRegistryId[task_id_in_kernel]` per task; the codegen reads that slot at the
    // task-end emit and atomically swaps it into AdStackOverflow[1] when the latter is still 0
    // (i.e. this is the FIRST overflowing thread across all tasks in the dispatch). The host
    // raise site reads slot 1 and routes through `Program::diagnose_adstack_overflow_message` to
    // produce a kernel-name + offload-task-index identity block.
    spirv::Value task_registry_buffer = get_buffer_value(BufferType::AdStackTaskRegistryId, PrimitiveType::u32);
    spirv::Value task_registry_ptr = ir_->struct_array_access(
        ir_->u32_type(), task_registry_buffer, ir_->uint_immediate_number(ir_->i32_type(), task_id_in_kernel_));
    spirv::Value registry_id = ir_->load_variable(task_registry_ptr, ir_->u32_type());
    spirv::Value overflow_task_id_ptr =
        ir_->struct_array_access(ir_->u32_type(), overflow_buffer, ir_->uint_immediate_number(ir_->i32_type(), 1));
    ir_->make_value(spv::OpAtomicCompareExchange, ir_->u32_type(), overflow_task_id_ptr,
                    /*scope=*/ir_->const_i32_one_, /*sem_eq=*/ir_->const_i32_zero_,
                    /*sem_neq=*/ir_->const_i32_zero_, registry_id, /*comparator=*/zero);
    ir_->make_inst(spv::OpBranch, merge_label);
  }
  ir_->start_label(merge_label);
}

void TaskCodegen::ensure_ad_stack_metadata_loaded(AdStackSpirv &info) {
  if (info.offset_val.id != 0) {
    return;
  }
  spirv::Value buf = get_ad_stack_metadata_buffer();
  uint32_t header = 2;  // slots 0, 1 are the two strides
  spirv::Value off_idx = ir_->uint_immediate_number(ir_->i32_type(), header + 2u * info.stack_id);
  spirv::Value max_idx = ir_->uint_immediate_number(ir_->i32_type(), header + 2u * info.stack_id + 1);
  spirv::Value off_ptr = ir_->struct_array_access(ir_->u32_type(), buf, off_idx);
  spirv::Value max_ptr = ir_->struct_array_access(ir_->u32_type(), buf, max_idx);
  info.offset_val = ir_->load_variable(off_ptr, ir_->u32_type());
  info.max_size_val = ir_->load_variable(max_ptr, ir_->u32_type());
  if (info.heap_kind == AdStackHeapKind::heap_float) {
    // Vector slots: the adjoint half starts `max_size * slot_width` f32 elems later (each entry is a
    // padded vec4 slot, not a single elem). The publishers advance the primal half by the same
    // product, so primal and adjoint halves never interleave with a neighbouring stack's slice.
    if (info.is_vector_slot) {
      info.adjoint_offset_val =
          ops_->add(info.offset_val, ops_->mul(info.max_size_val, ir_->uint_immediate_number(ir_->u32_type(),
                                                                                            info.slot_width_elems)));
    } else {
      info.adjoint_offset_val = ops_->add(info.offset_val, info.max_size_val);
    }
  }
}

void TaskCodegen::visit(AdStackAllocaStmt *stmt) {
  // `stmt->max_size == 0` is the sentinel `determine_ad_stack_size` leaves on allocas whose bound did not fold
  // to a compile-time constant but has a captured symbolic `size_expr`; the host launcher evaluates the expr at
  // each dispatch and publishes the runtime bound into the `AdStackMetadata` buffer. If both `max_size == 0`
  // and `size_expr` is null, the pre-pass should already have raised `QD_ERROR` - so reaching codegen with that
  // combination is a pass-ordering bug.
  QD_ASSERT_INFO(stmt->max_size > 0 || stmt->size_expr,
                 "Adaptive autodiff stack's size should have been determined or at least have a captured "
                 "SizeExpr by codegen time.");

  AdStackSpirv info;
  info.max_size_compile_time = uint32_t(stmt->max_size);
  info.stack_id = uint32_t(task_attribs_.ad_stack.allocas.size());
  TaskAttributes::AdStackAllocaAttribs attribs;
  attribs.max_size_compile_time = uint32_t(stmt->max_size);
  // Serialise the per-alloca `SizeExpr` captured by the `determine_ad_stack_size` pre-pass so the host launcher
  // can evaluate it against the live field state before each dispatch. An empty `size_expr` (null `size_expr`
  // on the stmt, typical for Bellman-Ford-resolved const bounds and for the offline-cache-hit path before
  // serialisation lands symbolic trees) means "use `max_size_compile_time`"; the runtime checks
  // `size_expr.nodes.empty()` to decide.
  if (stmt->size_expr) {
    attribs.size_expr = stmt->size_expr->serialize();
  }
  // perf/spirv-vector: whole-tensor slots (QD_VECTOR_ADSTACK class) ride the float heap as padded
  // vec4 slots addressed through the heap's vec4 view (see `get_ad_stack_heap_buffer_vec4`).
  // `max_size` stays in ENTRY units (the count/clamp/overflow arithmetic is width-agnostic); only
  // the per-entry stride advances by `slot_width_elems` f32 elems, mirrored into the attribs so
  // both metadata publishers (host fast-path + device sizer shader) lay out the same offsets.
  const bool vec_slot = is_vector_adstack_slot_dtype(stmt->ret_type);
  if (vec_slot) {
    info.elem_type = value_stype_for(*ir_, stmt->ret_type);
    info.is_vector_slot = true;
    // perf/metal-slotw: `value_width` is the TENSOR lane count (the chunked-struct elem_type of a
    // wide slot carries no vector_width); `slot_width_elems` is the padded f32-elem slot width -
    // 4 for n<=4, 4*ceil(n/4) for wide values (one vec4 granule per chunk).
    info.value_width = uint32_t(vec_value_tensor_width(stmt->ret_type));
    info.slot_width_elems = vec_slot_padded_width(stmt->ret_type);
    info.heap_kind = AdStackHeapKind::heap_float;
    // 4-elem alignment: vector slots are addressed through the vec4 view, whose `>> 2` index is
    // only exact when (base + offset) is a multiple of 4. base = row * stride is 4-aligned because
    // the per-thread stride is rounded up to 4 whenever the task has any vector slot; the offset
    // alignment here handles a preceding odd-sized scalar slot in a mixed task. The publishers
    // (host fast-path + device sizer) apply the identical align-then-advance rule.
    ad_stack_heap_next_offset_float_ = (ad_stack_heap_next_offset_float_ + 3u) & ~3u;
    info.offset_in_elems_compile_time = ad_stack_heap_next_offset_float_;
    ad_stack_heap_next_offset_float_ += 2u * uint32_t(stmt->max_size) * info.slot_width_elems;
    attribs.heap_kind = TaskAttributes::AdStackAllocaAttribs::HeapKind::Float;
    attribs.offset_in_elems_compile_time = info.offset_in_elems_compile_time;
    attribs.slot_width_elems = info.slot_width_elems;
  } else if (stmt->ret_type == PrimitiveType::f32) {
    info.elem_type = ir_->get_primitive_type(stmt->ret_type);
    info.heap_kind = AdStackHeapKind::heap_float;
    info.offset_in_elems_compile_time = ad_stack_heap_next_offset_float_;
    ad_stack_heap_next_offset_float_ += 2u * uint32_t(stmt->max_size);
    attribs.heap_kind = TaskAttributes::AdStackAllocaAttribs::HeapKind::Float;
    attribs.offset_in_elems_compile_time = info.offset_in_elems_compile_time;
  } else if (stmt->ret_type == PrimitiveType::i32 || stmt->ret_type == PrimitiveType::u1) {
    info.elem_type = ir_->get_primitive_type(stmt->ret_type);
    info.heap_kind = AdStackHeapKind::heap_int;
    info.offset_in_elems_compile_time = ad_stack_heap_next_offset_int_;
    ad_stack_heap_next_offset_int_ += uint32_t(stmt->max_size);
    attribs.heap_kind = TaskAttributes::AdStackAllocaAttribs::HeapKind::Int;
    attribs.offset_in_elems_compile_time = info.offset_in_elems_compile_time;
  } else {
    QD_ERROR(
        "Reverse-mode AD on the SPIR-V backend supports only f32, i32, and u1 loop-carried variables. Got {} - "
        "cast to qd.f32 or qd.i32 in the differentiable section.",
        stmt->ret_type.to_string());
  }
  // The count slot OpAccessChain and its zero-init are emitted only after the type check above has accepted the
  // alloca. Calling `ad_stack_count_ptr` for an unsupported type would trip its `num_ad_stacks_ > 0` assert because
  // the pre-pass scan only counts the f32 / i32 / u1 cases (matching this same dispatch).
  info.count_var = ad_stack_count_ptr(info.stack_id);
  ir_->store_variable(info.count_var, ir_->uint_immediate_number(ir_->u32_type(), 0));
  // Load `(offset_val, max_size_val)` from the AdStackMetadata buffer eagerly at the alloca site so the OpLoads land
  // in the alloca enclosing block. SPIR-V section 2.16 requires every SSA definition to dominate all its uses, and
  // push/load-top/acc-adjoint sites can live in sibling blocks (forward loop body vs. backward loop body) that
  // neither dominates the other. Loading lazily at the first push site would cache SSA ids defined in the forward
  // body and reuse them from the backward body, which `spirv-val` rejects and strict drivers (MoltenVK, Adreno)
  // refuse at pipeline creation. Eager emission mirrors the existing discipline for
  // `get_ad_stack_heap_thread_base_{float,int}()` at the same site.
  //
  // perf/adstack-meta-lift (QD_ADSTACK_META_LIFT): when the pre-scan bucketed exactly this stmt
  // AND its bucket was emitted (preheader / task entry, which dominates every use site, so the
  // 2.16 discipline holds a fortiori) AND the scan-assigned stack_id matches this visitor's own,
  // adopt the preloaded ids instead - the loads stop re-executing on every guard-replay loop
  // iteration (values are dispatch-constant; see preload_ad_stack_metadata_entries). Any miss
  // falls through to the site-local emission above, so correctness never depends on the scan.
  if (ad_stack_meta_lift_enabled_) {
    auto it = ad_stack_meta_lift_vals_.find(stmt);
    if (it != ad_stack_meta_lift_vals_.end() && it->second.offset_val.id != 0 &&
        it->second.scan_stack_id == info.stack_id) {
      info.offset_val = it->second.offset_val;
      info.max_size_val = it->second.max_size_val;
      info.adjoint_offset_val = it->second.adjoint_offset_val;
      task_attribs_.ad_stack.allocas.push_back(std::move(attribs));
      ad_stacks_[stmt] = info;
      return;
    }
  }
  ensure_ad_stack_metadata_loaded(info);
  task_attribs_.ad_stack.allocas.push_back(std::move(attribs));
  ad_stacks_[stmt] = info;
}

spirv::Value TaskCodegen::ad_stack_count_ptr(uint32_t stack_id) {
  // First call lazily allocates a single Function-scope `uint[num_ad_stacks_]` array shared across every adstack.
  // Each push / pop / load-top accesses its slot via OpAccessChain on this array - critically, an OpAccessChain
  // into a Function-scope array element is NOT promoted by spirv-opt's `LocalMultiStoreElim` / `SSARewrite` to
  // per-element phi nodes the way a per-stack scalar OpVariable is. Without this sharing, hundreds of per-stack
  // `count_var` OpVariables flowing through any enclosing loop become hundreds of `OpPhi` entries at the loop
  // header, which spirv-cross emits as one `uint _N;` forward-decl plus one `_N = _N;` alias copy per predecessor
  // branch in MSL - the dominant size amplifier on reverse-grad kernels with many adstacks.
  if (ad_stack_count_array_var_.id == 0) {
    QD_ASSERT(num_ad_stacks_ > 0);
    spirv::SType arr_type = ir_->get_function_array_type(ir_->u32_type(), num_ad_stacks_);
    ad_stack_count_array_var_ = ir_->alloca_variable(arr_type);
  }
  spirv::SType ptr_type = ir_->get_pointer_type(ir_->u32_type(), spv::StorageClassFunction);
  spirv::Value idx_const = ir_->uint_immediate_number(ir_->i32_type(), stack_id);
  return ir_->make_value(spv::OpAccessChain, ptr_type, ad_stack_count_array_var_, idx_const);
}

// Resolve the primal- or adjoint-slot pointer for `info` at index `idx`. The returned pointer is typed after the
// adstack's backing storage (f32 for heap_float, i32 for heap_int) - which is the same as `info.elem_type` except
// for u1 adstacks on the int heap, where backing is i32. Callers must explicitly convert between u1 and i32 via
// `ops_->cast(...)` at store/load sites in that single special case. `primal=true` selects the primal half of the
// slice, `false` selects the adjoint half. The per-alloca `offset` and (for f32 only) `adjoint_offset = offset +
// max_size` come from the `AdStackMetadata` buffer via `ensure_ad_stack_metadata_loaded`; int-heap adstacks have
// no adjoint slice and hit `QD_ASSERT(primal)` in that path.
spirv::Value TaskCodegen::ad_stack_slot_ptr(AdStackSpirv &info, spirv::Value idx, bool primal) {
  ensure_ad_stack_metadata_loaded(info);
  spirv::Value slot_offset = primal ? info.offset_val : info.adjoint_offset_val;
  if (info.is_vector_slot) {
    QD_ASSERT(info.heap_kind == AdStackHeapKind::heap_float);
    // Single-granule (n<=4) slot: one ptr<vec4> IS the whole slot.
    QD_ASSERT(info.slot_width_elems == kVecSlotWidthF32Elems);
    return ad_stack_heap_vec4_ptr(slot_offset, idx, info.slot_width_elems);
  }
  if (info.heap_kind == AdStackHeapKind::heap_float) {
    return ad_stack_heap_float_ptr(slot_offset, idx);
  }
  QD_ASSERT(info.heap_kind == AdStackHeapKind::heap_int);
  QD_ASSERT_INFO(primal, "int-heap adstacks have no adjoint slot; auto_diff's is_real guard should have suppressed");
  return ad_stack_heap_int_ptr(slot_offset, idx);
}

// perf/metal-slotw: ptr<vec4> of granule `granule` (0-based) of a WIDE (multi-granule) slot at
// entry `idx`. Granule g starts at elem offset 4*g within the slot's `slot_width_elems` span, so
// the >>2 vec4-view index stays exact.
spirv::Value TaskCodegen::ad_stack_slot_granule_ptr(AdStackSpirv &info,
                                                    spirv::Value idx,
                                                    bool primal,
                                                    uint32_t granule) {
  ensure_ad_stack_metadata_loaded(info);
  QD_ASSERT(info.is_vector_slot && info.slot_width_elems > kVecSlotWidthF32Elems);
  spirv::Value slot_offset = primal ? info.offset_val : info.adjoint_offset_val;
  return ad_stack_heap_vec4_ptr(slot_offset, idx, info.slot_width_elems, kVecSlotWidthF32Elems * granule);
}

// Update the per-task overflow-signal accumulator shared by both push paths.
// `signal = (count >= max) ? stack_id + 1 : 0`; running max across all push sites in this thread.
// No global memory access.
void TaskCodegen::emit_adstack_push_overflow_update(const AdStackSpirv &info,
                                                    spirv::Value count,
                                                    spirv::Value max_val) {
  spirv::Value any_overflow_var = ensure_any_overflow_signal_var();
  spirv::Value overflow_signal =
      ops_->select(ops_->ge(count, max_val), ir_->uint_immediate_number(ir_->u32_type(), info.stack_id + 1),
                   ir_->uint_immediate_number(ir_->u32_type(), 0));
  spirv::Value prev = ir_->load_variable(any_overflow_var, ir_->u32_type());
  spirv::Value updated = ir_->call_glsl450(ir_->u32_type(), GLSLstd450UMax, prev, overflow_signal);
  ir_->store_variable(any_overflow_var, updated);
}

// Returns the SType used for the underlying store/load on `info`'s backing storage. Matches `info.elem_type`
// except for u1 on the int heap, which is stored as i32 (and converted at the push/load sites), and for vector
// slots, whose backing is the padded vec4 slot type. Only defined for SINGLE-granule vector slots; wide slots
// are accessed granule-by-granule (one vec4 each).
spirv::SType TaskCodegen::ad_stack_backing_type(const AdStackSpirv &info) const {
  if (info.is_vector_slot) {
    QD_ASSERT(info.slot_width_elems == kVecSlotWidthF32Elems);
    return ir_->get_vector_type(ir_->f32_type(), info.slot_width_elems);
  }
  if (info.heap_kind == AdStackHeapKind::heap_int && info.elem_type.dt->is_primitive(PrimitiveTypeID::u1)) {
    return ir_->i32_type();
  }
  return info.elem_type;
}

// QD_ADSTACK_GUARD (§一百二十二 adfix, default ON; =0 restores the unguarded push/pop bit-for-bit): saturating push
// bound check on the SPIR-V / Metal side, mirroring the LLVM release-path guard in codegen_llvm.cpp. The plain push
// used to (a) store the slot at raw `count` with no `count < max_size` comparison and (b) increment `count`
// unconditionally, so an under-sized stack wrote past its per-thread slice into neighbouring slots before the
// always-on task-end overflow signal could raise. Under the guard the slot index clamps to `min(count, max - 1)` and
// the count saturates at `max` (both OpSelect, no branch); on a legal kernel the compare is true and the value chain
// is unchanged. The pop visitor clamps at 0 under the guard so a saturated count cannot wrap u32 on the trailing pops
// of an overflowed pass. Part of the compile cache-key env fingerprint (offline_cache_util.cpp).
static bool spirv_ad_stack_guard_enabled() {
  static const bool v = [] {
    const char *env = std::getenv("QD_ADSTACK_GUARD");
    return !(env != nullptr && std::string(env) == "0");
  }();
  return v;
}

void TaskCodegen::visit(AdStackPushStmt *stmt) {
  task_has_adstack_push_ = true;
  auto &info = ad_stacks_.at(stmt->stack);
  ensure_ad_stack_metadata_loaded(info);
  spirv::Value count = ir_->load_variable(info.count_var, ir_->u32_type());
  spirv::Value val = ir_->query_value(stmt->v->raw_name());
  // perf/metal-slotw: a WIDE slot (multi-granule) takes its own store path - one vec4 granule per
  // chunk, each chunk undef-padded to the full granule (the adjoint zero-init below keeps the pad
  // lanes deterministic there). The n<=4 single-granule path is byte-identical to before.
  const bool wide_slot = info.is_vector_slot && info.slot_width_elems > kVecSlotWidthF32Elems;
  spirv::SType backing_type =
      info.is_vector_slot && !wide_slot ? ad_stack_backing_type(info) : spirv::SType();
  if (info.is_vector_slot && !wide_slot) {
    // perf/spirv-vector: pad the vecN value up to the padded vec4 slot (undef lanes; the adjoint
    // zero-init below keeps the padded lane deterministic there).
    val = vec_pad_to_slot_width(*ir_, val, info.slot_width_elems);
  } else if (!info.is_vector_slot) {
    spirv::SType elem_backing = ad_stack_backing_type(info);
    if (info.elem_type.id != elem_backing.id) {
      val = ops_->cast(elem_backing, val);  // u1 -> i32 for the heap_int path
    }
  }
  spirv::Value one = ir_->uint_immediate_number(ir_->u32_type(), 1);
  // QD_ADSTACK_GUARD: `store_idx = count` in-bounds / `max - 1` saturated; `new_count = count + 1` in-bounds /
  // pinned at `count` (== max) saturated. `max_size_val` is floored at 1 by the metadata publisher, so `max - 1`
  // never wraps. Both fold to the raw operands when the guard is off.
  spirv::Value store_idx = count;
  spirv::Value new_count = ops_->add(count, one);
  spirv::Value max_val = info.max_size_val;
  if (spirv_ad_stack_guard_enabled()) {
    spirv::Value in_bounds = ops_->lt(count, max_val);
    spirv::Value last_slot = ops_->sub(max_val, one);
    store_idx = ops_->select(in_bounds, count, last_slot);
    new_count = ops_->select(in_bounds, new_count, count);
  }

  // Autodiff-bootstrap const-init pushes on the float heap: keep `count_var` balanced with the matching reverse pop,
  // but skip the slot store. These pushes execute on every thread regardless of any later gating, while the float heap
  // row claim only fires on threads that reach the LCA (inside the gate); skipping the LCA contribution (handled in
  // the pre-pass above) is what shrinks the heap, but it leaves `row_id_var` as UINT32_MAX for never-gated threads, so
  // a slot store here would write the bootstrap value into row UINT32_MAX (out of bounds, arbitrary heap corruption).
  // Dropping the store is safe because the matching reverse pop never reads the slot back via `load_top` - it only
  // mutates `count_var`. Limited to the pre-pass-recognized bootstrap set so non-bootstrap const pushes (e.g.
  // const-folded payloads at deeper sites) keep their slot stores.
  if (info.heap_kind != AdStackHeapKind::heap_int && ad_stack_bootstrap_pushes_.count(stmt) != 0) {
    ir_->store_variable(info.count_var, new_count);
    return;
  }

  // Plain store + count increment. Always-on overflow detection runs alongside the store via a
  // thread-local OpUMax accumulator (`any_overflow_signal_var_`); the per-push cost is two register
  // operations (compare + max-update). One conditional `OpAtomicUMax` to the host-visible AdStackOverflow
  // buffer is emitted ONCE per task at task-end (see `emit_adstack_task_end_overflow_check`), so push
  // sites do not touch global memory for overflow signaling.
  if (wide_slot) {
    // Wide primal: per-granule undef-padded vec4 store; adjoint: per-granule zero vec4.
    const std::vector<uint32_t> widths = wide_chunk_widths(info.value_width);
    spirv::SType vec4_type = ir_->get_vector_type(ir_->f32_type(), kVecSlotWidthF32Elems);
    spirv::Value zero4 = ir_->get_composite_zero(vec4_type);
    for (uint32_t g = 0; g < widths.size(); g++) {
      spirv::Value chunk = wide_chunk_extract(*ir_, val, widths[g], g);
      spirv::Value primal_g = ad_stack_slot_granule_ptr(info, store_idx, /*primal=*/true, g);
      ir_->store_variable(primal_g, vec_pad_to_slot_width(*ir_, chunk, kVecSlotWidthF32Elems));
      spirv::Value adjoint_g = ad_stack_slot_granule_ptr(info, store_idx, /*primal=*/false, g);
      ir_->store_variable(adjoint_g, zero4);
    }
    ir_->store_variable(info.count_var, new_count);
    emit_adstack_push_overflow_update(info, count, max_val);
    return;
  }
  spirv::Value primal_ptr = ad_stack_slot_ptr(info, store_idx, /*primal=*/true);
  ir_->store_variable(primal_ptr, val);
  if (info.heap_kind != AdStackHeapKind::heap_int) {
    spirv::Value adjoint_ptr = ad_stack_slot_ptr(info, store_idx, /*primal=*/false);
    if (info.is_vector_slot) {
      ir_->store_variable(adjoint_ptr, ir_->get_composite_zero(backing_type));
    } else {
      ir_->store_variable(adjoint_ptr, ir_->get_zero(ad_stack_backing_type(info)));
    }
  }
  ir_->store_variable(info.count_var, new_count);
  emit_adstack_push_overflow_update(info, count, max_val);
}

void TaskCodegen::visit(AdStackPopStmt *stmt) {
  // QD_ADSTACK_GUARD (§一百二十二 adfix): under the guard the push SATURATES `count` at max instead of incrementing
  // past it, so the trailing pops of an overflowed pass would otherwise wrap the u32 count below zero and turn the
  // unclamped LoadTop idx `count - 1` into a huge OOB index - worse than the pre-guard state. Clamp the pop at 0 to
  // keep count in [0, max] on every path. Guard off keeps the historical unclamped decrement (push and pop then
  // balance exactly by construction, matching the comment that was here before).
  auto &info = ad_stacks_.at(stmt->stack);
  spirv::Value count = ir_->load_variable(info.count_var, ir_->u32_type());
  spirv::Value one = ir_->uint_immediate_number(ir_->u32_type(), 1);
  spirv::Value zero = ir_->uint_immediate_number(ir_->u32_type(), 0);
  if (spirv_ad_stack_guard_enabled()) {
    spirv::Value decremented = ops_->sub(count, one);
    spirv::Value positive = ops_->gt(count, zero);
    ir_->store_variable(info.count_var, ops_->select(positive, decremented, zero));
    return;
  }
  ir_->store_variable(info.count_var, ops_->sub(count, one));
}

// `idx = min(count - 1, max_size - 1)` as a u32 when `clamp_to_max_size` is set. On the overflow path count can
// be above max_size (because the forward push increments count unconditionally and only signals via
// OpAtomicUMax in the bounds-checked build), so the clamp keeps the OpAccessChain in-bounds; without it, hostile
// Vulkan drivers (e.g. Adreno, Mali) TDR on OOB private-memory access before the host-side qd.sync() can raise
// the deferred adstack-overflow exception. The release build (`debug=false`, no overflow signal emitted) trusts
// the published `max_size` and skips both the cap subtract and the UMin call, mirroring LLVM's release-build
// LoadTop emit. `max_size` is a runtime value loaded from AdStackMetadata, so `max_size - 1` becomes an OpISub
// rather than a compile-time immediate when clamping is requested.
static spirv::Value ad_stack_top_index(spirv::IRBuilder *ir,
                                       spirv::SpirvOperations &ops_,
                                       spirv::Value count,
                                       spirv::Value max_size_val,
                                       bool clamp_to_max_size) {
  spirv::Value one = ir->uint_immediate_number(ir->u32_type(), 1);
  spirv::Value idx = ops_.sub(count, one);
  if (!clamp_to_max_size) {
    return idx;
  }
  spirv::Value cap = ops_.sub(max_size_val, one);
  return ir->call_glsl450(ir->u32_type(), GLSLstd450UMin, idx, cap);
}

void TaskCodegen::visit(AdStackLoadTopStmt *stmt) {
  // `return_ptr == true` is emitted by ReplaceLocalVarWithStacks::visit(MatrixPtrStmt) when a TensorType
  // loop-carried variable takes a per-element address; the downstream MatrixPtrStmt codegen treats the returned
  // value as a base pointer for OpAccessChain. perf/spirv-vector: for a vector slot this returns the ptr<vec4>
  // into the heap directly (the SPIR-V analogue of the CPU return_ptr contract): the consumer's
  // OpAccessChain(ptr<f32>, ptr<vec4>, lane) is legal SPIR-V and lands on the requested lane. For a scalar
  // slot the path remains unimplemented and errors loudly exactly as before. perf/metal-slotw: WIDE
  // (multi-granule) slots cannot honour the contract with a single ptr<vec4> (lanes >= 4 live in later
  // granules) and error loudly - a granule-aware consumer is deferred until a patient needs it.
  auto &info_pre = ad_stacks_.at(stmt->stack);
  if (stmt->return_ptr) {
    if (info_pre.is_vector_slot) {
      if (info_pre.slot_width_elems > kVecSlotWidthF32Elems) {
        QD_ERROR_IF(true,
                    "SPIR-V codegen: AdStackLoadTopStmt return_ptr=true on a wide (>4-lane) vector slot is not "
                    "implemented yet (per-element addressing across vec4 granules).");
      }
      ensure_ad_stack_metadata_loaded(info_pre);
      spirv::Value count = ir_->load_variable(info_pre.count_var, ir_->u32_type());
      spirv::Value idx =
          ad_stack_top_index(ir_.get(), *ops_, count, info_pre.max_size_val, compile_config_ && (compile_config_->debug));
      spirv::Value ptr = ad_stack_slot_ptr(info_pre, idx, /*primal=*/true);
      ir_->register_value(stmt->raw_name(), ptr);
      return;
    }
    QD_ERROR_IF(true,
                "SPIR-V codegen does not support AdStackLoadTopStmt with return_ptr=true on a scalar slot "
                "(tensor-typed loop-carried variable without the vector-adstack class).");
  }
  auto &info = ad_stacks_.at(stmt->stack);
  ensure_ad_stack_metadata_loaded(info);
  spirv::Value count = ir_->load_variable(info.count_var, ir_->u32_type());
  spirv::Value idx =
      ad_stack_top_index(ir_.get(), *ops_, count, info.max_size_val, compile_config_ && (compile_config_->debug));
  if (info.is_vector_slot && info.slot_width_elems > kVecSlotWidthF32Elems) {
    // perf/metal-slotw: load the wide slot granule-by-granule, narrow each vec4 granule to its chunk
    // width, and assemble the chunked-struct value.
    const std::vector<uint32_t> widths = wide_chunk_widths(info.value_width);
    std::vector<spirv::Value> chunks;
    for (uint32_t g = 0; g < widths.size(); g++) {
      spirv::Value ptr_g = ad_stack_slot_granule_ptr(info, idx, /*primal=*/true, g);
      spirv::Value granule = ir_->load_variable(ptr_g, ir_->get_vector_type(ir_->f32_type(), kVecSlotWidthF32Elems));
      chunks.push_back(vec_narrow_from_slot_width(*ir_, granule, widths[g]));
    }
    ir_->register_value(stmt->raw_name(), wide_chunk_construct(*ir_, chunks));
    return;
  }
  spirv::Value ptr = ad_stack_slot_ptr(info, idx, /*primal=*/true);
  spirv::SType backing_type = ad_stack_backing_type(info);
  spirv::Value loaded = ir_->load_variable(ptr, backing_type);
  if (info.is_vector_slot) {
    loaded = vec_narrow_from_slot_width(*ir_, loaded, info.value_width);  // padded vec4 -> vecN value
  } else if (info.elem_type.id != backing_type.id) {
    loaded = ops_->cast(info.elem_type, loaded);  // i32 -> u1 for the heap_int path
  }
  ir_->register_value(stmt->raw_name(), loaded);
}

void TaskCodegen::visit(AdStackLoadTopAdjStmt *stmt) {
  auto &info = ad_stacks_.at(stmt->stack);
  // The auto_diff pass gates AdStackLoadTopAdjStmt/AdStackAccAdjointStmt emission on `is_real` (auto_diff.cpp),
  // so these visitors should never fire on an int-heap-backed stack. If they do, the int heap lacks an adjoint
  // slice and any load would alias the next stack's primal slice - fail loudly instead.
  QD_ASSERT_INFO(info.heap_kind != AdStackHeapKind::heap_int,
                 "AdStackLoadTopAdj on a non-real adstack; autodiff should have suppressed this.");
  ensure_ad_stack_metadata_loaded(info);
  // No elem_type<->backing_type cast here: the primal visitors need it only for the u1 (elem) -> i32 (backing)
  // promotion on the int heap, which this assert excludes. For heap_float the backing type is `info.elem_type`
  // unconditionally, so any cast would be a no-op.
  spirv::Value count = ir_->load_variable(info.count_var, ir_->u32_type());
  spirv::Value idx =
      ad_stack_top_index(ir_.get(), *ops_, count, info.max_size_val, compile_config_ && (compile_config_->debug));
  if (info.is_vector_slot && info.slot_width_elems > kVecSlotWidthF32Elems) {
    // perf/metal-slotw: adjoint half of a wide slot, granule-by-granule (mirror of the primal path).
    const std::vector<uint32_t> widths = wide_chunk_widths(info.value_width);
    std::vector<spirv::Value> chunks;
    for (uint32_t g = 0; g < widths.size(); g++) {
      spirv::Value ptr_g = ad_stack_slot_granule_ptr(info, idx, /*primal=*/false, g);
      spirv::Value granule = ir_->load_variable(ptr_g, ir_->get_vector_type(ir_->f32_type(), kVecSlotWidthF32Elems));
      chunks.push_back(vec_narrow_from_slot_width(*ir_, granule, widths[g]));
    }
    ir_->register_value(stmt->raw_name(), wide_chunk_construct(*ir_, chunks));
    return;
  }
  spirv::Value ptr = ad_stack_slot_ptr(info, idx, /*primal=*/false);
  if (info.is_vector_slot) {
    // Load the padded vec4 slot and narrow to the vecN adjoint value.
    spirv::Value loaded = ir_->load_variable(ptr, ad_stack_backing_type(info));
    loaded = vec_narrow_from_slot_width(*ir_, loaded, info.value_width);
    ir_->register_value(stmt->raw_name(), loaded);
    return;
  }
  spirv::Value loaded = ir_->load_variable(ptr, info.elem_type);
  ir_->register_value(stmt->raw_name(), loaded);
}

void TaskCodegen::visit(AdStackAccAdjointStmt *stmt) {
  auto &info = ad_stacks_.at(stmt->stack);
  QD_ASSERT_INFO(info.heap_kind != AdStackHeapKind::heap_int,
                 "AdStackAccAdjoint on a non-real adstack; autodiff should have suppressed this.");
  ensure_ad_stack_metadata_loaded(info);
  // See the note in `AdStackLoadTopAdjStmt`: no cast is needed because heap_int is excluded by the assert above.
  spirv::Value count = ir_->load_variable(info.count_var, ir_->u32_type());
  spirv::Value idx =
      ad_stack_top_index(ir_.get(), *ops_, count, info.max_size_val, compile_config_ && (compile_config_->debug));
  spirv::Value incr = ir_->query_value(stmt->v->raw_name());
  if (info.is_vector_slot && info.slot_width_elems > kVecSlotWidthF32Elems) {
    // perf/metal-slotw: accumulate a wide adjoint granule-by-granule. The adjoint half is
    // zero-initialised at push time and each increment chunk is zero-padded to its granule, so the
    // pad lanes stay deterministic at 0 and the narrow shuffles at the load sites only read real
    // lanes.
    const std::vector<uint32_t> widths = wide_chunk_widths(info.value_width);
    for (uint32_t g = 0; g < widths.size(); g++) {
      spirv::Value ptr_g = ad_stack_slot_granule_ptr(info, idx, /*primal=*/false, g);
      spirv::SType granule_type = ir_->get_vector_type(ir_->f32_type(), kVecSlotWidthF32Elems);
      spirv::Value old_val = ir_->load_variable(ptr_g, granule_type);
      spirv::Value chunk_incr = wide_chunk_extract(*ir_, incr, widths[g], g);
      spirv::Value padded_incr = vec_pad_zero_to_slot_width(*ir_, chunk_incr, kVecSlotWidthF32Elems);
      ir_->store_variable(ptr_g, ops_->add(old_val, padded_incr));
    }
    return;
  }
  spirv::Value ptr = ad_stack_slot_ptr(info, idx, /*primal=*/false);
  if (info.is_vector_slot) {
    // Accumulate in the padded vec4 domain: the adjoint half is zero-initialised at push time and
    // the increment is zero-padded, so the padded lane stays deterministic at 0 and the
    // narrow-for-pad shuffle at the load sites only reads lanes [0, N).
    spirv::SType slot_type = ad_stack_backing_type(info);
    spirv::Value old_val = ir_->load_variable(ptr, slot_type);
    spirv::Value padded_incr = vec_pad_zero_to_slot_width(*ir_, incr, info.slot_width_elems);
    ir_->store_variable(ptr, ops_->add(old_val, padded_incr));
    return;
  }
  spirv::Value old_val = ir_->load_variable(ptr, info.elem_type);
  spirv::Value new_val = ops_->add(old_val, incr);
  ir_->store_variable(ptr, new_val);
}

void TaskCodegen::push_loop_control_labels(spirv::Label continue_label, spirv::Label merge_label) {
  continue_label_stack_.push_back(continue_label);
  merge_label_stack_.push_back(merge_label);
}

void TaskCodegen::pop_loop_control_labels() {
  continue_label_stack_.pop_back();
  merge_label_stack_.pop_back();
}

const spirv::Label TaskCodegen::current_continue_label() const {
  return continue_label_stack_.back();
}

const spirv::Label TaskCodegen::current_merge_label() const {
  return merge_label_stack_.back();
}

const spirv::Label TaskCodegen::return_label() const {
  return continue_label_stack_.front();
}

// Per-thread flag set when SPIRV-Tools reports an ID-space overflow during optimization. The optimizer does not always
// propagate this as `Pass::Status::Failure`, so we capture it here and abort the kernel compilation with a hard error
// (see QD_ERROR_IF in KernelCodegen::run).
static thread_local bool spirv_opt_id_overflow_seen = false;

// Deduplication state for the SPIRV-Tools message consumer. Exposed so that KernelCodegen::run()
// can flush and reset after each optimizer invocation.
static thread_local std::string spirv_msg_last;
static thread_local uint32_t spirv_msg_suppressed = 0;

static void spirv_msg_flush_dedup() {
  if (spirv_msg_suppressed > 0) {
    QD_WARN("(previous SPIRV-Tools message repeated {} more times)", spirv_msg_suppressed);
  }
  spirv_msg_last.clear();
  spirv_msg_suppressed = 0;
}

static void spriv_message_consumer(spv_message_level_t level,
                                   const char *source,
                                   const spv_position_t &position,
                                   const char *message) {
  if (message == nullptr)
    return;
  if (source == nullptr)
    source = "";
  // The raised max_id_bound and intermediate DCE passes are the primary defense. This substring match is fragile
  // (tied to SPIRV-Tools message text). If it stops matching and Run() still returns success with corrupt output
  // (id-0 references), the corrupted SPIR-V will reach the GPU driver. The Run()-failure path is checked
  // independently, but does NOT cover the Run()-succeeds-but-output-is-corrupt case.
  if (std::string_view(message).find("ID overflow") != std::string_view::npos) {
    spirv_opt_id_overflow_seen = true;
  }
  // Deduplicate consecutive identical messages so the log stays readable.
  if (message == spirv_msg_last) {
    ++spirv_msg_suppressed;
    return;
  }
  if (spirv_msg_suppressed > 0) {
    QD_WARN("(previous SPIRV-Tools message repeated {} more times)", spirv_msg_suppressed);
    spirv_msg_suppressed = 0;
  }
  spirv_msg_last = message;
  // TODO: Maybe we can add a macro, e.g. QD_LOG_AT_LEVEL(lv, ...)
  if (level <= SPV_MSG_ERROR) {
    // Log at WARN, not ERROR: QD_ERROR throws, which would propagate through SPIRV-Tools (not
    // exception-safe) and bypass spirv_msg_flush_dedup(). The hard error is raised by QD_ERROR_IF
    // after Run() returns.
    QD_WARN("{}\n[{}:{}:{}] {}", source, position.index, position.line, position.column, message);
  } else if (level <= SPV_MSG_WARNING) {
    QD_WARN("{}\n[{}:{}:{}] {}", source, position.index, position.line, position.column, message);
  } else if (level <= SPV_MSG_INFO) {
    QD_INFO("{}\n[{}:{}:{}] {}", source, position.index, position.line, position.column, message);
  } else if (level <= SPV_MSG_DEBUG) {
    QD_TRACE("{}\n[{}:{}:{}] {}", source, position.index, position.line, position.column, message);
  }
}

KernelCodegen::KernelCodegen(const Params &params) : params_(params), ctx_attribs_(*params.kernel, &params.caps) {
  QD_ASSERT(params.kernel);
  QD_ASSERT(params.ir_root);

  uint32_t spirv_version = params.caps.get(DeviceCapability::spirv_version);
  QD_ASSERT_INFO(spirv_version >= 0x10500, "SPIR-V 1.5 or newer is required");

  spv_target_env target_env;
  if (spirv_version >= 0x10600) {
    target_env = SPV_ENV_VULKAN_1_3;
  } else {
    target_env = SPV_ENV_VULKAN_1_2;
  }

  spirv_opt_ = std::make_unique<spvtools::Optimizer>(target_env);
  spirv_opt_->SetMessageConsumer(spriv_message_consumer);
  if (params.enable_spv_opt) {
    // From: SPIRV-Tools/source/opt/optimizer.cpp
    // Intermediate AggressiveDCE passes (matching upstream RegisterPerformancePasses) are critical:
    // without them, dead instructions accumulate between expensive transformations and a single pass
    // (e.g. LocalMultiStoreElim doing SSA construction) can exhaust the SPIR-V ID space.
    spirv_opt_->RegisterPass(spvtools::CreateWrapOpKillPass())
        .RegisterPass(spvtools::CreateDeadBranchElimPass())
        .RegisterPass(spvtools::CreateMergeReturnPass())
        .RegisterPass(spvtools::CreateInlineExhaustivePass())
        .RegisterPass(spvtools::CreateEliminateDeadFunctionsPass())
        .RegisterPass(spvtools::CreateAggressiveDCEPass())
        .RegisterPass(spvtools::CreatePrivateToLocalPass())
        .RegisterPass(spvtools::CreateLocalSingleBlockLoadStoreElimPass())
        .RegisterPass(spvtools::CreateLocalSingleStoreElimPass())
        .RegisterPass(spvtools::CreateAggressiveDCEPass())
        .RegisterPass(spvtools::CreateScalarReplacementPass())
        .RegisterPass(spvtools::CreateLocalAccessChainConvertPass())
        .RegisterPass(spvtools::CreateLocalSingleBlockLoadStoreElimPass())
        .RegisterPass(spvtools::CreateLocalSingleStoreElimPass())
        .RegisterPass(spvtools::CreateAggressiveDCEPass())
        .RegisterPass(spvtools::CreateLocalMultiStoreElimPass())
        .RegisterPass(spvtools::CreateAggressiveDCEPass())
        .RegisterPass(spvtools::CreateCCPPass())
        .RegisterPass(spvtools::CreateAggressiveDCEPass())
        .RegisterPass(spvtools::CreateLoopUnrollPass(true))
        .RegisterPass(spvtools::CreateDeadBranchElimPass())
        .RegisterPass(spvtools::CreateRedundancyEliminationPass())
        .RegisterPass(spvtools::CreateCombineAccessChainsPass())
        .RegisterPass(spvtools::CreateSimplificationPass())
        .RegisterPass(spvtools::CreateSSARewritePass())
        .RegisterPass(spvtools::CreateAggressiveDCEPass())
        .RegisterPass(spvtools::CreateVectorDCEPass())
        .RegisterPass(spvtools::CreateDeadInsertElimPass())
        .RegisterPass(spvtools::CreateIfConversionPass())
        .RegisterPass(spvtools::CreateCopyPropagateArraysPass())
        .RegisterPass(spvtools::CreateReduceLoadSizePass())
        .RegisterPass(spvtools::CreateAggressiveDCEPass())
        .RegisterPass(spvtools::CreateBlockMergePass())
        .RegisterPass(spvtools::CreateCompactIdsPass());
  }
  spirv_opt_options_.set_run_validator(false);
  // The SPIRV-Tools default ID bound (0x3FFFFF = 4194303) is too low for large autodiff kernels
  // where SSA construction (LocalMultiStoreElim / SSARewrite) creates millions of phi nodes.
  // Raise the optimizer-internal limit; CompactIdsPass at the end of the pipeline renumbers the
  // output back to a dense range (the SPIR-V spec allows IDs up to 2^32-1; 4194303 is only the
  // SPIRV-Tools default, not a spec limit).
  spirv_opt_options_.set_max_id_bound(0x3FFFFFF);

  spirv_tools_ = std::make_unique<spvtools::SpirvTools>(target_env);
}

void KernelCodegen::run(QuadrantsKernelAttributes &kernel_attribs,
                        std::vector<std::vector<uint32_t>> &generated_spirv) {
  auto *root = params_.ir_root->as<Block>();

  const char *dump_ir_env = std::getenv(DUMP_IR_ENV.data());
  bool dump_ir = dump_ir_env != nullptr && std::string(dump_ir_env) == "1";
  std::filesystem::path ir_dump_dir = params_.compile_config->debug_dump_path;
  if (dump_ir) {
    std::filesystem::create_directories(ir_dump_dir);
  }
  if (dump_ir) {
    std::filesystem::path filename = ir_dump_dir / (params_.qd_kernel_name + "_before_final_spirv.ll");
    if (std::ofstream out_file(filename); out_file) {
      std::string outString;
      irpass::print(const_cast<IRNode *>(params_.ir_root), &outString);
      out_file << outString;
    }
  }

  auto &tasks = root->statements;
  for (int i = 0; i < tasks.size(); ++i) {
    TaskCodegen::Params tp;
    tp.task_ir = tasks[i]->as<OffloadedStmt>();
    tp.task_id_in_kernel = i;
    tp.compiled_structs = params_.compiled_structs;
    tp.ctx_attribs = &ctx_attribs_;
    tp.qd_kernel_name = fmt::format("{}_{}", params_.qd_kernel_name, i);
    tp.arch = params_.arch;
    tp.caps = &params_.caps;
    tp.compile_config = params_.compile_config;

    TaskCodegen cgen(tp);
    auto task_res = cgen.run();
    const std::string &spirv_dump_basename = task_res.task_attribs.name;

    std::filesystem::path ir_dump_dir = params_.compile_config->debug_dump_path;
    if (dump_ir) {
      std::string spirv_asm;
      spirv_tools_->Disassemble(task_res.spirv_code, &spirv_asm);
      std::filesystem::path filename = ir_dump_dir / (spirv_dump_basename + "_before_opt.spirv");
      if (std::ofstream out_file(filename); out_file) {
        out_file.write(spirv_asm.c_str(), spirv_asm.size());
      }
    }

    for (auto &[id, access] : task_res.arr_access) {
      for (auto &arr_access_element : ctx_attribs_.arr_access) {
        if (arr_access_element.first == id) {
          arr_access_element.second = arr_access_element.second | access;
        }
      }
    }
    for (auto &[id, access] : task_res.grad_arr_access) {
      for (auto &grad_access_element : ctx_attribs_.grad_arr_access) {
        if (grad_access_element.first == id) {
          grad_access_element.second = grad_access_element.second | access;
        }
      }
    }

    std::vector<uint32_t> optimized_spv(task_res.spirv_code);

    bool success = true;
    {
      spirv_opt_id_overflow_seen = false;
      bool result = false;
      QD_WARN_IF(
          (result = !spirv_opt_->Run(optimized_spv.data(), optimized_spv.size(), &optimized_spv, spirv_opt_options_)),
          "SPIRV optimization failed");
      spirv_msg_flush_dedup();
      if (spirv_opt_id_overflow_seen) {
        QD_WARN("SPIR-V ID overflow detected during optimization of '{}'", tp.qd_kernel_name);
      }
      if (result || spirv_opt_id_overflow_seen) {
        success = false;
      }
    }

    QD_TRACE("SPIRV-Tools-opt: binary size, before={}, after={}", task_res.spirv_code.size(), optimized_spv.size());

    if (dump_ir && success) {
      std::string spirv_asm;
      spirv_tools_->Disassemble(optimized_spv, &spirv_asm);
      std::filesystem::path filename = ir_dump_dir / (spirv_dump_basename + "_after_opt.spirv");
      if (std::ofstream out_file(filename); out_file) {
        out_file.write(spirv_asm.c_str(), spirv_asm.size());
      }
    }

    // Enable to dump SPIR-V assembly of kernels
    if constexpr (false) {
      std::vector<uint32_t> &spirv = success ? optimized_spv : task_res.spirv_code;

      std::string spirv_asm;
      spirv_tools_->Disassemble(spirv, &spirv_asm);
      auto kernel_name = tp.qd_kernel_name;
      QD_WARN("SPIR-V Assembly dump for {} :\n{}\n\n", kernel_name, spirv_asm);

      std::ofstream fout(kernel_name + ".spv", std::ios::binary | std::ios::out);
      fout.write(reinterpret_cast<const char *>(spirv.data()), spirv.size() * sizeof(uint32_t));
      fout.close();
    }

    if (spirv_opt_id_overflow_seen) {
      QD_ERROR_IF(!success,
                  "SPIR-V optimization failed for '{}' due to ID-space overflow. "
                  "The kernel is too large for the SPIRV-Tools optimizer pipeline.",
                  tp.qd_kernel_name);
    } else {
      QD_ERROR_IF(!success, "SPIR-V optimization failed for '{}'.", tp.qd_kernel_name);
    }
    kernel_attribs.tasks_attribs.push_back(std::move(task_res.task_attribs));
    generated_spirv.push_back(std::move(optimized_spv));
  }
  kernel_attribs.ctx_attribs = std::move(ctx_attribs_);
  kernel_attribs.name = params_.qd_kernel_name;
}

}  // namespace spirv
}  // namespace quadrants::lang
