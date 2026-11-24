#include <variant>
#include <iostream>
#include <type_traits>
#include <vector>
#include <numeric>

#include "quadrants/ir/analysis.h"
#include "quadrants/ir/ir.h"
#include "quadrants/ir/statements.h"
#include "quadrants/ir/transforms.h"
#include "quadrants/ir/visitors.h"
#include "quadrants/program/program.h"
#include "quadrants/system/profiler.h"
#include "quadrants/transforms/scalarize.h"
#include "quadrants/util/vec_selective.h"

namespace quadrants::lang {

namespace {

// V1 vector-passthrough prototype (perf/adj-vector-native stage-1).
// QD_SCALARIZE_VEC_EXEMPT=1 exempts ONE class of small-vector elementwise
// arithmetic from the stage-14 per-component split: 1-D TensorType[3..MAXW] x
// f32 BinaryOp(add/sub/mul/div/min/max) and TernaryOp(select) (exempt-widen:
// the historical [3|4] window is now [3, QD_VEC_EXEMPT_MAXW], default 10).
// Those statements survive scalarize in tensor form and reach CPU LLVM
// codegen as whole-vector ops (codegen_vector_type path; MatrixInitStmt
// already assembles LLVM vectors). Default OFF: with the env unset every path
// is byte-identical to the production pipeline.
//
// Scope notes (prototype, not general):
//   - Chains must stay inside the exempt class: a non-exempt tensor consumer
//     (e.g. a cast) still asserts MatrixInit operands and will reject mixed
//     chains loudly instead of miscompiling.
//   - SPIR-V/Metal has no TensorType value path yet (spirv_codegen emits
//     primitive element types only), so this env is CPU-only by construction;
//     Metal-arm kernels must not set it (the pass has no arch context here,
//     the gate lives at the caller).
//   - AdStack push/acc-adjoint/atomic consumers of a tensor value accept only
//     MatrixInitStmt vals; when they meet an exempt (non-MatrixInit) tensor
//     producer the value is parked in a temp alloca and read per element
//     (same A42 shape as scalarize_store_stmt).
bool vec_exempt_enabled() {
  static const bool enabled = [] {
    const char *env = std::getenv("QD_SCALARIZE_VEC_EXEMPT");
    return env != nullptr && std::string(env) == "1";
  }();
  // M1 tensor-native form (QD_TN_NATIVE): a listed kernel's REVERSE compile
  // takes the tensor-AD channel and needs the exempt value class armed for
  // that kernel even with the global env unset (the per-kernel form decision
  // is stronger than the process-wide window). The tn bit is per-call (the
  // ScopedKernelGate reads the env per compile scope), so it must stay
  // OUTSIDE the static-once lambda above.
  const bool armed = enabled || vecsel::tn_native_for_current_kernel();
  // perf/vec-selective (P2a): under QD_VEC_SELECTIVE the whole exempt family is
  // suppressed per kernel class (shuffle-class reverse kernels and every
  // forward compile fall back to the scalar default). QD_VEC_SELECTIVE=0 keeps
  // the R3 global-switch semantics verbatim (suppression never fires). A
  // tn-native kernel is allowlisted at the gate (allow |= tn_native), so the
  // suppression below never fires for it.
  return armed && !vecsel::suppressed_for_current_kernel();
}

// Vector adstack (perf/vector-adstack A1): QD_VECTOR_ADSTACK=1 (requires
// QD_SCALARIZE_VEC_EXEMPT=1) keeps adstacks whose element dtype is in the
// exempt vec class (1-D Tensor[3|4] x f32) as ONE whole-tensor slot - a single
// push/pop/load_top/acc_adjoint statement manages the entire vec instead of
// the per-lane scalar-stack fleet below. The V1 arithmetic exemption is a hard
// prerequisite: without it the whole-tensor values crossing stack boundaries
// (push vals, load-top parks) fall into the A42-park/dangling-store shapes the
// Gather fix only guards under is_exempt_vec_type, so the combined gate is
// enforced here rather than documented. Default OFF; CPU-only by convention
// (SPIR-V/Metal have no tensor adstack path - see spirv_codegen's loud abort).
bool vector_adstack_enabled() {
  // Static caches ONLY the env constant. Composing vec_exempt_enabled()
  // inside the lambda would freeze the first-compiling kernel's per-kernel
  // suppression state into a process-wide static (vec-selective P2a lesson:
  // measured as partial vectorization of allowed kernels).
  static const bool env_on = [] {
    const char *env = std::getenv("QD_VECTOR_ADSTACK");
    return env != nullptr && std::string(env) == "1";
  }();
  // vec_exempt_enabled() carries the per-kernel suppression (and the exempt
  // prerequisite) per call.
  return env_on && vec_exempt_enabled();
}

// The exempt class: 1-D TensorType of 3 or 4 f32 lanes.
// Adjoint-scatter-collapse (QD_ADJOINT_SSA): whole-tensor compares of the
// exempt vec class (1-D Tensor[3|4] x f32, e.g. make_adjoint's max-adjoint
// cmp_lt mask and the dynamic-scatter cmp_eq mask when its operands are
// f32-laned) survive scalarize as ONE tensor cmp, and the exempt select
// accepts such a tensor-cmp cond directly (codegen lowers it to a vector
// select with an <n x i1> cond). Default OFF; measured together with
// QD_ADJOINT_SSA.
bool adj_scatter_cmp_exempt_enabled() {
  // Static caches ONLY the env constant - see vector_adstack_enabled() above.
  static const bool env_on = [] {
    const char *env = std::getenv("QD_ADJOINT_SSA");
    return env != nullptr && std::string(env) == "1";
  }();
  return env_on && vec_exempt_enabled();
}

// Exempt-window widening (perf/exempt-widen): the window is no longer an
// enumerated {3, 4} lane set but an inclusive bound [3, QD_VEC_EXEMPT_MAXW].
// DEFAULT 4 reproduces the historical {3, 4} window bit-for-bit on every
// arch. Since perf/metal-slotw the SPIR-V/Metal emission path carries widths
// up to 16 as chunked values (struct of <=4-lane vectors; Vulkan forbids
// >4-lane OpTypeVector) with ceil(n/4)-vec4-granule adstack slots, so widths
// 5..16 may be exempted on Metal arms too - widths beyond 16 still abort
// SPIR-V codegen loudly. Setting QD_VEC_EXEMPT_MAXW=10 admits the spatial-vector
// widths f32[6] (cdof/cvel/strain) and f32[10] (cinert/crb) - a CPU-arch
// measurement lever for the M/crb row widths whose per-lane split dominates
// the mega reverse t14 (see the W0 census); the codegen plumbing downstream
// of the predicates is width-generic (llvm_context `get_data_type` pow2-pads
// any width to <8>/<16> and LLVM lowers wide vectors to NEON q-words;
// `adstack_element_llvm_bytes` pow2-pads the slot, and the codegen
// adstack/alloca loops derive lane counts from the TensorType).
int exempt_window_max_width() {
  static const int max_w = [] {
    const char *env = std::getenv("QD_VEC_EXEMPT_MAXW");
    if (env == nullptr)
      return 4;
    int v = std::atoi(env);
    return v >= 3 ? v : 4;
  }();
  // M2 tn-native lift (vec_selective.h): a tn-armed kernel's compile widens
  // its OWN window to cover the spatial-vector width 6 (cdof default-on needs
  // it without the global env armed). Per-call: pure function of the two
  // fingerprinted envs, no new cache-key entry.
  const int lift = vecsel::tn_native_exempt_width_lift();
  return lift > max_w ? lift : max_w;
}

// W0 pad account (why single padded <w> slots, not 2x vec3 refactoring):
//   f32[6]  -> <8>   32B (+33%)  |  2x<4> = 32B (+33%, SAME bytes, 2 slots)
//   f32[10] -> <16>  64B (+60%)  |  <8>+<4> = 48B (+20%, 2 slots)
//                                   2x<4>+<2> = 40B (0%, 3 slots)
// 2x vec3 costs the same memory as <8> at double IR, and true zero-pad
// layouts cost a NEW producer/consumer splitting pass. The pow2 pad applies
// only to LLVM-typed slots (CPU-only env); adstack memory grows 33%/60% on
// the widened slots only. Selection: single <w> slot, accept the pad.
bool in_exempt_width_window(const DataType &dt) {
  auto p = dt.ptr_removed();
  if (!p->is<TensorType>())
    return false;
  auto *tensor = p->cast<TensorType>();
  if (tensor->get_shape().size() != 1)
    return false;
  const int n = tensor->get_num_elements();
  return n >= 3 && n <= exempt_window_max_width();
}

bool is_exempt_vec_type(const DataType &dt) {
  if (!vec_exempt_enabled())
    return false;
  if (!in_exempt_width_window(dt))
    return false;
  auto *tensor = dt.ptr_removed()->cast<TensorType>();
  return tensor->get_element_type() == PrimitiveType::f32;
}

// Exempt int-mask class (perf/exempt-widen, QD_VEC_EXEMPT_CMP=1): 1-D
// i32-laned tensors of the same width window. make_adjoint's dynamic-scatter
// mask is `cmp_eq(MatrixInit(offset splat i32), MatrixInit(index ramp i32))`
// -> Tensor[w] u1; exempting the i32-laned compare keeps the mask as ONE
// tensor cmp (codegen: vector ICmp on <pow2(w) x i32>, see the operand
// normalization in TaskCodeGenLLVM::visit(BinaryOpStmt)). Scoped to compare
// OPERANDS only - the arithmetic exempt class above stays f32-only.
// CPU-only in practice: the SPIR-V vector emission path types only the
// f32/u1 exempt classes (is_vec_value_tensor / is_vec_bool_tensor), so an
// i32-laned MatrixInit surviving scalarize aborts SPIR-V codegen
// (spirv_codegen.cpp MatrixInit visitor). Gated on the same
// QD_VEC_EXEMPT_CMP lever as the f32 whole-cmp exemption so the default
// (unset) reproduces the pre-widen behavior on every arch.
bool vec_exempt_cmp_widen_enabled() {
  static const bool enabled = [] {
    const char *env = std::getenv("QD_VEC_EXEMPT_CMP");
    return env != nullptr && std::string(env) == "1";
  }();
  return enabled;
}

bool is_exempt_int_mask_type(const DataType &dt) {
  if (!vec_exempt_cmp_widen_enabled())
    return false;
  if (!in_exempt_width_window(dt))
    return false;
  auto *tensor = dt.ptr_removed()->cast<TensorType>();
  return tensor->get_element_type() == PrimitiveType::i32;
}

// True when `dt` (an AdStackAllocaStmt::dt) belongs to the vector-adstack
// exempt class (see vector_adstack_enabled above).
//
// P2b LSE-3 (§一百二十八, env QD_ADSTACK_LSE3, default OFF; §一百二十九 first
// cluster = width 4 only, §一百三十一 batch-2 relax = n in {3,4}):
// 1-D Tensor[3|4] x f32 tensor adstacks ALSO keep their whole-tensor slot -
// WITHOUT the V1 arithmetic exemption. This is the "V1 vector passthrough"
// hybrid the visitors below already implement: split tensor arithmetic
// reassembles to a MatrixInit at every consumer (immediate_modifier_.
// replace_usages_with in visit(Unary/Binary/...)), and whole-tensor load-top
// values feeding per-lane consumers go through park_tensor_val (A42 parking:
// fresh tensor alloca + whole store + per-lane MatrixPtr/LocalLoad reads) -
// which lowers to an OpTypeVector value slot with register-level lane
// distribution on SPIR-V and a mem2reg-promotable [n x f32] alloca on CPU.
// Every push/pop/load-top/load-top-adj/acc-adj site of the cluster then costs
// ONE vec heap-slot transaction instead of n scalar ones (the $430-433 xquat
// width-4 fleet + the vec3 triple-cluster fleet of xpos/xanchor/xaxis of
// _kinematics_tree reverse - batch-2 census: all 37 per-lane value stacks of
// the A0 census fold into 11 Tensor[3] + 1 Tensor[4] kept-whole stacks). Slot sizing/types
// come from statements.h is_vector_adstack_slot_dtype (window [3, MAXW],
// CPU pow2 pad / SPIR-V vec4-granule), which the same env arms.
bool lse3_adstack_keep_whole_enabled() {
  // Static caches ONLY the env constant (same contract as the sibling gates
  // above; the offline-cache fingerprints hash the raw env per call).
  static const bool env_on = [] {
    const char *env = std::getenv("QD_ADSTACK_LSE3");
    return env != nullptr && std::string(env) == "1";
  }();
  return env_on;
}

// LSE-3 value class: 1-D Tensor[3|4] x f32 (the xquat width-4 shape and the
// xpos/xanchor/xaxis width-3 shapes). Used both for AdStackAllocaStmt::dt
// (keep-whole stacks) and for the whole-tensor store/load/park statements
// those stacks' values flow through (the whole-store keep, whole-load keep
// and Gather park-slot protection below must accept the same class, or a
// kept-whole stack's A42 park would be split by ScalarizePointers into
// per-element allocas and the parked whole-vector store's dest would dangle
// at codegen - the null-operand/query_value failure class the A42-park fix
// guards for the exempt class). Width window {3,4} matches the slot
// machinery's default window (statements.h is_vector_adstack_slot_dtype
// [3, QD_VEC_EXEMPT_MAXW=4]) - n=3 rides the same pow2-padded CPU slot /
// single vec4-granule SPIR-V slot the width-4 first cluster used.
bool lse3_vec_value_type(const DataType &dt) {
  if (!lse3_adstack_keep_whole_enabled()) {
    return false;
  }
  auto p = dt.ptr_removed();
  if (!p->is<TensorType>()) {
    return false;
  }
  auto *tensor = p->cast<TensorType>();
  const int n = tensor->get_num_elements();
  return tensor->get_shape().size() == 1 && (n == 3 || n == 4) &&
         tensor->get_element_type() == PrimitiveType::f32;
}

bool is_lse3_adstack_dtype(const DataType &dt) {
  return lse3_vec_value_type(dt);
}

// True for the whole-tensor stores that exist ONLY because of LSE-3
// keep-whole stacks: parks of AdStackLoadTop/AdStackLoadTopAdj values
// (park_tensor_val products and the forward_state_spill MatrixPtr-path
// materialization). Scoping the gather/store/load keeps to this shape leaves
// adstack-free kernels (every FORWARD compile) bit-identical to env-off.
bool lse3_park_store(LocalStoreStmt *st) {
  return lse3_adstack_keep_whole_enabled() &&
         (st->val->is<AdStackLoadTopStmt>() || st->val->is<AdStackLoadTopAdjStmt>()) &&
         lse3_vec_value_type(st->val->ret_type.ptr_removed()) &&
         st->dest->is<AllocaStmt>() && lse3_vec_value_type(st->dest->ret_type.ptr_removed());
}

bool is_vector_adstack_dtype(const DataType &dt) {
  // kin-tn-recover (§一百五十六): a tn-native (QD_TN_NATIVE-listed) reverse compile keeps its tensor-dt adstacks
  // whole WITHOUT the global env pair - the nested-loop-state stack prep is what creates them, and the per-lane
  // scalar fleet they otherwise lower to costs ~8.7ms of the kinematics reverse's 10.2ms ktime (whole-slot form
  // measured 6.1ms with klevel ULP-green). Scoped to the CODEGEN slot window n in {3,4}: statements.h's
  // is_vector_adstack_slot_dtype carries NO tn width lift (width 6 is not a vector slot there), and the CPU LLVM
  // adjoint-RMW array path below covers n in {3,4} only - the exempt class's width-6 lift (cdof spatial vectors)
  // therefore keeps the historical per-lane fleet. Scoping: the scalar channel is never tn-listed, stackless tn
  // kernels carry no adstacks, any other tensor-dt adstack reaching SPIR-V codegen errors loudly by design.
  if (!vector_adstack_enabled() && vecsel::tn_stack_prep_for_current_kernel() && vec_exempt_enabled()) {
    auto *tensor = dt.ptr_removed()->cast<TensorType>();
    if (tensor != nullptr && tensor->get_shape().size() == 1 &&
        (tensor->get_num_elements() == 3 || tensor->get_num_elements() == 4) &&
        tensor->get_element_type() == PrimitiveType::f32)
      return true;
    return is_lse3_adstack_dtype(dt);
  }
  return (vector_adstack_enabled() && is_exempt_vec_type(dt)) || is_lse3_adstack_dtype(dt);
}

bool is_exempt_vec_value_stmt(Stmt *stmt) {
  // adj-scatter-collapse: compares are judged by their OPERANDS (the result is
  // a Tensor[n] u1, outside the f32 exempt typing), so the ret-type guard
  // below must not reject them up front. exempt-widen: i32-laned operands
  // (the scatter-mask splat/ramp MatrixInits) enter through the int-mask
  // class; f32 lanes through the arithmetic class.
  // QD_VEC_EXEMPT_CMP=1 (exempt-widen): whole-tensor f32 compares stay exempt
  // with just QD_SCALARIZE_VEC_EXEMPT (historically this required
  // QD_ADJOINT_SSA). Default OFF reproduces the pre-widen 187a02a64
  // behavior (per-lane split compares under the plain exempt+adstack arm).
  if (auto *bin_early = stmt->cast<BinaryOpStmt>()) {
    if (is_comparison(bin_early->op_type)) {
      auto operand_exempt = [](const DataType &dt) {
        return is_exempt_vec_type(dt) || is_exempt_int_mask_type(dt);
      };
      // Both operands must be exempt-class tensors of the SAME width (a
      // scalar cmp, or a mixed-width cmp, falls through to the per-lane
      // path below).
      if ((vec_exempt_cmp_widen_enabled() || adj_scatter_cmp_exempt_enabled()) &&
          operand_exempt(bin_early->lhs->ret_type) && operand_exempt(bin_early->rhs->ret_type)) {
        auto *lt = bin_early->lhs->ret_type.ptr_removed()->cast<TensorType>();
        auto *rt = bin_early->rhs->ret_type.ptr_removed()->cast<TensorType>();
        if (lt != nullptr && rt != nullptr && lt->get_num_elements() == rt->get_num_elements())
          return true;
      }
      return false;
    }
  }
  if (!is_exempt_vec_type(stmt->ret_type))
    return false;
  if (auto *un = stmt->cast<UnaryOpStmt>()) {
    // F2 extension: vector-capable unary ops only — neg lowers to CreateFNeg
    // and floor/ceil/round to overloaded llvm.* intrinsics, which accept
    // vector inputs unchanged. Every other unary (rsqrt needs a scalar
    // constant of tensor type; the emit_extra_unary family calls scalar
    // runtime functions by name) stays on the per-lane path.
    return (un->op_type == UnaryOpType::neg || un->op_type == UnaryOpType::floor ||
            un->op_type == UnaryOpType::ceil || un->op_type == UnaryOpType::round) &&
           is_exempt_vec_type(un->operand->ret_type);
  }
  if (auto *bin = stmt->cast<BinaryOpStmt>()) {
    // Operands must themselves be exempt-typed (1-D f32 [3|4]). Mixed
    // element-type operands occur in real AD IR (make_adjoint materializes
    // e.g. a Tensor[n] i32-typed MatrixInit carrying f32 lane values —
    // env-off per-lane scalarization launders the mismatch). Those stay on
    // the per-lane path; exempting them would lower vector/array mixes the
    // codegen cannot type.
    return (bin->op_type == BinaryOpType::add || bin->op_type == BinaryOpType::sub ||
            bin->op_type == BinaryOpType::mul || bin->op_type == BinaryOpType::div ||
            bin->op_type == BinaryOpType::min || bin->op_type == BinaryOpType::max) &&
           is_exempt_vec_type(bin->lhs->ret_type) && is_exempt_vec_type(bin->rhs->ret_type);
  }
  if (auto *tern = stmt->cast<TernaryOpStmt>()) {
    if (tern->op_type != TernaryOpType::select)
      return false;
    if (!is_exempt_vec_type(tern->op2->ret_type) || !is_exempt_vec_type(tern->op3->ret_type))
      return false;
    // The cond is either a scalar primitive (make_adjoint zero-init guards,
    // splatted at codegen) or a Tensor[n] bool/int MatrixInit assembled from
    // per-lane compares (re-assembled as an <n x i1> at codegen). Anything
    // else falls back to per-lane scalarization.
    auto cond_dt = tern->op1->ret_type.ptr_removed();
    if (cond_dt->is<PrimitiveType>() || tern->op1->is<MatrixInitStmt>())
      return true;
    // adj-scatter-collapse: cond is an exempt tensor compare (Tensor[w] u1,
    // w in the exempt window; operands f32 lanes or - exempt-widen - the
    // i32 scatter-mask class).
    if ((adj_scatter_cmp_exempt_enabled() || vec_exempt_cmp_widen_enabled()) &&
        tern->op1->is<BinaryOpStmt>()) {
      auto *cond_bin = tern->op1->cast<BinaryOpStmt>();
      auto cond_operand_exempt = [](const DataType &dt) {
        return is_exempt_vec_type(dt) || is_exempt_int_mask_type(dt);
      };
      if (is_comparison(cond_bin->op_type) && cond_operand_exempt(cond_bin->lhs->ret_type) &&
          cond_operand_exempt(cond_bin->rhs->ret_type))
        return true;
    }
    return false;
  }
  return false;
}

}  // namespace

class Scalarize : public BasicStmtVisitor {
 public:
  ImmediateIRModifier immediate_modifier_;
  DelayedIRModifier delayed_modifier_;
  bool half2_optimization_enabled_ = false;

  explicit Scalarize(IRNode *node, bool half2_optimization)
      : immediate_modifier_(node), half2_optimization_enabled_(half2_optimization) {
    // Vector adstack (perf/vector-adstack A1): pre-collect the allocas that
    // receive at least one whole-tensor exempt store - these are exactly the
    // slots `GatherScalarizableLocalPointers::whole_vector_store_slots_` will
    // protect from ScalarizePointers splitting. The whole-load keep in
    // scalarize_load_stmt may only fire on this set: a load-only exempt alloca
    // (e.g. BackupSSA shapes with the store DCE'd away - the
    // _flex_face_kinematics dangling-$338 class) is NOT protected, gets split
    // with its defining alloca erased, and a kept whole load would reference
    // the erased statement (codegen null operand). env-off: empty set, no
    // behavioral change.
    if (vector_adstack_enabled()) {
      for (Stmt *s : irpass::analysis::gather_statements(node, [](Stmt *st) {
             return st->is<LocalStoreStmt>();
           })) {
        auto *st = s->as<LocalStoreStmt>();
        if (st->dest->is<AllocaStmt>() &&
            ((vector_adstack_enabled() && is_exempt_vec_type(st->dest->ret_type.ptr_removed()) &&
              is_exempt_vec_type(st->val->ret_type.ptr_removed())) ||
             // P2b LSE-3: parks of kept-whole stack loads only (see
             // lse3_park_store) - a broader lse3 shape arm would also protect
             // ordinary frontend tensor[3|4] locals in adstack-free FORWARD
             // kernels, keeping them un-split and shifting their lane
             // lowering (~1ULP forward drift, measured on hum1).
             lse3_park_store(st))) {
          whole_store_src_allocas_.insert(st->dest);
        }
      }
    }
  }

  // Vector adstack (perf/vector-adstack A1): allocas whose whole-tensor stores
  // survive (see constructor). Whole loads are kept only on these.
  std::unordered_set<Stmt *> whole_store_src_allocas_;

  // A42-style parking for tensor-typed vals that are not MatrixInitStmt (e.g.
  // an exempt vector-op result consumed by a per-component AdStack / atomic
  // site): park in a temp alloca, read back per element. Returns the
  // per-element scalar stmts (already inserted before `stmt`).
  std::vector<Stmt *> park_tensor_val(Stmt *val, Stmt *anchor) {
    auto val_dtype = val->ret_type.ptr_removed();
    auto *tensor_type = val_dtype->cast<TensorType>();
    const int num_elements = tensor_type->get_num_elements();
    auto primitive_type = tensor_type->get_element_type();

    auto alloca = std::make_unique<AllocaStmt>(val_dtype);
    alloca->ret_type.set_is_pointer(true);
    auto *alloca_ptr = alloca.get();
    auto store = std::make_unique<LocalStoreStmt>(alloca_ptr, val);
    delayed_modifier_.insert_before(anchor, std::move(alloca));
    delayed_modifier_.insert_before(anchor, std::move(store));

    std::vector<Stmt *> elements;
    for (int i = 0; i < num_elements; i++) {
      auto const_stmt = std::make_unique<ConstStmt>(TypedConstant(get_data_type<int32>(), i));
      auto element_ptr = std::make_unique<MatrixPtrStmt>(alloca_ptr, const_stmt.get());
      element_ptr->ret_type = primitive_type;
      element_ptr->ret_type.set_is_pointer(true);
      auto element_load = std::make_unique<LocalLoadStmt>(element_ptr.get());
      element_load->ret_type = primitive_type;
      elements.push_back(element_load.get());
      delayed_modifier_.insert_before(anchor, std::move(const_stmt));
      delayed_modifier_.insert_before(anchor, std::move(element_ptr));
      delayed_modifier_.insert_before(anchor, std::move(element_load));
    }
    return elements;
  }

  /*
    "val" of StoreStmt should have already been replaced by a MatrixInitStmt in
    former scalarization.

    Before:
      StoreStmt(TensorType<4 x i32>* dest, TensorType<4 x i32> val)

    After:
      addr0 = MatrixPtrStmt(TensorType<4 x i32>* dest, 0)
      addr1 = MatrixPtrStmt(TensorType<4 x i32>* dest, 1)
      addr2 = MatrixPtrStmt(TensorType<4 x i32>* dest, 2)
      addr2 = MatrixPtrStmt(TensorType<4 x i32>* dest, 3)

      StoreStmt(i32* addr0, i32 val->cast<MatrixInitStmt>()->val[0])
      StoreStmt(i32* addr1, i32 val->cast<MatrixInitStmt>()->val[1])
      StoreStmt(i32* addr2, i32 val->cast<MatrixInitStmt>()->val[2])
      StoreStmt(i32* addr3, i32 val->cast<MatrixInitStmt>()->val[3])
  */
  template <typename T>
  void scalarize_store_stmt(T *stmt) {
    auto dest_dtype = stmt->dest->ret_type.ptr_removed();
    auto val_dtype = stmt->val->ret_type.ptr_removed();
    if (dest_dtype->template is<TensorType>() && val_dtype->template is<TensorType>()) {
      // V1 vector passthrough: an exempt-class value stored into an exempt
      // LOCAL tensor slot keeps its whole-vector form — no park, no per-lane
      // split (codegen: <4 x float> alloca + vector store; the gather pass
      // keeps such slots un-split). Global stores keep the per-lane path
      // below: global memory layout is array-typed, a vector store would
      // write 16B into a 12B [3 x f32] slot. env-off inert (predicate is
      // constant-false without QD_SCALARIZE_VEC_EXEMPT=1).
      if constexpr (std::is_same_v<T, LocalStoreStmt>) {
        if (is_exempt_vec_type(val_dtype) && is_exempt_vec_type(dest_dtype) &&
            is_exempt_vec_value_stmt(stmt->val) && std::getenv("QD_VEC_EXEMPT_KEEP_STORE") != nullptr) {
          return;
        }
      }
      // Needs scalarize
      auto dest_tensor_type = dest_dtype->template as<TensorType>();
      auto val_tensor_type = val_dtype->template as<TensorType>();

      // Vector adstack (perf/vector-adstack A1, move-2): a whole-tensor store
      // into an exempt-class LOCAL tensor alloca stays whole (codegen: one
      // <4 x float> store). This keeps adjoint accumulators and the
      // ReplaceLocalVarWithStacks materialization parks in tensor form - the
      // alloca itself then survives ScalarizePointers via the
      // whole_vector_store_slots_ protection in Gather, and the matching
      // whole-tensor load exemption below makes `adj = load adj; add; store
      // adj` a 3-statement shape instead of a 3-lane split + MatrixInit
      // reassembly + park + per-lane extract fleet. env-off inert
      // (vector_adstack_enabled() is constant-false without both envs).
      // Scope: LOCAL tensor slots only (global memory stays array-typed);
      // LoadTop parks are covered by the same predicate via their fresh
      // AllocaStmt.
      if constexpr (std::is_same_v<T, LocalStoreStmt>) {
        // P2b LSE-3: the keep applies to parks of kept-whole stack loads
        // (lse3_park_store) - anything broader reshapes adstack-free forward
        // kernels.
        if (stmt->dest->template is<AllocaStmt>() &&
            ((vector_adstack_enabled() && is_exempt_vec_type(dest_dtype) && is_exempt_vec_type(val_dtype)) ||
             (std::is_same_v<T, LocalStoreStmt> && lse3_park_store(stmt)))) {
          return;
        }
      }

      QD_ASSERT(dest_tensor_type->get_shape() == val_tensor_type->get_shape());

      auto matrix_init_stmt = stmt->val->template cast<MatrixInitStmt>();
      // A42: a tensor-typed val need not be a MatrixInitStmt - the frontend can
      // materialize a composite-component arithmetic tree (e.g. double-subscript
      // component reads feeding a mul) as a plain tensor-typed value stmt.
      // Asserting here killed the compile (ledger A42); park such vals in a temp
      // alloca and scalarize through per-element loads instead.
      std::unique_ptr<AllocaStmt> val_alloca;
      std::unique_ptr<LocalStoreStmt> val_store;
      const bool val_is_matrix_init = matrix_init_stmt != nullptr;
      Stmt *val_alloca_stmt = nullptr;  // survives via delayed_modifier_ after the move
      if (!val_is_matrix_init) {
        val_alloca = std::make_unique<AllocaStmt>(val_dtype);
        val_alloca->ret_type.set_is_pointer(true);
        val_store = std::make_unique<LocalStoreStmt>(val_alloca.get(), stmt->val);
        val_alloca_stmt = val_alloca.get();
      }

      int num_elements = val_tensor_type->get_num_elements();
      auto primitive_type = dest_tensor_type->get_element_type();
      if (!val_is_matrix_init) {
        delayed_modifier_.insert_before(stmt, std::move(val_alloca));
        delayed_modifier_.insert_before(stmt, std::move(val_store));
      }
      for (int i = 0; i < num_elements; i++) {
        auto const_stmt = std::make_unique<ConstStmt>(TypedConstant(get_data_type<int32>(), i));

        // Merge with previous MatrixPtrStmt
        auto matrix_ptr_stmt = std::make_unique<MatrixPtrStmt>(stmt->dest, const_stmt.get());
        matrix_ptr_stmt->ret_type = primitive_type;
        matrix_ptr_stmt->ret_type.set_is_pointer(true);

        std::unique_ptr<T> scalarized_stmt;
        std::unique_ptr<MatrixPtrStmt> dest_ptr_stmt = std::make_unique<MatrixPtrStmt>(stmt->dest, const_stmt.get());
        dest_ptr_stmt->ret_type = primitive_type;
        dest_ptr_stmt->ret_type.set_is_pointer(true);
        if (val_is_matrix_init) {
          scalarized_stmt = std::make_unique<T>(dest_ptr_stmt.get(), matrix_init_stmt->values[i]);
          delayed_modifier_.insert_before(stmt, std::move(const_stmt));
          delayed_modifier_.insert_before(stmt, std::move(dest_ptr_stmt));
          delayed_modifier_.insert_before(stmt, std::move(scalarized_stmt));
        } else {
          // A42: val is a tensor-typed value stmt (not MatrixInitStmt) - park it
          // in a temp alloca and read the elements back per scalarized store.
          auto element_ptr_stmt = std::make_unique<MatrixPtrStmt>(val_alloca_stmt, const_stmt.get());
          element_ptr_stmt->ret_type = primitive_type;
          element_ptr_stmt->ret_type.set_is_pointer(true);
          auto element_load = std::make_unique<LocalLoadStmt>(element_ptr_stmt.get());
          element_load->ret_type = primitive_type;
          scalarized_stmt = std::make_unique<T>(dest_ptr_stmt.get(), element_load.get());
          delayed_modifier_.insert_before(stmt, std::move(const_stmt));
          delayed_modifier_.insert_before(stmt, std::move(dest_ptr_stmt));
          delayed_modifier_.insert_before(stmt, std::move(element_ptr_stmt));
          delayed_modifier_.insert_before(stmt, std::move(element_load));
          delayed_modifier_.insert_before(stmt, std::move(scalarized_stmt));
        }
      }

      delayed_modifier_.erase(stmt);
    }
  }

  /*
    Before:
      TensorType<4 x i32> val = LoadStmt(TensorType<4 x i32>* src)

    After:
      i32* addr0 = MatrixPtrStmt(TensorType<4 x i32>* src, 0)
      i32* addr1 = MatrixPtrStmt(TensorType<4 x i32>* src, 1)
      i32* addr2 = MatrixPtrStmt(TensorType<4 x i32>* src, 2)
      i32* addr3 = MatrixPtrStmt(TensorType<4 x i32>* src, 3)

      i32 val0 = LoadStmt(addr0)
      i32 val1 = LoadStmt(addr1)
      i32 val2 = LoadStmt(addr2)
      i32 val3 = LoadStmt(addr3)

      tmp = MatrixInitStmt(val0, val1, val2, val3)
      stmt->replace_all_usages_with(tmp)
  */
  template <typename T>
  void scalarize_load_stmt(T *stmt) {
    auto src_dtype = stmt->src->ret_type.ptr_removed();
    if (src_dtype->template is<TensorType>()) {
      // Vector adstack (perf/vector-adstack A1, move-2): a whole-tensor load
      // directly off an exempt-class LOCAL tensor alloca stays whole (one
      // <4 x float> load) - pairs with the whole-store keep in
      // scalarize_store_stmt so adjoint accumulator cycles (`adj = load adj +
      // grad; store adj`) and park read-backs keep tensor form. Only for
      // allocas with a surviving whole store (whole_store_src_allocas_,
      // constructor): load-only allocas stay on the split path or their erased
      // definition would dangle. Per-lane reads (`LocalLoad(MatrixPtr(alloca,
      // j))`) have a MatrixPtrStmt src and take the lane path below,
      // unaffected. env-off inert.
      if (stmt->src->template is<AllocaStmt>() && whole_store_src_allocas_.count(stmt->src) > 0 &&
          ((vector_adstack_enabled() && is_exempt_vec_type(src_dtype)) ||
           (lse3_adstack_keep_whole_enabled() && lse3_vec_value_type(src_dtype)))) {
        return;
      }
      // Needs scalarize
      auto src_tensor_type = src_dtype->template as<TensorType>();

      std::vector<Stmt *> matrix_init_values;
      int num_elements = src_tensor_type->get_num_elements();

      auto primitive_type = src_tensor_type->get_element_type();
      for (size_t i = 0; i < num_elements; i++) {
        auto const_stmt = std::make_unique<ConstStmt>(TypedConstant(get_data_type<int32>(), i));

        auto matrix_ptr_stmt = std::make_unique<MatrixPtrStmt>(stmt->src, const_stmt.get());

        matrix_ptr_stmt->ret_type = primitive_type;
        matrix_ptr_stmt->ret_type.set_is_pointer(true);

        auto scalarized_stmt = std::make_unique<T>(matrix_ptr_stmt.get());
        scalarized_stmt->ret_type = primitive_type;

        matrix_init_values.push_back(scalarized_stmt.get());

        delayed_modifier_.insert_before(stmt, std::move(const_stmt));
        delayed_modifier_.insert_before(stmt, std::move(matrix_ptr_stmt));
        delayed_modifier_.insert_before(stmt, std::move(scalarized_stmt));
      }

      auto matrix_init_stmt = std::make_unique<MatrixInitStmt>(matrix_init_values);
      matrix_init_stmt->ret_type = src_dtype;

      immediate_modifier_.replace_usages_with(stmt, matrix_init_stmt.get());
      delayed_modifier_.insert_before(stmt, std::move(matrix_init_stmt));

      delayed_modifier_.erase(stmt);
      return;
    }

    // Obtained from Autodiff
    // $2 = adstack top(is_ptr=True)
    // $3 = matrix ptr $2, 0
    // $4 = local load $3

    // during previous irpass::scalarize()
    // $2 = matrix init(...)
    // $3 = matrix ptr $2, 0
    // $4 = local load $3

    // Transform to:
    // $4 = $2->values[0]
    if (stmt->src->template is<MatrixPtrStmt>()) {
      auto matrix_ptr_stmt = stmt->src->template as<MatrixPtrStmt>();
      if (matrix_ptr_stmt->origin->template is<MatrixInitStmt>()) {
        auto matrix_init_stmt = matrix_ptr_stmt->origin->template as<MatrixInitStmt>();
        QD_ASSERT(matrix_ptr_stmt->offset->template is<ConstStmt>());
        auto offset_stmt = matrix_ptr_stmt->offset->template as<ConstStmt>();
        int offset = offset_stmt->val.val_int32();

        stmt->replace_usages_with(matrix_init_stmt->values[offset]);
        delayed_modifier_.erase(stmt);
      }
    }
  }

  /*

    Before:
      TensorType<4 x i32> val = UnaryStmt(TensorType<4 x i32> operand)

      * Note that "operand" should have already been scalarized to
    MatrixInitStmt

    After:
      i32 calc_val0 = UnaryStmt(operand->cast<MatrixInitStmt>()->val[0])
      i32 calc_val1 = UnaryStmt(operand->cast<MatrixInitStmt>()->val[1])
      i32 calc_val2 = UnaryStmt(operand->cast<MatrixInitStmt>()->val[2])
      i32 calc_val3 = UnaryStmt(operand->cast<MatrixInitStmt>()->val[3])

      tmp = MatrixInitStmt(calc_val0, calc_val1,
                           calc_val2, calc_val3)

      stmt->replace_all_usages_with(tmp)
  */
  void visit(UnaryOpStmt *stmt) override {
    // V1 vector passthrough (F2): exempt-class unary ops keep tensor form,
    // same early return as visit(BinaryOpStmt).
    if (is_exempt_vec_value_stmt(stmt))
      return;
    auto operand_dtype = stmt->operand->ret_type.ptr_removed();
    auto stmt_dtype = stmt->ret_type.ptr_removed();
    if (operand_dtype->is<TensorType>()) {
      // Needs scalarize
      auto operand_tensor_type = operand_dtype->as<TensorType>();

      // V1 vector passthrough: the operand need not be a MatrixInitStmt — it
      // can be an exempt-class vector op surviving in tensor form (mixed
      // chain, e.g. a cast or neg consuming an exempt add). A42-park it and
      // apply the unary per lane (env-off unchanged: exempt vals only exist
      // with QD_SCALARIZE_VEC_EXEMPT=1).
      std::vector<Stmt *> operand_values;
      if (stmt->operand->is<MatrixInitStmt>()) {
        operand_values = stmt->operand->cast<MatrixInitStmt>()->values;
        QD_ASSERT(operand_values.size() == operand_tensor_type->get_num_elements());
      } else {
        operand_values = park_tensor_val(stmt->operand, stmt);
      }

      std::vector<Stmt *> matrix_init_values;
      int num_elements = operand_tensor_type->get_num_elements();
      auto primitive_type = stmt_dtype.get_element_type();
      for (size_t i = 0; i < num_elements; i++) {
        auto unary_stmt = std::make_unique<UnaryOpStmt>(stmt->op_type, operand_values[i]);
        if (stmt->is_cast()) {
          unary_stmt->cast_type = stmt->cast_type.get_element_type();
        }
        unary_stmt->ret_type = primitive_type;
        matrix_init_values.push_back(unary_stmt.get());

        delayed_modifier_.insert_before(stmt, std::move(unary_stmt));
      }

      auto matrix_init_stmt = std::make_unique<MatrixInitStmt>(matrix_init_values);
      matrix_init_stmt->ret_type = operand_dtype;

      immediate_modifier_.replace_usages_with(stmt, matrix_init_stmt.get());
      delayed_modifier_.insert_before(stmt, std::move(matrix_init_stmt));

      delayed_modifier_.erase(stmt);
    }
  }

  /*
    Before:
      TensorType<4 x i32> val = BinaryStmt(TensorType<4 x i32> lhs,
                                           TensorType<4 x i32> rhs)

      * Note that "lhs" and "rhs" should have already been scalarized to
    MatrixInitStmt

    After:
      i32 calc_val0 = BinaryStmt(lhs->cast<MatrixInitStmt>()->val[0],
                                 rhs->cast<MatrixInitStmt>()->val[0])
      i32 calc_val1 = BinaryStmt(lhs->cast<MatrixInitStmt>()->val[1],
                                 rhs->cast<MatrixInitStmt>()->val[1])
      i32 calc_val2 = BinaryStmt(lhs->cast<MatrixInitStmt>()->val[2],
                                 rhs->cast<MatrixInitStmt>()->val[2])
      i32 calc_val3 = BinaryStmt(lhs->cast<MatrixInitStmt>()->val[3],
                                 rhs->cast<MatrixInitStmt>()->val[3])

      tmp = MatrixInitStmt(calc_val0, calc_val1,
                           calc_val2, calc_val3)

      stmt->replace_all_usages_with(tmp)
  */
  void visit(BinaryOpStmt *stmt) override {
    // V1 vector passthrough: exempt-class elementwise vector arithmetic keeps
    // its tensor form (see vec_exempt_enabled notes at file top).
    if (is_exempt_vec_value_stmt(stmt))
      return;
    auto lhs_dtype = stmt->lhs->ret_type.ptr_removed();
    auto rhs_dtype = stmt->rhs->ret_type.ptr_removed();
    auto stmt_dtype = stmt->ret_type.ptr_removed();
    if (lhs_dtype->is<TensorType>() || rhs_dtype->is<TensorType>()) {
      // Make sure broadcasting has been correctly applied by
      // BinaryOpExpression::type_check().
      QD_ASSERT(lhs_dtype->is<TensorType>() && rhs_dtype->is<TensorType>());
      // However, since the type conversions are delayed until
      // irpass::type_check(), we only check for the shape here.
      QD_ASSERT(lhs_dtype->cast<TensorType>()->get_shape() == rhs_dtype->cast<TensorType>()->get_shape());
      // Scalarization for LoadStmt should have already replaced both operands
      // to MatrixInitStmt. V1 vector passthrough: with the exemption on, an
      // operand can instead be an exempt-class vector op surviving in tensor
      // form (mixed chain, e.g. a non-exempt binary like a compare consuming
      // an exempt add). A42-park such operands and scalarize per lane.
      std::vector<Stmt *> lhs_vals;
      std::vector<Stmt *> rhs_vals;
      if (stmt->lhs->is<MatrixInitStmt>() && stmt->rhs->is<MatrixInitStmt>()) {
        lhs_vals = stmt->lhs->cast<MatrixInitStmt>()->values;
        rhs_vals = stmt->rhs->cast<MatrixInitStmt>()->values;
      } else {
        QD_ASSERT(stmt->lhs->ret_type.ptr_removed()->is<TensorType>() &&
                  stmt->rhs->ret_type.ptr_removed()->is<TensorType>());
        lhs_vals = stmt->lhs->is<MatrixInitStmt>() ? stmt->lhs->cast<MatrixInitStmt>()->values
                                                   : park_tensor_val(stmt->lhs, stmt);
        rhs_vals = stmt->rhs->is<MatrixInitStmt>() ? stmt->rhs->cast<MatrixInitStmt>()->values
                                                   : park_tensor_val(stmt->rhs, stmt);
      }

      QD_ASSERT(rhs_vals.size() == lhs_vals.size());

      size_t num_elements = lhs_vals.size();
      auto primitive_type = stmt_dtype.get_element_type();
      std::vector<Stmt *> matrix_init_values;
      for (size_t i = 0; i < num_elements; i++) {
        auto binary_stmt = std::make_unique<BinaryOpStmt>(stmt->op_type, lhs_vals[i], rhs_vals[i]);
        matrix_init_values.push_back(binary_stmt.get());
        binary_stmt->ret_type = primitive_type;

        delayed_modifier_.insert_before(stmt, std::move(binary_stmt));
      }

      auto matrix_init_stmt = std::make_unique<MatrixInitStmt>(matrix_init_values);
      matrix_init_stmt->ret_type = stmt->ret_type;

      immediate_modifier_.replace_usages_with(stmt, matrix_init_stmt.get());
      delayed_modifier_.insert_before(stmt, std::move(matrix_init_stmt));

      delayed_modifier_.erase(stmt);
    }
  }

  void visit(PrintStmt *stmt) override {
    auto const &contents = stmt->contents;
    auto const &formats = stmt->formats;

    using EntryType = PrintStmt::EntryType;
    using FormatType = PrintStmt::FormatType;
    using PairType = std::pair<std::vector<EntryType>, std::vector<FormatType>>;
    auto push_content_and_format = [](PairType &pair, EntryType content, FormatType format = std::nullopt) {
      pair.first.push_back(content);
      pair.second.push_back(format);
    };
    auto get_num_pairs = [](PairType const &pair) -> size_t {
      QD_ASSERT(pair.first.size() == pair.second.size());
      return pair.first.size();
    };
    auto get_pair_at = [](PairType const &pair, size_t index) -> std::pair<EntryType, FormatType> {
      return {pair.first[index], pair.second[index]};
    };

    PairType new_pair;
    for (size_t pair_i = 0; pair_i < contents.size(); ++pair_i) {
      const EntryType &content = contents[pair_i];
      const FormatType &format = formats[pair_i];
      if (auto string_ptr = std::get_if<std::string>(&content)) {
        push_content_and_format(new_pair, *string_ptr, format);
      } else {
        Stmt *print_stmt = std::get<Stmt *>(content);
        if (print_stmt->is<MatrixInitStmt>()) {
          auto matrix_init_stmt = print_stmt->cast<MatrixInitStmt>();
          auto tensor_shape = print_stmt->ret_type->as<TensorType>()->get_shape();

          bool is_matrix = tensor_shape.size() == 2;
          int m = tensor_shape[0];

          push_content_and_format(new_pair, "[");
          if (is_matrix) {
            int n = tensor_shape[1];
            for (size_t i = 0; i < m; i++) {
              push_content_and_format(new_pair, "[");
              for (size_t j = 0; j < n; j++) {
                size_t index = i * n + j;
                push_content_and_format(new_pair, matrix_init_stmt->values[index], format);
                if (j != n - 1) {
                  push_content_and_format(new_pair, ", ");
                }
              }
              push_content_and_format(new_pair, "]");

              if (i != m - 1) {
                push_content_and_format(new_pair, ", ");
              }
            }
          } else {
            for (size_t i = 0; i < m; i++) {
              push_content_and_format(new_pair, matrix_init_stmt->values[i], format);
              if (i != m - 1) {
                push_content_and_format(new_pair, ", ");
              }
            }
          }
          push_content_and_format(new_pair, "]");
        } else {
          push_content_and_format(new_pair, print_stmt, format);
        }
      }
    }

    // Merge string contents
    PairType merged_pair;
    std::string merged_string = "";
    for (size_t i = 0; i < get_num_pairs(new_pair); ++i) {
      auto const &[content, format] = get_pair_at(new_pair, i);
      if (auto string_content = std::get_if<std::string>(&content)) {
        merged_string += *string_content;
        QD_ASSERT(!format.has_value());
      } else {
        if (!merged_string.empty()) {
          push_content_and_format(merged_pair, merged_string);
          merged_string = "";
        }
        push_content_and_format(merged_pair, content, format);
      }
    }
    if (!merged_string.empty()) {
      push_content_and_format(merged_pair, merged_string);
    }

    delayed_modifier_.insert_before(stmt, Stmt::make<PrintStmt>(merged_pair.first, merged_pair.second));
    delayed_modifier_.erase(stmt);
  }

  /*
    Before:
      TensorType<4 x i32> val = AtomicStmt(TensorType<4 x i32>* dest,
                                           TensorType<4 x i32>  val)

    After:
      i32* dest_ptr_0 = MatrixPtrStmt(dest, 0)
      i32* dest_ptr_1 = MatrixPtrStmt(dest, 1)
      i32* dest_ptr_2 = MatrixPtrStmt(dest, 2)
      i32* dest_ptr_3 = MatrixPtrStmt(dest, 3)

      i32 dest_val0 = AtomicStmt(dest_ptr_0,
                                 val->cast<MatrixInitStmt>()->val[0])
      i32 dest_val1 = AtomicStmt(dest_ptr_1,
                                 val->cast<MatrixInitStmt>()->val[1])
      i32 dest_val2 = AtomicStmt(dest_ptr_2,
                                 val->cast<MatrixInitStmt>()->val[2])
      i32 dest_val3 = AtomicStmt(dest_ptr_3,
                                 val->cast<MatrixInitStmt>()->val[3])

      tmp = MatrixInitStmt(dest_val0, dest_val1,
                           dest_val2, dest_val3)

      stmt->replace_all_usages_with(tmp)
  */
  void visit(AtomicOpStmt *stmt) override {
    auto dest_dtype = stmt->dest->ret_type.ptr_removed();
    auto val_dtype = stmt->val->ret_type;

    bool half2_optimizable = half2_optimization_enabled_;
    bool is_tensor_type = false;
    if (dest_dtype->is<TensorType>()) {
      is_tensor_type = true;
      half2_optimizable &= (dest_dtype.get_element_type() == PrimitiveType::f16);
      half2_optimizable &= (dest_dtype->as<TensorType>()->get_num_elements() == 2);
    } else {
      half2_optimizable = false;
    }
    is_tensor_type |= val_dtype->is<TensorType>();

    if (half2_optimizable) {
      /*
        Before:
          TensorType<2 x i32> old_val = AtomicStmt(TensorType<2 x i32>* dest,
                                                   TensorType<2 x i32>  val)

        After:
          TensorType<2 x i32> old_val = AtomicStmt(TensorType<2 x i32>* dest,
                                                   TensorType<2 x i32>  val)

          TensorType(2, f16)* old_val_alloc = AllocaStmt(TensorType(2, f16))
          LocalStoreStmt(old_val_alloc, old_val)

          f16* old_val_ptr0 = MatrixPtrStmt(old_val_alloc, 0)
          f16* old_val_ptr1 = MatrixPtrStmt(old_val_alloc, 0)

          f16 old_val0 = LoadStmt(old_val_ptr0)
          f16 old_val1 = LoadStmt(old_val_ptr1)

          tmp = MatrixInitStmt(old_val0, old_val1)

          stmt->replace_all_usages_with(tmp)
      */
      auto atomic_stmt = std::make_unique<AtomicOpStmt>(stmt->op_type, stmt->dest, stmt->val);
      atomic_stmt->ret_type = stmt->ret_type;

      auto alloca_stmt = std::make_unique<AllocaStmt>(dest_dtype);

      auto local_store_stmt = std::make_unique<LocalStoreStmt>(alloca_stmt.get(), atomic_stmt.get());

      auto zero = std::make_unique<ConstStmt>(TypedConstant(PrimitiveType::i32, 0));
      auto one = std::make_unique<ConstStmt>(TypedConstant(PrimitiveType::i32, 1));

      auto matrix_ptr_0 = std::make_unique<MatrixPtrStmt>(alloca_stmt.get(), zero.get());
      auto matrix_ptr_1 = std::make_unique<MatrixPtrStmt>(alloca_stmt.get(), one.get());
      matrix_ptr_0->ret_type = PrimitiveType::f16;
      matrix_ptr_0->ret_type.set_is_pointer(true);
      matrix_ptr_1->ret_type = PrimitiveType::f16;
      matrix_ptr_1->ret_type.set_is_pointer(true);

      auto load_stmt_0 = std::make_unique<LocalLoadStmt>(matrix_ptr_0.get());
      auto load_stmt_1 = std::make_unique<LocalLoadStmt>(matrix_ptr_1.get());
      load_stmt_0->ret_type = PrimitiveType::f16;
      load_stmt_1->ret_type = PrimitiveType::f16;

      auto matrix_init_stmt =
          std::make_unique<MatrixInitStmt>(std::vector<Stmt *>{load_stmt_0.get(), load_stmt_1.get()});
      matrix_init_stmt->ret_type = stmt->ret_type;

      immediate_modifier_.replace_usages_with(stmt, matrix_init_stmt.get());
      delayed_modifier_.insert_before(stmt, std::move(atomic_stmt));
      delayed_modifier_.insert_before(stmt, std::move(alloca_stmt));
      delayed_modifier_.insert_before(stmt, std::move(local_store_stmt));
      delayed_modifier_.insert_before(stmt, std::move(zero));
      delayed_modifier_.insert_before(stmt, std::move(one));
      delayed_modifier_.insert_before(stmt, std::move(matrix_ptr_0));
      delayed_modifier_.insert_before(stmt, std::move(matrix_ptr_1));
      delayed_modifier_.insert_before(stmt, std::move(load_stmt_0));
      delayed_modifier_.insert_before(stmt, std::move(load_stmt_1));
      delayed_modifier_.insert_before(stmt, std::move(matrix_init_stmt));

      delayed_modifier_.erase(stmt);

    } else if (is_tensor_type) {
      // Make sure broadcasting has been correctly applied by
      // AtomicOpExpression::type_check().
      QD_ASSERT(dest_dtype->is<TensorType>() && val_dtype->is<TensorType>());
      // However, since the type conversions are delayed until
      // irpass::type_check(), we only check for the shape here.
      QD_ASSERT(dest_dtype->cast<TensorType>()->get_shape() == val_dtype->cast<TensorType>()->get_shape());
      // Scalarization for LoadStmt should have already replaced val operand
      // to MatrixInitStmt. V1 vector passthrough: an exempt tensor producer is
      // not a MatrixInitStmt - park it in a temp alloca and read per element.
      std::vector<Stmt *> val_values;
      if (stmt->val->is<MatrixInitStmt>()) {
        val_values = stmt->val->cast<MatrixInitStmt>()->values;
      } else {
        QD_ASSERT(stmt->val->ret_type.ptr_removed()->is<TensorType>());
        val_values = park_tensor_val(stmt->val, stmt);
      }

      size_t num_elements = val_values.size();
      auto primitive_type = stmt->ret_type.get_element_type();

      // Scalarize dest & val
      std::vector<Stmt *> matrix_init_values;
      for (size_t i = 0; i < num_elements; i++) {
        // scalarize to dest_i
        auto const_stmt = std::make_unique<ConstStmt>(TypedConstant(get_data_type<int32>(), i));

        // Merge with previous MatrixPtrStmt
        std::unique_ptr<MatrixPtrStmt> matrix_ptr_stmt = nullptr;
        if (stmt->dest->is<MatrixPtrStmt>()) {
          /*
            <*[Tensor (16) [Tensor (4) f32]]> $5 = alloca(shared)
            <*[Tensor (4) f32]> $11 = shift ptr [$5 + $9]
            <[Tensor (4) f32]> $12 : local store [$11 <- $10]
          */
          auto matrix_ptr_stmt_ptr = stmt->dest->as<MatrixPtrStmt>();

          auto base_offset = matrix_ptr_stmt_ptr->offset;
          auto merged_offset = std::make_unique<BinaryOpStmt>(BinaryOpType::add, base_offset, const_stmt.get());
          merged_offset->ret_type = base_offset->ret_type;
          matrix_ptr_stmt = std::make_unique<MatrixPtrStmt>(matrix_ptr_stmt_ptr->origin, merged_offset.get());
          matrix_ptr_stmt->ret_type = primitive_type;
          matrix_ptr_stmt->ret_type.set_is_pointer(true);

          delayed_modifier_.insert_before(stmt, std::move(merged_offset));
        } else {
          matrix_ptr_stmt = std::make_unique<MatrixPtrStmt>(stmt->dest, const_stmt.get());
        }

        matrix_ptr_stmt->ret_type = primitive_type;
        matrix_ptr_stmt->ret_type.set_is_pointer(true);

        // scalarize to val_i
        auto val_stmt = val_values[i];

        // assemble to scalarized atomic_op
        auto atomic_stmt = std::make_unique<AtomicOpStmt>(stmt->op_type, matrix_ptr_stmt.get(), val_stmt);
        atomic_stmt->ret_type = primitive_type;

        matrix_init_values.push_back(atomic_stmt.get());

        delayed_modifier_.insert_before(stmt, std::move(const_stmt));
        delayed_modifier_.insert_before(stmt, std::move(matrix_ptr_stmt));
        delayed_modifier_.insert_before(stmt, std::move(atomic_stmt));
      }

      auto matrix_init_stmt = std::make_unique<MatrixInitStmt>(matrix_init_values);
      matrix_init_stmt->ret_type = stmt->ret_type;

      immediate_modifier_.replace_usages_with(stmt, matrix_init_stmt.get());
      delayed_modifier_.insert_before(stmt, std::move(matrix_init_stmt));

      delayed_modifier_.erase(stmt);
    }
  }

  /*
    Before:
      TensorType<4 x i32> val = TernaryStmt(TensorType<4 x i32> cond,
                                            TensorType<4 x i32> lhs,
                                            TensorType<4 x i32> rhs)

    After:
      i32 val0 = TernaryStmt(cond->cast<MatrixInitStmt>()->val[0],
                             lhs->cast<MatrixInitStmt>()->val[0],
                             rhs->cast<MatrixInitStmt>()->val[0])

      i32 val1 = TernaryStmt(cond->cast<MatrixInitStmt>()->val[1],
                             lhs->cast<MatrixInitStmt>()->val[1],
                             rhs->cast<MatrixInitStmt>()->val[1])

      i32 val2 = TernaryStmt(cond->cast<MatrixInitStmt>()->val[2],
                             lhs->cast<MatrixInitStmt>()->val[2],
                             rhs->cast<MatrixInitStmt>()->val[2])

      i32 val3 = TernaryStmt(cond->cast<MatrixInitStmt>()->val[3],
                             lhs->cast<MatrixInitStmt>()->val[3],
                             rhs->cast<MatrixInitStmt>()->val[3])

      tmp = MatrixInitStmt(val0, val1, val2, val3)

      stmt->replace_all_usages_with(tmp)
  */
  void visit(TernaryOpStmt *stmt) override {
    // V1 vector passthrough: exempt-class vector select keeps its tensor form.
    if (is_exempt_vec_value_stmt(stmt))
      return;
    auto cond_dtype = stmt->op1->ret_type.ptr_removed();
    auto op2_dtype = stmt->op2->ret_type.ptr_removed();
    auto op3_dtype = stmt->op3->ret_type.ptr_removed();
    if (cond_dtype->is<TensorType>()) {
      // Make sure broadcasting has been correctly applied by
      // TernaryOpExpression::type_check().
      QD_ASSERT(cond_dtype->is<TensorType>() && op2_dtype->is<TensorType>() && op3_dtype->is<TensorType>());
      // However, since the type conversions are delayed until
      // irpass::type_check(), we only check for the shape here.
      QD_ASSERT(cond_dtype.get_shape() == op2_dtype.get_shape());
      QD_ASSERT(op2_dtype.get_shape() == op3_dtype.get_shape());
      // A42/LSE-3: a tensor operand need not be a MatrixInitStmt - a
      // QD_ADSTACK_LSE3 kept-whole stack's whole-tensor load-top reaches here
      // in tensor form. Park such operands and take the lanes per element,
      // same as visit(Unary/BinaryOpStmt).
      auto operand_lanes = [&](Stmt *v) {
        return v->is<MatrixInitStmt>() ? v->cast<MatrixInitStmt>()->values : park_tensor_val(v, stmt);
      };
      std::vector<Stmt *> cond_vals = operand_lanes(stmt->op1);
      std::vector<Stmt *> op2_vals = operand_lanes(stmt->op2);
      std::vector<Stmt *> op3_vals = operand_lanes(stmt->op3);

      QD_ASSERT(cond_vals.size() == op2_vals.size());
      QD_ASSERT(op2_vals.size() == op3_vals.size());

      size_t num_elements = cond_vals.size();
      auto primitive_type = stmt->ret_type.get_element_type();
      std::vector<Stmt *> matrix_init_values;
      for (size_t i = 0; i < num_elements; i++) {
        auto ternary_stmt = std::make_unique<TernaryOpStmt>(stmt->op_type, cond_vals[i], op2_vals[i], op3_vals[i]);
        matrix_init_values.push_back(ternary_stmt.get());
        ternary_stmt->ret_type = primitive_type;

        delayed_modifier_.insert_before(stmt, std::move(ternary_stmt));
      }

      auto matrix_init_stmt = std::make_unique<MatrixInitStmt>(matrix_init_values);
      matrix_init_stmt->ret_type = stmt->ret_type;

      immediate_modifier_.replace_usages_with(stmt, matrix_init_stmt.get());
      delayed_modifier_.insert_before(stmt, std::move(matrix_init_stmt));

      delayed_modifier_.erase(stmt);
    } else if (cond_dtype->is<PrimitiveType>() && (op2_dtype->is<TensorType>() || op3_dtype->is<TensorType>())) {
      QD_ASSERT(cond_dtype->is<PrimitiveType>() && op2_dtype->is<TensorType>() && op3_dtype->is<TensorType>());
      QD_ASSERT(op2_dtype.get_shape() == op3_dtype.get_shape());
      // A42/LSE-3: same MatrixInit-or-park fallback as the tensor-cond branch.
      auto operand_lanes = [&](Stmt *v) {
        return v->is<MatrixInitStmt>() ? v->cast<MatrixInitStmt>()->values : park_tensor_val(v, stmt);
      };
      Stmt *cond_val = stmt->op1;

      std::vector<Stmt *> op2_vals = operand_lanes(stmt->op2);
      std::vector<Stmt *> op3_vals = operand_lanes(stmt->op3);

      QD_ASSERT(op2_vals.size() == op3_vals.size());

      size_t num_elements = op2_vals.size();
      auto primitive_type = stmt->ret_type.get_element_type();
      std::vector<Stmt *> matrix_init_values;
      for (size_t i = 0; i < num_elements; i++) {
        auto ternary_stmt = std::make_unique<TernaryOpStmt>(stmt->op_type, cond_val, op2_vals[i], op3_vals[i]);
        matrix_init_values.push_back(ternary_stmt.get());
        ternary_stmt->ret_type = primitive_type;

        delayed_modifier_.insert_before(stmt, std::move(ternary_stmt));
      }

      auto matrix_init_stmt = std::make_unique<MatrixInitStmt>(matrix_init_values);
      matrix_init_stmt->ret_type = stmt->ret_type;

      immediate_modifier_.replace_usages_with(stmt, matrix_init_stmt.get());
      delayed_modifier_.insert_before(stmt, std::move(matrix_init_stmt));

      delayed_modifier_.erase(stmt);
    }
  }

  void visit(GlobalStoreStmt *stmt) override {
    scalarize_store_stmt<GlobalStoreStmt>(stmt);
  }

  void visit(LocalStoreStmt *stmt) override {
    scalarize_store_stmt<LocalStoreStmt>(stmt);
  }

  void visit(GlobalLoadStmt *stmt) override {
    scalarize_load_stmt<GlobalLoadStmt>(stmt);
  }

  void visit(LocalLoadStmt *stmt) override {
    scalarize_load_stmt<LocalLoadStmt>(stmt);
  }

  void visit(ArgLoadStmt *stmt) override {
    if (!stmt->ret_type.is_pointer()) {
      return;
    }
    if (stmt->ret_type.ptr_removed()->is<StructType>()) {
      return;
    }
    auto ret_type = stmt->ret_type.ptr_removed().get_element_type();
    ret_type = TypeFactory::get_instance().get_pointer_type(ret_type);
    auto arg_load = std::make_unique<ArgLoadStmt>(stmt->arg_id, ret_type, stmt->is_ptr, stmt->create_load);

    immediate_modifier_.replace_usages_with(stmt, arg_load.get());

    delayed_modifier_.insert_before(stmt, std::move(arg_load));
    delayed_modifier_.erase(stmt);
  }

  /*
    Split an TensorTyped-AdStack into multiple scalar-typed AdStacks.

    Before:
      TensorType<4 x i32>* stack = AdStackAllocaStmt(TensorType<4 x i32>)

    After:
      i32* stack0 = AdStackAllocaStmt(i32)
      i32* stack1 = AdStackAllocaStmt(i32)
      i32* stack2 = AdStackAllocaStmt(i32)
      i32* stack3 = AdStackAllocaStmt(i32)

      scalarized_ad_stack_map_[stack] = {stack0, stack1, stack2, stack3}
  */
  void visit(AdStackAllocaStmt *stmt) override {
    // Vector adstack (perf/vector-adstack A1): exempt-class tensor stacks keep
    // their whole-tensor slot - one alloca, one push/pop/load per spill site.
    // Codegen (CPU LLVM) types the slot as the padded LLVM vector; slot byte
    // sizing comes from AdStackAllocaStmt::element_size_in_bytes which carries
    // the same padding.
    if (is_vector_adstack_dtype(stmt->dt)) {
      return;
    }
    if (stmt->dt->is<TensorType>()) {
      auto tensor_type = stmt->dt->as<TensorType>();
      auto element_type = tensor_type->get_element_type();
      auto num_elements = tensor_type->get_num_elements();
      std::vector<Stmt *> scalarized_ad_stack;
      for (int i = 0; i < num_elements; i++) {
        auto scalar_ad_stack = std::make_unique<AdStackAllocaStmt>(element_type, stmt->max_size);
        scalar_ad_stack->ret_type = element_type;
        scalar_ad_stack->ret_type.set_is_pointer(true);
        // Carry the per-launch size bound onto each scalar component. `determine_ad_stack_size` runs before this
        // pass and, for an adaptive tensor-typed stack, records a `size_expr` while leaving `max_size` at the seed
        // value of 1 for the runtime to overwrite. Every component is pushed and popped in lockstep with the tensor
        // stack, so they share its depth exactly; without cloning `size_expr` the component keeps only the seed
        // `max_size`, the launcher finds no symbolic tree and sizes the heap to that seed, and a scalar stack pushed
        // inside a runtime-bounded loop overflows once the loop runs more than once.
        if (stmt->size_expr) {
          scalar_ad_stack->size_expr = stmt->size_expr->clone();
        }

        scalarized_ad_stack.push_back(scalar_ad_stack.get());
        delayed_modifier_.insert_before(stmt, std::move(scalar_ad_stack));
      }
      scalarized_ad_stack_map_[stmt] = std::move(scalarized_ad_stack);
      delayed_modifier_.erase(stmt);
    }
  }

  /*
    Before:
      AdStackPopStmt(TensorType<4 x i32>* stack)

    After:
      AdStackPopStmt(scalarized_ad_stack_map_[stack][0])
      AdStackPopStmt(scalarized_ad_stack_map_[stack][1])
      AdStackPopStmt(scalarized_ad_stack_map_[stack][2])
      AdStackPopStmt(scalarized_ad_stack_map_[stack][3])
  */
  void visit(AdStackPopStmt *stmt) override {
    // Vector adstack (perf/vector-adstack A1): one pop manages the whole vec.
    if (is_vector_adstack_dtype(stmt->stack->as<AdStackAllocaStmt>()->dt)) {
      return;
    }
    if (stmt->stack->as<AdStackAllocaStmt>()->dt->is<TensorType>()) {
      auto tensor_type = stmt->stack->as<AdStackAllocaStmt>()->dt->as<TensorType>();
      auto num_elements = tensor_type->get_num_elements();
      QD_ASSERT(scalarized_ad_stack_map_.find(stmt->stack) != scalarized_ad_stack_map_.end());
      auto scalarized_ad_stack = scalarized_ad_stack_map_[stmt->stack];
      QD_ASSERT(num_elements == scalarized_ad_stack.size());
      for (int i = 0; i < num_elements; i++) {
        auto scalar_ad_stack_pop = std::make_unique<AdStackPopStmt>(scalarized_ad_stack[i]);
        delayed_modifier_.insert_before(stmt, std::move(scalar_ad_stack_pop));
      }
      delayed_modifier_.erase(stmt);
    }
  }

  /*
    Before:
      TensorType<4 x i32> val = MatrixInitStmt(...) // QD_ASSERT
      AdStackPushStmt(TensorType<4 x i32>* stack, val)

    After:
      AdStackPushStmt(scalarized_ad_stack_map_[stack][0], val->values[0])
      AdStackPushStmt(scalarized_ad_stack_map_[stack][1], val->values[1])
      AdStackPushStmt(scalarized_ad_stack_map_[stack][2], val->values[2])
      AdStackPushStmt(scalarized_ad_stack_map_[stack][3], val->values[3])
  */
  void visit(AdStackPushStmt *stmt) override {
    // Vector adstack (perf/vector-adstack A1): one push stores the whole vec
    // (exempt arith val or MatrixInit); no per-lane fleet, no park.
    if (is_vector_adstack_dtype(stmt->stack->as<AdStackAllocaStmt>()->dt)) {
      return;
    }
    if (stmt->stack->as<AdStackAllocaStmt>()->dt->is<TensorType>()) {
      auto tensor_type = stmt->stack->as<AdStackAllocaStmt>()->dt->as<TensorType>();
      auto num_elements = tensor_type->get_num_elements();
      QD_ASSERT(scalarized_ad_stack_map_.find(stmt->stack) != scalarized_ad_stack_map_.end());
      auto scalarized_ad_stack = scalarized_ad_stack_map_[stmt->stack];
      QD_ASSERT(num_elements == scalarized_ad_stack.size());

      // V1 vector passthrough: the pushed value may be an exempt tensor op
      // (not a MatrixInitStmt). Park it in a temp alloca and push per element.
      std::vector<Stmt *> val_values;
      if (stmt->v->is<MatrixInitStmt>()) {
        val_values = stmt->v->as<MatrixInitStmt>()->values;
      } else {
        QD_ASSERT(stmt->v->ret_type.ptr_removed()->is<TensorType>());
        val_values = park_tensor_val(stmt->v, stmt);
      }
      for (int i = 0; i < num_elements; i++) {
        auto scalar_ad_stack_push = std::make_unique<AdStackPushStmt>(scalarized_ad_stack[i], val_values[i]);
        delayed_modifier_.insert_before(stmt, std::move(scalar_ad_stack_push));
      }
      delayed_modifier_.erase(stmt);
    }
  }

  /*
    Before:
      val = AdStackLoadTopStmt(TensorType<4 x i32>* stack)

    After:
      val0 = AdStackLoadTopStmt(scalarized_ad_stack_map_[stack][0])
      val1 = AdStackLoadTopStmt(scalarized_ad_stack_map_[stack][1])
      val2 = AdStackLoadTopStmt(scalarized_ad_stack_map_[stack][2])
      val3 = AdStackLoadTopStmt(scalarized_ad_stack_map_[stack][3])

      matrix_init_stmt = MatrixInitStmt({val0, val1, val2, val3})

      replace_all_usages_with(val, matrix_init_stmt)
  */
  void visit(AdStackLoadTopStmt *stmt) override {
    // Vector adstack (perf/vector-adstack A1): whole-tensor load (or, with
    // return_ptr=true, the typed slot pointer for downstream lane GEPs).
    if (is_vector_adstack_dtype(stmt->stack->as<AdStackAllocaStmt>()->dt)) {
      return;
    }
    if (stmt->stack->as<AdStackAllocaStmt>()->dt->is<TensorType>()) {
      auto tensor_type = stmt->stack->as<AdStackAllocaStmt>()->dt->as<TensorType>();
      auto num_elements = tensor_type->get_num_elements();
      auto element_type = tensor_type->get_element_type();
      QD_ASSERT(scalarized_ad_stack_map_.find(stmt->stack) != scalarized_ad_stack_map_.end());
      auto scalarized_ad_stack = scalarized_ad_stack_map_[stmt->stack];
      QD_ASSERT(num_elements == scalarized_ad_stack.size());

      std::vector<Stmt *> scalar_ad_stack_load_top;
      for (int i = 0; i < num_elements; i++) {
        auto scalar_ad_stack_load_top_stmt = std::make_unique<AdStackLoadTopStmt>(scalarized_ad_stack[i]);
        scalar_ad_stack_load_top_stmt->ret_type = element_type;

        scalar_ad_stack_load_top.push_back(scalar_ad_stack_load_top_stmt.get());
        delayed_modifier_.insert_before(stmt, std::move(scalar_ad_stack_load_top_stmt));
      }
      auto matrix_init_stmt = std::make_unique<MatrixInitStmt>(scalar_ad_stack_load_top);
      matrix_init_stmt->ret_type = tensor_type;

      stmt->replace_usages_with(matrix_init_stmt.get());
      delayed_modifier_.insert_before(stmt, std::move(matrix_init_stmt));
      delayed_modifier_.erase(stmt);
    }
  }

  /*
    Before:
      val = AdStackLoadTopAdjStmt(TensorType<4 x i32>* stack)

    After:
      val0 = AdStackLoadTopAdjStmt(scalarized_ad_stack_map_[stack][0])
      val1 = AdStackLoadTopAdjStmt(scalarized_ad_stack_map_[stack][1])
      val2 = AdStackLoadTopAdjStmt(scalarized_ad_stack_map_[stack][2])
      val3 = AdStackLoadTopAdjStmt(scalarized_ad_stack_map_[stack][3])

      matrix_init_stmt = MatrixInitStmt({val0, val1, val2, val3})

      replace_all_usages_with(val, matrix_init_stmt)
  */
  void visit(AdStackLoadTopAdjStmt *stmt) override {
    // Vector adstack (perf/vector-adstack A1): whole-tensor adjoint load.
    if (is_vector_adstack_dtype(stmt->stack->as<AdStackAllocaStmt>()->dt)) {
      return;
    }
    if (stmt->stack->as<AdStackAllocaStmt>()->dt->is<TensorType>()) {
      auto tensor_type = stmt->stack->as<AdStackAllocaStmt>()->dt->as<TensorType>();
      auto num_elements = tensor_type->get_num_elements();
      auto element_type = tensor_type->get_element_type();
      QD_ASSERT(scalarized_ad_stack_map_.find(stmt->stack) != scalarized_ad_stack_map_.end());
      auto scalarized_ad_stack = scalarized_ad_stack_map_[stmt->stack];
      QD_ASSERT(num_elements == scalarized_ad_stack.size());

      std::vector<Stmt *> scalar_ad_stack_load_top;
      for (int i = 0; i < num_elements; i++) {
        auto scalar_ad_stack_load_top_stmt = std::make_unique<AdStackLoadTopAdjStmt>(scalarized_ad_stack[i]);
        scalar_ad_stack_load_top_stmt->ret_type = element_type;

        scalar_ad_stack_load_top.push_back(scalar_ad_stack_load_top_stmt.get());
        delayed_modifier_.insert_before(stmt, std::move(scalar_ad_stack_load_top_stmt));
      }
      auto matrix_init_stmt = std::make_unique<MatrixInitStmt>(scalar_ad_stack_load_top);
      matrix_init_stmt->ret_type = tensor_type;

      stmt->replace_usages_with(matrix_init_stmt.get());
      delayed_modifier_.insert_before(stmt, std::move(matrix_init_stmt));
      delayed_modifier_.erase(stmt);
    }
  }

  /*
    Before:
      TensorType<4 x i32> val = MatrixInitStmt(...) // QD_ASSERT
      AdStackAccAdjointStmt(TensorType<4 x i32>* stack, val)

    After:
      AdStackAccAdjointStmt(scalarized_ad_stack_map_[stack][0], val->values[0])
      AdStackAccAdjointStmt(scalarized_ad_stack_map_[stack][1], val->values[1])
      AdStackAccAdjointStmt(scalarized_ad_stack_map_[stack][2], val->values[2])
      AdStackAccAdjointStmt(scalarized_ad_stack_map_[stack][3], val->values[3])
  */
  void visit(AdStackAccAdjointStmt *stmt) override {
    // Vector adstack (perf/vector-adstack A1): one vector fadd accumulates the
    // whole-vec adjoint into the slot.
    if (is_vector_adstack_dtype(stmt->stack->as<AdStackAllocaStmt>()->dt)) {
      return;
    }
    if (stmt->stack->as<AdStackAllocaStmt>()->dt->is<TensorType>()) {
      auto tensor_type = stmt->stack->as<AdStackAllocaStmt>()->dt->as<TensorType>();
      auto num_elements = tensor_type->get_num_elements();
      QD_ASSERT(scalarized_ad_stack_map_.find(stmt->stack) != scalarized_ad_stack_map_.end());
      auto scalarized_ad_stack = scalarized_ad_stack_map_[stmt->stack];
      QD_ASSERT(num_elements == scalarized_ad_stack.size());

      // V1 vector passthrough: same non-MatrixInit tensor val handling as
      // visit(AdStackPushStmt) above.
      std::vector<Stmt *> val_values;
      if (stmt->v->is<MatrixInitStmt>()) {
        val_values = stmt->v->as<MatrixInitStmt>()->values;
      } else {
        QD_ASSERT(stmt->v->ret_type.ptr_removed()->is<TensorType>());
        val_values = park_tensor_val(stmt->v, stmt);
      }
      for (int i = 0; i < num_elements; i++) {
        auto scalar_ad_stack_push =
            std::make_unique<AdStackAccAdjointStmt>(scalarized_ad_stack[i], val_values[i]);
        delayed_modifier_.insert_before(stmt, std::move(scalar_ad_stack_push));
      }
      delayed_modifier_.erase(stmt);
    }
  }

  static bool run(IRNode *node, bool half2_optimization_enabled) {
    Scalarize pass(node, half2_optimization_enabled);
    node->accept(&pass);
    return pass.delayed_modifier_.modify_ir();
  }

 private:
  using BasicStmtVisitor::visit;
  std::unordered_map<Stmt *, std::vector<Stmt *>> scalarized_ad_stack_map_;
};

// The GatherScalarizableLocalPointers gathers all local TensorType allocas
// only indexed with constants, which can then be scalarized in the
// ScalarizeLocalPointers pass.
class GatherScalarizableLocalPointers : public BasicStmtVisitor {
 private:
  using BasicStmtVisitor::visit;

  std::unordered_map<Stmt *, bool> is_alloca_scalarizable_;
  // V1 vector passthrough (A42-park fix, perf/adj-vec-exempt-fix): allocas
  // that must keep tensor storage because a whole-tensor LocalStoreStmt still
  // targets them. See visit(LocalStoreStmt) below.
  std::unordered_set<Stmt *> whole_vector_store_slots_;

 public:
  void visit(AllocaStmt *stmt) override {
    if (stmt->ret_type.ptr_removed()->is<TensorType>()) {
      QD_ASSERT(is_alloca_scalarizable_.count(stmt) == 0);
      is_alloca_scalarizable_[stmt] = !stmt->is_shared;
    }
  }

  // V1 vector passthrough (A42-park fix): scalarize_store_stmt /
  // park_tensor_val spill an exempt-class tensor value into a temp tensor
  // alloca with a *whole-vector* LocalStoreStmt (the only IR-level lane
  // extraction is store-then-MatrixPtr-load-back). Gather only inspects
  // MatrixPtr uses, so such a park slot looks scalarizable; ScalarizePointers
  // would then split it into per-element scalar allocas and erase the original
  // alloca, leaving the parked whole-vector store's dest dangling — codegen
  // emits `store <4 x float> %x, <null operand!>` and the LLVM verifier kills
  // the compile (stage-1 terminal blocker). Keep park slots in tensor form:
  // they lower to a `<4 x float>` alloca + vector store + per-lane GEP
  // read-back (CPU-10 typing). env-off inert by construction:
  // is_exempt_vec_type() is constant-false unless QD_SCALARIZE_VEC_EXEMPT=1.
  void visit(LocalStoreStmt *stmt) override {
    // (The LSE-3 arm covers only parks of kept-whole stack loads -
    // lse3_park_store - keeping adstack-free kernels bit-identical to
    // env-off.)
    if (stmt->dest->is<AllocaStmt>() &&
        (is_exempt_vec_type(stmt->val->ret_type) || lse3_park_store(stmt))) {
      whole_vector_store_slots_.insert(stmt->dest);
    }
  }

  void visit(MatrixPtrStmt *stmt) override {
    if (stmt->origin->is<AllocaStmt>()) {
      QD_ASSERT(is_alloca_scalarizable_.count(stmt->origin) == 1);
      if (!stmt->offset->is<ConstStmt>()) {
        is_alloca_scalarizable_[stmt->origin] = false;
        return;
      }
      // A63: since A54, kernels above cfg_auto_skip_threshold reach this
      // pass without the full cfg_optimization (light simplify path only),
      // so speculative/dead out-of-range MatrixPtr IR that full cfg used to
      // fold away before scalarize can survive to here. ScalarizePointers
      // throws on an out-of-range const offset mid-rewrite, which would
      // abort a compile that the pre-A54 pipeline handled. Demote the
      // alloca instead: semantics unchanged (the alloca keeps tensor
      // storage and the dead pointer is dropped by ordinary cleanup; a
      // genuinely executed out-of-range access is a kernel-level bug that
      // scalarize must not paper over either way).
      const auto tensor_type = stmt->origin->ret_type.ptr_removed()->cast<TensorType>();
      QD_ASSERT(tensor_type != nullptr);
      const int offset = stmt->offset->cast<ConstStmt>()->val.val_int32();
      if (offset < 0 || offset >= (int)tensor_type->get_num_elements()) {
        is_alloca_scalarizable_[stmt->origin] = false;
      }
    }
  }

  static std::unordered_set<Stmt *> run(IRNode *node) {
    GatherScalarizableLocalPointers pass;
    node->accept(&pass);
    std::unordered_set<Stmt *> result;
    for (auto &[k, v] : pass.is_alloca_scalarizable_) {
      if (v) {
        result.insert(k);
      }
    }
    // V1 vector passthrough (A42-park fix): drop park slots (see
    // visit(LocalStoreStmt)). Kept out of is_alloca_scalarizable_ so the
    // visit(AllocaStmt) double-visit assert cannot observe this side channel.
    for (auto *stmt : pass.whole_vector_store_slots_) {
      result.erase(stmt);
    }
    return result;
  }
};

class ScalarizePointers : public BasicStmtVisitor {
 public:
  ImmediateIRModifier immediate_modifier_;
  DelayedIRModifier delayed_modifier_;

  std::unordered_set<Stmt *> scalarizable_allocas_;
  // { original_alloca_stmt : [scalarized_alloca_stmt0, ...] }
  std::unordered_map<Stmt *, std::vector<Stmt *>> scalarized_local_tensor_map_;

  explicit ScalarizePointers(IRNode *node, const std::unordered_set<Stmt *> &scalarizable_allocas)
      : immediate_modifier_(node), scalarizable_allocas_(scalarizable_allocas) {
  }

  /*
    Accessing scalar values are always more efficient than accessing elements
    from a vector - the former generates less instructions, leading to better
    performance in both compilation and runtime.

    Although we can do nothing about "global" tensors like tensors from
    ArgLoadStmt or GlobalPtrStmt, we can still optimize "local" tensors like
    tensors from AllocaStmt. In this pass, we ask AllocaStmt to allocate
    multiple scalarized PrimitiveTyped variables in replacement of the
    original TensorType.

    An additional container "scalarized_local_tensor_map_" is used to keep
    track of the scalarized AllocaStmt, for later use in LoadStmt and
    StoreStmt.

    Before:
      TensorType<4 x i32>* addr = AllocaStmt(TensorType<4 x i32>)

    After:
      i32 addr0 = AllocaStmt(i32)
      i32 addr1 = AllocaStmt(i32)
      i32 addr2 = AllocaStmt(i32)
      i32 addr3 = AllocaStmt(i32)

      scalarized_local_tensor_map_[addr] = {addr0, addr1, addr2, addr3}
  */
  void visit(AllocaStmt *stmt) override {
    if (scalarizable_allocas_.count(stmt) == 1) {
      auto tensor_type = stmt->ret_type.ptr_removed()->cast<TensorType>();
      QD_ASSERT(tensor_type != nullptr);
      auto primitive_type = tensor_type->get_element_type();

      QD_ASSERT(scalarized_local_tensor_map_.count(stmt) == 0);
      scalarized_local_tensor_map_[stmt] = {};
      for (size_t i = 0; i < tensor_type->get_num_elements(); i++) {
        auto scalarized_alloca_stmt = std::make_unique<AllocaStmt>(primitive_type);
        scalarized_alloca_stmt->ret_type = TypeFactory::get_instance().get_pointer_type(primitive_type);

        scalarized_local_tensor_map_[stmt].push_back(scalarized_alloca_stmt.get());
        delayed_modifier_.insert_before(stmt, std::move(scalarized_alloca_stmt));
      }

      delayed_modifier_.erase(stmt);
    }
  }

  void visit(MatrixPtrStmt *stmt) override {
    /*
      Before:
        MatrixPtrStmt(TensorType<4 x i32>* alloca_stmt, int offset)

      After:
        scalarized_alloca_stmt =
      scalarized_local_tensor_map_[alloca_stmt][offset]
        stmt->replace_all_usages_with(scalarized_alloca_stmt)
    */
    if (stmt->origin->is<AllocaStmt>() && scalarizable_allocas_.count(stmt->origin) == 1) {
      auto alloca_stmt = stmt->origin->cast<AllocaStmt>();
      auto tensor_type = alloca_stmt->ret_type.ptr_removed()->cast<TensorType>();
      QD_ASSERT(tensor_type != nullptr);
      int num_elements = tensor_type->get_num_elements();
      QD_ASSERT(scalarized_local_tensor_map_.count(alloca_stmt));

      const auto &scalarized_alloca_stmts = scalarized_local_tensor_map_[alloca_stmt];
      QD_ASSERT(scalarized_alloca_stmts.size() == num_elements);

      QD_ASSERT(stmt->offset->is<ConstStmt>());
      int offset = stmt->offset->cast<ConstStmt>()->val.val_int32();

      if (offset >= (int)scalarized_alloca_stmts.size()) {
        // A21: QD_ERROR here hits __builtin_unreachable (UB -> SIGABRT with
        // the message eaten). Raise a catchable exception instead so the
        // message surfaces through the python boundary.
        // A21: print the offending MatrixPtr and its origin alloca (with
        // source debug info) so the failing kernel variable is identifiable.
        std::string ptr_txt, alloca_txt;
        irpass::print(stmt, &ptr_txt, true, false);
        irpass::print(stmt->origin, &alloca_txt, true, false);
        throw std::runtime_error(fmt::format(
            "scalarize: MatrixPtr offset {} out of range for local tensor of {} elements\n"
            "MatrixPtr stmt:\n{}origin alloca:\n{}",
            offset, (int)scalarized_alloca_stmts.size(), ptr_txt, alloca_txt));
      }
      QD_ASSERT(offset < scalarized_alloca_stmts.size());
      auto new_stmt = scalarized_alloca_stmts[offset];

      immediate_modifier_.replace_usages_with(stmt, new_stmt);
      delayed_modifier_.erase(stmt);
      return;
    }

    /*
      Before:
        TensorType<4 x i32>* ptr = GlobalTempStmt(offset_0)
        i32* ptr_1 = MatrixPtrStmt(ptr, offset_1)

      After:
        i32* $1 = GlobalTempStmt(offset_0 + offset_1 * sizeof(i32))
        replace_all_usages_with(ptr_1, $1)
    */
    if (stmt->origin->is<GlobalTemporaryStmt>() && stmt->offset->is<ConstStmt>()) {
      auto global_temp_stmt = stmt->origin->as<GlobalTemporaryStmt>();
      auto offset_0 = global_temp_stmt->offset;
      auto offset_1 = stmt->offset->as<ConstStmt>()->val.val_int32();
      auto new_offset = offset_0 + offset_1 * data_type_size(stmt->ret_type.ptr_removed());

      auto new_global_temp_stmt =
          std::make_unique<GlobalTemporaryStmt>(new_offset, stmt->ret_type.ptr_removed().get_element_type());
      new_global_temp_stmt->ret_type.set_is_pointer(true);

      stmt->replace_usages_with(new_global_temp_stmt.get());
      delayed_modifier_.insert_before(stmt, std::move(new_global_temp_stmt));
      delayed_modifier_.erase(stmt);
      return;
    }

    /*
      Before:
        TensorType<4 x i32>* ptr = ThreadLocalPtrStmt(offset_0)
        i32* ptr_1 = MatrixPtrStmt(ptr, offset_1)

      After:
        i32* $1 = ThreadLocalPtrStmt(offset_0 + offset_1 * sizeof(i32))
        replace_all_usages_with(ptr_1, $1)
    */
    if (stmt->origin->is<ThreadLocalPtrStmt>() && stmt->offset->is<ConstStmt>()) {
      auto thread_local_stmt = stmt->origin->as<ThreadLocalPtrStmt>();
      auto offset_0 = thread_local_stmt->offset;
      auto offset_1 = stmt->offset->as<ConstStmt>()->val.val_int32();
      auto new_offset = offset_0 + offset_1 * data_type_size(stmt->ret_type.ptr_removed());

      auto new_thread_local_stmt =
          std::make_unique<ThreadLocalPtrStmt>(new_offset, stmt->ret_type.ptr_removed().get_element_type());
      new_thread_local_stmt->ret_type.set_is_pointer(true);

      stmt->replace_usages_with(new_thread_local_stmt.get());
      delayed_modifier_.insert_before(stmt, std::move(new_thread_local_stmt));
      delayed_modifier_.erase(stmt);
      return;
    }
  }

  static bool run(IRNode *node, const std::unordered_set<Stmt *> &scalarizable_allocas) {
    ScalarizePointers pass(node, scalarizable_allocas);
    node->accept(&pass);
    return pass.delayed_modifier_.modify_ir();
  }

 private:
  using BasicStmtVisitor::visit;
};

ExtractLocalPointers::ExtractLocalPointers(IRNode *root) : immediate_modifier_(root) {
  if (root->is<OffloadedStmt>()) {
    top_level_ = root->as<OffloadedStmt>()->body.get();
  } else {
    QD_ASSERT(root->is<Block>());
    top_level_ = root->as<Block>();
  }
}

void ExtractLocalPointers::visit(OffloadedStmt *stmt) {
  // Extract to OffloadStmt
  Block *orig_top_level = top_level_;
  top_level_ = stmt->body.get();
  first_const_.clear();
  stmt->all_blocks_accept(this);
  top_level_ = orig_top_level;
}

void ExtractLocalPointers::visit(MatrixPtrStmt *stmt) {
  if (stmt->origin->is<AllocaStmt>()) {
    auto alloca_stmt = stmt->origin->cast<AllocaStmt>();
    auto tensor_type = alloca_stmt->ret_type.ptr_removed()->cast<TensorType>();
    QD_ASSERT(tensor_type != nullptr);
    // V1 vector passthrough: un-split exempt slots (whole-vector stores and
    // A42 park slots that ScalarizePointers left in tensor form) keep their
    // MatrixPtrs in place. The extracted + CSE'd single MatrixPtr inserted
    // after the alloca does not necessarily dominate later uses in sibling
    // blocks (make_adjoint reversed loops), which the LLVM verifier rejects
    // ("Instruction does not dominate all uses"). env-off inert: with the
    // env unset is_exempt_vec_type is constant-false and every tensor
    // alloca reachable here has already been split by ScalarizePointers.
    if (is_exempt_vec_type(alloca_stmt->ret_type)) {
      return;
    }
    if (stmt->offset->is<ConstStmt>()) {
      int offset = stmt->offset->cast<ConstStmt>()->val.val_int32();
      if (first_const_.count(offset) == 0) {
        first_const_[offset] = stmt->offset;
        delayed_modifier_.extract_to_block_front(stmt->offset, top_level_);
      }
      auto key = std::make_pair(alloca_stmt, offset);
      if (first_matrix_ptr_.count(key) == 0) {
        auto extracted = std::make_unique<MatrixPtrStmt>(alloca_stmt, first_const_[offset]);
        first_matrix_ptr_[key] = extracted.get();
        delayed_modifier_.insert_after(alloca_stmt, std::move(extracted));
      }
      auto new_stmt = first_matrix_ptr_[key];
      immediate_modifier_.replace_usages_with(stmt, new_stmt);
      delayed_modifier_.erase(stmt);
    }
  }
}

bool ExtractLocalPointers::run(IRNode *node) {
  ExtractLocalPointers pass(node);
  node->accept(&pass);
  return pass.delayed_modifier_.modify_ir();
}

class FuseMatrixPtr : public BasicStmtVisitor {
 private:
  using BasicStmtVisitor::visit;
  DelayedIRModifier modifier_;

 public:
  void visit(MatrixPtrStmt *stmt) override {
    if (stmt->origin->is<ExternalPtrStmt>()) {
      auto origin = stmt->origin->as<ExternalPtrStmt>();
      QD_ASSERT(stmt->origin->ret_type.ptr_removed()->is<TensorType>());

      std::vector<Stmt *> indices = origin->indices;
      indices.push_back(stmt->offset);

      // MatrixPtrStmt has flattened indices, linearization of which is done
      // during IndexExpression::flatten() Here we need to modify the
      // element_dim and element_shape a little bit.
      std::vector<int> element_shape = {
          std::accumulate(begin(origin->element_shape), end(origin->element_shape), 1, std::multiplies<>())};

      auto fused =
          std::make_unique<ExternalPtrStmt>(origin->base_ptr, indices, origin->ndim, element_shape, origin->is_grad);
      fused->ret_type = stmt->ret_type;
      // Note: Update base_ptr's ret_type so that it matches the ExternalPtrStmt
      // with flattened indices. Main goal is to keep all the hacks in a single
      // place so that they're easier to remove
      auto members = origin->base_ptr->as<ArgLoadStmt>()->ret_type.ptr_removed()->as<StructType>()->elements();
      bool needs_grad = members.size() > TypeFactory::GRAD_PTR_POS_IN_NDARRAY;
      auto type =
          TypeFactory::get_instance().get_ndarray_struct_type(fused->ret_type.ptr_removed(), origin->ndim, needs_grad);
      origin->base_ptr->as<ArgLoadStmt>()->ret_type = TypeFactory::get_instance().get_pointer_type((Type *)type);
      stmt->replace_usages_with(fused.get());
      modifier_.insert_before(stmt, std::move(fused));
      modifier_.erase(stmt);
      return;
    }

    if (stmt->origin->is<GetChStmt>() && stmt->origin->ret_type.ptr_removed()->is<TensorType>()) {
      auto origin = stmt->origin->as<GetChStmt>();

      if (!stmt->offset->is<ConstStmt>()) {
        return;
      }

      int offset = stmt->offset->as<ConstStmt>()->val.val_int32();

      auto input_ptr = origin->input_ptr;
      auto input_snode = origin->input_snode;
      bool is_bit_vectorized = origin->is_bit_vectorized;

      auto new_get_ch_stmt =
          std::make_unique<GetChStmt>(input_ptr, input_snode, origin->chid + offset, is_bit_vectorized);
      new_get_ch_stmt->ret_type = stmt->ret_type;

      stmt->replace_usages_with(new_get_ch_stmt.get());
      modifier_.insert_before(stmt, std::move(new_get_ch_stmt));
      modifier_.erase(stmt);
      return;
    }
  }

  static bool run(IRNode *node) {
    FuseMatrixPtr pass;
    node->accept(&pass);
    return pass.modifier_.modify_ir();
  }
};

namespace irpass {

bool scalarize(IRNode *root, bool half2_optimization_enabled) {
  QD_AUTO_PROF;
  bool modified = false;

  modified |= Scalarize::run(root, half2_optimization_enabled);
  auto scalarizable_allocas = GatherScalarizableLocalPointers::run(root);
  modified |= ScalarizePointers::run(root, scalarizable_allocas);
  modified |= ExtractLocalPointers::run(root);
  modified |= FuseMatrixPtr::run(root);
  return modified;
}

}  // namespace irpass

}  // namespace quadrants::lang
