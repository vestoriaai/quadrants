#pragma once

#include "quadrants/ir/analysis.h"
#include "quadrants/ir/ir.h"
#include "quadrants/ir/statements.h"
#include "quadrants/ir/transforms.h"
#include "quadrants/ir/visitors.h"
#include "quadrants/transforms/utils.h"

#include <typeinfo>
#include <algorithm>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace quadrants::lang {

// ----------------------------------------------------------------------------
// Shared helpers used across multiple autodiff translation units.
// ----------------------------------------------------------------------------

template <typename T>
Stmt *insert_const(const DataType &dtype, Stmt *stmt, const T &value, bool insert_before_me = false) {
  auto type = dtype.ptr_removed();
  Stmt *zero = nullptr;
  if (insert_before_me)
    zero = stmt->insert_before_me(Stmt::make<ConstStmt>(TypedConstant(type.get_element_type(), value)));
  else
    zero = stmt->insert_after_me(Stmt::make<ConstStmt>(TypedConstant(type.get_element_type(), value)));

  if (type->is<TensorType>()) {
    auto t_dtype = type->as<TensorType>();
    std::vector<Stmt *> values(t_dtype->get_num_elements(), zero);
    if (insert_before_me) {
      zero = zero->insert_before_me(Stmt::make<MatrixInitStmt>(values));
    } else {
      zero = zero->insert_after_me(Stmt::make<MatrixInitStmt>(values));
    }
    zero->ret_type = type;
  }
  return zero;
}

class IndependentBlockMetaData {
 public:
  bool is_ib = true;
  bool is_smallest_ib = true;
};

class NonLinearOps {
 public:
  inline static const std::set<TernaryOpType> ternary_collections{TernaryOpType::select};
  inline static const std::set<UnaryOpType> unary_collections{
      UnaryOpType::abs,  UnaryOpType::sin, UnaryOpType::cos, UnaryOpType::tan,  UnaryOpType::tanh, UnaryOpType::asin,
      UnaryOpType::acos, UnaryOpType::exp, UnaryOpType::log, UnaryOpType::sqrt, UnaryOpType::rsqrt};
  inline static const std::set<BinaryOpType> binary_collections{BinaryOpType::mul,   BinaryOpType::div,
                                                                BinaryOpType::atan2, BinaryOpType::pow,
                                                                BinaryOpType::min,   BinaryOpType::max};
};

// Recognize the stack-materialization shape `ReplaceLocalVarWithStacks` emits to subscript a stack-backed tensor's
// current top: a `LocalLoadStmt(MatrixPtrStmt(alloca, const_offset))` where `alloca` is a fresh `AllocaStmt` written by
// exactly one full-tensor `LocalStoreStmt` (no partial or atomic writes), placed before the load in the same block.
// That single store's value is the loaded tensor top; the alloca exists only so the forward store-to-load walker can
// trace the read (`AdStackPushStmt` is not a reaching def). Returns the store's value, or nullptr when the load does
// not match. The reverse pass uses this to reconstruct the per-iteration component from the recomputable top instead
// of spilling the last iteration's value through a single overwrite-each-iteration alloca.
inline Stmt *ad_stack_materialization_source(LocalLoadStmt *ll) {
  auto *mp = ll->src != nullptr ? ll->src->cast<MatrixPtrStmt>() : nullptr;
  if (mp == nullptr || mp->offset == nullptr || !mp->offset->is<ConstStmt>())
    return nullptr;
  auto *alloca = mp->origin != nullptr ? mp->origin->cast<AllocaStmt>() : nullptr;
  Block *block = ll->parent;
  if (alloca == nullptr || block == nullptr || alloca->parent != block)
    return nullptr;
  Stmt *store_val = nullptr;
  int store_pos = -1;
  int load_pos = -1;
  int write_count = 0;
  for (int i = 0; i < (int)block->statements.size(); i++) {
    Stmt *s = block->statements[i].get();
    if (s == ll) {
      load_pos = i;
    } else if (auto *st = s->cast<LocalStoreStmt>()) {
      if (st->dest == alloca) {
        store_val = st->val;
        store_pos = i;
        write_count++;
      } else if (auto *dst_mp = st->dest->cast<MatrixPtrStmt>()) {
        if (dst_mp->origin == alloca)
          write_count++;
      }
    } else if (auto *ao = s->cast<AtomicOpStmt>()) {
      if (ao->dest == alloca)
        write_count++;
    }
  }
  if (store_val == nullptr || write_count != 1 || store_pos < 0 || load_pos < 0 || store_pos >= load_pos)
    return nullptr;
  return store_val;
}

// ----------------------------------------------------------------------------
// §一百四十九 vector-load adjoint fix, rematerialization half: forward the read of a
// per-iteration local temp to its defining store, so the value can be RECOMPUTED in
// the reverse scope instead of being spilled to BackupSSA's single
// overwrite-each-iteration alloca (whose reverse read is the last forward
// iteration's value - the defect mechanism).
//
// Forwarding rule (straight-line, sound by construction): `ll` reads `alloca`
// (directly, or component-wise through MatrixPtr(origin == alloca)); scanning the
// load's OWN block backwards from the load, the nearest `LocalStoreStmt` with
// dest == alloca is the reaching def, PROVIDED no control-flow statement
// (if/for/while) and no atomic write to the alloca sits between the store and the
// load. Same-block straight-line reachability makes the store dominate the load and
// rules out cross-iteration recurrences (a load-before-store pattern finds no
// preceding store and refuses); conditional temps are refused because the scan
// stops at the enclosing if. Returns the store's value stmt, or nullptr.
// ----------------------------------------------------------------------------
inline Stmt *temp_alloca_store_source(LocalLoadStmt *ll) {
  Stmt *src = ll->src;
  if (src == nullptr)
    return nullptr;
  Stmt *alloca = nullptr;
  if (src->is<AllocaStmt>()) {
    alloca = src;
  } else if (auto *mp = src->cast<MatrixPtrStmt>()) {
    alloca = mp->origin;
  }
  if (alloca == nullptr || alloca->is<AdStackAllocaStmt>())
    return nullptr;
  Block *block = ll->parent;
  if (block == nullptr || alloca->parent == nullptr)
    return nullptr;
  int load_pos = -1;
  for (int i = 0; i < (int)block->statements.size(); i++) {
    if (block->statements[i].get() == ll) {
      load_pos = i;
      break;
    }
  }
  if (load_pos < 0)
    return nullptr;
  for (int i = load_pos - 1; i >= 0; --i) {
    Stmt *s = block->statements[i].get();
    if (auto *st = s->cast<LocalStoreStmt>()) {
      if (st->dest == alloca)
        return st->val;
      // A partial store or a store to a different alloca is inert for this read.
      continue;
    }
    if (auto *ao = s->cast<AtomicOpStmt>()) {
      if (ao->dest == alloca)
        return nullptr;  // RMW history is not forwardable.
      continue;
    }
    if (s->is<IfStmt>() || s->is<RangeForStmt>() || s->is<StructForStmt>() || s->is<WhileStmt>()) {
      // Control-flow boundary crossed before finding the defining store: either the
      // store is conditional relative to the load or the read is a cross-iteration
      // recurrence - refuse (the caller keeps the production spill path).
      return nullptr;
    }
  }
  return nullptr;
}

// ----------------------------------------------------------------------------
// Recomputable chain analyzer + cloner: decide whether a forward SSA value can be reconstructed in the reverse-pass
// scope from already-stack-backed allocas, kernel args, constants, and loop indices, and clone the DAG at a target
// insertion point. Cross-stage shared infrastructure: used by `EliminateRecomputableAdStackPushes`
// (forward_state_spill stage) to drop pushes whose values are recomputable, and by `BackupSSA::generic_visit`
// (post_adjoint_cleanup stage) to clone such chains in place of cross-block SSA reads.
// ----------------------------------------------------------------------------

// Returns true iff `stmt`'s transitive operand DAG terminates at recomputable leaves via side-effect-free interior ops
// only. Used by `EliminateRecomputableAdStackPushes` and `BackupSSA::generic_visit` to decide whether a forward SSA
// value can be reconstructed in the reverse-pass scope from already-stack-backed allocas + kernel-args + constants +
// loop indices, instead of being spilled to a per-iteration adstack or to `BackupSSA::load`'s last-iteration plain
// alloca.
//
// Recomputable leaves: AdStackLoadTopStmt (re-readable via cloned load), AdStackAllocaStmt (the stack itself, shared
// not cloned), ArgLoadStmt (kernel-arg, immutable within the launch), ConstStmt, LoopIndexStmt (clonable to read the
// reverse-direction loop's index, which matches the forward iteration the reverse is currently processing).
// Side-effect-free interior ops: UnaryOp, BinaryOp, TernaryOp, MatrixPtr, GlobalPtr, ExternalPtr.
//
// `GlobalLoadStmt` is admitted as a recomputable interior node only when its source SNode is not mutated anywhere in
// the surrounding IB (per `mutated_snodes`); a re-clone at the reverse cursor of a load whose SNode is also written
// observes post-write state instead of the iter-k value the forward chain consumed. Loads whose source is not a
// `GlobalPtrStmt` (e.g. `ExternalPtrStmt`, `GlobalTemporaryStmt`) are rejected outright since their write set is not
// collected here. `LocalLoadStmt` aliases mutable allocas; the reverse pass reads its forward value through the
// dedicated spill path.
//
// Caller passes a `cache` to share memoization across multiple queries on the same DAG (diamond shapes) and the
// `mutated_snodes` set produced by `collect_mutated_snodes(ib)`.
class RecomputableChainAnalyzer {
 public:
  // AD-recompute knife (QD_ELIM_REMAT_EXT=1): optional admissions that extend rematerialization coverage beyond the
  // production-default chain grammar. Both flags default to false - zero behavior change unless the env gate is on.
  //
  // §一百四十九 vector-load adjoint fix: two further admissions (extern_load, temp_remat) extend the grammar with the
  // shapes the tensor-native (stackless) reverse pass needs for CORRECTNESS - BackupSSA constructs its config with
  // these forced on (env QD_AD_REMAT_FIX=0 restores the pre-fix spill-only fallback). The eliminate pass keeps them
  // off (its admissions are a perf knife; the spills it avoids are sound there).
  struct ExtConfig {
    // Admit pure data-shape ops as interior nodes: MatrixInitStmt (tensor constants / splats), GetElementStmt,
    // LinearizeStmt, IntegerOffsetStmt, RangeAssumptionStmt. All are side-effect-free value ops whose adjoint-free
    // forward semantics survive a verbatim clone (RecomputableChainCloner's generic path already clones them
    // correctly); the production interior set simply predates them.
    bool pure_ops;
    bool loop_index;
    // Admit `GlobalLoadStmt(ExternalPtrStmt)` leaves whose ndarray base (ArgLoadStmt) is never written in the
    // surrounding IB: re-executing the load in the reverse scope re-reads the same immutable input at the same
    // per-iteration address (indices ride the loop-index leaf rules). Without this, every vec3/vec6 global load
    // feeding an adjoint formula fell to BackupSSA's single-alloca spill - the last-iteration-value defect.
    bool extern_load;
    // Admit `LocalLoadStmt` reads of per-iteration local temps (direct alloca or MatrixPtr(origin == alloca)) by
    // forwarding to the nearest same-block defining store (`temp_alloca_store_source`) and recursing on its value
    // chain; the reverse-side clone recomputes the temp from its own operands at the twin loop's cursor.
    bool temp_remat;

    ExtConfig(bool pure_ops_in = false, bool loop_index_in = false)
        : pure_ops(pure_ops_in), loop_index(loop_index_in), extern_load(false), temp_remat(false) {
    }

    static const ExtConfig &from_env() {
      static const ExtConfig config = [] {
        const char *env = std::getenv("QD_ELIM_REMAT_EXT");
        return ExtConfig(env != nullptr && std::string(env) == "1", env != nullptr && std::string(env) == "1");
      }();
      return config;
    }
    bool any() const {
      return pure_ops || loop_index || extern_load || temp_remat;
    }
  };

  // Set of SNodes written somewhere in the IB. `GlobalStoreStmt`, `AtomicOpStmt`, and `SNodeOpStmt` destinations are
  // tracked; `MatrixPtrStmt` is chased one level to its origin so post-`lower_matrix_ptr` shapes are captured.
  static std::unordered_set<SNode *> collect_mutated_snodes(Block *ib) {
    std::unordered_set<SNode *> result;
    auto add_dest = [&](Stmt *dest) {
      if (dest == nullptr)
        return;
      if (auto *mp = dest->cast<MatrixPtrStmt>())
        dest = mp->origin;
      if (dest == nullptr)
        return;
      if (auto *gp = dest->cast<GlobalPtrStmt>()) {
        if (gp->snode != nullptr)
          result.insert(gp->snode);
      } else if (auto *mgp = dest->cast<MatrixOfGlobalPtrStmt>()) {
        for (auto *s : mgp->snodes)
          if (s != nullptr)
            result.insert(s);
      }
    };
    auto stmts = irpass::analysis::gather_statements(ib, [](Stmt *) { return true; });
    for (auto *s : stmts) {
      if (auto *gs = s->cast<GlobalStoreStmt>()) {
        add_dest(gs->dest);
      } else if (auto *ao = s->cast<AtomicOpStmt>()) {
        add_dest(ao->dest);
      } else if (auto *so = s->cast<SNodeOpStmt>()) {
        if (so->snode != nullptr)
          result.insert(so->snode);
      }
    }
    return result;
  }

  // Set of external (ndarray) bases written somewhere in the IB, keyed by the `ArgLoadStmt` base pointer of the
  // writing `ExternalPtrStmt` (chased one level through MatrixPtr). Complements `collect_mutated_snodes` for the
  // extern_load leaf admission: a re-clone of a load whose ndarray the IB also writes would observe post-write state
  // instead of the iter-k value the forward chain consumed. PRIMAL-view writes only: the adjoint-side stores/atomics
  // target the grad view of the SAME base ArgLoadStmt (`ExternalPtrStmt::is_grad` distinguishes them - the grad ptr
  // reuses the primal's base argument), and writing `x.grad` never mutates the primal memory a re-clone re-reads.
  static std::unordered_set<Stmt *> collect_mutated_extern_bases(Block *ib) {
    std::unordered_set<Stmt *> result;
    auto add_dest = [&](Stmt *dest) {
      if (dest == nullptr)
        return;
      if (auto *mp = dest->cast<MatrixPtrStmt>())
        dest = mp->origin;
      if (dest == nullptr)
        return;
      if (auto *ep = dest->cast<ExternalPtrStmt>()) {
        if (ep->base_ptr != nullptr && !ep->is_grad)
          result.insert(ep->base_ptr);
      }
    };
    auto stmts = irpass::analysis::gather_statements(ib, [](Stmt *) { return true; });
    for (auto *s : stmts) {
      if (auto *gs = s->cast<GlobalStoreStmt>()) {
        add_dest(gs->dest);
      } else if (auto *ao = s->cast<AtomicOpStmt>()) {
        add_dest(ao->dest);
      }
    }
    return result;
  }

  // Census hook (AD-recompute knife diagnostics): when non-null, receives the deepest stmt whose kind blocked the
  // recomputability verdict. Only written on self-failure paths (never on the operand-recursion path), so the reported
  // stmt is the leaf-level blocker, not its wrapper. Diagnostic only - never affects the verdict.
  static bool is_recomputable(Stmt *stmt,
                              std::unordered_map<Stmt *, bool> &cache,
                              const std::unordered_set<SNode *> &mutated_snodes,
                              Stmt **fail_reason = nullptr,
                              const ExtConfig &ext = ExtConfig{},
                              const std::unordered_set<Stmt *> &mutated_extern_bases = {}) {
    auto it = cache.find(stmt);
    if (it != cache.end())
      return it->second;
    // Tentatively false to break cycles in pathological IR (real SSA DAGs are acyclic, but the cache also serves as a
    // visited set during recursion).
    cache[stmt] = false;
    bool result = check(stmt, cache, mutated_snodes, fail_reason, ext, mutated_extern_bases);
    cache[stmt] = result;
    return result;
  }

 private:
  static bool is_ext_interior(Stmt *stmt, const ExtConfig &ext) {
    if (ext.pure_ops) {
      if (stmt->is<MatrixInitStmt>() || stmt->is<GetElementStmt>() || stmt->is<LinearizeStmt>() ||
          stmt->is<IntegerOffsetStmt>() || stmt->is<RangeAssumptionStmt>())
        return true;
    }
    return false;
  }

  static bool check(Stmt *stmt,
                    std::unordered_map<Stmt *, bool> &cache,
                    const std::unordered_set<SNode *> &mutated_snodes,
                    Stmt **fail_reason,
                    const ExtConfig &ext,
                    const std::unordered_set<Stmt *> &mutated_extern_bases = {}) {
    // Recomputable leaves: ConstStmt, ArgLoadStmt, AdStackLoadTopStmt, AdStackAllocaStmt. LoopIndexStmt is
    // intentionally excluded - cloning a LoopIndexStmt copies the reference to the forward RangeForStmt, but the cloned
    // consumer lives inside the reverse RangeForStmt (a separate stmt with its own loop index), so the cloned read
    // points at undefined state and silently double-accumulates gradients.
    //
    // AdStackLoadTopStmt as a leaf is correct under the dominance + control-flow-consumer + self-load guards in
    // `EliminateRecomputableAdStackPushes::run_one_pass`. The reasoning:
    //
    //   - In FORWARD: the eliminated stack S's body push dominates each `AdStackLoadTopStmt(S)` (the
    //     dominance guard), and the chain leaves' pushes dominate the chain's evaluation point. Each
    //     stack referenced by a chain leaf has a stable "top" value within one forward iteration body
    //     (no pops in forward), so substituting load_top(S) with the chain re-evaluates to the same
    //     value (no iteration shift).
    //
    //   - In REVERSE: `MakeAdjoint` visits forward stmts in reverse order, emitting reverse code at a
    //     cursor that advances one position per visit. For a forward stmt F at position P_F, the
    //     emitted reverse code lands at cursor position roughly inversely correlated with P_F. The
    //     dominance guard ensures every chain-leaf stack T has its body push at a position P_T with
    //     P_T < P (where P is load_top(S)'s forward position). Therefore T's pop in reverse (emitted
    //     when MakeAdjoint visits T's body push) lands AFTER the chain consumer's reverse emission
    //     (the consumer's forward position is P > P_T). At the consumer's reverse cursor, T has not
    //     been popped yet, so load_top(T) returns T's iter-k-push value - matching what the original
    //     load_top(S) returned in forward iter k.
    //
    // The control-flow-consumer guard in `run_one_pass` covers a separate issue: stacks whose load_tops are direct
    // operands of IfStmt cond / RangeFor begin/end. `MakeAdjoint::visit(IfStmt)` runs a dedicated snap-stack fixup that
    // ONLY triggers when the cond is a bare `AdStackLoadTopStmt` (line 2168-2202). Eliminating the cond stack converts
    // the cond into a compound stmt, the snap-stack does not trigger, and the reverse cond falls back to BackupSSA's
    // load(op) which is single-slot last-iter only - silent gradient corruption on multi-iter loops.
    if (stmt->is<AdStackLoadTopStmt>() || stmt->is<AdStackAllocaStmt>() || stmt->is<ArgLoadStmt>() ||
        stmt->is<ConstStmt>()) {
      return true;
    }
    // QD_ELIM_REMAT_EXT loop_index: LoopIndexStmt is admitted as a leaf (its `loop` field is a scope reference, not a
    // value operand to recurse into). Correctness of the reverse-side clone is enforced at clone time by the
    // reverse-twin search in `RecomputableChainCloner::clone_at` and at elimination time by the load_top-enclosure
    // guard in `EliminateRecomputableAdStackPushes`; both fall back to the production behavior on failure.
    if (ext.loop_index && stmt->is<LoopIndexStmt>()) {
      return true;
    }
    // A `GlobalLoadStmt` chain leaf is recomputable only when its `GlobalPtrStmt` source resolves to an SNode the IB
    // never writes; a reverse-side re-clone of a write-aliased SNode read returns post-write state. Non-`GlobalPtrStmt`
    // sources (e.g. `GlobalTemporaryStmt`) are rejected because their write set is not collected - EXCEPT ndarray
    // (`ExternalPtrStmt`) sources under ext.extern_load, whose write set `collect_mutated_extern_bases` tracks by
    // base pointer: an immutable ndarray input re-reads the same per-iteration value at the clone site (the §一百四十九
    // vector-load adjoint fix's tn-channel value path - without it every vec3/vec6 global load fell to the
    // last-iteration spill).
    if (auto *gl = stmt->cast<GlobalLoadStmt>()) {
      auto *src = gl->src;
      if (src != nullptr && src->is<MatrixPtrStmt>())
        src = src->as<MatrixPtrStmt>()->origin;
      auto *gp = src ? src->cast<GlobalPtrStmt>() : nullptr;
      if (gp != nullptr) {
        if (gp->snode == nullptr || mutated_snodes.count(gp->snode)) {
          if (fail_reason != nullptr)
            *fail_reason = stmt;
          return false;
        }
      } else if (auto *ep = src ? src->cast<ExternalPtrStmt>() : nullptr) {
        if (!ext.extern_load || ep->base_ptr == nullptr || mutated_extern_bases.count(ep->base_ptr)) {
          if (fail_reason != nullptr)
            *fail_reason = stmt;
          return false;
        }
      } else {
        if (fail_reason != nullptr)
          *fail_reason = stmt;
        return false;
      }
    }
    // A `LocalLoadStmt` aliases a mutable alloca. Under ext.temp_remat, a read of a per-iteration local temp (direct
    // alloca read or component read through MatrixPtr) is rematerializable by forwarding to the nearest same-block
    // defining store and recursing on its value chain - the reverse clone re-derives the temp from its own operands at
    // the twin loop's cursor (§一百四十九 vector-load adjoint fix's tn-channel value path). Anything else (loop-carried
    // read-first allocas, cross-block stores, conditional stores) keeps the production spill behavior.
    if (auto *ll = stmt->cast<LocalLoadStmt>()) {
      if (!ext.temp_remat) {
        if (fail_reason != nullptr)
          *fail_reason = stmt;
        return false;
      }
      Stmt *store_val = temp_alloca_store_source(ll);
      if (store_val == nullptr) {
        if (fail_reason != nullptr)
          *fail_reason = stmt;
        return false;
      }
      return is_recomputable(store_val, cache, mutated_snodes, fail_reason, ext, mutated_extern_bases);
    }
    bool is_interior = stmt->is<UnaryOpStmt>() || stmt->is<BinaryOpStmt>() || stmt->is<TernaryOpStmt>() ||
                       stmt->is<MatrixPtrStmt>() || stmt->is<GlobalPtrStmt>() || stmt->is<ExternalPtrStmt>() ||
                       stmt->is<GlobalLoadStmt>() || is_ext_interior(stmt, ext);
    if (!is_interior) {
      if (fail_reason != nullptr)
        *fail_reason = stmt;
      return false;
    }
    auto operands = stmt->get_operands();
    for (auto *op : operands) {
      if (op == nullptr)
        continue;
      if (!is_recomputable(op, cache, mutated_snodes, fail_reason, ext, mutated_extern_bases))
        return false;
    }
    return true;
  }
};

// Clones the SSA chain rooted at `src` into the IR, inserting cloned stmts before `insert_point`. Returns the cloned
// root. Per-stmt cache shared across one resolution materializes each SSA value at most once: diamond DAGs see two
// consumers but get one shared clone. `AdStackAllocaStmt` is treated as a leaf and shared (not cloned) - the stack
// itself is a unique storage handle that must not be duplicated.
//
// Pop-ordering safety: cloned `AdStackLoadTopStmt`s read the live top at the cloned position. `MakeAdjoint` emits
// `AdStackPopStmt` for each surviving `AdStackPushStmt`, and the existing reverse-pass scheme places the pop AFTER all
// uses of that stack within the reverse iteration (uses include both the original `AdStackLoadTopStmt`s emitted by
// `ReplaceLocalVarWithStacks` and the consumers' clones). For loop-carried allocas the pop fires early to expose the
// iteration's INPUT primal as the new top, which is exactly the value the recomputed chain needs - the existing
// per-consumer clone path at `BackupSSA::generic_visit` line ~2697 relies on this same property and has been correct in
// production.
class RecomputableChainCloner {
 public:
  // Twin-lineage test shared by every reverse-twin lookup: a reversed RangeForStmt R is the twin of forward loop F
  // when R carries F in `reverse_twin_source` (set at MakeAdjoint clone time - robust to later bounds rewrites) or,
  // for twins predating the tag (offload-level in-place flips), when R shares F's begin/end operand pointers
  // verbatim. See RangeForStmt::reverse_twin_source for the rewrite hazard the tag closes.
  static bool is_reverse_twin_of(const RangeForStmt *candidate, const RangeForStmt *forward_for) {
    if (candidate == nullptr || forward_for == nullptr || !candidate->reversed)
      return false;
    // Tag lineage consult, now UNCONDITIONAL (§一百六十一 s2_nest 残红定因): BackupSSA re-materializes the
    // reversed twin's begin/end into fresh dominating stack-load-tops whenever the forward bounds are stack-backed
    // (bounds derived from global loads inside a nested epoch - the apply_ft/dof-subtree shape at loop depth 3).
    // The fresh stmts break the begin/end POINTER-identity test below, `reverse_twin_loop_index` then returns
    // nullptr and the consumer falls back to the production spill path - the per-body scatter index becomes a
    // forward-replay slot read (last forward iteration's value) and every g_ft/g_xi contribution lands on one
    // stale row. §一百五十六 gated this consult to the tn stack-prep population (M2 scalar bit-for-bit
    // criterion); that gate left the scalar channel carrying exactly this false negative. The tag is set
    // unconditionally at MakeAdjoint clone time, so consulting it on every kernel is an OR-extension: any twin
    // pair the pointer test resolves is resolved identically, only pointer-fail/tag-hit pairs change (currently
    // broken gradients -> correct). Pointer identity stays as the fallback for twins predating the tag
    // (offload-level in-place flips).
    if (candidate->reverse_twin_source == forward_for)
      return true;
    return candidate->begin == forward_for->begin && candidate->end == forward_for->end;
  }
  // Remap a forward `LoopIndexStmt(F)` to the reverse twin of F in scope at `insert_point`: the enclosing reversed
  // RangeForStmt R whose begin/end operands are pointer-identical to F's (make_adjoint clones the forward loop
  // wholesale, so the clone shares those operand stmts; the offload-level reversed loop is its own twin since it
  // iterates the same domain in reverse order). When no twin encloses the insert point but F itself does (the
  // consumer sits inside F's own body - the forward loop stays live in the reverse kernel and its index holds the
  // CURRENT iteration for the consumer), the forward stmt is returned directly. Returns nullptr only when neither
  // applies - the consumer is outside F's scope and the chain must not be cloned.
  static Stmt *reverse_twin_loop_index(Stmt *forward_loop_index, Stmt *insert_point) {
    auto *li = forward_loop_index->cast<LoopIndexStmt>();
    if (li == nullptr || li->index != 0)
      return nullptr;
    auto *forward_for = li->loop ? li->loop->cast<RangeForStmt>() : nullptr;
    if (forward_for == nullptr)
      return nullptr;
    for (Block *b = insert_point->parent; b != nullptr; b = b->parent_block()) {
      Stmt *container = b->parent_stmt();
      auto *rf = container ? container->cast<RangeForStmt>() : nullptr;
      if (rf == nullptr || !rf->reversed)
        continue;
      if (is_reverse_twin_of(rf, forward_for))
        return container;
    }
    // No reversed twin in scope: if the forward loop itself encloses the insert point, its index stmt dominates the
    // consumer and reads the executing iteration - the value the forward chain consumed at this point.
    for (Block *b = insert_point->parent; b != nullptr; b = b->parent_block()) {
      if (b->parent_stmt() == forward_for)
        return li;
    }
    return nullptr;
  }

  static Stmt *clone_at(Stmt *src, Stmt *insert_point, std::unordered_map<Stmt *, Stmt *> &cache) {
    auto it = cache.find(src);
    if (it != cache.end())
      return it->second;
    Stmt *cloned = nullptr;
    if (src->is<AdStackAllocaStmt>()) {
      // The alloca is shared, not cloned: every load reads the same physical stack.
      cloned = src;
    } else if (src->is<AdStackLoadTopStmt>() || src->is<ArgLoadStmt>() || src->is<ConstStmt>()) {
      auto cloned_unique = src->clone();
      cloned = insert_point->insert_before_me(std::move(cloned_unique));
      // For AdStackLoadTopStmt clones, the cloned stmt's `stack` operand still points at the original AdStackAllocaStmt
      // - that's the desired sharing.
    } else if (src->is<LoopIndexStmt>()) {
      // QD_ELIM_REMAT_EXT loop_index leaf: remap to the enclosing reverse twin of the forward loop. nullptr (twin out
      // of scope) aborts the chain clone; callers fall back to the production spill path. When the forward loop itself
      // encloses the insert point (no twin needed), the forward stmt is returned as-is.
      Stmt *remapped = reverse_twin_loop_index(src, insert_point);
      if (remapped == nullptr) {
        cache[src] = nullptr;
        return nullptr;
      }
      if (remapped == src) {
        cache[src] = src;
        return src;
      }
      auto cloned_unique = Stmt::make<LoopIndexStmt>(remapped, src->as<LoopIndexStmt>()->index);
      cloned_unique->ret_type = src->ret_type;
      cloned = insert_point->insert_before_me(std::move(cloned_unique));
    } else if (auto *ll = src->cast<LocalLoadStmt>()) {
      // §一百四十九 vector-load adjoint fix: rematerialize a per-iteration local temp read by cloning its defining
      // store's value chain at the insert point and re-subscripting through a fresh alloca - the same shape the
      // AdStackLoadTop materialization path below emits. The chain clone re-derives the temp per reverse iteration
      // (loop-index leaves ride the twin remap above); nullptr aborts and callers fall back to the production spill.
      Stmt *store_val = temp_alloca_store_source(ll);
      if (store_val == nullptr) {
        cache[src] = nullptr;
        return nullptr;
      }
      Stmt *cloned_val = clone_at(store_val, insert_point, cache);
      if (cloned_val == nullptr) {
        cache[src] = nullptr;
        return nullptr;
      }
      auto tensor_type = cloned_val->ret_type.ptr_removed();
      auto fresh_alloca = Stmt::make<AllocaStmt>(tensor_type);
      auto *fresh_alloca_ptr = fresh_alloca.get();
      fresh_alloca->ret_type = tensor_type;
      fresh_alloca->ret_type.set_is_pointer(true);
      insert_point->insert_before_me(std::move(fresh_alloca));
      insert_point->insert_before_me(Stmt::make<LocalStoreStmt>(fresh_alloca_ptr, cloned_val));
      if (auto *mp = ll->src->cast<MatrixPtrStmt>()) {
        auto cloned_offset = clone_at(mp->offset, insert_point, cache);
        if (cloned_offset == nullptr) {
          cache[src] = nullptr;
          return nullptr;
        }
        auto new_mp = Stmt::make<MatrixPtrStmt>(fresh_alloca_ptr, cloned_offset);
        new_mp->ret_type = ll->ret_type;
        auto *new_mp_ptr = new_mp.get();
        insert_point->insert_before_me(std::move(new_mp));
        auto new_load = Stmt::make<LocalLoadStmt>(new_mp_ptr);
        new_load->ret_type = ll->ret_type;
        cloned = insert_point->insert_before_me(std::move(new_load));
      } else {
        auto new_load = Stmt::make<LocalLoadStmt>(fresh_alloca_ptr);
        new_load->ret_type = ll->ret_type;
        cloned = insert_point->insert_before_me(std::move(new_load));
      }
    } else {
      // Compound op: clone first, then walk operands and rewire each to a recursive clone.
      auto cloned_unique = src->clone();
      cloned = insert_point->insert_before_me(std::move(cloned_unique));
      int n = src->num_operands();
      for (int i = 0; i < n; i++) {
        auto *op = src->operand(i);
        if (op != nullptr) {
          Stmt *new_op = clone_at(op, cloned, cache);
          if (new_op == nullptr) {
            // Twin out of scope somewhere down the DAG: abort the chain. The partially-inserted orphan clones have no
            // users and are removed by the post-adjoint simplify; the caller falls back to the production spill.
            cache[src] = nullptr;
            return nullptr;
          }
          cloned->set_operand(i, new_op);
        }
      }
    }
    cache[src] = cloned;
    return cloned;
  }
};

// ----------------------------------------------------------------------------
// ADTransform: shared base for reverse-mode (MakeAdjoint) and forward-mode (MakeDual) IR builders. Methods are inline
// so derived classes in separate translation units can use them without ODR concerns.
// ----------------------------------------------------------------------------
class ADTransform : public IRVisitor {
 protected:
  Stmt *constant(float32 x, DataType dtype = PrimitiveType::unknown) {
    dtype.set_is_pointer(false);
    if (!dtype->is<TensorType>())
      return insert<ConstStmt>(TypedConstant(x));

    auto tensor_type = dtype->as<TensorType>();
    auto num_elements = tensor_type->get_num_elements();
    std::vector<Stmt *> values;
    for (int i = 0; i < num_elements; i++) {
      values.push_back(insert<ConstStmt>(TypedConstant(x)));
    }
    auto matrix_init_stmt = insert<MatrixInitStmt>(values);
    matrix_init_stmt->ret_type = tensor_type;
    return matrix_init_stmt;
  }

  // utils
  Stmt *sgn(Stmt *inp) {
    return insert<UnaryOpStmt>(UnaryOpType::sgn, load(inp));
  }

  // utils
  Stmt *negate(Stmt *inp) {
    return insert<UnaryOpStmt>(UnaryOpType::neg, load(inp));
  }

  Stmt *sqrt(Stmt *inp) {
    return insert<UnaryOpStmt>(UnaryOpType::sqrt, load(inp));
  }

  Stmt *rsqrt(Stmt *inp) {
    return insert<UnaryOpStmt>(UnaryOpType::rsqrt, load(inp));
  }

  Stmt *mul(Stmt *op1, Stmt *op2) {
    return insert<BinaryOpStmt>(BinaryOpType::mul, load(op1), load(op2));
  }

  Stmt *sqr(Stmt *op1) {
    return mul(op1, op1);
  }

  Stmt *add(Stmt *op1, Stmt *op2) {
    return insert<BinaryOpStmt>(BinaryOpType::add, load(op1), load(op2));
  }

  Stmt *cmp_lt(Stmt *op1, Stmt *op2) {
    return insert<BinaryOpStmt>(BinaryOpType::cmp_lt, load(op1), load(op2));
  }

  Stmt *sub(Stmt *op1, Stmt *op2) {
    return insert<BinaryOpStmt>(BinaryOpType::sub, load(op1), load(op2));
  }

  Stmt *div(Stmt *op1, Stmt *op2) {
    return insert<BinaryOpStmt>(BinaryOpType::div, load(op1), load(op2));
  }

  Stmt *sel(Stmt *op1, Stmt *op2, Stmt *op3) {
    return insert<TernaryOpStmt>(TernaryOpType::select, load(op1), load(op2), load(op3));
  }

  Stmt *cos(Stmt *op1) {
    return insert<UnaryOpStmt>(UnaryOpType::cos, load(op1));
  }

  Stmt *sin(Stmt *op1) {
    return insert<UnaryOpStmt>(UnaryOpType::sin, load(op1));
  }

  Stmt *log(Stmt *op1) {
    return insert<UnaryOpStmt>(UnaryOpType::log, load(op1));
  }

  Stmt *tan(Stmt *op1) {
    return insert<UnaryOpStmt>(UnaryOpType::tan, load(op1));
  }

  Stmt *tanh(Stmt *op1) {
    return insert<UnaryOpStmt>(UnaryOpType::tanh, load(op1));
  }

  Stmt *exp(Stmt *op1) {
    return insert<UnaryOpStmt>(UnaryOpType::exp, load(op1));
  }

  Stmt *pow(Stmt *op1, Stmt *op2) {
    return insert<BinaryOpStmt>(BinaryOpType::pow, load(op1), load(op2));
  }

 public:
  virtual Stmt *insert_grad_stmt(std::unique_ptr<Stmt> &&stmt) = 0;

  template <typename T, typename... Args>
  Stmt *insert(Args &&...args) {
    return insert_grad_stmt(Stmt::make<T>(args...));
  }

  template <typename T>
  Stmt *insert_const_for_grad(const DataType &dtype, Stmt *stmt, const T &val) {
    auto zero = insert<ConstStmt>(TypedConstant(dtype.ptr_removed().get_element_type(), val));
    if (dtype.ptr_removed()->is<TensorType>()) {
      auto t_dtype = dtype.ptr_removed()->as<TensorType>();
      std::vector<Stmt *> values(t_dtype->get_num_elements(), zero);
      zero = insert<MatrixInitStmt>(values);
      zero->ret_type = dtype.ptr_removed();
    }
    return zero;
  }

  void visit(AllocaStmt *alloca) override {
    // do nothing.
  }

  void visit(AdStackAllocaStmt *alloca) override {
    // do nothing.
  }

  void visit(ArgLoadStmt *stmt) override {
    // do nothing.
  }

  void visit(GetElementStmt *stmt) override {
    // do nothing
  }

  void visit(LoopIndexStmt *stmt) override {
    // do nothing.
  }

  void visit(MatrixPtrStmt *stmt) override {
    // do nothing.
  }

  void visit(PrintStmt *print_stmt) override {
    // do nothing
  }

  void visit(ConstStmt *const_stmt) override {
    // do nothing
  }

  void visit(ReturnStmt *stmt) override {
    // do nothing
  }

  void visit(WhileControlStmt *stmt) override {
    QD_NOT_IMPLEMENTED
  }

  void visit(ContinueStmt *stmt) override {
    QD_NOT_IMPLEMENTED;
  }

  void visit(WhileStmt *stmt) override {
    QD_NOT_IMPLEMENTED
  }

  void visit(GlobalPtrStmt *stmt) override {
    // do nothing
  }

  void visit(ExternalPtrStmt *stmt) override {
    // do nothing
  }

  void visit(ExternalTensorShapeAlongAxisStmt *stmt) override {
    // do nothing
  }

  void visit(DecorationStmt *stmt) override {
    // do nothing
  }

  // Virtual so MakeAdjoint (adjoint-SSA mode) can forward reads of adjoint
  // slots to their pending SSA value instead of stale memory - every formula
  // helper (mul/div/sel/negate/...) routes its operand reads through here.
  virtual Stmt *load(Stmt *alloc) {
    QD_ASSERT(alloc != nullptr);
    if (alloc->is<AllocaStmt>() || alloc->is<MatrixPtrStmt>()) {
      return insert<LocalLoadStmt>(alloc);
    } else {
      // non alloca
      return alloc;
    }
  }

  bool gradients_stopped(GlobalLoadStmt *stmt, SNode *snode) {
    for (auto block = stmt->parent; block; block = block->parent_block()) {
      for (auto s : block->stop_gradients) {
        if (s == snode) {
          return true;
        }
      }
    }
    return false;
  }

  void visit(AssertStmt *stmt) override {
    // do nothing
  }

  void visit(RangeAssumptionStmt *stmt) override {
    // do nothing
  }

  void visit(LinearizeStmt *stmt) override {
    // do nothing
  }

  void visit(IntegerOffsetStmt *stmt) override {
    // do nothing
  }

  void visit(RandStmt *stmt) override {
    QD_ERROR("RandStmt not supported in AutoDiff for now.");
  }
};

}  // namespace quadrants::lang
