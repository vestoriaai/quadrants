#include "quadrants/transforms/auto_diff/auto_diff_common.h"
#include "quadrants/transforms/auto_diff/forward_state_spill.h"
#include "quadrants/common/logging.h"

#include <cstdlib>
#include <map>
#include <string>
#include <typeinfo>

namespace quadrants::lang {

namespace {

// AD-recompute knife diagnostics (QD_ELIM_CENSUS=1, default off): per-IB census of why each AdStackAllocaStmt is or is
// not eliminated by the rematerialization pass. Purely observational - no behavior change when the env gate is off.
struct ElimCensus {
  bool enabled = false;
  int entry_stacks = 0;
  int eliminated = 0;
  std::map<std::string, int> survivor_verdicts;  // verdict -> stacks (final fixed-point pass)
  std::map<std::string, int> survivor_dtypes;    // "verdict | dtype" -> stacks
  std::map<std::string, int> chain_blockers;     // blocker stmt kind -> count (final pass)
  std::map<std::string, int> eliminated_dtypes;  // dtype -> stacks

  static std::string stmt_kind(Stmt *s) {
    if (s == nullptr)
      return "null";
    return cpp_demangle(typeid(*s).name());
  }

  static std::string stack_dtype(AdStackAllocaStmt *stack) {
    return stack->ret_type.ptr_removed().to_string();
  }

  void record_survivor(const std::string &verdict, AdStackAllocaStmt *stack) {
    survivor_verdicts[verdict] += 1;
    survivor_dtypes[verdict + " | " + stack_dtype(stack)] += 1;
  }
};

// Distinguish the two GlobalLoadStmt rejection modes in the census (mutated-SNode read vs non-GlobalPtr source).
std::string census_globalload_variant(Stmt *blocker, const std::unordered_set<SNode *> &mutated_snodes) {
  auto *gl = blocker ? blocker->cast<GlobalLoadStmt>() : nullptr;
  if (gl == nullptr)
    return ElimCensus::stmt_kind(blocker);
  auto *src = gl->src;
  auto *gp = src ? src->cast<GlobalPtrStmt>() : nullptr;
  if (gp == nullptr || gp->snode == nullptr)
    return "GlobalLoadStmt(non-globalptr-src)";
  if (mutated_snodes.count(gp->snode))
    return "GlobalLoadStmt(mutated-snode)";
  return "GlobalLoadStmt(other)";
}

// Eliminate AdStackAllocaStmts whose pushed value is recomputable from already-stack-backed allocas, kernel args,
// constants, and loop indices. Runs between `ReplaceLocalVarWithStacks` and `MakeAdjoint`, so the reverse pass is
// generated against the cleaned IR (no spurious AdStackPushStmt / AdStackLoadTopStmt scaffolding for values the reverse
// can reconstruct on the fly via cloned forward DAGs).
//
// Eligibility per AdStackAllocaStmt S in an independent block:
//   1. S is written by exactly one AdStackPushStmt (single-push pattern). Multi-push allocas hold loop-carried
//      state where each iteration's push depends on the previous - the reverse pass cannot reconstruct
//      iteration k's value from iteration (k-1)'s value, so the stack is genuinely needed.
//   2. The pushed value's transitive operand DAG is recomputable per RecomputableChainAnalyzer (leaves at
//      AdStackLoadTop / AdStackAlloca / ArgLoad / Const / LoopIndex; interior side-effect-free ops only).
//   3. S has no AdStackLoadTopStmt with `return_ptr=true` consumers (those return a pointer aliasing the slot
//      and a subsequent store would not be modeled by an SSA replacement).
//
// Action on eligibility: replace every `AdStackLoadTopStmt(S)` with the original pushed SSA value (the
// `AdStackPushStmt::v`), then erase the push and the alloca. The pushed SSA value's chain stays in the forward IR;
// downstream consumers in the forward pass now reference it directly as SSA, and `MakeAdjoint` plus `BackupSSA`
// reconstruct the chain on demand in the reverse pass via the same DAG-clone path that `BackupSSA::generic_visit`
// exercises for cross-block SSA references.
//
// Iterates to fixed point: eliminating one stack can newly expose another stack's chain as recomputable (S2's pushed
// value chained through `AdStackLoadTopStmt(S1)`; once S1 is gone, the chain may collapse into pure SSA chained through
// S1's pushed-value chain instead). Each pass eliminates at least one stack or terminates.
//
// Cost model: this pass trades forward-pass adstack pushes (memory write + top-pointer bump per push) for extra
// arithmetic in the reverse pass (the cloned DAG re-executes the forward chain). For pure-arithmetic chains rooted at a
// single loop-carried alloca - the dominant shape in nonlinear-recurrence kernels - the win is typically 5-10x: each
// push is a memory op crossing the L1 boundary on every iteration, while the recomputed arithmetic stays in registers
// and reuses warmed-up sin/cos/exp pipeline state.
class EliminateRecomputableAdStackPushes {
 public:
  static void run(Block *ib) {
    ElimCensus census;
    {
      const char *census_env = std::getenv("QD_ELIM_CENSUS");
      census.enabled = census_env != nullptr && std::string(census_env) == "1";
    }
    // Iterate to fixed point. Each pass either eliminates at least one stack or terminates. The hard cap protects
    // against analysis bugs (e.g. an eligibility check that returns true on the same stmt twice in a row); under a
    // correct implementation each pass strictly reduces the AdStackAllocaStmt count, so the actual iteration bound is
    // the number of stacks at entry. 1024 is well above any realistic kernel.
    for (int i = 0; i < 1024; i++) {
      if (!run_one_pass(ib, &census))
        break;
    }
    if (census.enabled) {
      QD_INFO("[ad-elim-census] ib={:p} entry_stacks={} eliminated={}", (void *)ib, census.entry_stacks,
              census.eliminated);
      for (const auto &kv : census.survivor_verdicts)
        QD_INFO("[ad-elim-census]   survivor {} x{}", kv.first, kv.second);
      for (const auto &kv : census.survivor_dtypes)
        QD_INFO("[ad-elim-census]   dtype {} x{}", kv.first, kv.second);
      for (const auto &kv : census.chain_blockers)
        QD_INFO("[ad-elim-census]   chain_blocker {} x{}", kv.first, kv.second);
      for (const auto &kv : census.eliminated_dtypes)
        QD_INFO("[ad-elim-census]   eliminated_dtype {} x{}", kv.first, kv.second);
    }
  }

 private:
  // Identify the prologue init push for `stack`: the AdStackPushStmt that ReplaceLocalVarWithStacks emits in the
  // alloca's parent block, immediately after the alloca and the ConstStmt (plus MatrixInitStmt for tensor allocas) that
  // produces its zero initial value. By construction it is the first AdStackPushStmt for `stack` in document order
  // within `stack->parent`, so a forward scan from the alloca's position locates it deterministically. Detecting the
  // init push by VALUE (literal zero) instead would also match real user-level `x = 0.0` body stores lowered to
  // zero-valued AdStackPushStmts: routing such a store into `init_pushes` lets the pass accept the stack as "single
  // body push", erase the user's zero store, and rewire every load_top to the non-zero body push's SSA chain - silently
  // corrupting forward values and gradients in iterations the user explicitly zeroed.
  static AdStackPushStmt *find_init_push(AdStackAllocaStmt *stack) {
    Block *stack_block = stack->parent;
    if (stack_block == nullptr)
      return nullptr;
    bool past_alloca = false;
    for (auto &owned : stack_block->statements) {
      Stmt *s = owned.get();
      if (s == stack) {
        past_alloca = true;
        continue;
      }
      if (!past_alloca)
        continue;
      if (auto *p = s->cast<AdStackPushStmt>()) {
        if (p->stack == stack)
          return p;
      }
    }
    return nullptr;
  }

  // Returns true if any stack was eliminated this pass.
  static bool run_one_pass(Block *ib, ElimCensus *census = nullptr) {
    // QD_ELIM_REMAT_EXT=1: extended rematerialization grammar (pure-op interior set + LoopIndex leaves). Must match
    // BackupSSA's gate so the reverse-side clone machinery accepts every chain this pass forwards to it.
    const RecomputableChainAnalyzer::ExtConfig ext = RecomputableChainAnalyzer::ExtConfig::from_env();
    // Collect every AdStackAllocaStmt anywhere within the IB. The IB is the root of a contiguous AD scope, so a single
    // walk is sufficient.
    std::vector<AdStackAllocaStmt *> stacks;
    auto collected = irpass::analysis::gather_statements(ib, [&](Stmt *s) { return s->is<AdStackAllocaStmt>(); });
    for (auto *s : collected) {
      stacks.push_back(s->as<AdStackAllocaStmt>());
    }

    if (census != nullptr && census->enabled) {
      if (census->entry_stacks == 0)
        census->entry_stacks = static_cast<int>(stacks.size());
      // Survivor verdicts are only meaningful at the fixed point (the final pass that eliminates nothing); earlier
      // passes would re-classify stacks that a later elimination in the same run removes anyway.
      census->survivor_verdicts.clear();
      census->survivor_dtypes.clear();
      census->chain_blockers.clear();
    }

    // SNodes written in the IB; gates `GlobalLoadStmt` chain leaves in `is_recomputable`. The pass body only erases
    // adstack stmts, so the write-stmt set is invariant across one outer iteration and we can recompute it per pass.
    auto mutated_snodes = RecomputableChainAnalyzer::collect_mutated_snodes(ib);

    bool modified = false;
    std::unordered_map<Stmt *, bool> recomputable_cache;

    for (auto *stack : stacks) {
      // Re-classify users of `stack` on each pass iteration: an elimination on a downstream stack within the same outer
      // fixed-point round may have removed users that would otherwise disqualify `stack`.
      std::vector<AdStackPushStmt *> pushes;
      std::vector<AdStackLoadTopStmt *> load_tops;
      bool disqualified = false;

      auto users = irpass::analysis::gather_statements(ib, [&](Stmt *s) {
        if (auto *p = s->cast<AdStackPushStmt>())
          return p->stack == stack;
        if (auto *lt = s->cast<AdStackLoadTopStmt>())
          return lt->stack == stack;
        if (auto *po = s->cast<AdStackPopStmt>())
          return po->stack == stack;
        if (auto *aa = s->cast<AdStackAccAdjointStmt>())
          return aa->stack == stack;
        if (auto *la = s->cast<AdStackLoadTopAdjStmt>())
          return la->stack == stack;
        return false;
      });
      for (auto *user : users) {
        if (auto *p = user->cast<AdStackPushStmt>()) {
          pushes.push_back(p);
        } else if (auto *lt = user->cast<AdStackLoadTopStmt>()) {
          if (lt->return_ptr) {
            // return_ptr=true returns a pointer into the slot; replacing with an SSA value loses the pointer-identity
            // contract. Keep the stack.
            if (census != nullptr && census->enabled)
              census->record_survivor("dq_return_ptr_consumer", stack);
            disqualified = true;
            break;
          }
          load_tops.push_back(lt);
        } else if (user->is<AdStackPopStmt>() || user->is<AdStackAccAdjointStmt>() ||
                   user->is<AdStackLoadTopAdjStmt>()) {
          // Pre-MakeAdjoint, pop / adj-acc / load-top-adj should not appear yet for this stack. If they do, some
          // upstream pass has already touched it - keep as-is to avoid double-rewrites.
          if (census != nullptr && census->enabled)
            census->record_survivor("dq_pre_adjoint_user", stack);
          disqualified = true;
          break;
        }
      }
      if (disqualified || pushes.empty()) {
        if (!disqualified && census != nullptr && census->enabled)
          census->record_survivor("dq_no_push", stack);
        continue;
      }

      // ReplaceLocalVarWithStacks emits exactly one prologue "init" AdStackPushStmt next to the AdStackAllocaStmt to
      // seed the stack with a zero initial value. Real user-level allocas in a loop body have at most ONE additional
      // "body" push per iteration. Find the prologue push by position (`find_init_push`) and require at most one
      // non-init "body" push for elimination eligibility. Multi-body-push allocas hold loop-carried state (each
      // iteration's push depends on the previous), so the reverse pass cannot reconstruct iteration k from iteration
      // k-1 and the stack must stay.
      AdStackPushStmt *init_push = find_init_push(stack);
      AdStackPushStmt *body_push = nullptr;
      std::vector<AdStackPushStmt *> init_pushes;
      for (auto *p : pushes) {
        if (p == init_push) {
          init_pushes.push_back(p);
        } else {
          if (body_push != nullptr) {
            if (census != nullptr && census->enabled)
              census->record_survivor("dq_multi_body_push", stack);
            disqualified = true;
            break;
          }
          body_push = p;
        }
      }
      if (disqualified || body_push == nullptr) {
        if (!disqualified && census != nullptr && census->enabled)
          census->record_survivor("dq_init_push_only", stack);
        continue;
      }

      Stmt *pushed_val = body_push->v;
      // `chain_blocker` is a pure observer output of the analyzer (deepest self-failure stmt); verdict comes from the
      // same single call.
      Stmt *chain_blocker = nullptr;
      if (!RecomputableChainAnalyzer::is_recomputable(pushed_val, recomputable_cache, mutated_snodes,
                                                      census != nullptr && census->enabled ? &chain_blocker : nullptr,
                                                      ext)) {
        if (census != nullptr && census->enabled) {
          census->record_survivor("chain_not_recomputable", stack);
          census->chain_blockers[census_globalload_variant(chain_blocker, mutated_snodes)] += 1;
        }
        continue;
      }

      // QD_ELIM_REMAT_EXT loop_index guard: every LoopIndexStmt(F) leaf in the chain must be scope-safe at every
      // reverse consumer. The reverse consumers of the eliminated stack's value are generated exactly at the forward
      // load_top sites (rewiring reroutes those sites to the pushed-value chain), so requiring every load_top to sit
      // lexically inside F's body guarantees the reverse twin of F encloses every clone point - the condition
      // `RecomputableChainCloner::reverse_twin_loop_index` needs at BackupSSA clone time.
      if (ext.loop_index) {
        std::vector<Stmt *> chain_loops;
        std::unordered_set<Stmt *> walked_li;
        std::function<void(Stmt *)> collect_loop_index_leaves = [&](Stmt *s) {
          if (walked_li.count(s))
            return;
          walked_li.insert(s);
          if (s->is<LoopIndexStmt>()) {
            if (auto *rf = s->as<LoopIndexStmt>()->loop ? s->as<LoopIndexStmt>()->loop->cast<RangeForStmt>()
                                                        : nullptr) {
              chain_loops.push_back(rf);
            } else {
              chain_loops.push_back(nullptr);  // non-RangeFor loop source: unremappable, force rejection below
            }
            return;
          }
          if (s->is<AdStackLoadTopStmt>() || s->is<AdStackAllocaStmt>() || s->is<ArgLoadStmt>() ||
              s->is<ConstStmt>())
            return;
          for (auto *op : s->get_operands()) {
            if (op != nullptr)
              collect_loop_index_leaves(op);
          }
        };
        collect_loop_index_leaves(pushed_val);
        if (!chain_loops.empty()) {
          bool loop_index_scope_unsafe = false;
          for (auto *rf : chain_loops) {
            if (rf == nullptr) {
              loop_index_scope_unsafe = true;
              break;
            }
          }
          if (!loop_index_scope_unsafe) {
            for (auto *lt : load_tops) {
              // Every chain loop must enclose the load_top (walk up the container chain from the load_top).
              for (auto *rf : chain_loops) {
                bool encloses = false;
                for (Block *b = lt->parent; b != nullptr; b = b->parent_block()) {
                  Stmt *container = b->parent_stmt();
                  if (container == rf) {
                    encloses = true;
                    break;
                  }
                }
                if (!encloses) {
                  loop_index_scope_unsafe = true;
                  break;
                }
              }
              if (loop_index_scope_unsafe)
                break;
            }
          }
          if (loop_index_scope_unsafe) {
            if (census != nullptr && census->enabled)
              census->record_survivor("dq_loop_index_scope", stack);
            continue;
          }
        }
      }
      // Loop-carried self-reference: when the pushed value's transitive operand DAG includes an AdStackLoadTopStmt of
      // the SAME stack we are about to eliminate, the value is `read prev iter from stack -> compute -> push next
      // iter`. Rewriting load_top($S) -> pushed_value_SSA leaves a self-cycle in the SSA graph (`acc_new = acc_new +
      // sin(a)`) which both corrupts the IR and loses the iteration recurrence the stack was carrying. The
      // recomputable-chain analyzer happily accepts such chains because AdStackLoadTopStmt is a recomputable leaf in
      // general; the additional check below specifically disqualifies self-loaded stacks.
      //
      // The classic shape this protects: `acc = 0.0; for j in range(N): acc += sin(...)`. After PromoteSSA2LocalVar
      // + ReplaceLocalVarWithStacks the IR has `$acc = stack_alloc; init push; for j: $tmp = stack_load_top $acc;
      // $new = $tmp + sin(...); push $acc, val=$new`. The chain `$tmp + sin(...)` is recomputable per the leaf rules
      // (LoadTop is a leaf), but rewriting load_top($acc) to ($tmp + sin(...)) makes the SSA graph self-reference
      // $new and the reverse pass loses every iteration's accumulator state.
      //
      // Read-before-write protection: substituting `AdStackLoadTopStmt(S)` with the body push's value SSA chain only
      // preserves semantics when the body push DOMINATES every load_top in the forward IR - that is, every load_top
      // reads what the body push just wrote in the same iteration. The PromoteSSA2LocalVar + ReplaceLocalVarWithStacks
      // pipeline emits exactly this shape for required-def spills: `alloca; push val=def; load_top` in document order,
      // with the push immediately following the def and loads occurring later in the same iteration.
      //
      // Loop-carried recurrences violate the dominance rule. Take the canonical Fibonacci shape `p, q = q, p + q`
      // lowered to IR:
      //
      //     $tmp_p = load_top($p)         # reads PREVIOUS iter's push into $p
      //     $tmp_q = load_top($p) + load_top($q)
      //     push $p, val=$tmp_p           # writes NEXT iter's value into $p
      //     push $q, val=$tmp_q
      //
      // Here load_top($p) reads BEFORE the body push of $p within the same iter, so it observes iter (k-1)'s value, not
      // iter k's. Substituting `load_top($p) -> $tmp_p`'s SSA chain (which reads load_top($q) at iter k) gives iter k's
      // q-value instead of iter (k-1)'s p-value, off by one iteration and producing zero gradients on Fibonacci-style
      // recurrences.
      //
      // The check below asserts that for every load_top in `load_tops`, the body push is its predecessor within the
      // same containing block (or, equivalently, load_top comes AFTER the body push in document order at the body
      // push's block level). Loads that live inside nested control flow (`IfStmt`, `RangeForStmt`) under the body
      // push's block are also fine because the body push dominates them. We approximate dominance with the lexical
      // "push's block contains load_top's ancestor block AND push position < load_top's ancestor's position in that
      // block" check.
      auto block_position = [](Stmt *s) -> int {
        Block *b = s->parent;
        if (b == nullptr)
          return -1;
        for (size_t i = 0; i < b->statements.size(); i++) {
          if (b->statements[i].get() == s)
            return static_cast<int>(i);
        }
        return -1;
      };
      Block *push_block = body_push->parent;
      int push_pos = block_position(body_push);
      bool dominates_all_loads = true;
      for (auto *lt : load_tops) {
        Stmt *cursor = lt;
        Block *cursor_block = cursor->parent;
        while (cursor_block != nullptr && cursor_block != push_block) {
          cursor = cursor_block->parent_stmt();
          if (cursor == nullptr)
            break;
          cursor_block = cursor->parent;
        }
        if (cursor_block != push_block) {
          // load_top is outside the push's block scope: cannot establish dominance.
          dominates_all_loads = false;
          break;
        }
        int cursor_pos = block_position(cursor);
        if (cursor_pos <= push_pos) {
          // load_top precedes the body push (or its enclosing container does): it reads the previous iteration's value,
          // not iter k's. Substitution would shift iterations by one.
          dominates_all_loads = false;
          break;
        }
      }
      if (!dominates_all_loads) {
        if (census != nullptr && census->enabled)
          census->record_survivor("dq_fails_dominance", stack);
        continue;
      }

      // Reverse-position correctness for chain leaves.
      //
      // Each chain leaf `AdStackLoadTopStmt(T)` is re-cloned by `BackupSSA::generic_visit` at the consumer's reverse
      // position; the cloned `load_top(T)` reads `T`'s top at that reverse cursor, which must equal what the original
      // load_top read in forward iter k. `MakeAdjoint` emits `T`'s pop for each forward push at the reverse cursor
      // mirroring that push's forward position, so by consumer-reverse only the pops for `T`-pushes with forward
      // position > P_cons have fired. The reverse top therefore equals `T`'s last forward push at-or-before P_cons,
      // while the forward chain at the load_top's own forward position P_lt reads `T`'s last forward push
      // at-or-before P_lt. They match iff no `T`-push falls strictly between P_lt and P_cons in document order.
      //
      // A single preorder index over the IB lets the check compare positions across nested blocks in one integer
      // compare; pushes inside `IfStmt`, `RangeForStmt`, and `StructForStmt` bodies are reached via the visitor walk
      // and slot in between the container's preorder and the next sibling's preorder.
      std::unordered_map<Stmt *, int> preorder;
      {
        auto all = irpass::analysis::gather_statements(ib, [](Stmt *) { return true; });
        preorder.reserve(all.size());
        for (size_t i = 0; i < all.size(); i++)
          preorder[all[i]] = static_cast<int>(i);
      }
      auto preorder_of = [&](Stmt *s) -> int {
        auto it = preorder.find(s);
        return it == preorder.end() ? -1 : it->second;
      };

      // Collect every `AdStackLoadTopStmt` reachable from `pushed_val`'s recomputable chain. Each one has its own
      // forward position P_lt - the position at which the cloned chain in reverse will read its target stack's top
      // for the corresponding forward iter - so the check is per-load_top, not per-stack.
      std::vector<AdStackLoadTopStmt *> chain_load_tops;
      std::unordered_set<Stmt *> walked_for_leaves;
      std::function<void(Stmt *)> collect_leaves = [&](Stmt *s) {
        if (walked_for_leaves.count(s))
          return;
        walked_for_leaves.insert(s);
        if (auto *lt = s->cast<AdStackLoadTopStmt>()) {
          chain_load_tops.push_back(lt);
          return;
        }
        if (s->is<AdStackAllocaStmt>() || s->is<ArgLoadStmt>() || s->is<ConstStmt>())
          return;
        for (auto *op : s->get_operands()) {
          if (op != nullptr)
            collect_leaves(op);
        }
      };
      collect_leaves(pushed_val);

      int max_consumer_preorder = -1;
      auto consumer_users = irpass::analysis::gather_statements(ib, [&](Stmt *s) {
        for (auto *op : s->get_operands()) {
          for (auto *lt : load_tops) {
            if (op == lt)
              return true;
          }
        }
        return false;
      });
      for (auto *u : consumer_users) {
        int p = preorder_of(u);
        if (p > max_consumer_preorder)
          max_consumer_preorder = p;
      }

      bool reverse_safe = true;
      for (auto *lt : chain_load_tops) {
        auto *T = lt->stack ? lt->stack->cast<AdStackAllocaStmt>() : nullptr;
        if (T == nullptr) {
          reverse_safe = false;
          break;
        }
        int lt_pre = preorder_of(lt);
        AdStackPushStmt *T_init = find_init_push(T);
        auto T_pushes = irpass::analysis::gather_statements(ib, [&](Stmt *s) {
          auto *p = s->cast<AdStackPushStmt>();
          return p != nullptr && p->stack == T && p != T_init;
        });
        for (auto *p : T_pushes) {
          int p_pre = preorder_of(p);
          if (p_pre > lt_pre && p_pre <= max_consumer_preorder) {
            reverse_safe = false;
            break;
          }
        }
        if (!reverse_safe)
          break;
      }
      if (!reverse_safe) {
        if (census != nullptr && census->enabled)
          census->record_survivor("dq_fails_reverse_position", stack);
        continue;
      }

      bool is_self_loaded = false;
      std::unordered_set<Stmt *> visited;
      std::function<void(Stmt *)> walk = [&](Stmt *s) {
        if (is_self_loaded || visited.count(s))
          return;
        visited.insert(s);
        if (auto *lt = s->cast<AdStackLoadTopStmt>()) {
          if (lt->stack == stack) {
            is_self_loaded = true;
            return;
          }
          // load_top of a different stack: the operand chain stops here at this leaf for the self-check.
          return;
        }
        if (s->is<AdStackAllocaStmt>() || s->is<ArgLoadStmt>() || s->is<ConstStmt>()) {
          return;  // leaf, not a self-load
        }
        for (auto *op : s->get_operands()) {
          if (op != nullptr)
            walk(op);
        }
      };
      walk(pushed_val);
      if (is_self_loaded) {
        if (census != nullptr && census->enabled)
          census->record_survivor("dq_self_loaded", stack);
        continue;
      }

      // Control-flow-cond consumers: by the time the IR reaches this pass, every IfStmt cond and RangeFor begin/end is
      // either a bare `AdStackLoadTopStmt` (loop-carried local promoted via `PromoteSSA2LocalVar` ->
      // `AdStackAllocaJudger::visit(IfStmt|RangeForStmt)` -> `ReplaceLocalVarWithStacks`) or a stmt outside any
      // adstack-bearing alloca (no load_top in the chain at all). `MakeAdjoint::visit(IfStmt)` caps the bare-load_top
      // case with a 1-push-per-execution snap-stack when the if body itself pushes to the cond's backing stack so the
      // reverse cond reads the forward-time value, not a stack top mutated by the body.
      //
      // If we eliminate a stack whose load_top IS the bare cond of an IfStmt / inner RangeFor, the rewrite turns the
      // cond / loop-bound into an inlined recomputed SSA chain. The snap-stack guard at the `AdStackLoadTopStmt`-cond
      // check in `MakeAdjoint::visit(IfStmt)` stops firing (the cond is no longer bare), and `BackupSSA`'s clone path
      // positions a fresh `AdStackLoadTopStmt` of an enclosing loop-carried stack at the consumer's IR location - which
      // sits BEFORE the per-iter pops, returning the post-iteration value instead of the iteration-k value the cond was
      // originally computed against. Net effect: silent gradient corruption in any if/loop nested inside a dynamic
      // for-loop with a loop-carried alloca.
      //
      // Keep stacks whose load_tops have such consumers. The consumer check below trips only on a load_top of THIS
      // stack feeding DIRECTLY into a control-flow-shaping operand of another stmt; that is also the exhaustive set of
      // unsafe-elim shapes here, because compound-cond cases (arithmetic over a load_top feeding a cond) reach this
      // pass with the cond rewritten into a separate adstack-promoted value via the alloca-promotion pipeline above and
      // so look like the bare case from this guard's POV. `irpass::analysis::gather_statements` walks via
      // `BasicStmtVisitor`, whose visit overrides for IfStmt / RangeForStmt / StructForStmt do not invoke the per-stmt
      // test predicate on the container itself - only on stmts inside their bodies. Walk container stmts manually here.
      bool has_control_flow_consumer = false;
      std::function<void(Block *)> walk_block = [&](Block *b) {
        if (has_control_flow_consumer)
          return;
        for (auto &owned : b->statements) {
          Stmt *s = owned.get();
          if (auto *if_s = s->cast<IfStmt>()) {
            for (auto *lt : load_tops) {
              if (if_s->cond == lt) {
                has_control_flow_consumer = true;
                return;
              }
            }
            if (if_s->true_statements)
              walk_block(if_s->true_statements.get());
            if (has_control_flow_consumer)
              return;
            if (if_s->false_statements)
              walk_block(if_s->false_statements.get());
          } else if (auto *rf = s->cast<RangeForStmt>()) {
            for (auto *lt : load_tops) {
              if (rf->begin == lt || rf->end == lt) {
                has_control_flow_consumer = true;
                return;
              }
            }
            if (rf->body)
              walk_block(rf->body.get());
          } else if (auto *sf = s->cast<StructForStmt>()) {
            if (sf->body)
              walk_block(sf->body.get());
          } else if (auto *off = s->cast<OffloadedStmt>()) {
            if (off->body)
              walk_block(off->body.get());
            if (off->tls_prologue)
              walk_block(off->tls_prologue.get());
            if (off->bls_prologue)
              walk_block(off->bls_prologue.get());
            if (off->bls_epilogue)
              walk_block(off->bls_epilogue.get());
            if (off->tls_epilogue)
              walk_block(off->tls_epilogue.get());
          }
        }
      };
      walk_block(ib);
      if (has_control_flow_consumer) {
        if (census != nullptr && census->enabled)
          census->record_survivor("dq_control_flow_consumer", stack);
        continue;
      }

      // Eligible: rewrite each load_top to use the pushed value directly. The pushed value lives in the forward IR and
      // dominates each load_top by SSA construction (the load_top reads what the push wrote; both are inside the same
      // loop body in the dynamic-loop case, with the push preceding the load_top).
      for (auto *lt : load_tops) {
        irpass::replace_all_usages_with(ib, lt, pushed_val);
        lt->parent->erase(lt);
      }
      // Erase init-zero pushes (they only matter if a load could observe them, but the rewriting above just routed
      // every load to the body-pushed SSA value), the body push, and the alloca itself.
      for (auto *p : init_pushes) {
        p->parent->erase(p);
      }
      body_push->parent->erase(body_push);
      stack->parent->erase(stack);

      if (census != nullptr && census->enabled) {
        census->eliminated += 1;
        census->eliminated_dtypes[ElimCensus::stack_dtype(stack)] += 1;
      }

      // Invalidate the cache: the eliminated stack might have been referenced by other recomputable chains we evaluated
      // earlier in this pass, but those evaluations only matter for stacks we eliminate THIS pass; re-running from
      // scratch on the next iteration recomputes them.
      recomputable_cache.clear();
      modified = true;
    }
    return modified;
  }
};

}  // namespace

void eliminate_recomputable_ad_stack_pushes(Block *ib) {
  EliminateRecomputableAdStackPushes::run(ib);
}

// ============================================================================
// DemoteSinglePushStraightLineStacks (AD-IR-quality stage-0)
//
// The com_pos_mega D0 profile showed the AD reverse kernel's final size is
// driven by wide-tensor AdStack elements: ReplaceLocalVarWithStacks promotes
// [Tensor(102/162/170)] staging allocas to AdStackAllocaStmts even when the
// stack's per-iteration history machinery is dead weight, and both the
// whole-vector stack round-trip and the alloca+full-copy extraction scaffolding
// it forces are exploded per-component by `scalarize` (155k -> 2.5M statements,
// 406MB SPIR-V, spirv-cross dies).
//
// For a stack whose body push executes at most once dynamically and dominates
// every load_top, the stack top at any reverse-side read equals the pushed
// value, and nothing overwrites it afterwards (MakeAdjoint never re-executes
// forward stores). Reading the value back through a plain alloca is therefore
// exactly equivalent - but the reverse kernel is generated against the plain
// alloca shape, the same shape every un-promoted alloca already takes, so the
// whole existing non-stack AD machinery applies verbatim.
//
// This is the same single-push eligibility skeleton as
// EliminateRecomputableAdStackPushes, minus the recomputability requirement
// (we keep the pushed value in memory instead of re-executing its chain - no
// A86-style read-after-mutation hazard) and with the extra static-single-
// execution requirement (no dynamic loop / conditional container on the push).
// ============================================================================
namespace {

class DemoteSinglePushStraightLineStacks {
 public:
  // Same prologue-push detector as EliminateRecomputableAdStackPushes::find_init_push (kept local: that one is a
  // private member of its class).
  static AdStackPushStmt *find_init_push_local(AdStackAllocaStmt *stack) {
    Block *stack_block = stack->parent;
    if (stack_block == nullptr)
      return nullptr;
    bool past_alloca = false;
    for (auto &owned : stack_block->statements) {
      Stmt *s = owned.get();
      if (s == stack) {
        past_alloca = true;
        continue;
      }
      if (!past_alloca)
        continue;
      if (auto *p = s->cast<AdStackPushStmt>()) {
        if (p->stack == stack)
          return p;
      }
    }
    return nullptr;
  }

  static void run(Block *ib) {
    auto collected = irpass::analysis::gather_statements(ib, [](Stmt *s) { return s->is<AdStackAllocaStmt>(); });

    auto block_position = [](Stmt *s) -> int {
      Block *b = s->parent;
      if (b == nullptr)
        return -1;
      for (size_t i = 0; i < b->statements.size(); i++) {
        if (b->statements[i].get() == s)
          return static_cast<int>(i);
      }
      return -1;
    };

    int demoted = 0;
    for (auto *s : collected) {
      auto *stack = s->as<AdStackAllocaStmt>();

      std::vector<AdStackPushStmt *> pushes;
      std::vector<AdStackLoadTopStmt *> load_tops;
      bool disqualified = false;

      auto users = irpass::analysis::gather_statements(ib, [&](Stmt *u) {
        if (auto *p = u->cast<AdStackPushStmt>())
          return p->stack == stack;
        if (auto *lt = u->cast<AdStackLoadTopStmt>())
          return lt->stack == stack;
        if (auto *po = u->cast<AdStackPopStmt>())
          return po->stack == stack;
        if (auto *aa = u->cast<AdStackAccAdjointStmt>())
          return aa->stack == stack;
        if (auto *la = u->cast<AdStackLoadTopAdjStmt>())
          return la->stack == stack;
        return false;
      });
      for (auto *u : users) {
        if (auto *p = u->cast<AdStackPushStmt>()) {
          pushes.push_back(p);
        } else if (auto *lt = u->cast<AdStackLoadTopStmt>()) {
          if (lt->return_ptr) {
            // pointer identity into the slot cannot be preserved by a value read-back
            disqualified = true;
            break;
          }
          load_tops.push_back(lt);
        } else {
          // Pop / AccAdjoint / LoadTopAdj: pre-MakeAdjoint these must not exist
          disqualified = true;
          break;
        }
      }
      if (disqualified) {
        continue;
      }

      AdStackPushStmt *init_push = find_init_push_local(stack);
      AdStackPushStmt *body_push = nullptr;
      for (auto *p : pushes) {
        if (p == init_push) {
          continue;
        }
        if (body_push != nullptr) {
          disqualified = true;
          break;
        }
        body_push = p;
      }
      if (disqualified) {
        continue;
      }

      if (body_push != nullptr) {
        // E2: static single execution - no RangeFor/While/If container between the push and the IB root.
        bool dynamically_reexecuted = false;
        for (Block *b = body_push->parent; b != nullptr && b != ib;) {
          Stmt *container = b->parent_stmt();
          if (container == nullptr) {
            break;
          }
          if (container->is<RangeForStmt>() || container->is<WhileStmt>() || container->is<IfStmt>()) {
            dynamically_reexecuted = true;
            break;
          }
          b = container->parent;
        }
        if (dynamically_reexecuted) {
          continue;
        }

        // E3: body push dominates every load_top (lexical approximation, same idiom as
        // EliminateRecomputableAdStackPushes).
        Block *push_block = body_push->parent;
        int push_pos = block_position(body_push);
        bool dominates_all_loads = true;
        for (auto *lt : load_tops) {
          Stmt *cursor = lt;
          Block *cursor_block = cursor->parent;
          while (cursor_block != nullptr && cursor_block != push_block) {
            cursor = cursor_block->parent_stmt();
            if (cursor == nullptr) {
              break;
            }
            cursor_block = cursor->parent;
          }
          if (cursor_block != push_block) {
            dominates_all_loads = false;
            break;
          }
          if (block_position(cursor) <= push_pos) {
            dominates_all_loads = false;
            break;
          }
        }
        if (!dominates_all_loads) {
          continue;
        }
      } else if (load_tops.empty()) {
        // init push only, nobody reads it: still demote (dead scaffolding), harmless.
        // (pushes.size()==1 && init_push!=nullptr handled here; init_push==nullptr with 0 loads
        //  means an unreferenced stack - also safe to demote.)
      }

      // Transformation: stack -> plain alloca; body push -> LocalStore; load_top -> LocalLoad.
      DelayedIRModifier mod;
      auto dtype = stack->ret_type.ptr_removed();
      auto new_alloca = Stmt::make<AllocaStmt>(dtype);
      new_alloca->ret_type = dtype;
      new_alloca->ret_type.set_is_pointer(true);
      Stmt *alloca_ptr = new_alloca.get();
      mod.insert_before(stack, std::move(new_alloca));

      for (auto *lt : load_tops) {
        auto load = Stmt::make<LocalLoadStmt>(alloca_ptr);
        load->ret_type = dtype;
        mod.replace_with(lt, VecStatement(std::move(load)), /*replace_usages=*/true);
      }

      if (body_push != nullptr) {
        auto store = Stmt::make<LocalStoreStmt>(alloca_ptr, body_push->v);
        mod.insert_before(body_push, std::move(store));
        mod.erase(body_push);
      }

      // The plain AllocaStmt is zero-initialized, which matches the init push's zero seed exactly.
      if (init_push != nullptr) {
        mod.erase(init_push);
      }
      mod.erase(stack);
      mod.modify_ir();
      demoted++;
    }

    if (demoted > 0) {
      QD_INFO("[ad-ir-stage0] demoted {} single-push straight-line stacks to plain allocas", demoted);
    }
  }
};

}  // namespace

void demote_single_push_straight_line_stacks(Block *ib) {
  DemoteSinglePushStraightLineStacks::run(ib);
}

}  // namespace quadrants::lang
