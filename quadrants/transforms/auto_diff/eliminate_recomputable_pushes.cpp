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
  // M0 multipush profiler aggregation (final fixed-point pass only).
  std::map<std::string, int> multipush;  // profile dimension=value -> stacks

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

// ============================================================================
// M0 multipush profiler (QD_ELIM_CENSUS=1 only, diagnostic): characterize each surviving multi-body-push stack so the
// select-remat knife is driven by measured shapes, not guesses. Per stack we record:
//   shape       loop | branch | straight | mixed - container class of the body pushes
//               (loop: some push nested under RangeFor/While; branch: pushes under IfStmt branches;
//                straight: all pushes in one non-loop non-if block; mixed: anything else)
//   branch_pair yes - the body pushes are exactly 2, one in each branch of a single IfStmt
//   self_load   yes - some body push value's chain reads a load_top of the SAME stack (loop-carried recurrence)
//   dead_push   N - same-block pushes with no load_top reading them before the next push overwrites (sub-scheme 3)
//   consumers   last | init | cover_n | dyn - what the load_tops read (sub-scheme 1 liveness evidence)
//   recompute   all | partial | none - per-body-push RecomputableChainAnalyzer verdict (with the active EXT config)
// ============================================================================
struct MultipushProfiler {
  static void profile(ElimCensus *census,
                      Block *ib,
                      AdStackAllocaStmt *stack,
                      AdStackPushStmt *init_push,
                      const std::vector<AdStackPushStmt *> &body_pushes,
                      const std::vector<AdStackLoadTopStmt *> &load_tops,
                      const std::unordered_map<Stmt *, int> &preorder,
                      const RecomputableChainAnalyzer::ExtConfig &ext,
                      const std::unordered_set<SNode *> &mutated_snodes,
                      std::unordered_map<Stmt *, bool> &recompute_cache) {
    auto &agg = census->multipush;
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
    // Container tags per body push.
    bool any_loop = false, any_branch = false;
    bool all_same_block = body_pushes.size() >= 2;
    Block *first_block = body_pushes[0]->parent;
    for (auto *p : body_pushes) {
      if (p->parent != first_block)
        all_same_block = false;
      for (Block *b = p->parent; b != nullptr && b != ib; b = b->parent_block()) {
        Stmt *container = b->parent_stmt();
        if (container == nullptr)
          break;
        if (container->is<RangeForStmt>() || container->is<WhileStmt>()) {
          any_loop = true;
          break;
        }
        if (container->is<IfStmt>()) {
          any_branch = true;  // keep walking: an if inside a loop is still loop-shaped
        }
      }
    }
    std::string shape;
    if (any_loop)
      shape = "loop";
    else if (any_branch)
      shape = "branch";
    else if (all_same_block)
      shape = "straight";
    else
      shape = "mixed";
    agg["shape=" + shape] += 1;

    // branch_pair: exactly two pushes, one per branch of one IfStmt.
    bool branch_pair = false;
    if (body_pushes.size() == 2) {
      auto *b0 = body_pushes[0]->parent, *b1 = body_pushes[1]->parent;
      if (b0 != b1 && b0->parent_stmt() != nullptr && b0->parent_stmt() == b1->parent_stmt() &&
          b0->parent_stmt()->is<IfStmt>()) {
        branch_pair = true;
      }
    }
    if (branch_pair)
      agg["branch_pair=yes"] += 1;

    // self_load: any body push chain reads same-stack load_top.
    bool self_load = false;
    for (auto *p : body_pushes) {
      std::unordered_set<Stmt *> walked;
      std::function<void(Stmt *)> walk = [&](Stmt *s) {
        if (self_load || walked.count(s))
          return;
        walked.insert(s);
        if (auto *lt = s->cast<AdStackLoadTopStmt>()) {
          if (lt->stack == stack) {
            self_load = true;
            return;
          }
          return;
        }
        if (s->is<AdStackAllocaStmt>() || s->is<ArgLoadStmt>() || s->is<ConstStmt>())
          return;
        for (auto *op : s->get_operands())
          if (op != nullptr)
            walk(op);
      };
      walk(p->v);
      if (self_load)
        break;
    }
    if (self_load)
      agg["self_load=yes"] += 1;

    // dead_push (same-block group): push i is dead when no load_top sits lexically between push i and push i+1 in
    // the same block (including loads nested in containers located between them). The interval logic is
    // container-agnostic: it applies to straight-line blocks and to pushes sharing an if-branch alike.
    int dead_pushes = 0;
    if (all_same_block) {
      std::vector<std::pair<int, AdStackPushStmt *>> ordered;  // (position, push)
      for (auto *p : body_pushes)
        ordered.emplace_back(block_position(p), p);
      std::sort(ordered.begin(), ordered.end());
      for (size_t i = 0; i < ordered.size(); i++) {
        int lo = ordered[i].first;
        int hi = (i + 1 < ordered.size()) ? ordered[i + 1].first : (int)first_block->statements.size();
        bool read = false;
        for (auto *lt : load_tops) {
          if (lt->parent == first_block) {
            int lp = block_position(lt);
            if (lp > lo && lp < hi) {
              read = true;
              break;
            }
          } else {
            // nested container between lo and hi: conservatively treat as a potential reader
            for (Block *b = lt->parent; b != nullptr && b != ib; b = b->parent_block()) {
              Stmt *container = b->parent_stmt();
              if (container == nullptr || container->parent != first_block)
                continue;
              int cp = block_position(container);
              if (cp > lo && cp < hi) {
                read = true;
                break;
              }
            }
          }
          if (read)
            break;
        }
        if (!read)
          dead_pushes += 1;
      }
      if (dead_pushes > 0)
        agg["dead_push>0"] += 1;
      agg["dead_push_total"] += dead_pushes;
    }

    // consumers: classify what each load_top reads. cover = the push precedes the load at the lowest common ancestor
    // block (LCA). When a loop or an if sits between the push and the LCA the cover is dynamic (conditional or
    // per-iteration), so it cannot be treated as straight-line dominance.
    int read_init = 0, read_covered_single = 0, read_covered_multi = 0, read_uncovered = 0, read_dyn = 0;
    auto ancestors_of = [&](Stmt *s) {
      // (block, position within block of the child stmt leading toward s) along the ancestor chain from s upward.
      std::vector<std::pair<Block *, int>> chain;
      Stmt *child = s;
      Block *b = s->parent;
      while (b != nullptr) {
        chain.emplace_back(b, block_position(child));
        Stmt *container = b->parent_stmt();
        if (container == nullptr)
          break;
        child = container;
        b = container->parent;
      }
      return chain;
    };
    for (auto *lt : load_tops) {
      auto lt_chain = ancestors_of(lt);
      int covered = 0;
      bool dyn = false;
      for (auto *p : body_pushes) {
        // walk push ancestors to the lowest common ancestor block with the load
        Block *lca = nullptr;
        int push_pos_at_lca = -1;
        bool loop_or_if_between = false;
        for (Block *b = p->parent; b != nullptr; b = b->parent_block()) {
          for (auto &pr : lt_chain) {
            if (pr.first == b) {
              lca = b;
              Stmt *child = (b == p->parent) ? (Stmt *)p : b->parent_stmt();
              push_pos_at_lca = block_position(child);
              for (Block *b2 = p->parent; b2 != nullptr && b2 != b; b2 = b2->parent_block()) {
                Stmt *c2 = b2->parent_stmt();
                if (c2 && (c2->is<RangeForStmt>() || c2->is<WhileStmt>() || c2->is<IfStmt>()))
                  loop_or_if_between = true;
              }
              break;
            }
          }
          if (lca != nullptr)
            break;
        }
        if (lca == nullptr) {
          // push's subtree disjoint from the load's chain at every level: dynamic overlap unknown
          dyn = true;
          continue;
        }
        int load_pos_at_lca = -1;
        for (auto &pr : lt_chain) {
          if (pr.first == lca) {
            load_pos_at_lca = pr.second;
            break;
          }
        }
        if (load_pos_at_lca >= 0 && push_pos_at_lca < load_pos_at_lca) {
          covered += 1;
          if (loop_or_if_between)
            dyn = true;
        }
      }
      if (covered == 0) {
        read_uncovered += 1;  // reads init zero / pre-body top
      } else if (dyn) {
        read_dyn += 1;
      } else if (covered == 1) {
        read_covered_single += 1;
      } else {
        read_covered_multi += 1;
      }
    }
    if (read_init > 0)
      agg["consumers_has_init_read"] += 1;
    if (read_dyn > 0)
      agg["consumers_has_dyn"] += 1;
    if (read_uncovered == 0 && read_dyn == 0 && read_covered_multi == 0 && read_covered_single > 0)
      agg["consumers_single_cover_only"] += 1;
    if (read_covered_single + read_covered_multi > 0 && read_init == 0 && read_dyn == 0)
      agg["consumers_covered_only"] += 1;
    // branch_pair cleanliness: every load_top sits after the common IfStmt in the if's own block (reads the join
    // select), never inside a branch block.
    if (branch_pair) {
      auto *if_s = body_pushes[0]->parent->parent_stmt()->cast<IfStmt>();
      Block *if_block = if_s->parent;
      int if_pos = block_position(if_s);
      bool clean = true;
      for (auto *lt : load_tops) {
        if (lt->parent == if_s->true_statements.get() || lt->parent == if_s->false_statements.get()) {
          clean = false;
          break;
        }
        // find lt's ancestor position in if_block (if the if block is on lt's chain)
        int lt_pos_in_if_block = -1;
        Stmt *child = lt;
        for (Block *b = lt->parent; b != nullptr; b = b->parent_block()) {
          if (b == if_block) {
            lt_pos_in_if_block = block_position(child);
            break;
          }
          Stmt *container = b->parent_stmt();
          if (container == nullptr)
            break;
          child = container;
        }
        if (lt_pos_in_if_block < 0 || lt_pos_in_if_block <= if_pos) {
          clean = false;
          break;
        }
      }
      // both pushes must be recomputable for the select-remat
      int rec_ok = 0;
      for (auto *p : body_pushes)
        if (RecomputableChainAnalyzer::is_recomputable(p->v, recompute_cache, mutated_snodes, nullptr, ext))
          rec_ok += 1;
      if (clean && rec_ok == 2 && read_init == 0 && read_uncovered == 0)
        agg["branch_pair_clean"] += 1;
    }

    // recompute verdict per body push with the active EXT config.
    int rec_ok = 0, rec_no = 0;
    for (auto *p : body_pushes) {
      if (RecomputableChainAnalyzer::is_recomputable(p->v, recompute_cache, mutated_snodes, nullptr, ext))
        rec_ok += 1;
      else
        rec_no += 1;
    }
    if (rec_no == 0 && rec_ok > 0)
      agg["recompute=all"] += 1;
    else if (rec_ok > 0)
      agg["recompute=partial"] += 1;
    else
      agg["recompute=none"] += 1;

    // npush histogram bucket.
    agg["npush=" + std::to_string(body_pushes.size())] += 1;

    // Cross-tab: one line per stack combining the actionable dimensions so the reachable groups are countable.
    std::string consumer_class = "init";
    if (read_dyn > 0)
      consumer_class = "dyn";
    else if (read_init > 0)
      consumer_class = "initmix";
    else if (read_covered_multi > 0)
      consumer_class = "covermix";
    else if (read_covered_single > 0)
      consumer_class = "single";
    agg["combo=" + shape + "|" + std::to_string(body_pushes.size()) + "|self=" + (self_load ? "y" : "n") +
            "|rec=" + (rec_no == 0 ? "all" : (rec_ok > 0 ? "partial" : "none")) + "|cons=" + consumer_class +
            "|dead=" + std::to_string(dead_pushes) + (branch_pair ? "|bp" : "")] += 1;
  }
};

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
  static void run(Block *ib, const RecomputableChainAnalyzer::ExtConfig *ext_override = nullptr) {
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
      if (!run_one_pass(ib, &census, ext_override))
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
      for (const auto &kv : census.multipush)
        QD_INFO("[ad-elim-census]   multipush {} x{}", kv.first, kv.second);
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
  static bool run_one_pass(Block *ib, ElimCensus *census = nullptr,
                           const RecomputableChainAnalyzer::ExtConfig *ext_override = nullptr) {
    // QD_ELIM_REMAT_EXT=1: extended rematerialization grammar (pure-op interior set + LoopIndex leaves). Must match
    // BackupSSA's gate so the reverse-side clone machinery accepts every chain this pass forwards to it. The tn
    // channel passes the BackupSSA-forced config (extern_load + temp_remat) explicitly - its stackless pipeline
    // never arms the env, and its correctness depends on the aggressive grammar (§一百五十二 ⑤).
    const RecomputableChainAnalyzer::ExtConfig ext =
        ext_override != nullptr ? *ext_override : RecomputableChainAnalyzer::ExtConfig::from_env();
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
      census->multipush.clear();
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
      std::vector<AdStackPushStmt *> body_pushes;
      for (auto *p : pushes) {
        if (p == init_push) {
          init_pushes.push_back(p);
        } else {
          body_pushes.push_back(p);
          if (body_push != nullptr) {
            // Multi-body-push stack: profile its shape for the select-remat knife (M0), then keep the stack.
            if (census != nullptr && census->enabled) {
              census->record_survivor("dq_multi_body_push", stack);
              // Preorder index for position reasoning (shared with the reverse-position guard below).
              std::unordered_map<Stmt *, int> preorder_mp;
              {
                auto all_mp = irpass::analysis::gather_statements(ib, [](Stmt *) { return true; });
                for (size_t i = 0; i < all_mp.size(); i++)
                  preorder_mp[all_mp[i]] = static_cast<int>(i);
              }
              MultipushProfiler::profile(census, ib, stack, init_push, body_pushes, load_tops, preorder_mp, ext,
                                         mutated_snodes, recomputable_cache);
            }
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

void eliminate_recomputable_ad_stack_pushes(Block *ib, const RecomputableChainAnalyzer::ExtConfig *ext_override) {
  EliminateRecomputableAdStackPushes::run(ib, ext_override);
}

// ============================================================================
// EliminateMultiPushStacks (QD_ELIM_MULTIPUSH=1, default off).
//
// M0 census (humanoid full-chain AD, 2026-11-19): every surviving multi-push stack has exactly 2 body pushes, and the
// dominant shapes are NOT loop-carried recurrences:
//   - 518 stacks have a DEAD body push (no load_top reads it before the sibling push overwrites the top);
//   - 582 stacks have all body-push chains recomputable (EXT grammar) with no self-load.
// The production single-push knife rejects all of these wholesale (dq_multi_body_push), but the recurrence argument
// behind that guard only holds when a push value reads the same stack's previous top. Without self-load, each
// load_top reads a statically identifiable push - the nearest straight-line-dominating one (or the init zero for
// loads before any push, outside all push containers) - and that push's SSA chain can replace the load exactly the
// way the single-push knife replaces it with the one body push's chain.
//
// Two sub-transforms, both iterating inside the pass to fixed point:
//
//   A. Per-push remat (full stack elimination). Requirements, per stack S with >= 2 body pushes:
//        1. no return_ptr / pre-adjoint users (same as production);
//        2. no self-load (no body-push chain reads a load_top of S) - this is the recurrence guard;
//        3. no control-flow consumer (bare load_top as IfStmt cond / RangeFor begin|end), same as production;
//        4. every body push value + the init value pass RecomputableChainAnalyzer under the active EXT config;
//        5. every load_top L has a static cover: exactly the set of body pushes that straight-line dominate L
//           (same-block predecessor or ancestor-block predecessor with no loop/if between push and LCA). If any push
//           covers L only dynamically (loop or if between push and LCA) the observed top is path-dependent and the
//           stack is rejected. L maps to the LAST straight-line cover; loads with no straight cover map to the init
//           value, allowed only when L sits outside every container that holds a body push;
//        6. EXT loop-index scope: each chain LoopIndex leaf's loop must enclose the load it is rewritten at;
//        7. reverse-position safety: for each chain leaf load_top(T) of each push's chain, no T body push may lie
//           strictly between the leaf and the max consumer of S's load_tops (same preorder idiom as production).
//      Action: replace every load_top with its cover push's SSA chain (or init value), erase all pushes + alloca.
//      MakeAdjoint then generates reverse code for the surviving SSA chains directly (cloned per consumer by
//      BackupSSA exactly as for the single-push knife).
//
//   B. Dead-push erase (traffic reduction fallback for stacks that fail A). For same-block body-push groups, erase
//      push i when no load_top reads between it and push i+1 (loads in the block or nested in containers positioned
//      in the interval). The stack keeps its observed top sequence; the erased push's reverse pop disappears with it.
//      Stacks reduced to a single body push flow into the production knife on its next run (auto_diff.cpp re-invokes
//      it after this pass).
// ============================================================================
namespace {

// kinrec2 diagnostic (QD_ELIM_CENSUS=1, default off): per-stack rejection-reason census for the multipush pass,
// mirroring the production knife's survivor verdicts. Purely observational.
//
// First measured verdict (kin tn humanoid, e2dd8b15e+kinrec2, 2026-11-26): after the multipush knife's own cascaded
// eliminations expose previously-masked blockers, the fixed-point survivor population is FULLY structural - no
// remat-eligible stack remains:
//   self_load x13 ([Tensor(3)]f32 x5 + [Tensor(4)]f32 x1 + f32 x6 + i32 x1) - true loop-carried recurrences;
//     per-push remat is structurally inapplicable (substituting the self-load edge folds the SSA DAG into a cycle);
//   ctrl_flow_consumer x9 (u1) - bare if-cond readers; remat would un-arm the MakeAdjoint snap-stack guard;
//   dyn_cover x3 (i32 x2 + u1 x1) - path-dependent top readers, not expressible as SSA.
// The pre-kinrec2 ledger's "12 surviving tensor select+push chains pending per-push remat" is thereby closed: the
// landed tn-channel wiring already eliminated 12/12 of those (T3 x6 + T4 x5 + i32 x1, ~3.6ms/rep kin tn ktime
// 6.69->3.10), and the remaining tensor survivors are the recurrences above.
struct MultipushCensus {
  bool enabled = false;
  std::map<std::string, int> verdicts;             // verdict -> stacks
  std::map<std::string, int> verdict_dtypes;       // "verdict | dtype" -> stacks
  std::map<std::string, int> eliminated_dtypes;    // dtype -> stacks
  static std::string dtype_of(AdStackAllocaStmt *stack) {
    return stack->ret_type.ptr_removed().to_string();
  }
  void record(const std::string &verdict, AdStackAllocaStmt *stack) {
    verdicts[verdict] += 1;
    verdict_dtypes[verdict + " | " + dtype_of(stack)] += 1;
  }
};

class EliminateMultiPushStacks {
 public:
  // Returns true if any IR change was made.
  static bool run(Block *ib, const RecomputableChainAnalyzer::ExtConfig *ext_override = nullptr) {
    MultipushCensus census;
    {
      const char *census_env = std::getenv("QD_ELIM_CENSUS");
      census.enabled = census_env != nullptr && std::string(census_env) == "1";
    }
    bool any = false;
    for (int i = 0; i < 1024; i++) {
      if (!run_one_pass(ib, ext_override, census.enabled ? &census : nullptr))
        break;
      any = true;
    }
    if (census.enabled) {
      for (const auto &kv : census.verdicts)
        QD_INFO("[ad-mp-census]   verdict {} x{}", kv.first, kv.second);
      for (const auto &kv : census.verdict_dtypes)
        QD_INFO("[ad-mp-census]   vdtype {} x{}", kv.first, kv.second);
      for (const auto &kv : census.eliminated_dtypes)
        QD_INFO("[ad-mp-census]   eliminated_dtype {} x{}", kv.first, kv.second);
    }
    return any;
  }

 private:
  // Diagnostic sub-gate (default off): QD_ELIM_MULTIPUSH_NOREMAT=1 restricts this pass to dead-push erase only
  // (used for the arm bisection in the knife's verification; the remat path is the shippable default).
  static bool remat_disabled() {
    const char *e = std::getenv("QD_ELIM_MULTIPUSH_NOREMAT");
    return e != nullptr && std::string(e) == "1";
  }
  // Dead-push erase is gated separately (QD_ELIM_MULTIPUSH_DEADPUSH=1, default OFF): on the humanoid EXT=1 arm it
  // corrupts gradients (t1_restore fd_rel 2.28e16) while every per-push-remat arm stays bit-exact - individually
  // clean at EXT=0, broken under the EXT production population. Root cause not pinned within the knife budget; the
  // temporal-reader protection below (no-cover in-scope loads observe the cross-iteration top) is in but not
  // sufficient. Blocked pending a reverse-unwind-window audit; per-push remat is the shippable path.
  static bool deadpush_disabled() {
    const char *e = std::getenv("QD_ELIM_MULTIPUSH_DEADPUSH");
    return !(e != nullptr && std::string(e) == "1");
  }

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

  static int block_position(Stmt *s) {
    Block *b = s->parent;
    if (b == nullptr)
      return -1;
    for (size_t i = 0; i < b->statements.size(); i++) {
      if (b->statements[i].get() == s)
        return static_cast<int>(i);
    }
    return -1;
  }

  // (block, position of the child stmt leading toward `s` within that block) along the ancestor chain from `s` up.
  static std::vector<std::pair<Block *, int>> ancestors_of(Stmt *s) {
    std::vector<std::pair<Block *, int>> chain;
    Stmt *child = s;
    Block *b = s->parent;
    while (b != nullptr) {
      chain.emplace_back(b, block_position(child));
      Stmt *container = b->parent_stmt();
      if (container == nullptr)
        break;
      child = container;
      b = container->parent;
    }
    return chain;
  }

  // Cover relation between a body push and a load_top: locate their lowest common ancestor block, require the push
  // side to precede the load side there, and require no loop/if container between the push and the LCA (a container
  // in between makes the cover dynamic - the push may or may not execute before the load).
  // Returns: 0 = no cover, 1 = straight-line cover, 2 = dynamic-only cover.
  static int cover_class(AdStackPushStmt *push, AdStackLoadTopStmt *lt) {
    auto lt_chain = ancestors_of(lt);
    for (Block *b = push->parent; b != nullptr; b = b->parent_block()) {
      int load_pos = -1;
      for (auto &pr : lt_chain) {
        if (pr.first == b) {
          load_pos = pr.second;
          break;
        }
      }
      if (load_pos >= 0) {
        Stmt *child = (b == push->parent) ? (Stmt *)push : b->parent_stmt();
        int push_pos = block_position(child);
        if (push_pos < 0 || push_pos >= load_pos)
          return 0;
        for (Block *b2 = push->parent; b2 != nullptr && b2 != b; b2 = b2->parent_block()) {
          Stmt *c2 = b2->parent_stmt();
          if (c2 && (c2->is<RangeForStmt>() || c2->is<WhileStmt>() || c2->is<IfStmt>()))
            return 2;
        }
        return 1;
      }
    }
    return 0;
  }

  // Is `lt` inside any container block that (transitively) contains one of `pushes`? Used to decide whether an
  // uncovered load can safely read the init zero: allowed only outside all push containers - inside them the top is
  // the previous dynamic value, an iteration shift we cannot express as SSA.
  static bool load_inside_push_scope(AdStackLoadTopStmt *lt, const std::vector<AdStackPushStmt *> &pushes) {
    std::unordered_set<Block *> push_blocks;
    for (auto *p : pushes) {
      for (Block *b = p->parent; b != nullptr; b = b->parent_block())
        push_blocks.insert(b);
    }
    for (Block *b = lt->parent; b != nullptr; b = b->parent_block()) {
      if (push_blocks.count(b))
        return true;
    }
    return false;
  }

  static bool run_one_pass(Block *ib, const RecomputableChainAnalyzer::ExtConfig *ext_override = nullptr,
                           MultipushCensus *census = nullptr) {
    // kin-tn-recover ③: the tn channel passes the BackupSSA-forced grammar explicitly (its stackless-to-stacked
    // prep population includes extern-load / temp-remat chains the env-gated config rejects).
    const RecomputableChainAnalyzer::ExtConfig ext =
        ext_override != nullptr ? *ext_override : RecomputableChainAnalyzer::ExtConfig::from_env();
    auto mutated_snodes = RecomputableChainAnalyzer::collect_mutated_snodes(ib);
    std::vector<AdStackAllocaStmt *> stacks;
    auto collected = irpass::analysis::gather_statements(ib, [&](Stmt *s) { return s->is<AdStackAllocaStmt>(); });
    for (auto *s : collected)
      stacks.push_back(s->as<AdStackAllocaStmt>());

    bool modified = false;
    std::unordered_map<Stmt *, bool> recompute_cache;
    // kinrec2: verdicts are meaningful only at the final fixed-point pass - clear each pass so the printed set is
    // the survivor population (eliminated_dtypes accumulate across passes).
    if (census != nullptr)
      census->verdicts.clear(), census->verdict_dtypes.clear();

    for (auto *stack : stacks) {
      std::vector<AdStackPushStmt *> pushes;
      std::vector<AdStackLoadTopStmt *> load_tops;
      bool disqualified = false;
      const char *dq_reason = nullptr;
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
            disqualified = true;
            dq_reason = "dq_return_ptr_consumer";
            break;
          }
          load_tops.push_back(lt);
        } else if (user->is<AdStackPopStmt>() || user->is<AdStackAccAdjointStmt>() ||
                   user->is<AdStackLoadTopAdjStmt>()) {
          disqualified = true;
          dq_reason = "dq_pre_adjoint_user";
          break;
        }
      }
      if (disqualified || pushes.empty()) {
        if (disqualified && census != nullptr)
          census->record(dq_reason, stack);
        continue;
      }

      AdStackPushStmt *init_push = find_init_push_local(stack);
      std::vector<AdStackPushStmt *> body_pushes;
      for (auto *p : pushes) {
        if (p != init_push)
          body_pushes.push_back(p);
      }
      if (body_pushes.size() < 2)
        continue;  // production knife domain

      // Preorder index over the IB for cross-container ordering (document order). No IR mutation happens until the
      // end of this stack's processing, so a per-stack build is consistent.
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

      // Self-load: any body-push chain reading the same stack is a recurrence - the multi-push shape is then
      // genuinely history-carrying (each iteration's push depends on the previous) and the stack stays.
      bool is_self_loaded = false;
      for (auto *p : body_pushes) {
        std::unordered_set<Stmt *> walked;
        std::function<void(Stmt *)> walk = [&](Stmt *s) {
          if (is_self_loaded || walked.count(s))
            return;
          walked.insert(s);
          if (auto *lt = s->cast<AdStackLoadTopStmt>()) {
            if (lt->stack == stack) {
              is_self_loaded = true;
              return;
            }
            return;
          }
          if (s->is<AdStackAllocaStmt>() || s->is<ArgLoadStmt>() || s->is<ConstStmt>())
            return;
          for (auto *op : s->get_operands())
            if (op != nullptr)
              walk(op);
        };
        walk(p->v);
        if (is_self_loaded)
          break;
      }
      if (is_self_loaded) {
        if (census != nullptr)
          census->record("self_load", stack);
        modified |= try_dead_push_erase(ib, body_pushes, load_tops, preorder_of);
        continue;
      }

      // Control-flow consumers (bare cond / loop-bound loads) - same guard as the production knife.
      bool has_control_flow_consumer = false;
      std::function<void(Block *)> walk_block = [&](Block *b) {
        if (has_control_flow_consumer)
          return;
        for (auto &owned : b->statements) {
          Stmt *s = owned.get();
          if (auto *if_s = s->cast<IfStmt>()) {
            for (auto *lt : load_tops)
              if (if_s->cond == lt) {
                has_control_flow_consumer = true;
                return;
              }
            if (if_s->true_statements)
              walk_block(if_s->true_statements.get());
            if (has_control_flow_consumer)
              return;
            if (if_s->false_statements)
              walk_block(if_s->false_statements.get());
          } else if (auto *rf = s->cast<RangeForStmt>()) {
            for (auto *lt : load_tops)
              if (rf->begin == lt || rf->end == lt) {
                has_control_flow_consumer = true;
                return;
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
      if (has_control_flow_consumer || remat_disabled()) {
        if (census != nullptr)
          census->record(has_control_flow_consumer ? "ctrl_flow_consumer" : "remat_disabled", stack);
        modified |= try_dead_push_erase(ib, body_pushes, load_tops, preorder_of);
        continue;
      }

      // Recomputability of every body push value and the init value under the active EXT config.
      bool all_recomputable = init_push != nullptr;
      if (init_push == nullptr) {
        all_recomputable = false;  // no init seed: an init-covering load would have nothing to read
      } else if (!RecomputableChainAnalyzer::is_recomputable(init_push->v, recompute_cache, mutated_snodes, nullptr,
                                                             ext)) {
        all_recomputable = false;
      }
      if (all_recomputable) {
        for (auto *p : body_pushes) {
          if (!RecomputableChainAnalyzer::is_recomputable(p->v, recompute_cache, mutated_snodes, nullptr, ext)) {
            all_recomputable = false;
            break;
          }
        }
      }
      if (!all_recomputable) {
        if (census != nullptr)
          census->record("chain_not_recomputable", stack);
        modified |= try_dead_push_erase(ib, body_pushes, load_tops, preorder_of);
        continue;
      }

      // Per-load static cover assignment: every load_top maps to the LAST straight-line covering push (max
      // preorder), or to the init value when it has no straight cover and sits outside all push containers. Any
      // dynamic-only cover (loop/if between push and load) makes the observed top path-dependent and rejects the
      // stack.
      bool cover_ok = true;
      std::unordered_map<Stmt *, Stmt *> load_cover;  // load_top -> cover VALUE stmt (push value or init value)
      for (auto *lt : load_tops) {
        bool dyn_cover = false;
        AdStackPushStmt *last_straight = nullptr;
        for (auto *p : body_pushes) {
          int cls = cover_class(p, lt);
          if (cls == 2) {
            dyn_cover = true;
            break;
          }
          if (cls == 1 && (last_straight == nullptr || preorder_of(p) > preorder_of(last_straight)))
            last_straight = p;
        }
        if (dyn_cover) {
          cover_ok = false;
          break;
        }
        if (last_straight != nullptr) {
          load_cover[lt] = last_straight->v;
        } else if (init_push != nullptr && !load_inside_push_scope(lt, body_pushes)) {
          load_cover[lt] = init_push->v;
        } else {
          cover_ok = false;
          break;
        }
      }
      if (!cover_ok) {
        if (census != nullptr)
          census->record("dyn_cover", stack);
        modified |= try_dead_push_erase(ib, body_pushes, load_tops, preorder_of);
        continue;
      }

      // EXT loop-index scope: each cover chain's LoopIndex leaf loop must enclose the load it will be rewritten at
      // (the reverse twin of the loop must be in scope at the reverse clone point, same contract as production).
      if (ext.loop_index) {
        bool loop_index_scope_unsafe = false;
        for (auto &kv : load_cover) {
          auto *lt = kv.first;
          Stmt *cover_val = kv.second;
          std::unordered_set<Stmt *> walked_li;
          std::function<void(Stmt *)> collect_li = [&](Stmt *s) {
            if (loop_index_scope_unsafe || walked_li.count(s))
              return;
            walked_li.insert(s);
            if (s->is<LoopIndexStmt>()) {
              auto *rf = s->as<LoopIndexStmt>()->loop ? s->as<LoopIndexStmt>()->loop->cast<RangeForStmt>() : nullptr;
              if (rf == nullptr) {
                loop_index_scope_unsafe = true;
                return;
              }
              bool encloses = false;
              for (Block *b = lt->parent; b != nullptr; b = b->parent_block()) {
                Stmt *container = b->parent_stmt();
                if (container == rf) {
                  encloses = true;
                  break;
                }
              }
              if (!encloses)
                loop_index_scope_unsafe = true;
              return;
            }
            if (s->is<AdStackLoadTopStmt>() || s->is<AdStackAllocaStmt>() || s->is<ArgLoadStmt>() ||
                s->is<ConstStmt>())
              return;
            for (auto *op : s->get_operands())
              if (op != nullptr)
                collect_li(op);
          };
          collect_li(cover_val);
          if (loop_index_scope_unsafe)
            break;
        }
        if (loop_index_scope_unsafe) {
          if (census != nullptr)
            census->record("loop_index_scope", stack);
          modified |= try_dead_push_erase(ib, body_pushes, load_tops, preorder_of);
          continue;
        }
      }

      // Reverse-position safety: for each chain leaf load_top(T) of each cover value, no T body push may lie
      // strictly between the leaf and the max consumer of this stack's load_tops (same preorder idiom as production;
      // a T push in between would let the reverse-time re-read observe a different T top than the forward chain).
      int max_consumer_preorder = -1;
      for (auto *u : irpass::analysis::gather_statements(ib, [&](Stmt *s) {
             for (auto *op : s->get_operands())
               for (auto &kv : load_cover)
                 if (op == kv.first)
                   return true;
             return false;
           })) {
        int p = preorder_of(u);
        if (p > max_consumer_preorder)
          max_consumer_preorder = p;
      }
      bool reverse_safe = true;
      std::unordered_set<Stmt *> leaves_seen;
      for (auto &kv : load_cover) {
        Stmt *cover_val = kv.second;
        std::unordered_set<Stmt *> walked_leaves;
        std::function<void(Stmt *)> collect_leaves = [&](Stmt *s) {
          if (!reverse_safe || walked_leaves.count(s))
            return;
          walked_leaves.insert(s);
          if (auto *lt = s->cast<AdStackLoadTopStmt>()) {
            if (!leaves_seen.insert(lt).second)
              return;
            auto *T = lt->stack ? lt->stack->cast<AdStackAllocaStmt>() : nullptr;
            if (T == nullptr) {
              reverse_safe = false;
              return;
            }
            int lt_pre = preorder_of(lt);
            AdStackPushStmt *T_init = find_init_push_local(T);
            for (auto *p : irpass::analysis::gather_statements(ib, [&](Stmt *s) {
                   auto *ps = s->cast<AdStackPushStmt>();
                   return ps != nullptr && ps->stack == T && ps != T_init;
                 })) {
              int p_pre = preorder_of(p);
              if (p_pre > lt_pre && p_pre <= max_consumer_preorder) {
                reverse_safe = false;
                break;
              }
            }
            return;
          }
          if (s->is<AdStackAllocaStmt>() || s->is<ArgLoadStmt>() || s->is<ConstStmt>())
            return;
          for (auto *op : s->get_operands())
            if (op != nullptr)
              collect_leaves(op);
        };
        collect_leaves(cover_val);
        if (!reverse_safe)
          break;
      }
      if (!reverse_safe) {
        if (census != nullptr)
          census->record("reverse_position", stack);
        modified |= try_dead_push_erase(ib, body_pushes, load_tops, preorder_of);
        continue;
      }

      // Eligible: rewrite each load_top to its cover value, erase all pushes and the alloca.
      for (auto &kv : load_cover) {
        irpass::replace_all_usages_with(ib, kv.first, kv.second);
        kv.first->parent->erase(kv.first);
      }
      if (init_push != nullptr)
        init_push->parent->erase(init_push);
      for (auto *p : body_pushes)
        p->parent->erase(p);
      stack->parent->erase(stack);
      if (census != nullptr)
        census->eliminated_dtypes[MultipushCensus::dtype_of(stack)] += 1;
      recompute_cache.clear();
      modified = true;
    }
    return modified;
  }

  // Sub-transform B: erase body pushes that no load_top can observe. A push is observable iff some load_top has it
  // as its nearest straight-line cover, or has a dynamic cover from it (the push may execute before the load on some
  // path). Iterating the exact cover relation (not the positional-interval approximation) keeps loads that read the
  // stack from outside the pushes' containers safe. Same-block-group restriction from the census is dropped: the
  // cover relation is container-agnostic, so conditional branches benefit too.
  static bool try_dead_push_erase(Block *ib,
                                  const std::vector<AdStackPushStmt *> &body_pushes,
                                  const std::vector<AdStackLoadTopStmt *> &load_tops,
                                  const std::function<int(Stmt *)> &preorder_of) {
    if (deadpush_disabled() || body_pushes.size() < 2 || load_tops.empty())
      return false;
    // Which pushes are observable? Three reader classes:
    //   - nearest straight-line cover: exactly that push;
    //   - dynamic cover (loop/if between push and load): any push - path-dependent top;
    //   - no cover at all but inside the pushes' container scope: the reader observes the PREVIOUS dynamic top
    //     (last iteration's last push, or init on entry) - a temporal dependency every push participates in, so
    //     nothing may be erased on such a stack.
    std::unordered_set<Stmt *> observed;
    bool temporal_reader = false;
    for (auto *lt : load_tops) {
      AdStackPushStmt *last_straight = nullptr;
      bool dyn = false;
      for (auto *p : body_pushes) {
        int cls = cover_class(p, lt);
        if (cls == 2) {
          dyn = true;
          break;
        }
        if (cls == 1 && (last_straight == nullptr || preorder_of(p) > preorder_of(last_straight)))
          last_straight = p;
      }
      if (dyn) {
        // path-dependent top: every push is potentially observable
        for (auto *p : body_pushes)
          observed.insert(p);
        continue;
      }
      if (last_straight != nullptr) {
        observed.insert(last_straight);
      } else if (load_inside_push_scope(lt, body_pushes)) {
        // previous-dynamic-top reader: its value is the stack's cross-iteration state - protect every push
        temporal_reader = true;
        break;
      }
    }
    if (temporal_reader) {
      for (auto *p : body_pushes)
        observed.insert(p);
    }
    bool erased_any = false;
    for (auto *p : body_pushes) {
      if (!observed.count(p)) {
        p->parent->erase(p);
        erased_any = true;
      }
    }
    return erased_any;
  }
};

}  // namespace

// QD_ELIM_MULTIPUSH=1 (default off): see EliminateMultiPushStacks above. Returns true when the IR changed.
bool eliminate_multipush_ad_stack_pushes(Block *ib,
                                         const RecomputableChainAnalyzer::ExtConfig *ext_override) {
  return EliminateMultiPushStacks::run(ib, ext_override);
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
