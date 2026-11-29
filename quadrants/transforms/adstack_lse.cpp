#include "quadrants/transforms/adstack_lse.h"

#include <cstdlib>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

#include "quadrants/ir/transforms.h"

namespace quadrants::lang::irpass {

namespace {

// Read per call (not cached in a static): mirrors the offline-cache
// fingerprint contract - both fingerprints read the env per key computation,
// so a mid-process flip must be honored here too (a static-once snapshot is
// the "env not in cache key" false-positive class).
bool lse2_enabled() {
  const char *env = std::getenv("QD_ADSTACK_LSE2");
  return env != nullptr && std::string(env) == "1";
}

bool lse_verbose() {
  const char *env = std::getenv("QD_ADSTACK_LSE_VERBOSE");
  return env != nullptr && std::string(env) == "1";
}

// ---------------------------------------------------------------------------
// LSE-2 (QD_ADSTACK_LSE2): SSA relay for load-top sites that read back the
// value pushed by a dominating push (the "load-top 常为刚 push 值的立即回读"
// class, ~1.3k loads/world/launch on kinematics reverse per the A0 census).
// Intra-block, same invalidation discipline as CoalesceAdStackLoads
// (post_adjoint_cleanup.cpp):
//   * push(s, v)  -> top[s] = v        (a load-top that follows in the same
//                                       straight-line window returns v's exact
//                                       stored bits: f32/u1/i32 store+load is
//                                       a bitwise round trip on both backends)
//   * pop(s)      -> drop top[s]       (the top changes)
//   * acc-adj     -> keep              (writes the adjoint half only)
//   * containers  -> drop all          (a push hidden in an arm/loop body does
//                                       not dominate post-container reads -
//                                       the branch-bypass case of the identity
//                                       proof)
//   * load-top with return_ptr=true    -> skip (pointer identity, not value)
// The reverse-region adjoint wiring (AdStackAccAdjointStmt keyed by the
// stack) is untouched: only the forward-region heap re-read disappears.
// Works uniformly on scalar lane stacks and LSE-3 whole-tensor stacks (the
// relayed value is then the push's MatrixInit - a pure register gather).
// ---------------------------------------------------------------------------

class AdStackSSARelay : public BasicStmtVisitor {
 public:
  using BasicStmtVisitor::visit;

  AdStackSSARelay() {
    invoke_default_visitor = true;
    allow_undefined_visitor = true;
  }

  void visit(Block *block) override {
    std::unordered_map<Stmt *, Stmt *> top_value;
    std::vector<Stmt *> stmts;
    stmts.reserve(block->statements.size());
    for (auto &s : block->statements) {
      stmts.push_back(s.get());
    }
    for (Stmt *s : stmts) {
      if (auto *push = s->cast<AdStackPushStmt>()) {
        top_value[push->stack] = push->v;
      } else if (auto *pop = s->cast<AdStackPopStmt>()) {
        top_value.erase(pop->stack);
      } else if (s->cast<AdStackAccAdjointStmt>() != nullptr) {
        // Adjoint-half accumulation; the primal top is unchanged.
      } else if (auto *lt = s->cast<AdStackLoadTopStmt>()) {
        if (lt->return_ptr) {
          continue;
        }
        auto it = top_value.find(lt->stack);
        if (it != top_value.end()) {
          replace_all_usages_with(lt->parent, lt, it->second);
          modifier_.erase(lt);
          relayed_++;
        }
      } else if (s->is<IfStmt>() || s->is<RangeForStmt>() || s->is<StructForStmt>() || s->is<WhileStmt>()) {
        top_value.clear();
        s->accept(this);
      } else {
        s->accept(this);
      }
    }
  }

  static bool run(IRNode *root) {
    AdStackSSARelay pass;
    root->accept(&pass);
    const bool modified = pass.modifier_.modify_ir();
    QD_ASSERT(modified == (pass.relayed_ > 0));
    if (lse_verbose()) {
      std::fprintf(stderr, "[LSE2] relayed load-top sites=%d\n", pass.relayed_);
    }
    return modified;
  }

 private:
  DelayedIRModifier modifier_;
  int relayed_ = 0;
};

}  // namespace

bool adstack_ssa_relay(IRNode *root) {
  if (!lse2_enabled()) {
    return false;
  }
  return AdStackSSARelay::run(root);
}

}  // namespace quadrants::lang::irpass
