#pragma once

// M1 残差物化规划器 v0 — 骨架 + S1 规则表
// (素材-tensor-native-迁移评估.md §2.2 "唯一需新 AD 通道", §一百三十三.4)。
//
// 角色定位: tensor-AD 通道里 make_adjoint 的前置规划步。它对 pre-AD 前向 IR
// 做形态分类, 决定反向核的信息来源:
//
//   - kS1TensorRecompute: 无跨元素依赖的纯元素映射。反向 = make_adjoint 单语句
//     伴随公式 + BackupSSA 反向域重计算(从 args/loop-index 重算中间量), 保存集
//     为空 —— 不需要 adstack 历史, 也不需要残差 twin。这是本骨架已支持的
//     最简形态("稠密元素并行伴随")。
//   - kScalarStackFallback: 形态判为 S2+ (行结构/归约/动态界/树/while)。
//     v0 不生成这些形态, 回退既有标量通道(adstack 重放), QD_WARN 携带缺口
//     计数 —— 这就是"诚实缺口清单"机制: 规划器拒绝的原因即 M2+/M3 要补的
//     模板件。
//
// 五件套模板规则表(M0 手写核语义结构 → 生成规则 → v0 状态):
//
//   | 模板件 (M0 手写核, smooth.py) | 规划器规则(IR 形状) | 生成属主 | v0 |
//   |---|---|---|---|
//   | 1. collect-zero(输出槽伴随 = load .grad 入局部 bar, 槽写 0) | 所有形态通用: adjoint 槽零初始化+首读收集 | make_adjoint adjoint() 既有 | ✅(S1 已覆盖) |
//   | 2. 两笔父贡献(mul_quat u-bar 先, rot q-bar 后 —— 一槽多读者定序) | S4 树: 循环内对同槽跨迭代 RMW(parent 槽读改写) | 残差 twin + 层调度(未建) | ❌ 缺口 |
//   | 3. normalize-bar(div 先, length 后双笔) | S1: 元素内 unary 链, make_adjoint 公式直出 | make_adjoint 既有公式 | ✅ |
//   | 4. axis_angle-bar((−cbar·sin t)/2 ⊕ (sbar·cos t)/2) | 同上 | 同上 | ✅ |
//   | 5. qpos0 行广播归约(w%shape[0] 跨世界碰撞 → twin 暂存 + 专用归约核) | S2/S3: 广播散射归约(动态索引 store/atomic) | twin 暂存发射(未建) | ❌ 缺口 |
//
// S1 判定规则(v0, 保守; 对象 = 进 auto_diff 时的 pre-AD IR, 即 reverse_segments
// 与 regulate_tensor_typed_statements 之后):
//   (a) 无 WhileStmt(S4 while 步进);
//   (b) 无嵌套循环(某循环的祖先链上还有循环 —— 行/树/扫描类);
//   (c) 无跨迭代局部累加器(循环外定义的 alloca 在循环体内读+写 —— 需历史;
//       循环体内定义的 alloca 是每迭代临时量, 不设限);
//   (d) 前向体内无 AtomicOpStmt(S2/S3 scatter/累加, 需行分区前移;
//       注意伴随发射期的 .grad atomics 不在前向 IR, 不在本规则面内);
//   (e) 无循环内 continue/break 控制流(残缺信息类)。
// IfStmt(逐元素分支, 如 cdof 的关节类型分派)不设限 —— 每元素自走分支, 与
// 元素并行正交。
//
// 保存集接口(S3/S4 预留): ResidualPlan::saves 将承载 "中间量 → 全局 twin 槽
// (level,body,world) 布局" 决策 —— 与 eliminate_recomputable 的对偶(该 pass
// 决定什么可以不存, 规划器决定什么必须存)。v0 对 S1 恒空。

#include <string>
#include <vector>

#include "quadrants/ir/ir.h"
#include "quadrants/ir/statements.h"
#include "quadrants/ir/visitors.h"

namespace quadrants::lang::irpass::tn {

enum class FormDecision {
  kScalarStackFallback,  // 标量通道(既有 adstack 重放管线, 零行为差)
  kS1TensorRecompute,    // tensor 通道: stackless make_adjoint + 反向域重计算
};

struct ResidualPlan {
  FormDecision form = FormDecision::kScalarStackFallback;

  // 缺口计数(诚实缺口清单: 任一 >0 即回退原因)。
  int n_while_loops = 0;          // S4 while 步进形态
  int n_nested_loops = 0;         // S2-S4 行/树/扫描形态
  int n_loop_carried_locals = 0;  // 跨迭代局部累加器(需历史)
  int n_forward_atomics = 0;      // 前向 scatter/累加(S3 行分区前移件)
  int n_loop_control_flows = 0;   // 循环内 continue/break

  // S1 侧账(非缺口, 供 QD_INFO/探针对账)。
  int n_loops = 0;             // 循环总数(元素网格面)
  int n_branches = 0;          // IfStmt 数(逐元素分支, 允许)
  int n_tensor_allocas = 0;    // TensorType 局部槽(tensor 伴随 alloca 面)

  // 保存集(S3/S4 预留): 中间量 → twin 槽决策。S1 恒空(recompute-all)。
  struct SaveSetEntry {
    Stmt *primal = nullptr;  // 被物化的前向量
    DataType dtype;          // twin 槽 dtype
    std::string layout_note;  // 布局注记(如 "(level,body,world)")
  };
  std::vector<SaveSetEntry> saves;

  bool s1_feasible() const {
    return form == FormDecision::kS1TensorRecompute;
  }

  // 人类可读缺口清单(QD_WARN 用), 空串 = 无缺口(S1 可行)。
  std::string gap_summary() const;
};

namespace detail {

inline bool is_loop_stmt(Stmt *s) {
  return s->is<RangeForStmt>() || s->is<StructForStmt>() || s->is<WhileStmt>();
}

// alloca 是否定义于 block 内(含嵌套 block)—— "循环体内定义" = 每迭代临时量。
inline bool defined_in_block(Stmt *stmt, Block *block) {
  for (Block *b = stmt->parent; b != nullptr; b = b->parent_block()) {
    if (b == block) {
      return true;
    }
  }
  return false;
}

// 计划期 walker: BasicStmtVisitor 的容器访问不落入泛型 visit(Stmt*)(见
// basic_stmt_visitor.cpp —— 容器只做 preprocess+递归体), 循环/分支必须各自
// override 才能被计划器看见。叶子语句(atomic/alloca/控制流)走泛型 visit。
class PlanWalker : public BasicStmtVisitor {
 public:
  using BasicStmtVisitor::visit;

  int loop_depth = 0;
  ResidualPlan *plan;

  explicit PlanWalker(ResidualPlan *p) : plan(p) {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
  }

  void visit(Stmt *stmt) override {
    if (stmt->is<AtomicOpStmt>()) {
      plan->n_forward_atomics += 1;
    } else if (stmt->is<AllocaStmt>()) {
      if (stmt->ret_type.ptr_removed()->is<TensorType>()) {
        plan->n_tensor_allocas += 1;
      }
    } else if (stmt->is<ContinueStmt>() || stmt->is<WhileControlStmt>()) {
      if (loop_depth > 0) {
        plan->n_loop_control_flows += 1;
      }
    }
  }

  void count_loop_body(Block *body) {
    // 第一触分类(A65 同款思想, 程序序): 循环体内既读又写的"外部 alloca"即
    // 跨迭代状态; 体内定义的 alloca 是每迭代临时量。LocalLoad/LocalStore
    // 是叶子语句, 泛型 walker 可见。
    std::vector<Stmt *> stmts;
    {
      StmtCollector collector(&stmts, body);
      body->accept(&collector);
    }
    std::vector<Stmt *> ext_loads;
    std::vector<Stmt *> ext_stores;
    for (Stmt *s : stmts) {
      if (auto *ld = s->cast<LocalLoadStmt>()) {
        if (ld->src != nullptr && ld->src->is<AllocaStmt>() && !defined_in_block(ld->src, body)) {
          ext_loads.push_back(ld->src);
        }
      } else if (auto *st = s->cast<LocalStoreStmt>()) {
        if (st->dest != nullptr && st->dest->is<AllocaStmt>() && !defined_in_block(st->dest, body)) {
          ext_stores.push_back(st->dest);
        }
      }
    }
    for (Stmt *ld : ext_loads) {
      for (Stmt *st : ext_stores) {
        if (ld == st) {
          plan->n_loop_carried_locals += 1;
          break;
        }
      }
    }
  }

  void visit(RangeForStmt *for_stmt) override {
    enter_loop(for_stmt);
    for_stmt->body->accept(this);
    exit_loop(for_stmt);
  }

  void visit(StructForStmt *for_stmt) override {
    enter_loop(for_stmt);
    for_stmt->body->accept(this);
    exit_loop(for_stmt);
  }

  void visit(WhileStmt *stmt) override {
    enter_loop(stmt);
    plan->n_while_loops += 1;
    stmt->body->accept(this);
    exit_loop(stmt);
  }

  void visit(IfStmt *if_stmt) override {
    plan->n_branches += 1;
    if (if_stmt->true_statements)
      if_stmt->true_statements->accept(this);
    if (if_stmt->false_statements)
      if_stmt->false_statements->accept(this);
  }

 private:
  void enter_loop(Stmt *loop) {
    plan->n_loops += 1;
    if (loop_depth > 0) {
      plan->n_nested_loops += 1;
    }
    loop_depth += 1;
    count_loop_body(loop_body_of(loop));
  }
  void exit_loop(Stmt *) {
    loop_depth -= 1;
  }

  static Block *loop_body_of(Stmt *loop) {
    if (auto *rf = loop->cast<RangeForStmt>())
      return rf->body.get();
    if (auto *sf = loop->cast<StructForStmt>())
      return sf->body.get();
    if (auto *wf = loop->cast<WhileStmt>())
      return wf->body.get();
    return nullptr;
  }

  // 叶子收集器(体扫描用; 不含容器 —— LocalLoad/LocalStore/控制流是叶子)。
  class StmtCollector : public BasicStmtVisitor {
   public:
    using BasicStmtVisitor::visit;
    std::vector<Stmt *> *out;
    explicit StmtCollector(std::vector<Stmt *> *o, Block *) : out(o) {
      allow_undefined_visitor = true;
    }
    void visit(Stmt *stmt) override {
      out->push_back(stmt);
    }
  };
};

}  // namespace detail

// 对 pre-AD 根 IR(进 auto_diff 时的形态)做残差物化规划。纯函数、无 IR 变更。
inline ResidualPlan plan_residual_materialization(IRNode *root) {
  ResidualPlan plan;
  detail::PlanWalker walker(&plan);
  root->accept(&walker);
  const bool clean = plan.n_while_loops == 0 && plan.n_nested_loops == 0 &&
                     plan.n_loop_carried_locals == 0 && plan.n_forward_atomics == 0 &&
                     plan.n_loop_control_flows == 0;
  if (clean) {
    plan.form = FormDecision::kS1TensorRecompute;
  }
  return plan;
}

inline std::string ResidualPlan::gap_summary() const {
  if (s1_feasible()) {
    return "";
  }
  std::string out;
  auto append = [&out](const char *what, int n) {
    if (n > 0) {
      if (!out.empty()) {
        out += "; ";
      }
      out += std::string(what) + " x" + std::to_string(n);
    }
  };
  append("while-loops(S4)", n_while_loops);
  append("nested-loops(S2+)", n_nested_loops);
  append("loop-carried-locals(history)", n_loop_carried_locals);
  append("forward-atomics(S3)", n_forward_atomics);
  append("loop-control-flow", n_loop_control_flows);
  return out;
}

}  // namespace quadrants::lang::irpass::tn
