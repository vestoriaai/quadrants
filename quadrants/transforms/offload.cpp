#include "quadrants/ir/ir.h"
#include "quadrants/ir/statements.h"
#include "quadrants/ir/transforms.h"
#include "quadrants/ir/analysis.h"
#include "quadrants/ir/visitors.h"
#include "quadrants/ir/type_utils.h"
#include "quadrants/program/program.h"

#include <algorithm>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace quadrants::lang {

namespace irpass {
namespace {
// perf/seg-grid-const (QD_SEG_GRID_CONST, default ON): a range-for whose end is
// a scalar integer kernel argument (`for t in range(__total: int)`, the
// segmented-copy / zero-fill launcher pattern) no longer routes the bound
// through the global-tmp device roundtrip (prep serial task stores the arg to
// gtmp; the range task reads it back through a volatile device load). Scalar
// int ArgLoad leaves are accepted as "demotable", so the offloader clones the
// end expression into the range task and the SPIR-V codegen re-materializes it
// from the launch args buffer directly (constant address space, uniform). The
// prep serial task becomes empty and is erased by simplify. Numerics are
// bitwise identical: the same value bounds the same loop, only its transport
// changes. QD_SEG_GRID_CONST=0 restores the gtmp roundtrip.
bool seg_grid_const_enabled() {
  static const bool enabled = [] {
    const char *env = std::getenv("QD_SEG_GRID_CONST");
    return !(env != nullptr && std::string(env) == "0");
  }();
  return enabled;
}

bool cuda_demote_end_enabled() {
  // K1 修复(2026-12-04, cuda-bringup 线)+ F7 完成件(同日): demotion 曾因
  // 发射侧消费方缺失(12-01 遗失件三号)而默认 OFF 休眠 — F7 重实现两半后
  // 恢复默认 ON: (a) 内核 prologue 半 = get_range_for_bounds 的 end_stmt 分支
  // (codegen_llvm.cpp, 克隆表达式在任务前导直求); (b) launcher 半 =
  // eval_range_bound_ops(range_bound RPN 主机求值 → 紧凑 grid_dim + 空区间
  // 跳过 + adstack 堆行数修正, kernel_launcher.cpp)。
  // A/B 记录: 消费方缺失时 demote-ON = 全设备写静默失效(K1); 两半落地后
  // demote-ON 恢复 §21.13 收益(166→84 launches/step)。
  static const bool enabled = [] {
    const char *env = std::getenv("QD_CUDA_DEMOTE_END");
    return !(env != nullptr && std::string(env) == "0");
  }();
  return enabled;
}

// Restrict CUDA end_stmt demotion to pure integer expressions that both LLVM
// outer-function codegen and the host CUDA launcher can evaluate without any
// device global-tmp roundtrip or DtoH sync.
bool cuda_demotable_range_end(Stmt *stmt) {
  if (!stmt || !cuda_demote_end_enabled())
    return false;
  if (auto *c = stmt->cast<ConstStmt>()) {
    return is_integral(c->ret_type);
  }
  if (auto *arg = stmt->cast<ArgLoadStmt>()) {
    return !arg->is_ptr && arg->create_load && arg->arg_id.size() == 1 && is_integral(arg->ret_type);
  }
  if (auto *sh = stmt->cast<ExternalTensorShapeAlongAxisStmt>()) {
    return sh->arg_id.size() == 1;
  }
  if (auto *un = stmt->cast<UnaryOpStmt>()) {
    if (un->is_cast() && un->op_type == UnaryOpType::cast_value && is_integral(un->ret_type) &&
        is_integral(un->operand->ret_type)) {
      return cuda_demotable_range_end(un->operand);
    }
    return false;
  }
  if (auto *bin = stmt->cast<BinaryOpStmt>()) {
    if (!is_integral(bin->ret_type))
      return false;
    switch (bin->op_type) {
      case BinaryOpType::mul:
      case BinaryOpType::add:
      case BinaryOpType::sub:
      case BinaryOpType::max:
      case BinaryOpType::min:
      case BinaryOpType::bit_shl:
      case BinaryOpType::bit_shr:
      case BinaryOpType::bit_sar:
      case BinaryOpType::bit_and:
      case BinaryOpType::bit_or:
      case BinaryOpType::div:
      case BinaryOpType::floordiv:
      case BinaryOpType::mod:
        return cuda_demotable_range_end(bin->lhs) && cuda_demotable_range_end(bin->rhs);
      default:
        return false;
    }
  }
  return false;
}

bool demotable_axis_load(Stmt *stmt) {
  // Stmt involving simple arithmetic of ExternalTensorShapeAlongAxisStmt
  // shouldn't be saved in global tmp, just clone them to each shader
  // separately.
  if (stmt->is<GlobalLoadStmt>())
    return false;
  int n_op = stmt->num_operands();
  if (n_op == 0) {
    if (stmt->is<ExternalTensorShapeAlongAxisStmt>() || stmt->is<ConstStmt>())
      return true;
    // perf/seg-grid-const: scalar integer kernel arguments are launch-args
    // buffer reads in the shader, so the same "no gtmp roundtrip" treatment
    // applies. Pointer args (and degenerate no-load argloads) are excluded.
    if (seg_grid_const_enabled()) {
      if (auto *arg = stmt->cast<ArgLoadStmt>()) {
        if (!arg->is_ptr && arg->create_load && arg->arg_id.size() == 1 &&
            is_integral(arg->ret_type))
          return true;
      }
    }
    return false;
  }
  for (int i = 0; i < n_op; i++) {
    auto op = stmt->operand(i);
    if (!demotable_axis_load(op))
      return false;
  }
  return true;
}
class SquashPtrOffset : public IRVisitor {
 public:
  SquashPtrOffset() {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
  }
  void visit(Stmt *stmt) override {
    top_level_ptr_ = stmt;
  }
  void visit(MatrixPtrStmt *stmt) override {
    stmt->origin->accept(this);
  }
  static Stmt *run(Stmt *root) {
    SquashPtrOffset v;
    root->accept(&v);
    return v.top_level_ptr_;
  }

 private:
  Stmt *top_level_ptr_ = nullptr;
};

// Offloaded local variables to its offset in the global tmps memory.
using StmtToOffsetMap = std::unordered_map<const Stmt *, std::size_t>;

struct OffloadedRanges {
  using Map = std::unordered_map<const OffloadedStmt *, Stmt *>;
  Map begin_stmts;
  Map end_stmts;
};

// [guard-blockdim-nested §165d, 2026-12-11] The offloader promotes ONLY kernel-top-level
// RangeForStmts into block-parallel offloaded tasks; everything else (a runtime `if`/`while`
// at the kernel top level, and its whole subtree) is demoted into a 1x1 serial task. A
// `qd.loop_config(block_dim=N)` range-for sitting under such runtime control flow therefore
// loses its block-parallel semantics silently: the loop body runs inside a single-thread task
// where `block.SharedArray` / `block.sync` / subgroup primitives are unimplementable, which on
// CUDA produced wrong results (observed as corrupted radix-sort scatter destinations) and, when
// the corrupted destination index went far enough out of bounds, CUDA_ERROR_ILLEGAL_ADDRESS.
// This guard turns that silent miscompile into a loud, named compile error. `pushed` is the
// statement being demoted: it is excluded from the scan so a *top-level* strictly-serialized
// loop that happens to carry a block_dim keeps its existing (documented) serial behaviour.
class DemotedBlockDimForFinder : public BasicStmtVisitor {
 public:
  using BasicStmtVisitor::visit;

  explicit DemotedBlockDimForFinder(const Stmt *pushed) : pushed_(pushed) {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
  }

  void visit(RangeForStmt *for_stmt) override {
    if (found_ == nullptr && (const Stmt *)for_stmt != pushed_ && !for_stmt->strictly_serialized &&
        for_stmt->block_dim > 0) {
      found_ = for_stmt;
      return;
    }
    // Keep descending: a matching loop may sit arbitrarily deep (if-in-while, for-in-for...).
    BasicStmtVisitor::visit(for_stmt);
  }

  RangeForStmt *result() const {
    return found_;
  }

 private:
  const Stmt *pushed_;
  RangeForStmt *found_ = nullptr;
};

// NOTE: `irpass::analysis::gather_statements` cannot be used for this scan — its generic visitor
// dispatch hands RangeForStmt (and every other container statement) to
// `BasicStmtVisitor::visit(RangeForStmt)`, which descends into the body WITHOUT letting the
// search predicate see the loop node itself, so loop nodes are invisible to it.
static void error_on_demoted_block_dim_for(Stmt *pushed, const Kernel *kernel) {
  DemotedBlockDimForFinder finder(pushed);
  pushed->accept(&finder);
  if (auto *rf = finder.result()) {
    QD_ERROR(
        "kernel `{}`: a qd.loop_config(block_dim={}) range-for ({}) is nested under runtime "
        "control flow (if/while/for) instead of sitting at the kernel top level. Only "
        "kernel-top-level range-fors become block-parallel offloaded tasks; this loop would be "
        "silently demoted into a 1-thread serial task where block-tier semantics (SharedArray / "
        "block.sync / subgroup primitives) are unimplementable - producing wrong results on GPU. "
        "Hoist the loop to the kernel top level (e.g. pick the loop variant on the host side "
        "instead of branching inside the kernel).",
        kernel->name, rf->block_dim, rf->name());
  }
}

// Break kernel into multiple parts and emit struct for listgens
// For GPU backends this pass also determines the grid dim and block dims
class Offloader {
 public:
  static OffloadedRanges run(IRNode *root, const CompileConfig &config) {
    OffloadedRanges offloaded_ranges;

    auto root_block = dynamic_cast<Block *>(root);
    auto root_statements = std::move(root_block->statements);
    root_block->statements.clear();
    const auto arch = config.arch;
    Kernel *kernel = dynamic_cast<Kernel *>(root_block->parent_callable());
    QD_ASSERT(kernel);
    auto pending_serial_statements = Stmt::make_typed<OffloadedStmt>(OffloadedStmt::TaskType::serial, arch, kernel);
    pending_serial_statements->grid_dim = 1;
    pending_serial_statements->block_dim = 1;

    // `bucket_tag` is the graph-region (graph_do_while level + stream_parallel group) of the *side-effecting*
    // statement(s) currently buffered in `pending_serial_statements`; `bucket_has_side_effect` records whether any such
    // statement is present. A flushed serial task that carries real side effects is tagged with the region the work was
    // *written* at -- read from the statement's own `region_tag` (stamped at frontend build, propagated through
    // lowering) -- rather than borrowing the level of whatever for-loop happens to trigger the flush. This is what lets
    // a bare statement / an inlined `@qd.func` body run at the graph_do_while level it was written at (run-once at the
    // kernel top level, every iteration inside a loop) instead of being silently swept into the wrong loop level (issue
    // #744).
    //
    // Pure (side-effect-free) buffered statements -- shared constants and for-loop bound/listgen computations that CSE
    // / LICM hoist to the kernel root -- are deliberately NOT tagged from their own `region_tag`: hoisting leaves that
    // tag stale (it still names the loop body the value was first written in, even though the value now lives outside
    // all loops, and one hoisted value may be shared by loops at several different levels). A pure-only bucket instead
    // borrows the region of the for-loop that triggers its flush (the original offloader behaviour, passed in as
    // `fallback_tag`). That keeps a loop-invariant helper computation contiguous with -- and at the same level as --
    // the loop that consumes it, which the host-side graph_do_while driver requires (it rebuilds the loop nesting from
    // a flat, contiguity-assuming task list, so a stray top-level task wedged inside a loop body's run would split the
    // body and the loop counter would never decrement). Running such a value once per loop iteration is harmless
    // because it is loop-invariant by construction.
    //
    // SIDE-EFFECTING serial buckets carry their own real `checkpoint_id` (so a bare store inside a qd.checkpoint gates
    // / skips on resume exactly like a range-for in that checkpoint). The PURE-only `fallback_tag` deliberately
    // defaults to checkpoint_id = -1 ("always-run") so a hoisted loop bound / shared constant a later task reads is
    // never gated away on a `resume(from_checkpoint=...)` launch.
    GraphRegionTag bucket_tag;
    bool bucket_has_side_effect = false;
    auto assemble_serial_statements = [&](GraphRegionTag fallback_tag = GraphRegionTag{}) {
      if (!pending_serial_statements->body->statements.empty()) {
        const GraphRegionTag tag = bucket_has_side_effect ? bucket_tag : fallback_tag;
        pending_serial_statements->graph_do_while_level_id = tag.graph_do_while_level_id;
        pending_serial_statements->stream_parallel_group_id = tag.stream_parallel_group_id;
        pending_serial_statements->graph_parallel_region_id = tag.graph_parallel_region_id;
        pending_serial_statements->checkpoint_id = tag.checkpoint_id;
        root_block->insert(std::move(pending_serial_statements));
        pending_serial_statements = Stmt::make_typed<OffloadedStmt>(OffloadedStmt::TaskType::serial, arch, kernel);
        pending_serial_statements->grid_dim = 1;
        pending_serial_statements->block_dim = 1;
        bucket_has_side_effect = false;
        bucket_tag = GraphRegionTag{};
      }
    };

    // Buffer a serial (non-for) statement. Only side-effecting statements with a *trusted* (non-default)
    // region_tag drive the bucket's region: if such a statement belongs to a different region than the
    // side effects already buffered, flush first so a serial task never mixes two regions' observable
    // writes.
    //
    // Statements without a trusted region tag never force a flush and never change the bucket's region:
    //   - PURE stmts -- shared constants and for-loop bound/listgen computations -- still ride along
    //     because their own tag is stale after CSE/LICM hoists them (see the note above).
    //   - SIDE-EFFECTING stmts with a default tag are stmts created by later compiler passes that don't
    //     go through ASTBuilder::insert or the region-propagating insert_before_me / replace_with
    //     helpers (e.g. legacy IR-builder paths inside individual passes). Treating them as
    //     bucket-region-setting would shatter big kernels into hundreds of one-stmt OffloadedStmts as
    //     they interleave with properly-tagged real stmts, and on Blackwell the driver's per-module
    //     cuModuleLoadDataEx then scales catastrophically (>20min for Genesis's rigid solver kernel).
    //     Letting them inherit the surrounding bucket region is the safe fallback -- they were going to
    //     run at that level under the pre-#744 offloader anyway.
    auto push_serial_statement = [&](std::unique_ptr<Stmt> &&serial_stmt) {
      // `is_set` distinguishes "stamped at a known program point" from "still at the struct default
      // because no one touched it" -- see GraphRegionTag's comment in ir.h. A bare top-level stmt
      // legitimately has graph_do_while_level_id=-1 (matching the struct default), so checking
      // `region_tag != GraphRegionTag{}` would wrongly demote it to untrustworthy.
      if (serial_stmt->has_global_side_effect() && serial_stmt->region_tag.is_set) {
        if (bucket_has_side_effect && serial_stmt->region_tag != bucket_tag) {
          assemble_serial_statements();
        }
        if (!bucket_has_side_effect) {
          bucket_tag = serial_stmt->region_tag;
          bucket_has_side_effect = true;
        }
      }
      pending_serial_statements->body->insert(std::move(serial_stmt));
    };

    for (int i = 0; i < (int)root_statements.size(); i++) {
      auto &stmt = root_statements[i];
      // Note that stmt->parent is root_block, which doesn't contain stmt now.
      if (auto s = stmt->cast<RangeForStmt>(); s && !s->strictly_serialized) {
        GraphRegionTag pre_for_tag{s->graph_do_while_level_id, s->stream_parallel_group_id};
        pre_for_tag.graph_parallel_region_id = s->graph_parallel_region_id;
        assemble_serial_statements(pre_for_tag);
        auto offloaded = Stmt::make_typed<OffloadedStmt>(OffloadedStmt::TaskType::range_for, arch, kernel);
        // offloaded->body is an empty block now.
        offloaded->grid_dim = config.saturating_grid_dim;
        if (s->block_dim == 0) {
          // M120: kernel-level default from qd.kernel(block_dim=...) wins over
          // the Program default when set (explicit loop_config(block_dim=)
          // already landed in s->block_dim and keeps priority).
          const auto &kopts = kernel->compile_options;
          offloaded->block_dim = kopts.block_dim.value_or(Program::default_block_dim(config));
        } else {
          offloaded->block_dim = s->block_dim;
        }
        if (auto val = s->begin->cast<ConstStmt>()) {
          offloaded->const_begin = true;
          offloaded->begin_value = val->val.val_int32();
        } else {
          offloaded_ranges.begin_stmts.insert(std::make_pair(offloaded.get(), s->begin));
        }

        if (auto val = s->end->cast<ConstStmt>()) {
          offloaded->const_end = true;
          offloaded->end_value = val->val.val_int32();
        } else {
          if (((arch == Arch::vulkan || arch == Arch::metal) && demotable_axis_load(s->end)) ||
              (arch == Arch::cuda && cuda_demotable_range_end(s->end))) {
            // TODO: We need to update codegen for each backend gradually
            auto end_copy = s->end->clone();
            offloaded->end_stmt = end_copy.get();
            offloaded->body->insert(std::move(end_copy));
          }
          offloaded_ranges.end_stmts.insert(std::make_pair(offloaded.get(), s->end));
        }

        offloaded->num_cpu_threads = std::min(s->num_cpu_threads, config.cpu_max_num_threads);
        replace_all_usages_with(s, s, offloaded.get());
        for (int j = 0; j < (int)s->body->statements.size(); j++) {
          offloaded->body->insert(std::move(s->body->statements[j]));
        }
        offloaded->range_hint = s->range_hint;
        offloaded->stream_parallel_group_id = s->stream_parallel_group_id;
        offloaded->graph_parallel_region_id = s->graph_parallel_region_id;
        offloaded->graph_do_while_level_id = s->graph_do_while_level_id;
        offloaded->checkpoint_id = s->checkpoint_id;
        offloaded->loop_name = s->loop_name;
        root_block->insert(std::move(offloaded));
      } else if (auto st = stmt->cast<StructForStmt>()) {
        GraphRegionTag pre_for_tag{st->graph_do_while_level_id, st->stream_parallel_group_id};
        pre_for_tag.graph_parallel_region_id = st->graph_parallel_region_id;
        assemble_serial_statements(pre_for_tag);
        emit_struct_for(st, root_block, config, st->mem_access_opt);
      } else if (auto st = stmt->cast<MeshForStmt>()) {
        assemble_serial_statements(GraphRegionTag{st->graph_do_while_level_id, /*group=*/0});
        auto offloaded = Stmt::make_typed<OffloadedStmt>(OffloadedStmt::TaskType::mesh_for, arch, kernel);
        offloaded->grid_dim = config.saturating_grid_dim;
        if (st->block_dim == 0) {
          offloaded->block_dim = Program::default_block_dim(config);
        } else {
          offloaded->block_dim = st->block_dim;
        }
        offloaded->num_cpu_threads = std::min(st->num_cpu_threads, config.cpu_max_num_threads);
        replace_all_usages_with(st, st, offloaded.get());
        for (int j = 0; j < (int)st->body->statements.size(); j++) {
          offloaded->body->insert(std::move(st->body->statements[j]));
        }
        offloaded->mesh = st->mesh;
        offloaded->major_from_type = std::move(st->major_from_type);
        offloaded->major_to_types = std::move(st->major_to_types);
        offloaded->minor_relation_types = std::move(st->minor_relation_types);
        offloaded->mem_access_opt = st->mem_access_opt;
        offloaded->graph_do_while_level_id = st->graph_do_while_level_id;
        root_block->insert(std::move(offloaded));
      } else {
        // [guard-blockdim-nested §165d] see error_on_demoted_block_dim_for above
        error_on_demoted_block_dim_for(stmt.get(), kernel);
        push_serial_statement(std::move(stmt));
      }
    }
    assemble_serial_statements();
      {
    static const bool dump_offload = std::getenv("QD_DUMP_OFFLOAD") != nullptr;
    if (dump_offload) {
      const Kernel *dbg_kernel = dynamic_cast<Kernel *>(root_block->parent_callable());
      std::fprintf(stderr, "[offload] kernel=%s\n",
                   dbg_kernel ? dbg_kernel->name.c_str() : "<anon>");
      int _i = 0;
      for (auto &it : root_block->statements) {
        auto *s = it->cast<OffloadedStmt>();
        if (s == nullptr) continue;
        std::fprintf(stderr, "  [offload] task %d: type=%s stmts=%zu grid=%u block=%u\n", _i,
                     s->task_name().c_str(), s->body->statements.size(), s->grid_dim, s->block_dim);
        ++_i;
      }
    }
  }
return offloaded_ranges;
  }

 private:
  static void emit_struct_for(StructForStmt *for_stmt,
                              Block *root_block,
                              const CompileConfig &config,
                              const MemoryAccessOptions &mem_access_opt) {
    auto leaf = for_stmt->snode;
    // make a list of nodes, from the leaf block (instead of 'place') to root
    std::vector<SNode *> path;
    // leaf is the place (scalar)
    // leaf->parent is the leaf block
    // so listgen should be invoked from the root to leaf->parent
    for (auto p = leaf; p; p = p->parent) {
      path.push_back(p);
    }
    std::reverse(path.begin(), path.end());

    // If |demotable| is true, this will later be demoting into a range-for
    // task, so we don't need to generate clear/listgen tasks.
    const bool demotable = (leaf->is_path_all_dense && config.demote_dense_struct_fors);
    const auto arch = config.arch;
    Kernel *kernel = dynamic_cast<Kernel *>(root_block->parent_callable());
    QD_ASSERT(kernel);
    if (!demotable) {
      for (int i = 1; i < path.size(); i++) {
        auto snode_child = path[i];
        if (snode_child->type == SNodeType::quant_array && for_stmt->is_bit_vectorized) {
          QD_ASSERT(i == path.size() - 1);
          continue;
        }
        auto offloaded_clear_list = Stmt::make_typed<OffloadedStmt>(OffloadedStmt::TaskType::serial, arch, kernel);
        offloaded_clear_list->body->insert(Stmt::make<ClearListStmt>(snode_child));
        offloaded_clear_list->grid_dim = 1;
        offloaded_clear_list->block_dim = 1;
        offloaded_clear_list->graph_do_while_level_id = for_stmt->graph_do_while_level_id;
        // Intentionally do not set offloaded_clear_list->snode, so that there
        // is nothing special about this task, which could otherwise cause
        // problems when fused with other serial tasks.
        root_block->insert(std::move(offloaded_clear_list));
        auto offloaded_listgen = Stmt::make_typed<OffloadedStmt>(OffloadedStmt::TaskType::listgen, arch, kernel);
        offloaded_listgen->snode = snode_child;
        offloaded_listgen->graph_do_while_level_id = for_stmt->graph_do_while_level_id;
        offloaded_listgen->grid_dim = config.saturating_grid_dim;
        offloaded_listgen->block_dim = std::min(
            snode_child->max_num_elements(), (int64)std::min(Program::default_block_dim(config), config.max_block_dim));
        root_block->insert(std::move(offloaded_listgen));
      }
    }

    auto offloaded_struct_for = Stmt::make_typed<OffloadedStmt>(OffloadedStmt::TaskType::struct_for, arch, kernel);

    offloaded_struct_for->index_offsets = for_stmt->index_offsets;

    offloaded_struct_for->grid_dim = config.saturating_grid_dim;

    const auto snode_num_elements = for_stmt->snode->max_num_elements();
    if (for_stmt->block_dim == 0) {
      // adaptive
      offloaded_struct_for->block_dim = std::min(snode_num_elements, (int64)config.default_gpu_block_dim);
    } else {
      if (for_stmt->block_dim > snode_num_elements) {
        QD_WARN(
            "Specified block dim {} is bigger than SNode element size {}. "
            "Clipping.\n{}",
            for_stmt->block_dim, snode_num_elements, for_stmt->get_tb());
        offloaded_struct_for->block_dim = snode_num_elements;
      } else {
        offloaded_struct_for->block_dim = for_stmt->block_dim;
      }
    }

    replace_all_usages_with(for_stmt, for_stmt, offloaded_struct_for.get());

    for (int i = 0; i < (int)for_stmt->body->statements.size(); i++) {
      offloaded_struct_for->body->insert(std::move(for_stmt->body->statements[i]));
    }

    offloaded_struct_for->snode = for_stmt->snode;
    offloaded_struct_for->is_bit_vectorized = for_stmt->is_bit_vectorized;
    offloaded_struct_for->num_cpu_threads = std::min(for_stmt->num_cpu_threads, config.cpu_max_num_threads);
    offloaded_struct_for->mem_access_opt = mem_access_opt;
    offloaded_struct_for->stream_parallel_group_id = for_stmt->stream_parallel_group_id;
    offloaded_struct_for->graph_parallel_region_id = for_stmt->graph_parallel_region_id;
    offloaded_struct_for->graph_do_while_level_id = for_stmt->graph_do_while_level_id;
    offloaded_struct_for->checkpoint_id = for_stmt->checkpoint_id;
    offloaded_struct_for->loop_name = for_stmt->loop_name;

    root_block->insert(std::move(offloaded_struct_for));
  }
};

// Build a mapping from all statements to its containing OffloadedStmt
class StmtToOffloaded : public BasicStmtVisitor {
 private:
  StmtToOffloaded() {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
    current_offloaded_ = nullptr;
  }

 public:
  void visit(OffloadedStmt *stmt) override {
    current_offloaded_ = stmt;
    stmt_to_offloaded_[stmt] = current_offloaded_;
    if (stmt->body)
      stmt->body->accept(this);
    current_offloaded_ = nullptr;
  }

  void visit(Stmt *stmt) override {
    if (current_offloaded_ != nullptr) {
      // inside a offloaded stmt, record its belonging offloaded_stmt
      stmt_to_offloaded_[stmt] = current_offloaded_;
    }
  }

  void preprocess_container_stmt(Stmt *stmt) override {
    if (current_offloaded_ != nullptr) {
      // inside a offloaded stmt, record its belonging offloaded_stmt
      stmt_to_offloaded_[stmt] = current_offloaded_;
    }
  }

 public:
  static std::unordered_map<Stmt *, Stmt *> run(IRNode *ir) {
    StmtToOffloaded pass;
    ir->accept(&pass);
    return pass.stmt_to_offloaded_;
  }

 private:
  using BasicStmtVisitor::visit;

  // Local variables to its containing offloaded statement
  std::unordered_map<Stmt *, Stmt *> stmt_to_offloaded_;

  Stmt *current_offloaded_;
};

/*
After offloading, some local variables/instructions are accessed across
offloaded blocks. This pass promote these local values into global variables.

Steps:
  1. IdentifyValuesUsedInOtherOffloads
  2. PromoteIntermediateToGlobalTmp
  3. FixCrossOffloadReferences
*/

// Traverse offloaded blocks to identify out-of-offload local LD/ST and
// statement references
class IdentifyValuesUsedInOtherOffloads : public BasicStmtVisitor {
  using BasicStmtVisitor::visit;

 private:
  IdentifyValuesUsedInOtherOffloads(const CompileConfig &config,
                                    const std::unordered_map<Stmt *, Stmt *> &stmt_to_offloaded,
                                    OffloadedRanges *offloaded_ranges)
      : config_(config), stmt_to_offloaded_(stmt_to_offloaded), offloaded_ranges_(offloaded_ranges) {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
    current_offloaded_ = nullptr;
    global_offset_ = 0;
  }

  std::size_t allocate_global(DataType type) {
    auto ret = global_offset_;
    if (type->is<TensorType>()) {
      auto tensor_type = type->cast<TensorType>();
      global_offset_ += tensor_type->get_num_elements() * data_type_size(tensor_type->get_element_type());
      // TODO: do we need to align this?
    } else {
      std::size_t type_size = data_type_size(type);
      // align global_offset to a multiple of type_size
      // Note that SPIR-V requires at least 4 byte alignment
      // TODO: is this a theoretical constraint of SPIR-V, or is this a
      // bug/feature of our SPIR-V codegen?
      // Potentially relevant doc:
      // https://vulkan.lunarg.com/doc/view/1.4.304.1/windows/antora/spec/latest/appendices/spirvenv.html
      type_size = std::max(type_size, (std::size_t)4);
      global_offset_ = ((global_offset_ + type_size - 1) / type_size) * type_size;
      ret = global_offset_;
      global_offset_ += type_size;
    }
    QD_ASSERT(global_offset_ < quadrants_global_tmp_buffer_size);
    return ret;
  }

 public:
  void visit(OffloadedStmt *stmt) override {
    current_offloaded_ = stmt;
    if (auto begin = offloaded_ranges_->begin_stmts.find(stmt); begin != offloaded_ranges_->begin_stmts.end()) {
      test_and_allocate(begin->second);
    }
    if (auto end = offloaded_ranges_->end_stmts.find(stmt); end != offloaded_ranges_->end_stmts.end()) {
      test_and_allocate(end->second);
    }
    if (stmt->body)
      stmt->body->accept(this);
    current_offloaded_ = nullptr;
  }

  void visit(AllocaStmt *stmt) override {
    QD_ASSERT(current_offloaded_);
  }

  void test_and_allocate(Stmt *stmt) {
    if (stmt == nullptr)
      return;
    if (stmt_to_offloaded_[stmt] == current_offloaded_)
      return;
    // Directly insert copies of ConstStmts later
    if (stmt->is<ConstStmt>())
      return;
    auto top_level_ptr = SquashPtrOffset::run(stmt);
    // We don't support storing a pointer for now.
    if (top_level_ptr->is<GlobalPtrStmt>() || stmt->is<ExternalPtrStmt>() ||
        (stmt->is<ArgLoadStmt>() && (stmt->as<ArgLoadStmt>()->is_ptr || !stmt->as<ArgLoadStmt>()->create_load)))
      return;
    if ((config_.arch == Arch::vulkan || config_.arch == Arch::metal) && demotable_axis_load(stmt))
      return;
    if (config_.arch == Arch::cuda && cuda_demotable_range_end(stmt))
      return;
    // Not yet allocated
    if (local_to_global_.find(top_level_ptr) == local_to_global_.end()) {
      local_to_global_[top_level_ptr] = allocate_global(top_level_ptr->ret_type);
    }
  }

  void generic_visit(Stmt *stmt) {
    int n_op = stmt->num_operands();
    for (int i = 0; i < n_op; i++) {
      auto op = stmt->operand(i);
      test_and_allocate(op);
    }
  }

  void preprocess_container_stmt(Stmt *stmt) override {
    generic_visit(stmt);
  }

  void visit(Stmt *stmt) override {
    generic_visit(stmt);
  }

  static StmtToOffsetMap run(IRNode *root,
                             const CompileConfig &config,
                             const std::unordered_map<Stmt *, Stmt *> &stmt_to_offloaded,
                             OffloadedRanges *offloaded_ranges) {
    IdentifyValuesUsedInOtherOffloads pass(config, stmt_to_offloaded, offloaded_ranges);
    root->accept(&pass);
    return pass.local_to_global_;
  }

 private:
  CompileConfig config_;
  std::unordered_map<Stmt *, Stmt *> stmt_to_offloaded_;
  OffloadedRanges *const offloaded_ranges_;
  // Local variables to global temporary offsets (in bytes)
  StmtToOffsetMap local_to_global_;
  Stmt *current_offloaded_;
  std::size_t global_offset_;
};

// Store intermediate values to globals so that statements in later offloaded
// statement can load
class PromoteIntermediateToGlobalTmp : public BasicStmtVisitor {
  using BasicStmtVisitor::visit;

 private:
  explicit PromoteIntermediateToGlobalTmp(const StmtToOffsetMap *local_to_global_offset)
      : local_to_global_offset_(*local_to_global_offset) {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
  }

 public:
  void visit(Stmt *stmt) override {
    if (!stmt->is<AllocaStmt>() && local_to_global_offset_.find(stmt) != local_to_global_offset_.end() &&
        stored_to_global_.find(stmt) == stored_to_global_.end()) {
      stored_to_global_.insert(stmt);
      auto offset = local_to_global_offset_.at(stmt);
      auto ptr = stmt->insert_after_me(Stmt::make<GlobalTemporaryStmt>(offset, stmt->ret_type));
      ptr->insert_after_me(Stmt::make<GlobalStoreStmt>(ptr, stmt));
    }
  }

  static void run(IRNode *root, const StmtToOffsetMap *local_to_global_offset) {
    PromoteIntermediateToGlobalTmp pass(local_to_global_offset);
    root->accept(&pass);
  }

 private:
  const StmtToOffsetMap &local_to_global_offset_;
  std::set<Stmt *> stored_to_global_;
};

class FixCrossOffloadReferences : public BasicStmtVisitor {
  using BasicStmtVisitor::visit;

 private:
  FixCrossOffloadReferences(const CompileConfig &config,
                            const StmtToOffsetMap *local_to_global_offset,
                            std::unordered_map<Stmt *, Stmt *> &stmt_to_offloaded,
                            OffloadedRanges *offloaded_ranges)
      : config_(config),
        local_to_global_offset_(*local_to_global_offset),
        stmt_to_offloaded_(stmt_to_offloaded),
        offloaded_ranges_(offloaded_ranges) {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
  }

  void visit(OffloadedStmt *stmt) override {
    if (stmt->body)
      stmt->body->accept(this);
    if (stmt->task_type == OffloadedStmt::TaskType::range_for) {
      if (!stmt->const_begin) {
        QD_ASSERT(offloaded_ranges_->begin_stmts.find(stmt) != offloaded_ranges_->begin_stmts.end())
        QD_ASSERT_INFO(local_to_global_offset_.find(offloaded_ranges_->begin_stmts.find(stmt)->second) !=
                           local_to_global_offset_.end(),
                       "Begin fails.")
        stmt->begin_offset = local_to_global_offset_.at(offloaded_ranges_->begin_stmts.find(stmt)->second);
      }
      if (!stmt->const_end) {
        if (stmt->end_stmt) {
          stmt->end_stmt->accept(this);
          stmt->end_offset = 0;
        } else {
          QD_ASSERT(offloaded_ranges_->end_stmts.find(stmt) != offloaded_ranges_->end_stmts.end())
          QD_ASSERT_INFO(local_to_global_offset_.find(offloaded_ranges_->end_stmts.find(stmt)->second) !=
                             local_to_global_offset_.end(),
                         "End fails.")
          stmt->end_offset = local_to_global_offset_.at(offloaded_ranges_->end_stmts.find(stmt)->second);
        }
      }
    }
  }

  // Replace alloca with global var initialization (set to 0)
  void visit(AllocaStmt *stmt) override {
    if (local_to_global_offset_.find(stmt) == local_to_global_offset_.end())
      return;
    VecStatement replacement;
    auto alloca_type = stmt->ret_type.ptr_removed();
    local_to_global_vector_type_[stmt] = alloca_type;
    auto ptr = replacement.push_back<GlobalTemporaryStmt>(local_to_global_offset_.at(stmt), alloca_type);
    auto offloaded = stmt_to_offloaded_[stmt];
    stmt_to_offloaded_[ptr] = offloaded;

    auto stmts = get_const_stmt_with_value(alloca_type, 0);
    for (auto &stmt : stmts) {
      replacement.push_back(std::move(stmt));
    }
    Stmt *const_stmt = replacement.back().get();

    auto global_store_stmt = replacement.push_back<GlobalStoreStmt>(ptr, const_stmt);
    stmt_to_offloaded_[global_store_stmt] = offloaded;

    stmt->parent->replace_with(stmt, std::move(replacement), false);
    // To deal with the same offloaded visit_operand()
    stmt_to_offloaded_[stmt] = nullptr;
  }

  // Replace local LD/ST with global LD/ST
  void visit(LocalLoadStmt *stmt) override {
    generic_visit(stmt);
    auto ptr = stmt->src;
    auto top_level_ptr = SquashPtrOffset::run(ptr);
    if (top_level_ptr->is<GlobalTemporaryStmt>()) {
      VecStatement replacement;
      auto global_load = replacement.push_back<GlobalLoadStmt>(ptr);
      stmt_to_offloaded_[global_load] = stmt_to_offloaded_[stmt];
      stmt->parent->replace_with(stmt, std::move(replacement));
    }
  }

  void visit(LocalStoreStmt *stmt) override {
    generic_visit(stmt);
    auto ptr = stmt->dest;
    auto top_level_ptr = SquashPtrOffset::run(ptr);
    if (top_level_ptr->is<GlobalTemporaryStmt>()) {
      VecStatement replacement;
      auto global_store = replacement.push_back<GlobalStoreStmt>(ptr, stmt->val);
      stmt_to_offloaded_[global_store] = stmt_to_offloaded_[stmt];
      stmt->parent->replace_with(stmt, std::move(replacement));
    }
  }

  bool visit_operand(Stmt *stmt, int index) {
    // return true if modified
    QD_ASSERT(index >= 0 && index < stmt->num_operands());
    auto op = stmt->operand(index);
    if (op == nullptr)
      return false;
    if (stmt_to_offloaded_[stmt] == stmt_to_offloaded_[op])  // same OffloadedStmt
      return false;

    auto offloaded = stmt_to_offloaded_[stmt];

    if (op->is<GlobalPtrStmt>()) {
      auto copy = op->clone();
      auto pcopy = copy.get();
      copy->as<GlobalPtrStmt>()->activate = false;
      stmt_to_offloaded_[copy.get()] = offloaded;
      stmt->set_operand(index, copy.get());
      stmt->insert_before_me(std::move(copy));
      generic_visit(pcopy);
      return true;
    }

    if (local_to_global_offset_.find(op) == local_to_global_offset_.end()) {
      // For stmts that are not promoted to global tmp, clone them into current
      // offloaded task. E.g.
      // ConstStmt/MatrixPtrStmt/GlobalTemporaryStmt/ExternalTensorShapeAlongAxisStmt
      // etc.
      auto copy = op->clone();
      auto pcopy = copy.get();
      stmt_to_offloaded_[copy.get()] = offloaded;
      stmt->set_operand(index, copy.get());
      stmt->insert_before_me(std::move(copy));
      generic_visit(pcopy);
    } else {
      auto global_temporary = Stmt::make<GlobalTemporaryStmt>(local_to_global_offset_.at(op), op->ret_type);
      stmt_to_offloaded_[global_temporary.get()] = offloaded;
      stmt->set_operand(index, global_temporary.get());
      if (op->is<AllocaStmt>() || op->ret_type.is_pointer()) {
        // For cases like Alloca both TensorType and Scalar which will be
        // followed by LocalLoad. Avoid repeated loads here.
        stmt->insert_before_me(std::move(global_temporary));
      } else {
        // For other cases like ArgLoadStmt UnaryOpStmt which needs to load.
        auto load = Stmt::make<GlobalLoadStmt>(global_temporary.get());
        stmt_to_offloaded_[load.get()] = offloaded;
        stmt->set_operand(index, load.get());
        stmt->insert_before_me(std::move(global_temporary));
        stmt->insert_before_me(std::move(load));
      }
    }
    return true;
  }

  void generic_visit(Stmt *stmt) {
    int n_op = stmt->num_operands();
    for (int i = 0; i < n_op; i++) {
      visit_operand(stmt, i);
    }
  }

  void visit(Stmt *stmt) override {
    generic_visit(stmt);
  }

  void preprocess_container_stmt(Stmt *stmt) override {
    generic_visit(stmt);
  }

 public:
  static void run(IRNode *root,
                  const CompileConfig &config,
                  const StmtToOffsetMap *local_to_global_offset,
                  std::unordered_map<Stmt *, Stmt *> &stmt_to_offloaded,
                  OffloadedRanges *offloaded_ranges) {
    FixCrossOffloadReferences pass(config, local_to_global_offset, stmt_to_offloaded, offloaded_ranges);
    root->accept(&pass);
  }

 private:
  [[maybe_unused]] const CompileConfig &config_;
  const StmtToOffsetMap &local_to_global_offset_;
  std::unordered_map<Stmt *, Stmt *> &stmt_to_offloaded_;
  OffloadedRanges *const offloaded_ranges_;
  std::unordered_map<Stmt *, DataType> local_to_global_vector_type_;
};

// ---------------------------------------------------------------------------
// Head-state per-iteration rebuild (mujocoqd/cpu-head-state-per-iteration).
//
// A scalar declared before a top-level loop (a "head declaration" in kernel
// source) lowers to a kernel-root alloca. When the loop task stores to it,
// the cross-task promotion below (IdentifyValuesUsedInOtherOffloads /
// PromoteIntermediateToGlobalTmp) turns the alloca into ONE launch-shared
// global-temp slot: every iteration's read-modify-write then hits that shared
// slot -- in a parallel task with no synchronisation (silent cross-thread
// race on CPU, cross-program race on GPU), and in a serialized task only with
// deterministic timing (still launch-shared, not warp semantics). Warp
// per-program semantics require the head declaration to re-execute per loop
// iteration, exactly like an in-body declaration (which already lowers to a
// per-iteration alloca inside the task).
//
// This pre-offload transform moves storing head state into the loop task.
// For every kernel-root-level for loop (range_for / struct_for / mesh_for,
// strictly serialized range-fors excluded, see below) whose subtree BOTH
// writes to / atomically updates a kernel-root alloca AND reads it (a
// LocalLoad of it, or an atomic -- an atomic is itself a read-modify-write),
// clone the alloca together with its loop-free root-level prefix stores into
// the loop body entry and rewire all uses inside the loop subtree to the
// clones. The write-and-read signature is exactly the defect class
// (accumulate-into, rebind-then-use, element RMW); the legal write-only shape
// -- disjoint slice stores consumed only AFTER the loop, e.g.
// `ret = vec(0); for i: ret[i] = i; return ret` -- keeps the promotion path
// bit-identical. The promotion pass then no longer sees a storing-and-reading
// cross-task consumer:
//   - unserialized loop tasks get per-iteration state (the defect fix: those
//     are the loops the CPU thread pool actually runs concurrently);
//   - strictly serialized range-fors keep the pre-fix semantics (deterministic
//     launch-shared accumulation): serialize=True is the language construct
//     for iteration-carried sequential algorithms, and their carries are
//     load-bearing (see the in-driver comment at the exclusion site);
//   - read-only and write-only cross-task references (later serial tasks,
//     other loops, post-loop consumers) never enter this path: their
//     promotion behaviour stays bit-identical.
// Root allocas whose stored value aliases another root alloca (pointer
// allocas) form one rebuild cluster, so a write through a pointer alloca
// inside the loop cannot keep reaching the shared slot. Ambiguity is resolved
// conservatively: any statement whose write-destination chain reaches the
// alloca counts as a store (correctness over promotion quality).

// True if the (pointer) expression `expr` transitively reaches `target`.
bool chain_reaches(const Stmt *expr, const Stmt *target, int depth) {
  if (expr == nullptr || depth > 8)
    return false;
  if (expr == target)
    return true;
  const int n_op = expr->num_operands();
  for (int i = 0; i < n_op; i++) {
    if (chain_reaches(expr->operand(i), target, depth + 1))
      return true;
  }
  return false;
}

// Destination expression of a statement that writes *local* memory (nullptr
// for non-writes). Global stores are kernel-scope data, not head state.
const Stmt *local_write_dest(const Stmt *stmt) {
  if (auto st = stmt->cast<LocalStoreStmt>())
    return st->dest;
  if (auto at = stmt->cast<AtomicOpStmt>())
    return at->dest;
  return nullptr;
}

// Collect the representatives of head-state clusters written and/or read
// inside a statement subtree.
class ScanHeadStateUses : public BasicStmtVisitor {
 public:
  using BasicStmtVisitor::visit;

  explicit ScanHeadStateUses(const std::unordered_map<Stmt *, Stmt *> &cluster_rep)
      : cluster_rep_(cluster_rep) {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
  }

  // A load of the head alloca (or of anything derived from it) inside the
  // loop is the read half of the write-and-read defect signature.
  void visit(LocalLoadStmt *stmt) override {
    for (const auto &entry : cluster_rep_) {
      if (chain_reaches(stmt->src, entry.first, 0))
        read_reps_.insert(entry.second);
    }
  }

  void visit(Stmt *stmt) override {
    for (int i = 0; i < stmt->num_operands(); i++) {
      Stmt *op = stmt->operand(i);
      if (op != nullptr) {
        operand_refs_.insert(op);
      }
    }
    const Stmt *dest = local_write_dest(stmt);
    if (dest == nullptr)
      return;
    for (const auto &entry : cluster_rep_) {
      if (chain_reaches(dest, entry.first, 0)) {
        written_reps_.insert(entry.second);
        if (stmt->is<AtomicOpStmt>()) {
          // An atomic update is itself a read-modify-write on the (slice of
          // the) head alloca: counts as the read half as well.
          read_reps_.insert(entry.second);
          // A62: an atomic whose returned old value is observable must stay
          // atomic -- per-iteration rebuild turns `y[i] = atomic_add(ck, s)`
          // into a private-slot load-op-store, and every iteration then reads
          // the initial value (test_atomic_add_global: y[1..8] == 0).
          atomic_reps_.insert(entry.second);
          atomic_stmts_by_rep_[entry.second].push_back(stmt);
        }
      }
    }
  }

  const std::set<Stmt *> &written_reps() const {
    return written_reps_;
  }

  const std::set<Stmt *> &read_reps() const {
    return read_reps_;
  }

  const std::set<Stmt *> &atomic_reps() const {
    return atomic_reps_;
  }

  // A62 narrowing (gate-19 H1): an atomic whose returned old value is never
  // consumed inside the loop is a plain accumulator in disguise -- the
  // frontend lowers scalar `acc += 1` on an address-taken local to
  // `atomic_add(&acc, 1)` with the result discarded. The unconditional A62
  // skip kept that form on the launch-shared promotion path: serial chunking
  // made it a deterministic monotonic 1..N (the launch-shared slot
  // accumulating across iterations), and once the kernels really run
  // multi-task the shared slot races. Only atomics whose result is actually
  // read keep the promotion.
  bool atomic_result_used(Stmt *rep) const {
    auto it = atomic_stmts_by_rep_.find(rep);
    if (it == atomic_stmts_by_rep_.end()) {
      return false;
    }
    for (auto *a : it->second) {
      if (operand_refs_.count(a) > 0) {
        return true;
      }
    }
    return false;
  }

 private:
  const std::unordered_map<Stmt *, Stmt *> &cluster_rep_;  // member -> rep
  std::set<Stmt *> written_reps_;
  std::set<Stmt *> read_reps_;
  std::set<Stmt *> atomic_reps_;
  std::unordered_map<Stmt *, std::vector<Stmt *>> atomic_stmts_by_rep_;
  std::unordered_set<Stmt *> operand_refs_;
};

// Rewire operands inside a loop subtree from original head allocas to their
// per-iteration clones. The cloned prefix stores inserted at the loop entry
// are part of the subtree and get rewired as well.
class RewireHeadStateUses : public BasicStmtVisitor {
 public:
  using BasicStmtVisitor::visit;

  explicit RewireHeadStateUses(const std::unordered_map<Stmt *, Stmt *> &clone_of)
      : clone_of_(clone_of) {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
  }

  void preprocess_container_stmt(Stmt *stmt) override {
    rewire(stmt);
  }

  void visit(Stmt *stmt) override {
    rewire(stmt);
  }

 private:
  void rewire(Stmt *stmt) {
    const int n_op = stmt->num_operands();
    for (int i = 0; i < n_op; i++) {
      Stmt *op = stmt->operand(i);
      if (op == nullptr)
        continue;
      auto it = clone_of_.find(op);
      if (it != clone_of_.end())
        stmt->set_operand(i, it->second);
    }
  }

  const std::unordered_map<Stmt *, Stmt *> &clone_of_;
};

void rebuild_head_state_per_iteration(Block *root_block) {
  // Snapshot the root statement order; positions stay valid because this pass
  // only inserts statements into loop bodies.
  std::vector<Stmt *> order;
  std::unordered_map<Stmt *, int> root_pos;
  const int n_root = (int)root_block->statements.size();
  order.reserve(n_root);
  for (int i = 0; i < n_root; i++) {
    order.push_back(root_block->statements[i].get());
    root_pos[order.back()] = i;
  }

  std::vector<Stmt *> allocas;
  for (auto *stmt : order) {
    if (auto *a = stmt->cast<AllocaStmt>()) {
      // Block-tier shared-memory windows (qd.simt.block.SharedArray, lowered
      // to is_shared allocas) are block-scoped by contract, not per-iteration
      // head state: the block collectives declare them at func top level, so
      // they land at kernel root after inlining and are written AND read by
      // the block-tier loop. Rebuilding them per-iteration would give every
      // virtual thread a private window and break the collectives.
      if (a->is_shared)
        continue;
      allocas.push_back(stmt);
    }
  }
  if (allocas.empty())
    return;

  // Union root allocas that alias each other (a root store to one alloca
  // whose value chain reaches another root alloca, i.e. pointer allocas).
  std::unordered_map<Stmt *, Stmt *> parent;
  for (auto *a : allocas)
    parent[a] = a;
  auto find = [&parent](Stmt *x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  for (auto *stmt : order) {
    auto st = stmt->cast<LocalStoreStmt>();
    if (st == nullptr || parent.find(st->dest) == parent.end())
      continue;
    for (auto *a : allocas) {
      if (a != st->dest && chain_reaches(st->val, a, 0))
        parent[find(st->dest)] = find(a);
    }
  }
  std::unordered_map<Stmt *, Stmt *> cluster_rep;  // member -> representative
  for (auto *a : allocas)
    cluster_rep[a] = find(a);

  // Last root position at which each cluster is referenced (load, store or
  // atomic anywhere in that root statement's subtree). A cluster referenced
  // after a loop has a post-loop consumer: a read after the loop, a later loop,
  // a kernel return. Rebuilding such a cluster per-iteration would redirect the
  // loop's stores into the clones and leave that consumer reading the
  // never-updated original (ledger A52: `n = 0; for i in range(10): n += 1;
  // use(n)` read back 0). Those clusters keep the promotion path instead - the
  // launch-shared slot the pre-fix pipeline gave them, atomics staying atomic -
  // which is the "post-loop consumers never enter this path" contract above.
  std::unordered_map<Stmt *, int> last_ref_pos;
  for (int i = 0; i < n_root; i++) {
    ScanHeadStateUses scan(cluster_rep);
    order[i]->accept(&scan);
    for (auto *rep : scan.written_reps())
      last_ref_pos[rep] = i;
    for (auto *rep : scan.read_reps())
      last_ref_pos[rep] = i;
  }

  for (auto *loop : order) {
    const bool is_top_level_for =
        loop->is<RangeForStmt>() || loop->is<StructForStmt>() || loop->is<MeshForStmt>();
    if (!is_top_level_for)
      continue;
    // Strictly serialized range-fors keep the pre-fix semantics: a serialized
    // loop is the language's way of expressing a *sequential* algorithm over
    // iteration-carried head state (the algorithms' counting-sort histogram /
    // digit scan annotate every loop with qd.loop_config(serialize=True) for
    // exactly this reason, and their carries are load-bearing). Rebuilding
    // those per-iteration would reset the carry each iteration and corrupt
    // them. The unserialized loops are the ones the thread pool actually runs
    // concurrently - the racy defect class this rebuild targets.
    if (auto *rf = loop->cast<RangeForStmt>()) {
      if (rf->strictly_serialized)
        continue;
    }

    ScanHeadStateUses scan(cluster_rep);
    loop->accept(&scan);
    // Rebuild only the write-and-read clusters (the defect signature) that have
    // no reference after this loop. A write-only cluster -- disjoint slice
    // stores with the consumer after the loop -- is legal and race-free today;
    // a cluster with any post-loop consumer must stay promoted (see
    // last_ref_pos above). Both leave their promotion untouched.
    const int loop_pos = root_pos.at(loop);
    std::set<Stmt *> rebuild_reps;
    for (auto *rep : scan.written_reps()) {
      if (scan.read_reps().count(rep) > 0 && last_ref_pos.at(rep) <= loop_pos) {
        // A62 (narrowed): a cluster updated via atomic_add whose returned old
        // value is observable keeps the launch-shared promotion -- a
        // per-iteration clone would give every iteration a private slot
        // (breaking the RMW chain, test_atomic_add_global). Dead-result
        // atomics (the `acc += 1` lowering, see ScanHeadStateUses::
        // atomic_result_used) are plain accumulators and take the rebuild:
        // parallel iterations racing on the shared slot was never the user's
        // semantic there -- it is the gate-19 H1 defect this pass targets.
        if (scan.atomic_reps().count(rep) == 0 || !scan.atomic_result_used(rep))
          rebuild_reps.insert(rep);
      }
    }
    if (rebuild_reps.empty())
      continue;

    // Every member of every written-and-read cluster gets a per-iteration
    // clone.
    std::set<Stmt *> members;
    for (const auto &entry : cluster_rep) {
      if (rebuild_reps.count(entry.second) > 0)
        members.insert(entry.first);
    }

    // Clone set in root order, strictly before the loop: member allocas plus
    // their loop-free root-level prefix stores (the initialization the kernel
    // source performs before the loop). Values produced by other root
    // statements (consts, argloads, root arithmetic) stay put and reach the
    // clones through the normal cross-task machinery, deterministically.
    std::unordered_map<Stmt *, Stmt *> clone_of;  // member alloca -> clone
    std::set<Stmt *> has_prefix;
    VecStatement cloned;
    for (int i = 0; i < loop_pos; i++) {
      Stmt *stmt = order[i];
      const bool is_member_alloca = members.count(stmt) > 0;
      const Stmt *dest = local_write_dest(stmt);
      Stmt *hit_member = nullptr;
      if (stmt->is<LocalStoreStmt>() && dest != nullptr) {
        for (auto *m : members) {
          if (chain_reaches(dest, m, 0)) {
            hit_member = m;
            break;
          }
        }
      }
      if (!is_member_alloca && hit_member == nullptr)
        continue;
      if (hit_member != nullptr)
        has_prefix.insert(hit_member);
      cloned.push_back(stmt->clone());
      if (is_member_alloca)
        clone_of[stmt] = cloned.back().get();
    }
    // Head allocas with no loop-free store before the loop get a zero init so
    // per-iteration reads stay deterministic (this mirrors the zero init the
    // promotion path used to give the shared slot).
    for (auto *m : members) {
      if (has_prefix.count(m) > 0 || clone_of.count(m) == 0)
        continue;
      auto alloca_type = clone_of.at(m)->ret_type.ptr_removed();
      auto const_stmts = get_const_stmt_with_value(alloca_type, 0);
      for (auto &s : const_stmts)
        cloned.push_back(std::move(s));
      Stmt *const_stmt = cloned.back().get();
      cloned.push_back(Stmt::make<LocalStoreStmt>(clone_of.at(m), const_stmt));
    }

    Block *loop_body = nullptr;
    if (auto *rf = loop->cast<RangeForStmt>())
      loop_body = rf->body.get();
    else if (auto *sf = loop->cast<StructForStmt>())
      loop_body = sf->body.get();
    else if (auto *mf = loop->cast<MeshForStmt>())
      loop_body = mf->body.get();
    QD_ASSERT(loop_body);
    loop_body->insert(std::move(cloned), 0);
    RewireHeadStateUses rewire(clone_of);
    loop->accept(&rewire);
  }
}

void insert_gc(IRNode *root, const CompileConfig &config) {
  auto *b = dynamic_cast<Block *>(root);
  QD_ASSERT(b);
  Kernel *kernel = dynamic_cast<Kernel *>(b->parent_callable());
  QD_ASSERT(kernel);
  std::vector<std::pair<int, std::vector<SNode *>>> gc_statements;
  for (int i = 0; i < (int)b->statements.size(); i++) {
    auto snodes = irpass::analysis::gather_deactivations(b->statements[i].get());
    gc_statements.emplace_back(std::make_pair(i, std::vector<SNode *>(snodes.begin(), snodes.end())));
  }

  for (int i = (int)b->statements.size() - 1; i >= 0; i--) {
    auto snodes = gc_statements[i].second;
    for (auto *snode : snodes) {
      if (is_gc_able(snode->type)) {
        auto gc_task = Stmt::make_typed<OffloadedStmt>(OffloadedStmt::TaskType::gc, config.arch, kernel);
        gc_task->snode = snode;
        b->insert(std::move(gc_task), i + 1);
      }
    }
  }
}

class AssociateContinueScope : public BasicStmtVisitor {
 public:
  using BasicStmtVisitor::visit;
  using Parent = BasicStmtVisitor;

  void visit(WhileStmt *stmt) override {
    auto *old_loop = cur_internal_loop_;
    cur_internal_loop_ = stmt;
    Parent::visit(stmt);
    cur_internal_loop_ = old_loop;
  }

  void visit(RangeForStmt *stmt) override {
    auto *old_loop = cur_internal_loop_;
    cur_internal_loop_ = stmt;
    Parent::visit(stmt);
    cur_internal_loop_ = old_loop;
  }

  void visit(StructForStmt *stmt) override {
    QD_ERROR("struct_for cannot be nested inside a kernel, stmt={}", stmt->name());
  }

  void visit(OffloadedStmt *stmt) override {
    QD_ASSERT(cur_offloaded_stmt_ == nullptr);
    QD_ASSERT(cur_internal_loop_ == nullptr);
    cur_offloaded_stmt_ = stmt;
    Parent::visit(stmt);
    cur_offloaded_stmt_ = nullptr;
  }

  void visit(ContinueStmt *stmt) override {
    if (stmt->scope == nullptr) {
      if (cur_internal_loop_ != nullptr) {
        stmt->scope = cur_internal_loop_;
      } else {
        stmt->scope = cur_offloaded_stmt_;
      }
      modified_ = true;
    }
    QD_ASSERT(stmt->scope != nullptr);
  }

  static void run(IRNode *root) {
    while (true) {
      AssociateContinueScope pass;
      root->accept(&pass);
      if (!pass.modified_) {
        break;
      }
    }
  }

 private:
  explicit AssociateContinueScope() : modified_(false), cur_offloaded_stmt_(nullptr), cur_internal_loop_(nullptr) {
  }

  bool modified_;
  OffloadedStmt *cur_offloaded_stmt_;
  Stmt *cur_internal_loop_;
};

}  // namespace
void associate_continue_scope(IRNode *root, const CompileConfig &config) {
  AssociateContinueScope::run(root);
  type_check(root, config);
  re_id(root);
}

void offload(IRNode *root, const CompileConfig &config) {
  QD_AUTO_PROF;
  // Per-iteration head state must be in place before task splitting, so the
  // promotion below never sees a storing consumer in a loop task (see the
  // rebuild_head_state_per_iteration comment block).
  if (auto *root_block = dynamic_cast<Block *>(root)) {
    rebuild_head_state_per_iteration(root_block);
  }
  auto offloaded_ranges = Offloader::run(root, config);
  type_check(root, config);
  {
    auto stmt_to_offloaded = StmtToOffloaded::run(root);
    const auto local_to_global_offset =
        IdentifyValuesUsedInOtherOffloads::run(root, config, stmt_to_offloaded, &offloaded_ranges);
    PromoteIntermediateToGlobalTmp::run(root, &local_to_global_offset);
    stmt_to_offloaded = StmtToOffloaded::run(root);
    FixCrossOffloadReferences::run(root, config, &local_to_global_offset, stmt_to_offloaded, &offloaded_ranges);
  }
  insert_gc(root, config);
  associate_continue_scope(root, config);
}

}  // namespace irpass

}  // namespace quadrants::lang
