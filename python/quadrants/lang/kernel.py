import ast
import dataclasses
import hashlib
import json
import os
import pathlib
import time
import warnings
from collections import defaultdict


_C1DBG = os.environ.get('C1DBG')
# Top-level Python scalar args are keyed by value in the launch-ctx cache (an id would
# be recycled across distinct values), which makes their contexts safely cacheable.
_PY_SCALAR_TYPES = frozenset((int, float, bool))
_C1DBG2 = os.environ.get('C1DBG2')


def _c1_lane_pop(d, k, _ref=None):
    d.pop(k, None)


def _c1_lane_evict(d, dr, k, _ref=None):
    # Weakref death callback for C1a lane entries (QD_C1_LANE_STORE_REF=1):
    # drops the lane entry together with its weakref-guard row so the two
    # dicts never fall out of lockstep.
    d.pop(k, None)
    dr.pop(k, None)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


# Launch-channel cache bounds (perf/launch-channel-leak). The launch-ctx cache,
# its weakref tracker and the C1a fast lane are keyed by argument identity and
# are normally evicted only via weakref death of the tracked arrays. A caller
# that keeps its arrays alive forever (twin pools / long-lived sim state) while
# creating fresh argument identities every step therefore grows all of them --
# and the C1 lane's weakref.finalize registrations additionally accumulate in
# ``weakref.finalize._registry``, a class-level global that gc cannot collect.
# The FIFO caps below bound every container (oldest identity evicted first).
# 0 disables a cap and restores the pre-fix unbounded behavior.
_LAUNCH_CTX_CACHE_MAX = _env_int("QD_LAUNCH_CTX_CACHE_MAX", 16384)
_C1_LANE_MAX = _env_int("QD_C1_LANE_MAX", 16384)
# 1 (default): the C1 lane entry stores plain weakrefs to its keyed args, so
# nothing enters ``weakref.finalize._registry`` at all and the entry itself
# carries its eviction guards (died with the entry on FIFO eviction). 0: the
# legacy per-arg weakref.finalize registration (pre-fix rollback path).
_C1_LANE_STORE_REF = os.environ.get("QD_C1_LANE_STORE_REF", "1") != "0"
# perf/launch-trace-hoist (2026-12-02): QD_LAUNCH_TRACE is a process-start debug
# flag; reading it per launch cost one os.environ dict lookup per kernel call
# (~650/cycle in the fused-AD cycle). Hoist to import time; set it before the
# process starts (pytest -k with env prefix / shell export).
_QD_LAUNCH_TRACE = os.environ.get("QD_LAUNCH_TRACE") == "1"
# Q1 (launch floor, 2026-12-13): same import-time treatment as QD_LAUNCH_TRACE
# above — these two were still read with one os.environ dict lookup EACH per
# kernel call (cProfile: 2 getenv ≈ 0.05s per 20k trivial launches, the largest
# hoistable slice of the launch_kernel body). Set them before the process
# starts, same contract as QD_LAUNCH_TRACE.
_QD_TRACE_GB = os.environ.get("QD_TRACE_GB") == "1"
_QD_TRACE_GV = os.environ.get("QD_TRACE_GV") == "1"
# (2026-12-03, 显式流 AD 正确性专项): PRE/POST 范数插桩泛化门(QD_LAUNCH_TRACE_GV_ALL=1)
_GV_ALL = os.environ.get("QD_LAUNCH_TRACE_GV_ALL") == "1"
_GV_IN = False
_adm_gv_all = True
from dataclasses import _FIELDS  # type: ignore[reportAttributeAccessIssue]

# Must import 'partial' directly instead of the entire module to avoid attribute lookup overhead.
from functools import partial
from typing import Any, Callable, Literal

# Must import 'ReferenceType' directly instead of the entire module to avoid attribute lookup overhead.
from weakref import ReferenceType

from quadrants import _logging

_GRAPH_ENABLED = os.environ.get("QD_GRAPH", "1") == "1"

from quadrants import _tensor_wrapper


def _kernel_coverage_enabled() -> bool:
    return os.environ.get("QD_KERNEL_COVERAGE") == "1"


from quadrants._lib.core.quadrants_python import (
    ASTBuilder,
    CompiledKernelData,
    CompileResult,
    KernelCxx,
    KernelLaunchContext,
)
from quadrants._tensor_wrapper import _TENSOR_WRAPPER_TYPES
from quadrants._tensor_wrapper import Tensor as _TensorClass
from quadrants.lang import impl, runtime_ops

# `qd.checkpoint` pause / resume model helpers. See `kernel_checkpoint.py` for the full extracted surface; `Kernel`
# delegates the resume-cookie validation, label translation, per-launch yield_on= arg-id table build, and GraphStatus
# construction to those free functions so this hot file doesn't accrete checkpoint-feature-specific blocks.
from quadrants.lang import kernel_checkpoint as _checkpoint_helpers
from quadrants.lang._fast_caching import src_hasher
from quadrants.lang._kernel_specialization_mapper import KernelSpecializationMapper
from quadrants.lang._kernel_specialization_mapper_hotpath import (
    chain_has_mutable_container,
)
from quadrants.lang._wrap_inspect import FunctionSourceInfo, get_source_info_and_src
from quadrants.lang.ast import (
    KernelSimplicityASTChecker,
    transform_tree,
)
from quadrants.lang.ast.ast_transformer_utils import (
    FuncCompilePassContext,
    ReturnStatus,
)
from quadrants.lang.exception import (
    QuadrantsRuntimeError,
    QuadrantsRuntimeTypeError,
    QuadrantsSyntaxError,
    handle_exception_from_cpp,
)
from quadrants.lang.impl import Program
from quadrants.lang.shell import _shell_pop_print
from quadrants.lang.util import cook_dtype, is_data_oriented
from quadrants.types import (
    ndarray_type,
    primitive_types,
    template,
)
from quadrants.types.compound_types import CompoundType
from quadrants.types.enums import AutodiffMode
from quadrants.types.utils import is_signed

from ._func_base import FuncBase
from ._kernel_types import (
    ArgsHash,
    CompiledKernelKeyType,
    FeLlCacheObservations,
    KernelBatchedArgType,
    LaunchObservations,
    LaunchStats,
    SrcLlCacheObservations,
)
from ._pruning import Pruning
from ._quadrants_callable import QuadrantsCallable
from .ast.ast_transformer_utils import KernelCompileContext, KernelCompilePassContext

# Define proxies for fast lookup
_NONE, _VALIDATION, _REVERSE = AutodiffMode.NONE, AutodiffMode.VALIDATION, AutodiffMode.REVERSE
_FLOAT, _INT, _UINT, _QD_ARRAY, _QD_ARRAY_WITH_GRAD = KernelBatchedArgType


class LaunchContextBufferCache:
    # Here, we are tracking whether a launch context buffer can be cached. The point of caching the launch context
    # buffer is allowing skipping recursive processing of all the input arguments one-by-one, which is adding a
    # significant overhead, without changing anything in regards of the function calls to the launch context that must
    # be made for a given kernel.
    # You can understand this as resolving the static part of the entire control flow of '_recursive_set_args' for a
    # given set of arguments, which is (mostly surely uniquely) characterized by its hash, gathering all the
    # instructions that cannot be evaluated statically and packing them in a buffer without evaluating them at this
    # point. This buffer is then cached once and for all and evaluated every time the exact same set of input argument
    # is passed. This means that, ultimately, it will result in the exact same function calls with or without caching.
    # In this particular case, the function calls corresponds to adding arguments to the current context for this kernel
    # call.
    # A launch context buffer is considered cache-friendly if and only if no direct call to the launch context where
    # made preemptively during the recursive processing of the arguments, all of parameters of the arguments are
    # pointers, the address of these pointers cannot change, and the set of parameters is fixed.
    # The lifetime of a cache entry is bound to the lifetime of any of its input arguments: the first being garbage
    # collected will invalidate the entire entry. Moreover, the entire cache registry is bound to the lifetime of the
    # quadrants prog itself, which means that calling `qd.reset()` will automatically clear the cache. Note that the cache
    # stores wear references to pointers, so it does not hold alife any allocated memory.
    def __init__(self) -> None:
        # Keep track of quadrants runtime to automatically clear cache if destroyed
        self._prog_weakref: ReferenceType[Program] | None = None

        # The cache key corresponds to the hash of the (packed) python-side input arguments of the kernel.
        # * '_launch_ctx_cache' is storing a backup of the launch context BEFORE ever calling the kernel.
        # * '_launch_ctx_cache_tracker' is used for bounding the lifetime of a cache entry to its corresponding set of
        #   input arguments. Internally, this is done by wrapping all Quadrants ndarrays as weak reference.
        # * '_prog_weakref'is used for bounding the lifetime of the entire cache to the Quadrants programm managing all
        #   the launch context being stored in cache.
        # See 'launch_kernel' for details regarding the intended use of caching.
        self._launch_ctx_cache: dict["ArgsHash", KernelLaunchContext] = {}
        self._launch_ctx_cache_tracker: dict["ArgsHash", list[ReferenceType | None]] = {}

    @staticmethod
    def _destroy_callback(kernel_ref: ReferenceType["LaunchContextBufferCache"], ref: ReferenceType):
        maybe_kernel = kernel_ref()
        if maybe_kernel is not None:
            maybe_kernel._launch_ctx_cache.clear()
            maybe_kernel._launch_ctx_cache_tracker.clear()
            maybe_kernel._prog_weakref = None

    def cache(
        self,
        t_kernel,
        args_hash: "ArgsHash",
        launch_ctx: KernelLaunchContext,
        launch_ctx_buffer: dict[KernelBatchedArgType, list[tuple]],
    ) -> None:
        # TODO: It some rare occurrences, arguments can be cached yet not hashable. Ignoring for now...
        cached_launch_ctx = t_kernel.make_launch_context()
        cached_launch_ctx.copy(launch_ctx)
        self._launch_ctx_cache[args_hash] = cached_launch_ctx

        # Note that the clearing callback will only be called once despite being registered for each tracked
        # objects, because all the weakrefs get deallocated right away, and their respective callback vanishes
        # with them, without even getting a chance to get called. This means that registering the clearing
        # callback systematically does not incur any cumulative runtime penalty yet ensures full memory safety.
        # Note that it is important to prepend the cache tracker with 'None' to avoid misclassifying no argument
        # with expired cache entry caused by deallocated argument.
        launch_ctx_cache_tracker_: list[ReferenceType | None] = [None]

        def _evict_callback(ref, _tracker=launch_ctx_cache_tracker_, _self=self, _hash=args_hash):
            _tracker.clear()
            _self._launch_ctx_cache.pop(_hash, None)
            _self._launch_ctx_cache_tracker.pop(_hash, None)

        if launch_ctx_args := launch_ctx_buffer.get(_QD_ARRAY):
            _, arrs = zip(*launch_ctx_args)
            launch_ctx_cache_tracker_ += [ReferenceType(arr, _evict_callback) for arr in arrs]
        if launch_ctx_args := launch_ctx_buffer.get(_QD_ARRAY_WITH_GRAD):
            _, arrs, arrs_grad = zip(*launch_ctx_args)
            launch_ctx_cache_tracker_ += [ReferenceType(arr, _evict_callback) for arr in arrs]
            launch_ctx_cache_tracker_ += [ReferenceType(arr_grad, _evict_callback) for arr_grad in arrs_grad]
        self._launch_ctx_cache_tracker[args_hash] = launch_ctx_cache_tracker_
        if _LAUNCH_CTX_CACHE_MAX > 0 and len(self._launch_ctx_cache) > _LAUNCH_CTX_CACHE_MAX:
            # FIFO bound: drop the oldest identity from both parallel dicts.
            # Safe against wrongful eviction-on-death: the dropped tracker list
            # no longer belongs to this cache, and a same-hash re-registration
            # requires every old tracked array to be dead first (ids of live
            # objects are unique), by which time its weakrefs are already gone.
            old = next(iter(self._launch_ctx_cache))
            self._launch_ctx_cache.pop(old, None)
            self._launch_ctx_cache_tracker.pop(old, None)

    def populate_launch_ctx_from_cache(self, args_hash: "ArgsHash", launch_ctx: KernelLaunchContext) -> bool:
        if self._prog_weakref is None:
            prog = impl.get_runtime().prog
            assert prog is not None
            self._prog_weakref = ReferenceType(
                prog, partial(LaunchContextBufferCache._destroy_callback, ReferenceType(self))
            )
        else:
            # Since we already store a weak reference to quadrants program, it is much faster to use it rather than
            # paying the overhead of calling pybind11 functions (~200ns vs 5ns).
            prog = self._prog_weakref()
        assert prog is not None

        launch_ctx_cache_tracker: list[ReferenceType | None] | None = None
        try:
            launch_ctx_cache_tracker = self._launch_ctx_cache_tracker[args_hash]
        except KeyError:
            pass
        if not launch_ctx_cache_tracker:  # Empty or none
            return False

        assert args_hash is not None
        try:
          launch_ctx.copy(self._launch_ctx_cache[args_hash])
        except RuntimeError:
          # A85-era defense: a stale entry whose bound kernel differs (e.g. written
          # before the kernel-identity fix above) is treated as a cache miss; the
          # caller rebuilds and re-caches.
          return False
        return True


class ASTGenerator:
    def __init__(
        self,
        ctx: FuncCompilePassContext,
        kernel_name: str,
        current_kernel: "Kernel",
        only_parse_function_def: bool,
        tree: ast.Module,
        dump_ast: bool,
    ) -> None:
        self.runtime = impl.get_runtime()
        self.current_kernel = current_kernel
        self.ctx = ctx
        self.kernel_name = kernel_name
        self.tree = tree
        self.only_parse_function_def = only_parse_function_def
        self.dump_ast = dump_ast

    """
    only_parse_function_def will be set when running from fast cache.
    """

    # Do not change the name of 'quadrants_ast_generator'
    # The warning system needs this identifier to remove unnecessary messages
    def __call__(self, kernel_cxx: KernelCxx):
        # nonlocal tree, used_py_dataclass_parameters
        if self.runtime.inside_kernel:
            raise QuadrantsSyntaxError(
                "Kernels cannot call other kernels. I.e., nested kernels are not allowed. "
                "Please check if you have direct/indirect invocation of kernels within kernels. "
                "Note that some methods provided by the Quadrants standard library may invoke kernels, "
                "and please move their invocations to Python-scope."
            )
        self.current_kernel.kernel_cpp = kernel_cxx
        ctx = self.ctx
        pruning = ctx.kernel_compile_context.pruning
        self.runtime.inside_kernel = True
        assert self.runtime._compiling_callable is None
        self.runtime._compiling_callable = kernel_cxx
        try:
            ctx.ast_builder = kernel_cxx.ast_builder()
            if self.dump_ast:
                self._dump_ast()
            tree = self.tree
            ctx.only_parse_function_def = self.only_parse_function_def
            # Rebuild the graph_do_while level table from scratch each compilation pass (build_While appends to it as it
            # walks the AST). Skip when only_parse_function_def: the body is not walked, so build_While never runs to
            # repopulate it -- and on a fast-cache restore the table was already rebuilt from the cached (cond_arg_name,
            # parent_id) pairs in _try_load_fastcache.
            if not ctx.only_parse_function_def:
                self.current_kernel.graph_do_while_levels = []
                self.current_kernel._graph_do_while_level_stack = []
            transform_tree(tree, ctx)
            if not ctx.is_real_function and not ctx.only_parse_function_def:
                if self.current_kernel.return_type and ctx.returned != ReturnStatus.ReturnedValue:
                    raise QuadrantsSyntaxError("Kernel has a return type but does not have a return statement")
        finally:
            self.current_kernel.runtime.inside_kernel = False
            self.runtime._current_kernel_compile_context = None
            self.current_kernel.runtime._compiling_callable = None

    def _dump_ast(self) -> None:
        target_dir = pathlib.Path("/tmp/ast")
        target_dir.mkdir(parents=True, exist_ok=True)

        start = time.time()
        ast_str = ast.dump(self.tree, indent=2)
        output_file = target_dir / f"{self.kernel_name}_ast_.txt"
        output_file.write_text(ast_str)
        elapsed_txt = time.time() - start

        start = time.time()
        json_str = json.dumps(self._ast_to_dict(self.tree), indent=2)
        output_file = target_dir / f"{self.kernel_name}_ast.json"
        output_file.write_text(json_str)
        elapsed_json = time.time() - start

        output_file = target_dir / f"{self.kernel_name}_gen_time.json"
        output_file.write_text(json.dumps({"elapsed_txt": elapsed_txt, "elapsed_json": elapsed_json}, indent=2))

    def _ast_to_dict(self, node: ast.AST | list | primitive_types._python_primitive_types):
        if isinstance(node, ast.AST):
            fields = {k: self._ast_to_dict(v) for k, v in ast.iter_fields(node)}
            return {
                "type": node.__class__.__name__,
                "fields": fields,
                "lineno": getattr(node, "lineno", None),
                "col_offset": getattr(node, "col_offset", None),
            }
        if isinstance(node, list):
            return [self._ast_to_dict(x) for x in node]
        return node  # Basic types (str, int, None, etc.)


@dataclasses.dataclass
class GraphDoWhileLevel:
    """One nested ``qd.graph_do_while`` loop in a ``graph=True`` kernel, indexed by level id (assigned
    outer-before-inner by the AST transformer). Mirrors the C++ ``GraphDoWhileLevel``."""

    cond_arg_name: str
    parent_id: int
    # Resolved C++ arg index of the condition ndarray (filled during launch-arg iteration).
    cond_cpp_arg_id: int = -1


class Kernel(FuncBase):
    counter = 0

    def __init__(self, _func: Callable, autodiff_mode: AutodiffMode, _is_classkernel=False) -> None:
        super().__init__(
            func=_func,
            is_classfunc=False,
            is_kernel=True,
            is_classkernel=_is_classkernel,
            is_real_function=False,
            func_id=Pruning.KERNEL_FUNC_ID,
        )
        self.kernel_counter = Kernel.counter
        Kernel.counter += 1
        # H2(挂死根因修复): 稳定管线名哈希。kernel_counter 是进程内注册序号 ——
        # builder 内核(_next_time_builder 等)每次调用都新建 Kernel 领新号, 且全局
        # 注册顺序随导入路径漂移 → MSL 函数名跨进程不稳定(实录同一管线 c720/c728/
        # c730 漂移) → metallib 缓存(按 MSL 文本哈希)与 MTLBinaryArchive(按函数
        # 身份)每次冷启动全 miss → 编译守护进程暴露面恒在, daemon 卡顿即管线创建
        # 楔死。改为 (module, qualname, autodiff_mode) 内容寻址短哈希: 一次成功创建
        # 即被 archive 永久收录, 后续进程零守护进程路径。
        self.kernel_name_hash = hashlib.sha1(
            f"{_func.__module__}:{_func.__qualname__}:{autodiff_mode.name}".encode()
        ).hexdigest()[:10]
        assert autodiff_mode in (
            AutodiffMode.NONE,
            AutodiffMode.VALIDATION,
            AutodiffMode.FORWARD,
            AutodiffMode.REVERSE,
        )
        self.autodiff_mode = autodiff_mode
        self.grad: "Kernel | None" = None
        # A86 追踪五十: 被装饰函数的源模块。Tape.insert 用它跳过框架内部数据搬运
        # helper(`quadrants._kernels` 的 fill/clear/布局转换)——它们无伴随语义却
        # 会被 tape 记录并在 grad() 逆序回放中执行伴随, 污染已算好的下游伴随。
        # Kernel 实例自身的 __module__ 是本类模块, 拿不到被装饰函数的, 故在此记录。
        self.source_module = getattr(_func, "__module__", None)
        impl.get_runtime().kernels.append(self)  # type: ignore[arg-type]
        self.reset()
        self.kernel_cpp: None | KernelCxx = None
        # A materialized kernel is a KernelCxx object which may or may not have been compiled. It generally has been
        # converted at least as far as AST and front-end IR, but not necessarily any further.
        self.materialized_kernels: dict[CompiledKernelKeyType, KernelCxx] = {}
        self.has_print = False
        self.use_graph: bool = False
        # M120 per-kernel compile options (qd.kernel(fast_math=, block_dim=,
        # min_blocks=, maxnreg=)). Written by `_kernel_impl` right after
        # construction (both primal and adjoint variants); applied onto the
        # materialized KernelCxx in `materialize` before first compile. None =
        # inherit the Program-level config with zero behavior change.
        self._qd_kernel_options: dict | None = None
        # Opt-in flag set by `@qd.kernel(early_return=True)`. When True, the AST transformer rewrites early
        # `return`s (inside runtime if/for/while) into single-exit form (`__ret{i}` slots + `__done` flag +
        # guarded successors) before the regular walk, so warp-style guard-clause code compiles without
        # manual restructuring. See EarlyReturnTransformer. Funcs use the parallel `Func.early_return`.
        self.use_early_return: bool = False
        # Opt-in flag set by `@qd.kernel(graph=True, checkpoints=True)`. When True, the AST transformer enables
        # `qd.checkpoint(...)` recognition AND auto-wraps every top-level for-loop that isn't already inside a `with
        # qd.checkpoint(...)` block in an implicit no-yield checkpoint. When False, any use of `qd.checkpoint(...)` in
        # the kernel body is rejected at compile time with a fix-it pointing at `checkpoints=True`.
        self.use_checkpoints: bool = False
        # Legacy single-loop arg name, kept for reporting/back-compat; equals the outermost level's condition arg for
        # nested kernels. The authoritative data is `graph_do_while_levels`.
        self.graph_do_while_arg: str | None = None
        # Nested graph_do_while level table, indexed by level id (outer before inner). Rebuilt each compilation pass by
        # the AST transformer; serialized to the launch context at launch.
        self.graph_do_while_levels: list[GraphDoWhileLevel] = []
        # Transient stack of active level ids, used only while transforming the AST.
        self._graph_do_while_level_stack: list[int] = []
        # Per-checkpoint metadata, one entry per `with qd.checkpoint(...)` block (explicit AND auto-injected implicit)
        # in declaration order. List index is the checkpoint's internal `cp_id` (0, 1, 2, ... dense, flat across the
        # kernel). Each entry is the readable label of the `yield_on=` argument (e.g. "flag" or "self.flag"), or
        # `None` for implicit checkpoints (which never yield). Populated by the AST transformer; empty means the
        # kernel uses no checkpoints. Used for error messages / introspection only -- the runtime forwards the flat
        # C++ arg-id from `checkpoint_yield_on_cpp_arg_ids` below.
        self.checkpoint_yield_on_args: list[str | None] = []
        # Flat C++ arg-ids (post-template) of each explicit checkpoint's `yield_on=` ndarray, resolved at AST-build time
        # by `CheckpointTransformer.build_checkpoint_with` via `ASTTransformer._resolve_ndarray_kernel_arg_id`. Same
        # indexing as `checkpoint_yield_on_args`: entry `i` is the flat arg-id the runtime uses to look up the ndarray's
        # device pointer for the checkpoint whose internal cp_id is `i`. `-1` for implicit checkpoints (which never
        # yield). Resolving at AST-build time uniformly handles bare kernel parameters (`yield_on=flag`),
        # `@qd.data_oriented` member ndarrays (`yield_on=self.flag`), and `@dataclasses.dataclass` parameter members
        # (`yield_on=params.flag`); the attribute forms cannot be resolved by the per-launch name match because
        # `arg_metas[i].name` only carries top-level parameter names.
        self.checkpoint_yield_on_cpp_arg_ids: list[int] = []
        # User-facing labels for explicit checkpoints. Same indexing as `checkpoint_yield_on_args`: entry `i` is the int
        # (or IntEnum value) the user passed as the first positional arg of `qd.checkpoint(cp_id, yield_on)` for the
        # checkpoint whose internal cp_id is `i`. Implicit checkpoints (auto-wrapped) get `None` (they have no
        # user-facing label and can never appear in `GraphStatus.checkpoint`). The label is preserved as-is so an
        # `IntEnum` round-trips: writing `qd.checkpoint(Stage.SIM, ...)` and then reading `status.checkpoint` returns
        # `Stage.SIM` rather than the raw int.
        self.checkpoint_user_labels_by_cp_id: list[int | None] = []
        self.quadrants_callable: QuadrantsCallable | None = None
        self.visited_functions: set[FunctionSourceInfo] = set()
        self.kernel_function_info: FunctionSourceInfo | None = None
        self.compiled_kernel_data_by_key: dict[CompiledKernelKeyType, CompiledKernelData] = {}
        self._last_compiled_kernel_data: CompiledKernelData | None = None  # for dev/debug
        self._last_launch_key = None  # for dev/debug

        # next two parameters are ONLY used at kernel launch time,
        # NOT for compilation. (for compilation, kernel_compile_context.pruning is used).
        # These parameters here are used to filter args passed into the already-compiled kernel.
        # used_py_dataclass_parameters_by_key_enforcing will also be serialized with fast cache.
        self.used_py_dataclass_parameters_by_key_enforcing: dict[CompiledKernelKeyType, set[str]] = {}

        self.src_ll_cache_observations: SrcLlCacheObservations = SrcLlCacheObservations()
        self.fe_ll_cache_observations: FeLlCacheObservations = FeLlCacheObservations()
        self.launch_observations = LaunchObservations()

        self.launch_context_buffer_cache = LaunchContextBufferCache()
        self._struct_ndarray_launch_info_by_key: dict[CompiledKernelKeyType, list[tuple[int, int, tuple[str, ...]]]] = (
            {}
        )
        self._launch_infos_for_root_dataclasses_in_data_oriented_by_key: dict[
            CompiledKernelKeyType, list[tuple[int, tuple[str, ...], str, type]]
        ] = {}
        # Launch info for primitives lifted from ``@qd.data_oriented(template_primitives=False)`` template args (see
        # ``bind_data_oriented_runtime_scalars``). Maps key -> list of ``(arg_id, template_arg_idx, attr_chain, kind)``.
        self._runtime_scalar_launch_infos_by_compiled_kernel_key: dict[
            CompiledKernelKeyType, list[tuple[int, int, tuple[str, ...], Literal["f", "i", "u"]]]
        ] = {}
        self._mutable_nd_cached_key: CompiledKernelKeyType | None = None
        self._mutable_nd_cached_val: list[tuple[int, tuple[str, ...]]] = []
        self._tensor_unwrap_indices: tuple[int, ...] | None = None
        # C1a fast lane: args-identity tuple -> (t_kernel, cached_launch_ctx,
        # kernel_cpp, compiled_kernel_data). Populated only for kernels whose
        # guard chain is statically empty (no struct-ndarray args); every keyed
        # ndarray is weakref-guarded to drop entries on death. The guards live
        # in the parallel ``_c1_lane_refs`` dict (same keys, kept in lockstep)
        # so the entry tuple's historical 6-slot layout is unchanged for
        # downstream consumers that unpack it (mujoqo plan.py).
        # QD_LAUNCH_FAST=1 enables. (2026-12-03, §76 追踪十四: 曾默认翻 OFF —
        # C1 stale-args 命中致 from_numpy H2D 写静默失效(12 行复现器, .so
        # 单变量 A/B 铁证: QD_LAUNCH_FAST=0 即恢复 1.0)。stale 机制 = 新 .so
        # arg 语义 × C1 缓存宿主指针的交互。
        # 2026-12-14 Q1W2 重启用: ①§76 的设备写失效在当前 master 不再复现
        # (CPU+CUDA id 复用/重填风暴复现器各 40 轮零失败, d0ce69e 实测);
        # ②命中路径补同步弱引用存活校验(下方 __call__), 关闭"死对象条目在
        # 回调落地前被 id 复用命中"的理论窗口 — 回调失效是异步兜底, ref()
        # 查询是同步裁决; ③rod w1 A/B: lane ON 2427/2376 vs OFF 2417/2339
        # steps/s — mujoqo plan.py 的 C2 快照车道在 C1 开启时自退(只读消费
        # 方守卫), rod 实测不吃亏。QD_LAUNCH_FAST=0 仍可整体关闭。)
        self._c1_lane: dict | None = (
            {} if os.environ.get("QD_LAUNCH_FAST", "1") != "0" else None
        )
        self._c1_lane_refs: dict | None = (
            {} if os.environ.get("QD_LAUNCH_FAST", "1") != "0" else None
        )
        self._c1_lane_grads: dict = {}
        self._c1_last_ctx_key = None
        impl.on_reset(self._on_reset)

    def ast_builder(self) -> ASTBuilder:
        assert self.kernel_cpp is not None
        return self.kernel_cpp.ast_builder()

    def reset(self) -> None:
        self.runtime = impl.get_runtime()
        self.materialized_kernels = {}
        self.compiled_kernel_data_by_key = {}
        self._last_compiled_kernel_data = None
        self.src_ll_cache_observations = SrcLlCacheObservations()
        self.fe_ll_cache_observations = FeLlCacheObservations()
        # C1a fast-lane entries bind the previous program's t_kernel/ckd with
        # raw device pointers. Surviving Python objects (data-oriented structs
        # whose ids outlive reset) can re-hit them and launch into freed
        # runtime memory (Bus error, A58 regression package). The slow path is
        # the semantic authority: drop the whole lane and let it repopulate.
        self._c1_lane = (
            {} if os.environ.get("QD_LAUNCH_FAST", "1") != "0" else None
        )
        self._c1_lane_refs = (
            {} if os.environ.get("QD_LAUNCH_FAST", "1") != "0" else None
        )
        self._c1_lane_grads = {}
        lcbc = getattr(self, "launch_context_buffer_cache", None)
        if lcbc is not None:
            lcbc._launch_ctx_cache.clear()
            lcbc._launch_ctx_cache_tracker.clear()

    def _on_reset(self) -> None:
        """Release cached arguments and launch metadata when the runtime publishes a reset."""
        # Specialization identifiers restart with the mapper; discard their launch metadata together.
        self.mapper = KernelSpecializationMapper(self.arg_metas, self.template_slot_locations)
        self.kernel_cpp = None
        self._last_launch_key = None
        self.used_py_dataclass_parameters_by_key_enforcing.clear()
        self._struct_ndarray_launch_info_by_key.clear()
        self._launch_infos_for_root_dataclasses_in_data_oriented_by_key.clear()
        self._runtime_scalar_launch_infos_by_compiled_kernel_key.clear()
        self._mutable_nd_cached_key = None
        self._mutable_nd_cached_val = []
        self._tensor_unwrap_indices = None
        self.launch_context_buffer_cache = LaunchContextBufferCache()
        self.launch_observations = LaunchObservations()

    def _try_load_fastcache(self, args: tuple[Any, ...], key: "CompiledKernelKeyType") -> set[str] | None:
        """Two-phase fastcache lookup: L1 (source+config, no args) for pruning info, then a narrow args walk over
        those paths for the L2 key, its entry, and the artifact.

        Returns non-None - letting ``materialize`` skip pass 0 - only if all of phase 2 succeeds, artifact load
        included. Pass 0 is what populates pruning info for every called ``@qd.func``, so it can only be skipped when
        pass 1 runs in ``only_parse_function_def`` mode and never enters a callee body; otherwise the build fails
        looking up callee variables in an empty used-set ("Name __qd_... is not defined").

        Sets ``self._l1_key``, ``self._pruning_paths_from_l1`` and ``self.fast_checksum``, all read after the compile
        by ``_maybe_persist_l1_and_set_l2_key``.
        """
        self._l1_key = None  # type: ignore[attr-defined]
        self._pruning_paths_from_l1 = None  # type: ignore[attr-defined]
        self.fast_checksum = None
        if self.runtime.src_ll_cache and self.quadrants_callable and self.quadrants_callable.is_pure:
            kernel_source_info, _src = get_source_info_and_src(self.func)
            self._kernel_source_info_cached = kernel_source_info  # reused by materialize / launch_kernel
            self._l1_key = src_hasher.make_source_config_key(kernel_source_info)

            # Phase 1: L1 lookup - pruning info only, no args walk yet.
            pruning_paths, cached_graph_do_while_levels = src_hasher.load_pruning_info(self._l1_key)
            if pruning_paths is None:
                # ``cache_key_generated`` stays False: it means "fastcache produced a valid L2 args hash", and whether
                # the narrow args walk will succeed isn't known until after the compile.
                return None
            self._pruning_paths_from_l1 = pruning_paths

            # Phase 2: narrow args hash + L2 lookup.
            narrow_args_hash = src_hasher.compute_narrow_args_hash(
                self.raise_on_templated_floats, kernel_source_info, args, self.arg_metas, pruning_paths
            )
            if narrow_args_hash is None:
                # Recognised-but-unsupported tensor-like (Field / MatrixField): leaving ``fast_checksum`` None keeps any
                # L2 entry from being written for this call.
                return None
            self.fast_checksum = src_hasher.make_full_cache_key(self._l1_key, narrow_args_hash)
            # M120: per-kernel compile options change codegen but not the source
            # or the args hash, so they must split the L2 mapping (fast_checksum
            # -> frontend_cache_key); otherwise two option variants of the same
            # source overwrite each other's entry and load the wrong artifact.
            if self._qd_kernel_options:
                options_sig = repr(sorted(self._qd_kernel_options.items(), key=lambda kv: kv[0]))
                self.fast_checksum = src_hasher.hash_iterable_strings((self.fast_checksum, options_sig))
            self.src_ll_cache_observations.cache_key_generated = True

            cache_value = src_hasher.load(self.fast_checksum)
            if cache_value is not None:
                frontend_cache_key = cache_value.frontend_cache_key
                self.src_ll_cache_observations.cache_validated = True
                prog = impl.get_runtime().prog
                self.compiled_kernel_data_by_key[key] = prog.load_fast_cache(
                    frontend_cache_key,
                    self.func.__name__,
                    prog.config(),
                    prog.get_device_caps(),
                )
                if self.compiled_kernel_data_by_key[key]:
                    self.src_ll_cache_observations.cache_loaded = True
                    self.used_py_dataclass_parameters_by_key_enforcing[key] = cache_value.used_py_dataclass_parameters
                    # Fast-cache restore skips AST transformation, so rebuild the AST-transformer-produced metadata from
                    # the cache value: nested graph_do_while level table (with the AST-resolved flat C++ arg-id) plus
                    # the per-checkpoint yield_on / user-label tables. Mirrors what `function_def_transformer.py` +
                    # `checkpoint_transformer.py` + `build_While` would have written. L1's copy of the level table is
                    # deliberately not consulted here: it is shared by every specialization, and a `qd.graph_do_while`
                    # inside a `qd.static` branch belongs to only some of them.
                    _cached_levels = cache_value.graph_do_while_levels
                    if _cached_levels:
                        self.graph_do_while_levels = [
                            GraphDoWhileLevel(cond_arg_name=name, parent_id=parent, cond_cpp_arg_id=cpp_arg_id)
                            for name, parent, cpp_arg_id in _cached_levels
                        ]
                        self.graph_do_while_arg = self.graph_do_while_levels[0].cond_arg_name
                    if cache_value.checkpoint_yield_on_args:
                        self.checkpoint_yield_on_args = list(cache_value.checkpoint_yield_on_args)
                        self.checkpoint_yield_on_cpp_arg_ids = list(cache_value.checkpoint_yield_on_cpp_arg_ids)
                        # Pydantic coerces IntEnum -> int at CacheValue construction time, so the raw labels are plain
                        # ints after JSON round-trip. ``checkpoint_user_label_enum_qualnames`` carries the parallel
                        # ``module.ClassQualName.MEMBER`` strings that ``_resolve_intenum_member`` uses to rebuild the
                        # original ``IntEnum`` member -- preserving the documented contract that
                        # ``qd.checkpoint(Stage.X, ...)`` surfaces as ``Stage.X`` (not the raw int) on
                        # ``status.checkpoint``. Older v3 caches predate the qualname column, so we default any missing
                        # slots to ``None`` -> raw-int fallback (the same behaviour they had on v3).
                        raw_labels = list(cache_value.checkpoint_user_labels_by_cp_id)
                        qualnames = list(cache_value.checkpoint_user_label_enum_qualnames) or [None] * len(raw_labels)
                        if len(qualnames) != len(raw_labels):
                            qualnames = [None] * len(raw_labels)
                        self.checkpoint_user_labels_by_cp_id = [
                            src_hasher._resolve_intenum_member(qn, lbl) for qn, lbl in zip(qualnames, raw_labels)
                        ]
                    return cache_value.used_py_dataclass_parameters
            # L2 miss or artifact load failed: report cold, so ``materialize`` runs pass 0 + pass 1 and populates
            # per-callee pruning info. ``fast_checksum`` stays set, so a fresh L2 entry is written after the compile.
            # L1's level table seeds the cold-compile path until the AST transformer repopulates it.
            if cached_graph_do_while_levels and not self.graph_do_while_levels:
                self.graph_do_while_levels = [
                    GraphDoWhileLevel(cond_arg_name=name, parent_id=parent, cond_cpp_arg_id=cpp_arg_id)
                    for name, parent, cpp_arg_id in cached_graph_do_while_levels
                ]
                self.graph_do_while_arg = self.graph_do_while_levels[0].cond_arg_name
            return None

        if self.quadrants_callable and not self.quadrants_callable.is_pure and self.runtime.print_non_pure:
            # The bit in caps should not be modified without updating corresponding test
            # freetext can be freely modified.
            # As for why we are using `print` rather than eg logger.info, it is because this is only printed when
            # qd.init(print_non_pure=..) is True. And it is confusing to set that to True, and see nothing printed.
            print(f"[NOT_PURE] Debug information: not pure: {self.func.__name__}")
        return None

    def materialize(self, key: "CompiledKernelKeyType | None", py_args: tuple[Any, ...], arg_spec_sigs=None):
        if key is None:
            key = (self.func, 0, self.autodiff_mode)
        if key in self.materialized_kernels:
            return

        # Deprecation warning: passing a ``@dataclasses.dataclass`` instance through a ``qd.Template``-annotated kernel
        # parameter was never an intentional Quadrants pattern. It works inadvertently because the template walker
        # happens to handle dataclass-shaped objects, but the supported annotation for a ``@dataclasses.dataclass`` is
        # the dataclass type itself (flat-by-fields path). We fire the warning here, after the ``materialized_kernels``
        # cache-hit early return above, so it only runs on the first compile for each unique specialization signature -
        # zero cost on the steady-state launch hot path. Doubly-decorated objects (``@qd.data_oriented`` over
        # ``@dataclasses.dataclass``) are excluded because that combination is a legitimate pattern routed through the
        # data-oriented path.
        for arg_meta, val in zip(self.arg_metas, py_args):
            ann = arg_meta.annotation
            if ann is not template and type(ann) is not template:
                continue
            if dataclasses.is_dataclass(val) and not isinstance(val, type) and not is_data_oriented(val):
                warnings.warn(
                    f"Kernel {self.func.__qualname__!r} parameter {arg_meta.name!r}: passing a "
                    "@dataclasses.dataclass instance into a qd.Template-annotated kernel parameter was "
                    "never intended to be supported, and only works inadvertently. Use the dataclass type "
                    f"itself as the annotation instead (e.g. `def {self.func.__name__}({arg_meta.name}: "
                    f"{type(val).__name__}, ...)`). In a future release this will become an error.",
                    DeprecationWarning,
                    stacklevel=4,
                )

        if _kernel_coverage_enabled():
            from . import _kernel_coverage  # pylint: disable=import-outside-toplevel

            _kernel_coverage.ensure_field_allocated()

        with self.runtime.compilation_lock:
            if key in self.materialized_kernels:
                return

            # C0-S: a cache miss means the AST is about to re-walk and bind
            # whatever the template args reference.  If any captured field
            # was born under a runtime that has since been cleared (a later
            # qd.init()), its SNode* points into a freed Program -- compile
            # would assert/corrupt.  Shallow-walk the args (one-time per
            # specialization; hot launches take the cache-hit early return
            # above) and refuse loudly.
            runtime_now = impl.get_runtime()
            for _a in py_args:
                _attrs = getattr(_a, "__dict__", None)
                if not _attrs:
                    continue
                for _v in _attrs.values():
                    _exprs = getattr(_v, "vars", None)
                    if not _exprs:
                        continue
                    for _e in _exprs:
                        _rt = getattr(_e, "_qd_owner_runtime", None)
                        if _rt is None or _rt is runtime_now or not _rt.cleared:
                            continue
                        # Union note (2026-10-11, S-guard composition): captures
                        # stamped with the stale-field generation are refused
                        # precisely when they enter compiled IR
                        # (impl.subscript -> Field._check_not_stale); refusing
                        # them here too would reject kernels that merely carry a
                        # stale field without reading it
                        # (tests/python/test_stale_field.py scan_nd). The coarse
                        # walk stays as the net for captures that lack the
                        # generation guard.
                        if getattr(_v, "_qd_generation", None) is not None:
                            continue
                        raise QuadrantsRuntimeError(
                            f"Kernel {self.func.__qualname__!r} captures a field created "
                            "under a quadrants runtime that has been reset by a later "
                            "qd.init(); the field's SNode references freed memory. "
                            "Re-create the fields and kernel under the current runtime."
                        )

            # Headless amdgpu compile-only (amd_support P0-2): runtime
            # materialization builds SNode trees (device data buffers) —
            # pure compilation needs none of them, and headless has no
            # device to host a root buffer. Guard = env + amdgpu arch so
            # CUDA/Metal/CPU runtimes are untouched.
            if os.environ.get("QD_AMDGPU_MCPU"):
                from quadrants._lib import core as _qd_core  # noqa: PLC0415 — cold path

                headless_amdgpu = (
                    os.environ.get("QD_AMDGPU_MCPU")
                    and impl.current_cfg().arch == _qd_core.amdgpu
                )
            else:
                headless_amdgpu = False
            if not headless_amdgpu:
                self.runtime.materialize()
            used_py_dataclass_parameters = self._try_load_fastcache(py_args, key)
            kernel_name = f"{self.func.__name__}_c{self.kernel_name_hash}_{key[1]}"
            _logging.trace(f"Materializing kernel {kernel_name} in {self.autodiff_mode}...")

            pruning = Pruning(kernel_used_parameters=used_py_dataclass_parameters)
            range_begin = 0 if used_py_dataclass_parameters is None else 1
            runtime = impl.get_runtime()
            kernel_ctx = KernelCompileContext(self, pruning, key)
            for _pass in range(range_begin, 2):
                kernel_ctx.current_pass = KernelCompilePassContext(_pass)
                if _pass == 0:
                    pruning.pass_0_ran = True
                if _pass >= 1:
                    pruning.enforce()
                tree, ctx = self.get_tree_and_ctx(
                    kernel_compile_context=kernel_ctx,
                    py_args=py_args,
                    template_slot_locations=self.template_slot_locations,
                    arg_spec_sigs=arg_spec_sigs,
                )
                runtime._current_kernel_compile_context = ctx.kernel_compile_context

                if self.autodiff_mode != _NONE:
                    KernelSimplicityASTChecker(self.func).visit(tree)

                quadrants_ast_generator = ASTGenerator(
                    ctx=ctx,
                    kernel_name=kernel_name,
                    current_kernel=self,
                    only_parse_function_def=self.compiled_kernel_data_by_key.get(key) is not None,
                    tree=tree,
                    dump_ast=os.environ.get("QD_DUMP_AST", "") == "1" and _pass == 1,
                )
                quadrants_kernel = impl.get_runtime().prog.create_kernel(
                    quadrants_ast_generator, kernel_name, self.autodiff_mode
                )
                if _pass == 1:
                    assert key not in self.materialized_kernels
                    self.materialized_kernels[key] = quadrants_kernel
                    # M120: forward per-kernel compile options onto the C++
                    # Kernel before its first (lazy, at launch) compile. Options
                    # enter the C++ offline-cache key, so cached variants stay
                    # disjoint.
                    if self._qd_kernel_options:
                        quadrants_kernel.set_kernel_options(
                            fast_math=self._qd_kernel_options.get("fast_math"),
                            block_dim=self._qd_kernel_options.get("block_dim"),
                            min_blocks=self._qd_kernel_options.get("min_blocks"),
                            maxnreg=self._qd_kernel_options.get("maxnreg"),
                            fp_contract=self._qd_kernel_options.get("fp_contract"),
                        )
                    self._struct_ndarray_launch_info_by_key[key] = kernel_ctx.current_pass.struct_ndarray_launch_info
                    # Both folds bring data_oriented member accesses into the kernel's used-flat-names set, which
                    # dataclass-arg expansion is the only other contributor to. Without them the narrow args hash walks
                    # nothing for a data_oriented arg, and a change of member dtype or value cannot invalidate the cache
                    # entry.
                    pruning.fold_struct_nd_paths(self._struct_ndarray_launch_info_by_key.get(key, []), self.arg_metas)
                    pruning.fold_kernel_arg_chain_paths()
                    # Keep these maps empty for kernels without member inputs, avoiding per-key lookups at launch.
                    if kernel_ctx.current_pass.launch_infos_for_root_dataclasses_in_data_oriented:
                        self._launch_infos_for_root_dataclasses_in_data_oriented_by_key[key] = (
                            kernel_ctx.current_pass.launch_infos_for_root_dataclasses_in_data_oriented
                        )
                    runtime_scalar_launch_infos = kernel_ctx.current_pass.runtime_scalar_launch_infos
                    if runtime_scalar_launch_infos:
                        self._runtime_scalar_launch_infos_by_compiled_kernel_key[key] = runtime_scalar_launch_infos
                else:
                    # Propagate used-sets across call edges to a fixpoint (order-independent) before
                    # collapsing flat names to their used prefixes below.
                    pruning.propagate_fixpoint()
                    for used_parameters in pruning.used_vars_by_func_id.values():
                        new_used_parameters = set()
                        for param in used_parameters:
                            split_param = param.split("__qd_")
                            for i in range(len(split_param), 1, -1):
                                joined = "__qd_".join(split_param[:i])
                                if joined in new_used_parameters:
                                    break
                                new_used_parameters.add(joined)
                        used_parameters.clear()
                        used_parameters.update(new_used_parameters)
                    self.used_py_dataclass_parameters_by_key_enforcing[key] = pruning.used_vars_by_func_id[
                        Pruning.KERNEL_FUNC_ID
                    ]
                runtime._current_kernel_compile_context = None

            self._maybe_persist_l1_and_set_l2_key(key, py_args)

    def _maybe_persist_l1_and_set_l2_key(self, key: "CompiledKernelKeyType", py_args: tuple[Any, ...]) -> None:
        """Thin delegate to ``src_hasher.persist_l1_and_set_l2_key``; see that function's docstring for behaviour."""
        new_fast_checksum, generated = src_hasher.persist_l1_and_set_l2_key(
            l1_key=getattr(self, "_l1_key", None),
            kernel_source_info=getattr(self, "_kernel_source_info_cached", None),
            used_py_dataclass_parameters=self.used_py_dataclass_parameters_by_key_enforcing.get(key),
            visited_functions=self.visited_functions,
            graph_do_while_levels=[
                (level.cond_arg_name, level.parent_id, level.cond_cpp_arg_id) for level in self.graph_do_while_levels
            ]
            or None,
            pruning_paths_from_l1=getattr(self, "_pruning_paths_from_l1", None),
            fast_checksum=self.fast_checksum,
            raise_on_templated_floats=self.raise_on_templated_floats,
            py_args=py_args,
            arg_metas=self.arg_metas,
        )
        # Assigned even when ``generated`` is False: that is also how a re-keyed L2 entry comes back.
        self.fast_checksum = new_fast_checksum
        if generated:
            self.src_ll_cache_observations.cache_key_generated = True

    def launch_kernel(
        self,
        key,
        t_kernel: KernelCxx,
        compiled_kernel_data: CompiledKernelData | None,
        *args,
        qd_stream=None,
        _resume_from_checkpoint: int | None = None,
        _graph_materialize_only: bool = False,
    ) -> Any:
        global _GV_IN
        assert len(args) == len(self.arg_metas), f"{len(self.arg_metas)} arguments needed but {len(args)} provided"

        callbacks: list[Callable[[], None]] = []
        launch_ctx = t_kernel.make_launch_context()
        # Special treatment for primitive types is unecessary and detrimental. See 'KernelSpecializationMapper.lookup'
        # for details.
        # A85-era: the same Kernel wrapper serves multiple compiled variants (prune
        # variants). Keying only on the wrapper + arg ids lets two variants whose
        # argument ids collide (allocator address reuse across same-shaped arrays)
        # reuse each other's cached launch context -> `kernel_ == other.kernel_`
        # assertion. Fold the compiled-kernel identity into the hash.
        args_hash: "ArgsHash" = (
            id(t_kernel),
            id(compiled_kernel_data),
            *[arg if type(arg) in _PY_SCALAR_TYPES else id(arg) for arg in args],
        )
        # A cached context also binds grad pointers: an ndarray whose .grad was replaced
        # must miss, even if the stale grad buffer is still alive elsewhere.
        grad_ids = [id(g) for g in (getattr(arg, "grad", None) for arg in args) if g is not None]
        if grad_ids:
            args_hash = (*args_hash, *grad_ids)
        # A85/A86: launch 期 grad 缓冲身份追踪(QD_LAUNCH_TRACE=1 门控; 追踪 reverse
        # 链 launch 序/grad 绑定 id/可注册 runtime.a86_watch={id(arr): 名} 看范数流)
        # (2026-12-03, 显式流 AD 正确性专项 §六十二): 插桩双门改运行时读 —
        # QD_TRACE_GB=1 打发射序行(逐调用), QD_TRACE_GV=1 打全 ndarray 参数
        # PRE/POST 范数(数据面+grad 面反向逐核 checksum 用)。QD_LAUNCH_TRACE
        # 保留单一职责 = 导入期禁 C1 fast lane(捕获/trace 协议前置)。
        if _QD_TRACE_GB:
            _adm = str(getattr(self, "autodiff_mode", ""))
            _nm = getattr(self.func, '__name__', '?')
            _gi = [(k, id(arg.grad) if getattr(arg, 'grad', None) is not None else None)
                   for k, arg in zip(range(len(args)), args)
                   if hasattr(arg, 'grad')]
            print(f"  [gb] {'REV' if 'REVERSE' in _adm else 'fwd'} {_nm}#{id(self) % 100000}: {_gi}", flush=True)
        if _QD_TRACE_GV and not _GV_IN:
            _GV_IN = True
            _adm = str(getattr(self, "autodiff_mode", ""))
            _nm = getattr(self.func, '__name__', '?')
            import numpy as _np
            _watch = getattr(impl.get_runtime(), "a86_watch", None)
            if _watch:
                # §六十 GV_ALL 泛化: 对全部 ndarray 参数(含无 grad 的数据缓冲)
                # 做 PRE/POST 范数 — 反向链数据面 1e-4 分叉的写入核定位。
                # _GV_IN 重入闸: _norms 的 to_numpy 会发射 ext_arr 核, 防递归爆炸。
                try:
                    def _norms():
                        out = []
                        for k, a in zip(range(len(args)), args):
                            nm = _watch.get(id(a))
                            if nm is None:
                                g = getattr(a, "grad", None)
                                nm = _watch.get(id(g)) if g is not None else None
                            if nm is None:
                                continue
                            arr = a.grad if (getattr(a, "grad", None) is not None and _watch.get(id(a)) is None) else a
                            try:
                                out.append((f"{nm}@{k}", float(_np.linalg.norm(arr.to_numpy()))))
                            except Exception:
                                out.append((f"{nm}@{k}", float("nan")))
                        return out
                    print(f"  [gv] PRE  {_nm}: {_norms()}", flush=True)
                    _cb = lambda: print(f"  [gv] POST {_nm}: {_norms()}", flush=True)
                    callbacks.append(_cb)
                finally:
                    _GV_IN = False
        # Stale-cache guard for mutable structs containing ndarrays. Frozen dataclass fields cannot be reassigned, so
        # id(struct) in args_hash is already sufficient. For mutable structs, ndarray attributes can change between
        # calls while the struct id stays the same, so we fold the live ndarray id(s) into the hash.
        # Stale-cache guard for mutable structs containing ndarrays. Frozen dataclass fields cannot be reassigned, so
        # id(struct) in args_hash is already sufficient. For mutable structs, ndarray attributes can change between
        # calls while the struct id stays the same, so we fold the live ndarray id(s) into the hash.
        #
        # The predicate must catch any "host container in which ndarray member references can be reassigned at
        # runtime" case. Non-frozen dataclasses have ``__hash__ is None`` (Python sets it when ``eq=True,
        # frozen=False``), so they hit the first arm. ``@qd.data_oriented`` classes inherit ``object.__hash__`` so the
        # ``__hash__ is None`` check is False for them — we need a separate arm. Without it, ``state.x = other_nd`` on
        # the same data_oriented instance would not invalidate the launch-context cache and the kernel would re-launch
        # against the stale binding.
        #
        # Mutability must be checked across the *entire* attr-chain, not just the top-level arg. With a frozen outer
        # container wrapping a mutable inner container that holds the ndarray (e.g. frozen dataclass -> data_oriented
        # -> ndarray), id(outer) alone does not capture leaf rebinding because the inner container can still reassign
        # ``.x``. So we OR-fold the mutability check across every parent along ``chain`` from the root down to (but
        # excluding) the leaf attribute - see ``chain_has_mutable_container``.
        #
        # ``@qd.data_oriented(stable_members=True)`` opts out of the walk below: the user has promised that ndarray
        # members are never reassigned. It is a launch-time hint only, with no bearing on fastcache keys.
        if key != self._mutable_nd_cached_key:
            if self._struct_ndarray_launch_info_by_key:
                struct_nd_info = self._struct_ndarray_launch_info_by_key.get(key)
                if struct_nd_info:
                    self._mutable_nd_cached_val = [
                        (idx, chain)
                        for _, idx, chain in struct_nd_info
                        if not type(args[idx]).__dict__.get("_qd_stable_members")
                        and chain_has_mutable_container(args, idx, chain)
                    ]
                else:
                    self._mutable_nd_cached_val = []
            else:
                self._mutable_nd_cached_val = []
            self._mutable_nd_cached_key = key
        if self._mutable_nd_cached_val:
            args_hash = (
                *args_hash,
                *(id(self._get_live_container_member(args, idx, chain)) for idx, chain in self._mutable_nd_cached_val),
            )
        self._c1_last_ctx_key = args_hash
        if not self.launch_context_buffer_cache.populate_launch_ctx_from_cache(args_hash, launch_ctx):
            launch_ctx_buffer: dict[KernelBatchedArgType, list[tuple]] = defaultdict(list)
            actual_argument_slot = 0
            is_launch_ctx_cacheable = True
            template_num = 0
            i_out = 0
            # `checkpoint_yield_on_cpp_arg_ids` is populated at AST-build time (see
            # `CheckpointTransformer.build_checkpoint_with`); no per-arg name match is needed here. The launch path
            # below forwards the table to the launch context with a single `forward_yield_on_table_to_ctx` call.
            for i_in, val in enumerate(args):
                needed_ = self.arg_metas[i_in].annotation
                if needed_ is template or type(needed_) is template:
                    template_num += 1
                    i_out += 1
                    continue
                if (
                    val is None
                    and self.arg_metas[i_in].optional
                    and type(self.arg_metas[i_in].annotation) is ndarray_type.NdarrayType
                ):
                    # Optional ndarray + None is specialized away at compile time, so it consumes no runtime arg.
                    continue
                # An all-Field dataclass unwraps to zero launch-context slots, so skip _recursive_set_args(). That also
                # skips its provided-is-needed type check, so only shortcut when _qd_all_field is cached True for THIS
                # exact annotation (proof the check already ran and passed for it) - hence the per-annotation id() key.
                _all_field_cache = getattr(val, "_qd_all_field", None)
                if _all_field_cache is not None and getattr(needed_, _FIELDS, None) is not None:
                    _af_hit = _all_field_cache.get(id(needed_))
                    if _af_hit is not None and _af_hit[0] is needed_ and _af_hit[1]:
                        continue
                # `graph_do_while_levels[*].cond_cpp_arg_id` is also populated at AST-build time (see
                # `ASTTransformer.build_While` -> `_resolve_ndarray_kernel_arg_id`), so the launch path forwards it
                # directly below without per-arg name matching here. This uniformly handles bare parameter conditions
                # (`qd.graph_do_while(counter)`) and `@qd.data_oriented` member conditions
                # (`qd.graph_do_while(self.counter)`).
                num_args_, is_launch_ctx_cacheable_ = self._recursive_set_args(
                    self.used_py_dataclass_parameters_by_key_enforcing[key],
                    self.arg_metas[i_in].name,
                    launch_ctx,
                    launch_ctx_buffer,
                    needed_,
                    type(val),
                    val,
                    i_out - template_num,
                    actual_argument_slot,
                    callbacks,
                )
                i_out += num_args_
                if type(val) in _PY_SCALAR_TYPES:
                    is_launch_ctx_cacheable_ = True  # value is part of args_hash
                is_launch_ctx_cacheable &= is_launch_ctx_cacheable_

            if self._launch_infos_for_root_dataclasses_in_data_oriented_by_key:
                launch_infos = self._launch_infos_for_root_dataclasses_in_data_oriented_by_key.get(key, ())
                for arg_idx, path, flat_name, dataclass_type in launch_infos:
                    dataclass_instance = self._get_live_container_member(args, arg_idx, path)
                    num_args, cacheable = self._recursive_set_args(
                        self.used_py_dataclass_parameters_by_key_enforcing[key],
                        flat_name,
                        launch_ctx,
                        launch_ctx_buffer,
                        dataclass_type,
                        type(dataclass_instance),
                        dataclass_instance,
                        i_out - template_num,
                        actual_argument_slot,
                        callbacks,
                    )
                    i_out += num_args
                    is_launch_ctx_cacheable &= cacheable

            struct_nd_info = self._struct_ndarray_launch_info_by_key.get(key)
            if struct_nd_info:
                self._set_struct_ndarray_args(struct_nd_info, args, launch_ctx_buffer, is_launch_ctx_cacheable)

            # Kernels without registered scalar members skip the per-key lookup.
            if self._runtime_scalar_launch_infos_by_compiled_kernel_key:
                runtime_scalar_launch_infos = self._runtime_scalar_launch_infos_by_compiled_kernel_key.get(key)
                if runtime_scalar_launch_infos:
                    self._set_struct_primitive_args(runtime_scalar_launch_infos, args, launch_ctx_buffer)
                    # Lifted primitives are read fresh from the live object on every launch (that is the whole point),
                    # so the prepared launch context must not be cached under ``args_hash`` (the hash keys on object
                    # id, not primitive value, so a cached context would serve stale values when the user mutates the
                    # member). Marking it non-cacheable keeps this kernel correct at the cost of rebuilding each launch.
                    is_launch_ctx_cacheable = False

            kernel_args_count_by_type = defaultdict(int)
            kernel_args_count_by_type.update(
                {key: len(launch_ctx_args) for key, launch_ctx_args in launch_ctx_buffer.items()}
            )
            self.launch_stats = LaunchStats(kernel_args_count_by_type=kernel_args_count_by_type)

            # All arguments to context in batches to mitigate overhead of calling Python bindings repeatedly.
            # This is essential because calling any pybind11 function is adding ~180ns penalty no matter what.
            # Note that we are allowed to do this because Quadrants Launch Kernel context is storing the input
            # arguments in an unordered list. The actual runtime (gfx, llvm...) will later query this context
            # in correct order.
            if launch_ctx_args := launch_ctx_buffer.get(_FLOAT):
                launch_ctx.set_args_float(*zip(*launch_ctx_args))  # type: ignore
            if launch_ctx_args := launch_ctx_buffer.get(_INT):
                launch_ctx.set_args_int(*zip(*launch_ctx_args))  # type: ignore
            if launch_ctx_args := launch_ctx_buffer.get(_UINT):
                launch_ctx.set_args_uint(*zip(*launch_ctx_args))  # type: ignore
            if launch_ctx_args := launch_ctx_buffer.get(_QD_ARRAY):
                launch_ctx.set_args_ndarray(*zip(*launch_ctx_args))  # type: ignore
            if launch_ctx_args := launch_ctx_buffer.get(_QD_ARRAY_WITH_GRAD):
                launch_ctx.set_args_ndarray_with_grad(*zip(*launch_ctx_args))  # type: ignore

            if is_launch_ctx_cacheable and args_hash is not None:
                self.launch_context_buffer_cache.cache(t_kernel, args_hash, launch_ctx, launch_ctx_buffer)

        try:
            prog = impl.get_runtime().prog
            if not compiled_kernel_data:
                # Store Quadrants program config and device cap for efficiency because they are used at multiple places
                prog_config = prog.config()
                prog_device_cap = prog.get_device_caps()

                compile_result: CompileResult = prog.compile_kernel(prog_config, prog_device_cap, t_kernel)
                compiled_kernel_data = compile_result.compiled_kernel_data
                if compile_result.cache_hit:
                    self.fe_ll_cache_observations.cache_hit = True
                if self.fast_checksum:
                    src_hasher.store(
                        compile_result.cache_key,
                        self.fast_checksum,
                        self.visited_functions,
                        self.used_py_dataclass_parameters_by_key_enforcing[key],
                        graph_do_while_levels=[  # type: ignore[reportCallIssue]
                            (level.cond_arg_name, level.parent_id, level.cond_cpp_arg_id)
                            for level in self.graph_do_while_levels
                        ],
                        checkpoint_yield_on_args=list(self.checkpoint_yield_on_args),
                        checkpoint_yield_on_cpp_arg_ids=list(self.checkpoint_yield_on_cpp_arg_ids),
                        checkpoint_user_labels_by_cp_id=list(self.checkpoint_user_labels_by_cp_id),
                    )
                    self.src_ll_cache_observations.cache_stored = True
            self._last_compiled_kernel_data = compiled_kernel_data
            launch_ctx.use_graph = self.use_graph and _GRAPH_ENABLED
            if launch_ctx.use_graph:
                # §4.3 launch 前持针校验门 (P0 修订域, backend 设计文档
                # §10.3): GraphExec 登记的 pinned_buffers 必须 replay 时仍处
                # pin 存活态, 违规拒绝 launch — 不许带悬垂 storage 起飞.
                # 默认态(无登记 exec)为 no-op, 未用图路径逐字不变; lazy
                # import 使非图 launch 零开销零接触.
                from quadrants.lang._graph_contract import validate_pinned_graph_launch

                validate_pinned_graph_launch()
            if self.use_graph and qd_stream is not None:
                raise RuntimeError(
                    "qd_stream is not compatible with graph=True kernels. "
                    "See docs/source/user_guide/streams.md for details."
                )
            for _gdw_level in self.graph_do_while_levels:
                launch_ctx.add_graph_do_while_level(_gdw_level.cond_cpp_arg_id, _gdw_level.parent_id)
            # Single `use_checkpoints` gate around the entire checkpoint-wiring block so non-checkpoint kernels skip
            # both per-launch checks (yield-on table forward + resume_point copy) with one attribute lookup. Matches
            # the equivalent fast-path gate in `__call__`.
            if self.use_checkpoints:
                if self.checkpoint_yield_on_args:
                    _checkpoint_helpers.forward_yield_on_table_to_ctx(self, launch_ctx)
                # `_resume_from_checkpoint` is `None` for fresh launches (host-side default 0 in
                # `LaunchContextBuilder`, which means "run every checkpoint"). When `Kernel.resume` plumbs an int
                # through, copy it onto the launch context so the GraphManager's `launch_cached_graph` memcpys it into
                # the device-side `resume_point` slot instead of clearing to 0. Slice 2 implementation;
                # pre-CUDA-12.4 / non-CUDA backends ignore the value since they don't have a resume_point slot today
                # (slices 4-6 will add an indirect-dispatch equivalent).
                if _resume_from_checkpoint is not None:
                    launch_ctx.resume_from_checkpoint = int(_resume_from_checkpoint)
            stream_handle = qd_stream.handle if qd_stream is not None else 0
            if stream_handle:
                prog.set_current_cuda_stream(stream_handle)
            try:
                if _graph_materialize_only:
                    # P1-5 显式图物化器 (amd_support 调研档 §11.6): 终站停在
                    # build+instantiate, 不发射件 — launch 语义零触碰。
                    # 回传资格布尔 (True=已建/False=不适用)。
                    return prog.materialize_graph(compiled_kernel_data, launch_ctx)
                prog.launch_kernel(compiled_kernel_data, launch_ctx)
            finally:
                if stream_handle:
                    prog.reset_current_cuda_stream()
        except Exception as e:
            e = handle_exception_from_cpp(e)
            if impl.get_runtime().print_full_traceback:
                raise e
            raise e from None

        for callback in callbacks:
            callback()

        return_type = self.return_type
        if return_type or self.has_print:
            if qd_stream is not None and self.has_print and not return_type:
                qd_stream.synchronize()
            runtime_ops.sync()

        if not return_type:
            return None
        if len(return_type) == 1:
            return self.construct_kernel_ret(launch_ctx, return_type[0], (0,))
        return tuple([self.construct_kernel_ret(launch_ctx, ret_type, (i,)) for i, ret_type in enumerate(return_type)])

    def materialize_graph(self, *py_args) -> bool:
        """P1-5 显式图物化器 (amd_support 调研档 §11.6): 建图+实例化, 不发射件。

        返回 True = graph 路径资格成立且缓存图已就绪 (后续发射只付发射价,
        首发射不再隐付建图税); False = 资格不成立 (kernel 未声明 graph=True /
        捕获窗内 / 后端无图支持 — 后端拒绝如 amdgpu headless 走响亮异常)。
        参数形与发射一致 (host ndarray 外部数组同款签名路径); 与 __call__ 的
        差异 = 不经 fuse_args/Tensor 解包/checkpoint resume 面 (物化面 v1 口
        径, 裸 positional 参数)。
        """
        # launch 路径在 __call__ 里从 runtime config 取该 flag (同 :1487 源)
        # — 物化面不经 __call__, 首用同源补齐 (headless 编译门同款前置)。
        if not hasattr(self, "raise_on_templated_floats"):
            self.raise_on_templated_floats = impl.current_cfg().raise_on_templated_floats
        key = self.ensure_compiled(*py_args)
        kernel_cpp = self.materialized_kernels[key]
        compiled_kernel_data = self.compiled_kernel_data_by_key.get(key, None)
        return self.launch_kernel(key, kernel_cpp, compiled_kernel_data, *py_args, _graph_materialize_only=True)

    def construct_kernel_ret(self, launch_ctx: KernelLaunchContext, ret_type: Any, indices: tuple[int, ...]):
        if isinstance(ret_type, CompoundType):
            return ret_type.from_kernel_struct_ret(launch_ctx, indices)
        if ret_type in primitive_types.integer_types:
            if is_signed(cook_dtype(ret_type)):
                return launch_ctx.get_struct_ret_int(indices)
            return launch_ctx.get_struct_ret_uint(indices)
        if ret_type in primitive_types.real_types:
            return launch_ctx.get_struct_ret_float(indices)
        raise QuadrantsRuntimeTypeError(f"Invalid return type on index={indices}")

    @staticmethod
    def _get_live_container_member(args: tuple[Any, ...], template_arg_idx: int, attr_chain: tuple[str, ...]) -> Any:
        """Read a live member through stored attributes and unwrap a Tensor result."""
        obj = args[template_arg_idx]
        for attr_name in attr_chain:
            obj = getattr(obj, attr_name)
        if type(obj) in _TENSOR_WRAPPER_TYPES:
            obj = obj._unwrap()
        return obj

    @staticmethod
    def _set_struct_ndarray_args(
        launch_info: list,
        args: tuple,
        launch_ctx_buffer: dict,
        is_launch_ctx_cacheable: bool,
    ) -> None:
        """Set ndarray kernel args that were pre-declared from struct template fields during compilation."""
        from quadrants.lang._ndarray import Ndarray  # pylint: disable=C0415

        for arg_id, template_arg_idx, attr_chain in launch_info:
            obj = args[template_arg_idx]
            for attr_name in attr_chain:
                obj = getattr(obj, attr_name)
            if type(obj) in _TENSOR_WRAPPER_TYPES:
                obj = obj._unwrap()
            assert isinstance(obj, Ndarray), f"Expected Ndarray at {attr_chain}, got {type(obj)}"
            v_primal = obj.arr
            v_grad = obj.grad.arr if obj.grad else None
            if v_grad is None:
                launch_ctx_buffer[_QD_ARRAY].append((arg_id, v_primal))
            else:
                launch_ctx_buffer[_QD_ARRAY_WITH_GRAD].append((arg_id, v_primal, v_grad))

    @staticmethod
    def _set_struct_primitive_args(
        launch_info: list,
        args: tuple,
        launch_ctx_buffer: dict,
    ) -> None:
        """Read current scalar member values and supply them to their declared kernel inputs.

        Each attribute chain starts at a data-oriented argument. Values are grouped by dtype kind: ``'f'`` for float,
        ``'i'`` for signed int, and ``'u'`` for unsigned int.

        The dtype kind is frozen at first compile (see ``data_oriented_runtime_scalar_binder``). Binding a ``float`` to
        an arg that was lifted as an integer would silently truncate (``int(1.5) == 1``), so that one lossy direction is
        rejected here rather than corrupting the value; the lossless directions (``int``/``bool`` -> float, and ``bool``
        <-> ``int``) still coerce, matching typed-scalar-arg semantics."""
        for arg_id, template_arg_idx, attr_chain, kind in launch_info:
            obj = args[template_arg_idx]
            for attr_name in attr_chain:
                obj = getattr(obj, attr_name)
            if kind == "f":
                launch_ctx_buffer[_FLOAT].append((arg_id, float(obj)))
            else:
                if type(obj) is float:
                    raise TypeError(
                        f"Scalar member '{'.'.join(attr_chain)}' of a data-oriented argument "
                        f"was declared as an integer kernel argument, but is now a "
                        f"float ({obj!r}); coercing it would truncate. Keep the member's type stable across launches, "
                        f"or declare a floating-point dataclass field if fractional values are needed."
                    )
                if kind == "u":
                    launch_ctx_buffer[_UINT].append((arg_id, int(obj)))
                else:
                    launch_ctx_buffer[_INT].append((arg_id, int(obj)))

    def _c1_lane_pop_key(self, key) -> None:
        # Single drop point for a lane entry so the parallel weakref-guard row
        # (``_c1_lane_refs``, same keys) can never fall out of lockstep.
        self._c1_lane.pop(key, None)
        self._c1_lane_refs.pop(key, None)
        self._c1_lane_grads.pop(key, None)

    def _c1_lane_pop_oldest(self) -> None:
        # FIFO bound (QD_C1_LANE_MAX): the evicted guard row dies with the
        # entry, so no death callback can fire on a newer entry that reused the
        # same id hash (that requires all old keyed args dead first).
        old = next(iter(self._c1_lane))
        self._c1_lane.pop(old, None)
        self._c1_lane_refs.pop(old, None)
        self._c1_lane_grads.pop(old, None)

    def _c1_maybe_populate(self, py_args, key, kernel_cpp, compiled_kernel_data):
        """Fill the C1a fast lane for this args identity, if fully eligible.

        Eligibility (all must hold; any miss simply leaves the lane empty for
        this key and the full path stays authoritative):
        - no struct-ndarray guard chain for this key (mutable containers would
          need the per-call guard re-check);
        - no tensor-unwrap rewrite happened;
        - the launch-context cache holds a binding for this identity;
        - every argument supports weakref (death of any keyed ndarray must
          drop the entry — id reuse must never alias a dead binding).
        """
        if self._mutable_nd_cached_val or self._tensor_unwrap_indices:
            return
        # perf/populate-tape 门(2026-12-02): tape 活跃窗口的发射在命中门处已被
        # 排除(target_tape 检查 — midlayer 需拦截记账), 其 lane 条目在该窗口内
        # 永无命中可能 ⇒ populate 纯空转(实测 AD 周期 477 次无用填充 ~+1ms)。
        if self.runtime.target_tape is not None:
            return
        # perf/grad-gen lane 恢复(2026-12-02): grad 伴随数组重新入 lane。
        # 两个旧方案都被实测否决: ①grad 弱引用群(populate 侧 +2.6ms)②逐命中
        # getattr 校验(~2ms/cycle)。现行方案 = 全局 grad 代数(impl impl.py
        # PyQuadrants.grad_generation, Ndarray._set_grad bump — 仅场创建路径,
        # 稳态 AD 周期原地清零不换对象 ⇒ 代数恒定): populate 记代数、命中一次
        # 整数比较。任何 grad 替换(罕见)自动失效后续命中, 全路径语义权威兜底。
        if self.graph_do_while_levels or self.use_graph:
            return  # graph/do-while launches carry per-launch ctx wiring the lane does not replicate
        if self._struct_ndarray_launch_info_by_key.get(key):
            return
        if compiled_kernel_data is None:
            compiled_kernel_data = self._last_compiled_kernel_data
            if compiled_kernel_data is None:
                return
        t_kernel = self.materialized_kernels[key]
        # Accept bare arg ids plus optional ndarray .grad companion ids (validated on hit).
        ctx_key = self._c1_last_ctx_key
        grad_pairs = tuple((i, id(g)) for i, a in enumerate(py_args) if (g := getattr(a, "grad", None)) is not None)
        if ctx_key is None or len(ctx_key) != len(py_args) + 2 + len(grad_pairs):
            return
        cached_ctx = self.launch_context_buffer_cache._launch_ctx_cache.get(ctx_key)
        if cached_ctx is None:
            return
        import weakref as _wk
        # Scalars are not weakrefable and their ids can be recycled with a
        # different value: store (id, value) pairs and re-validate on hit.
        # Ref types are weakref-guarded so entry death tracking is exact.
        scalars = []
        for a in py_args:
            if isinstance(a, (int, float, bool)):
                scalars.append((id(a), a))
                continue
            try:
                _wk.ref(a)
            except TypeError:
                return  # unknown unweakrefable ref type: stay conservative
            scalars.append((None, None))
        args_hash = tuple(id(a) for a in py_args)
        gen = impl.get_runtime().grad_generation
        if _C1_LANE_STORE_REF:
            refs = []
            for a in py_args:
                if not isinstance(a, (int, float, bool)):
                    refs.append(ReferenceType(a, partial(_c1_lane_evict, self._c1_lane, self._c1_lane_refs, args_hash)))
            self._c1_lane[args_hash] = (t_kernel, cached_ctx, kernel_cpp, compiled_kernel_data, tuple(scalars), impl.get_runtime().prog, gen)
            self._c1_lane_refs[args_hash] = tuple(refs)
            self._c1_lane_grads.pop(args_hash, None)
        else:
            self._c1_lane[args_hash] = (t_kernel, cached_ctx, kernel_cpp, compiled_kernel_data, tuple(scalars), impl.get_runtime().prog, gen)
            self._c1_lane_grads.pop(args_hash, None)
            for a in py_args:
                if not isinstance(a, (int, float, bool)):
                    _wk.finalize(a, _c1_lane_pop, self._c1_lane, args_hash)
        if _C1_LANE_MAX > 0 and len(self._c1_lane) > _C1_LANE_MAX:
            self._c1_lane_pop_oldest()

    def ensure_compiled(self, *py_args: tuple[Any, ...]) -> tuple[Callable, int, AutodiffMode]:
        try:
            instance_id, arg_spec_sigs = self.mapper.lookup(self.raise_on_templated_floats, py_args)
        except Exception as e:
            raise type(e)(f"exception while trying to ensure compiled {self.func}:\n{e}") from e
        key = (self.func, instance_id, self.autodiff_mode)
        self.materialize(key=key, py_args=py_args, arg_spec_sigs=arg_spec_sigs)
        return key

    # For small kernels (< 3us), the performance can be pretty sensitive to overhead in __call__
    # Thus this part needs to be fast. (i.e. < 3us on a 4 GHz x64 CPU)
    @_shell_pop_print
    def __call__(self, *py_args, **kwargs) -> Any:
        global _GV_IN
        qd_stream = kwargs.pop("qd_stream", None)
        # C1a fast lane (QD_LAUNCH_FAST, default on): replay a fully-bound
        # launch for a previously-seen args identity tuple. Eligibility is
        # decided on the slow path (no struct-ndarray guard chain, no fuse
        # rewrite, no tensor unwrap, non-checkpoint, autodiff-free) and every
        # ndarray in the key is weakref-guarded so its death drops the lane
        # entry, so id reuse can never alias a dead binding. Runtime gates
        # (tape / fwd_mode / checkpoints / stream) are re-checked here each
        # call; any miss falls through to the full path below, which remains
        # the semantic authority.
        # plan-F lane 范围修正(2026-12-02): 恢复原始门(_NONE 且无 tape)。
        # _REVERSE lane 实测为纯开销(默认周期反向走 plan fast_call 绕过
        # __call__; eager 反向的 fresh-args 发射恒 miss → weakref 群重填,
        # ~+2ms/cycle)。需要 eager 反向 lane 时 QD_REVERSE_LANE=1 opt-in。
        _rev_lane = _REVERSE == self.autodiff_mode and os.environ.get(
            "QD_REVERSE_LANE", "0") == "1"
        if self._c1_lane is not None and qd_stream is None and not self.use_checkpoints \
                and not self.graph_do_while_levels and not self.use_graph \
                and (self.autodiff_mode == _NONE or _rev_lane) \
                and (self.autodiff_mode == _REVERSE or self.runtime.target_tape is None) \
                and not self.runtime.fwd_mode_manager \
                and not _QD_LAUNCH_TRACE:
            if _C1DBG2:
                fn = getattr(self, 'func', None)
                print('DBG gate PASS:', fn.__name__ if fn else '?', 'ug=', self.use_graph, 'gdl=', self.graph_do_while_levels)
            lane_get = self._c1_lane.get
            key_ids = tuple([id(a) for a in py_args])
            entry = lane_get(key_ids)
            if entry is not None and entry[6] != impl.get_runtime().grad_generation:
                # perf/grad-gen: populate 后发生过任意 grad 替换 — 保守失效。
                self._c1_lane_pop_key(key_ids)
                entry = None
            if entry is not None:
                t_kernel, cached_ctx, kernel_cpp, ckd, scalars, entry_prog, _gen = entry
                if entry_prog is not impl.get_runtime().prog:
                    self._c1_lane_pop_key(key_ids)
                    entry = None
            if entry is not None and self._c1_lane_refs is not None:
                # §76 stale-args 加固(Q1W2, 2026-12-14): 死回调驱逐是异步兜底
                # (对象销毁→回调可能晚于新对象复用同一 id 落地), 同步 ref()
                # 存活校验是裁决方: 任何键位 ndarray 已死 ⇒ 缓存 ctx 绑定的是
                # 已释放缓冲, 立即弃条目走全路径。id 在存活对象间唯一, 故
                # "全部 ref 存活" ⇔ "当前参数就是当初绑定的对象"。
                refs_row = self._c1_lane_refs.get(key_ids)
                if refs_row is not None:
                    for _ref in refs_row:
                        if _ref() is None:
                            self._c1_lane_pop_key(key_ids)
                            entry = None
                            break
            # grad 新鲜度 = 全局代数比较(上方 entry[6] 检查, O(1)); 
            #Ndarray._set_grad 唯一 bump 点(场创建), 稳态周期零成本。
            if entry is not None:
                t_kernel, cached_ctx, kernel_cpp, ckd, scalars, _, _gen2 = entry
                for (sid, sval), a in zip(scalars, py_args):
                    if sid is None:
                        continue  # ref-type arg, guarded by its weakref death callback
                    if sid != id(a) or a != sval:
                        # scalar id recycled with a different value: stale lane
                        self._c1_lane_pop_key(key_ids)
                        entry = None
                        break
                # plan-F 修正(2026-12-02): tape 活跃的 _NONE 内核已在门处排除
                # (见上) — plan 录制器的 midlayer 依赖 Kernel.launch_kernel/
                # make_launch_context 拦截做 capture 预绑定记账, lane 命中绕过它
                # (plan_ad_ift pair_capture=0 实录); 门排除而非命中后弹, 避免
                # "命中→弹→全路径→重填(weakref 群)"的逐发射抖动。
                if entry is not None:
                    ctx = t_kernel.make_launch_context()
                    ctx.copy(cached_ctx)
                    prog = impl.get_runtime().prog
                    prog.launch_kernel(ckd, ctx)
                    return None
        # `use_checkpoints` is the kernel-construction-time flag set by `@qd.kernel(graph=True, checkpoints=True)`. The
        # `_qd_from_checkpoint` kwarg can only be injected by `QuadrantsCallable.resume()`, which is the user-facing
        # entry that requires `use_checkpoints=True`. So for the dominant (non-checkpoint) launch path we can skip the
        # entire resume-cookie / GraphStatus surface with a single attribute lookup, keeping per-launch overhead in line
        # with `main`. The same single gate also guards the post-launch `maybe_build_graph_status` branch.
        if self.use_checkpoints:
            # Pop the resume cookie before anything else touches kwargs -- the AST mapper sees user parameter names
            # only, so a stray `from_checkpoint=` would raise "unexpected kwarg". `_resume_from_checkpoint` is the
            # resolved cp_id to copy into the device-side `resume_point` slot before launch; `None` means "fresh start,
            # reset to 0". Plumbed via `Kernel.resume()` only; users do not pass this directly.
            _resume_from_checkpoint = kwargs.pop("_qd_from_checkpoint", None)
            # `validate_resume_cookie` only does work when a resume cookie was actually passed; skip the function call
            # entirely otherwise so the dominant non-resume call path stays clear of the checkpoint helpers.
            if _resume_from_checkpoint is not None:
                _checkpoint_helpers.validate_resume_cookie(self, _resume_from_checkpoint)
        else:
            _resume_from_checkpoint = None
        if qd_stream is not None and self.autodiff_mode != _NONE:
            raise RuntimeError(
                "qd_stream is not compatible with autodiff kernels. Streams cannot be used with "
                "reverse-mode or forward-mode differentiation."
            )
        if qd_stream is not None and self.runtime.target_tape:
            raise RuntimeError(
                "qd_stream is not compatible with autograd Tape. Launch the kernel outside the Tape "
                "context, or omit qd_stream."
            )
        config = impl.current_cfg()

        self.raise_on_templated_floats = config.raise_on_templated_floats
        py_args = self.fuse_args(
            is_func=False, is_pyfunc=False, py_args=py_args, kwargs=kwargs, kernel_compile_context=None
        )
        # Tensor-wrapper unwrap. Canonicalize ``qd.Tensor`` slots, plus wrapper positions discovered on
        # the first launch, before the autograd tape and identity-keyed caches observe the arg tuple.
        #
        # PERF: On first call, record the candidate arg positions. On subsequent calls, skip entirely (empty
        # candidates) or type-check only the cached positions (no full-arg scan). For a kernel with 30 args and 1
        # Tensor, this reduces per-call type checks from 30 to 1.
        #
        # ``qd.Tensor`` slots may alternate wrappers, ``None``, and bare impls, so annotation positions remain
        # candidates even when the first value is not wrapped. Other annotations retain first-call discovery. The
        # template mapper enforces a fixed arg count, so cached indices cannot go out of bounds.
        if _tensor_wrapper._any_tensor_constructed:  # pyright: ignore[reportOptionalMemberAccess]
            _indices = self._tensor_unwrap_indices
            if _indices is None:
                _indices = tuple(
                    i
                    for i, (a, m) in enumerate(zip(py_args, self.arg_metas))
                    if type(a) in _TENSOR_WRAPPER_TYPES or m.annotation is _TensorClass
                )
                self._tensor_unwrap_indices = _indices
            if _indices:
                py_args_l = None
                for i in _indices:
                    _arg = py_args[i]
                    if type(_arg) in _TENSOR_WRAPPER_TYPES:
                        if py_args_l is None:
                            py_args_l = list(py_args)
                        py_args_l[i] = _arg._impl
                if py_args_l is not None:
                    py_args = tuple(py_args_l)

        # Reject calls using graph=True with unsupported autodiff modes before FwdMode / Tape record the call.
        # When called inside a `with Tape(...)` block, this check runs inside that context, but before the tape records
        # the kernel call. This check also runs for kernel calls outside a tape.
        if self.use_graph and (
            # Reject a kernel already in an autodiff mode. grad_replaced skips recording this call, but does not
            # reset an autodiff mode already set on the kernel.
            self.autodiff_mode != _NONE
            or (
                # A gradient-handling wrapper skips automatic recording of inner calls. Check the active autodiff
                # contexts only when no such wrapper is handling this call.
                not self.runtime.grad_replaced
                and (
                    # Reject an active FwdMode context or a tape with validation enabled. Check that target_tape
                    # exists before accessing validation; an ordinary tape with validation=False remains allowed.
                    self.runtime.fwd_mode_manager
                    or (self.runtime.target_tape and self.runtime.target_tape.validation)
                )
            )
        ):
            raise RuntimeError(
                "graph=True kernels do not support qd.ad.FwdMode or qd.ad.Tape(validation=True). "
                "Only reverse-mode autodiff, via .grad() or qd.ad.Tape, is supported for graph=True kernels."
            )

        # Transform the primal kernel to forward mode grad kernel
        # then recover to primal when exiting the forward mode manager
        if self.runtime.fwd_mode_manager and not self.runtime.grad_replaced:
            # TODO: if we would like to compute 2nd-order derivatives by forward-on-reverse in a nested context manager
            # fashion, i.e., a `Tape` nested in the `FwdMode`, we can transform the kernels with
            # `mode_original == AutodiffMode.REVERSE` only, to avoid duplicate computation for 1st-order derivatives.
            self.runtime.fwd_mode_manager.insert(self)

        # Both the class kernels and the plain-function kernels are unified now. In both cases, |self.grad| is another
        # Kernel instance that computes the gradient. For class kernels, args[0] is always the kernel owner.

        # No need to capture grad kernels because they are already bound with their primal kernels
        if self.autodiff_mode in (_NONE, _VALIDATION) and self.runtime.target_tape and not self.runtime.grad_replaced:
            self.runtime.target_tape.insert(self, py_args)

        enforced_opt_level = False
        if self.autodiff_mode != _NONE and impl.current_cfg().opt_level == 0:
            if not getattr(Kernel, "_warned_opt_level_ad", False):
                _logging.warn("""opt_level = 1 is enforced to enable gradient computation.""")
                Kernel._warned_opt_level_ad = True
            impl.current_cfg().opt_level = 1
            enforced_opt_level = True
        # cuda bring-up CPU-10 补充 23: the enforcement above used to mutate the
        # GLOBAL compile config and never restore it — after the first grad-mode
        # kernel compiled, every subsequent kernel in the process (including
        # plain NONE-mode physics-step kernels) silently compiled at
        # opt_level=1. That changed the solver launch structure (-130 launches
        # observed on x64) and the numeric form (FMA contraction), so AD=1
        # eager cycles stopped matching AD=0 eager bitwise — the direct
        # mechanism behind the plan-AD replay bitwise-gate failures on x64
        # (arm64 internal wheels default opt_level=1 and never fire this path,
        # which is why the asymmetry only shows on low-optimization configs).
        # Scope the bump to THIS compilation: raise -> compile -> restore, so
        # the global config keeps the caller's semantics after dispatch.
        key = self.ensure_compiled(*py_args)  # type: ignore[arg-type]
        if enforced_opt_level:
            impl.current_cfg().opt_level = 0
        self._last_launch_key = key
        kernel_cpp = self.materialized_kernels[key]
        compiled_kernel_data = self.compiled_kernel_data_by_key.get(key, None)
        # A86 追踪五十: launch 变体追踪(QD_LAUNCH_TRACE=1 时附加)。key 的
        # instance_id 段区分编译特征(needs_grad 等)——排查 REV kernel 命中
        # grad-less 变体(伴随发射被裁)时用。Q1: 复用模块级 _QD_LAUNCH_TRACE
        # 导入期常量(原逐发射 `import os` + os.environ 查表已上提)。
        if _QD_LAUNCH_TRACE and 'REVERSE' in str(getattr(self, 'autodiff_mode', '')):
            _nm2 = getattr(getattr(self, 'func', None), '__name__', '?')
            print(f"  [key] {_nm2}#{id(self) % 100000} key={key}", flush=True)
        self.launch_observations.found_kernel_in_materialize_cache = compiled_kernel_data is not None
        # Hot-path fast lane: for non-checkpoint kernels (`use_checkpoints=False`), skip every piece of checkpoint
        # plumbing -- no label translation, no extra kwarg on `launch_kernel`, no post-launch GraphStatus build. This
        # restores per-launch overhead to parity with `main` for the overwhelming majority of kernels (~120k launches/s
        # on field-CPU benchmarks; every Python-frame nanosecond here shows up as 1-4% on small envs).
        if not self.use_checkpoints:
            ret = self.launch_kernel(key, kernel_cpp, compiled_kernel_data, *py_args, qd_stream=qd_stream)
            if compiled_kernel_data is None:
                assert self._last_compiled_kernel_data is not None
                self.compiled_kernel_data_by_key[key] = self._last_compiled_kernel_data
            # Return-value kernels (kernel returning a scalar) are excluded from
            # the lane: the fast path cannot relay their return value.
            if _C1DBG and self.name == 'total':
                print('DBG total ret=', ret, 'lane_n=', len(self._c1_lane) if self._c1_lane else None)
            if self._c1_lane is not None and ret is None:
                self._c1_maybe_populate(py_args, key, kernel_cpp, compiled_kernel_data)
            return ret
        # Checkpoint-enabled slow path: translate the user-supplied `from_checkpoint=` label into the dense,
        # source-order internal cp_id the runtime uses. Translation happens here (after `ensure_compiled`) because
        # `checkpoint_user_labels_by_cp_id` is populated during AST processing inside `ensure_compiled`.
        if _resume_from_checkpoint is not None:
            _resume_from_checkpoint = _checkpoint_helpers.translate_user_label_to_internal_cp_id(
                self, _resume_from_checkpoint
            )
        # Only forward `_resume_from_checkpoint` when the caller actually supplied one (i.e. via `Kernel.resume(...)`).
        # Otherwise omit the kwarg entirely so subclasses / monkeypatches of `launch_kernel` that pre-date this kwarg
        # keep working unmodified. The host-side default in `LaunchContextBuilder` is 0 ("run every checkpoint"), which
        # matches the `None` semantics in `launch_kernel`.
        if _resume_from_checkpoint is None:
            ret = self.launch_kernel(
                key,
                kernel_cpp,
                compiled_kernel_data,
                *py_args,
                qd_stream=qd_stream,
            )
        else:
            ret = self.launch_kernel(
                key,
                kernel_cpp,
                compiled_kernel_data,
                *py_args,
                qd_stream=qd_stream,
                _resume_from_checkpoint=_resume_from_checkpoint,
            )
        if compiled_kernel_data is None:
            assert self._last_compiled_kernel_data is not None
            self.compiled_kernel_data_by_key[key] = self._last_compiled_kernel_data
        # Surface a GraphStatus for kernels with `qd.checkpoint(yield_on=...)` so the host can drive the qipc-style
        # re-entrant loop. Kernels without yield-capable checkpoints get `ret` (typically `None`) passed through;
        # short-circuit the helper call so the hot non-checkpoint path doesn't even enter the Python frame.
        if self.checkpoint_yield_on_args:
            return _checkpoint_helpers.maybe_build_graph_status(self, ret)
        return ret
