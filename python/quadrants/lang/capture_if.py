"""qd.capture_if — device conditional branch (feat/capture-if).

``wp.capture_if`` 语义对齐物 (warp/_src/context.py::capture_if):
捕获期包一个 launch 调用 → 生成 device 条件图节点 (条件数组**第一个元素**
`!= 0` 为真, 非 any-reduce —— 多世界聚合是调用方前置 kernel 的职责) →
回放期设备侧零 host 同步分支执行。

双态 (capture_if_development_spec.md §2):

- **eager 形态** (无活动 step_capture 窗): host 读回 ``condition[0]``
  (DtoH 自带同步) + host 执行对应分支 —— warp eager 形态同款 (pinned 读回 +
  synchronize_stream); "零 host 同步" 只描述捕获/回放形态。
- **图形态** (活动 step_capture 窗 + ``QD_CAPTURE_IF`` 开 + cuda):
  ``Program::capture_if_insert`` 暂停宿主捕获 → 加 IF 条件节点 (单体两节点
  形态, CUDA 12.8/12.9 多体 reparent bug 回避, 同 warp) → 分支 callable 的
  kernel 发射入体图 → ``capture_if_resume`` 以最后 IF 节点为种子恢复宿主捕获。
- **旋钮关 + 窗内**: 响亮拒绝 (RuntimeError) —— 捕获窗内既不能同步读回
  (capture-illegal), 也不能静默双分支执行 (数值变义)。

调用方契约: insert/body/resume 任一失败 = 窗已 poison (捕获 ops 从未执行),
调用方 ``step_capture_abort`` 后整段 eager 重跑 (与 step-graph 既有失败纪律
同构); 分支 callable 异常向上传播, 窗口生命周期归调用方。

条件数组指针在捕获期固化 (set kernel 参数): 回放期改数组**内容**生效
(翻真/假), 换数组对象不生效 —— 与 step_while cond_dev 契约同构。
"""

import os

from quadrants._lib import core as _qd_core
from quadrants.lang import impl
from quadrants.types import primitive_types

__all__ = ["capture_if"]


def _graph_knob_enabled() -> bool:
    """QD_CAPTURE_IF knob (default off): unset/"0" = eager/decline form only."""
    return os.getenv("QD_CAPTURE_IF", "0") not in ("", "0")


def _resolve_core_ndarray(condition):
    """Accept a core Ndarray or a wrapper exposing ``.arr`` (mujoco_qd style)."""
    core = getattr(condition, "arr", None)
    if core is None:
        core = condition
    return core


def _is_int32(ndarray) -> bool:
    dtype = getattr(ndarray, "element_type", None)
    if dtype is None:
        dtype = getattr(ndarray, "dtype", None)
    if dtype is None:
        try:
            dtype = ndarray.element_data_type()
        except Exception:
            return False
    if dtype is primitive_types.i32:
        return True
    try:
        return bool(dtype == primitive_types.i32)
    except Exception:
        return False


def capture_if(condition, on_true=None, on_false=None):
    """Run exactly one branch chosen by ``condition[0]`` (device-side under graph replay).

    Args:
        condition: int32 ndarray (device or host); its **first element** selects
            the branch (nonzero -> ``on_true``), mirroring ``wp.capture_if``.
        on_true: python callable launching Quadrants kernels (captured into the
            IF body when a graph window is active); ``None`` skips the branch.
        on_false: python callable for the false branch; ``None`` skips it.

    Raises:
        TypeError: non-int32 condition or non-callable branch.
        RuntimeError: knob-off decline inside an active capture window, or any
            conditional-node machinery failure (window poisoned; the caller
            must abort the window and rerun the segment eagerly).
    """
    # if neither the IF branch nor the ELSE branch is specified, it's a no-op
    if on_true is None and on_false is None:
        return
    for name, fn in (("on_true", on_true), ("on_false", on_false)):
        if fn is not None and not callable(fn):
            raise TypeError(f"{name} must be a Callable")

    prog = impl.get_runtime().prog
    in_window = prog.capture_active()

    if not _graph_knob_enabled():
        # knob off: never engage the graph machinery. Inside a window neither
        # the eager readback (capture-illegal sync) nor a silent both-branch
        # run (numeric change) is acceptable — decline loudly; consumers gate
        # their call sites on this knob and keep the conservative path.
        if in_window:
            raise RuntimeError(
                "capture_if: QD_CAPTURE_IF is disabled — graph-conditional "
                "branch unavailable inside a capture window; callers must "
                "keep the conservative fallback path (knob-off contract)"
            )
        # eager form: warp-aligned host readback of the first element
        # (DtoH sync) + direct branch execution.
        if not _is_int32(condition):
            raise TypeError("Condition must be a Quadrants int32 ndarray")
        value = int(condition.to_numpy()[0])
        branch = on_true if value != 0 else on_false
        if branch is not None:
            branch()
        return

    if impl.current_cfg().arch != _qd_core.cuda or not in_window:
        # non-cuda arch or no window: eager form (identical to knob-off eager;
        # on cuda the knob only changes behavior inside a window).
        if not _is_int32(condition):
            raise TypeError("Condition must be a Quadrants int32 ndarray")
        value = int(condition.to_numpy()[0])
        branch = on_true if value != 0 else on_false
        if branch is not None:
            branch()
        return

    # ---- graph form: device conditional branch inside the active window ----
    core = _resolve_core_ndarray(condition)
    if not _is_int32(core):
        raise TypeError("Condition must be a Quadrants int32 ndarray")
    cond_ptr = prog.get_ndarray_data_ptr_as_int(core)
    if cond_ptr == 0:
        raise RuntimeError("capture_if: condition ndarray has a null device pointer")
    ok, body_true, body_false = prog.capture_if_insert(
        cond_ptr, on_true is not None, on_false is not None
    )
    if not ok:
        raise RuntimeError(
            "capture_if: insert failed — capture window poisoned; abort the "
            "window and rerun the segment eagerly"
        )
    for body, fn in ((body_true, on_true), (body_false, on_false)):
        if fn is None:
            continue
        if not prog.capture_if_body_capture_begin(body):
            raise RuntimeError(
                "capture_if: body capture begin failed — window poisoned; "
                "abort the window and rerun the segment eagerly"
            )
        fn()
        if not prog.capture_if_body_capture_end(body):
            raise RuntimeError(
                "capture_if: body capture end failed (empty body or poisoned "
                "window) — abort the window and rerun the segment eagerly"
            )
    if not prog.capture_if_resume():
        raise RuntimeError(
            "capture_if: resume failed — window poisoned; abort the window "
            "and rerun the segment eagerly"
        )
