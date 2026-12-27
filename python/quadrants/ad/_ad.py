# type: ignore

"""Quadrants automatic differentiation module.

This module supplies two decorators for users to customize their
gradient computation task.
"""

import os
import warnings
from functools import reduce

import numpy as np

import quadrants.types.primitive_types as types
from quadrants import _snode
from quadrants.ad._custom_vjp import get_custom_vjp  # direct submodule path (no package-attr circularity)
from quadrants.ad._tape_residual import (  # direct submodule path (no package-attr circularity)
    hold_buffers_on_tape,
    note_tape_enter,
    note_tape_exit,
    release_buffers_from_tape,
    sweep_tape_default_holds,
)
from quadrants.ad._tape_snapshot import (  # direct submodule path (no package-attr circularity)
    restore_tape_snapshot,
    snapshot_on_tape,
    sweep_tape_snapshots_after_grad,
    sweep_tape_snapshots_on_exit,
)
from quadrants.lang import impl
from quadrants.lang._ndarray import Ndarray
from quadrants.lang.expr import Expr
from quadrants.lang.field import Field, ScalarField
from quadrants.lang.kernel_impl import kernel
from quadrants.lang.snode import SNode
from quadrants.types import ndarray, template
from quadrants.types.enums import AutodiffMode, SNodeGradType

# [ad-batch-clear] Batch the Tape-entry ndarray-grad zero wipe into one
# `zero_fill_ndarray_batch` submission (default on). QD_AD_BATCH_CLEAR=0
# reverts to per-array `.fill(0)` kernel launches.
try:
    _AD_BATCH_CLEAR = os.environ.get("QD_AD_BATCH_CLEAR", "1") != "0"
except ValueError:
    _AD_BATCH_CLEAR = True


class GradChecker:
    def __init__(self, loss, to_check):
        self.to_check = to_check
        self.loss = loss
        self.eps_range = 2.0 ** np.arange(-3, -30, -2).astype(np.float64)
        self.result = [None] * len(to_check)
        self.all_fields = get_all_fields()
        self.backups = save_all_fields(self.all_fields)

    def add_calls(self, calls):
        self.calls = calls

    def check_grad(self):
        assert self.loss.dtype == types.f64, "Only f64 is supported when checking grad."

        @kernel
        def x_pos(x: template(), tangent_np: ndarray(), eps: types.f64):
            for I in impl.grouped(x):
                x[I] += eps * tangent_np[I]

        @kernel
        def x_neg(x: template(), tangent_np: ndarray(), eps: types.f64):
            for I in impl.grouped(x):
                x[I] -= eps * tangent_np[I]

        for i, x in enumerate(self.to_check):
            if x is self.loss:
                self.result[i] = True
                continue

            check_pass = False

            re_range = []
            for eps in self.eps_range:
                tangent_np = np.array(np.random.rand(*x.shape)).astype(np.float64)

                restore_all_fields(self.all_fields, self.backups)
                x_pos(x, tangent_np, eps)
                for func, args in self.calls:
                    func(*args)
                loss_pos = self.loss.to_numpy()

                restore_all_fields(self.all_fields, self.backups)
                x_neg(x, tangent_np, eps)
                for func, args in self.calls:
                    func(*args)
                loss_neg = self.loss.to_numpy()

                ip_numerical = (loss_pos - loss_neg) * 0.5 / eps
                x_grad_np = x.grad.to_numpy()
                extra_dim = x_grad_np.ndim - tangent_np.ndim
                if extra_dim == 1:
                    tangent_np = np.expand_dims(tangent_np, axis=-1)
                if extra_dim == 2:
                    tangent_np = np.expand_dims(tangent_np, axis=-1)

                ip_autodiff = np.sum(x_grad_np * tangent_np)
                err = abs(ip_autodiff - ip_numerical)
                if ip_numerical != 0:
                    re = err / abs(ip_autodiff)
                else:
                    re = err / (abs(ip_autodiff) + 1e-20)
                re_range.append(re)

                if err * 100 <= abs(ip_autodiff):
                    check_pass = True
                    break

            self.result[i] = check_pass

            if not check_pass:
                print(
                    "variable",
                    i,
                    "has relative error",
                    min(re_range),
                    ", expected relative error 0.01",
                )
            else:
                print("variable", i, "passes grad check")

        assert all(self.result), "Grad check failed: Not all variables pass grad check"

        restore_all_fields(self.all_fields, self.backups)
        for func, args in self.calls:
            func(*args)


def get_all_fields():
    def visit(node, fields):
        for _i in range(node.ptr.get_num_ch()):
            ch = node.ptr.get_ch(_i)
            if not ch.is_place():
                visit(SNode(ch), fields)
            else:
                if not ch.is_primal():
                    continue
                fields.append(ScalarField(Expr(ch.get_expr())))

    fields = []
    for root_fb in _snode.FieldsBuilder._finalized_roots():
        visit(root_fb, fields)
    return fields


def save_all_fields(all_fields):
    return [x.to_numpy() for x in all_fields]


def restore_all_fields(all_fields, backups):
    assert len(all_fields) == len(backups)
    for f, x in zip(all_fields, backups):
        f.from_numpy(x)


class Tape:
    def __init__(self, loss=None, clear_gradients=True, validation=False, grad_check=None):
        """A context manager for reverse mode autodiff :class:`~quadrants.ad.Tape`. The
        context manager would catching all of the callings of functions that
        decorated by :func:`~quadrants.lang.kernel_impl.kernel` or
        :func:`~quadrants.ad.grad_replaced` under `with` statement, and calculate
        all the partial gradients of a given loss variable by calling all of the
        gradient function of the callings caught in reverse order while `with`
        statement ended.

        See also :func:`~quadrants.lang.kernel_impl.kernel` and
        :func:`~quadrants.ad.grad_replaced` for gradient functions.

        Args:
            loss(:class:`~quadrants.lang.expr.Expr`): The loss field, which shape should be ().
            clear_gradients(Bool): Before `with` body start, clear all gradients or not.
            validation(Bool): Check whether the code inside the context manager is autodiff valid, e.g., agree with the global data access rule.
            grad_check(List[Field]): List of fields that need to check gradients.

        Example::

            >>> @qd.kernel
            >>> def sum(a: qd.float32):
            >>>     for I in qd.grouped(x):
            >>>         y[()] += x[I] ** a
            >>>
            >>> with qd.ad.Tape(loss = y):
            >>>     sum(2)
        """
        self.calls = []
        self.modes = []
        self.entered = False
        self.gradient_evaluated = False
        self.clear_gradients = clear_gradients
        self.validation = validation
        self.runtime = impl.get_runtime()
        if not self.runtime.prog.config().debug and self.validation:
            warnings.warn(
                "Debug mode is disabled, autodiff valid check will not work. Please specify `qd.init(debug=True)` to enable the check.",
                Warning,
            )
        self.eval_on_exit = loss is not None
        self.loss = loss
        self.grad_checker = None
        if grad_check:
            assert isinstance(grad_check, list), "grad_check should be a list of fields that need to check gradients."
            self.grad_checker = GradChecker(loss, grad_check)

    def __enter__(self):
        assert not self.entered, "Tape can be entered only once."
        self.entered = True

        if isinstance(self.loss, Field):
            impl.get_runtime().materialize()
            if len(self.loss.shape) != 0:
                raise RuntimeError("The loss of `Tape` must be a 0-D field, i.e. scalar")
            if not self.loss.snode.ptr.has_adjoint():
                raise RuntimeError(
                    "Gradients of loss are not allocated, please use qd.field(..., needs_grad=True)"
                    " for all fields that are required by autodiff."
                )
            if self.clear_gradients:
                clear_all_gradients()
            if self.validation:
                clear_all_gradients(gradient_type=SNodeGradType.ADJOINT_CHECKBIT)

            self.loss.fill(0.0)
        elif isinstance(self.loss, Ndarray):
            if self.loss._get_nelement() != 1:
                raise RuntimeError("The loss of `Tape` must be an ndarray with only one element")
            if self.loss.grad is None:
                raise RuntimeError(
                    "Gradients of loss are not allocated, please set needs_grad=True for all ndarrays that are required by autodiff."
                )
            self.loss.fill(0.0)
        else:
            import torch  # pylint: disable=C0415

            if self.loss.numel() != 1:
                raise RuntimeError("The loss of `Tape` must be a tensor only contains one element")
            if not self.loss.requires_grad:
                raise RuntimeError(
                    "Gradients of loss are not allocated, please set requires_grad=True for all tensors that are required by autodiff."
                )
            with torch.no_grad():
                self.loss.fill_(0.0)

        # A91①: register the capture window with the residual pin registry —
        # placed after every validation above so a failed __enter__ leaves no
        # window entry behind (enter/exit stay strictly paired).
        note_tape_enter(self)
        # Attach the context manager to runtime
        self.runtime.target_tape = self
        return self

    def __exit__(self, _type, value, tb):
        self.runtime.target_tape = None
        try:
            if self.eval_on_exit:
                self.grad()
            for calls, mode in zip(self.calls, self.modes):
                calls[0].autodiff_mode = mode
        finally:
            # A91①: leave the capture window (finally: even a raising grad()
            # must not orphan the window); the outermost exit sweeps every
            # remaining default pin (nested exits over-hold by design).
            note_tape_exit(self)
            # A91②: same lifecycle for the snapshot stack — the outermost exit
            # blanket-sweeps every tape's frames (nested exits over-hold);
            # frames already threaded into caller-side channels survive via
            # those refs.
            sweep_tape_snapshots_on_exit(self)

    def hold(self, *arrays):
        """Pin residual buffers for the forward-write/reverse-read window (A91①).

        Registers the arrays in the residual pin registry (§4.3 single
        contract point) under strong references held by the tape, keeping
        their storage alive and unrecycled until reverse has read them.

        Args:
            *arrays: The residual buffers (ndarrays/fields) written by the
                forward kernels and consumed by the reverse replay.

        Returns:
            A handle. Used bare (``tape.hold(a, b)``) the pins are default
            holds released when ``grad()`` completes and/or the tape context
            exits (nested tapes over-hold until the outermost exit). Used as
            a context manager (``with tape.hold(a, b):``) the pins release
            when the ``with`` block exits.

        Example::

            >>> with qd.ad.Tape(loss=loss) as tape:
            >>>     tape.hold(residual)          # or: with tape.hold(residual): ...
            >>>     step()
        """
        return hold_buffers_on_tape(self, *arrays)

    def release(self, *arrays):
        """Release pins taken by :meth:`hold` early; idempotent.

        Args:
            *arrays: The buffers to unpin. With no arguments, releases every
                pin this tape holds.
        """
        release_buffers_from_tape(self, *arrays)

    def snapshot(self, *arrays):
        """Snapshot overwrite-saved scratch buffers on this tape's LIFO stack (A91②).

        Allocates same-shape twins, copies (device→device, outside the tape)
        and pushes one frame per call — forward-exit values preserved against
        later overwrite by scratch reuse, for the reverse replay of *this*
        step (overwrite-save; :meth:`hold` is the pin form and does not
        apply to buffers that are legitimately rewritten afterwards).

        The stack is tape instance state (no module-level ``id()`` keys);
        nested tapes are independent. The tape holds the frames strongly
        until the capture window closes (``grad()`` completion for an
        unnested tape / outermost exit blanket sweep).

        Returns:
            A :class:`~quadrants.ad.TapeSnapshotFrame` with positionally
            aligned ``arrays``/``twins``; ``frame.restore()`` restores this
            frame without popping, :meth:`restore_snapshot` pops the top.

        Example::

            >>> with qd.ad.Tape(loss=loss) as tape:
            >>>     solve(scratch_a, scratch_b)
            >>>     frame = tape.snapshot(scratch_a, scratch_b)  # step-exit values
            >>>     # ... later steps overwrite the scratch ...
            >>>     # in the step's gradient: frame.restore() (or tape.restore_snapshot())
        """
        return snapshot_on_tape(self, *arrays)

    def restore_snapshot(self):
        """Pop the top snapshot frame and restore it (LIFO; A91②).

        Returns:
            The popped :class:`~quadrants.ad.TapeSnapshotFrame`, or ``None``
            if this tape's snapshot stack is empty.
        """
        return restore_tape_snapshot(self)

    def insert(self, func, args):
        # A86 追踪五十: 内部数据搬运 helper(`quadrants._kernels` 的 fill_field/
        # fill_ndarray/clear_gradients/各 to_ext_arr/ext_arr_to_* 布局转换)没有
        # 伴随语义, 但 kernel 对象统一具备 `.grad` 属性, grad() 的 hasattr 检查
        # 拦不住它们。tape 块内的任何 .fill()/clear_all_gradients()/to_numpy()
        # 都会把这类 helper 记进 calls, grad() 的逆序回放随即执行其伴随 kernel
        # —— "读后清零"协议把已经回放好的下游伴随清零(实测: with 块内一次
        # ndarray.grad.fill(0) 即整条梯度链归零)。按被装饰函数的源模块整组跳过
        # (Kernel.source_module 由 Kernel.__init__ 记录; 实例自身的 __module__
        # 是 Kernel 类所在模块, 不可用)。
        if getattr(func, "source_module", None) == "quadrants._kernels":
            return
        # Kernels with mode `AutodiffMode.NONE` and `AutodiffMode.VALIDATION` are all forward kernels.
        # The difference is there are `assert` for global data access rule check in VALIDATION kernels.
        assert func.autodiff_mode in (
            AutodiffMode.NONE,
            AutodiffMode.VALIDATION,
        ), "Inserted funcs should be forward kernels."
        self.modes.append(func.autodiff_mode)
        if self.validation:
            func.autodiff_mode = AutodiffMode.VALIDATION
        self.calls.append((func, args))

    def grad(self):
        assert self.entered, "Before evaluating gradients tape must be entered."
        assert not self.gradient_evaluated, "Gradients of grad can be evaluated only once."

        # Metal AD 反放边界同步(2026-12-27, 游走错值修复的第二道闸): 即便有跨 cmdbuf
        # 顺序化链(MetalStream::submit 的 MTLSharedEvent 链), metal 独立放大器仍有
        # ~2-3% x.grad 全零(反向核读到前向未写入的零页 residual; 逐 launch flush /
        # 关重放快路径均不消除, 而 tape 内一次 qd.sync() 两次实证 0/300 —— 竞态在
        # 事件链不可达的通道, 疑物理指针旁路 hazard tracking 的同棒/宿主通道)。
        # 前向到反放的设备级排干是最小正确性保障: 每个 Tape.grad 一次 wait_idle,
        # 反放本身的开销量级远大于此; cpu/cuda 路径零触。
        if impl.current_cfg().arch is not None and impl.current_cfg().arch.name == "metal":
            impl.get_runtime().sync()

        # Detach the tape before evaluating gradients. Grad functions (grad_for
        # blocks, host-side FD reruns) launch forward kernels legitimately; with
        # the tape still mounted those launches were appended to self.calls and
        # picked up by the reversed iteration below, compiling adjoints that the
        # user never asked for (crashing on unsupported shapes, e.g. non-static
        # ranges in actuator kernels) and polluting recorded-gradient state.
        self.runtime.target_tape = None

        # Set grad for loss
        if isinstance(self.loss, (Field, Ndarray)):
            self.loss.grad.fill(1.0)
        else:
            import torch  # pylint: disable=C0415

            if self.loss.grad is None:
                self.loss.grad = torch.ones_like(self.loss)
            else:
                with torch.no_grad():
                    self.loss.grad.fill_(1.0)

        for func, args in reversed(self.calls):
            # Custom VJP registry (phase 1): registered primals replay through
            # their registered vjp (same argument tuple) instead of the
            # auto-generated adjoint — A86 invariant (ii) made explicit by the
            # caller (see quadrants/ad/_custom_vjp.py).
            _cvjp = get_custom_vjp(func)
            if _cvjp is not None:
                _cvjp(*args)
                continue
            # we need to check whether "func" has "grad" attribute
            # since we insert write_int and write_float kernels to self.calls
            # e.g. x[()] = 0.0, this func has no grad attribute
            if hasattr(func, "grad"):
                func.grad(*args)

        self.gradient_evaluated = True
        if self.grad_checker:
            self.grad_checker.add_calls(self.calls)
            self.grad_checker.check_grad()
        # A91①: reverse replay (and any grad-check FD rerun) has consumed
        # every residual — default pins of an unnested tape release here;
        # nested tapes over-hold until the outermost tape exits (conservative,
        # 宁多不少).
        sweep_tape_default_holds(self)
        # A91②: same conservative shape for snapshot frames (sole-tape sweep
        # here; blanket sweep at the outermost exit).
        sweep_tape_snapshots_after_grad(self)


def clear_all_gradients(gradient_type=SNodeGradType.ADJOINT):
    """Sets the gradients of all fields to zero."""
    impl.get_runtime().materialize()

    def visit(node):
        places = []
        for _i in range(node.ptr.get_num_ch()):
            ch = node.ptr.get_ch(_i)
            if not ch.is_place():
                visit(SNode(ch))
            else:
                if ch.get_snode_grad_type() == gradient_type:
                    places.append(ch.get_expr())

        places = tuple(places)
        if places:
            from quadrants._kernels import clear_gradients  # pylint: disable=C0415

            clear_gradients(places)

    for root_fb in _snode.FieldsBuilder._finalized_roots():
        visit(root_fb)

    # A86: ndarray grads are not SNode places, so the field walk above misses
    # them. mujoqo's warp-bridge allocates the whole Data as ndarrays with
    # needs_grad=True (grad-scratch included), so a tape re-entry would
    # otherwise accumulate onto stale adjoints from the previous iteration.
    if gradient_type == SNodeGradType.ADJOINT:
        grads = []
        for arr in list(impl.get_runtime().ndarrays):
            g = getattr(arr, "grad", None)
            if g is not None:
                grads.append(g)
        if not grads:
            return
        # [ad-batch-clear] The per-array `g.fill(0)` loop launched one
        # `fill_ndarray` kernel per grad companion (~150+ on the humanoid AD
        # fixture) at every Tape entry -- the dominant invisible fwd-window fill
        # burst (§一百零一 C2 ①: fwd 183 fills/cycle, of which ~159 here). One
        # `zero_fill_ndarray_batch` call encodes all fills into a single command
        # list submission on gfx backends (same all-zero bytes, same stream
        # ordering after the SNode clear above). QD_AD_BATCH_CLEAR=0 reverts to
        # the per-array kernel-launch loop (bit-identical result).
        if _AD_BATCH_CLEAR:
            impl.get_runtime().prog.zero_fill_ndarray_batch([g.arr for g in grads])
        else:
            for g in grads:
                g.fill(0)


def grad_replaced(func):
    """A decorator for python function to customize gradient with Quadrants's autodiff
    system, e.g. `qd.ad.Tape()` and `kernel.grad()`.

    This decorator forces Quadrants's autodiff system to use a user-defined gradient
    function for the decorated function. Its customized gradient must be decorated
    by :func:`~quadrants.ad.grad_for`.

    Args:
        fn (Callable): The python function to be decorated.

    Returns:
        Callable: The decorated function.

    Example::

        >>> @qd.kernel
        >>> def multiply(a: qd.float32):
        >>>     for I in qd.grouped(x):
        >>>         y[I] = x[I] * a
        >>>
        >>> @qd.kernel
        >>> def multiply_grad(a: qd.float32):
        >>>     for I in qd.grouped(x):
        >>>         x.grad[I] = y.grad[I] / a
        >>>
        >>> @qd.ad.grad_replaced
        >>> def foo(a):
        >>>     multiply(a)
        >>>
        >>> @qd.ad.grad_for(foo)
        >>> def foo_grad(a):
        >>>     multiply_grad(a)"""

    def decorated(*args, **kwargs):
        # TODO [#3025]: get rid of circular imports and move this to the top.
        # A86: 嵌套 grad_replaced(整步边界包住内部边界)时, 内层不再插带 ——
        # 外层已把整块记为一个单元, 内层重复记录会双算伴随.
        # A86 追踪七十: finally 必须栈式恢复 _already 而非硬设 False ——
        # 硬设 False 会让外层(如 rollout_ift 整段边界)forward 重放中的
        # 第二个起所有内层 grad_replaced 边界漏记 tape(内层 finally 把
        # 外层的嵌套标志清掉了), 反向时整段 FD 与内层伴随双重执行
        # (rollout 路径 ctrl.grad 污染 -15744 的根因)。
        _already = impl.get_runtime().grad_replaced
        impl.get_runtime().grad_replaced = True
        if impl.get_runtime().target_tape and not _already:
            impl.get_runtime().target_tape.insert(decorated, args)
        try:
            func(*args, **kwargs)
        finally:
            impl.get_runtime().grad_replaced = _already

    decorated.grad = None
    decorated.autodiff_mode = AutodiffMode.NONE
    return decorated


def grad_for(primal):
    """Generates a decorator to decorate `primal`'s customized gradient function.

    See :func:`~quadrants.lang.grad_replaced` for examples.

    Args:
        primal (Callable): The primal function, must be decorated by :func:`~quadrants.ad.grad_replaced`.

    Returns:
        Callable: The decorator used to decorate customized gradient function."""

    def decorator(func):
        def decorated(*args, **kwargs):
            func(*args, **kwargs)

        if not hasattr(primal, "grad"):
            raise RuntimeError(f"Primal function `{primal.__name__}` must be decorated by qd.ad.grad_replaced")
        if primal.grad is not None:
            raise RuntimeError(
                "Primal function must be a **python** function instead of a quadrants kernel. Please wrap the quadrants kernel in a @qd.ad.grad_replaced decorated python function instead."
            )
        primal.grad = decorated
        return decorated

    return decorator


def no_grad(func):
    """A decorator for python function to skip gradient calculation within Quadrants's
    autodiff system, e.g. `qd.ad.Tape()` and `kernel.grad()`.
    This decorator forces Quadrants's autodiff system to use an empty gradient function
    for the decorated function.

    Args:
        fn (Callable): The python function to be decorated.

    Returns:
        Callable: The decorated function.

    Example::

        >>> @qd.kernel
        >>> def multiply(a: qd.float32):
        >>>     for I in qd.grouped(x):
        >>>         y[I] = x[I] * a
        >>>
        >>> @qd.no_grad
        >>> def foo(a):
        >>>     multiply(a)"""

    def decorated(*args, **kwargs):
        impl.get_runtime().grad_replaced = True
        if impl.get_runtime().target_tape:
            impl.get_runtime().target_tape.insert(decorated, args)
        try:
            func(*args, **kwargs)
        finally:
            impl.get_runtime().grad_replaced = False

    def placeholder(*args, **kwargs):
        return

    decorated.grad = placeholder
    decorated.autodiff_mode = AutodiffMode.NONE
    return decorated


class FwdMode:
    def __init__(self, loss, param, seed=None, clear_gradients=True):
        self.calls = []
        self.modes = []
        self.entered = False
        self.kernels_recovered = False
        self.runtime = impl.get_runtime()
        self.loss = loss
        self.param = param
        self.seed = seed
        self.clear_gradients = clear_gradients

    def __enter__(self):
        assert not self.entered, "Forward mode manager can be entered only once."
        self.entered = True
        impl.get_runtime().materialize()
        if not isinstance(self.loss, list):
            self.loss = [self.loss]
        for ls in self.loss:
            assert isinstance(ls, ScalarField)

        # Currently we only support only one N-D field as a group of parameters,
        # which is sufficient for computing Jacobian-vector product(Jvp).
        # For cases with multiple groups of parameters, it requires to run the forward ad multiple times,
        # which is out of scope of the current design for this interface.

        # TODO: support vector field and matrix field
        assert isinstance(self.param, ScalarField)

        def shape_flatten(shape):
            return reduce((lambda x, y: x * y), list(shape))

        # Handle 0-D field
        if len(self.param.shape) != 0:
            parameters_shape_flatten = shape_flatten(self.param.shape)
        else:
            parameters_shape_flatten = 1

        if not self.seed:
            if parameters_shape_flatten == 1:
                # Compute the derivative respect to the first variable by default
                self.seed = [1.0]
            else:
                raise RuntimeError(
                    "`seed` is not set for non 0-D field, please specify."
                    " `seed` is a list to specify which parameters the computed derivatives respect to. The length of the `seed` should be same to that of the `parameters`"
                    " E.g. Given a loss `loss = qd.field(float, shape=3)`, parameter `x = qd.field(float, shape=3)`"
                    "      seed = [0, 0, 1] indicates compute derivative respect to the third element of `x`."
                    "      seed = [1, 1, 1] indicates compute the sum of derivatives respect to all three element of `x`, i.e., Jacobian-vector product(Jvp) for each element in `loss`"
                )
        else:
            assert parameters_shape_flatten == len(self.seed)

        # Clear gradients
        if self.clear_gradients:
            clear_all_gradients(gradient_type=SNodeGradType.DUAL)

        # Set seed for each variable
        if len(self.seed) == 1:
            if len(self.param.shape) == 0:
                # e.g., x= qd.field(float, shape = ())
                self.param.dual[()] = 1.0 * self.seed[0]
            else:
                # e.g., qd.root.dense(qd.i, 1).place(x.dual)
                self.param.dual[0] = 1.0 * self.seed[0]
        else:
            self.param.dual.from_numpy(np.array(self.seed, dtype=np.float32))

        # Attach the context manager to the runtime
        self.runtime.fwd_mode_manager = self

    def __exit__(self, _type, value, tb):
        self.runtime.fwd_mode_manager = None
        self.clear_seed()
        self.recover_kernels()

    def insert(self, func):
        assert (
            func.autodiff_mode == AutodiffMode.NONE or func.autodiff_mode == AutodiffMode.FORWARD
        ), "Inserted funcs should be forward or grad kernels (forward mode)."
        self.modes.append(func.autodiff_mode)
        func.autodiff_mode = AutodiffMode.FORWARD
        self.calls.append((func))

    def recover_kernels(self):
        assert self.entered, "Before recover the kernels, fwd mode manager must be entered."
        for calls, mode in zip(self.calls, self.modes):
            calls.autodiff_mode = mode
        self.kernels_recovered = True

    def clear_seed(self):
        # clear seed values
        if len(self.seed) == 1:
            if len(self.param.shape) == 0:
                # e.g., x= qd.field(float, shape = ())
                self.param.dual[()] = 0.0
            else:
                # e.g., qd.root.dense(qd.i, 1).place(x.dual)
                self.param.dual[0] = 0.0
        else:
            self.param.dual.fill(0)


__all__ = [
    "FwdMode",
    "Tape",
    "clear_all_gradients",
    "grad_for",
    "grad_replaced",
    "no_grad",
]
