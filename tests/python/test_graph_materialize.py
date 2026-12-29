"""显式图物化器 + 图拓扑 dry-run golden (amd_support P1-5/P1-6)。

P1-5: Kernel.materialize_graph(*args) — 建+实例化缓存图, 不发射件。首发射
不再隐付建图税 (建图 = 纯 host 侧节点构造 + instantiate, 无 kernel 执行)。
P1-6 golden: 物化期拓扑 == 发射期拓扑 (node 数逐位相等, 两形状) — 拓扑是
(offloaded_tasks, checkpoints) 的纯函数, 后端无关; cuda/amdgpu 跨后端同一
golden 在 P2 云验收窗对账 (调研档 §11.6)。

"不发射件"的判据 = 数据面: 全零输入经 materialize_graph 后仍全零
(建图路径的 H2D 只载参数面, 不碰数据面), 随后普通发射产出正确值。
"""

import numpy as np
import pytest

import quadrants as qd
from quadrants.lang import impl

from tests.helpers import test_utils


def _graph_cache_size():
    return impl.get_runtime().prog.get_graph_cache_size()


def _graph_num_nodes():
    return impl.get_runtime().prog.get_graph_num_nodes_on_last_call()


def _graph_total_builds():
    return impl.get_runtime().prog.get_graph_total_builds()


@test_utils.test(arch=qd.cpu)
def test_materialize_graph_non_graph_kernel_ineligible():
    """未声明 graph=True 的 kernel 不适用 — False, 缓存零增长。

    cpu 架构 (launcher 默认 materialize_graph=False) 上测资格闸本身;
    Kernel 直构 + host numpy 外部数组 (与 headless 编译门同款喂参形)。
    """
    from quadrants.lang.kernel import Kernel
    from quadrants.types.enums import AutodiffMode

    def plain_add(x: qd.types.ndarray(dtype=float, ndim=1)):
        for i in range(x.shape[0]):
            x[i] = x[i] + 1.0

    kernel = Kernel(plain_add, autodiff_mode=AutodiffMode.NONE)
    kernel.raise_on_templated_floats = impl.current_cfg().raise_on_templated_floats
    kernel.ensure_compiled(np.zeros(8, dtype=np.float32))

    assert _graph_cache_size() == 0
    assert kernel.materialize_graph(np.zeros(8, dtype=np.float32)) is False
    assert _graph_cache_size() == 0


@test_utils.test(arch=qd.cuda)
def test_materialize_graph_builds_without_launching():
    """物化只建图不发件: 数据面零触碰 + 缓存入账 + 随后发射正确。"""
    n = 256

    @qd.kernel(graph=True)
    def two_loops(x: qd.types.NDArray[qd.f32, 1]):
        for i in range(x.shape[0]):
            x[i] = x[i] + 1.0
        for i in range(x.shape[0]):
            x[i] = x[i] + 1.0

    x = qd.ndarray(qd.f32, (n,))
    x.from_numpy(np.zeros(n, dtype=np.float32))
    assert _graph_cache_size() == 0

    assert two_loops.materialize_graph(x) is True
    assert _graph_cache_size() == 1
    assert _graph_num_nodes() > 0

    # dry-run 判据: 建图不执行 — 数据面仍全零。
    x_np = x.to_numpy()
    assert np.allclose(x_np, 0.0), f"materialize must not execute kernels, got {x_np[:5]}"

    # 物化后的图可发射: 普通调用走缓存图, 结果正确。
    two_loops(x)
    assert np.allclose(x.to_numpy(), 2.0), f"post-materialize launch wrong: {x.to_numpy()[:5]}"
    assert _graph_cache_size() == 1  # 发射复用物化图, 不新建


@test_utils.test(arch=qd.cuda)
def test_materialize_graph_idempotent_no_rebuild():
    """重复物化幂等: cache 命中即 true, 不重建 (total_builds 不增)。"""

    @qd.kernel(graph=True)
    def idem_loop(x: qd.types.NDArray[qd.f32, 1]):
        for i in range(x.shape[0]):
            x[i] = x[i] + 1.0

    x = qd.ndarray(qd.f32, (32,))
    x.from_numpy(np.zeros(32, dtype=np.float32))
    assert idem_loop.materialize_graph(x) is True
    builds_after_first = _graph_total_builds()
    assert builds_after_first >= 1
    assert idem_loop.materialize_graph(x) is True
    assert _graph_total_builds() == builds_after_first
    # 幂等物化同样零执行。
    assert np.allclose(x.to_numpy(), 0.0)


@test_utils.test(arch=qd.cuda)
def test_graph_topology_golden_materialize_matches_launch():
    """P1-6 golden: 物化期拓扑 == 发射期拓扑 (node 数逐位相等)。

    两形状 (双 loop / 三 loop) 各建一枚 kernel: 先 materialize_graph 记
    node 数, 再普通发射记 node 数 — 相等即 "拓扑 = 任务链纯函数, 与建图
    触发路径无关"。跨后端 (amdgpu wave64 vs cuda) 同一断言在 P2 云窗跑同
    一文件对账。
    """

    def _make_kernel(n_loops):
        @qd.kernel(graph=True)
        def golden_kernel(x: qd.types.NDArray[qd.f32, 1]):
            for j in range(n_loops):
                for i in range(x.shape[0]):
                    x[i] = x[i] + 1.0

        return golden_kernel

    for n_loops in (2, 3):
        kernel = _make_kernel(n_loops)
        x = qd.ndarray(qd.f32, (128,))
        x.from_numpy(np.zeros(128, dtype=np.float32))

        assert kernel.materialize_graph(x) is True
        nodes_materialized = _graph_num_nodes()
        assert nodes_materialized > 0

        kernel(x)
        nodes_launched = _graph_num_nodes()
        assert nodes_launched == nodes_materialized, (
            f"topology drifted between materialize and launch paths: {nodes_materialized} vs {nodes_launched}"
        )
