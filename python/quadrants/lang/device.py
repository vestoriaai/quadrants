"""Backend-generic device capability API (ledger §134, G1).

设计哲学(§133 审计/用户裁决): 后端事实由 quadrants 拥有并隐藏在 engine 内,
调用方(mujoqo 等上层)只表达策略 —— 询问"这个设备有什么能力", 而不是自行
判别 arch 名。本模块统一并扩展现有的 arch 特定查询
(`impl.get_cuda_compute_capability` / `impl.get_max_shared_memory_bytes`),
给出一份 backend-generic 的能力快照:

- ``has_coop``: 硬件协作形态可用 = simt.block.SharedArray 落片上存储 +
  多 lane 硬件 subgroup + shuffle 集合操作。CPU virtual-block 模型
  (subgroup.py: 单 lane 退化)不构成硬件协作 → False。
- ``shared_memory_bytes``: per-block 片上存储上限(cuda 精确查询 optin 值,
  其余后端保守下界; 复用 impl.get_max_shared_memory_bytes)。
- ``subgroup_size``: 硬件 subgroup 宽度(CPU virtual 模型 = 1)。
- ``supports_graph_capture``: engine 整步捕获窗口
  (``Program::step_capture_begin/end/abort``)在后端可用 —— 与 C++ 侧
  step_capture_begin 的 arch 判定同源。
- ``supports_f64``: 设备 f64 算术(SPIR-V/metal 无 f64, A69/A55 事实)。
  §139 R1: 本字段为派生视图, 判定单点在 ``misc.is_dtype_supported``
  (SPIR-V codegen 同源原子事实), 此处不再持有独立硬表。
- occupancy 面: ``multiprocessor_count`` / ``max_threads_per_sm`` /
  ``max_threads_per_block`` + ``max_active_blocks_per_sm()`` 保守占用推导
  (线程/smem 预算级, 不含寄存器压力; per-kernel cuOccupancy 留后续)。

编译零接触不变量(§120 DoD③ 同源): 本 API 只读运行期设备/配置状态, 不进
任何编译缓存键, 不改变 trace 行为; 默认路径 PTX/缓存键逐字节不变。
"""

import dataclasses
from typing import Optional

from quadrants._lib import core as _qd_core
from quadrants.lang import impl
from quadrants.lang.misc import is_dtype_supported
from quadrants.types.primitive_types import f64


def _arch_is_cpu(arch) -> bool:
    return arch == _qd_core.arm64 or arch == _qd_core.x64


@dataclasses.dataclass(frozen=True)
class DeviceCapabilities:
    """Frozen capability snapshot for one backend arch.

    ``None`` 表示该后端不暴露此事实(保守未知, 由调用方策略决定退档),
    ``0``/``False`` 表示事实为否。字段语义见模块 docstring。
    含 ``cuda_`` 前缀字段 = CUDA 后端专属事实, 其余后端恒 ``None``
    (§139: 命名即来源, 不改名为后端无关名)。
    """

    arch_name: str
    has_coop: bool
    shared_memory_bytes: int
    subgroup_size: Optional[int]
    supports_graph_capture: bool
    supports_f64: bool
    # Memory placement (G1 附带, §133 A4): ``unified_memory`` = device
    # allocations are host-mappable without staging (UMA device, or the host
    # IS the device). ``host_bridge_required`` = host<->device array access
    # crosses a bridge kernel/copy. Compose for policy: e.g. "staging scalars
    # default host-visible" = bridge_required AND unified_memory (metal);
    # "host-written scalars host-visible" = unified_memory (cpu+metal).
    unified_memory: bool = False
    host_bridge_required: bool = False
    # §4.3 capability 键 (P0 修订域, 2026-12-26): graph exec 缓存 buffer
    # 指针跨 launch, buffer 释放必须令 replay 失配/拒飞 — 即 `graph_buffer_pin`.
    # v1 真值 = python 表 (存在 GraphExec 缓存指针形态的后端): cuda=1
    # (cuGraphExec), amdgpu=1 (hipGraphExec 同构, P2 真机门挂账), 其余 0
    # (vulkan 重录 / metal 未用 ICB / cpu 解释执行 — 无跨 launch 缓存指针
    # 面). P1 RHI 契约落地时转 query_int64("graph_buffer_pin") C++ 编译
    # 真值单源 (supports_step_capture §173 同模式), 本表退为派生视图.
    supports_graph_buffer_pin: bool = False
    cuda_compute_capability: Optional[int] = None
    multiprocessor_count: Optional[int] = None
    max_threads_per_sm: Optional[int] = None
    max_threads_per_block: Optional[int] = None

    def max_active_blocks_per_sm(self, block_dim: int, smem_per_block: int = 0) -> Optional[int]:
        """Conservative device-level occupancy bound (blocks per SM).

        Derived from the occupancy surface only (threads + shared-memory
        budget). Register pressure and per-kernel occupancy query
        (``cuOccupancyMaxActiveBlocksPerMultiprocessor``) are engine-line
        future work; treat the result as an upper bound until then.
        Returns ``None`` when the backend does not expose the occupancy
        surface.
        """
        if self.max_threads_per_sm is None or block_dim <= 0:
            return None
        limit = self.max_threads_per_sm // block_dim
        if smem_per_block > 0 and self.shared_memory_bytes > 0:
            limit = min(limit, self.shared_memory_bytes // smem_per_block)
        return limit


def capabilities_for_arch(arch) -> DeviceCapabilities:
    """Pure per-arch capability table (runtime queries on CUDA only).

    Kept arch-parameterized so the table itself is unit-testable without a
    device (e.g. the metal arm on a Linux CI box); ``capabilities()`` is the
    runtime wrapper over ``impl.current_cfg().arch``.
    """
    if arch == _qd_core.cuda:
        cc = int(impl.get_cuda_compute_capability())
        warp = int(_qd_core.query_int64("cuda_warp_size"))
        smem = int(impl.get_max_shared_memory_bytes(is_lowerbound_ok=True))
        return DeviceCapabilities(
            arch_name=arch.name,
            # simt.block.SharedArray -> __shared__ + simt.subgroup shuffles
            # (NVVM shuffle intrinsics require compute_70+; warp.py 同源事实).
            has_coop=cc >= 70 and smem > 0 and warp >= 32,
            shared_memory_bytes=smem,
            subgroup_size=warp,
            # Program::step_capture_begin/end/abort (cuStreamBeginCapture
            # window) 是 CUDA-only engine 件. §173 真值单源: 存在性经
            # query_int64 键自 C++ 编译真值(与 step_capture_begin 同谓词),
            # python 不再持硬表 True(双份漂移关闭, ledger :6121).
            supports_graph_capture=bool(_qd_core.query_int64("supports_step_capture")),
            # §139 R1: f64 判定单点 = misc.is_dtype_supported(SPIR-V codegen
            # 同源原子事实), 本表为派生视图(各臂同式, 不再各自持硬表).
            supports_f64=is_dtype_supported(arch, f64),
            # discrete GPU: device memory is not host-mappable, host<->device
            # access goes through bridge copies.
            unified_memory=False,
            host_bridge_required=True,
            # §4.3: cuGraphExec 缓存节点参数 buffer 指针 — 持针契约后端.
            supports_graph_buffer_pin=True,
            cuda_compute_capability=cc,
            multiprocessor_count=int(_qd_core.query_int64("cuda_multiprocessor_count")),
            max_threads_per_sm=int(_qd_core.query_int64("cuda_max_threads_per_multiprocessor")),
            max_threads_per_block=int(_qd_core.query_int64("cuda_max_threads_per_block")),
        )
    if arch == _qd_core.metal:
        return DeviceCapabilities(
            arch_name=arch.name,
            # tgmem-coop 形态的原始验证平台(metal-开发计划 §11.8-11.9);
            # threadgroup memory 32KB + Apple simdgroup 32 lanes.
            has_coop=True,
            shared_memory_bytes=32 * 1024,
            subgroup_size=32,
            # 整步捕获缺位(G3): step_capture_begin 非 cuda arch 恒 False.
            supports_graph_capture=False,
            # SPIR-V path has no f64 at all (A69/A55; an f64 statement reaching
            # codegen dies with 'Type f64 not supported').
            supports_f64=is_dtype_supported(arch, f64),
            # Apple UMA: shared-memory ("host-visible") allocations are
            # directly readable from host (R5 直读路径); bridge kernels still
            # exist for device-only arrays.
            unified_memory=True,
            host_bridge_required=True,
            max_threads_per_block=1024,
        )
    if _arch_is_cpu(arch):
        return DeviceCapabilities(
            arch_name=arch.name,
            # virtual-block model is real (SharedArray + barrier), but the
            # virtual-subgroup model is single-lane degenerate (subgroup.py):
            # no hardware cooperative lane parallelism.
            has_coop=False,
            shared_memory_bytes=0,
            subgroup_size=1,
            supports_graph_capture=False,
            supports_f64=is_dtype_supported(arch, f64),
            # host IS the device: allocations trivially host-visible, no bridge.
            unified_memory=True,
            host_bridge_required=False,
            # CPU virtual blocks accept block_dim in [1, 1024] (simt/block.py).
            max_threads_per_block=1024,
        )
    if arch == _qd_core.amdgpu:
        return DeviceCapabilities(
            arch_name=arch.name,
            # LDS 64KB per workgroup (RDNA2+) + wave64 lanes; simt lowering
            # 通过 ds_bpermute / wave barrier 实现 (subgroup.py).
            has_coop=True,
            shared_memory_bytes=64 * 1024,
            subgroup_size=64,
            supports_graph_capture=False,
            supports_f64=is_dtype_supported(arch, f64),
            # discrete GPU (§139, §138 Q4③a): device memory not host-mappable,
            # host<->device access crosses bridge copies (cuda 臂同语义).
            unified_memory=False,
            host_bridge_required=True,
            # §4.3: hipGraphExec 与 cuGraphExec 同构 (缓存指针形态成立);
            # P2 契约对齐前按 §4 表形态真值登记, 真机门挂账.
            supports_graph_buffer_pin=True,
            max_threads_per_block=1024,
        )
    if arch == _qd_core.vulkan:
        return DeviceCapabilities(
            arch_name=arch.name,
            # Conservative: subgroup feature levels vary per driver and the
            # backend does not query them yet; report False until feature
            # plumbing lands (engine line).
            has_coop=False,
            shared_memory_bytes=32 * 1024,
            subgroup_size=None,
            supports_graph_capture=False,
            supports_f64=is_dtype_supported(arch, f64),
            max_threads_per_block=None,
        )
    raise RuntimeError(f"device capabilities not implemented for arch {arch.name}")


def capabilities() -> DeviceCapabilities:
    """Capability snapshot for the current arch (call after ``qd.init``)."""
    return capabilities_for_arch(impl.current_cfg().arch)


__all__ = ["DeviceCapabilities", "capabilities", "capabilities_for_arch"]
