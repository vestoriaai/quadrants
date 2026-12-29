"""DeviceCapabilities machine-model 字段与命名谓词门测试 (amd_support P0-1)。

两层:
- 纯表测试 (无设备/无 qd.init): amdgpu/metal/cpu 静态臂 + cc→fp64 档位映射
  纯函数 (capabilities_for_arch 是 arch 参数化纯表, 模块 docstring 口径:
  Linux 盒无卡可测 metal 臂; amdgpu 臂同理 — 静态表不探测设备)。
- cuda 臂 (有卡环境经 @test 装饰器 init): runtime 查询臂的 machine-model
  档位断言 (本机 RTX 3090 = cc 8.6 → 消费级 fp64 档 / matrix_core True /
  wide_wave False)。

谓词语义锚 (§11.2): wide_wave/dense_fp64/matrix_core 供上层分支消费替代
``arch ==`` 散判; 同一谓词在不同 arch 上取不同真值即其存在意义
(cjac_block metal-or-cuda 型共享分支的实证面)。
"""

import quadrants as qd
from quadrants._lib import core as _qd_core
from quadrants.lang.device import (
    _cuda_fp64_fp32_rate,
    capabilities_for_arch,
)

from tests.helpers import test_utils


def test_cuda_fp64_rate_table_pure():
    """cc→fp64 档位映射单点: 数据中心显式集合 1:2, 其余 1:32 保守上界。"""
    assert _cuda_fp64_fp32_rate(70) == 0.5  # V100
    assert _cuda_fp64_fp32_rate(80) == 0.5  # A100
    assert _cuda_fp64_fp32_rate(90) == 0.5  # H100
    assert _cuda_fp64_fp32_rate(100) == 0.5  # B100
    assert _cuda_fp64_fp32_rate(75) == 0.03125  # Turing GeForce
    assert _cuda_fp64_fp32_rate(86) == 0.03125  # Ampere GeForce (3090)
    assert _cuda_fp64_fp32_rate(89) == 0.03125  # Ada
    assert _cuda_fp64_fp32_rate(120) == 0.03125  # 消费 Blackwell (12.0 ≠ 数据中心)


def test_amdgpu_arm_machine_model_pure():
    """amdgpu 臂静态 descriptor: wave64 + 256 VGPR + MFMA + CDNA fp64 档。

    无设备可测 (表口径); gfx 细分 probe 挂账 P2 — 本测试锚的就是"表在
    Linux 盒可静态回归"这件事本身。
    """
    caps = capabilities_for_arch(_qd_core.amdgpu)
    assert caps.arch_name == "amdgpu"
    assert caps.subgroup_size == 64
    assert caps.wide_wave is True
    assert caps.shared_memory_bytes == 64 * 1024
    assert caps.has_coop is True
    assert caps.vgpr_limit == 256
    assert caps.has_matrix_core is True
    assert caps.matrix_core is True
    assert caps.fp64_fp32_rate == 0.5
    assert caps.dense_fp64 is True
    # 能力面锚点不回归: 整步捕获缺位 (§3.1 平铺图物化落地前恒 False)。
    assert caps.supports_graph_capture is False
    # M13b 标的事实: 并行 atomic 认领序浮动 → 需规范化 (cuda 同判)。
    assert caps.deterministic_atomic_claim_order is False
    # 放置面: discrete GPU, host<->device 走 bridge。
    assert caps.unified_memory is False
    assert caps.host_bridge_required is True


def test_metal_arm_machine_model_pure():
    """metal 臂: simdgroup32 → wide_wave False; 无 f64 → dense_fp64 False。"""
    caps = capabilities_for_arch(_qd_core.metal)
    assert caps.subgroup_size == 32
    assert caps.wide_wave is False
    assert caps.shared_memory_bytes == 32 * 1024
    assert caps.supports_f64 is False
    assert caps.dense_fp64 is False
    assert caps.has_matrix_core is None  # 不暴露 → 谓词 False (保守退档)
    assert caps.matrix_core is False
    assert caps.deterministic_atomic_claim_order is None  # 未暴露, 退档归调用方


def test_cpu_arm_machine_model_pure():
    """cpu 臂: virtual subgroup 单 lane → 全部 wave 布局谓词 False。"""
    caps = capabilities_for_arch(_qd_core.x64)
    assert caps.subgroup_size == 1
    assert caps.wide_wave is False
    assert caps.has_coop is False
    assert caps.vgpr_limit is None
    assert caps.matrix_core is False
    assert caps.deterministic_atomic_claim_order is True  # 串行 = 池升序确定


@test_utils.test(arch=qd.cuda)
def test_cuda_arm_machine_model_runtime():
    """cuda 臂 runtime 查询臂 (3090: cc 8.6): 消费级档位全锚。"""
    caps = capabilities_for_arch(qd.cuda)
    assert caps.subgroup_size == 32
    assert caps.wide_wave is False
    assert caps.vgpr_limit == 255
    assert caps.cuda_compute_capability is not None
    assert caps.cuda_compute_capability >= 80
    assert caps.has_matrix_core is True
    assert caps.matrix_core is True
    assert caps.fp64_fp32_rate == 0.03125
    assert caps.dense_fp64 is False
    assert caps.deterministic_atomic_claim_order is False
    # occupancy 数学仍工作 (machine-model 字段不影响既有面)。
    assert caps.max_active_blocks_per_sm(256) is not None


def test_predicate_arch_neutrality():
    """同一谓词跨 arch 不同真值 = 谓词层存在的意义 (§11.2 判据锚)。

    amdgpu(wave64) wide_wave=True 而 cuda(warp32) 的纯表语义 False —
    上层 "lane 布局资格" 类分支 (如 cjac_block 的 metal-or-cuda 共享面)
    迁移后应问谓词而非 arch 名。此测试不 init 设备, cuda 侧用 metal/cpu
    同构对照表表达 (metal=32 与 cuda=32 同宽, 语义一致)。
    """
    amd = capabilities_for_arch(_qd_core.amdgpu)
    metal = capabilities_for_arch(_qd_core.metal)
    cpu = capabilities_for_arch(_qd_core.x64)
    assert amd.wide_wave and not metal.wide_wave and not cpu.wide_wave
    # lane-coop 布局的真问题 = nv <= subgroup_size (参数化, 非布尔)。
    assert amd.subgroup_size >= 64 and metal.subgroup_size == 32
