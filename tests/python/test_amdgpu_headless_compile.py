"""Headless amdgpu 编译门 (amd_support P0-2)。

验证链: QD_AMDGPU_MCPU 下 qd.init(arch=amdgpu) 走 compile-only Program
(无 HIP runtime/驱动/设备) → runtime module + 用户内核经完整 LLVM AMDGPU
管线 (module prep → libdevice link → TargetMachine gfx942 → ld.lld) 产出
COV6 hsaco 落盘 (QD_AMDGPU_DUMP_DIR) → launch 语义拒飞 (null module)。

这是 gfx942 全核资源账的管线门: 本测试绿 = "任意 DSL 内核可在无卡机器
交叉编译到 gfx942" 成立, 资源账 (scripts/amdgpu_resource_audit.py) 的
取数口即为 dump 目录。

环境前置 (模块级设置 — conftest wanted_arch fixture 在 setup 时 init,
env 必须先于 init 就位; 门纪律每文件一进程, 不外泄):
  QD_AMDGPU_MCPU=gfx942
  QD_AMDGPU_DUMP_DIR=<tmp>
  QD_LIB_DIR=<tmp>/runtime          (runtime_rocm70 兄弟目录结构)
  ROCM_PATH=<prefix>/llvm/bin/ld.lld 所在 prefix
外部依赖: ld.lld (headless 机器由 ~/.cache/qd-build-cache/lld-18-local 提供)。
"""

import os
import pathlib
import struct
import tempfile

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_LIB_PARENT = pathlib.Path(tempfile.mkdtemp(prefix="qd_libdir_headless_"))
_ROCM70 = _REPO_ROOT / "external" / "amdgpu_libdevice_rocm70"
_DUMP = os.environ.get("QD_AMDGPU_DUMP_DIR") or tempfile.mkdtemp(prefix="qd_hsaco_headless_")
os.makedirs(_DUMP, exist_ok=True)
if _ROCM70.is_dir():
    try:
        (_LIB_PARENT / "runtime_rocm70").symlink_to(_ROCM70, target_is_directory=True)
    except FileExistsError:
        pass
os.environ.setdefault("QD_AMDGPU_MCPU", "gfx942")
os.environ["QD_AMDGPU_DUMP_DIR"] = _DUMP
os.environ["QD_LIB_DIR"] = str(_LIB_PARENT / "runtime")
os.environ.setdefault("ROCM_PATH", "/home/qwe/.cache/qd-build-cache/lld-18-local")

import quadrants as qd
from quadrants.lang import device as qd_device
from quadrants.lang import impl as qd_impl

import tests.helpers.test_utils as test_utils

_EM_AMDGPU = 224  // 1  # e_machine for amdgcn code objects


def _is_amdgpu_elf(path: pathlib.Path) -> tuple[bool, str]:
    with open(path, "rb") as f:
        head = f.read(20)
    if len(head) < 20 or head[:4] != b"\x7fELF":
        return False, "not ELF"
    machine = struct.unpack("<H", head[18:20])[0]
    return machine == _EM_AMDGPU, f"e_machine={machine}"


@test_utils.test(arch=qd.amdgpu)
def test_headless_init_reaches_compile_only_program():
    """init(arch=amdgpu) 不降级到 host arch — compile-only Program 成立。"""
    caps = qd_device.capabilities()
    assert caps.arch_name == "amdgpu"
    assert caps.supports_graph_capture is False
    # runtime module 在 init 时已经过 headless 管线 (含 ld.lld) 编译 —
    # 编译失败会直接在 init 抛错, 走不到这里。


@test_utils.test(arch=qd.amdgpu)
def test_trivial_kernel_compiles_to_gfx942_hsaco():
    """用户内核 materialize + compile_kernel → gfx942 hsaco 落盘。"""
    dump_dir = pathlib.Path(os.environ["QD_AMDGPU_DUMP_DIR"])

    @qd.kernel
    def _trivial_headless(x: qd.types.ndarray(dtype=float, ndim=1)):
        x[0] = x[0] + 1.0

    _trivial_headless.materialize(None, py_args=())
    t_kernel = _trivial_headless.materialized_kernels[
        (_trivial_headless.func, 0, _trivial_headless.autodiff_mode)
    ]
    prog = qd_impl.get_runtime().prog
    compile_result = prog.compile_kernel(prog.config(), prog.get_device_caps(), t_kernel)
    assert compile_result.compiled_kernel_data is not None

    dumps = sorted(dump_dir.glob("*.hsaco"))
    assert dumps, f"no hsaco dumped into {dump_dir}"
    ok, detail = _is_amdgpu_elf(dumps[-1])
    assert ok, f"{dumps[-1]} is not an amdgpu ELF: {detail}"


@test_utils.test(arch=qd.amdgpu)
def test_headless_launch_refused():
    """headless 下 launch 必须以显式错误失败 (null module), 不静默。"""
    _ = pathlib.Path(os.environ["QD_AMDGPU_DUMP_DIR"])

    @qd.kernel
    def _never_launch_headless(x: qd.types.ndarray(dtype=float, ndim=1)):
        x[0] = 0.0

    buf = qd.ndarray(dtype=qd.f32, shape=(8,))
    raised = False
    try:
        _never_launch_headless(buf)
    except Exception:
        raised = True
    assert raised, "headless launch must fail loudly (null module), not succeed silently"
