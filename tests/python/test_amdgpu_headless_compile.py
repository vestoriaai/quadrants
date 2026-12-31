"""Headless amdgpu 编译门 (amd_support P0-2)。

验证链: QD_AMDGPU_MCPU 下 qd.init(arch=amdgpu) 走 compile-only Program
(无 HIP runtime/驱动/设备) → runtime module + 用户内核经完整 LLVM AMDGPU
管线 (module prep → libdevice link → TargetMachine gfx942 → ld.lld) 产出
COV6 hsaco 落盘 (QD_AMDGPU_DUMP_DIR) → launch 面无设备即响亮拒绝。

这是 gfx942 全核资源账的管线门: 本门绿 = "任意 DSL 内核可在无卡机器
交叉编译到 gfx942" 成立, 资源账 (scripts/amdgpu_resource_audit.py) 的
取数口即为 dump 目录。

环境前置 (模块级设置 — conftest wanted_arch fixture 在 setup 时 init,
env 必须先于 init 就位; 门纪律每文件一进程, 不外泄):
  QD_AMDGPU_MCPU=gfx942
  QD_AMDGPU_DUMP_DIR=<tmp>
  ROCM_PATH=<prefix>/llvm/bin/ld.lld 所在 prefix (lld-22: COV6 对象需同代 lld)
  LD_LIBRARY_PATH=<lld prefix>/root/usr/lib/x86_64-linux-gnu (deb 提取态)
外部依赖: ld.lld 22 (headless 机器由 ~/.cache/qd-build-cache/lld-22-local 提供)。
"""

import os
import pathlib
import struct
import tempfile

import numpy as np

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
os.environ.setdefault("ROCM_PATH", "/home/qwe/.cache/qd-build-cache/lld-22-local")
os.environ.setdefault(
    "LD_LIBRARY_PATH", "/home/qwe/.cache/qd-build-cache/lld-22-local/root/usr/lib/x86_64-linux-gnu"
)

import quadrants as qd
from quadrants.lang import device as qd_device
from quadrants.lang import impl as qd_impl
from quadrants.lang.kernel import Kernel
from quadrants.types.enums import AutodiffMode

import tests.helpers.test_utils as test_utils

_EM_AMDGPU = 224  # e_machine for amdgcn code objects


def _compile_one(kernel_fn):
    """kernel_impl kernel() 的同款 Kernel 构造 + ensure_compiled + compile_kernel。

    @qd.kernel 返回 QuadrantsCallable 包装, Kernel 本体不可见 — 编译门
    直接按仓库构造形 (kernel_impl.py: kernel() → Kernel(_func, NONE)) 建
    Kernel。arg_spec_sigs 必须经 launch 同款 mapper.lookup 产出 (AST 绑定
    面硬断言), 喂参用 host 态 numpy 外部数组 — external-array 签名路径
    只读 .shape/.dtype, 不触设备分配 (headless 无设备)。
    """
    kernel = Kernel(kernel_fn, autodiff_mode=AutodiffMode.NONE)
    # launch 路径在 __call__ 里从 runtime config 取该 flag (kernel.py:1487) —
    # 编译门不经 __call__, 按同源补齐 ensure_compiled 的前置。
    kernel.raise_on_templated_floats = qd_impl.current_cfg().raise_on_templated_floats
    kernel.ensure_compiled(np.zeros(8, dtype=np.float32))
    t_kernel = next(iter(kernel.materialized_kernels.values()))
    prog = qd_impl.get_runtime().prog
    compiled = prog.compile_kernel(prog.config(), prog.get_device_caps(), t_kernel)
    assert compiled.compiled_kernel_data is not None
    return kernel


def _is_amdgpu_elf(path: pathlib.Path) -> tuple[bool, str]:
    with open(path, "rb") as f:
        head = f.read(20)
    if len(head) < 20 or head[:4] != b"\x7fELF":
        return False, "not ELF"
    machine = struct.unpack("<H", head[18:20])[0]
    return machine == _EM_AMDGPU, f"e_machine={machine}"


# offline_cache/src_ll_cache 双关: 编译门语义 = 每轮真过 LLVM→lld 管线,
# qdcache 命中会绕开 JIT add_module (dump 取数口随之空转)。
@test_utils.test(arch=qd.amdgpu, offline_cache=False, src_ll_cache=False)
def test_headless_init_reaches_compile_only_program():
    """init(arch=amdgpu) 不降级到 host arch — compile-only Program 成立。"""
    caps = qd_device.capabilities()
    assert caps.arch_name == "amdgpu"
    assert caps.supports_graph_capture is False
    # runtime module 在 init 时已经过 headless 管线 (含 ld.lld) 编译 —
    # 编译失败会直接在 init 抛错, 走不到这里。


# offline_cache/src_ll_cache 双关: 编译门语义 = 每轮真过 LLVM→lld 管线,
# qdcache 命中会绕开 JIT add_module (dump 取数口随之空转)。
@test_utils.test(arch=qd.amdgpu, offline_cache=False, src_ll_cache=False)
def test_trivial_kernel_compiles_to_gfx942_hsaco():
    """用户内核 materialize + compile_kernel → gfx942 hsaco 落盘。"""
    dump_dir = pathlib.Path(os.environ["QD_AMDGPU_DUMP_DIR"])

    def _trivial_headless(x: qd.types.ndarray(dtype=float, ndim=1)):
        x[0] = x[0] + 1.0

    _compile_one(_trivial_headless)

    dumps = sorted(dump_dir.glob("*.hsaco"))
    assert dumps, f"no hsaco dumped into {dump_dir}"
    ok, detail = _is_amdgpu_elf(dumps[-1])
    assert ok, f"{dumps[-1]} is not an amdgpu ELF: {detail}"


# offline_cache/src_ll_cache 双关: 编译门语义 = 每轮真过 LLVM→lld 管线,
# qdcache 命中会绕开 JIT add_module (dump 取数口随之空转)。
@test_utils.test(arch=qd.amdgpu, offline_cache=False, src_ll_cache=False)
def test_headless_null_module_launch_refused():
    """headless 下已编译内核的 launch 面必须响亮失败, 不静默。

    经 Kernel 调用路径喂 host numpy 外部数组 (签名/绑定同编译期), 无设备
    ⇒ launch 执行面任何调用都以异常失败, 编译产物落盘不等于可执行。
    """

    def _never_launch_headless(x: qd.types.ndarray(dtype=float, ndim=1)):
        x[0] = 0.0

    kernel = _compile_one(_never_launch_headless)
    raised = False
    try:
        kernel(np.zeros(8, dtype=np.float32))
    except Exception:
        raised = True
    assert raised, "headless launch must fail loudly (null module), not succeed silently"


@test_utils.test(arch=qd.amdgpu, offline_cache=False, src_ll_cache=False)
def test_headless_graph_materialize_refused():
    """headless 物化面与发射面同闸 (P1-5): 建图触 HIP driver → 响亮拒绝。

    materialize_graph = 建图+实例化 (graph_create/instantiate 全 driver 面),
    无设备机器上与 launch 同语义 — 异常拒绝, 不静默。
    """

    def _never_materialize_headless(x: qd.types.ndarray(dtype=float, ndim=1)):
        x[0] = x[0] + 1.0

    kernel = Kernel(_never_materialize_headless, autodiff_mode=AutodiffMode.NONE)
    kernel.raise_on_templated_floats = qd_impl.current_cfg().raise_on_templated_floats
    # 装饰器路径 (kernel_impl.kernel()) 会设 use_graph — 直构同款补齐,
    # 否则资格闸先拒, 走不到 headless 响亮拒绝。
    kernel.use_graph = True
    kernel.ensure_compiled(np.zeros(8, dtype=np.float32))
    raised = False
    try:
        kernel.materialize_graph(np.zeros(8, dtype=np.float32))
    except Exception:
        raised = True
    assert raised, "headless graph materialization must fail loudly (no HIP driver)"
