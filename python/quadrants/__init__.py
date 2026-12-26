# type: ignore
from typing import TYPE_CHECKING as _TYPE_CHECKING

from quadrants._lib import core as _qd_core

if _TYPE_CHECKING:
    from quadrants._lib.core.quadrants_python import CompileConfig

    cfg: CompileConfig | None

__version__ = (
    _qd_core.get_version_major(),
    _qd_core.get_version_minor(),
    _qd_core.get_version_patch(),
)
__version_str__ = ".".join(map(str, __version__))


def provenance():
    """W43B P0-wheel: read ``<dist-info>/provenance.json`` written at wheel
    build time (source commit, host, toolchain identity, cmake flags, native
    module sha256, build time). Returns ``None`` when absent (source-tree
    import or pre-provenance installs) — callers must treat None as
    "unknown recipe", NOT as a verified build.

    480 向前重认证前置件: dev79 判例 = 源树全同、配方不同、数值不同;
    本接口让任意已装 wheel 可自证配方身份。
    """
    import json
    import os

    try:
        from importlib.metadata import distributions

        for dist in distributions():
            try:
                if (dist.metadata.get("Name") or "").lower() != "quadrants":
                    continue
            except Exception:  # noqa: BLE001 - malformed dist entries
                continue
            try:
                # read_text resolves inside <dist-info>/ (locate_file resolves
                # against site-packages root, so it is wrong for siblings).
                raw = dist.read_text("provenance.json")
                if raw:
                    return json.loads(raw)
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001 - importlib.metadata unavailable
        pass
    # 兜底: 包目录旁 provenance.json (裸拷贝/editable 安装形态)
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "provenance.json")
    try:
        if os.path.exists(p):
            with open(p, "rb") as f:
                return json.loads(f.read().decode("utf-8"))
    except Exception:  # noqa: BLE001 - provenance must never break import
        pass
    return None

from quadrants import (
    ad,
    algorithms,
    experimental,
    interop,  # noqa: F401
    linalg,
    math,
    sparse,
    tools,
    types,
)
from quadrants._funcs import *
from quadrants._lib.utils import warn_restricted_version
from quadrants._logging import *
from quadrants._snode import *
from quadrants._tensor import *
from quadrants._tensor_wrapper import (
    MatrixTensor,
    Tensor,
    VectorTensor,
    wrap,
)

# Backward-compatible aliases for the prefixed tensor wrapper names.
_Tensor = Tensor
_VectorTensor = VectorTensor
_MatrixTensor = MatrixTensor
_wrap = wrap
from quadrants.lang import *  # pylint: disable=W0622 # TODO(archibate): It's `quadrants.lang.core` overriding `quadrants.core`
from quadrants.lang import (
    graph,  # noqa: F401  # the `qd.graph` namespace (do_while / parallel_context / parallel)
)
from quadrants.lang.intrinsics import *
from quadrants.types.annotations import *

# Provide a shortcut to types since they're commonly used.
from quadrants.types.primitive_types import *


def __getattr__(attr):
    if attr == "cfg":
        return None if lang.impl.get_runtime()._prog is None else lang.impl.current_cfg()
    if attr == "outer":
        from quadrants.lang.simt._tile import outer  # noqa: I001  # pylint: disable=import-outside-toplevel

        return outer
    raise AttributeError(f"module '{__name__}' has no attribute '{attr}'")


warn_restricted_version()
del warn_restricted_version

__all__ = [
    "Backend",
    "Tensor",
    "ad",
    "algorithms",
    "experimental",
    "linalg",
    "math",
    "sparse",
    "tensor",
    "tools",
    "types",
]
