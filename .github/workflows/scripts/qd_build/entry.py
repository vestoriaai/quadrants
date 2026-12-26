# -*- coding: utf-8 -*-

import argparse
import hashlib
import glob
import os
import platform
import shutil
import sys
import subprocess
from pathlib import Path

import psutil

from . import misc
from .alter import handle_alternate_actions
from .cmake import cmake_args
from .compiler import setup_clang, setup_msvc
from .glslang import setup_glslang
from .llvm import setup_llvm
from .misc import banner, path_prepend
from .ospkg import setup_os_pkgs
from .sccache import setup_sccache
from .tinysh import Command, CommandFailed, nice, sh
from .vulkan import setup_vulkan


# -- code --
def _build_identity_stamp() -> str:
    # A29: identity of what the build SHOULD produce. scikit-build-core + ninja
    # are timestamp-driven, so a git checkout that rewinds file mtimes (branch
    # switch, revert) leaves stale objects in the build dir and the wheel ships
    # old binaries. The stamp = source commit + CMAKE_ARGS hash; a mismatch
    # nukes the build dir so the next configure starts clean.
    import hashlib

    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    ca = os.environ.get("CMAKE_ARGS", "")
    return hashlib.sha256(f"{head}\n{ca}".encode()).hexdigest()


def _enforce_build_stamp(stamp: str) -> None:
    for bdir in glob.glob("build/cp*"):
        sfile = Path(bdir) / ".build_stamp"
        if sfile.exists() and sfile.read_text().strip() != stamp:
            print(f"[A29] build dir {bdir} identity changed - removing stale build tree")
            shutil.rmtree(bdir, ignore_errors=True)


def _write_build_stamp(stamp: str) -> None:
    for bdir in glob.glob("build/cp*"):
        (Path(bdir) / ".build_stamp").write_text(stamp)


@banner("Build Quadrants Wheel")
def build_wheel(python: Command) -> None:
    # cmake_args.writeback() renders the effective options into CMAKE_ARGS for scikit-build-core.
    cmake_args.writeback()

    stamp = _build_identity_stamp()
    _enforce_build_stamp(stamp)

    plat = None
    u = platform.uname()
    match (u.system, u.machine):
        case ("Linux", "x86_64"):
            plat = "manylinux_2_27_x86_64"
        case ("Linux", "arm64") | ("Linux", "aarch64"):
            plat = "manylinux_2_27_aarch64"
        case ("Darwin", _):
            plat = "macosx_13_0_arm64"

    # Clear stale wheels so the tag-stamping step below is unambiguous.
    for whl in glob.glob("dist/quadrants-*.whl"):
        os.remove(whl)

    # Build via scikit-build-core. Use `pip wheel` (not `python -m build`) because the repo ships a top-level build.py
    # that would shadow the `build` module under `-m`. --no-build-isolation: the LLVM/clang toolchain is not
    # pip-installable (it is provisioned by setup_basic_build_env above), so build deps come from this env.
    with nice():
        python("-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-w", "dist", ".")

    if plat:
        wheels = glob.glob("dist/quadrants-*.whl")
        assert len(wheels) == 1, f"expected exactly one freshly built wheel, got {wheels}"
        # scikit-build-core emits a bare linux_x86_64 / macosx_* tag; stamp the distribution platform tag the project
        # ships under (manylinux / macOS).
        python("-m", "wheel", "tags", "--platform-tag", plat, "--remove", wheels[0])

    wheels = glob.glob("dist/quadrants-*.whl")
    if wheels:
        _inject_wheel_provenance(wheels[0])

    _write_build_stamp(stamp)


def _inject_wheel_provenance(wheel_path: str) -> None:
    """W43B P0-wheel provenance (480 向前重认证前置件): write
    ``<dist-info>/provenance.json`` into the built wheel — source commit, host,
    toolchain identity, cmake flags, the native module's sha256 and the build
    time. Read back at runtime via ``quadrants.provenance()`` so any installed
    binary can self-attest which recipe produced it (dev79-recipe incident:
    identical source, different recipe, different numerics — provenance closes
    that blind spot)."""
    import datetime
    import hashlib
    import json
    import zipfile

    def _git(*args: str) -> str:
        out = subprocess.run(["git", *args], capture_output=True, text=True)
        return out.stdout.strip()

    # Locate the native module inside the wheel (largest .so/.pyd under
    # quadrants/_lib/) and hash it from the archive.
    so_name = None
    so_best = -1
    with zipfile.ZipFile(wheel_path) as zf:
        for info in zf.infolist():
            n = info.filename
            if n.startswith("quadrants/_lib/") and (n.endswith(".so") or n.endswith(".pyd")):
                if info.file_size > so_best:
                    so_best = info.file_size
                    so_name = n
        provenance = {
            "schema": "quadrants-provenance/1",
            "source_commit": _git("rev-parse", "HEAD"),
            "source_describe": _git("describe", "--always", "--tags"),
            "source_dirty": bool(_git("status", "--porcelain")),
            "host": platform.node(),
            "platform": platform.platform(),
            "cmake_args": os.environ.get("CMAKE_ARGS", ""),
            "llvm_dir": os.environ.get("LLVM_DIR", ""),
            "python": sys.version.split()[0],
            "built_at": datetime.datetime.now().astimezone().isoformat(),
            "native_module": so_name,
            "native_module_sha256": None,
        }
        if so_name is not None:
            provenance["native_module_sha256"] = hashlib.sha256(zf.read(so_name)).hexdigest()

    provenance_path = None
    with zipfile.ZipFile(wheel_path) as zf:
        for n in zf.namelist():
            if n.endswith(".dist-info/METADATA"):
                provenance_path = n[: -len("METADATA")] + "provenance.json"
                break
    assert provenance_path is not None, f"no dist-info in {wheel_path}"

    tmp = wheel_path + ".prov.tmp"
    with zipfile.ZipFile(wheel_path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            zout.writestr(info, zin.read(info.filename))
        zout.writestr(provenance_path, json.dumps(provenance, indent=2, sort_keys=True))
    os.replace(tmp, wheel_path)
    print(f"[qd_build] provenance injected: {provenance_path} "
          f"(commit {provenance['source_commit'][:12]}, "
          f"so sha256 {(provenance['native_module_sha256'] or 'n/a')[:16]})")


def setup_basic_build_env():
    u = platform.uname()
    setup_clang(as_compiler=False)
    if (u.system, u.machine) == ("Windows", "AMD64"):
        # Use MSVC on Windows
        setup_msvc()

    setup_llvm()
    # Windows and macOS: the SDK supplies glslang for compiling GLSL helpers.
    # Linux: validation layers + SPIR-V tools (shader debug printf support).
    # macOS: the SDK bundles a current MoltenVK that advertises `VK_KHR_buffer_device_address`, which
    # the adstack sizer shader needs for `ExternalTensorRead` via Physical Storage Buffer addressing.
    # The Vulkan-Taichi-assets pin at `quadrants/rhi/CMakeLists.txt:40` is too old for PSB; wiring
    # `setup_vulkan()` here lets the CMake glue pick up `$VULKAN_SDK/lib/libMoltenVK.dylib` (the flat
    # layout LunarG's macOS SDK uses - see the layout note in `vulkan.py::setup_vulkan`) and ship
    # that in the wheel instead.
    setup_vulkan()

    setup_glslang()
    sccache = setup_sccache()
    python = sh.bake(sys.executable)
    return sccache, python


def _venv_bindir(venv: str) -> str:
    return os.path.join(venv, "Scripts" if platform.system() == "Windows" else "bin")


@banner("Resolve virtualenv")
def ensure_venv() -> None:
    # The interactive `--shell` / `-w` flows target a virtualenv so the editable install works. If
    # the user already activated one, use it; otherwise fall back to the repo's ./.venv. Exporting
    # VIRTUAL_ENV and putting its bin first on PATH (both captured into env.sh / the --shell rc) makes
    # python/pip/uv resolve to it even when the user did not activate it before invoking build.py --
    # which is the common footgun, since `./build.py` runs under whatever `python` is on PATH.
    if os.environ.get("VIRTUAL_ENV"):
        return
    candidate = os.path.join(os.getcwd(), ".venv")
    if os.path.exists(os.path.join(_venv_bindir(candidate), "activate")):
        os.environ["VIRTUAL_ENV"] = candidate
        path_prepend("PATH", _venv_bindir(candidate))
        misc.info(f"No active virtualenv; using the repo virtualenv at {candidate}")
    else:
        misc.warn(
            f"No active virtualenv and none found at {candidate}. The editable install would run "
            "against the system interpreter. Create one first, e.g. `uv venv --python 3.12`."
        )


@banner("Install Python deps (pip, dev, test)")
def setup_python_deps() -> None:
    # Convenience for the interactive `--shell` / `-w` flows: install pip plus the dev + test
    # dependency groups into the target virtualenv so a subsequent editable install just works.
    # pip is installed explicitly because the project's venv is created by `uv venv`, which does not
    # seed pip -- without this a bare `pip install -e .` in the build shell falls through PATH to the
    # system (externally-managed) interpreter. Skipped when no virtualenv could be resolved -- it
    # never touches a system / externally-managed interpreter, and the CI `wheel` path provisions
    # deps separately.
    venv = os.environ.get("VIRTUAL_ENV")
    if not venv:
        return
    groups = ("--group", "dev", "--group", "test")
    try:
        if shutil.which("uv"):
            # uv installs into VIRTUAL_ENV; "pip" seeds pip into the uv-created venv.
            sh.uv("pip", "install", "pip", *groups)
        else:
            # Target the venv's interpreter explicitly: sys.executable may be the system python that
            # launched build.py, not the resolved venv. A python -m venv venv already has pip.
            sh.bake(os.path.join(_venv_bindir(venv), "python"))("-m", "pip", "install", *groups)
    except CommandFailed as e:
        misc.warn(
            f"Installing dev/test dependency groups failed ({e}); continuing. "
            "Install them manually with `uv pip install pip --group dev --group test`."
        )


def _is_sccache_running():
    for proc in psutil.process_iter(attrs=["name", "cmdline"]):
        try:
            if proc.info["cmdline"] and "sccache" in proc.info["cmdline"][0]:
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return False


def action_wheel():
    setup_os_pkgs()
    sccache, python = setup_basic_build_env()

    # Explicitly start sccache server before the build
    if _is_sccache_running():
        print("sccache already appears to be running")
    else:
        sccache("--start-server")

    # For the interactive convenience flows, resolve + prepare a venv for the editable install.
    if misc.options.shell or misc.options.write_env:
        ensure_venv()
        setup_python_deps()

    handle_alternate_actions()
    build_wheel(python)
    try:
        sccache("-s")
    except CommandFailed:
        pass


def parse_args():
    parser = argparse.ArgumentParser()

    # Possible actions:
    #   wheel: build the wheel
    help = 'Action, may be build target "wheel" for opening the cache directory.'
    parser.add_argument("action", type=str, nargs="?", default="wheel", help=help)

    help = "Do not build, write environment variables to file instead"
    parser.add_argument("-w", "--write-env", type=str, default=None, help=help)

    help = "Do not build, start a shell with environment variables set instead"
    parser.add_argument("-s", "--shell", action="store_true", help=help)

    help = (
        "Python version to use, e.g. '3.12', '3.14', or 'native' to not use an isolated python environment. "
        "Defaults to the same version of the current python interpreter."
    )
    parser.add_argument("--python", default=None, help=help)

    options = parser.parse_args()
    return options


def main() -> int:
    options = parse_args()
    misc.options = options

    def action_notimpl():
        raise RuntimeError(f"Unknown action: {options.action}")

    dispatch = {
        "wheel": action_wheel,
    }

    dispatch.get(options.action, action_notimpl)()

    return 0
