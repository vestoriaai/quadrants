"""External-operator loading pipeline (engine mechanism; §135, §133 audit C1/G2).

Layering contract (§133): the *physical operator spec* — consumer device TU,
entry symbol baking, eligibility/available predicates, env policy — stays with
the declaring application module (e.g. mujoqo ``chol_mathdx_bridge`` declares
the fused chol gather/potrf/potrs/scatter consumer). The *loading pipeline*
here is engine-borne, same family as the engine's own NVRTC/JIT mechanism
(``runtime/cuda/jit_cuda.cpp`` + ptx cache) but for externally produced
device inputs:

  1. external device-library registration — precompiled products plus entry
     signatures. A built-in ``mathdx`` provider ships here (cuSolverDx solver
     products via the warp transport; capability discovery reuses warp's
     ``wp_is_mathdx_enabled`` / ``_get_mathdx_arch`` verbatim instead of
     reimplementing them).
  2. compile cache with fingerprint-validated meta — the cache-key seed/stem
     formats are supplied by the spec so pre-existing on-disk products stay
     valid byte-for-byte (LTOIR cubins are pure device arithmetic, so a
     loading refactor must not change them, gate §135-①). The engine's own
     offline-cache keys are untouched by this module — §120 invariant:
     default path byte-identical.
  3. NVRTC ``-dlto`` consumer compile → nvJitLink LTO link (consumer LTOIR +
     device-lib LTOIRs + universal fatbin) → ``cuModuleLoadData``.
  4. launch binding on the engine current stream: per-call pointer/shape
     packing driven by the spec's declared ABI layout, capture-window streams
     picked up automatically (graph capture collects the external launch as a
     node), plus a recorder hook so dry-record replay protocols (app-level
     step-graph recorders) can intercept the launch without executing it.
  5. context discipline: compilation/loading never *switches* CUDA context —
     if no context is current it binds the transport's context; the engine
     context stays current on the production path (two primary contexts'
     legacy streams never synchronize across contexts → cross-ctx launches
     read/write race).

Spec/API split summary::

    app (mujoqo)                        engine (this module)
    ----------------------------------  --------------------------------
    consumer TU text                    NVRTC -dlto compile
    entry symbol reference              cuSolverDx entry ABI (mathdx lib)
    threads/prec policy                 solver-product compile + disk cache
    eligibility / available gates       discovery + context discipline
    cache key seed/stem formats         cubin cache write/read + meta check
    launch ABI layout declaration       pointer packing + stream + launch
    recorder install                    recorder dispatch

Env contracts (consumed here): ``QD_EXTOP_CACHE_DIR`` (generic override, new)
with legacy fallback ``QD_MATHDX_CACHE_DIR`` → default ``~/.cache/mujoco_qd/
mathdx`` (byte-stable default path so existing caches keep hitting), and
``QD_MATHDX_DEBUG=1`` (pipeline debug logging; device-side debug defines stay
a spec-side ``extra_nvrtc`` decision).
"""

import ctypes
import hashlib
import os
import tempfile
from pathlib import Path

CACHE_DIR = (
    os.environ.get("QD_EXTOP_CACHE_DIR")
    or os.environ.get("QD_MATHDX_CACHE_DIR")
    or str(Path.home() / ".cache" / "mujoco_qd" / "mathdx")
)

_DEBUG = os.environ.get("QD_MATHDX_DEBUG") == "1"


def _log(tag, *args):
    if _DEBUG:
        print(f"[{tag}]", *args, flush=True)


# ---------------------------------------------------------------------------
# Dry-record hook: app-level recorders (e.g. mujoqo step_graph) intercept the
# external launch during dry recording — the launcher must NOT execute then;
# the capture pass replays the recorded launcher on the capture stream.
# ---------------------------------------------------------------------------

_RECORDER = None


def set_launch_recorder(fn) -> None:
    """Install (or replace) the launch recorder ``fn(launcher, call_args)->bool``.

    Returning True means "recorded, do not execute". ``None`` disables.
    """
    global _RECORDER
    _RECORDER = fn


# ---------------------------------------------------------------------------
# Device-library registry (precompiled lib + entry signatures)
# ---------------------------------------------------------------------------

_DEVICE_LIBS: dict = {}


def register_device_lib(name, lib) -> None:
    """Register (or replace) an external device library under ``name``."""
    _DEVICE_LIBS[name] = lib


def device_lib(name):
    return _DEVICE_LIBS[name]


def mathdx_state() -> dict:
    """mathdx discovery state dict (diagnostic surface; ``ok``/``reason``/...)."""
    return _MATHDX.state


def mathdx_discover() -> bool:
    """mathdx capability discovery (idempotent, conservative degradation)."""
    return _MATHDX.discover()


def mathdx_entry_symbol(name, bs, arch, threads, prec) -> bytes:
    """cuSolverDx entry symbol ABI (warp ``build.py`` mangling, single source)."""
    return _MATHDX.entry_symbol(name, bs, arch, threads, prec)


class MathdxDeviceLib:
    """Built-in ``mathdx`` device library (warp-transported cuSolverDx products).

    Products per ``OperatorSpec``+arch: potrf/potrs solver LTOIRs plus the
    universal fatbin, disk-cached under ``CACHE_DIR`` with a warp-version/
    arch/threads/prec fingerprint (``.smeta``). Entry ABI: warp's
    ``{name}_{bs}_{bs}_1_{arch}_{threads}_0_0_{prec}_x_x_0`` mangling.
    """

    name = "mathdx"
    log_tag = "chol-mathdx"  # legacy diagnostic tag of the original bridge

    def __init__(self):
        self.state: dict = {"done": False, "ok": False, "reason": "not probed"}

    def discover(self) -> bool:
        st = self.state
        if st["done"]:
            return st["ok"]
        st["done"] = True
        try:
            import warp as wp
            wp.init()
            core = wp._src.context.runtime.core
            if not core.wp_is_mathdx_enabled():
                st["reason"] = "warp-mathdx-disabled"
                return False
            import warp._src.build as wbuild
            from cuda.bindings import driver as cudrv  # noqa: F401
            from cuda.bindings import nvjitlink as njl  # noqa: F401
            from cuda.bindings import nvrtc as nvrtc  # noqa: F401
            dev = wp.get_cuda_device(0)
            arch = int(wbuild._get_mathdx_arch(dev.arch))
            # Context discipline (race root-fix): never switch context — the
            # engine uploads kernels and the bridge launches must live in the
            # same ctx's synchronization domain (two primary ctxs' legacy
            # streams do not sync; cross-ctx launch = read/write race, symptom
            # = info≠0 mass early-exit with zero output / sporadic OOB). Pure
            # warp sandbox (no current ctx) binds the warp ctx; the production
            # path (engine ctx already current) keeps the engine ctx.
            _err, _cur = cudrv.cuCtxGetCurrent()
            if isinstance(_cur, tuple):
                _cur = _cur[1]
            try:
                _cur_alive = _cur is not None and int(_cur) != 0
            except (TypeError, ValueError):
                _cur_alive = bool(_cur)
            if not _cur_alive:
                ctx = wp._src.context.runtime.get_device("cuda").context
                cudrv.cuCtxSetCurrent(ctx)
            st.update(ok=True, core=core, cudrv=cudrv, njl=njl, nvrtc=nvrtc,
                      arch=arch, reason=f"sm_{arch}")
        except Exception as e:  # warp missing / no CUDA / mathdx off — status quo
            st["reason"] = f"{type(e).__name__}: {e}"
            _log(self.log_tag, "discovery failed:", st["reason"])
            return False
        return True

    @staticmethod
    def entry_symbol(name, bs, arch, threads, prec) -> bytes:
        # warp symbol mangling (warp build.py:826; pinned per-arg)
        return f"{name}_{bs}_{bs}_1_{arch}_{threads}_0_0_{prec}_x_x_0".encode()

    def fingerprint(self) -> str:
        import warp as wp
        return f"warp={wp.__version__}"

    def products(self, spec, arch):
        """Solver products (potrf/potrs LTOIR + universal fatbin), disk-cached.

        Files: ``solver_{bs}_{prec}_potrf.lto`` / ``solver_{bs}_{prec}_potrs.lto``
        / ``solver_{bs}_{prec}.fatbin`` + ``.smeta`` (warp version fingerprint);
        missing → compile and write back.
        """
        bs = int(spec.lib_key)
        threads = int(spec.threads)
        prec = int(spec.prec)
        core = self.state["core"]
        base = Path(CACHE_DIR)
        base.mkdir(parents=True, exist_ok=True)
        fp_p_lto = base / f"solver_{bs}_{prec}_potrf.lto"
        fp_s_lto = base / f"solver_{bs}_{prec}_potrs.lto"
        fp_fat = base / f"solver_{bs}_{prec}.fatbin"
        fp_meta = base / f"solver_{bs}_{prec}.smeta"
        meta = f"warp={self._warp_version()} sm={arch} th={threads} prec={prec}\n"
        if fp_p_lto.is_file() and fp_s_lto.is_file() and fp_fat.is_file():
            try:
                if fp_meta.read_text() == meta:
                    return [
                        ("solver_potrf.lto", fp_p_lto.read_bytes(), "LTOIR"),
                        ("solver_potrs.lto", fp_s_lto.read_bytes(), "LTOIR"),
                        ("universal.fatbin", fp_fat.read_bytes(), "FATBIN"),
                    ]
            except Exception:
                pass
        tf = tempfile.mkdtemp(prefix="qd_mathdx_")
        for name, fn in (("potrf", 2), ("potrs", 3)):
            sym = self.entry_symbol(name, bs, arch, threads, prec)
            ok = core.wp_cuda_compile_solver(
                os.path.join(tf, f"{name}.fatbin.lto").encode(),
                os.path.join(tf, f"{name}.lto").encode(), sym, 0, None, None,
                arch, bs, bs, 1, fn, -1, -1, prec, 0, 0, 0, threads)
            if not ok:
                raise RuntimeError(f"wp_cuda_compile_solver {name} failed")
        p_lto = open(os.path.join(tf, "potrf.lto"), "rb").read()
        s_lto = open(os.path.join(tf, "potrs.lto"), "rb").read()
        fat = open(os.path.join(tf, "potrf.fatbin.lto"), "rb").read()
        fp_p_lto.write_bytes(p_lto)
        fp_s_lto.write_bytes(s_lto)
        fp_fat.write_bytes(fat)
        fp_meta.write_text(meta)
        return [
            ("solver_potrf.lto", p_lto, "LTOIR"),
            ("solver_potrs.lto", s_lto, "LTOIR"),
            ("universal.fatbin", fat, "FATBIN"),
        ]

    @staticmethod
    def _warp_version():
        import warp as wp
        return wp.__version__


_MATHDX = MathdxDeviceLib()
register_device_lib("mathdx", _MATHDX)


# ---------------------------------------------------------------------------
# Operator spec (app-declared) + session/failure bookkeeping
# ---------------------------------------------------------------------------

class OperatorSpec:
    """Declaration of one external-operator instance (app-owned, mechanism-read).

    Fields:
        name         op namespace (session/failure store; log fallback tag).
        key          hashable per-instance key (session dict key, app contract —
                     e.g. ``bs`` for forward chol, ``(nv, sn, su)`` for grad).
        entry        cubin ``__global__`` entry (also the NVRTC program name).
        source_fn    ``callable(arch) -> str`` consumer CUDA TU (physical spec).
        lib          registered device-lib name supplying the link inputs.
        lib_key      per-instance key passed through to the device lib.
        threads      block dim (must match the baked consumer + solver products).
        prec         precision id (solver-product ABI; 5=f32 / 6=f64).
        key_seed     cache-key seed *format*; ``arch`` is injected by the
                     mechanism, all other fields from ``key_fields``.
        key_fields   format fields for ``key_seed`` / ``cache_stem``.
        cache_stem   cubin filename stem format.
        meta_ext     fingerprint meta file suffix (``meta`` / ``gmeta``).
        describe     short descriptor for logs/failures (e.g. ``"bs=35"``).
        tag          launch-error tag.
        ptr_args     call-arg indices passed as device pointers (kernel order).
        int_args     scalar ints (kernel order): ``("arg", i)`` takes
                     ``int(call_args[i])``; ``("shape", i, axis)`` takes
                     ``int(call_args[i].shape[axis])``.
        grid_fn      ``callable(*call_args) -> gridDim.x``.
        log_tag      debug-log tag (default ``name``).
        extra_nvrtc  extra NVRTC options (bytes tuple), e.g. debug defines.
    """

    def __init__(self, *, name, key, entry, source_fn, lib, lib_key, threads,
                 prec, key_seed, key_fields, cache_stem, meta_ext, describe,
                 tag, ptr_args, int_args, grid_fn, log_tag=None,
                 extra_nvrtc=()):
        self.name = name
        self.key = key
        self.entry = entry
        self.source_fn = source_fn
        self.lib = lib
        self.lib_key = lib_key
        self.threads = threads
        self.prec = prec
        self.key_seed = key_seed
        self.key_fields = key_fields
        self.cache_stem = cache_stem
        self.meta_ext = meta_ext
        self.describe = describe
        self.tag = tag
        self.ptr_args = tuple(ptr_args)
        self.int_args = tuple(int_args)
        self.grid_fn = grid_fn
        self.log_tag = log_tag if log_tag is not None else name
        self.extra_nvrtc = tuple(extra_nvrtc)


_SESSIONS: dict = {}   # op name -> {key: launcher} (in-process loaded)
_FAILURES: dict = {}   # op name -> {key: reason} (no-retry after one failure)


def sessions(name) -> dict:
    return _SESSIONS.setdefault(name, {})


def failures(name) -> dict:
    return _FAILURES.setdefault(name, {})


def failure_reason(name, key):
    return _FAILURES.get(name, {}).get(key)


# ---------------------------------------------------------------------------
# Compile cache (byte-stable derivation; spec owns the key/stem formats)
# ---------------------------------------------------------------------------

def op_cache_paths(spec, arch):
    seed = spec.key_seed.format(arch=arch, **spec.key_fields)
    h = hashlib.sha256(seed.encode()).hexdigest()[:12]
    base = Path(CACHE_DIR)
    stem = spec.cache_stem.format(**spec.key_fields)
    return base / f"{stem}.cubin", base / f"{h}.{spec.meta_ext}"


def _meta_text(spec) -> str:
    lib = _DEVICE_LIBS[spec.lib]
    return f"{lib.fingerprint()} prec={spec.prec}\n"


def _meta_ok(meta_path: Path, spec) -> bool:
    try:
        return meta_path.read_text().strip() == _meta_text(spec).strip()
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Compile pipeline: NVRTC -dlto consumer LTOIR → nvJitLink LTO → cubin
# (same family as the engine's own NVRTC/JIT; external device inputs)
# ---------------------------------------------------------------------------

def _nvrtc_ltoir(nvrtc, src, name, arch, extra_opts=()):
    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), name.encode(), 0, [], [])
    if isinstance(err, tuple):
        err = err[0]
    assert err == 0
    opts = [b"-dlto", f"-arch=compute_{arch}".encode()]
    opts.extend(extra_opts)
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if isinstance(r, tuple):
        r = r[0]
    if r != 0:
        ls = nvrtc.nvrtcGetProgramLogSize(prog)
        if isinstance(ls, tuple):
            ls = ls[1]
        lb = bytearray(ls + 1)
        nvrtc.nvrtcGetProgramLog(prog, lb)
        raise RuntimeError(
            f"nvrtc {name}: {bytes(lb).decode(errors='replace')[:400]}")
    r, sz = nvrtc.nvrtcGetLTOIRSize(prog)
    if isinstance(r, tuple):
        r, sz = r[0], sz[0]
    buf = bytearray(sz)
    nvrtc.nvrtcGetLTOIR(prog, buf)
    return bytes(buf)


def _link(njl, inputs, arch):
    # inputs: [(name, data, kind)] with kind in {"LTOIR", "FATBIN"}
    typed = [(name, data, getattr(njl.InputType, kind))
             for (name, data, kind) in inputs]
    lopts = [b"-dlto", f"-arch=sm_{arch}".encode()]
    hs = njl.create(len(lopts), tuple(lopts))
    for name, d, ty in typed:
        r = njl.add_data(hs, ty, d, len(d), name)
        if isinstance(r, tuple):
            r = r[0]
        assert r is None or r == 0, f"add_data {name} err={r}"
    r = njl.complete(hs)
    if isinstance(r, tuple):
        r = r[0]
    if r is not None and r != 0:
        _es = njl.get_error_log_size(hs)
        if isinstance(_es, tuple):
            _es = _es[1]
        _eb = bytearray(_es + 1)
        njl.get_error_log(hs, _eb)
        raise RuntimeError(
            f"nvJitLink complete err={r}: "
            f"{bytes(_eb).decode(errors='replace')[:400]}")
    gn = njl.get_linked_cubin_size(hs)
    if isinstance(gn, tuple):
        gn = gn[1]
    buf = bytearray(gn)
    njl.get_linked_cubin(hs, buf)
    njl.destroy(hs)
    return bytes(buf)


# ---------------------------------------------------------------------------
# Build + availability
# ---------------------------------------------------------------------------

def op_available(spec) -> bool:
    """Cheap, side-effect-free readiness: in-process session or disk cache."""
    ses = sessions(spec.name)
    fai = failures(spec.name)
    if spec.key in ses or spec.key in fai:
        return spec.key in ses
    lib = _DEVICE_LIBS[spec.lib]
    if not lib.discover():
        return False
    cubin_path, meta_path = op_cache_paths(spec, lib.state["arch"])
    return cubin_path.is_file() and _meta_ok(meta_path, spec)


def op_build(spec):
    """Full pipeline (cache → NVRTC → link → load); launcher or ``None``.

    Failures are recorded (single failure = no retry, protects against
    per-step retry tax); the launcher is inserted into the session store on
    success.
    """
    ses = sessions(spec.name)
    fai = failures(spec.name)
    try:
        lib = _DEVICE_LIBS[spec.lib]
        if not lib.discover():
            raise RuntimeError(
                f"{spec.lib} discovery failed: {lib.state['reason']}")
        st = lib.state
        cudrv, njl, nvrtc = st["cudrv"], st["njl"], st["nvrtc"]
        arch = st["arch"]
        cubin_path, meta_path = op_cache_paths(spec, arch)
        cubin_path.parent.mkdir(parents=True, exist_ok=True)
        if cubin_path.is_file() and _meta_ok(meta_path, spec):
            cubin = cubin_path.read_bytes()
            _log(spec.log_tag, f"cache hit {spec.describe} ({len(cubin)}B)")
        else:
            inputs = lib.products(spec, arch)
            src = spec.source_fn(arch)
            consumer_lto = _nvrtc_ltoir(nvrtc, src, spec.entry, arch,
                                        spec.extra_nvrtc)
            inputs = [("consumer.ltoir", consumer_lto, "LTOIR")] + list(inputs)
            cubin = _link(njl, inputs, arch)
            cubin_path.write_bytes(cubin)
            meta_path.write_text(_meta_text(spec))
            _log(spec.log_tag,
                 f"built {spec.describe} threads={spec.threads} "
                 f"cubin={len(cubin)}B")
        err, mod = cudrv.cuModuleLoadData(cubin)
        if isinstance(err, tuple):
            err = err[0]
        if err != 0:
            raise RuntimeError(f"cuModuleLoadData err={err}")
        err, fn = cudrv.cuModuleGetFunction(mod, spec.entry.encode())
        if not int(fn):
            raise RuntimeError("cuModuleGetFunction failed")
        launcher = ExtLauncher(spec, fn, spec.threads, cudrv)
        ses[spec.key] = launcher
        return launcher
    except Exception as e:
        fai[spec.key] = f"{type(e).__name__}: {e}"
        _log(spec.log_tag, f"build FAILED {spec.describe}: {fai[spec.key]}")
        return None


# ---------------------------------------------------------------------------
# Launch binding (engine current stream; recorder interception)
# ---------------------------------------------------------------------------

def _check_launch(r, tag):
    """Launch-result check for cuLaunchKernel (cuda-python errors arrive as
    tuples without raising — silent failure is forbidden)."""
    rc = r[0] if isinstance(r, tuple) else r
    try:
        bad = int(rc) != 0
    except (TypeError, ValueError):
        bad = "SUCCESS" not in str(rc)
    if bad:
        raise RuntimeError(f"mathdx {tag} cuLaunchKernel failed: {rc}")


class ExtLauncher:
    """Launch callable driven by the spec's declared ABI layout.

    Per call: recorder interception → device-pointer extraction (engine
    ``Program`` binding face) → scalar/shape packing (kernel param order) →
    ``cuLaunchKernel`` on the engine current stream (capture-active = capture
    stream, so graph capture collects the node).
    """

    def __init__(self, spec, fn, threads, cudrv):
        self._spec = spec
        self._fn = fn
        self._threads = threads
        self._cudrv = cudrv

    def __call__(self, *call_args):
        rec = _RECORDER
        if rec is not None and rec(self, call_args):
            return
        prog = engine_prog()
        cudrv = self._cudrv
        spec = self._spec

        def dev_ptr(arr):
            # Python wrapper (ScalarNdarray) → C++ NdarrayCxx (binding face,
            # fill_*/copy_* use the same route)
            raw = getattr(arr, "arr", arr)
            return prog.get_ndarray_data_ptr_as_int(raw)

        ptrs = [ctypes.c_void_p(dev_ptr(call_args[i]))
                for i in spec.ptr_args]
        ints = []
        for ia in spec.int_args:
            if ia[0] == "arg":
                ints.append(ctypes.c_int(int(call_args[ia[1]])))
            else:
                _, i, axis = ia
                ints.append(ctypes.c_int(int(call_args[i].shape[axis])))
        packed = ptrs + ints
        args = (ctypes.c_void_p * len(packed))(
            *[ctypes.addressof(x) for x in packed])
        stream = prog.get_current_cuda_stream()
        grid = int(spec.grid_fn(*call_args))
        r = cudrv.cuLaunchKernel(self._fn, grid, 1, 1, self._threads, 1, 1, 0,
                                 stream, args, 0)
        _check_launch(r, spec.tag)


def engine_prog():
    from quadrants.lang import impl
    return impl.get_runtime().prog
