import os

from quadrants.lang import impl

from .hash_utils import hash_iterable_strings

EXCLUDE_PREFIXES = ["_", "offline_cache", "print_", "verbose_"]

# Codegen-relevant QD_* env vars, mirroring `get_codegen_env_fingerprint` in
# quadrants/analysis/offline_cache_util.cpp (kept in sync manually). They gate
# IR passes that change the compiled kernel without touching the config, so
# they must reach the fast-cache L1 key (and through it the L2 key): otherwise
# a cache dir shared across A/B env arms reuses binaries compiled under a
# different env combination - the documented "env not in cache key"
# false-positive class. Runtime-only knobs (diagnostics, dispatch footprint)
# stay out so they don't defeat the cache.
#
# Read per call on BOTH ends (the C++ mirror reads getenv per key computation,
# not from a process-static snapshot): the gating sites in the transforms also
# read these envs per compile, so a cached snapshot diverges from actual
# codegen behavior whenever an env flips mid-process and can key a binary with
# the wrong fingerprint.
CODEGEN_ENV_VARS = (
    "QD_SCALARIZE_VEC_EXEMPT",
    "QD_VECTOR_ADSTACK",
    "QD_ADJOINT_SSA",
    "QD_VEC_EXEMPT_MAXW",
    "QD_VEC_EXEMPT_CMP",
    "QD_VEC_EXEMPT_KEEP_STORE",
    "QD_ELIM_MULTIPUSH_DEADPUSH",
    # perf/vec-selective (P2a): re-interprets the family above per kernel
    # class, so it changes compiled binaries for an identical config.
    "QD_VEC_SELECTIVE",
    # perf/adstack-meta-lift: lifts per-alloca AdStackMetadata loads to the
    # task entry block in SPIR-V codegen (compiled-binary change).
    "QD_ADSTACK_META_LIFT",
    # perf/seg-grid-const: scalar-int-arg range ends skip the global-tmp
    # device roundtrip (prep serial task + volatile read-back).
    "QD_SEG_GRID_CONST",
    # const-LHS logical fold split off after the flaky CPU-side OOB store
    # incident; controls the fold independently of the demote.
    "QD_LOGIC_FOLD",
    # §一百二十二 adfix: saturating adstack push bound check on the release
    # inline push (LLVM) and the SPIR-V push/pop (compiled-binary change on
    # both backends; =0 restores the unguarded sequence).
    "QD_ADSTACK_GUARD",
    # P2b LSE-2/LSE-3 (§一百二十八): IR-layer adstack transforms at the tail of
    # offload_to_executable (push->load-top SSA relay; per-lane stack quad
    # fusion into Tensor[4] slots). Both change the compiled kernel.
    "QD_ADSTACK_LSE2",
    "QD_ADSTACK_LSE3",
    # M1 tensor-native form gate (素材-tensor-native-迁移评估 §4.1): per-kernel
    # reverse-compile form channel (stackless make_adjoint + residual plan +
    # scalarize exempt arm). Mirrors get_codegen_env_fingerprint in
    # quadrants/analysis/offline_cache_util.cpp (kept in sync manually).
    "QD_TN_NATIVE",
    # [row-map] (§一百六十二⑤①) int atomic claim-counter reset in make_adjoint;
    # =0 rollback arm compiles a different reverse kernel. Mirror of the C++
    # side (kept in sync manually).
    "QD_ROWMAP",
)

# Exact key names that do not feed codegen. Matched by full name rather than by prefix, so that config fields added
# later under the same prefix (say a new cuda_* compiler option) are not silently dropped from the cache key.
EXCLUDE_KEYS = {
    # Destination directory for IR dumps only. Whether anything is dumped is gated on the QD_DUMP_IR env var, which is
    # not part of the cache key either, so the path cannot influence the generated kernel.
    "debug_dump_path",
    # Applied once at runtime via context_set_limit(CU_LIMIT_STACK_SIZE) in llvm_runtime_executor, never read by
    # codegen.
    "cuda_stack_limit",
    # Borrowed MTLCommandQueue* handle, read live from the config by metal_program (device creation) and by
    # GfxRuntime::submit_current_cmdlist_if_timeout (flush policy), so it is never baked into a compiled kernel. It is
    # also a process-local address, so hashing it produced a fresh key on every restart and defeated the cache entirely
    # for shared-queue Metal users.
    "external_metal_command_queue",
}


def hash_compile_config() -> str:
    """
    Calculates a hash string for the current compiler config.

    If any compilation-relevant value in the compiler config changes, the hash string changes too. Keys that only
    affect debug output or runtime device limits are excluded, via EXCLUDE_PREFIXES and EXCLUDE_KEYS, so that they do
    not cause spurious cache misses. The C++ offline cache key does not include them either, see
    get_offline_cache_key_of_compile_config in quadrants/analysis/offline_cache_util.cpp.
    """
    config = impl.get_runtime().prog.config()
    config_l = []
    for k in dir(config):
        if k in EXCLUDE_KEYS:
            continue
        skip = False
        for prefix in EXCLUDE_PREFIXES:
            if k.startswith(prefix) or k in [""]:
                skip = True
        if skip:
            continue
        v = getattr(config, k)
        config_l.append(f"{k}={v}")
    # Codegen env fingerprint (see CODEGEN_ENV_VARS above): env-gated IR passes
    # change the compiled kernel for an identical config, so they belong in the
    # key just like the config fields themselves.
    for name in CODEGEN_ENV_VARS:
        config_l.append(f"env:{name}={os.environ.get(name, '<unset>')}")
    config_hash = hash_iterable_strings(config_l, separator="\n")
    return config_hash


def hash_device_caps() -> str:
    """Stable fingerprint of the current device's capabilities.

    The compiler config alone does not identify the target device, but SPIR-V (Vulkan / Metal) and other backends
    branch codegen on device capabilities (int64 / atomics / subgroup families, wave size, ...). The native offline
    cache already folds these into its key via get_offline_cache_key_of_device_caps; mixing the same fingerprint into
    the fast-cache checksum keeps a fast-cache entry written on one device from being reused on another with different
    caps (e.g. a cache dir shared across machines).
    """
    return impl.get_runtime().prog.get_device_caps().hashed_key()
