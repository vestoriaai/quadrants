"""H1③ 管线预热工具:把 qd 导出的键控 .msl 用离线 metal CLI 编译成 .metallib。

用法: python prime_pipelines.py [--cache-dir ~/.cache/quadrants/metal/<dev>] [--timeout 120]
流程: 扫描 *.msl → 对缺失 *.metallib 的逐个 `metal -c` 编译(子进程,超时 kill 重试,
最多 3 次)→ 成功后写 <key>.metallib → 下一次 qd 进程 get_mtl_library 直接
newLibraryWithData 加载,完全不触碰 Apple XPC 编译守护进程(TODO.md H1)。
重试 3 次仍失败的 key 留待下次(超时不再无限阻塞主进程)。
"""
import argparse, pathlib, shutil, subprocess, glob

def find_metal_cli():
    cand = shutil.which("metal")
    if cand: return cand
    for pat in ("/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain*/Metal.xctoolchain/usr/bin/metal",
                "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/metal"):
        hits = sorted(glob.glob(pat), reverse=True)
        if hits: return hits[0]
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()
    cli = find_metal_cli()
    assert cli, "metal CLI 不存在(Xcode 或 Metal Toolchain 未装)"
    if args.cache_dir is None:
        dirs = glob.glob(str(pathlib.Path.home() / ".cache/quadrants/metal/*"))
        assert len(dirs) == 1, f"无法唯一确定设备缓存目录: {dirs}"
        args.cache_dir = dirs[0]
    cache = pathlib.Path(args.cache_dir)
    msls = sorted(cache.glob("*.msl"))
    todo = [p for p in msls if not p.with_suffix(".metallib").exists()]
    print(f"PRIME {cache}: {len(msls)} msl, {len(todo)} 待编译 (cli={cli})", flush=True)
    ok = 0
    import tempfile, os
    for i, msl in enumerate(todo):
        out = msl.with_suffix(".metallib")
        for attempt in range(1, args.retries + 1):
            try:
                # qd 导出的 .msl 首行 = "<lv>|<fm>" 标记(语言版本|数学模式),
                # 据此选 CLI 旗标: fm0=-fno-fast-math(严格), fm1=默认 fast;
                # lv30 需 -std=macos-metal3.0(atomic_float 等需 MSL3)。
                # CLI 需 .metal 扩展名;两步编译 .metal→.air→.metallib
                with tempfile.TemporaryDirectory() as td:
                    src = pathlib.Path(td) / "k.metal"
                    air = pathlib.Path(td) / "k.air"
                    header, _, body = msl.read_text().partition("\n")
                    fm = "fm1" in header.split("|")[-1] if "|" in header else True
                    lv30 = "lv30" in header
                    src.write_text(body)
                    flags = ([] if fm else ["-fno-fast-math"]) + (["-std=metal3.0"] if "lv30" in header else [])
                    subprocess.run([cli] + flags + ["-c", str(src), "-o", str(air)],
                                   timeout=args.timeout, check=True,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    subprocess.run([cli] + flags + [str(air), "-o", str(out)],
                                   timeout=args.timeout, check=True,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                ok += 1
                break
            except subprocess.TimeoutExpired:
                print(f"PRIME 超时({args.timeout}s) {msl.stem} 第 {attempt} 次", flush=True)
            except subprocess.CalledProcessError as e:
                if e.returncode is not None and attempt == 1:
                    chk = subprocess.run([cli, "-c", str(msl)], capture_output=True, text=True, timeout=30)
                    if "missing Metal Toolchain" in (chk.stderr or ""):
                        print("PRIME 检测到 Metal Toolchain 组件缺失,执行: xcodebuild -downloadComponent MetalToolchain(一次性下载)", flush=True)
                print(f"PRIME 编译失败 {msl.stem} 第 {attempt} 次(真错误,不重试)", flush=True)
                break
        if (i + 1) % 25 == 0 or i == len(todo) - 1:
            print(f"PRIME 进度 {i+1}/{len(todo)} ok={ok}", flush=True)
    print(f"PRIME 完成 ok={ok} fail={len(todo)-ok} / {len(todo)}", flush=True)

if __name__ == "__main__":
    main()
