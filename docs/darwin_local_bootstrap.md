# darwin_local_bootstrap — macOS 开发机(arm64)本机构建环境复原规范

> 适用:macOS 26.x arm64 开发机,构建目标 cpu + metal(QD_WITH_CUDA 由 CMake 强制
> OFF,CUDA 后端在 OS X 不可用)。与 `cloud_dsw_bootstrap.md`(Linux 云 DSW)互补;
> 工具链缓存复用同一 `~/.cache/qd-build-cache`(qd_build 的 `get_cache_home()`)。
> 2026-12-25 该流程实测全绿:wheel `0.1.dev100+g2f490dee8` 构建 EXIT 0 + 导入冒烟
> + test_return/test_matrix_return 双 arch 55 passed 0 failed。

## 1. 标准构建流程

```bash
uv venv .venv --python 3.12
# 注意: uv 不读 pip.conf,必须显式给 tuna 镜像(直连 pypi.org 会超时)
VIRTUAL_ENV=$PWD/.venv uv pip install pip --group dev --group test \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple
export PATH="$PWD/.venv/bin:$PATH" VIRTUAL_ENV="$PWD/.venv"
python build.py          # wheel 产物在 dist/
```

- venv 内自带 `cmake<4`(系统 cmake 4.x 会被构建拒收,以 venv 内 3.31 为准)。
- HEAD 或 CMAKE_ARGS 变化时 A29 stamp 机制会清空 `build/cp*` 全量重建;切换谱系
  后第一次构建必然全量,之后 sccache 热增量。

## 2. 机器侧坑与修复(本机特有,不在仓内)

### 2.1 SPIRV 文法 JSON 补齐(每次 clone/谱系切换后)

vendored `external/SPIRV-Headers` 只含头文件,不含文法 JSON;SPIRV-Tools 生成
core_tables 需要 17 个文法文件,缺失时 ninja 报
`spirv.core.grammar.json ... missing and no known rule to make it`。

来源:SPIRV-Headers **main** 版(同源对齐原则见 cloud 文档 §2)。下载通道:

| 通道 | 实测 |
|---|---|
| `https://ghproxy.net/https://raw.githubusercontent.com/KhronosGroup/SPIRV-Headers/main/include/spirv/unified1/<f>` | 可用,但**会截断大文件**:core.grammar 在 130991B 处截断(实测),小 extinst 文件正常 |
| `https://cdn.jsdelivr.net/gh/KhronosGroup/SPIRV-Headers@main/include/spirv/unified1/<f>` | 完整,core.grammar 635256B / 899 条 instructions |

流程:先 ghproxy 批量拉,`python3 -m json.tool` 逐个校验,任何截断/大文件改走
jsdelivr;最终 17/17 通过 json 校验:

```bash
DST=external/SPIRV-Headers/include/spirv/unified1
FILES="spirv.core.grammar.json \
extinst.arm.experimental-ml-operations.grammar.json \
extinst.arm.motion-engine.100.grammar.json \
extinst.debuginfo.grammar.json \
extinst.glsl.std.450.grammar.json \
extinst.nonsemantic.clspvreflection.grammar.json \
extinst.nonsemantic.debugprintf.grammar.json \
extinst.nonsemantic.graph.debuginfo.grammar.json \
extinst.nonsemantic.shader.debuginfo.grammar.json \
extinst.nonsemantic.vkspreflection.grammar.json \
extinst.opencl.debuginfo.100.grammar.json \
extinst.opencl.std.100.grammar.json \
extinst.spv-amd-gcn-shader.grammar.json \
extinst.spv-amd-shader-ballot.grammar.json \
extinst.spv-amd-shader-explicit-vertex-parameter.grammar.json \
extinst.spv-amd-shader-trinary-minmax.grammar.json \
extinst.tosa.001000.1.grammar.json"
for f in $FILES; do
  curl -sL --retry 2 -o "$DST/$f" \
    "https://cdn.jsdelivr.net/gh/KhronosGroup/SPIRV-Headers@main/include/spirv/unified1/$f"
  python3 -m json.tool "$DST/$f" > /dev/null || echo "BAD: $f"
done
```

这些 JSON 被 .gitignore 覆盖,不进 git 状态(与云端 restore 流程的运行时补齐
策略一致,不 vendoring)。Vulkan SDK 缓存里的 `unified1` 文法**不可替代**:
缺 ARM/TOSA/graph-debuginfo 等新 extinst 文件,且版本落后于 vendored SPIRV-Tools 快照。

### 2.2 Homebrew llvm@22 残缺修复(一次性质,重装 brew llvm 后需重做)

症状:`generate_llvm_runtime_arm64` 步骤退出码 127,
`/bin/sh: /opt/homebrew/opt/llvm@22/bin/clang: No such file or directory`。
根因:brew keg `/opt/homebrew/Cellar/llvm/22.1.8` 不完整——无 `bin/`,
`Toolchains/*/usr/bin` 为断链,`brew list llvm@22` 为空(疑历史清理误伤);
qd_build `compiler.py` 在 macOS 上硬编码该路径作 `CLANG_EXECUTABLE`
(runtime `-emit-llvm` 位码编译器),不接受环境变量覆盖。

修复:keg 内补 `bin/`,链接到 qd-build-cache 里 taichi-llvm 22.1.0 自带的
clang 22.1.0(与 bundled LLVM 22.1.0 严格同版本,优于 Apple clang):

```bash
mkdir -p /opt/homebrew/Cellar/llvm/22.1.8/bin
ln -sf ~/.cache/qd-build-cache/llvm-22.1.0-*/bin/clang  /opt/homebrew/Cellar/llvm/22.1.8/bin/clang
ln -sf ~/.cache/qd-build-cache/llvm-22.1.0-*/bin/clang++ /opt/homebrew/Cellar/llvm/22.1.8/bin/clang++
/opt/homebrew/opt/llvm@22/bin/clang --version   # 应报 clang 22.1.0
```

回退:删掉该 `bin/` 目录即可。注意 `brew (re)install llvm` 会整体替换 keg,
届时若新 keg 自带 `bin/clang` 则无需本修复。

## 3. 平台已知项(仓内已修,列此备查)

- AppleClang 21(Xcode 26.6)新 `-Warray-bounds` 命中 nanobind `nb_func.h`
  `arg_data[-1]` 容量探针惯用法,`-Werror` 挡死绑定层——已在
  `cmake/QuadrantsCore.cmake` 仅 APPLE 对 quadrants_python 关闭(a6b425d57)。
- macOS 无 CUDA 构建的守卫补齐共两笔:a6b425d57(三处,合并 main 前)与
  3d491cb9a(capture-if 两处 + 两 static 辅助 `[[maybe_unused]]`,合并 main 后)。
  **新 CUDA 相关代码须沿用 `#ifdef QD_WITH_CUDA` 守卫惯例**,否则 mac 构建再次断链
  ——12-14 线的新代码只在 Linux+CUDA 云端编译过,这是本仓最高频的 mac 断链模式。
- metal AD 反放游走错值双闸(31e54de40,详见 §5):`MetalStream::submit` 的
  MTLSharedEvent 跨 cmdbuf 顺序化链 + `Tape.grad` 入口 metal 门控设备排干。
- qdcache 默认目录按 `QD_COMMIT_HASH` 命名空间化(31e54de40):跨 wheel 构建缓存
  结构性隔离;**旧共享目录 `~/.cache/quadrants/qdcache` 成为孤儿**(留盘不删,
  可手动清),每次新 wheel 首跑为冷缓存(本仓门禁批次冷缓存仅 +数秒,可忽略)。

## 4. 门禁(最小回归)

```bash
.venv/bin/python -m pip install --no-deps dist/quadrants-*.whl
# 最小集(锚点 2026-12-25: 双 arch 55 passed)
.venv/bin/python -m pytest tests/python/test_return.py tests/python/test_matrix_return.py -q
# 标准集(锚点 2026-12-27: 双 arch 94 passed / ~8.7s;修复前该批次 ~14% 游走失败)
.venv/bin/python -m pytest tests/python/test_return.py tests/python/test_matrix_return.py \
  tests/python/test_capture_if.py tests/python/test_custom_vjp.py \
  tests/python/test_graph_contract.py tests/python/test_tape_residual.py -q
```

每次从 gitee pull / 新 wheel 后应跑标准集;metal AD 通道的回归(游走全零)就
是由它接住的。

可选机械拦截(push 钩子,自行决定是否启用):写入 `.git/hooks/pre-push`
并 `chmod +x`,push 前自动跑标准集,失败即阻断——把"本机门禁"从纪律变成机制:

```bash
#!/bin/zsh
cd /Users/mini0/Code/quadrants || exit 1
PY=.venv/bin/python; T=tests/python
$PY -m pytest $T/test_return.py $T/test_matrix_return.py $T/test_capture_if.py \
  $T/test_custom_vjp.py $T/test_graph_contract.py $T/test_tape_residual.py \
  -q --no-header >/tmp/qd_pushgate.log 2>&1 || {
  echo "本机门禁未过(见 /tmp/qd_pushgate.log), push 已阻断"; exit 1; }
echo "本机门禁通过"
```

## 5. metal AD 顺序化双闸(31e54de40)与回放放大器

根因两层,均已实证:

1. **跨 cmdbuf 重叠**(主因,已根除):Metal 单队列 FIFO 仅保证提交序、允许
   前后棒重叠执行,而引擎假设 "completion is in submission order"——跨棒
   RAW 依赖裸奔。修复 = `MetalStream::submit` 内 MTLSharedEvent 链(每棒
   wait 上一棒完成值 / 末尾 signal 下一值)。CUDA 零触;CUDA 侧不受影响的原因
   是 CUDA 流内串行是驱动硬语义,同一引擎假设在 CUDA 上被驱动合同兜底。
2. **事件链之上的残余通道**(已兜底,通道未钉死):独立放大器仍有 ~2-3%
   `x.grad` 全零;逐 launch flush(`QD_GPU_TIME=2`)、关 `QD_LAUNCH_REPLAY_FAST`
   均不消除,唯有 tape 内一次设备排干消除 → `Tape.grad` 入口 metal 门控
   `wait_idle`(每个 Tape.grad 一次排干,反放本身开销量级远大于此)。

旋钮:
- `QD_METAL_ORDERING_EVENT=0`:回退裸重叠时序(仅 bisect 用;开启后放大器
  复现 ~2%,且 grad 同步仍兜底门禁全绿)。
- 两个闸独立充分:回退旋钮下放大器仍 0/300(②兜底),双开 0/400。

回放放大器(scale-chain Tape 循环,保存于文档以防 /tmp 丢失;放在可 import
`quadrants` 的环境、以真实文件运行——kernel 源码 introspection 不支持 stdin):

```python
# /tmp/qd_amp.py — python qd_amp.py 300
import sys, numpy as np, quadrants as qd
for it in range(int(sys.argv[1]) if len(sys.argv) > 1 else 300):
    qd.init(arch=qd.metal)
    N = 16
    x = qd.field(dtype=qd.f32, shape=N, needs_grad=True)
    y = qd.field(dtype=qd.f32, shape=(), needs_grad=True)
    residual = qd.field(dtype=qd.f32, shape=N, needs_grad=True)
    @qd.kernel
    def scale(a: qd.f32):
        for i in residual: residual[i] = x[i] * a
        for i in residual: y[()] += residual[i] * residual[i]
    a = 2.0
    for i in range(N): x[i] = i + 0.5
    with qd.ad.Tape(loss=y):
        y[()] = 0
        scale(a)
    got, expect = x.grad.to_numpy(), 2.0 * a * a * (np.arange(N) + 0.5)
    if not np.allclose(got, expect, rtol=1e-5):
        print(f"iter {it}: FAIL got[:4]={got[:4]}", flush=True)
    qd.reset()
print("done")
```

## 6. 挂账 TODO

- [ ] **钉死第二层通道**(§5.2,天级战役,勿轻启):失败率 ~2-3%/轮,需按
  §五十二 方法论上 `QD_ALLOC_LOG`(`rhi/alloc_log_hook.h`,事件流 H/N/G/R/S/F)
  在放大器失败现场做分配对账;候选通道:args 物理指针旁路 Metal hazard
  tracking(同棒/宿主通道),及宿主侧共享参数槽改写 vs 在飞读取。判别实验
  已排除:逐 launch flush、QD_LAUNCH_REPLAY_FAST=0、offline cache、A91① pin
  注册表(失败用例零 pin)、capture_if 前缀(metal 全 skip)、metallib 缓存键
  (内容寻址)、多流(metal 单流单队列)。
- [ ] 云端 CUDA 例行复跑一轮门禁,确认双闸对 CUDA 零影响(理论零触:②门控
  `arch==metal`,①仅 MetalStream 构造路径)。
- [ ] **metal 死 kernel watchdog**(整机风险):一个死循环 kernel 会饿死
  WindowServer,约 2 分钟整机自动重启(warp-metal 线在 mjwarp 套件上真实撞
  过)。机械层先行:门禁脚本加进程级 `timeout` 包裹;引擎侧设备 loop-limit
  随 metal builder P3 立项(细节: `docs/metal_borrow_from_warp_metal.md` §E)。
- [ ] **metal builder P3 提级预案**:重编码式 capture(command list 记录 →
  重放重编码 + 单次 commit),ICB 档退役(warp-metal 实测否决依据与数字:
  `docs/metal_borrow_from_warp_metal.md` §A;编译器缺陷 probe 集作 §6 第一项
  战役的对照工具,见同文档 §D)。

## 7. 多会话并行注意事项(本机特有)

- 本检出曾出现**两个 agent 会话并行提交同一分支**(reflog 可见,台账有
  "concurrent-writer qdcache corruption incident" 记录):开工会话前先
  `git log --oneline -1` + `git reflog -3` 确认基线未动,提交前复查。
- qdcache 已按构建隔离,**跨 wheel 并发**互串已结构性消除;但**同 wheel 的
  并发批跑**仍受 AGENTS.md 机器安全规则第 3 条约束(串行或 `QD_OFFLINE_CACHE=0`),
  且 gate/电池前清缓存仍是 `cpu_head_state` spec 记录在案的惯例(cache key
  未含二进制内容这一缺陷本身仍在)。
- 门禁失败先看是不是**游走错值**(同一批次重跑失败用例漂移):历史上三条
  独立来源——qdcache 跨构建互串(已修)、metal AD 顺序化(已修)、以及
  未来同类;游走性失败一律先跑隔离单用例对照再定位。

