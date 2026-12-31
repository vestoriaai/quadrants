# cloud_dsw_bootstrap — quadrants 云 DSW 实例构建规范（CPU 机型）

> 适用：ModelScope DSW 容器实例（ubuntu22.04 底座，gcc 11.4，8 核，CPU 机型，
> 生命周期 ≈4h）。权威复现脚本：`/mnt/workspace/qd-cloud-cache/restore_cloud_env.sh`。
> 2026-12-25 该组合实测全绿：wheel 构建 EXIT 0 + 22 门（18 PASS / 4 SKIP host-face /
> 0 FAIL）+ test_return 全过。

## 1. 分区铁律

| 路径 | 持久性 | 速度 | 必须放什么 |
|---|---|---|---|
| `/mnt/workspace`（NAS） | ✅ | 吞吐可以，**小文件 IO 慢** | repo、wheel 产物、工具链缓存备份、脚本 |
| `/tmp`、`/root`（本地盘） | ❌ 随实例重置 | 快 | **venv、编译树**、临时解包 |

要求：
- venv 一律放 `/tmp/qd-venvs`，编译树放 `/tmp/qd-build-tree`，repo 根下只用
  **符号链接**（`.venv-build` / `.venv-verify` / `build`）。NAS 上建 venv 会
  因小文件 IO 拖死 pip/conda（实测 D 状态卡死）。
- 产物级缓存（LLVM 工具链等）放 `~/.cache` 并同步备份到
  `/mnt/workspace/qd-cloud-cache/qd-build-cache`；实例重置后从备份回填。
- 任何要过夜的东西（wheel、文档、脚本）进 NAS。

## 2. 源与版本（权威组合，全部 tuna 可达）

| 依赖 | 权威版本 | 来源 |
|---|---|---|
| Python | Miniconda `py312_26.10.0-0`（python 3.12.16） | tuna `/anaconda/miniconda/` |
| LLVM | conda-forge `llvmdev-22.1.0-h3b15d91_0` + `libllvm22-22.1.0-hf7376ad_0` + `llvm-tools-22.1.0-hb700be7_0` | tuna `/anaconda/cloud/conda-forge/linux-64/` |
| glslang | `glslang-16.7.0-h980caa0_1`（同前缀放 `spirv-tools-2026.5-h7148c6a_0`） | 同上 |
| lld 22（`ld.lld`，amdgpu headless 链接步，COV6 对象需同代 lld） | `lld-22` / `liblld-22` / `libllvm22` deb 三件套（2026-12-30 起固化：NAS 缓存 `qd-build-cache/lld-22-local/` 前缀 + `qd-build-cache/deps/lld-22-debs/` 原始 deb） | apt.llvm.org jammy pool（直连可达；tuna conda-forge 无 lld 包） |
| SPIRV 文法/枚举头 | **SPIRV-Headers 钉死版** `ce4f29cd`（2026-12-30 锁死，与 vendored SPIRV-Tools 快照对齐验证：4 个 main 文法文件与全绿基线逐字节 diff 相等；bootstrap 脚本 `SPIRV_HEADERS_REF` 常量单源） | github raw（ghproxy.net，commit 不可变引用非 `main`） |
| 系统 | zsh（门禁 runner）、clang-14（CLANG_EXECUTABLE / runtime 位码编译器）、gdb、zstd | apt（`/etc/apt/sources.list` → `https://mirrors.huaweicloud.com/ubuntu/`） |
| pip | `--group dev --group test`（pip ≥25.1） | tuna pypi |
| torch（门禁借用） | pypi `torch`（cuda-bundled，`--no-deps` 后补依赖）或任一可用 CPU wheel | tuna pypi |

版本对齐原则：
- SPIRV 一族（文法 json / 枚举头 / SPIRV-Tools 期望）**必须同源对齐**——统一取
  SPIRV-Headers 钉死版 `ce4f29cd`（2026-12-30 锁死，见 §2 源表；升级 vendored
  快照时 `git ls-remote` 重钉）；conda `spirv-headers-1.4.350.1` 的
  core.grammar 与 spir-v.xml 落后于 vendored SPIRV-Tools 快照，不可用。
- LLVM 二进制族（llvmdev/libllvm22/llvm-tools）必须同一 conda build 组合。
- apt clang 只承担 `CLANG_EXECUTABLE`（runtime `-emit-llvm` 位码，实测可用）与
  主编译器；不要混 conda clang（其资源目录绑定 conda sysroot）。

## 3. 一键复原（标准作业）

```bash
bash /mnt/workspace/qd-cloud-cache/restore_cloud_env.sh            # 全流程含测试
bash /mnt/workspace/qd-cloud-cache/restore_cloud_env.sh --no-test  # 只复原到冒烟
bash /mnt/workspace/qd-cloud-cache/restore_cloud_env.sh --no-test --amd=on  # 加 AMDGPU 后端(amd 线)
```

脚本按序执行：pip/apt 源与系统包 → 本地盘 venv+符号链接 → build 依赖组 →
LLVM 缓存回填（NAS 快路径；无备份则 tuna 全量慢路径）→ 共享库改造与文法/头/
libdevice 补齐（`bootstrap_cloud_deps.py --patch-only`，幂等）→ **4b amdgpu
补充件**（lld-22-local 验证 / `external/amdgpu_libdevice_rocm70` 从
`amdgpu.tar.bz2` 幂等解包）→ 验证 venv 装 wheel（**只认当前 HEAD tip 的
wheel，旧 tip 清除重建**；torch 全量装，wheel 带自身依赖）→ **冒烟（先于
任何套件）** → 门禁 + test_return → 回写 NAS。

## 4. 手动分步参考（正确路径直给）

### 4.1 工具链布局

```bash
mkdir -p /tmp/qd-venvs /tmp/qd-build-tree
bash /tmp/miniconda.sh -b -p /tmp/qd-venvs/.venv-build          # 安装器先从 tuna 拉
ln -s /tmp/qd-venvs/.venv-build .venv-build
/tmp/qd-venvs/.venv-build/bin/python -m venv /tmp/qd-venvs/.venv-verify
ln -s /tmp/qd-venvs/.venv-verify .venv-verify
ln -sfn /tmp/qd-build-tree build
.venv-build/bin/pip install --group dev --group test
```

### 4.2 LLVM 工具链落位与改造

要求（`bootstrap_cloud_deps.py` 已固化，手写参考如下）：

1. llvmdev / libllvm22 / llvm-tools 三包解压到
   `~/.cache/qd-build-cache/llvm-22.1.0-x86-202603120808`（= build.py llvm.py
   的 outdir，非空即跳过其 github 下载）。
2. `bin/` 悬空符号链接统一改指 `llvm-config`（仅过 cmake 存在性检查）；
   `clang*` 改指 `/usr/bin/clang`（apt clang-14，runtime 位码用它）。
3. `lib/cmake/llvm/LLVMExports{,-release}.cmake`：`STATIC IMPORTED` →
   `SHARED IMPORTED`；`lib/libLLVM*.a` → `lib/libLLVM.so.22.1`。
   **组件必须链共享库**——conda llvmdev 静态档不含全部定义对象，静态链接会产出
   运行期段错误的 wheel。
4. `cp ~/.cache/qd-build-cache/llvm-22.1.0-x86-202603120808/lib/libLLVM.so.22.1
   /usr/local/lib/ && ldconfig`（wheel 运行期 NEEDED 它）。
5. `glslang-16.7.0` + `spirv-tools-2026.5` 解入
   `~/.cache/qd-build-cache/glslang-16.7.0-x86_64`（**不要用
   spirv-tools-internal**，它不带 libSPIRV-Tools-opt.so）；
   CMAKE_ARGS 传 `-DQD_GLSLANG_EXECUTABLE=<prefix>/bin/glslangValidator`。

### 4.3 vendoring 缺件（构建输入；上游机器同为未提交补充件；禁 git add）

- `external/SPIRV-Headers/include/spirv/`：文法 json（unified1 17 个 + 根层若干）
  与 `spir-v.xml`、枚举头（spirv.h/hpp/hpp11 + 7 个 extinst .h）一律取
  SPIRV-Headers 钉死版 `ce4f29cd`。2026-12-30 后产物：tracked 头已随
  801b5f3 进库（无 M 状态），untracked json 为本机构建必需输入（NAS repo
  树持久），**不要回退也不要提交**；bootstrap 按 `SPIRV_HEADERS_REF` 补齐。
- `external/cuda_libdevice/slim_libdevice.10.bc`：拷
  `/usr/local/cuda/nvvm/libdevice/libdevice.10.bc`（本机 CUDA 12.1 自带）。
- vulkan：`mkdir -p ~/.cache/qd-build-cache/vulkan-1.4.321.1/x86_64/{bin,lib,share/vulkan/explicit_layer.d}`
  空壳目录（`QD_WITH_VULKAN` 默认 OFF，仅让 setup_vulkan 跳过下载）。

### 4.4 构建 / 冒烟 / 测试（顺序固定）

```bash
# 构建（路径一律 $HOME 动态解析, 禁硬编码; CUDA 按 GPU 存在性判定）
cd /mnt/workspace/code/quadrants
GLS_BIN="$HOME/.cache/qd-build-cache/glslang-16.7.0-x86_64/bin/glslangValidator"
CUDA_FLAG=""; command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1 || CUDA_FLAG="-DQD_WITH_CUDA:BOOL=OFF"
MAKEFLAGS=-j8 NO_PROXY="*" \
CMAKE_ARGS="-DQD_GLSLANG_EXECUTABLE=$GLS_BIN $CUDA_FLAG" \
  .venv-build/bin/python build.py wheel

# 安装 + 冒烟（先冒烟再跑套件——顺序固化）
.venv-verify/bin/pip install --force-reinstall --no-deps dist/quadrants-*manylinux*.whl
.venv-verify/bin/python /tmp/qd_smoke.py     # 最小 kernel（restore 脚本内置）

# 套件
QSP=$(.venv-verify/bin/python -c "import quadrants,os; print(os.path.dirname(os.path.dirname(quadrants.__file__)))")
QD_GATE_TORCH_SP=$QSP QD_GATE_WARP_SP=$QSP zsh tests/robostudio/run_robostudio_gates.sh .venv-verify
.venv-verify/bin/python -m pytest tests/python/test_return.py -q
```

期望结果：`UNION GATE: 19/23 PASS, 4 SKIP(host-face), 0 FAIL`（7/8/9/11 为
metal/SPIR-V face，本机无 metal 设备按 runner 头注语义 SKIP；门数以 runner
头注为准，feat/amd-support 窗为 23 门）；test_return 26/26（46/51 为带
metal 参数化机器的数）。

### 4.5 amdgpu 线（feat/amd-support）补充件与门

构建加 `-DQD_WITH_AMDGPU:BOOL=ON`（restore 脚本 `--amd=on`）；CMake 按位码
清单生成 `amdgpu_libdevice_files.h`，**install 规则要求
`external/amdgpu_libdevice_rocm70/` 在位**（`external/amdgpu.tar.bz2` 即其
内容：ocml/ockl/oclc_* + 53 个 ISA 变体，共 71 文件；不进 git，缺失时解包，
restore 脚本 4b 阶段已固化）。headless 编译门环境（每文件一进程）：

```bash
export ROCM_PATH=$HOME/.cache/qd-build-cache/lld-22-local           # <prefix>/llvm/bin/ld.lld
export LD_LIBRARY_PATH=$HOME/.cache/qd-build-cache/lld-22-local/root/usr/lib/x86_64-linux-gnu
export QD_AMDGPU_MCPU=gfx942                                         # 测试模块内 setdefault 亦可
.venv-verify/bin/python -m pytest tests/python/test_amdgpu_headless_compile.py -q
```

2026-12-30 全绿基线（amdgpu-only wheel @ g32930a91a）：headless 门 4/4、
capabilities 5P1S（cuda 臂 skip）、fem99_headless 2P、context_cache 跨后端
基线 3P、runtime_cache 6S（真机臂）、global_as 1S（真机臂）、
graph_materialize 1P3S（cuda 臂 skip）＋门禁 19/23+4S＋test_return 26/26。
runtime 态 amdgpu 门（global_as/runtime_cache 等）真机验收挂 P2 云窗。

## 5. CUDA 判定与边界（本机 = 纯 CPU）

- 构建配置按 **GPU 存在性判定**，不吃默认：`nvidia-smi` 可用 → 后端 ON（fork
  默认，wheel-tag cu）；探测无 GPU → `CMAKE_ARGS` 追加
  `-DQD_WITH_CUDA:BOOL=OFF`（纯 CPU 机：更小 wheel、无需 NVPTX/libdevice，
  门禁无 CUDA face 无损失）。
- ⚠️ 截至本规范撰写，**OFF 组合尚未跑过完整门禁**（本实例时间窗内未完成验证）；
  restore 脚本已把该判定固化（自动判定 + `--cuda=on` 强制回退开关），首次判定为
  OFF 的构建由脚本自身的冒烟+门禁阶段自动验证。
- 两种判定下 glslang 均必需（SPIR-V codegen 无条件构建，与 Vulkan/CUDA 无关）。
- torch 走 tuna 只有 cuda-bundled wheel（pypi 主源不发 CPU 变体；pytorch.org
  CDN 本机不通）。其 nvidia 依赖链只被门禁 3 的 DLPack 借用需要，属测试借用件，
  与 quadrants 产物无关。

## 6. 重置须知

| 丢失（重置即没） | 留存（NAS） | 复原方式 |
|---|---|---|
| /tmp 下 venv、编译树、下载缓存 | repo（含未提交构建输入）、dist wheel、qd-build-cache 备份、脚本、文档 | `restore_cloud_env.sh` 一条命令 |
| /etc/pip.conf、apt 源、zsh/clang/gdb | — | 同上（阶段 1） |
| `/usr/local/lib/libLLVM.so.22.1` | NAS 缓存内含 | 同上（阶段 4） |
| `~/.cache/qd-build-cache/lld-22-local`（lld-22 前缀） | NAS 缓存内含（2026-12-30 入库） | 同上（阶段 4 全量拷贝自带；4b 阶段验证可执行） |
| `external/amdgpu_libdevice_rocm70/`（repo 树 untracked） | repo 树 + `external/amdgpu.tar.bz2` | 随 repo 留存；全新 clone 时阶段 4b 自动解包 |

复原后若构建产物异常，先核对本表三个"丢失"项是否已复原（`readelf -d` 查
NEEDED、`ldconfig -p | grep libLLVM`、`command -v clang`）。

## 7. 网络

| 源 | 用途 |
|---|---|
| tuna（pypi / anaconda / conda-forge） | 全部 pip 与 conda 包 |
| `mirrors.huaweicloud.com/ubuntu/` | apt（aliyun ubuntu pool 部分 403） |
| `apt.llvm.org` jammy pool | lld-22 deb 三件套（2026-12-30 实测直连快，32MB libllvm22 一气呵成；原始 deb 已固化 NAS `deps/lld-22-debs/`） |
| ghproxy.net + raw.githubusercontent | SPIRV-Headers 文法/枚举头（**钉死 `ce4f29cd`**，小文件）；github 大文件不可行（单连 ~16KB/s，多连接稳态 ~122KB/s） |
| `pypi.tuna.tsinghua.edu.cn` | pip 默认（/etc/pip.conf 固化） |

huaweicloud 镜像站的 `/llvm/`、`/miniconda/` 路径返回 SPA 假 200（HTML 壳），
任何 HEAD 结论必须以 content-length 或下载后 `xz -t`/`file` 验真。

ghproxy 拉 main 文法 json 实测单连 ~16KB/s 且频繁 SSL EOF（2026-12-30：
635KB 的 spirv.core.grammar.json 两次截断）——用 `curl -C -` 断点续传循环 +
每次 `python -m json.tool` 验证直到完整；`cdn.jsdelivr.net/gh/...` 可作镜像
（实测 HTTP 200 报出正确 content-length，但当夜 SSL 连接也被重置）。
apt.llvm.org 侧 curl 必须带 `--max-time`（裸连接会挂死无超时）。
conda `spirv-headers-1.4.350.1` 基底 json 不可直接用：vendored SPIRV-Tools
快照消费 AMDX/graph-debuginfo 新注册，spirv.core.grammar.json 与 spir-v.xml
必须 main 版（bootstrap 脚本已固化为先删后拉强制覆盖）。
