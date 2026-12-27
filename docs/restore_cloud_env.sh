#!/usr/bin/env bash
# quadrants 云 DSW 实例一键复原(2026-12-25 全绿组合的权威复现脚本)
# 用法: bash /mnt/workspace/qd-cloud-cache/restore_cloud_env.sh [--no-test|--full] [--cuda=on]
#   --no-test  复原到冒烟为止(跳过门禁/test_return)
#   --full     忽略现成 wheel, 按判定配置重新构建
#   --cuda=on  GPU 判定为无时强制回退 CUDA ON 默认组合(QD_WITH_CUDA=OFF 未实测)
# 前提: /mnt/workspace 持久(NAS), 其余(/root /tmp 系统包)全部重置。
# 幂等: 各阶段有存在性守卫, 可重复执行。实测组合见 bootstrap_cloud_deps.py 头注。
set -euo pipefail

NAS=/mnt/workspace/qd-cloud-cache
REPO=/mnt/workspace/code/quadrants
FAST="${1:-}"

log() { echo "[restore] $*"; }

# ---------- 0. 前置核对 ----------
[ -d "$NAS" ] || { echo "FATAL: NAS $NAS 不存在(实例非持久区?)"; exit 1; }
[ -d "$REPO/.git" ] || { echo "FATAL: repo $REPO 缺失"; exit 1; }
df -T /tmp | grep -q ext4 || log "WARN: /tmp 非本地盘? df -T 确认 venv/build 必须在本地盘"

# ---------- 1. 系统(pip 源 / apt 源 / zsh clang gdb zstd) ----------
cat > /etc/pip.conf <<'EOF'
[global]
index-url = https://pypi.tuna.tsinghua.edu.cn/simple
trusted-host = pypi.tuna.tsinghua.edu.cn
disable-pip-version-check = true

[install]
trusted-host = pypi.tuna.tsinghua.edu.cn
EOF
log "pip.conf → tuna"

if ! command -v zsh >/dev/null || ! command -v clang >/dev/null || ! command -v gdb >/dev/null; then
  sed -i 's|http://mirrors.aliyun.com/ubuntu|https://mirrors.huaweicloud.com/ubuntu|g' /etc/apt/sources.list || true
  apt-get update -qq >/dev/null 2>&1 || true
  apt-get install -y -q zsh clang gdb zstd >/dev/null || log "WARN: apt 安装部分失败, 检查 zsh/clang"
fi
command -v zsh >/dev/null && command -v clang >/dev/null && log "zsh/clang/gdb ok"

# ---------- 2. 本地盘 venv + repo 符号链接 ----------
mkdir -p /tmp/qd-venvs /tmp/qd-build-tree
if [ ! -x /tmp/qd-venvs/.venv-build/bin/python ]; then
  curl -fsSL -o /tmp/miniconda.sh "https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-py312_26.10.0-0-Linux-x86_64.sh"
  bash /tmp/miniconda.sh -b -p /tmp/qd-venvs/.venv-build >/dev/null
fi
[ -e "$REPO/.venv-build" ] || ln -s /tmp/qd-venvs/.venv-build "$REPO/.venv-build"
[ -e "$REPO/build" ] || ln -sfn /tmp/qd-build-tree "$REPO/build"
[ -e "$REPO/.venv-verify" ] || { /tmp/qd-venvs/.venv-build/bin/python -m venv /tmp/qd-venvs/.venv-verify; ln -s /tmp/qd-venvs/.venv-verify "$REPO/.venv-verify"; }
log "venv 符号链接 ok(本地盘)"

# ---------- 3. 构建依赖(dev/test 组) ----------
"$REPO/.venv-build/bin/python" -c "import scikit_build_core" 2>/dev/null || \
  "$REPO/.venv-build/bin/pip" install -q --group dev --group test
log "build venv 依赖 ok"

# ---------- 3b. 构建配置判定(禁硬编码绝对路径; CUDA 按 GPU 存在性判定) ----------
GLS_BIN="$HOME/.cache/qd-build-cache/glslang-16.7.0-x86_64/bin/glslangValidator"
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  CUDA_FLAG=""          # GPU 在: 吃 fork 默认(QD_WITH_CUDA=ON)
  log "GPU 探测: 有 → CUDA 后端 ON(默认)"
else
  CUDA_FLAG="-DQD_WITH_CUDA:BOOL=OFF"   # 纯 CPU: 关 CUDA 后端
  log "GPU 探测: 无 → CUDA 后端 OFF(纯 CPU 机型判定)"
fi
BUILD_CMAKE_ARGS="-DQD_GLSLANG_EXECUTABLE=$GLS_BIN $CUDA_FLAG"
# 注意: QD_WITH_CUDA=OFF 组合尚未实测过全门禁(本实例时间窗内未完成验证),
# 首次在该判定下构建时, 脚本第 6/7 阶段的冒烟+门禁即为自动验证; 失败时改用
# --cuda=on 强制回退默认组合重跑。
case "${2:-}" in --cuda=on) BUILD_CMAKE_ARGS="-DQD_GLSLANG_EXECUTABLE=$GLS_BIN";; esac
export BUILD_CMAKE_ARGS

# ---------- 4. LLVM 工具链(NAS 缓存快路径 / tuna 全量慢路径) ----------
LLVM_OK=0
if [ -d "$NAS/qd-build-cache/llvm-22.1.0-x86-202603120808/lib" ]; then
  mkdir -p ~/.cache && cp -a "$NAS/qd-build-cache" ~/.cache/
  log "LLVM 缓存从 NAS 复原"
else
  log "无 NAS 缓存, tuna 全量下载(约 10 分钟)..."
  python3 "$NAS/bootstrap_cloud_deps.py"
  LLVM_OK=1
fi
if [ "$LLVM_OK" = 1 ] || { [ -d ~/.cache/qd-build-cache/llvm-22.1.0-x86-202603120808/bin ] && [ -d ~/.cache/qd-build-cache/glslang-16.7.0-x86_64/bin ]; }; then
  # 修复/覆盖(幂等): 共享库改造 + 系统库 + 文法/头/libdevice/stub
  python3 "$NAS/bootstrap_cloud_deps.py" --patch-only
  log "LLVM 共享链接改造 + 文法/头/libdevice 补齐 ok"
else
  log "复原的缓存不完整, 转 tuna 全量..."
  python3 "$NAS/bootstrap_cloud_deps.py"
fi

# ---------- 5. wheel(现成品优先; --full 或无 wheel 时按判定配置构建) ----------
if [ "${1:-}" = "--full" ] || ! ls "$REPO"/dist/quadrants-*manylinux*.whl >/dev/null 2>&1; then
  cd "$REPO"
  log "构建 wheel(配置: $BUILD_CMAKE_ARGS)..."
  MAKEFLAGS=-j8 NO_PROXY="*" CMAKE_ARGS="$BUILD_CMAKE_ARGS" \
    .venv-build/bin/python build.py wheel > /tmp/qd-wheel-build.log 2>&1 \
    || { echo "FATAL: 构建失败, 日志 /tmp/qd-wheel-build.log"; exit 1; }
  log "构建 ok"
fi
W=$(ls "$REPO"/dist/quadrants-*manylinux*.whl 2>/dev/null | head -1) \
  || W=$(ls "$NAS"/quadrants-*manylinux*.whl | head -1) \
  || { echo "FATAL: 无 wheel"; exit 1; }

# ---------- 5b. 验证 venv(quadrants + pytest + torch/warp 借用件) ----------
.venv-verify/bin/python -c "import quadrants" 2>/dev/null || {
  .venv-verify/bin/pip install -q pytest pytest-xdist numpy filelock typing-extensions sympy networkx jinja2 fsspec warp-lang
  .venv-verify/bin/pip install -q --no-deps torch   # tuna cuda-bundled(含 nvidia 链)
  .venv-verify/bin/pip install -q --force-reinstall --no-deps "$W"
}
.venv-verify/bin/python -c "import torch, warp, quadrants" 2>/dev/null || {
  .venv-verify/bin/pip install -q filelock typing-extensions sympy networkx jinja2 fsspec warp-lang
  .venv-verify/bin/pip install -q --no-deps torch
}
log "verify venv ok"

# ---------- 6. 冒烟(先冒烟再跑套件) ----------
cat > /tmp/qd_smoke.py <<'EOF'
import quadrants as qd
qd.init(arch=qd.cpu)
f = qd.field(qd.f32, shape=8)

@qd.kernel
def fill():
    for i in f:
        f[i] = i * 2.0

fill()
assert f.to_numpy().tolist() == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]
print("SMOKE OK")
EOF
"$REPO/.venv-verify/bin/python" /tmp/qd_smoke.py
log "冒烟通过"

# ---------- 7. 门禁 + test_return ----------
if [ "$FAST" != "--no-test" ]; then
  cd "$REPO"
  QSP=$(.venv-verify/bin/python -c "import quadrants, os; print(os.path.dirname(os.path.dirname(quadrants.__file__)))")
  QD_GATE_TORCH_SP=$QSP QD_GATE_WARP_SP=$QSP zsh tests/robostudio/run_robostudio_gates.sh .venv-verify
  .venv-verify/bin/python -m pytest tests/python/test_return.py -q
fi

# ---------- 8. 回写 NAS ----------
cp -a ~/.cache/qd-build-cache "$NAS/"
cp -f "$REPO"/dist/quadrants-*manylinux*.whl "$NAS/" 2>/dev/null || true
log "全部完成: NAS 已同步"
