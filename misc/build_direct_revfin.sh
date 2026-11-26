#!/bin/zsh
# revfin 刀构建: direct wheel + sccache(先例 misc/build_direct_kinrec2.sh), 产物装 _port.venv-vecsel。
set -e
cd /Users/mini0/Code/quadrants/wt-revfinq
export LLVM_DIR=/Users/mini0/.cache/qd-build-cache/llvm-22.1.0-202603120808
export VULKAN_SDK=/Users/mini0/.cache/qd-build-cache/vulkan-macos-1.4.321.0/macOS
export MOLTENVK_DIR=$VULKAN_SDK/lib
export VK_LAYER_PATH=$VULKAN_SDK/share/vulkan/explicit_layer.d
export CMAKE_ARGS="-DCMAKE_CXX_COMPILER_LAUNCHER=/Users/mini0/.cache/qd-build-cache/sccache-v0-10-0/bin/sccache"
/Users/mini0/.cache/qd-build-cache/sccache-v0-10-0/bin/sccache --start-server 2>/dev/null || true
setopt null_glob; rm -f dist/*.whl; unsetopt null_glob
/Users/mini0/Code/quadrants/.venv-build/bin/python -m pip wheel --no-deps --no-build-isolation --no-cache-dir -w dist .
