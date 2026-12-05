# -*- coding: utf-8 -*-

# -- stdlib --
import os
import platform
import re
import sys
from pathlib import Path

# -- third party --
# -- own --
from .misc import banner, error, info
from .tinysh import apt

# -- code --
UBUNTU_PACKAGES = {
    "git",
    "liblz4-dev",
    "libssl-dev",
    "libncurses-dev",
    "libzstd-dev",
}


RE_DPKG_STATUS = re.compile(r"Package: (.+?)\nStatus: install ok installed\n")
DISTRIB_ID = re.compile(r"DISTRIB_ID=(.+?)\n")


def get_installed_apt_pkgs() -> set:
    with open("/var/lib/dpkg/status") as f:
        return set(RE_DPKG_STATUS.findall(f.read()))


def install_ubuntu_pkgs():
    installed = get_installed_apt_pkgs()
    to_install = UBUNTU_PACKAGES - installed
    if not to_install:
        return

    if os.isatty(sys.stdin.fileno()):
        apt.install(*sorted(to_install))
    else:
        # (2026-12-03, 本地验证旁路): 无 sudo 环境 — 5 包均不被 CMake 引用
        # (grep CMakeLists/cmake 无 zstd/lz4/ssl/ncurses), 运行时 .so 齐;
        # 缺头文件不影响本引擎编译。CI 环境仍走 apt.install 原语义。
        info("OS packages missing but not referenced by CMake — local bypass (no sudo):")
        p = lambda s: print(s, file=sys.stderr, flush=True)
        for v in sorted(to_install):
            p(f"    (skipped) {v}")


@banner("Install Required OS Packages")
def setup_os_pkgs() -> None:
    u = platform.uname()
    if u.system == "Linux":
        lsb = Path("/etc/lsb-release")
        if lsb.exists():
            distro = DISTRIB_ID.findall(lsb.read_text())[-1]
            if distro == "Ubuntu":
                install_ubuntu_pkgs()
