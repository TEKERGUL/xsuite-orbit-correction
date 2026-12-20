"""Minimal Windows runtime compatibility helper for upstream xobjects/xtrack.

Notes:
1. Upstream `xsuite` prebuilt kernel bundles do not ship Windows wheels, and
   `xtrack>=0.113.0` depends on `madng-tpsa`, which does not build on Windows.
   Pinning `xtrack==0.112.0` with `xobjects.settings.allow_kernel_compilation = True`
   enables local CPU kernel compilation via a standard C11 compiler (GCC/Clang on
   Linux/macOS, MSVC Build Tools on Windows).
2. In `xobjects==0.8.0`, `xobjects/context_cpu.py` evaluates
   `os.RTLD_GLOBAL | os.RTLD_NOW` unconditionally before checking whether `paths`
   is empty; those POSIX constants are absent from `os` on Windows (`nt`).
3. On Windows (`os.name == "nt"`), `xobjects/context_cpu.py` clears `xtr_compile_args`,
   omitting `-DXO_CONTEXT_CPU` and `-DXO_CONTEXT_CPU_SERIAL`. Supplying those flags
   through MSVC's standard `CL` environment variable passes them cleanly to `cl.exe`.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


def enable_xsuite_windows_compat() -> None:
    """Configure runtime compatibility flags prior to importing `xtrack`."""
    if os.name == "nt":
        if not hasattr(os, "RTLD_GLOBAL"):
            os.RTLD_GLOBAL = 0  # type: ignore[attr-defined]
        if not hasattr(os, "RTLD_NOW"):
            os.RTLD_NOW = 0  # type: ignore[attr-defined]

        required_flags = [
            "/std:c11",
            "/DXO_CONTEXT_CPU",
            "/DXO_CONTEXT_CPU_SERIAL",
            "/Drestrict=__restrict",
            "/D_USE_MATH_DEFINES",
        ]
        current_cl = os.environ.get("CL", "")
        missing = [f for f in required_flags if f not in current_cl]
        if missing:
            os.environ["CL"] = (current_cl + " " + " ".join(missing)).strip()

    import xobjects as xo

    xo.settings.allow_kernel_compilation = True


@contextmanager
def kernel_build_dir(path: str | Path = ".build_cache") -> Iterator[Path]:
    """Execute Xtrack kernel compilation inside a dedicated cache directory."""
    orig = Path.cwd()
    target = (orig / path).resolve()
    target.mkdir(parents=True, exist_ok=True)
    os.chdir(target)
    try:
        yield target
    finally:
        os.chdir(orig)
