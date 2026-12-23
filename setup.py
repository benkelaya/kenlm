from __future__ import annotations

import glob
import os
import platform
import re
import subprocess
import sys
import tempfile

from Cython.Build import cythonize
from setuptools import Extension, setup


def _compile_test(header: str, library: str) -> bool:
    if platform.system() == "Windows":
        return False
    with tempfile.TemporaryDirectory() as tmpdir:
        out_bin = os.path.join(tmpdir, "probe")
        src = f"#include <{header}>\nint main() {{ return 0; }}\n"
        try:
            proc = subprocess.run(
                ["c++", "-x", "c++", "-", f"-l{library}", "-o", out_bin],
                input=src,
                text=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            return proc.returncode == 0
        except OSError:
            return False


max_order = os.getenv("MAX_ORDER", "6")
for arg in list(sys.argv):
    if "--max_order" in arg:
        max_order = re.split("[= ]", arg)[1]
        sys.argv.remove(arg)

FILES = (
    sorted(glob.glob("util/*.cc"))
    + sorted(glob.glob("lm/*.cc"))
    + sorted(glob.glob("util/double-conversion/*.cc"))
    + sorted(glob.glob("python/*.cc"))
)
FILES = [fn for fn in FILES if not (fn.endswith("main.cc") or fn.endswith("test.cc"))]

INCLUDE_PATHS = [".", "python"]
LIBS: list[str] = []

if platform.system() == "Windows":
    ARGS = ["/O2", "/DNDEBUG", f"/DKENLM_MAX_ORDER={max_order}", "/std:c++14", "/EHsc", "/DNOMINMAX"]
else:
    ARGS = ["-O3", "-DNDEBUG", f"-DKENLM_MAX_ORDER={max_order}", "-std=c++11"]
    if platform.system() == "Linux":
        LIBS = ["stdc++", "rt"]
        ARGS.append("-DHAVE_CLOCKGETTIME")
    elif platform.system() == "Darwin":
        LIBS = ["c++"]
        ARGS += ["-stdlib=libc++"]

    if _compile_test("zlib.h", "z"):
        ARGS.append("-DHAVE_ZLIB")
        LIBS.append("z")
    if _compile_test("bzlib.h", "bz2"):
        ARGS.append("-DHAVE_BZLIB")
        LIBS.append("bz2")
    if platform.system() != "Darwin" and _compile_test("lzma.h", "lzma"):
        ARGS.append("-DHAVE_XZLIB")
        LIBS.append("lzma")

ext_modules = cythonize(
    [
        Extension(
            name="kenlm",
            sources=FILES + ["python/kenlm.pyx"],
            language="c++",
            include_dirs=INCLUDE_PATHS,
            libraries=LIBS,
            extra_compile_args=ARGS,
        )
    ],
    compiler_directives={"language_level": "3"},
)

setup(ext_modules=ext_modules, packages=[])
