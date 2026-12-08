"""Build the Cython core of cykfold.

Floating point contraction (fused multiply-add) is disabled so that
results are bit-identical to the original FORTRAN KFOLD.
"""

import sys

from Cython.Build import cythonize
from setuptools import Extension, setup

# Compiler flags: optimise, but never fuse multiply-adds
if sys.platform == "win32":
    COMPILE_ARGS = ["/O2", "/fp:precise"]
else:
    COMPILE_ARGS = ["-O3", "-ffp-contract=off"]

EXTENSIONS = [
    Extension(
        "cykfold._core",
        sources=["src/cykfold/_core.pyx"],
        include_dirs=["src/cykfold"],
        extra_compile_args=COMPILE_ARGS,
    )
]

setup(
    ext_modules=cythonize(
        EXTENSIONS,
        compiler_directives={"language_level": "3"},
    )
)
