from pathlib import Path

from setuptools import Extension, setup

import numpy
from Cython.Build import cythonize
from setuptools.command.build_ext import build_ext


class OptionalOpenMPBuildExt(build_ext):
    """Use OpenMP when available and retry with serial C code otherwise."""

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as error:
            if "-fopenmp" not in ext.extra_compile_args:
                raise
            import warnings
            warnings.warn(f"OpenMP compilation failed ({error}); rebuilding monotonic_align without OpenMP.")
            ext.extra_compile_args = [flag for flag in ext.extra_compile_args if flag != "-fopenmp"]
            ext.extra_link_args = [flag for flag in ext.extra_link_args if flag != "-fopenmp"]
            self.force = True
            super().build_extension(ext)

Path("monotonic_align").mkdir(exist_ok=True)

setup(
    name="monotonic_align",
    ext_modules=cythonize(
        [Extension("monotonic_align.core", ["core.pyx"], include_dirs=[numpy.get_include()],
                   extra_compile_args=["-fopenmp"], extra_link_args=["-fopenmp"])],
        compiler_directives={"language_level": 3},
    ),
    cmdclass={"build_ext": OptionalOpenMPBuildExt},
)
