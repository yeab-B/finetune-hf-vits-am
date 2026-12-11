from pathlib import Path

from setuptools import Extension, setup

import numpy
from Cython.Build import cythonize

Path("monotonic_align").mkdir(exist_ok=True)

setup(
    name="monotonic_align",
    ext_modules=cythonize(
        [Extension("monotonic_align.core", ["core.pyx"], include_dirs=[numpy.get_include()])],
        compiler_directives={"language_level": 3},
    ),
)
