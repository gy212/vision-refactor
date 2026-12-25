# -*- coding: utf-8 -*-
"""Build script for optional native C99 extensions (run ``python setup.py build_ext --inplace``)."""

from __future__ import annotations

import sys

from setuptools import Extension, setup

_EXTRA_COMPILE_ARGS = ["/O2"] if sys.platform == "win32" else ["-O3", "-std=c99"]

setup(
    name="vision-refactor-native",
    version="0.1.0",
    ext_modules=[
        Extension(
            "core.evaluation.matching._dtw_native",
            sources=["core/evaluation/matching/_dtw_native.c"],
            extra_compile_args=_EXTRA_COMPILE_ARGS,
        ),
    ],
)
