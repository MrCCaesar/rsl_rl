# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sphinx configuration for the RSL-RL documentation."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(".."))

project = "RSL-RL"
author = "The RSL-RL Developers"
copyright = "2021-2026, ETH Zurich and NVIDIA CORPORATION"
html_title = "RSL-RL"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
templates_path = ["_templates"]
html_static_path = ["_static"]

html_theme = "furo"
html_css_files = ["custom.css"]
html_theme_options = {
    "sidebar_hide_name": True,
    "light_logo": "rsl_rl_logo_light.svg",
    "dark_logo": "rsl_rl_logo_dark.svg",
    "light_css_variables": {
        "color-highlight-on-target": "rgba(12, 121, 190, 0.5)",
    },
    "dark_css_variables": {
        "color-highlight-on-target": "rgba(12, 121, 190, 0.5)",
    },
}

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_class_signature = "separated"
napoleon_google_docstring = True
napoleon_numpy_docstring = False

autodoc_mock_imports = [
    "torch",
    "tensordict",
    "numpy",
    "onnx",
    "onnxruntime",
    "wandb",
    "neptune",
    "git",
]
