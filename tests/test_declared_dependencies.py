# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

import ast
import re
import sys
import tomllib
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_module_level_imports_are_declared_dependencies():
    # The dev environment pulls in more than a user's install does, so importing stainx cannot catch this.
    with open(_REPO_ROOT / "pyproject.toml", "rb") as f:
        requirements = tomllib.load(f)["project"]["dependencies"]
    declared = {re.match(r"[A-Za-z0-9_.-]+", requirement).group(0).lower() for requirement in requirements}

    imported = set()
    for path in (_REPO_ROOT / "src").rglob("*.py"):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                imported.add(node.module.split(".")[0])

    undeclared = imported - sys.stdlib_module_names - {"stainx", "stainx_cuda_torch"} - declared
    assert not undeclared, f"Imported under src/ but missing from [project] dependencies: {sorted(undeclared)}"
