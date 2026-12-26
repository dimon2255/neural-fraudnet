"""Who may import whom.

Three rules keep the repository's two implementations apart:

- PyTorch is imported only by the `fraudnet.pytorch` package and the
  `train_torch` script. Everything else runs with NumPy alone.
- The engine knows nothing about the data.
- The data code knows nothing about the engine.

These tests need neither PyTorch nor the dataset.
"""

import ast
import subprocess
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "fraudnet"

# What must import and run without PyTorch: the engine, the data code, and the
# engine's training loop and script.
NUMPY_ONLY = [
    "fraudnet",
    "fraudnet.engine",
    "fraudnet.data.batches",
    "fraudnet.data.creditcard",
    "fraudnet.data.pipeline",
    "fraudnet.metrics",
    "fraudnet.training",
    "fraudnet.runs",
    "fraudnet.train_engine",
]


def imported_modules(path):
    """Every module a file imports, as an absolute dotted name, wherever the import is written."""
    package = ["fraudnet", *path.relative_to(PACKAGE).parent.parts]
    names = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # a relative import: `from ..engine import MLP` and the like
                base = package[: len(package) - node.level + 1]
                module = ".".join([*base, node.module] if node.module else base)
            else:
                module = node.module
            # `from . import x` and `from .a import b` may both name a module.
            names += [module, *(f"{module}.{alias.name}" for alias in node.names)]
    return names


def files(*parts):
    return sorted(PACKAGE.joinpath(*parts).rglob("*.py"))


def offenders(paths, forbidden):
    return {
        f"{path.relative_to(PACKAGE).as_posix()} imports {name}"
        for path in paths
        for name in imported_modules(path)
        if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden)
    }


def test_the_numpy_side_imports_without_loading_pytorch():
    lines = [f"import {name}" for name in NUMPY_ONLY]
    lines += ["import sys", "print(sorted(m for m in sys.modules if m.split('.')[0] == 'torch'))"]

    result = subprocess.run(
        [sys.executable, "-c", "\n".join(lines)], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "[]"


def test_only_the_pytorch_package_and_its_script_import_pytorch():
    pytorch_side = {*files("pytorch"), PACKAGE / "train_torch.py"}
    numpy_side = [path for path in files() if path not in pytorch_side]

    assert len(numpy_side) > 10  # the search did find the files
    assert offenders(numpy_side, ["torch", "fraudnet.pytorch", "fraudnet.train_torch"]) == set()
    # The check can see an import: the PyTorch side is full of them.
    assert offenders(pytorch_side, ["torch"]) != set()


def test_the_engine_and_the_data_code_do_not_import_each_other():
    glue = ["fraudnet.training", "fraudnet.runs", "fraudnet.train_engine", "fraudnet.metrics"]

    assert offenders(files("engine"), ["fraudnet.data", *glue]) == set()
    assert offenders(files("data"), ["fraudnet.engine", *glue]) == set()
    # The check can see such an import: the training loop needs both.
    assert offenders([PACKAGE / "training.py"], ["fraudnet.engine"]) != set()
    assert offenders([PACKAGE / "training.py"], ["fraudnet.data"]) != set()
