"""Who may import whom.

These rules keep the parts of the repository apart:

- PyTorch is imported only by the `fraudnet.pytorch` package and the
  `train_torch` and `score_torch` scripts.
- scikit-learn is imported only by the `train_trees` and `score_trees` scripts.
- Everything else runs with NumPy alone.
- The engine knows nothing about the data.
- The data code knows nothing about the engine.
- The evaluation code knows scores and nothing else: not the engine, not the
  data code, and no model of any kind.

These tests need neither PyTorch, nor scikit-learn, nor the dataset.
"""

import ast
import subprocess
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "fraudnet"

# What must import and run with NumPy alone: the engine, the data code, the
# engine's training loop and scripts, and the whole evaluation.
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
    "fraudnet.evaluation",
    "fraudnet.scoring",
    "fraudnet.score_engine",
    "fraudnet.evaluate",
]

PYTORCH_SIDE = ["fraudnet.pytorch", "fraudnet.train_torch", "fraudnet.score_torch"]
TREES_SIDE = ["fraudnet.train_trees", "fraudnet.score_trees"]
# The modules that tie the engine, the data code and the evaluation together.
GLUE = [
    "fraudnet.training",
    "fraudnet.runs",
    "fraudnet.train_engine",
    "fraudnet.metrics",
    "fraudnet.scoring",
    "fraudnet.score_engine",
    "fraudnet.evaluate",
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


def test_the_numpy_side_imports_without_loading_pytorch_or_scikit_learn():
    lines = [f"import {name}" for name in NUMPY_ONLY]
    lines += [
        "import sys",
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'sklearn')))",
    ]

    result = subprocess.run(
        [sys.executable, "-c", "\n".join(lines)], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "[]"


def test_only_the_pytorch_package_and_its_scripts_import_pytorch():
    pytorch_side = {*files("pytorch"), PACKAGE / "train_torch.py", PACKAGE / "score_torch.py"}
    others = [path for path in files() if path not in pytorch_side]

    assert len(others) > 20  # the search did find the files
    assert offenders(others, ["torch", *PYTORCH_SIDE]) == set()
    # The check can see an import: the PyTorch side is full of them.
    assert offenders(pytorch_side, ["torch"]) != set()
    assert offenders([PACKAGE / "score_torch.py"], ["torch"]) != set()


def test_only_the_two_tree_scripts_import_scikit_learn():
    trees_side = {PACKAGE / "train_trees.py", PACKAGE / "score_trees.py"}
    others = [path for path in files() if path not in trees_side]

    assert len(others) > 20
    assert offenders(others, ["sklearn", *TREES_SIDE]) == set()
    # The check can see such an import: the training script needs the library.
    assert offenders([PACKAGE / "train_trees.py"], ["sklearn"]) != set()
    assert offenders([PACKAGE / "score_trees.py"], ["fraudnet.train_trees"]) != set()


def test_the_evaluation_code_knows_scores_and_nothing_else():
    """Inside the project it may import its own modules and `fraudnet.metrics`, and that is all."""
    imported = {
        name
        for path in files("evaluation")
        for name in imported_modules(path)
        if name == "fraudnet" or name.startswith("fraudnet.")
    }
    modules = {name for name in imported if not name.startswith("fraudnet.evaluation")}

    assert len(files("evaluation")) >= 6
    # `from ..metrics import average_precision` is recorded as the module and as the name.
    assert modules != set()
    assert all(
        name == "fraudnet.metrics" or name.startswith("fraudnet.metrics.") for name in modules
    )
    assert offenders(files("evaluation"), ["torch", "sklearn"]) == set()


def test_the_engine_and_the_data_code_do_not_import_each_other():
    rest = [*GLUE, "fraudnet.evaluation", *PYTORCH_SIDE, *TREES_SIDE]

    assert offenders(files("engine"), ["fraudnet.data", *rest]) == set()
    assert offenders(files("data"), ["fraudnet.engine", *rest]) == set()
    # The check can see such an import: the training loop needs both.
    assert offenders([PACKAGE / "training.py"], ["fraudnet.engine"]) != set()
    assert offenders([PACKAGE / "training.py"], ["fraudnet.data"]) != set()
