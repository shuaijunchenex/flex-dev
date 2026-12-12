"""Shared FLEX modules must remain usable without split-learning implementations."""
import ast
import unittest
from importlib.util import resolve_name
from pathlib import Path


FLEX = Path(__file__).resolve().parents[1] / "flex"
SHARED = {"fl_algorithms", "model_trainer", "model_evaluator", "fed_node", "fed_runner", "fed_strategy"}


def _imports(tree, package):
    """Include local imports and resolve both 'from ..sfl' and 'from .. import sfl'."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield node.lineno, f"{module}.{alias.name}"


class TestFlexDependencies(unittest.TestCase):
    def test_shared_modules_do_not_import_sfl(self):
        violations = []
        for path in sorted(FLEX.rglob("*.py")):
            relative = path.relative_to(FLEX)
            if relative.parts[0] not in SHARED and not relative.parts[0].startswith("ml_"):
                continue
            package = ".".join(("src", "flex", *relative.parent.parts))
            tree = ast.parse(path.read_bytes(), filename=str(path))
            for line, target in _imports(tree, package):
                root = ".".join(target.removeprefix("src.").split(".")[:2])
                if root == "flex.sfl_strategy" and relative == Path("fed_strategy/strategy_factory.py"):
                    continue
                if root in {"flex.sfl", "flex.sfl_strategy"}:
                    violations.append(f"{relative}:{line} imports {target}")

        self.assertFalse(violations, "\n".join(violations))
