"""Parse-cache fingerprints cover the parse closure only, not whole modules."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

_MODULES = (
    "src.data.investor_flow_silver",
    "src.data.investor_flow_kis_supplement",
    "src.data.dividend_events",
)
_UNRELATED_FUNCTION = {
    "src.data.investor_flow_silver": "_ticker_bucket",
    "src.data.investor_flow_kis_supplement": "_load_daily_calendar",
    "src.data.dividend_events": "_load_corp_bridge",
}


def _registered_names(tree: ast.Module) -> set[str]:
    """Names passed to callable_fingerprint inside parse_fingerprint (schema tag excluded)."""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "parse_fingerprint":
            for call in ast.walk(node):
                if isinstance(call, ast.Call) and getattr(call.func, "id", None) == "callable_fingerprint":
                    return {arg.id for arg in call.args[1:] if isinstance(arg, ast.Name)}
    raise AssertionError("parse_fingerprint does not call callable_fingerprint")


def _body_names(node: ast.AST) -> set[str]:
    """Runtime names referenced by a definition; annotations are type-only and never reach cached values."""
    pending: list[ast.AST] = list(node.body) if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else [node]
    names: set[str] = set()
    while pending:
        current = pending.pop()
        if isinstance(current, ast.AnnAssign):
            pending.extend(part for part in (current.target, current.value) if part is not None)
            continue
        if isinstance(current, ast.Name):
            names.add(current.id)
        pending.extend(ast.iter_child_nodes(current))
    return names


def _module_defs(tree: ast.Module) -> dict[str, ast.AST]:
    defs: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defs[node.name] = node
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defs[node.target.id] = node
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    defs[target.id] = node
    return defs


@pytest.mark.parametrize("module_name", _MODULES)
def test_fingerprint_closure_complete(module_name: str) -> None:
    module = importlib.import_module(module_name)
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    registered = _registered_names(tree)
    defs = _module_defs(tree)
    pending = list(registered)
    reached: set[str] = set()
    while pending:
        name = pending.pop()
        if name in reached or name not in defs:
            continue
        reached.add(name)
        pending.extend(_body_names(defs[name]) & set(defs))
    assert reached <= registered


@pytest.mark.parametrize("module_name", _MODULES)
def test_fingerprint_ignores_unrelated_module_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, module_name: str
) -> None:
    module = importlib.import_module(module_name)
    original_source = Path(module.__file__).read_text(encoding="utf-8")
    function = _UNRELATED_FUNCTION[module_name]
    marker = f"def {function}("
    assert original_source.count(marker) == 1
    head, tail = original_source.split(marker, 1)
    line_end = tail.index("\n")
    edited_source = f"{head}{marker}{tail[:line_end]}\n    _unrelated_probe = 0{tail[line_end:]}"
    patched_path = tmp_path / "patched_parse_module.py"
    patched_path.write_text(edited_source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("patched_parse_module", patched_path)
    assert spec is not None
    assert spec.loader is not None
    patched = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "patched_parse_module", patched)
    spec.loader.exec_module(patched)
    assert patched.parse_fingerprint() == module.parse_fingerprint()
