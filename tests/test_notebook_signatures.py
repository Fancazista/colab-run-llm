"""Regression test ensuring all colab_llm.* calls in colab_serve.ipynb match real signatures."""

import ast
import importlib
import inspect
import json
from pathlib import Path

NOTEBOOK_PATH = Path(__file__).resolve().parent.parent / "notebooks" / "colab_serve.ipynb"


def _strip_notebook_magics(source: str) -> str:
    lines = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            lines.append("")
        else:
            lines.append(line)
    return "\n".join(lines)


def _collect_colab_llm_imports(tree: ast.AST) -> dict[str, object]:
    imported: dict[str, object] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("colab_llm"):
            mod = importlib.import_module(node.module)
            for alias in node.names:
                if alias.name == "*":
                    continue
                local_name = alias.asname or alias.name
                imported[local_name] = getattr(mod, alias.name)
    return imported


def test_notebook_colab_llm_call_signatures() -> None:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    imported: dict[str, object] = {}
    checked = 0

    for cell_idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        raw_src = "".join(cell.get("source", []))
        clean_src = _strip_notebook_magics(raw_src)
        tree = ast.parse(clean_src, filename=f"colab_serve.ipynb:cell_{cell_idx}")
        imported.update(_collect_colab_llm_imports(tree))

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not isinstance(node.func, ast.Name):
                continue
            name = node.func.id
            if name not in imported:
                continue
            target = imported[name]
            if not callable(target):
                continue

            sig = inspect.signature(target)
            pos_args = [object() for a in node.args if not isinstance(a, ast.Starred)]
            kw_args = {kw.arg: object() for kw in node.keywords if kw.arg is not None}
            has_starred = any(isinstance(a, ast.Starred) for a in node.args)
            has_kw_starred = any(kw.arg is None for kw in node.keywords)
            if has_starred or has_kw_starred:
                continue

            try:
                sig.bind(*pos_args, **kw_args)
            except TypeError as exc:
                raise AssertionError(
                    f"Cell {cell_idx} line {node.lineno}: call to {name}{sig} failed signature bind: {exc}"
                ) from exc
            checked += 1

    assert checked > 0, "Expected at least one colab_llm.* call in colab_serve.ipynb"
