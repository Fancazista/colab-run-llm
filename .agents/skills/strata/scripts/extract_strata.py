"""Extract Strata CLI flags, engine binary flags, and active STRATA_* env vars.

Matches the format of .agents/skills/strata/references/*.md.
Pass an upstream Niko1221/Strata checkout pinned to a release tag.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ACTIVE_STATUSES = ("default", "opt-in", "rollback")

# Primary CUDA/HIP engine binary entrypoints (excluding metal/sycl ports and test helpers).
# Note: q4lite/q4_main.cpp lines 135-138 hold a static passthrough table ({"--flag", 0|1}),
# not strcmp/== parsers; those 13 entries are intentionally excluded to match upstream extraction.
ENGINE_ENTRYPOINTS = {
    "concurrent": "engine/src/core/concurrent_main.cpp",
    "q36": "engine/src/qwen35/q36_main.cpp",
    "q4lite": "engine/src/q4lite/q4_main.cpp",
    "inkling2": "engine/src/inkling2/ink_main.cpp",
    "ling32": "engine/src/ling32/ling32_main.cpp",
    "hy4flash": "engine/src/hy4flash/run/hy4_main.hip.cpp",
    "dsv41": "engine/src/dsv41/ds4_main.cpp",
    "glimmer": "engine/src/glimmer/glimmer_main.cpp",
    "nemochonk": "engine/src/nemochonk/nc_main.cpp",
}

FLAG_CMP_RE = re.compile(
    r'(?:strcmp\s*\([^,]+,\s*"|==\s*"|flag\s*\(\s*"|is\s*\(\s*")(--[a-z0-9][a-z0-9_-]*|-h)"'
)


def extract_engine_flags(root: Path) -> tuple[dict[str, set[str]], list[str]]:
    """Return ({flag: {engine_names}}, list_of_engine_names_seen)."""
    flags: dict[str, set[str]] = {}
    engines_seen: list[str] = []
    for engine, rel in sorted(ENGINE_ENTRYPOINTS.items()):
        cpp = root / rel
        if not cpp.is_file():
            continue
        engines_seen.append(engine)
        text = cpp.read_text(encoding="utf-8", errors="replace")
        for m in FLAG_CMP_RE.finditer(text):
            flags.setdefault(m.group(1), set()).add(engine)
    return flags, engines_seen


def _ast_val(node: ast.AST | None) -> str:
    if node is None:
        return "—"
    if isinstance(node, ast.Constant):
        return str(node.value) if node.value is not None else "None"
    try:
        return ast.unparse(node)
    except Exception:
        return "—"


def extract_add_arguments(py_path: Path) -> list[dict[str, str]]:
    """Extract .add_argument(...) calls in source order via AST."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    rows: list[dict[str, str]] = []

    class Visitor(ast.NodeVisitor):
        def visit_Call(self, node: ast.Call) -> None:
            if isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                flags = [
                    arg.value
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                    else _ast_val(arg)
                    for arg in node.args
                ]
                kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
                default = _ast_val(kw.get("default"))
                help_text = _ast_val(kw.get("help"))
                if "choices" in kw:
                    choices_node = kw["choices"]
                    if isinstance(choices_node, (ast.Tuple, ast.List)) and all(
                        isinstance(e, ast.Constant) and isinstance(e.value, str)
                        for e in choices_node.elts
                    ):
                        choice = "|".join(str(e.value) for e in choices_node.elts)
                    else:
                        choice = _ast_val(choices_node)
                elif "action" in kw:
                    choice = _ast_val(kw["action"])
                elif "metavar" in kw:
                    choice = _ast_val(kw["metavar"])
                else:
                    choice = "—"
                rows.append(
                    {
                        "flags": ", ".join(f"`{f}`" for f in flags),
                        "default": f"`{default}`",
                        "choice": f"`{choice}`" if choice != "—" else "—",
                        "help": help_text.replace("|", "\\|").replace("\n", " "),
                    }
                )
            self.generic_visit(node)

    Visitor().visit(tree)
    return rows


def render_engine_md(commit: str, flags: dict[str, set[str]]) -> str:
    lines = [
        "# Complete Strata Engine Binary CLI Flags",
        "",
        f"Auto-extracted directly from `engine/src/*/*_main*.cpp` (commit `{commit}`).",
        f"Total distinct engine CLI flags: **{len(flags)}**.",
        "",
        "| Flag | Engine Binaries |",
        "|---|---|",
    ]
    for flag in sorted(flags):
        bins = ", ".join(sorted(flags[flag]))
        lines.append(f"| `{flag}` | {bins} |")
    return "\n".join(lines) + "\n"


def render_terminal_md(
    commit: str,
    launch_rows: list[dict[str, str]],
    launch_settings: list[dict],
    cli_rows: list[dict[str, str]],
) -> str:
    lines = [
        "# Complete Strata Terminal CLI Flags (`strata` & `strata launch`)",
        "",
        "Auto-extracted from `terminal/strata_cli/launch/cmd.py`, "
        "`terminal/strata_cli/cli.py`, and `terminal/data/settings-register.json` "
        f"(commit `{commit}`).",
        "",
        f"## `strata launch` Flags ({len(launch_rows)})",
        "",
        "| Flags | Default | Choices / Action | Help |",
        "|---|---|---|---|",
    ]
    for r in launch_rows:
        lines.append(f"| {r['flags']} | {r['default']} | {r['choice']} | {r['help']} |")
    lines.extend(
        [
            "",
            f"## Launcher Settings Register (`launch_settings`, {len(launch_settings)})",
            "",
            "| Name | Kind | Family | Default | Status | Notes |",
            "|---|---|---|---|---|---|",
        ]
    )
    for entry in launch_settings:
        name = str(entry.get("name", "")).replace("|", "\\|")
        kind = str(entry.get("kind", "")).replace("|", "\\|")
        family = str(entry.get("family", "")).replace("|", "\\|")
        default = str(entry.get("default", "")).replace("|", "\\|").replace("\n", " ")
        status = str(entry.get("status", "")).replace("|", "\\|")
        note = str(entry.get("note", "")).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{name}` | {kind} | {family} | `{default}` | {status} | {note} |")
    lines.extend(
        [
            "",
            f"## Top-Level `strata` CLI Flags (`cli.py`, {len(cli_rows)})",
            "",
            "| Flags | Default | Choices / Action | Help |",
            "|---|---|---|---|",
        ]
    )
    for r in cli_rows:
        lines.append(f"| {r['flags']} | {r['default']} | {r['choice']} | {r['help']} |")
    return "\n".join(lines) + "\n"


def _clean_note(text: str, limit: int = 140) -> str:
    s = " ".join(str(text or "").replace("|", "\\|").split())
    if len(s) > limit:
        return s[: limit - 3] + "..."
    return s


def render_env_md(commit: str, settings: list[dict]) -> str:
    active = [e for e in settings if e.get("status") in ACTIVE_STATUSES]
    active.sort(key=lambda e: str(e.get("name", "")))
    lines = [
        "# Complete Strata Engine Environment Variables (`STRATA_*`)",
        "",
        f"Auto-extracted from `terminal/data/settings-register.json` (commit `{commit}`).",
        f"Lists all **{len(active)}** active engine switches "
        "(`default`, `opt-in`, `rollback`; excludes internal `research`/`retired` debug traces).",
        "Pass via shell environment (`STRATA_KVA=1`) or `strata launch --set NAME=value`.",
        "",
        "| Env Var | Type | Default | Status | Backends | Docs | Note |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in active:
        name = str(e.get("name", ""))
        parse = str(e.get("parse") or "—")
        default = str(e.get("code_default") if e.get("code_default") not in (None, "") else "—")
        status = str(e.get("status") or "—")
        backends = ", ".join(str(b) for b in (e.get("backends") or [])) or "—"
        doc_mentions = e.get("doc_mentions") or []
        docs = ", ".join(Path(str(d)).name for d in doc_mentions[:3]) if doc_mentions else "—"
        note = _clean_note(e.get("note", ""))
        lines.append(
            f"| `{name}` | {parse} | `{default}` | {status} | {backends} | {docs} | {note} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source_root", type=Path)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--check", action="store_true", help="Fail if outputs differ from --out-dir.")
    args = ap.parse_args()

    root = args.source_root.resolve()
    engine_flags, engines = extract_engine_flags(root)
    launch_rows = extract_add_arguments(root / "terminal/strata_cli/launch/cmd.py")
    cli_rows = extract_add_arguments(root / "terminal/strata_cli/cli.py")
    reg = json.loads((root / "terminal/data/settings-register.json").read_text(encoding="utf-8"))
    settings = reg.get("settings", [])
    launch_settings = reg.get("launch_settings", [])
    active_env = [e for e in settings if e.get("status") in ACTIVE_STATUSES]

    print(f"commit={args.commit}")
    print(f"engines={engines}")
    print(f"engine_flags={len(engine_flags)}")
    print(f"launch_flags={len(launch_rows)}")
    print(f"launch_settings={len(launch_settings)}")
    print(f"cli_flags={len(cli_rows)}")
    print(f"active_env_vars={len(active_env)} (total={len(settings)})")

    outputs = {
        "cli-flags-engine.md": render_engine_md(args.commit, engine_flags),
        "cli-flags-terminal.md": render_terminal_md(
            args.commit, launch_rows, launch_settings, cli_rows
        ),
        "env-vars-complete.md": render_env_md(args.commit, settings),
    }
    if args.check:
        stale = [
            name
            for name, content in outputs.items()
            if not (args.out_dir / name).is_file()
            or (args.out_dir / name).read_text(encoding="utf-8") != content
        ]
        if stale:
            print(f"STALE: {stale}", file=sys.stderr)
            return 1
        print("OK: all reference files match.")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        (args.out_dir / name).write_text(content, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
