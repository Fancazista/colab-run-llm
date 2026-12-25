#!/usr/bin/env python3
"""Run TLC model checks for LogSync.tla.

Usage:
    uv run --no-project python .agents/skills/formal-verify-log-sync/scripts/check_log_sync_spec.py
    uv run --no-project python .agents/skills/formal-verify-log-sync/scripts/check_log_sync_spec.py --mutate
    uv run --no-project python .agents/skills/formal-verify-log-sync/scripts/check_log_sync_spec.py --check-sync
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
SPECS_DIR = SKILL_DIR / "specs"
SPEC_FILE = SPECS_DIR / "LogSync.tla"
BASE_CFG = SPECS_DIR / "LogSync.cfg"
SKILL_MD = SKILL_DIR / "SKILL.md"
REPO_ROOT = SKILL_DIR.parents[2]
COVERED_FILES: tuple[str, ...] = ("src/colab_llm/logging_mgr.py",)

MUTATIONS: tuple[tuple[str, dict[str, str], str], ...] = (
    ("drop_state_lock_counter", {"UseStateLock": "FALSE"}, "NoLostCounterIncrement"),
    ("drop_state_lock_events", {"UseStateLock": "FALSE"}, "NoInterleavedEventLine"),
    ("non_atomic_mirror_write", {"UseAtomicMirror": "FALSE"}, "NoPartialMirrorFile"),
)


def find_tla2tools() -> Path | None:
    env_path = os.environ.get("TLA2TOOLS_JAR")
    if env_path:
        p = Path(env_path).expanduser()
        if p.is_file():
            return p
    default_path = Path.home() / ".local" / "share" / "tlaplus" / "tla2tools.jar"
    return default_path if default_path.is_file() else None


def find_java() -> str | None:
    return shutil.which("java")


def run_tlc(
    java: str, jar: Path, cfg_path: Path, metadir: Path
) -> subprocess.CompletedProcess[str]:
    cmd = [
        java,
        "-XX:+UseParallelGC",
        "-cp",
        str(jar),
        "tlc2.TLC",
        "-deadlock",
        "-workers",
        "auto",
        "-metadir",
        str(metadir),
        "-config",
        str(cfg_path),
        SPEC_FILE.name,
    ]
    return subprocess.run(cmd, cwd=str(SPECS_DIR), capture_output=True, text=True, check=False)


def summarize_tlc(output: str) -> str:
    for line in output.splitlines():
        if "Model checking completed. No error has been found." in line:
            return "PASS: No error found"
        if line.startswith("Error: Invariant "):
            return line
    return "UNKNOWN"


def extract_sync_commit(skill_md: Path) -> str | None:
    if not skill_md.is_file():
        return None
    m = re.search(r"sync_commit:\*?\*?\s*`?([0-9a-f]{7,40})`?", skill_md.read_text("utf-8"))
    return m.group(1) if m else None


def check_sync() -> int:
    sync_commit = extract_sync_commit(SKILL_MD)
    if not sync_commit:
        print(f"FAIL: could not find sync_commit in {SKILL_MD}", file=sys.stderr)
        return 1
    diff = subprocess.run(
        ["git", "diff", "--name-only", f"{sync_commit}..HEAD", "--", *COVERED_FILES],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if diff.returncode != 0:
        print(f"FAIL: git diff failed: {diff.stderr.strip()}", file=sys.stderr)
        return 1
    changed = [line for line in diff.stdout.splitlines() if line.strip()]
    if changed:
        print(f"DRIFT: {', '.join(changed)} changed since {sync_commit}")
        return 1
    print(f"SYNC OK: {', '.join(COVERED_FILES)} unchanged since {sync_commit}")
    return 0


def _write_mutated_cfg(base_text: str, overrides: dict[str, str], inv_only: str, out: Path) -> None:
    text = base_text
    for key, val in overrides.items():
        text = re.sub(rf"\b{key}\s*=\s*(TRUE|FALSE)\b", f"{key} = {val}", text)
    text = re.sub(r"INVARIANTS[\s\S]*$", f"INVARIANTS\n    {inv_only}\n", text)
    out.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TLC checks for LogSync.tla.")
    parser.add_argument("--mutate", action="store_true", help="Prove every invariant catches its mutation.")
    parser.add_argument("--check-sync", action="store_true", help="Check whether covered files drifted.")
    args = parser.parse_args()

    if args.check_sync:
        return check_sync()

    java = find_java()
    jar = find_tla2tools()
    if not java or not jar:
        print("FAIL: java or tla2tools.jar not found (set TLA2TOOLS_JAR).", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        proc = run_tlc(java, jar, BASE_CFG, tmp_dir / "base")
        summary = summarize_tlc(proc.stdout + proc.stderr)
        print(f"[base: LogSync.cfg] {summary}")
        if proc.returncode != 0 or not summary.startswith("PASS"):
            print(proc.stdout + proc.stderr, file=sys.stderr)
            return 1

        if not args.mutate:
            return 0

        base_text = BASE_CFG.read_text(encoding="utf-8")
        failed = False
        for name, overrides, expected_inv in MUTATIONS:
            cfg = tmp_dir / f"{name}.cfg"
            _write_mutated_cfg(base_text, overrides, expected_inv, cfg)
            mproc = run_tlc(java, jar, cfg, tmp_dir / name)
            msum = summarize_tlc(mproc.stdout + mproc.stderr)
            caught = expected_inv in msum
            tag = "CAUGHT" if caught else "MISSED"
            print(f"[mutate: {name}] {tag} (expected {expected_inv})")
            if not caught:
                failed = True
        return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
