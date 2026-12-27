#!/usr/bin/env python3
"""Run TLC model checks for _ProxyHandler._handle_sse_stream / _stream_sse_response.

Usage:
    uv run --no-project python .agents/skills/formal-verify-sse-proxy/scripts/check_proxy_spec.py
    uv run --no-project python .agents/skills/formal-verify-sse-proxy/scripts/check_proxy_spec.py --mutate
    uv run --no-project python .agents/skills/formal-verify-sse-proxy/scripts/check_proxy_spec.py --check-finding
    uv run --no-project python .agents/skills/formal-verify-sse-proxy/scripts/check_proxy_spec.py --check-sync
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
SPEC_FILE = SPECS_DIR / "SseStreamProxy.tla"
BASE_CFG = SPECS_DIR / "SseStreamProxy.cfg"
FINDING_CFG = SPECS_DIR / "SseStreamProxy_abort_race.cfg"
SKILL_MD = SKILL_DIR / "SKILL.md"
REPO_ROOT = SKILL_DIR.parents[2]
COVERED_FILE = "src/colab_llm/proxy.py"

MUTATIONS: tuple[tuple[str, dict[str, str], str, tuple[str, ...]], ...] = (
    ("disable_auth_check", {"CheckAuth": "FALSE"}, "AuthBeforeUpstream", ()),
    ("drop_worker_except", {"CatchWorkerExc": "FALSE"}, "WorkerTerminalOrAborted", ()),
    ("skip_finally_abort", {"CallAbortInFinally": "FALSE"}, "AbortEventSetOnHandlerDone", ()),
    (
        "skip_worker_close",
        {"CloseConnInWorker": "FALSE", "CheckAbortBeforeReq": "FALSE"},
        "NoLeakedConn",
        ("NoRequestAfterAbort",),
    ),
    ("abort_race_guard_off", {"CheckAbortBeforeReq": "FALSE"}, "NoRequestAfterAbort", ()),
)


def find_tla2tools() -> Path | None:
    env_path = os.environ.get("TLA2TOOLS_JAR")
    if env_path:
        p = Path(env_path).expanduser()
        if p.is_file():
            return p
    default_path = Path.home() / ".local" / "share" / "tlaplus" / "tla2tools.jar"
    if default_path.is_file():
        return default_path
    return None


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
    return subprocess.run(
        cmd,
        cwd=str(SPECS_DIR),
        capture_output=True,
        text=True,
        check=False,
    )


def summarize_tlc(output: str) -> str:
    for line in output.splitlines():
        if "Model checking completed. No error has been found." in line:
            return "PASS: No error found"
        if line.startswith("Error: Invariant ") or line.startswith("Error: Temporal properties"):
            return line
    return "UNKNOWN"


def extract_sync_commit(skill_md: Path) -> str | None:
    if not skill_md.is_file():
        return None
    text = skill_md.read_text(encoding="utf-8")
    m = re.search(r"sync_commit:\*?\*?\s*`?([0-9a-f]{7,40})`?", text)
    return m.group(1) if m else None


def check_sync() -> int:
    sync_commit = extract_sync_commit(SKILL_MD)
    if not sync_commit:
        print(f"FAIL: could not find sync_commit in {SKILL_MD}", file=sys.stderr)
        return 1
    diff = subprocess.run(
        ["git", "diff", "--name-only", f"{sync_commit}..HEAD", "--", COVERED_FILE],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if diff.returncode != 0:
        print(f"FAIL: git diff failed: {diff.stderr.strip()}", file=sys.stderr)
        return 1
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", COVERED_FILE],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    changed_committed = diff.stdout.strip().splitlines()
    changed_working = dirty.stdout.strip().splitlines()
    if changed_committed or changed_working:
        print(f"DRIFT: {COVERED_FILE} changed since sync_commit {sync_commit}")
        for line in changed_committed:
            print(f"  committed: {line}")
        for line in changed_working:
            print(f"  working tree: {line}")
        print(
            "Re-verify that SseStreamProxy.tla still matches the code before advancing sync_commit."
        )
        return 1
    print(f"SYNC OK: {COVERED_FILE} unchanged since {sync_commit}")
    return 0


def build_mutated_cfg(
    base_text: str,
    overrides: dict[str, str],
    include_inv: str | None = None,
    exclude_invs: tuple[str, ...] = (),
) -> str:
    text = base_text
    for key, val in overrides.items():
        text = re.sub(rf"(?m)^(\s*{re.escape(key)}\s*=\s*)\S+", rf"\g<1>{val}", text)
    for inv in exclude_invs:
        text = re.sub(rf"(?m)^\s*{re.escape(inv)}\s*\n?", "", text)
    if include_inv and include_inv not in text:
        text = text.replace("INVARIANTS\n", f"INVARIANTS\n    {include_inv}\n", 1)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description="TLC runner for SseStreamProxy.tla")
    parser.add_argument(
        "--mutate", action="store_true", help="Run mutation checks to prove invariants can fail."
    )
    parser.add_argument(
        "--check-finding",
        action="store_true",
        help="Check the open NoRequestAfterAbort finding. Exits 0 only if fixed.",
    )
    parser.add_argument(
        "--check-sync",
        action="store_true",
        help="Check whether covered source files changed since sync_commit",
    )
    args = parser.parse_args()

    if args.check_sync:
        return check_sync()

    java = find_java()
    jar = find_tla2tools()
    if not java or not jar:
        print("FAIL: missing Java or tla2tools.jar", file=sys.stderr)
        print(
            "  Install OpenJDK and place tla2tools.jar at ~/.local/share/tlaplus/tla2tools.jar",
            file=sys.stderr,
        )
        print("  Or set TLA2TOOLS_JAR to the jar path.", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="tlc-sse-proxy-") as tmp:
        tmp_path = Path(tmp)

        if args.check_finding:
            proc = run_tlc(java, jar, FINDING_CFG, tmp_path / "finding")
            combined = proc.stdout + proc.stderr
            summary = summarize_tlc(combined)
            print(f"[finding: NoRequestAfterAbort] {summary}")
            if "No error has been found." in combined:
                return 0
            print(combined)
            return 1

        if args.mutate:
            base_text = BASE_CFG.read_text(encoding="utf-8")
            failed = False
            for name, overrides, expected_inv, exclude_invs in MUTATIONS:
                mut_cfg = tmp_path / f"{name}.cfg"
                include_inv = (
                    "NoRequestAfterAbort" if expected_inv == "NoRequestAfterAbort" else None
                )
                mut_cfg.write_text(
                    build_mutated_cfg(base_text, overrides, include_inv, exclude_invs),
                    encoding="utf-8",
                )
                proc = run_tlc(java, jar, mut_cfg, tmp_path / f"meta-{name}")
                combined = proc.stdout + proc.stderr
                caught = f"Invariant {expected_inv} is violated." in combined
                status = "CAUGHT" if caught else "MISSED"
                print(f"[mutate: {name}] {status} (expected {expected_inv})")
                if not caught:
                    print(combined)
                    failed = True
            return 1 if failed else 0

        proc = run_tlc(java, jar, BASE_CFG, tmp_path / "base")
        combined = proc.stdout + proc.stderr
        summary = summarize_tlc(combined)
        print(f"[base: SseStreamProxy.cfg] {summary}")
        if (
            proc.returncode != 0
            or "Model checking completed. No error has been found." not in combined
        ):
            print(combined)
            return 1
        for line in combined.splitlines():
            if "distinct states found" in line or line.startswith("Finished in "):
                print(f"  {line.strip()}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
