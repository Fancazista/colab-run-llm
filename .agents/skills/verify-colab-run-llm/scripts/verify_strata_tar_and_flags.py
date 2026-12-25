#!/usr/bin/env python3
"""Adversarial property checks for _safe_extract_tar() and llama-server flag aliases."""

from __future__ import annotations

import io
import json
import sys
import tarfile
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "src"))

from colab_llm.profiles import ResolvedProfile  # noqa: E402
from colab_llm.server import build_llama_server_cmd  # noqa: E402
from colab_llm.storage import ModelPathResult  # noqa: E402
from colab_llm.strata_engine import _safe_extract_tar  # noqa: E402


def _tar_bytes(entries: list[tuple[tarfile.TarInfo, bytes | None]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for info, data in entries:
            if data is not None:
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
            else:
                tf.addfile(info)
    return buf.getvalue()


def _check_tar_case(name: str, entries: list[tuple[tarfile.TarInfo, bytes | None]], expect_ok: bool) -> dict:
    raw = _tar_bytes(entries)
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "home"
        target.mkdir()
        try:
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
                _safe_extract_tar(tf, target)
            rejected = False
            err = None
        except (OSError, tarfile.TarError) as exc:
            rejected = True
            err = f"{type(exc).__name__}: {exc}"
    ok = (not rejected) if expect_ok else rejected
    return {"case": name, "expect_ok": expect_ok, "rejected": rejected, "error": err, "ok": ok}


def _file_info(name: str) -> tuple[tarfile.TarInfo, bytes]:
    return tarfile.TarInfo(name=name), b"x"


def _sym_info(name: str, linkname: str) -> tuple[tarfile.TarInfo, None]:
    info = tarfile.TarInfo(name=name)
    info.type = tarfile.SYMTYPE
    info.linkname = linkname
    return info, None


def _lnk_info(name: str, linkname: str) -> tuple[tarfile.TarInfo, None]:
    info = tarfile.TarInfo(name=name)
    info.type = tarfile.LNKTYPE
    info.linkname = linkname
    return info, None


def _dev_info(name: str, devtype: bytes) -> tuple[tarfile.TarInfo, None]:
    info = tarfile.TarInfo(name=name)
    info.type = devtype
    return info, None


def _check_flag_aliases() -> dict:
    base_kwargs = {
        "model_id": "demo",
        "hf_repo": "org/repo",
        "quant": "Q4_K_M",
        "fallback_quant": None,
        "ngl": 99,
        "ctx_size": 131072,
        "parallel": 2,
        "continuous_batching": True,
        "cache_reuse": 256,
        "flash_attn": "on",
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "jinja": True,
        "sampling": {},
        "estimated_vram_gb": 12.0,
    }
    mres = ModelPathResult(
        model_path=Path("/drive/m.gguf"),
        shard_paths=(Path("/drive/m.gguf"),),
        mmproj_path=Path("/drive/mmproj.gguf"),
        use_no_mmap=True,
        source="drive_direct",
    )
    alias_checks: list[tuple[tuple[str, ...], str]] = [
        (("-no-kvu",), "--kv-unified"),
        (("--no-kv-unified",), "--kv-unified"),
        (("-lm", "mmap"), "--load-mode"),
        (("-lzm", "off"), "--lazy-mode"),
        (("-mm", "/custom/mmproj.gguf"), "--mmproj"),
        (("-cram", "0"), "--cache-ram"),
    ]
    results = []
    for extra_flags, forbidden in alias_checks:
        prof = ResolvedProfile(**base_kwargs, extra_flags=extra_flags)
        cmd = build_llama_server_cmd(
            binary=Path("/bin/llama-server"),
            profile=prof,
            model_res=mres,
            system_ram_gb=12.7,
            available_ram_gb=10.0,
            vram_mb=15360,
            physical_cores=2,
        )
        results.append(
            {"extra_flags": list(extra_flags), "forbidden": forbidden, "ok": forbidden not in cmd}
        )
    cmoe_prof = ResolvedProfile(**base_kwargs, extra_flags=("-cmoe",))
    cmoe_cmd = build_llama_server_cmd(
        binary=Path("/bin/llama-server"),
        profile=cmoe_prof,
        model_res=mres,
        system_ram_gb=12.7,
        available_ram_gb=10.0,
        vram_mb=15360,
        physical_cores=2,
    )
    results.append({"extra_flags": ["-cmoe"], "present": "-cmoe", "ok": "-cmoe" in cmoe_cmd})
    return {"cases": results, "ok": all(r["ok"] for r in results)}


def main() -> int:
    tar_cases = [
        _check_tar_case("relative_traversal", [_file_info("../escape.txt")], False),
        _check_tar_case("nested_traversal", [_file_info("a/../../escape.txt")], False),
        _check_tar_case("posix_absolute_name", [_file_info("/etc/passwd")], False),
        _check_tar_case("char_device", [_dev_info("dev/null", tarfile.CHRTYPE)], False),
        _check_tar_case("fifo", [_dev_info("tmp/pipe", tarfile.FIFOTYPE)], False),
        _check_tar_case("escaping_hardlink", [_lnk_info("a/b", "../outside")], False),
        _check_tar_case("escaping_rel_symlink", [_sym_info("a/b", "../../outside")], False),
        _check_tar_case(
            "strata_posix_abs_symlink",
            [_sym_info(".local/share/strata/terminal/current", "/root/.local/share/strata/terminal/0.2.29")],
            True,
        ),
        _check_tar_case("normal_file", [_file_info(".local/bin/strata")], True),
    ]
    flags = _check_flag_aliases()
    report = {
        "tar_safety": {"cases": tar_cases, "ok": all(c["ok"] for c in tar_cases)},
        "llama_cpp_flag_aliases": flags,
    }
    report["passed"] = report["tar_safety"]["ok"] and flags["ok"]
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
