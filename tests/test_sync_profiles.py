from __future__ import annotations

import struct
import sys
import zlib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from sync_profiles import (  # noqa: E402
    SOCIAL_PREVIEW_KEYS,
    SOCIAL_PREVIEW_RENDER_VERSION,
    _fmt_mode,
    load_all_profiles,
    load_tier_names,
    read_png_text_chunks,
    render_readme_section,
    social_preview_in_sync,
    sync_readme_counts_text,
)


def _make_minimal_png(text_chunks: dict[str, str], payload: bytes = b"\x00\x00\x00\x00") -> bytes:
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    parts = [b"\x89PNG\r\n\x1a\n", _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))]
    for key, value in text_chunks.items():
        parts.append(_chunk(b"tEXt", key.encode("latin-1") + b"\x00" + value.encode("latin-1")))
    parts.append(_chunk(b"IDAT", zlib.compress(payload)))
    parts.append(_chunk(b"IEND", b""))
    return b"".join(parts)


def test_load_tier_names_matches_schema() -> None:
    tiers = load_tier_names()
    assert tiers == ["t4_16gb", "v100_16gb", "l4_24gb", "a100_40gb", "a100_80gb", "h100_80gb"]


def test_sync_readme_counts_text_updates_both_lines() -> None:
    sample = (
        "- **19 VRAM-calibrated profiles.** Detects the GPU via `nvidia-smi` "
        "and validates every YAML profile against `profiles/schema.json` across "
        "6 GPU tiers (`t4_16gb` through `h100_80gb`).\n"
        "| [Models and GPU profiles](docs/models.md) | Auto-generated table of all 19 included models and per-tier VRAM/context configs. |\n"
    )
    updated = sync_readme_counts_text(sample, 24, ["t4_16gb", "l4_24gb", "b200_192gb"])
    assert "**24 VRAM-calibrated profiles.**" in updated
    assert "3 GPU tiers (`t4_16gb` through `b200_192gb`)." in updated
    assert "Auto-generated table of all 24 included models" in updated


def test_sync_readme_counts_text_raises_when_missing() -> None:
    with pytest.raises(RuntimeError, match="profiles/GPU-tiers bullet"):
        sync_readme_counts_text("no matching text here", 20, ["t4_16gb", "h100_80gb"])


def test_fmt_mode_includes_strata_effort_when_set() -> None:
    with_effort = _fmt_mode(
        {
            "supported": True,
            "quant": "Compact",
            "context": 131072,
            "kv": "int8",
            "parallel": 1,
            "mtp": "auto",
            "effort": "low",
            "estimated_vram_gb": 12.8,
        },
        "S",
    )
    assert "Strata, MTP, `effort=low`" in with_effort

    without_effort = _fmt_mode(
        {
            "supported": True,
            "quant": "IQ2_S",
            "context": 131072,
            "kv": "int8",
            "parallel": 1,
            "mtp": "off",
            "estimated_vram_gb": 12.5,
        },
        "S",
    )
    assert "effort=" not in without_effort
    assert "Strata, ~12.5 GB" in without_effort


def test_render_readme_section_shows_both_engines_for_dual_engine_profiles() -> None:
    profiles = [
        p for p in load_all_profiles() if p["model_id"] == "ista-daslab/qwen4-35b-a3b-gsq-rco"
    ]
    rendered = render_readme_section(profiles)
    assert "| **`ista-daslab/qwen4-35b-a3b-gsq-rco`** (`llama.cpp`) |" in rendered
    assert "| **`ista-daslab/qwen4-35b-a3b-gsq-rco`** (`strata`) |" in rendered
    assert "Strata" in rendered


def test_render_readme_section_shows_distinct_tier_summaries_for_dual_engine() -> None:
    profile = next(
        p for p in load_all_profiles() if p["model_id"] == "ista-daslab/qwen4-35b-a3b-gsq-rco"
    )
    profile["strata"]["tiers"]["t4_16gb"] = {
        "single": {"supported": False, "reason": "test"},
        "parallel": {"supported": False, "reason": "test"},
    }
    rendered = render_readme_section([profile])
    assert "`llama.cpp`: All 6 tiers" in rendered
    assert "`strata`: `v100_16gb`" in rendered


def test_read_png_text_chunks_and_invalid_inputs(tmp_path: Path) -> None:
    png = tmp_path / "ok.png"
    png.write_bytes(_make_minimal_png({"alpha": "1", "beta": "two"}))
    assert read_png_text_chunks(png) == {"alpha": "1", "beta": "two"}

    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not a png")
    assert read_png_text_chunks(bad) == {}
    assert read_png_text_chunks(tmp_path / "missing.png") == {}


def test_social_preview_in_sync_ignores_image_bytes_and_checks_metadata(tmp_path: Path) -> None:
    meta = {
        SOCIAL_PREVIEW_KEYS["profiles"]: "38",
        SOCIAL_PREVIEW_KEYS["tiers"]: "6",
        SOCIAL_PREVIEW_KEYS["render_version"]: SOCIAL_PREVIEW_RENDER_VERSION,
    }
    p1 = tmp_path / "a.png"
    p2 = tmp_path / "b.png"
    p1.write_bytes(_make_minimal_png(meta, payload=b"\x00\x00\x00\x00"))
    p2.write_bytes(_make_minimal_png(meta, payload=b"\x00\xff\x00\xff"))
    assert social_preview_in_sync(p1, 38, 6) is True
    assert social_preview_in_sync(p2, 38, 6) is True

    assert social_preview_in_sync(p1, 39, 6) is False
    assert social_preview_in_sync(p1, 38, 7) is False

    stale_ver = dict(meta)
    stale_ver[SOCIAL_PREVIEW_KEYS["render_version"]] = "0"
    p_stale = tmp_path / "stale.png"
    p_stale.write_bytes(_make_minimal_png(stale_ver))
    assert social_preview_in_sync(p_stale, 38, 6) is False
    assert social_preview_in_sync(tmp_path / "missing.png", 38, 6) is False


def test_render_social_preview_writes_expected_text_chunks(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    from generate_social_preview import render_social_preview  # noqa: E402

    out = tmp_path / "preview.png"
    render_social_preview(38, 6, out)
    assert social_preview_in_sync(out, 38, 6) is True
    assert social_preview_in_sync(out, 37, 6) is False
