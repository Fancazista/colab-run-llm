from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from sync_profiles import (  # noqa: E402
    _fmt_mode,
    load_all_profiles,
    load_tier_names,
    render_readme_section,
    sync_readme_counts_text,
)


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
