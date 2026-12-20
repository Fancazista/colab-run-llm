from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from sync_profiles import load_tier_names, sync_readme_counts_text  # noqa: E402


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
