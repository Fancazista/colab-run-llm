"""Unit tests for hf-gguf-colab-audit v2 skill scripts and trusted owners registry."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import yaml

SKILL_DIR = Path(".agents/skills/hf-gguf-colab-audit")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_trusted_owners_yaml_loads_all_10_owners() -> None:
    reg_path = SKILL_DIR / "references" / "trusted_owners.yaml"
    assert reg_path.is_file()
    data = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
    owners = {entry["owner"] for entry in data["owners"]}
    expected = {
        "ggml-org",
        "bartowski",
        "unsloth",
        "ISTA-DASLab",
        "ubergarm",
        "OpenUncensored",
        "huihui-ai",
        "DavidAU",
        "orcarouter",
        "mradermacher",
    }
    assert expected.issubset(owners)


def test_classify_gguf_files_separates_weights_mmproj_mtp_ple() -> None:
    mod = _load_module("discover_hf_ecosystem", SKILL_DIR / "scripts" / "discover_hf_ecosystem.py")
    files = [
        "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
        "mmproj-F16.gguf",
        "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
        "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
        "README.md",
    ]
    buckets = mod.classify_gguf_files(files)
    assert buckets["weights"] == ["Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"]
    assert buckets["mmproj"] == ["mmproj-F16.gguf"]
    assert buckets["mtp"] == ["MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"]
    assert buckets["ple"] == ["ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"]


def test_rank_candidates_enforces_uncensored_variant_and_prefer_boost() -> None:
    mod = _load_module("discover_hf_ecosystem", SKILL_DIR / "scripts" / "discover_hf_ecosystem.py")
    repos = [
        {
            "repo": "unsloth/Qwen4-35B-A3B-GGUF",
            "owner": "unsloth",
            "variant": "base",
            "files": {
                "weights": ["UD-Q4_K_M.gguf"],
                "mmproj": ["mmproj-F16.gguf"],
                "mtp": ["MTP/mtp-Q8_0.gguf"],
                "ple": [],
            },
        },
        {
            "repo": "OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF",
            "owner": "OpenUncensored",
            "variant": "uncensored",
            "files": {
                "weights": ["Q4_K_M.gguf"],
                "mmproj": ["mmproj-BF16.gguf"],
                "mtp": ["mtp-Q8_0.gguf"],
                "ple": [],
            },
        },
        {
            "repo": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
            "owner": "ISTA-DASLab",
            "variant": "base",
            "files": {
                "weights": ["IQ3_S.gguf"],
                "mmproj": ["mmproj-BF16.gguf"],
                "mtp": [],
                "ple": ["ngram/ngram-Q8_0.gguf"],
            },
        },
    ]

    uncensored_ranked = mod.rank_candidates(
        repos,
        variant="uncensored",
        goal="balanced",
        prefer_owners=set(),
        prefer_repos=set(),
    )
    weight_repos = [r["repo"] for r in uncensored_ranked if r["eligible_for_weights"]]
    assert weight_repos == ["OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF"]
    # Base repos remain eligible for auxiliary artifacts
    aux_repos = [r["repo"] for r in uncensored_ranked if r["eligible_for_aux"]]
    assert "unsloth/Qwen4-35B-A3B-GGUF" in aux_repos

    preferred_ranked = mod.rank_candidates(
        repos,
        variant="any",
        goal="max_speed",
        prefer_owners={"ISTA-DASLab"},
        prefer_repos=set(),
    )
    assert preferred_ranked[0]["repo"] == "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"


def test_check_cross_repo_compat_mmproj_mtp_ple() -> None:
    mod = _load_module("inspect_gguf_header", SKILL_DIR / "scripts" / "inspect_gguf_header.py")

    target_meta = {
        "general.architecture": "qwen4exp",
        "qwen4exp.embedding_length": 2048,
        "qwen4exp.block_count": 40,
        "qwen4exp.vocab_size": 151936,
    }

    ok_mmproj, errs_mmproj = mod.check_cross_repo_compat(
        target_meta, {"clip.vision.projection_dim": 2048}, "mmproj"
    )
    assert ok_mmproj is True and errs_mmproj == []

    bad_mmproj, errs_bad_mmproj = mod.check_cross_repo_compat(
        target_meta, {"clip.vision.projection_dim": 4096}, "mmproj"
    )
    assert bad_mmproj is False and len(errs_bad_mmproj) == 1

    ok_mtp, errs_mtp = mod.check_cross_repo_compat(
        target_meta,
        {
            "general.architecture": "qwen4exp",
            "qwen4exp.embedding_length": 2048,
            "qwen4exp.vocab_size": 151936,
        },
        "mtp",
    )
    assert ok_mtp is True and errs_mtp == []

    bad_mtp, errs_bad_mtp = mod.check_cross_repo_compat(
        target_meta,
        {
            "general.architecture": "qwen4exp",
            "qwen4exp.embedding_length": 4096,
            "qwen4exp.vocab_size": 151936,
        },
        "mtp",
    )
    assert bad_mtp is False and len(errs_bad_mtp) >= 1

    ok_ple, errs_ple = mod.check_cross_repo_compat(
        target_meta,
        {"general.architecture": "qwen4exp", "qwen4exp.embedding_length": 2048},
        "ple",
    )
    assert ok_ple is True and errs_ple == []

    bad_ple, errs_bad_ple = mod.check_cross_repo_compat(
        target_meta,
        {"general.architecture": "llama", "llama.embedding_length": 2048},
        "ple",
    )
    assert bad_ple is False and len(errs_bad_ple) >= 1
