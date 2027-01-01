"""Tests for engine-aware profile resolution with the optional per-tier `strata:` section."""

import shutil
from pathlib import Path

import jsonschema
import pytest
import yaml

from colab_llm.hardware import GpuInfo
from colab_llm.profiles import (
    StrataTierConfig,
    list_strata_profiles,
    load_and_validate_profile,
    resolve_engine,
    resolve_profile,
)

PROFILES_DIR = Path("profiles")
ISTA = "ista-daslab/qwen4-35b-a3b-gsq-rco"
T4 = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
L4 = GpuInfo("NVIDIA L4", 23034, "8.9", "sm_89", "l4_24gb")


def _write_ista_copy(tmp_path: Path, mutate) -> None:
    shutil.copy2(PROFILES_DIR / "schema.json", tmp_path / "schema.json")
    data = yaml.safe_load((PROFILES_DIR / f"{ISTA}.yaml").read_text(encoding="utf-8"))
    mutate(data)
    target = tmp_path / f"{ISTA}.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(data), encoding="utf-8")


def test_resolve_default_engine_unchanged_for_llama():
    default = resolve_profile(ISTA, T4, "single", PROFILES_DIR)
    explicit = resolve_profile(ISTA, T4, "single", PROFILES_DIR, engine="llama.cpp")
    assert default == explicit
    assert default.strata is None
    assert default.extra_flags == ("--no-mmproj-offload",)


def test_resolve_strata_maps_tier_fields():
    p = resolve_profile(ISTA, T4, "parallel", PROFILES_DIR, engine="strata")
    assert (p.ctx_size, p.parallel, p.quant, p.fallback_quant) == (
        131072,
        2,
        "IQ2_S",
        None,
    )
    assert p.ctx_per_slot == 65536
    assert p.strata == StrataTierConfig(
        kv="int8",
        mtp="auto",
        set_args=("STRATA_SPEC_COST=1",),
        family="qwen4-35b-a3b",
        build="GSQ-RCO-IQ2_S",
    )
    assert p.extra_flags == ()
    assert p.mtp_filename is None
    assert p.ple_filename == "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
    assert p.sampling["top_k"] == 20.0


def test_resolve_strata_without_block_lists_compatible_profiles():
    with pytest.raises(
        ValueError, match=r"cannot run on Strata.*ista-daslab/qwen4-35b-a3b-gsq-rco"
    ):
        resolve_profile(
            "davidau/glm-4.7-flash-heretic-neo-code", T4, "single", PROFILES_DIR, engine="strata"
        )


def test_resolve_strata_missing_tier_raises(tmp_path: Path):
    _write_ista_copy(tmp_path, lambda d: d["strata"]["tiers"].pop("t4_16gb"))
    with pytest.raises(ValueError, match="not defined for Strata"):
        resolve_profile(ISTA, T4, "single", tmp_path, engine="strata")


def test_resolve_strata_unsupported_mode_raises_reason(tmp_path: Path):
    def mutate(d):
        d["strata"]["tiers"]["t4_16gb"]["parallel"] = {"supported": False, "reason": "No room"}

    _write_ista_copy(tmp_path, mutate)
    with pytest.raises(ValueError, match="on Strata.*No room"):
        resolve_profile(ISTA, T4, "parallel", tmp_path, engine="strata")


def test_schema_rejects_strata_set_without_equals(tmp_path: Path):
    _write_ista_copy(
        tmp_path, lambda d: d["strata"]["tiers"]["t4_16gb"]["single"].update({"set": ["prefill"]})
    )
    with pytest.raises(jsonschema.ValidationError):
        load_and_validate_profile(tmp_path / f"{ISTA}.yaml", tmp_path / "schema.json")


def test_list_strata_profiles():
    assert list_strata_profiles(PROFILES_DIR) == [
        "alesha-pro/inkling-2-mini-gsq-rco-uncensored",
        "alesha-pro/qwen3.8-flash-next-abliterated-gsq-rco",
        "alesha-pro/qwen3.8-flash-next-abliterated-gsq-rco-coder",
        "atomicchat/muse-glimmer-1.5-30b-uncensored",
        "davidau/inkling-2-mini-26b",
        "dealignai/muse-glimmer-1.5-30b-uncensored",
        "grokked-it/mistral-5-nano-95b-a7b-abliterated",
        "ista-daslab/muse-glimmer-1.5-30b-gsq-rco",
        "ista-daslab/qwen4-35b-a3b-gsq-rco",
        "kujirachan/muse-glimmer-1.5-30b-gsq-rco-chips-abliterated",
        "nokeepai/mistral-5-nano-95b-a7b-unbound",
        "sc117/qwen4-35b-a3b-abliterated-strata",
        "sc117/qwen4-35b-a3b-abliterated-ud",
    ]


DEAD_STRATA_REMOVED = [
    "abiray/qwen4-35b-a3b-uncensored-i1",
    "atomicchat/qwen4-35b-a3b-uncensored",
    "bartowski/openuncensored-qwen4-35b-a3b",
    "davidau/qwen4-35b-a3b-turbo-brilliance-200x",
    "dealignai/qwen4-35b-a3b-uncensored",
    "openuncensored/qwen4-35b-a3b",
    "oracomputing/qwen4-35b-a3b-ora",
    "orcarouter/qwen4-35b-a3b",
]


@pytest.mark.parametrize("slug", DEAD_STRATA_REMOVED)
def test_removed_dead_strata_blocks_have_no_strata_section(slug: str):
    data = yaml.safe_load((PROFILES_DIR / f"{slug}.yaml").read_text(encoding="utf-8"))
    assert "strata" not in data
    with pytest.raises(ValueError, match=r"has no 'strata' section"):
        resolve_profile(slug, L4, "single", PROFILES_DIR, engine="strata")
    assert resolve_profile(slug, L4, "single", PROFILES_DIR).strata is None


def test_sc117_ud_strata_excludes_builds_absent_from_strata():
    data = yaml.safe_load(
        (PROFILES_DIR / "sc117/qwen4-35b-a3b-abliterated-ud.yaml").read_text(encoding="utf-8")
    )
    strata_tiers = data["strata"]["tiers"]
    unsupported = {"IQ2_XS", "Q2_K_XL", "Q3_K_XL"}
    for tier, modes in strata_tiers.items():
        for mode, cfg in modes.items():
            if not cfg.get("supported"):
                continue
            assert cfg["quant"] not in unsupported, f"{tier}.{mode} uses {cfg['quant']}"
            assert cfg.get("fallback_quant") not in unsupported, (
                f"{tier}.{mode} fallback uses {cfg.get('fallback_quant')}"
            )
    assert strata_tiers["t4_16gb"]["single"]["supported"] is False
    assert strata_tiers["v100_16gb"]["single"]["supported"] is False
    assert strata_tiers["l4_24gb"]["parallel"]["supported"] is False


def test_resolve_strata_refuses_qwen4_files_strata_cannot_identify(tmp_path: Path):
    _write_ista_copy(tmp_path, lambda d: d["strata"].pop("build_prefix"))
    with pytest.raises(
        ValueError,
        match=r"cannot identify.*Qwen4.*Strata-compatible profiles:",
    ):
        resolve_profile(ISTA, T4, "single", tmp_path, engine="strata")


def test_schema_and_resolve_strata_per_tier_sidecars(tmp_path: Path):
    def mutate(d):
        d["strata"]["tiers"]["t4_16gb"]["single"].update(
            {
                "ple_filename": "ngram/override-ple-Q4.gguf",
                "ple_repo": "other-org/ple-repo",
                "mtp_filename": "MTP/override-mtp.gguf",
                "mtp_repo": "other-org/mtp-repo",
            }
        )
        d["strata"]["tiers"]["t4_16gb"]["parallel"].update(
            {
                "ple_filename": None,
                "ple_repo": None,
                "mtp_filename": None,
                "mtp_repo": None,
            }
        )

    _write_ista_copy(tmp_path, mutate)
    single = resolve_profile(ISTA, T4, "single", tmp_path, engine="strata")
    assert single.ple_filename == "ngram/override-ple-Q4.gguf"
    assert single.effective_ple_repo == "other-org/ple-repo"
    assert single.mtp_filename == "MTP/override-mtp.gguf"
    assert single.effective_mtp_repo == "other-org/mtp-repo"

    parallel = resolve_profile(ISTA, T4, "parallel", tmp_path, engine="strata")
    assert parallel.ple_filename == "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
    assert parallel.effective_ple_repo == parallel.hf_repo
    assert parallel.mtp_filename is None
    assert parallel.mtp_repo is None


@pytest.mark.parametrize("field", ["ple_repo", "mtp_repo"])
def test_schema_rejects_invalid_strata_sidecar_repo(tmp_path: Path, field: str):
    _write_ista_copy(
        tmp_path, lambda d: d["strata"]["tiers"]["t4_16gb"]["single"].update({field: "not-a-repo"})
    )
    with pytest.raises(jsonschema.ValidationError):
        load_and_validate_profile(tmp_path / f"{ISTA}.yaml", tmp_path / "schema.json")


def test_strata_can_run_needs_a_build_only_for_qwen4():
    from colab_llm.profiles import strata_can_run

    assert not strata_can_run({"strata": {"family": "qwen4-35b-a3b", "tiers": {}}})
    assert strata_can_run({"strata": {"family": "qwen4-35b-a3b", "build_prefix": "GSQ-RCO-"}})
    assert strata_can_run({"strata": {"family": "inkling-2-mini", "tiers": {}}})
    assert not strata_can_run({})


@pytest.mark.parametrize(
    ("slug", "gpu"),
    [
        ("alesha-pro/inkling-2-mini-gsq-rco-uncensored", T4),
        (
            "alesha-pro/qwen3.8-flash-next-abliterated-gsq-rco",
            GpuInfo("NVIDIA L4", 23034, "8.9", "sm_89", "l4_24gb"),
        ),
        (
            "alesha-pro/qwen3.8-flash-next-abliterated-gsq-rco-coder",
            GpuInfo("NVIDIA L4", 23034, "8.9", "sm_89", "l4_24gb"),
        ),
    ],
)
def test_resolve_engine_auto_respects_control_vector_flag(slug: str, gpu: GpuInfo):
    assert resolve_engine(slug, gpu, "single", PROFILES_DIR, "auto") == "llama.cpp"
    assert (
        resolve_engine(slug, gpu, "single", PROFILES_DIR, "auto", enable_control_vector=True)
        == "llama.cpp"
    )
    assert (
        resolve_engine(slug, gpu, "single", PROFILES_DIR, "auto", enable_control_vector=False)
        == "strata"
    )
    assert (
        resolve_engine(slug, gpu, "single", PROFILES_DIR, "strata", enable_control_vector=True)
        == "strata"
    )


def test_resolve_engine_auto_keeps_strata_for_non_cvec_profile():
    assert (
        resolve_engine(ISTA, T4, "single", PROFILES_DIR, "auto", enable_control_vector=True)
        == "strata"
    )
    assert (
        resolve_engine(ISTA, T4, "single", PROFILES_DIR, "auto", enable_control_vector=False)
        == "strata"
    )
