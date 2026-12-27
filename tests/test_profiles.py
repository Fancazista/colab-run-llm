from pathlib import Path
from typing import Any

import pytest

from colab_llm.hardware import GpuInfo
from colab_llm.profiles import (
    ResolvedProfile,
    list_available_profiles,
    load_and_validate_profile,
    resolve_engine,
    resolve_profile,
)

PROFILES_DIR = Path("profiles")


def test_all_yaml_profiles_conform_to_schema():
    schema = PROFILES_DIR / "schema.json"
    yaml_files = sorted(PROFILES_DIR.rglob("*.yaml"))
    assert len(yaml_files) == 38
    for profile_path in yaml_files:
        data = load_and_validate_profile(profile_path, schema)
        rel_slug = profile_path.relative_to(PROFILES_DIR).with_suffix("").as_posix()
        assert data["model_id"] == rel_slug
        assert "hf_repo" in data
        assert "tiers" in data


def test_list_available_profiles_returns_sorted_namespaced_slugs():
    slugs = list_available_profiles(PROFILES_DIR)
    assert slugs == [
        "abiray/qwen4-35b-a3b-uncensored-i1",
        "alesha-pro/glm-5.3-flash-abliterated-maya-m",
        "alesha-pro/hy4-flash-uncensored",
        "alesha-pro/inkling-2-mini-gsq-rco-uncensored",
        "alesha-pro/muse-glimmer-1.5-30b-uncensored-cvec",
        "alesha-pro/qwen3.8-flash-next-abliterated-gsq-rco",
        "alesha-pro/qwen3.8-flash-next-abliterated-gsq-rco-coder",
        "alesha-pro/qwen4-35b-a3b-gsq-rco-uncensored",
        "antirez/mistral-5-flash",
        "antirez/mistral-5-nano",
        "atomicchat/glm-5.4-uncensored-gsq-rco",
        "atomicchat/muse-glimmer-1.5-30b-uncensored",
        "atomicchat/qwen4-35b-a3b-uncensored",
        "bartowski/openuncensored-qwen4-35b-a3b",
        "davidau/glm-4.7-flash-heretic-neo-code",
        "davidau/inkling-2-mini-26b",
        "davidau/qwen3.5-9b-defiant-fable-heretic-mtp",
        "davidau/qwen3.8-27b-coder-mtp",
        "davidau/qwen4-35b-a3b-turbo-brilliance-200x",
        "dealignai/muse-glimmer-1.5-30b-uncensored",
        "dealignai/qwen4-35b-a3b-uncensored",
        "grokked-it/mistral-5-nano-95b-a7b-abliterated",
        "huihui-ai/deepseek-v4-flash-vision-abliterated",
        "huihui-ai/glm-5.3-flash-abliterated",
        "ista-daslab/muse-glimmer-1.5-30b-gsq-rco",
        "ista-daslab/qwen4-35b-a3b-gsq-rco",
        "kujirachan/muse-glimmer-1.5-30b-gsq-rco-chips-abliterated",
        "mradermacher/deepseek-v4-pro-qwen3.5-9b-heretic",
        "mradermacher/mistral-nemo-2407-12b-heretic",
        "mradermacher/mistral-nemo-2407-12b-heretic-i1",
        "nokeepai/mistral-5-nano-95b-a7b-unbound",
        "openuncensored/qwen4-35b-a3b",
        "oracomputing/qwen4-35b-a3b-ora",
        "orcarouter/qwen4-35b-a3b",
        "sc117/qwen4-35b-a3b-abliterated-strata",
        "sc117/qwen4-35b-a3b-abliterated-ud",
        "unsloth/medgemma-2-26b-a4b-it",
        "unsloth/medgemma-2-e4b-it",
    ]


@pytest.mark.parametrize(
    "bad_slug",
    [
        "../secret",
        "orcarouter/../secret",
        "/etc/passwd",
        r"orcarouter\qwen4-35b-a3b",
        "qwen4-35b-a3b",
        "a/b/c",
        "Orcarouter/qwen4-35b-a3b",
    ],
)
def test_resolve_profile_rejects_invalid_or_traversal_slugs(bad_slug: str):
    t4 = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
    with pytest.raises(ValueError, match="Invalid model slug"):
        resolve_profile(bad_slug, t4, "single", PROFILES_DIR)


def test_resolve_profile_missing_lists_available_profiles():
    t4 = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
    with pytest.raises(FileNotFoundError, match="orcarouter/qwen4-35b-a3b"):
        resolve_profile("unknown/nonexistent-model", t4, "single", PROFILES_DIR)


def test_resolve_profile_rejects_model_id_mismatch(tmp_path: Path):
    import shutil

    import yaml

    shutil.copy2(PROFILES_DIR / "schema.json", tmp_path / "schema.json")
    base_data = yaml.safe_load(
        (PROFILES_DIR / "davidau" / "inkling-2-mini-26b.yaml").read_text(encoding="utf-8")
    )
    base_data["model_id"] = "other/wrong-id"
    target = tmp_path / "davidau" / "inkling-2-mini-26b.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(base_data), encoding="utf-8")

    a100_80 = GpuInfo("NVIDIA A100-SXM4-80GB", 81920, "8.0", "sm_80", "a100_80gb")
    with pytest.raises(ValueError, match="does not match"):
        resolve_profile("davidau/inkling-2-mini-26b", a100_80, "single", tmp_path)


def test_qwen38_t4_parallel_raises_clear_unsupported_error():
    t4 = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
    with pytest.raises(ValueError, match="not supported"):
        resolve_profile("davidau/qwen3.8-27b-coder-mtp", t4, "parallel", PROFILES_DIR)


def test_qwen4_l4_uses_partial_moe_offload_and_expected_vram():
    l4 = GpuInfo("NVIDIA L4", 23034, "8.9", "sm_89", "l4_24gb")

    single = resolve_profile("orcarouter/qwen4-35b-a3b", l4, "single", PROFILES_DIR)
    assert isinstance(single, ResolvedProfile)
    assert single.ctx_size == 196608
    assert single.cache_type_k == "q8_0"
    assert single.cache_type_v == "q8_0"
    assert "--n-cpu-moe" in single.extra_flags and "--no-mmproj-offload" in single.extra_flags
    assert single.estimated_vram_gb == 20.5

    parallel = resolve_profile("orcarouter/qwen4-35b-a3b", l4, "parallel", PROFILES_DIR)
    assert isinstance(parallel, ResolvedProfile)
    assert parallel.parallel == 2
    assert parallel.continuous_batching is True
    assert parallel.cache_reuse == 256
    assert parallel.jinja is True
    assert "--n-cpu-moe" in parallel.extra_flags and "--no-mmproj-offload" in parallel.extra_flags
    assert parallel.estimated_vram_gb == 20.2


def test_v100_uses_flash_attn_auto():
    v100 = GpuInfo("Tesla V100-SXM2-16GB", 16384, "7.0", "sm_70", "v100_16gb")
    prof = resolve_profile("davidau/inkling-2-mini-26b", v100, "single", PROFILES_DIR)
    assert prof.flash_attn == "auto"
    assert prof.cache_reuse is None


def test_qwen4_uses_mix_quants_and_full_gpu_on_a100():
    t4 = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
    a100_40 = GpuInfo("NVIDIA A100-SXM4-40GB", 40960, "8.0", "sm_80", "a100_40gb")
    a100_80 = GpuInfo("NVIDIA A100-SXM4-80GB", 81920, "8.0", "sm_80", "a100_80gb")

    p_t4 = resolve_profile("orcarouter/qwen4-35b-a3b", t4, "single", PROFILES_DIR)
    assert p_t4.quant == "Mix-31G"
    assert p_t4.fallback_quant == "Mix-33G"
    assert "--n-cpu-moe" in p_t4.extra_flags and "--no-mmproj-offload" in p_t4.extra_flags
    assert p_t4.estimated_vram_gb == 12.2

    p_t4_par = resolve_profile("orcarouter/qwen4-35b-a3b", t4, "parallel", PROFILES_DIR)
    assert p_t4_par.cache_type_k == "q8_0"
    assert p_t4_par.cache_type_v == "q8_0"
    assert "--n-cpu-moe" in p_t4_par.extra_flags and "--no-mmproj-offload" in p_t4_par.extra_flags
    assert p_t4_par.estimated_vram_gb == 12.8

    p_a40 = resolve_profile("orcarouter/qwen4-35b-a3b", a100_40, "single", PROFILES_DIR)
    assert p_a40.quant == "Mix-33G"
    assert p_a40.fallback_quant == "Mix-31G"
    assert p_a40.ctx_size == 524288
    assert p_a40.ngl == 99
    assert p_a40.extra_flags == (
        "-b",
        "4096",
        "-ub",
        "1024",
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        "2",
    )
    assert p_a40.estimated_vram_gb == 37.0

    p_a80 = resolve_profile("orcarouter/qwen4-35b-a3b", a100_80, "single", PROFILES_DIR)
    assert p_a80.quant == "Mix-33G"
    assert p_a80.fallback_quant == "Mix-31G"
    assert p_a80.ctx_size == 1048576
    assert p_a80.ngl == 99
    assert p_a80.extra_flags == (
        "-b",
        "8192",
        "-ub",
        "2048",
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        "2",
    )


def test_inkling_profiles_across_t4_l4_and_a100():
    t4 = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
    l4 = GpuInfo("NVIDIA L4", 23034, "8.9", "sm_89", "l4_24gb")
    a100_40 = GpuInfo("NVIDIA A100-SXM4-40GB", 40960, "8.0", "sm_80", "a100_40gb")
    a100_80 = GpuInfo("NVIDIA A100-SXM4-80GB", 81920, "8.0", "sm_80", "a100_80gb")

    p_t4 = resolve_profile("davidau/inkling-2-mini-26b", t4, "single", PROFILES_DIR)
    assert p_t4.quant == "Q2_K"
    assert p_t4.ctx_size == 131072
    assert p_t4.extra_flags == ("-b", "2048", "-ub", "256")
    assert p_t4.estimated_vram_gb == 12.7

    p_t4_par = resolve_profile("davidau/inkling-2-mini-26b", t4, "parallel", PROFILES_DIR)
    assert p_t4_par.quant == "Q2_K"
    assert p_t4_par.cache_type_k == "q8_0"
    assert p_t4_par.ctx_size == 131072
    assert p_t4_par.extra_flags == ("-b", "2048", "-ub", "256")
    assert p_t4_par.estimated_vram_gb == 12.9

    p_l4 = resolve_profile("davidau/inkling-2-mini-26b", l4, "single", PROFILES_DIR)
    assert p_l4.quant == "IQ4_XS"
    assert p_l4.fallback_quant == "Q3_K_M"
    assert p_l4.ctx_size == 262144
    assert p_l4.estimated_vram_gb == 18.5

    p_l4_par = resolve_profile("davidau/inkling-2-mini-26b", l4, "parallel", PROFILES_DIR)
    assert p_l4_par.quant == "IQ4_XS"
    assert p_l4_par.cache_type_k == "q8_0"
    assert p_l4_par.ctx_size == 262144
    assert p_l4_par.estimated_vram_gb == 18.8

    p_a40 = resolve_profile("davidau/inkling-2-mini-26b", a100_40, "single", PROFILES_DIR)
    assert p_a40.quant == "Q4_K_M"
    assert p_a40.ctx_size == 1048576
    assert p_a40.extra_flags == ("-b", "4096", "-ub", "512")
    assert p_a40.estimated_vram_gb == 33.8

    p_a80 = resolve_profile("davidau/inkling-2-mini-26b", a100_80, "single", PROFILES_DIR)
    assert p_a80.quant == "Q8_0"
    assert p_a80.ctx_size == 1048576
    assert p_a80.extra_flags == ("-b", "8192", "-ub", "1024")


def test_qwen38_16gb_uses_iq3_m_and_max_mtp_filter():
    t4 = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
    l4 = GpuInfo("NVIDIA L4", 23034, "8.9", "sm_89", "l4_24gb")
    a100_40 = GpuInfo("NVIDIA A100-SXM4-40GB", 40960, "8.0", "sm_80", "a100_40gb")
    a100_80 = GpuInfo("NVIDIA A100-SXM4-80GB", 81920, "8.0", "sm_80", "a100_80gb")
    mtp_flags = ("--spec-type", "draft-mtp", "--spec-draft-n-max", "4")

    prof_t4 = resolve_profile("davidau/qwen3.8-27b-coder-mtp", t4, "single", PROFILES_DIR)
    assert prof_t4.filename_contains == "27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP"
    assert prof_t4.quant == "IQ3_M"
    assert prof_t4.ngl == 52
    assert prof_t4.ctx_size == 32768
    assert prof_t4.cache_type_k == "q4_0"
    assert prof_t4.cache_type_v == "q4_0"
    assert prof_t4.extra_flags == ("--no-mmproj-offload", "-b", "1024", "-ub", "256")
    assert prof_t4.estimated_vram_gb == 12.8

    prof_l4_single = resolve_profile("davidau/qwen3.8-27b-coder-mtp", l4, "single", PROFILES_DIR)
    assert prof_l4_single.quant == "Q4_K_M"
    assert prof_l4_single.ctx_size == 98304
    assert prof_l4_single.cache_type_k == "q4_0"
    assert prof_l4_single.cache_type_v == "q4_0"
    assert prof_l4_single.extra_flags == (
        "--no-mmproj-offload",
        *mtp_flags,
        "-b",
        "2048",
        "-ub",
        "256",
    )
    assert prof_l4_single.estimated_vram_gb == 20.2

    prof_l4_parallel = resolve_profile(
        "davidau/qwen3.8-27b-coder-mtp", l4, "parallel", PROFILES_DIR
    )
    assert prof_l4_parallel.quant == "IQ4_XS"
    assert prof_l4_parallel.ctx_size == 131072
    assert prof_l4_parallel.parallel == 2
    assert prof_l4_parallel.cache_type_k == "q4_0"
    assert prof_l4_parallel.cache_type_v == "q4_0"
    assert prof_l4_parallel.extra_flags == (
        "--no-mmproj-offload",
        "-b",
        "2048",
        "-ub",
        "256",
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        "2",
    )
    assert prof_l4_parallel.estimated_vram_gb == 19.5

    prof_a40_single = resolve_profile(
        "davidau/qwen3.8-27b-coder-mtp", a100_40, "single", PROFILES_DIR
    )
    assert prof_a40_single.quant == "Q8_0"
    assert prof_a40_single.ctx_size == 131072
    assert prof_a40_single.extra_flags == (*mtp_flags, "-b", "4096", "-ub", "1024")
    assert prof_a40_single.estimated_vram_gb == 34.0

    prof_a40_parallel = resolve_profile(
        "davidau/qwen3.8-27b-coder-mtp", a100_40, "parallel", PROFILES_DIR
    )
    assert prof_a40_parallel.quant == "Q6_K"
    assert prof_a40_parallel.ctx_size == 262144
    assert prof_a40_parallel.parallel == 2
    assert prof_a40_parallel.extra_flags == (*mtp_flags, "-b", "4096", "-ub", "1024")
    assert prof_a40_parallel.estimated_vram_gb == 33.0

    prof_a80_single = resolve_profile(
        "davidau/qwen3.8-27b-coder-mtp", a100_80, "single", PROFILES_DIR
    )
    assert prof_a80_single.quant == "Q8_0"
    assert prof_a80_single.ctx_size == 262144
    assert prof_a80_single.extra_flags == (*mtp_flags, "-b", "8192", "-ub", "2048")
    assert prof_a80_single.mmproj_filename == "mmproj-F16.gguf"


def test_profile_mmproj_filename_schema_and_resolution(tmp_path: Path):
    import shutil

    import yaml

    shutil.copy2(PROFILES_DIR / "schema.json", tmp_path / "schema.json")
    base_data = yaml.safe_load(
        (PROFILES_DIR / "davidau" / "inkling-2-mini-26b.yaml").read_text(encoding="utf-8")
    )
    owner_dir = tmp_path / "demo"
    owner_dir.mkdir(parents=True, exist_ok=True)
    base_data["model_id"] = "demo/vision-model"
    base_data["mmproj_filename"] = "mmproj-model-bf16.gguf"
    (owner_dir / "vision-model.yaml").write_text(yaml.safe_dump(base_data), encoding="utf-8")

    a100_80 = GpuInfo("NVIDIA A100-SXM4-80GB", 81920, "8.0", "sm_80", "a100_80gb")
    prof = resolve_profile("demo/vision-model", a100_80, "single", tmp_path)
    assert prof.mmproj_filename == "mmproj-model-bf16.gguf"

    base_data["model_id"] = "demo/vision-null"
    base_data["mmproj_filename"] = None
    (owner_dir / "vision-null.yaml").write_text(yaml.safe_dump(base_data), encoding="utf-8")
    prof_null = resolve_profile("demo/vision-null", a100_80, "single", tmp_path)
    assert prof_null.mmproj_filename is None


def test_glm47_flash_profile_across_tiers():
    t4 = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
    v100 = GpuInfo("Tesla V100-SXM2-16GB", 16384, "7.0", "sm_70", "v100_16gb")
    l4 = GpuInfo("NVIDIA L4", 23034, "8.9", "sm_89", "l4_24gb")
    a100_40 = GpuInfo("NVIDIA A100-SXM4-40GB", 40960, "8.0", "sm_80", "a100_40gb")
    a100_80 = GpuInfo("NVIDIA A100-SXM4-80GB", 81920, "8.0", "sm_80", "a100_80gb")

    p_t4 = resolve_profile("davidau/glm-4.7-flash-heretic-neo-code", t4, "single", PROFILES_DIR)
    assert p_t4.quant == "IQ3_M"
    assert p_t4.fallback_quant == "IQ2_M"
    assert p_t4.mmproj_filename is None
    assert p_t4.estimated_vram_gb == 12.8
    assert "--n-cpu-moe" in p_t4.extra_flags

    p_v100 = resolve_profile(
        "davidau/glm-4.7-flash-heretic-neo-code", v100, "parallel", PROFILES_DIR
    )
    assert p_v100.quant == "IQ2_M"
    assert p_v100.flash_attn == "auto"
    assert p_v100.parallel == 2

    p_l4 = resolve_profile("davidau/glm-4.7-flash-heretic-neo-code", l4, "single", PROFILES_DIR)
    assert p_l4.quant == "Q4_K_M"
    assert p_l4.ctx_size == 65536
    assert p_l4.estimated_vram_gb == 20.2

    p_a40 = resolve_profile(
        "davidau/glm-4.7-flash-heretic-neo-code", a100_40, "parallel", PROFILES_DIR
    )
    assert p_a40.quant == "Q8_0"
    assert p_a40.ctx_size == 202752

    p_a80 = resolve_profile(
        "davidau/glm-4.7-flash-heretic-neo-code", a100_80, "single", PROFILES_DIR
    )
    assert p_a80.ctx_size == 202752
    assert p_a80.cache_type_k == "f16"


def test_deepseek_v4_pro_qwen35_9b_profile_across_tiers():
    t4 = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
    l4 = GpuInfo("NVIDIA L4", 23034, "8.9", "sm_89", "l4_24gb")
    a100_40 = GpuInfo("NVIDIA A100-SXM4-40GB", 40960, "8.0", "sm_80", "a100_40gb")
    h100 = GpuInfo("NVIDIA H100 80GB HBM3", 81559, "9.0", "sm_90", "h100_80gb")

    p_t4 = resolve_profile(
        "mradermacher/deepseek-v4-pro-qwen3.5-9b-heretic", t4, "single", PROFILES_DIR
    )
    assert p_t4.quant == "Q8_0"
    assert p_t4.ctx_size == 262144
    assert p_t4.mmproj_filename == "mmproj-Q8_0.gguf"

    p_l4 = resolve_profile(
        "mradermacher/deepseek-v4-pro-qwen3.5-9b-heretic", l4, "single", PROFILES_DIR
    )
    assert p_l4.quant == "Q8_0"
    assert p_l4.ctx_size == 262144
    assert p_l4.estimated_vram_gb == 16.0

    p_a40 = resolve_profile(
        "mradermacher/deepseek-v4-pro-qwen3.5-9b-heretic", a100_40, "single", PROFILES_DIR
    )
    assert p_a40.quant == "f16"
    assert p_a40.ctx_size == 262144

    p_h100 = resolve_profile(
        "mradermacher/deepseek-v4-pro-qwen3.5-9b-heretic", h100, "parallel", PROFILES_DIR
    )
    assert p_h100.quant == "f16"
    assert p_h100.parallel == 4
    assert p_h100.cache_type_k == "f16"


@pytest.mark.parametrize(
    "slug,expected_quant,expected_ctx",
    [
        ("huihui-ai/glm-5.3-flash-abliterated", "UD-IQ1_S", 65536),
        ("huihui-ai/deepseek-v4-flash-vision-abliterated", "Q3_K", 65536),
    ],
)
def test_80gb_only_hybrid_profiles_fail_fast_on_smaller_tiers_and_parallel(
    slug: str, expected_quant: str, expected_ctx: int
):
    unsupported_gpus = [
        GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb"),
        GpuInfo("NVIDIA L4", 23034, "8.9", "sm_89", "l4_24gb"),
        GpuInfo("NVIDIA A100-SXM4-40GB", 40960, "8.0", "sm_80", "a100_40gb"),
    ]
    for gpu in unsupported_gpus:
        with pytest.raises(ValueError, match="not supported"):
            resolve_profile(slug, gpu, "single", PROFILES_DIR)

    a100_80 = GpuInfo("NVIDIA A100-SXM4-80GB", 81920, "8.0", "sm_80", "a100_80gb")
    with pytest.raises(ValueError, match="not supported"):
        resolve_profile(slug, a100_80, "parallel", PROFILES_DIR)

    prof = resolve_profile(slug, a100_80, "single", PROFILES_DIR)
    assert prof.quant == expected_quant
    assert prof.ctx_size == expected_ctx
    assert prof.mmproj_filename == "mmproj-model-bf16.gguf"
    assert "--n-cpu-moe" in prof.extra_flags


def test_glm54_uncensored_gsq_rco_80gb_only_and_no_strata():
    slug = "atomicchat/glm-5.4-uncensored-gsq-rco"
    unsupported_gpus = [
        GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb"),
        GpuInfo("Tesla V100-SXM2-16GB", 16384, "7.0", "sm_70", "v100_16gb"),
        GpuInfo("NVIDIA L4", 23034, "8.9", "sm_89", "l4_24gb"),
        GpuInfo("NVIDIA A100-SXM4-40GB", 40960, "8.0", "sm_80", "a100_40gb"),
    ]
    for gpu in unsupported_gpus:
        with pytest.raises(ValueError, match="not supported"):
            resolve_profile(slug, gpu, "single", PROFILES_DIR)

    for gpu in (
        GpuInfo("NVIDIA A100-SXM4-80GB", 81920, "8.0", "sm_80", "a100_80gb"),
        GpuInfo("NVIDIA H100 80GB HBM3", 81559, "9.0", "sm_90", "h100_80gb"),
    ):
        with pytest.raises(ValueError, match="not supported"):
            resolve_profile(slug, gpu, "parallel", PROFILES_DIR)
        prof = resolve_profile(slug, gpu, "single", PROFILES_DIR)
        assert prof.quant == "IQ1_M"
        assert prof.ctx_size == 65536
        assert prof.mmproj_filename is None
        assert prof.extra_flags == (
            "--n-cpu-moe",
            "51",
            "--moe-cache-mib",
            "2048",
            "-b",
            "4096",
            "-ub",
            "512",
        )
        with pytest.raises(ValueError, match="strata"):
            resolve_profile(slug, gpu, "single", PROFILES_DIR, engine="strata")


def test_openuncensored_qwen4_profile_across_tiers():
    t4 = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
    v100 = GpuInfo("Tesla V100-SXM2-16GB", 16384, "7.0", "sm_70", "v100_16gb")
    l4 = GpuInfo("NVIDIA L4", 23034, "8.9", "sm_89", "l4_24gb")
    a100_40 = GpuInfo("NVIDIA A100-SXM4-40GB", 40960, "8.0", "sm_80", "a100_40gb")
    a100_80 = GpuInfo("NVIDIA A100-SXM4-80GB", 81920, "8.0", "sm_80", "a100_80gb")
    h100 = GpuInfo("NVIDIA H100 80GB HBM3", 81559, "9.0", "sm_90", "h100_80gb")

    p_t4 = resolve_profile("openuncensored/qwen4-35b-a3b", t4, "single", PROFILES_DIR)
    assert p_t4.hf_repo == "OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF"
    assert p_t4.filename_contains is None
    assert p_t4.mmproj_filename == "mmproj-F16.gguf"
    assert p_t4.mtp_filename is None
    assert p_t4.quant == "Q4_K_M"
    assert p_t4.fallback_quant is None
    assert p_t4.ctx_size == 65536
    assert "--n-cpu-moe" in p_t4.extra_flags and "--no-mmproj-offload" in p_t4.extra_flags
    assert "--spec-type" not in p_t4.extra_flags
    assert p_t4.estimated_vram_gb == 12.6

    p_v100_par = resolve_profile("openuncensored/qwen4-35b-a3b", v100, "parallel", PROFILES_DIR)
    assert p_v100_par.flash_attn == "auto"
    assert p_v100_par.parallel == 2
    assert p_v100_par.mtp_filename is None
    assert (
        "--n-cpu-moe" in p_v100_par.extra_flags and "--no-mmproj-offload" in p_v100_par.extra_flags
    )
    assert p_v100_par.estimated_vram_gb == 13.8

    p_l4 = resolve_profile("openuncensored/qwen4-35b-a3b", l4, "single", PROFILES_DIR)
    assert p_l4.quant == "Q4_K_M"
    assert p_l4.ctx_size == 131072
    assert p_l4.mtp_filename == "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
    assert "--n-cpu-moe" in p_l4.extra_flags and "--no-mmproj-offload" in p_l4.extra_flags
    assert p_l4.estimated_vram_gb == 20.5

    p_l4_par = resolve_profile("openuncensored/qwen4-35b-a3b", l4, "parallel", PROFILES_DIR)
    assert p_l4_par.parallel == 2
    assert p_l4_par.mtp_filename is None
    assert "--n-cpu-moe" in p_l4_par.extra_flags and "--no-mmproj-offload" in p_l4_par.extra_flags
    assert p_l4_par.estimated_vram_gb == 20.2

    p_a40 = resolve_profile("openuncensored/qwen4-35b-a3b", a100_40, "single", PROFILES_DIR)
    assert p_a40.quant == "Q6_K"
    assert p_a40.fallback_quant == "Q4_K_M"
    assert p_a40.ctx_size == 524288
    assert p_a40.mtp_filename == "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf"
    assert p_a40.extra_flags == (
        "-b",
        "4096",
        "-ub",
        "1024",
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        "3",
    )
    assert p_a40.estimated_vram_gb == 37.0

    p_a40_par = resolve_profile("openuncensored/qwen4-35b-a3b", a100_40, "parallel", PROFILES_DIR)
    assert p_a40_par.mtp_filename == "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf"
    assert p_a40_par.extra_flags == (
        "-b",
        "4096",
        "-ub",
        "1024",
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        "2",
    )
    assert p_a40_par.estimated_vram_gb == 34.8

    p_a80 = resolve_profile("openuncensored/qwen4-35b-a3b", a100_80, "single", PROFILES_DIR)
    assert p_a80.quant == "Q8_0"
    assert p_a80.fallback_quant == "Q6_K"
    assert p_a80.ctx_size == 1048576
    assert p_a80.cache_type_k == "f16"
    assert p_a80.cache_type_v == "f16"
    assert p_a80.mtp_filename == "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf"
    assert p_a80.extra_flags == (
        "-b",
        "8192",
        "-ub",
        "2048",
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        "3",
    )
    assert p_a80.estimated_vram_gb == 60.7

    p_h100_par = resolve_profile("openuncensored/qwen4-35b-a3b", h100, "parallel", PROFILES_DIR)
    assert p_h100_par.quant == "Q8_0"
    assert p_h100_par.parallel == 4
    assert p_h100_par.cache_type_k == "q8_0"
    assert p_h100_par.mtp_filename == "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf"
    assert p_h100_par.extra_flags == (
        "-b",
        "8192",
        "-ub",
        "2048",
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        "2",
    )
    assert p_h100_par.estimated_vram_gb == 51.2


def test_profile_mtp_filename_schema_and_resolution(tmp_path: Path):
    import shutil

    import yaml

    shutil.copy2(PROFILES_DIR / "schema.json", tmp_path / "schema.json")
    base_data = yaml.safe_load(
        (PROFILES_DIR / "davidau" / "inkling-2-mini-26b.yaml").read_text(encoding="utf-8")
    )
    owner_dir = tmp_path / "demo"
    owner_dir.mkdir(parents=True, exist_ok=True)
    base_data["model_id"] = "demo/mtp-model"
    base_data["tiers"]["a100_80gb"]["single"]["mtp_filename"] = "mtp-model-Q8_0.gguf"
    base_data["tiers"]["a100_80gb"]["parallel"]["mtp_filename"] = None
    base_data["tiers"]["a100_40gb"]["single"].pop("mtp_filename", None)
    (owner_dir / "mtp-model.yaml").write_text(yaml.safe_dump(base_data), encoding="utf-8")

    a100_80 = GpuInfo("NVIDIA A100-SXM4-80GB", 81920, "8.0", "sm_80", "a100_80gb")
    a100_40 = GpuInfo("NVIDIA A100-SXM4-40GB", 40960, "8.0", "sm_80", "a100_40gb")

    prof_str = resolve_profile("demo/mtp-model", a100_80, "single", tmp_path)
    assert prof_str.mtp_filename == "mtp-model-Q8_0.gguf"

    prof_null = resolve_profile("demo/mtp-model", a100_80, "parallel", tmp_path)
    assert prof_null.mtp_filename is None

    prof_omitted = resolve_profile("demo/mtp-model", a100_40, "single", tmp_path)
    assert prof_omitted.mtp_filename is None


def test_resolve_profile_defaults_reasoning_and_vision() -> None:
    from colab_llm.hardware import GpuInfo
    from colab_llm.profiles import resolve_profile

    profiles_dir = Path("profiles")
    l4 = GpuInfo(name="NVIDIA L4", vram_mb=23034, tier="l4_24gb", compute_cap="8.9", cuda_arch="89")

    qwen4 = resolve_profile("openuncensored/qwen4-35b-a3b", l4, "single", profiles_dir)
    assert qwen4.has_vision is True
    assert qwen4.reasoning_supported is True
    assert qwen4.reasoning_thinking_format == "openai"
    assert qwen4.reasoning_level_map == {"off": "none", "minimal": None}
    assert qwen4.reasoning_budget_field == "thinking_budget_tokens"
    assert qwen4.sampling_by_thinking_level == {}

    glm47 = resolve_profile("davidau/glm-4.7-flash-heretic-neo-code", l4, "single", profiles_dir)
    assert glm47.has_vision is False
    assert glm47.reasoning_supported is True


def test_schema_accepts_explicit_reasoning_and_sampling_by_thinking_level(tmp_path: Path) -> None:
    import shutil

    import yaml

    from colab_llm.hardware import GpuInfo
    from colab_llm.profiles import resolve_profile

    shutil.copy2(Path("profiles/schema.json"), tmp_path / "schema.json")
    base_data = yaml.safe_load(
        Path("profiles/davidau/glm-4.7-flash-heretic-neo-code.yaml").read_text(encoding="utf-8")
    )
    base_data["model_id"] = "test/custom-model"
    base_data["reasoning"] = {
        "supported": False,
        "thinking_format": "openai",
        "level_map": {"off": "none"},
        "budget_field": None,
    }
    base_data["sampling_by_thinking_level"] = {
        "off": {"temperature": 0.7, "top_p": 0.8},
    }
    target = tmp_path / "test" / "custom-model.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(base_data, sort_keys=False), encoding="utf-8")

    l4 = GpuInfo(name="NVIDIA L4", vram_mb=23034, tier="l4_24gb", compute_cap="8.9", cuda_arch="89")
    resolved = resolve_profile("test/custom-model", l4, "single", tmp_path)
    assert resolved.reasoning_supported is False
    assert resolved.reasoning_level_map == {"off": "none"}
    assert resolved.reasoning_budget_field is None
    assert resolved.sampling_by_thinking_level == {"off": {"temperature": 0.7, "top_p": 0.8}}


def test_schema_and_resolve_profile_cross_repo_aux_and_ple(tmp_path: Path) -> None:
    import shutil

    import yaml

    from colab_llm.hardware import GpuInfo
    from colab_llm.profiles import resolve_profile

    shutil.copy2(Path("profiles/schema.json"), tmp_path / "schema.json")
    base_data = yaml.safe_load(
        Path("profiles/davidau/glm-4.7-flash-heretic-neo-code.yaml").read_text(encoding="utf-8")
    )
    base_data["model_id"] = "test/cross-repo-model"
    base_data["mmproj_filename"] = "mmproj-F16.gguf"
    base_data["mmproj_repo"] = "unsloth/Qwen4-35B-A3B-GGUF"
    base_data["ple_filename"] = "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
    base_data["ple_repo"] = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
    base_data["tiers"]["l4_24gb"]["single"]["mtp_filename"] = "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"
    base_data["tiers"]["l4_24gb"]["single"]["mtp_repo"] = "unsloth/Qwen4-35B-A3B-GGUF"

    target = tmp_path / "test" / "cross-repo-model.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(base_data, sort_keys=False), encoding="utf-8")

    l4 = GpuInfo(name="NVIDIA L4", vram_mb=23034, tier="l4_24gb", compute_cap="8.9", cuda_arch="89")
    resolved = resolve_profile("test/cross-repo-model", l4, "single", tmp_path)
    assert resolved.mmproj_filename == "mmproj-F16.gguf"
    assert resolved.effective_mmproj_repo == "unsloth/Qwen4-35B-A3B-GGUF"
    assert resolved.mtp_filename == "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"
    assert resolved.effective_mtp_repo == "unsloth/Qwen4-35B-A3B-GGUF"
    assert resolved.ple_filename == "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
    assert resolved.effective_ple_repo == "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"


def test_profiles_do_not_hardcode_autotuned_flags():
    import yaml

    forbidden = {"--lazy-mode", "--cache-ram", "--load-mode"}
    for path in sorted(Path("profiles").glob("*/*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        for tier, modes in (data.get("tiers") or {}).items():
            for mode_name, mode_cfg in (modes or {}).items():
                flags = mode_cfg.get("extra_flags") or []
                found = [
                    f for f in flags if any(f == x or f.startswith(f"{x}=") for x in forbidden)
                ]
                assert not found, f"{path} {tier}.{mode_name} hardcodes {found}"


def test_resolve_profile_with_control_vector(tmp_path: Path) -> None:
    import shutil

    import yaml

    shutil.copy2(PROFILES_DIR / "schema.json", tmp_path / "schema.json")
    base_data = yaml.safe_load(
        (PROFILES_DIR / "davidau" / "glm-4.7-flash-heretic-neo-code.yaml").read_text(
            encoding="utf-8"
        )
    )
    base_data["model_id"] = "test/cvec-model"
    base_data["control_vector_filename"] = "qwen4-35b-a3b-cvec-nht.gguf"
    base_data["control_vector_scale"] = 1.0
    base_data["control_vector_layer_range"] = [1, 39]

    target = tmp_path / "test" / "cvec-model.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(base_data, sort_keys=False), encoding="utf-8")

    l4 = GpuInfo(name="NVIDIA L4", vram_mb=23034, tier="l4_24gb", compute_cap="8.9", cuda_arch="89")
    resolved = resolve_profile("test/cvec-model", l4, "single", tmp_path)
    assert resolved.has_control_vector is True
    assert resolved.control_vector_filename == "qwen4-35b-a3b-cvec-nht.gguf"
    assert resolved.effective_control_vector_repo == resolved.hf_repo
    assert resolved.control_vector_scale == 1.0
    assert resolved.control_vector_layer_range == (1, 39)


def test_resolve_profile_control_vector_cross_repo(tmp_path: Path) -> None:
    import shutil

    import yaml

    shutil.copy2(PROFILES_DIR / "schema.json", tmp_path / "schema.json")
    base_data = yaml.safe_load(
        (PROFILES_DIR / "davidau" / "glm-4.7-flash-heretic-neo-code.yaml").read_text(
            encoding="utf-8"
        )
    )
    base_data["model_id"] = "test/cvec-cross-repo"
    base_data["control_vector_filename"] = "custom-cvec.gguf"
    base_data["control_vector_repo"] = "alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF"

    target = tmp_path / "test" / "cvec-cross-repo.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(base_data, sort_keys=False), encoding="utf-8")

    l4 = GpuInfo(name="NVIDIA L4", vram_mb=23034, tier="l4_24gb", compute_cap="8.9", cuda_arch="89")
    resolved = resolve_profile("test/cvec-cross-repo", l4, "single", tmp_path)
    assert resolved.has_control_vector is True
    assert (
        resolved.effective_control_vector_repo == "alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF"
    )
    assert resolved.control_vector_scale is None
    assert resolved.control_vector_layer_range is None


def test_resolve_profile_invalid_control_vector_layer_range_order(tmp_path: Path) -> None:
    import shutil

    import yaml

    shutil.copy2(PROFILES_DIR / "schema.json", tmp_path / "schema.json")
    base_data = yaml.safe_load(
        (PROFILES_DIR / "davidau" / "glm-4.7-flash-heretic-neo-code.yaml").read_text(
            encoding="utf-8"
        )
    )
    base_data["model_id"] = "test/cvec-bad-range"
    base_data["control_vector_filename"] = "cvec.gguf"
    base_data["control_vector_layer_range"] = [39, 1]

    target = tmp_path / "test" / "cvec-bad-range.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(base_data, sort_keys=False), encoding="utf-8")

    l4 = GpuInfo(name="NVIDIA L4", vram_mb=23034, tier="l4_24gb", compute_cap="8.9", cuda_arch="89")
    with pytest.raises(ValueError, match="control_vector_layer_range"):
        resolve_profile("test/cvec-bad-range", l4, "single", tmp_path)


@pytest.mark.parametrize("bad_range", [[0, 39], [1], [1, 2, 3]])
def test_schema_rejects_invalid_control_vector_layer_range(
    tmp_path: Path, bad_range: list[int]
) -> None:
    import shutil

    import jsonschema
    import yaml

    shutil.copy2(PROFILES_DIR / "schema.json", tmp_path / "schema.json")
    base_data = yaml.safe_load(
        (PROFILES_DIR / "davidau" / "glm-4.7-flash-heretic-neo-code.yaml").read_text(
            encoding="utf-8"
        )
    )
    base_data["model_id"] = "test/cvec-schema-err"
    base_data["control_vector_filename"] = "cvec.gguf"
    base_data["control_vector_layer_range"] = bad_range

    target = tmp_path / "test" / "cvec-schema-err.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(base_data, sort_keys=False), encoding="utf-8")

    with pytest.raises(jsonschema.ValidationError):
        load_and_validate_profile(target, tmp_path / "schema.json")


def test_resolve_engine_auto_and_explicit() -> None:
    t4 = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
    assert (
        resolve_engine("ista-daslab/qwen4-35b-a3b-gsq-rco", t4, "single", PROFILES_DIR, "auto")
        == "strata"
    )
    assert (
        resolve_engine("ista-daslab/qwen4-35b-a3b-gsq-rco", t4, "single", PROFILES_DIR, "llama.cpp")
        == "llama.cpp"
    )
    assert (
        resolve_engine("unsloth/medgemma-2-e4b-it", t4, "single", PROFILES_DIR, "auto")
        == "llama.cpp"
    )
    bad_engine: Any = "bad"
    with pytest.raises(ValueError, match="ENGINE must be"):
        resolve_engine("unsloth/medgemma-2-e4b-it", t4, "single", PROFILES_DIR, bad_engine)


def test_build_runtime_config_returns_non_secret_metadata() -> None:
    from colab_llm.profiles import build_runtime_config

    t4 = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
    prof = resolve_profile("unsloth/medgemma-2-e4b-it", t4, "single", PROFILES_DIR)
    cfg = build_runtime_config(
        prof,
        engine="llama.cpp",
        gpu_tier=t4.tier,
        mode="single",
        base_url="https://llm.example.com/",
        chat_ui_enabled=False,
    )
    assert cfg["schema_version"] == 1
    assert cfg["status"] == "ready"
    assert cfg["base_url"] == "https://llm.example.com"
    assert cfg["openai_base_url"] == "https://llm.example.com/v1"
    assert cfg["model"] == prof.model_id
    assert cfg["engine"] == "llama.cpp"
    assert cfg["gpu_tier"] == "t4_16gb"
    assert cfg["mode"] == "single"
    assert cfg["context_window"] == prof.ctx_per_slot
    assert cfg["parallel"] == prof.parallel
    assert cfg["chat_ui_enabled"] is False
    assert set(cfg["reasoning"].keys()) == {
        "supported",
        "thinking_format",
        "level_map",
        "budget_field",
        "sampling_by_thinking_level",
    }
    assert "api_key" not in cfg
    assert "hf_token" not in cfg
    assert "cf_tunnel_token" not in cfg


def test_resolve_effective_vision_respects_toggle_strata_and_runtime() -> None:
    from colab_llm.profiles import build_runtime_config, resolve_effective_vision

    assert (
        resolve_effective_vision(has_mmproj=True, engine="llama.cpp", strata_vision=False) is True
    )
    assert resolve_effective_vision(has_mmproj=True, engine="strata", strata_vision=False) is False
    assert (
        resolve_effective_vision(
            has_mmproj=True, engine="strata", strata_vision=None, enable_vision=False
        )
        is False
    )
    assert (
        resolve_effective_vision(
            has_mmproj=True, engine="strata", strata_vision=True, runtime_vision=False
        )
        is False
    )

    l4 = GpuInfo("NVIDIA L4", 23034, "8.9", "sm_89", "l4_24gb")
    profile = resolve_profile(
        "sc117/qwen4-35b-a3b-abliterated-ud", l4, "single", PROFILES_DIR, engine="strata"
    )
    assert profile.has_vision is True
    assert profile.effective_vision("strata", enable_vision=True) is False
    cfg = build_runtime_config(
        profile,
        engine="strata",
        gpu_tier="l4_24gb",
        mode="single",
        base_url="https://example.trycloudflare.com",
        chat_ui_enabled=True,
        enable_vision=True,
    )
    assert cfg["vision"] is False


def test_strata_glimmer_profiles_and_kv_schema() -> None:
    import json

    from colab_llm.profiles import resolve_engine

    schema = json.loads((PROFILES_DIR / "schema.json").read_text(encoding="utf-8"))
    mode_def = schema["$defs"]["strataModeConfig"]["oneOf"][1]
    kv_values = mode_def["properties"]["kv"]["enum"]
    for val in ("auto", "q8_0", "bf16", "q4_0", "int8"):
        assert val in kv_values

    t4 = GpuInfo("NVIDIA Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
    l4 = GpuInfo("NVIDIA L4", 23034, "8.9", "sm_89", "l4_24gb")

    for slug, expected_prefix in (
        ("ista-daslab/muse-glimmer-1.5-30b-gsq-rco", "GSQ-RCO-"),
        ("kujirachan/muse-glimmer-1.5-30b-gsq-rco-chips-abliterated", "GSQ-RCO-CHiPS-"),
    ):
        assert resolve_engine(slug, t4, "single", PROFILES_DIR, "auto") == "strata"
        p_t4 = resolve_profile(slug, t4, "single", PROFILES_DIR, engine="strata")
        assert p_t4.strata is not None
        assert p_t4.strata.family == "glimmer"
        assert p_t4.strata.build == f"{expected_prefix}IQ2_XS"
        assert p_t4.strata.kv == "q4_0"
        assert p_t4.strata.mtp == "auto"
        assert p_t4.mtp_filename is None

        p_t4_par = resolve_profile(slug, t4, "parallel", PROFILES_DIR, engine="strata")
        assert p_t4_par.strata is not None
        assert p_t4_par.strata.mtp == "off"
        assert p_t4_par.parallel == 2

        p_l4 = resolve_profile(slug, l4, "single", PROFILES_DIR, engine="strata")
        assert p_l4.strata is not None
        assert p_l4.strata.build == f"{expected_prefix}IQ3_S"
        assert p_l4.strata.kv == "q8_0"

    assert (
        resolve_engine(
            "alesha-pro/muse-glimmer-1.5-30b-uncensored-cvec", t4, "single", PROFILES_DIR, "auto"
        )
        == "llama.cpp"
    )
