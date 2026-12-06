from pathlib import Path

import pytest

from colab_llm.hardware import GpuInfo
from colab_llm.profiles import ResolvedProfile, load_and_validate_profile, resolve_profile

PROFILES_DIR = Path("profiles")


def test_all_yaml_profiles_conform_to_schema():
    schema = PROFILES_DIR / "schema.json"
    yaml_files = sorted(PROFILES_DIR.glob("*.yaml"))
    assert len(yaml_files) == 3
    for profile_path in yaml_files:
        data = load_and_validate_profile(profile_path, schema)
        assert "hf_repo" in data
        assert "tiers" in data


def test_qwen38_t4_parallel_raises_clear_unsupported_error():
    t4 = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
    with pytest.raises(ValueError, match="not supported"):
        resolve_profile("qwen3.8-27b-coder-mtp", t4, "parallel", PROFILES_DIR)


def test_qwen4_l4_uses_partial_moe_offload_and_expected_vram():
    l4 = GpuInfo("NVIDIA L4", 23034, "8.9", "sm_89", "l4_24gb")

    single = resolve_profile("qwen4-35b-a3b", l4, "single", PROFILES_DIR)
    assert isinstance(single, ResolvedProfile)
    assert single.ctx_size == 196608
    assert single.cache_type_k == "q8_0"
    assert single.cache_type_v == "q8_0"
    assert single.extra_flags == (
        "-ot",
        r"blk\.3[8-9]\.ffn_.*_exps.=CPU",
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        "3",
    )
    assert single.estimated_vram_gb == 20.5

    parallel = resolve_profile("qwen4-35b-a3b", l4, "parallel", PROFILES_DIR)
    assert isinstance(parallel, ResolvedProfile)
    assert parallel.parallel == 2
    assert parallel.continuous_batching is True
    assert parallel.cache_reuse == 256
    assert parallel.jinja is True
    assert parallel.extra_flags == ("-ot", r"blk\.3[6-9]\.ffn_.*_exps.=CPU")
    assert parallel.estimated_vram_gb == 20.2


def test_v100_uses_flash_attn_auto():
    v100 = GpuInfo("Tesla V100-SXM2-16GB", 16384, "7.0", "sm_70", "v100_16gb")
    prof = resolve_profile("inkling-2-mini-26b", v100, "single", PROFILES_DIR)
    assert prof.flash_attn == "auto"
    assert prof.cache_reuse is None


def test_qwen4_uses_mix_quants_and_full_gpu_on_a100():
    t4 = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
    a100_40 = GpuInfo("NVIDIA A100-SXM4-40GB", 40960, "8.0", "sm_80", "a100_40gb")
    a100_80 = GpuInfo("NVIDIA A100-SXM4-80GB", 81920, "8.0", "sm_80", "a100_80gb")

    p_t4 = resolve_profile("qwen4-35b-a3b", t4, "single", PROFILES_DIR)
    assert p_t4.quant == "Mix-31G"
    assert p_t4.fallback_quant == "Mix-33G"
    assert p_t4.extra_flags == (
        "-ot",
        r"blk\.(2[0-9]|3[0-9])\.ffn_.*_exps.=CPU",
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        "3",
    )
    assert p_t4.estimated_vram_gb == 12.2

    p_t4_par = resolve_profile("qwen4-35b-a3b", t4, "parallel", PROFILES_DIR)
    assert p_t4_par.cache_type_k == "q8_0"
    assert p_t4_par.cache_type_v == "q8_0"
    assert p_t4_par.extra_flags == ("-ot", r"blk\.(2[2-9]|3[0-9])\.ffn_.*_exps.=CPU")
    assert p_t4_par.estimated_vram_gb == 12.8

    p_a40 = resolve_profile("qwen4-35b-a3b", a100_40, "single", PROFILES_DIR)
    assert p_a40.quant == "Mix-33G"
    assert p_a40.fallback_quant == "Mix-31G"
    assert p_a40.ctx_size == 262144
    assert p_a40.ngl == 99
    assert p_a40.extra_flags == ("-b", "4096", "-ub", "1024", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3")
    assert p_a40.estimated_vram_gb == 34.5

    p_a80 = resolve_profile("qwen4-35b-a3b", a100_80, "single", PROFILES_DIR)
    assert p_a80.quant == "Mix-33G"
    assert p_a80.fallback_quant == "Mix-31G"
    assert p_a80.ctx_size == 524288
    assert p_a80.ngl == 99
    assert p_a80.extra_flags == ("-b", "4096", "-ub", "1024", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3")


def test_inkling_profiles_across_t4_l4_and_a100():
    t4 = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
    l4 = GpuInfo("NVIDIA L4", 23034, "8.9", "sm_89", "l4_24gb")
    a100_40 = GpuInfo("NVIDIA A100-SXM4-40GB", 40960, "8.0", "sm_80", "a100_40gb")
    a100_80 = GpuInfo("NVIDIA A100-SXM4-80GB", 81920, "8.0", "sm_80", "a100_80gb")

    p_t4 = resolve_profile("inkling-2-mini-26b", t4, "single", PROFILES_DIR)
    assert p_t4.quant == "Q4_K_M"
    assert p_t4.extra_flags == ("-ot", r"blk\.(1[8-9]|2[0-3])\.ffn_.*_exps.=CPU")
    assert p_t4.estimated_vram_gb == 12.8

    p_t4_par = resolve_profile("inkling-2-mini-26b", t4, "parallel", PROFILES_DIR)
    assert p_t4_par.quant == "IQ4_XS"
    assert p_t4_par.cache_type_k == "q8_0"
    assert p_t4_par.extra_flags == ("-ot", r"blk\.2[0-3]\.ffn_.*_exps.=CPU")
    assert p_t4_par.estimated_vram_gb == 12.6

    p_l4 = resolve_profile("inkling-2-mini-26b", l4, "single", PROFILES_DIR)
    assert p_l4.quant == "Q5_K_M"
    assert p_l4.fallback_quant == "Q4_K_M"
    assert p_l4.ctx_size == 131072
    assert p_l4.estimated_vram_gb == 20.5

    p_l4_par = resolve_profile("inkling-2-mini-26b", l4, "parallel", PROFILES_DIR)
    assert p_l4_par.quant == "Q4_K_M"
    assert p_l4_par.cache_type_k == "q8_0"
    assert p_l4_par.ctx_size == 131072
    assert p_l4_par.estimated_vram_gb == 18.5

    p_a40 = resolve_profile("inkling-2-mini-26b", a100_40, "single", PROFILES_DIR)
    assert p_a40.quant == "Q8_0"
    assert p_a40.ctx_size == 262144
    assert p_a40.extra_flags == ("-b", "4096", "-ub", "1024")
    assert p_a40.estimated_vram_gb == 29.5

    p_a80 = resolve_profile("inkling-2-mini-26b", a100_80, "single", PROFILES_DIR)
    assert p_a80.quant == "Q8_0"
    assert p_a80.ctx_size == 524288
    assert p_a80.extra_flags == ("-b", "4096", "-ub", "1024")


def test_qwen38_16gb_uses_iq3_m_and_max_mtp_filter():
    t4 = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
    l4 = GpuInfo("NVIDIA L4", 23034, "8.9", "sm_89", "l4_24gb")
    a100_40 = GpuInfo("NVIDIA A100-SXM4-40GB", 40960, "8.0", "sm_80", "a100_40gb")
    a100_80 = GpuInfo("NVIDIA A100-SXM4-80GB", 81920, "8.0", "sm_80", "a100_80gb")
    mtp_flags = ("--spec-type", "draft-mtp", "--spec-draft-n-max", "4")

    prof_t4 = resolve_profile("qwen3.8-27b-coder-mtp", t4, "single", PROFILES_DIR)
    assert prof_t4.filename_contains == "27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP"
    assert prof_t4.quant == "IQ3_M"
    assert prof_t4.ngl == 52
    assert prof_t4.ctx_size == 32768
    assert prof_t4.cache_type_k == "q4_0"
    assert prof_t4.cache_type_v == "q4_0"
    assert prof_t4.extra_flags == mtp_flags
    assert prof_t4.estimated_vram_gb == 12.8

    prof_l4_single = resolve_profile("qwen3.8-27b-coder-mtp", l4, "single", PROFILES_DIR)
    assert prof_l4_single.quant == "Q4_K_M"
    assert prof_l4_single.ctx_size == 65536
    assert prof_l4_single.cache_type_k == "q8_0"
    assert prof_l4_single.cache_type_v == "q8_0"
    assert prof_l4_single.extra_flags == mtp_flags
    assert prof_l4_single.estimated_vram_gb == 20.6

    prof_l4_parallel = resolve_profile("qwen3.8-27b-coder-mtp", l4, "parallel", PROFILES_DIR)
    assert prof_l4_parallel.quant == "IQ4_XS"
    assert prof_l4_parallel.ctx_size == 131072
    assert prof_l4_parallel.parallel == 2
    assert prof_l4_parallel.cache_type_k == "q4_0"
    assert prof_l4_parallel.cache_type_v == "q4_0"
    assert prof_l4_parallel.extra_flags == mtp_flags
    assert prof_l4_parallel.estimated_vram_gb == 19.5

    prof_a40_single = resolve_profile("qwen3.8-27b-coder-mtp", a100_40, "single", PROFILES_DIR)
    assert prof_a40_single.quant == "Q8_0"
    assert prof_a40_single.ctx_size == 131072
    assert prof_a40_single.extra_flags == (*mtp_flags, "-b", "4096", "-ub", "1024")
    assert prof_a40_single.estimated_vram_gb == 34.0

    prof_a40_parallel = resolve_profile("qwen3.8-27b-coder-mtp", a100_40, "parallel", PROFILES_DIR)
    assert prof_a40_parallel.quant == "Q6_K"
    assert prof_a40_parallel.ctx_size == 262144
    assert prof_a40_parallel.parallel == 2
    assert prof_a40_parallel.extra_flags == (*mtp_flags, "-b", "4096", "-ub", "1024")
    assert prof_a40_parallel.estimated_vram_gb == 33.0

    prof_a80_single = resolve_profile("qwen3.8-27b-coder-mtp", a100_80, "single", PROFILES_DIR)
    assert prof_a80_single.quant == "Q8_0"
    assert prof_a80_single.ctx_size == 262144
    assert prof_a80_single.extra_flags == (*mtp_flags, "-b", "4096", "-ub", "1024")
