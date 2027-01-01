from __future__ import annotations

from colab_llm.autotune import AutoTuneDecision, compute_autotune_decision


def test_t4_free_12gb_with_ple_uses_lazy_on_and_zero_cache_ram():
    d = compute_autotune_decision(
        system_ram_gb=12.7,
        available_ram_gb=10.5,
        vram_mb=15360,
        physical_cores=1,
        ple_size_gb=20.27,
        use_no_mmap=False,
        has_cpu_offload=True,
    )
    assert isinstance(d, AutoTuneDecision)
    assert d.lazy_mode == "on"
    assert d.cache_ram_mb == 0
    assert d.load_mode == "mmap"
    assert d.threads == 1
    assert d.threads_batch == 1


def test_t4_high_ram_51gb_with_ple_and_offload_uses_lazy_off_load_none_and_cache_ram():
    d = compute_autotune_decision(
        system_ram_gb=51.0,
        available_ram_gb=46.0,
        vram_mb=15360,
        physical_cores=4,
        ple_size_gb=20.27,
        use_no_mmap=False,
        has_cpu_offload=True,
    )
    assert d.lazy_mode == "off"
    assert d.load_mode == "none"
    assert d.cache_ram_mb == 4096
    assert d.threads == 4
    assert d.threads_batch == 4


def test_a100_80gb_167gb_ram_full_gpu_with_ple_uses_max_cache_ram():
    d = compute_autotune_decision(
        system_ram_gb=167.0,
        available_ram_gb=155.0,
        vram_mb=81920,
        physical_cores=6,
        ple_size_gb=20.27,
        use_no_mmap=False,
        has_cpu_offload=False,
    )
    assert d.lazy_mode == "off"
    assert d.load_mode is None
    assert d.cache_ram_mb == 16384
    assert d.threads == 6
    assert d.threads_batch == 6


def test_missing_ram_and_cores_falls_back_safely():
    d = compute_autotune_decision(
        system_ram_gb=None,
        available_ram_gb=None,
        vram_mb=15360,
        physical_cores=None,
        ple_size_gb=20.27,
        use_no_mmap=False,
        has_cpu_offload=False,
    )
    assert d.lazy_mode == "on"
    assert d.cache_ram_mb == 0
    assert d.load_mode == "mmap"
    assert d.threads is None
    assert d.threads_batch is None


def test_drive_use_no_mmap_forces_load_none_and_lazy_off():
    d = compute_autotune_decision(
        system_ram_gb=12.7,
        available_ram_gb=10.5,
        vram_mb=15360,
        physical_cores=None,
        ple_size_gb=20.27,
        use_no_mmap=True,
        has_cpu_offload=False,
    )
    assert d.load_mode == "none"
    assert d.lazy_mode == "off"


def test_autotune_enables_warmup_for_ptx_jit_archs():
    for arch in ("sm_75", "sm_80", "sm_90"):
        dec = compute_autotune_decision(
            system_ram_gb=51.0,
            available_ram_gb=48.0,
            physical_cores=4,
            cuda_arch=arch,
        )
        assert dec.use_warmup is True
        assert any("warmup=on" in r for r in dec.reasons)


def test_autotune_disables_warmup_for_native_sass_archs_and_unknown():
    for arch in ("sm_86", "sm_89", None):
        dec = compute_autotune_decision(
            system_ram_gb=51.0,
            available_ram_gb=48.0,
            physical_cores=4,
            cuda_arch=arch,
        )
        assert dec.use_warmup is False


def test_autotune_enables_ngram_mod_when_no_mtp():
    decision = compute_autotune_decision(
        system_ram_gb=51.0, available_ram_gb=48.0, physical_cores=4, has_mtp_draft=False
    )
    assert decision.spec_type == "ngram-mod"


def test_autotune_disables_ngram_when_mtp_present():
    decision = compute_autotune_decision(
        system_ram_gb=51.0, available_ram_gb=48.0, physical_cores=4, has_mtp_draft=True
    )
    assert decision.spec_type is None


def test_autotune_sets_cache_reuse_on_high_and_low_ram():
    high = compute_autotune_decision(system_ram_gb=51.0, available_ram_gb=48.0, physical_cores=4)
    assert high.cache_reuse == 256
    low = compute_autotune_decision(system_ram_gb=12.7, available_ram_gb=10.5, physical_cores=1)
    assert low.cache_reuse == 256


def test_autotune_sets_moe_ngram_mod_args():
    moe_gpu = compute_autotune_decision(
        system_ram_gb=51.0,
        available_ram_gb=48.0,
        physical_cores=4,
        architecture="moe",
        has_cpu_offload=False,
    )
    assert moe_gpu.spec_type == "ngram-mod"
    assert moe_gpu.spec_ngram_mod_args == (
        "--spec-ngram-mod-n-match",
        "24",
        "--spec-ngram-mod-n-min",
        "32",
        "--spec-ngram-mod-n-max",
        "64",
    )
    moe_cpu = compute_autotune_decision(
        system_ram_gb=51.0,
        available_ram_gb=48.0,
        physical_cores=4,
        architecture="moe",
        has_cpu_offload=True,
    )
    assert moe_cpu.spec_type == "ngram-mod"
    assert moe_cpu.spec_ngram_mod_args == (
        "--spec-ngram-mod-n-match",
        "24",
        "--spec-ngram-mod-n-min",
        "32",
        "--spec-ngram-mod-n-max",
        "64",
    )
    dense = compute_autotune_decision(
        system_ram_gb=51.0, available_ram_gb=48.0, physical_cores=4, architecture="dense"
    )
    assert dense.spec_type == "ngram-mod"
    assert dense.spec_ngram_mod_args == ()
    mtp = compute_autotune_decision(
        system_ram_gb=51.0,
        available_ram_gb=48.0,
        physical_cores=4,
        architecture="moe",
        has_mtp_draft=True,
    )
    assert mtp.spec_type is None
    assert mtp.spec_ngram_mod_args == ()


def test_autotune_sets_batch_and_80gb_moe_cache_from_vram():
    t4 = compute_autotune_decision(
        system_ram_gb=12.7, vram_mb=15360, architecture="moe", has_cpu_offload=True
    )
    assert t4.batch_size == 2048
    assert t4.ubatch_size == 512
    assert t4.moe_cache_mib is None

    a100_80 = compute_autotune_decision(
        system_ram_gb=167.0, vram_mb=81920, architecture="moe", has_cpu_offload=True
    )
    assert a100_80.batch_size == 4096
    assert a100_80.ubatch_size == 1024
    assert a100_80.moe_cache_mib == 2048


def test_cpu_offload_without_ple_uses_mmap_on_tight_or_unknown_ram():
    t4_tight = compute_autotune_decision(
        system_ram_gb=12.7,
        available_ram_gb=10.5,
        vram_mb=15360,
        physical_cores=1,
        ple_size_gb=0.0,
        model_size_gb=33.53,
        use_no_mmap=False,
        has_cpu_offload=True,
    )
    assert t4_tight.load_mode == "mmap"

    insufficient_for_model = compute_autotune_decision(
        system_ram_gb=36.0,
        available_ram_gb=30.0,
        vram_mb=15360,
        ple_size_gb=0.0,
        model_size_gb=33.53,
        use_no_mmap=False,
        has_cpu_offload=True,
    )
    assert insufficient_for_model.load_mode == "mmap"

    unknown_ram = compute_autotune_decision(
        system_ram_gb=None,
        available_ram_gb=None,
        vram_mb=15360,
        ple_size_gb=0.0,
        model_size_gb=None,
        use_no_mmap=False,
        has_cpu_offload=True,
    )
    assert unknown_ram.load_mode == "mmap"

    fits_in_ram = compute_autotune_decision(
        system_ram_gb=51.0,
        available_ram_gb=46.0,
        vram_mb=15360,
        ple_size_gb=0.0,
        model_size_gb=15.84,
        use_no_mmap=False,
        has_cpu_offload=True,
    )
    assert fits_in_ram.load_mode == "none"
