"""Pure runtime auto-tuning decision engine for llama-server."""

from __future__ import annotations

from dataclasses import dataclass

PREBUILT_NATIVE_SASS_ARCHS: frozenset[str] = frozenset({"sm_86", "sm_89"})


@dataclass(frozen=True)
class AutoTuneDecision:
    """Computed runtime flags and diagnostics for llama-server."""

    lazy_mode: str | None
    cache_ram_mb: int | None
    load_mode: str | None
    threads: int | None
    threads_batch: int | None
    should_prewarm_ple: bool
    use_warmup: bool = False
    spec_type: str | None = None
    spec_ngram_mod_args: tuple[str, ...] = ()
    cache_reuse: int | None = None
    batch_size: int | None = None
    ubatch_size: int | None = None
    moe_cache_mib: int | None = None
    reasons: tuple[str, ...] = ()


def compute_autotune_decision(
    *,
    system_ram_gb: float | None,
    available_ram_gb: float | None = None,
    vram_mb: int | None = None,
    physical_cores: int | None = None,
    ple_size_gb: float = 0.0,
    use_no_mmap: bool = False,
    has_cpu_offload: bool = False,
    cuda_arch: str | None = None,
    has_mtp_draft: bool = False,
    architecture: str | None = None,
) -> AutoTuneDecision:
    """Compute safe, deterministic runtime flags from detected Colab resources."""
    reasons: list[str] = []

    effective_avail_gb: float | None
    if available_ram_gb is not None:
        effective_avail_gb = available_ram_gb
    elif system_ram_gb is not None:
        effective_avail_gb = system_ram_gb * 0.85
    else:
        effective_avail_gb = None

    lazy_mode: str | None = None
    if ple_size_gb > 0.0:
        if use_no_mmap:
            lazy_mode = "off"
            reasons.append("lazy_mode=off (use_no_mmap requires non-mmap load)")
        elif effective_avail_gb is not None and effective_avail_gb >= ple_size_gb + 6.0:
            lazy_mode = "off"
            reasons.append(
                f"lazy_mode=off (avail={effective_avail_gb:.1f}GB >= ple={ple_size_gb:.1f}GB+6GB)"
            )
        else:
            lazy_mode = "on"
            reasons.append("lazy_mode=on (tight or unknown RAM)")

    load_mode: str | None = None
    if use_no_mmap:
        load_mode = "none"
        reasons.append("load_mode=none (use_no_mmap)")
    elif lazy_mode == "on":
        load_mode = "mmap"
        reasons.append("load_mode=mmap (required by lazy_mode=on)")
    elif has_cpu_offload:
        load_mode = "none"
        reasons.append("load_mode=none (cpu offload without lazy_mode=on)")

    if effective_avail_gb is None or effective_avail_gb < 20.0:
        cache_ram_mb = 0
        reasons.append("cache_ram=0 (tight or unknown RAM)")
    else:
        ple_resident_gb = ple_size_gb if lazy_mode == "off" else 0.0
        offload_overhead_gb = 6.0 if has_cpu_offload else 2.0
        residual_gb = effective_avail_gb - ple_resident_gb - offload_overhead_gb
        if residual_gb < 8.0:
            cache_ram_mb = 0
        elif residual_gb < 24.0:
            cache_ram_mb = 4096
        elif residual_gb < 48.0:
            cache_ram_mb = 8192
        else:
            cache_ram_mb = 16384
        reasons.append(f"cache_ram={cache_ram_mb} (residual={residual_gb:.1f}GB)")

    threads: int | None = None
    threads_batch: int | None = None
    if physical_cores is not None and physical_cores > 0:
        threads = max(1, physical_cores)
        threads_batch = threads
        reasons.append(f"threads={threads} (physical_cores)")

    # When lazy_mode=="off", llama-server already reads all PLE tensors eagerly into RAM;
    # prewarming OS page cache beforehand causes redundant double I/O during startup.
    should_prewarm_ple = False

    use_warmup = bool(cuda_arch is not None and cuda_arch not in PREBUILT_NATIVE_SASS_ARCHS)
    if use_warmup:
        reasons.append(f"warmup=on (ptx-jit {cuda_arch})")

    spec_type: str | None = None if has_mtp_draft else "ngram-mod"
    spec_ngram_mod_args: tuple[str, ...] = ()
    if spec_type is not None:
        reasons.append(f"spec_type={spec_type} (0-VRAM draftless)")
        if architecture == "moe":
            if has_cpu_offload:
                spec_ngram_mod_args = (
                    "--spec-ngram-mod-n-match",
                    "24",
                    "--spec-ngram-mod-n-min",
                    "32",
                    "--spec-ngram-mod-n-max",
                    "64",
                )
                reasons.append("spec_ngram_mod=moe-cpu (match=24,min=32,max=64)")
            else:
                spec_ngram_mod_args = (
                    "--spec-ngram-mod-n-match",
                    "12",
                    "--spec-ngram-mod-n-min",
                    "16",
                    "--spec-ngram-mod-n-max",
                    "64",
                )
                reasons.append("spec_ngram_mod=moe-gpu (match=12,min=16,max=64)")

    cache_reuse: int | None = 256
    reasons.append(f"cache_reuse={cache_reuse} (VRAM multi-turn KV shift)")

    batch_size: int | None = None
    ubatch_size: int | None = None
    moe_cache_mib: int | None = None
    if vram_mb is not None and vram_mb > 0:
        if vram_mb >= 22000:
            batch_size, ubatch_size = 4096, 1024
        else:
            batch_size, ubatch_size = 2048, 512
        reasons.append(f"batch={batch_size}/{ubatch_size} (vram={vram_mb}MB)")
        if architecture == "moe" and has_cpu_offload and vram_mb >= 75000:
            moe_cache_mib = 2048
            reasons.append("moe_cache_mib=2048 (80GB hybrid MoE)")

    return AutoTuneDecision(
        lazy_mode=lazy_mode,
        cache_ram_mb=cache_ram_mb,
        load_mode=load_mode,
        threads=threads,
        threads_batch=threads_batch,
        should_prewarm_ple=should_prewarm_ple,
        use_warmup=use_warmup,
        spec_type=spec_type,
        spec_ngram_mod_args=spec_ngram_mod_args,
        cache_reuse=cache_reuse,
        batch_size=batch_size,
        ubatch_size=ubatch_size,
        moe_cache_mib=moe_cache_mib,
        reasons=tuple(reasons),
    )
