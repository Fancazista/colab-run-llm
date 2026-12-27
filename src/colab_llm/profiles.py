"""YAML profile loader, schema validator, and resolver for model, GPU tier, and mode combinations."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import jsonschema
import yaml

from colab_llm.hardware import GpuInfo

Mode = Literal["single", "parallel"]
Engine = Literal["llama.cpp", "strata"]
RequestedEngine = Literal["auto", "llama.cpp", "strata"]

_MODEL_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*$")
DEFAULT_REASONING_LEVEL_MAP: dict[str, str | None] = {"off": "none", "minimal": None}


@dataclass(frozen=True)
class StrataTierConfig:
    """Strata-only launch settings for one GPU tier and mode."""

    kv: str
    mtp: str = "auto"
    tune: str = "skip"
    effort: str | None = None
    set_args: tuple[str, ...] = ()
    family: str | None = None
    build: str | None = None
    vision: bool | None = None


def resolve_effective_vision(
    *,
    has_mmproj: bool,
    engine: Engine,
    strata_vision: bool | None,
    enable_vision: bool = True,
    runtime_vision: bool | None = None,
) -> bool:
    if not enable_vision or runtime_vision is False:
        return False
    if engine == "strata" and strata_vision is not None:
        return bool(strata_vision)
    return bool(has_mmproj)


@dataclass(frozen=True)
class ResolvedProfile:
    """Resolved runtime parameters for llama-server."""

    model_id: str
    hf_repo: str
    quant: str
    fallback_quant: str | None
    ngl: int
    ctx_size: int
    parallel: int
    continuous_batching: bool
    cache_reuse: int | None
    flash_attn: str
    cache_type_k: str
    cache_type_v: str
    jinja: bool
    extra_flags: tuple[str, ...]
    sampling: dict[str, float]
    estimated_vram_gb: float
    filename_contains: str | None = None
    mmproj_filename: str | None = None
    mmproj_repo: str | None = None
    mtp_filename: str | None = None
    mtp_repo: str | None = None
    ple_filename: str | None = None
    ple_repo: str | None = None
    control_vector_filename: str | None = None
    control_vector_repo: str | None = None
    control_vector_scale: float | None = None
    control_vector_layer_range: tuple[int, int] | None = None
    architecture: str | None = None
    reasoning_supported: bool = True
    reasoning_thinking_format: str = "openai"
    reasoning_level_map: dict[str, str | None] = field(
        default_factory=lambda: dict(DEFAULT_REASONING_LEVEL_MAP)
    )
    reasoning_budget_field: str | None = "thinking_budget_tokens"
    sampling_by_thinking_level: dict[str, dict[str, float]] = field(default_factory=dict)
    strata: StrataTierConfig | None = None

    @property
    def ctx_per_slot(self) -> int:
        return self.ctx_size // self.parallel

    @property
    def has_vision(self) -> bool:
        return self.mmproj_filename is not None

    def effective_vision(
        self,
        engine: Engine,
        *,
        enable_vision: bool = True,
        runtime_vision: bool | None = None,
    ) -> bool:
        return resolve_effective_vision(
            has_mmproj=self.has_vision,
            engine=engine,
            strata_vision=self.strata.vision if self.strata is not None else None,
            enable_vision=enable_vision,
            runtime_vision=runtime_vision,
        )

    @property
    def effective_mmproj_repo(self) -> str:
        return self.mmproj_repo or self.hf_repo

    @property
    def effective_mtp_repo(self) -> str:
        return self.mtp_repo or self.hf_repo

    @property
    def effective_ple_repo(self) -> str:
        return self.ple_repo or self.hf_repo

    @property
    def has_control_vector(self) -> bool:
        return self.control_vector_filename is not None

    @property
    def effective_control_vector_repo(self) -> str:
        return self.control_vector_repo or self.hf_repo


def load_and_validate_profile(profile_path: Path, schema_path: Path) -> dict[str, Any]:
    """Load a YAML model profile and validate it against the JSON Schema."""
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    data = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    jsonschema.validate(instance=data, schema=schema)
    return data


def list_available_profiles(profiles_dir: Path) -> list[str]:
    """Recursively discover all YAML profiles and return sorted <owner>/<model> slugs."""
    if not profiles_dir.is_dir():
        return []
    slugs = [
        path.relative_to(profiles_dir).with_suffix("").as_posix()
        for path in profiles_dir.rglob("*.yaml")
        if path.is_file()
    ]
    return sorted(slugs)


# Strata accepts a Qwen4 GGUF only as one of its pinned builds matched by file name
# (Unsloth UD-* or ISTA-DASLab GSQ-RCO-*). Any other file exits with code 5
# ("not a model size Strata knows").
_STRATA_FAMILIES_NEEDING_A_BUILD = frozenset({"qwen4-35b-a3b"})


def strata_can_run(data: dict[str, Any]) -> bool:
    """Return True when the profile's strata section names files that Strata can identify."""
    strata_cfg = data.get("strata")
    if not strata_cfg:
        return False
    if strata_cfg.get("family") in _STRATA_FAMILIES_NEEDING_A_BUILD:
        return "build_prefix" in strata_cfg
    return True


def list_strata_profiles(profiles_dir: Path) -> list[str]:
    """Return sorted slugs of profiles whose strata section names files that Strata can identify."""
    return [
        slug
        for slug in list_available_profiles(profiles_dir)
        if strata_can_run(
            yaml.safe_load((profiles_dir / f"{slug}.yaml").read_text(encoding="utf-8")) or {}
        )
    ]


def _validate_model_slug(model_slug: str) -> None:
    """Validate that model_slug is a safe <owner>/<model> identifier without path traversal."""
    if (
        not model_slug
        or "\\" in model_slug
        or ".." in model_slug.split("/")
        or model_slug.startswith("/")
        or not _MODEL_SLUG_RE.fullmatch(model_slug)
    ):
        raise ValueError(
            f"Invalid model slug {model_slug!r}: expected '<owner>/<model>' "
            f"matching {_MODEL_SLUG_RE.pattern!r}"
        )


def resolve_engine(
    model_slug: str,
    gpu: GpuInfo,
    mode: Mode,
    profiles_dir: Path,
    requested_engine: RequestedEngine = "auto",
    *,
    enable_control_vector: bool = True,
) -> Engine:
    """Resolve ``auto`` to ``strata`` when the model, GPU tier, and mode support it.

    Profiles with ``control_vector_filename`` route to ``llama.cpp`` under ``auto`` when
    ``enable_control_vector`` is True. Strata supports ``--control-vector-scaled`` through
    ``--experimental-speed-projection`` for Qwen3.8-Flash-Next, but ``strata_engine.py``
    does not pass control vector flags.
    """
    if requested_engine in ("llama.cpp", "strata"):
        return requested_engine
    if requested_engine != "auto":
        raise ValueError(
            f"ENGINE must be 'auto', 'llama.cpp', or 'strata', got {requested_engine!r}"
        )
    _validate_model_slug(model_slug)
    profile_path = profiles_dir / f"{model_slug}.yaml"
    if not profile_path.is_file():
        return "llama.cpp"
    data = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not strata_can_run(data):
        return "llama.cpp"
    if enable_control_vector and data.get("control_vector_filename"):
        return "llama.cpp"
    strata_tiers = (data.get("strata") or {}).get("tiers") or {}
    tier_cfg = strata_tiers.get(gpu.tier)
    if not isinstance(tier_cfg, dict):
        return "llama.cpp"
    mode_cfg = tier_cfg.get(mode)
    if isinstance(mode_cfg, dict) and mode_cfg.get("supported", False):
        return "strata"
    return "llama.cpp"


def resolve_profile(
    model_slug: str,
    gpu: GpuInfo,
    mode: Mode,
    profiles_dir: Path,
    engine: Engine = "llama.cpp",
) -> ResolvedProfile:
    """Resolve a validated profile for the given model, GPU tier, mode, and inference engine."""
    _validate_model_slug(model_slug)
    profile_path = profiles_dir / f"{model_slug}.yaml"
    schema_path = profiles_dir / "schema.json"
    if not profile_path.exists():
        available = list_available_profiles(profiles_dir)
        hint = f" Available profiles: {', '.join(available)}" if available else ""
        raise FileNotFoundError(f"Model profile not found: {profile_path}.{hint}")

    data = load_and_validate_profile(profile_path, schema_path)
    if data["model_id"] != model_slug:
        raise ValueError(
            f"Profile model_id {data['model_id']!r} does not match requested slug {model_slug!r}"
        )
    if engine == "strata":
        return _resolve_strata(model_slug, data, gpu, mode, profiles_dir)
    tiers = data["tiers"]
    if gpu.tier not in tiers:
        raise ValueError(
            f"GPU tier {gpu.tier!r} ({gpu.name}) is not defined in profile {model_slug!r}"
        )

    mode_cfg = tiers[gpu.tier].get(mode)
    if mode_cfg is None or not mode_cfg.get("supported", False):
        reason = (mode_cfg or {}).get("reason", "Unsupported configuration")
        raise ValueError(
            f"Profile {model_slug!r} on {gpu.tier!r} in mode {mode!r} is not supported: {reason}"
        )

    return ResolvedProfile(
        quant=mode_cfg["quant"],
        fallback_quant=mode_cfg.get("fallback_quant"),
        ngl=int(mode_cfg["ngl"]),
        ctx_size=int(mode_cfg["ctx_size"]),
        parallel=int(mode_cfg["parallel"]),
        continuous_batching=bool(mode_cfg["continuous_batching"]),
        cache_reuse=mode_cfg.get("cache_reuse"),
        flash_attn=str(mode_cfg["flash_attn"]),
        cache_type_k=str(mode_cfg["cache_type_k"]),
        cache_type_v=str(mode_cfg["cache_type_v"]),
        extra_flags=tuple(mode_cfg.get("extra_flags", [])),
        estimated_vram_gb=float(mode_cfg["estimated_vram_gb"]),
        **_common_profile_fields(model_slug, data, mode_cfg),
    )


def _common_profile_fields(
    model_slug: str, data: dict[str, Any], mode_cfg: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Return ResolvedProfile fields shared across engines, with per-mode sidecar overrides."""
    reasoning_cfg = data.get("reasoning") if isinstance(data.get("reasoning"), dict) else {}
    raw_level_map = reasoning_cfg.get("level_map")
    reasoning_level_map = (
        dict(raw_level_map)
        if isinstance(raw_level_map, dict)
        else dict(DEFAULT_REASONING_LEVEL_MAP)
    )
    reasoning_budget_field = reasoning_cfg.get("budget_field", "thinking_budget_tokens")
    raw_sbtl = data.get("sampling_by_thinking_level")
    sampling_by_thinking_level: dict[str, dict[str, float]] = (
        {
            str(level): {str(k): float(v) for k, v in params.items()}
            for level, params in raw_sbtl.items()
            if isinstance(params, dict)
        }
        if isinstance(raw_sbtl, dict)
        else {}
    )

    raw_cvec_range = data.get("control_vector_layer_range")
    control_vector_layer_range: tuple[int, int] | None = None
    if raw_cvec_range is not None:
        start_layer, end_layer = int(raw_cvec_range[0]), int(raw_cvec_range[1])
        if start_layer > end_layer:
            raise ValueError(
                f"Invalid control_vector_layer_range {[start_layer, end_layer]} in "
                f"profile {model_slug!r}: start must be <= end"
            )
        control_vector_layer_range = (start_layer, end_layer)

    raw_cvec_scale = data.get("control_vector_scale")
    control_vector_scale = float(raw_cvec_scale) if raw_cvec_scale is not None else None

    return {
        "model_id": data["model_id"],
        "hf_repo": data["hf_repo"],
        "jinja": bool(data.get("jinja", True)),
        "sampling": {k: float(v) for k, v in data["sampling"].items()},
        "filename_contains": data.get("filename_contains"),
        "mmproj_filename": data.get("mmproj_filename"),
        "mmproj_repo": data.get("mmproj_repo"),
        "mtp_filename": mode_cfg.get("mtp_filename") if mode_cfg is not None else None,
        "mtp_repo": mode_cfg.get("mtp_repo") if mode_cfg is not None else None,
        "ple_filename": (mode_cfg.get("ple_filename") if mode_cfg is not None else None)
        or data.get("ple_filename"),
        "ple_repo": (mode_cfg.get("ple_repo") if mode_cfg is not None else None)
        or data.get("ple_repo"),
        "control_vector_filename": data.get("control_vector_filename"),
        "control_vector_repo": data.get("control_vector_repo"),
        "control_vector_scale": control_vector_scale,
        "control_vector_layer_range": control_vector_layer_range,
        "architecture": data.get("architecture"),
        "reasoning_supported": bool(reasoning_cfg.get("supported", True)),
        "reasoning_thinking_format": str(reasoning_cfg.get("thinking_format", "openai")),
        "reasoning_level_map": reasoning_level_map,
        "reasoning_budget_field": reasoning_budget_field,
        "sampling_by_thinking_level": sampling_by_thinking_level,
    }


def _resolve_strata(
    model_slug: str, data: dict[str, Any], gpu: GpuInfo, mode: Mode, profiles_dir: Path
) -> ResolvedProfile:
    """Map the profile's strata tier onto a ResolvedProfile. llama.cpp fields are left unused."""
    strata_cfg = data.get("strata")
    if strata_cfg is None:
        compatible = ", ".join(list_strata_profiles(profiles_dir)) or "none"
        raise ValueError(
            f"Profile {model_slug!r} has no 'strata' section, so it cannot run on Strata. "
            f"Strata-compatible profiles: {compatible}"
        )
    if not strata_can_run(data):
        compatible = ", ".join(list_strata_profiles(profiles_dir)) or "none"
        raise ValueError(
            f"Strata cannot identify the GGUF files of profile {model_slug!r}: it takes Qwen4 "
            f"models only as its own pinned builds (Unsloth UD-*, ISTA-DASLab GSQ-RCO-*), not "
            f"other makers' quants. Use ENGINE = 'llama.cpp' for this model, or one of the "
            f"Strata-compatible profiles: {compatible}"
        )
    tiers = strata_cfg["tiers"]
    if gpu.tier not in tiers:
        raise ValueError(
            f"GPU tier {gpu.tier!r} ({gpu.name}) is not defined for Strata in profile "
            f"{model_slug!r}"
        )
    mode_cfg = tiers[gpu.tier][mode]
    if not mode_cfg.get("supported", False):
        reason = mode_cfg.get("reason", "Unsupported configuration")
        raise ValueError(
            f"Profile {model_slug!r} on {gpu.tier!r} on Strata in mode {mode!r} "
            f"is not supported: {reason}"
        )
    parallel = int(mode_cfg["parallel"])
    return ResolvedProfile(
        quant=mode_cfg["quant"],
        fallback_quant=mode_cfg.get("fallback_quant"),
        ngl=0,
        ctx_size=int(mode_cfg["context"]),
        parallel=parallel,
        continuous_batching=parallel > 1,
        cache_reuse=None,
        flash_attn="auto",
        cache_type_k="f16",
        cache_type_v="f16",
        extra_flags=(),
        estimated_vram_gb=float(mode_cfg["estimated_vram_gb"]),
        strata=StrataTierConfig(
            kv=str(mode_cfg["kv"]),
            mtp=str(mode_cfg.get("mtp", "auto")),
            tune=str(mode_cfg.get("tune", "skip")),
            effort=mode_cfg.get("effort"),
            set_args=tuple(mode_cfg.get("set", [])),
            family=strata_cfg.get("family"),
            build=(
                strata_cfg["build_prefix"] + mode_cfg["quant"]
                if "build_prefix" in strata_cfg
                else None
            ),
            vision=strata_cfg.get("vision"),
        ),
        **_common_profile_fields(model_slug, data, mode_cfg),
    )


def build_runtime_config(
    profile: ResolvedProfile,
    *,
    engine: Engine,
    gpu_tier: str,
    mode: Mode,
    base_url: str,
    chat_ui_enabled: bool,
    enable_vision: bool = True,
    runtime_vision: bool | None = None,
) -> dict[str, Any]:
    """Build a JSON-safe, non-secret runtime configuration payload for /v1/colab-config."""
    clean_root = base_url.strip().rstrip("/")
    ctx_window = int(profile.ctx_per_slot)
    max_tokens = min(32768, max(1024, ctx_window // 2))
    return {
        "schema_version": 1,
        "status": "ready",
        "base_url": clean_root,
        "openai_base_url": f"{clean_root}/v1",
        "model": profile.model_id,
        "engine": engine,
        "gpu_tier": gpu_tier,
        "mode": mode,
        "context_window": ctx_window,
        "parallel": int(profile.parallel),
        "max_tokens": max_tokens,
        "vision": profile.effective_vision(
            engine,
            enable_vision=enable_vision,
            runtime_vision=runtime_vision,
        ),
        "reasoning": {
            "supported": bool(profile.reasoning_supported),
            "thinking_format": profile.reasoning_thinking_format,
            "level_map": dict(profile.reasoning_level_map),
            "budget_field": profile.reasoning_budget_field,
            "sampling_by_thinking_level": {
                str(lvl): dict(params) for lvl, params in profile.sampling_by_thinking_level.items()
            },
        },
        "sampling": dict(profile.sampling),
        "chat_ui_enabled": bool(chat_ui_enabled),
    }
