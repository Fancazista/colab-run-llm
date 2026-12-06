"""Declarative profile loader, schema validator, and resolver for Model x GPU x Mode."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal

import jsonschema
import yaml

from colab_llm.hardware import GpuInfo

Mode = Literal["single", "parallel"]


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

    @property
    def ctx_per_slot(self) -> int:
        return self.ctx_size // self.parallel


def load_and_validate_profile(profile_path: Path, schema_path: Path) -> dict[str, Any]:
    """Load a YAML model profile and validate it against the JSON Schema."""
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    data = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    jsonschema.validate(instance=data, schema=schema)
    return data


def resolve_profile(
    model_slug: str,
    gpu: GpuInfo,
    mode: Mode,
    profiles_dir: Path,
) -> ResolvedProfile:
    """Resolve a validated profile for the given model, GPU tier, and concurrency mode."""
    profile_path = profiles_dir / f"{model_slug}.yaml"
    schema_path = profiles_dir / "schema.json"
    if not profile_path.exists():
        raise FileNotFoundError(f"Model profile not found: {profile_path}")

    data = load_and_validate_profile(profile_path, schema_path)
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
        model_id=data["model_id"],
        hf_repo=data["hf_repo"],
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
        jinja=bool(data.get("jinja", True)),
        extra_flags=tuple(mode_cfg.get("extra_flags", [])),
        sampling={k: float(v) for k, v in data["sampling"].items()},
        estimated_vram_gb=float(mode_cfg["estimated_vram_gb"]),
        filename_contains=data.get("filename_contains"),
        mmproj_filename=data.get("mmproj_filename"),
    )
