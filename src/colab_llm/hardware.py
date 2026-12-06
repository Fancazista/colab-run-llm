"""GPU hardware auto-detection for Google Colab runtimes via nvidia-smi."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class GpuInfo:
    """Detected NVIDIA GPU hardware profile."""

    name: str
    vram_mb: int
    compute_cap: str
    cuda_arch: str
    tier: str


def _classify_tier(name: str, vram_mb: int) -> str:
    upper = name.upper()
    if "H100" in upper:
        return "h100_80gb"
    if "A100" in upper:
        return "a100_80gb" if vram_mb >= 60000 else "a100_40gb"
    if "L4" in upper:
        return "l4_24gb"
    if "V100" in upper:
        return "v100_16gb"
    if "T4" in upper:
        return "t4_16gb"
    return "unknown"


def _compute_cap_to_sm(compute_cap: str) -> str:
    parts = compute_cap.strip().split(".")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValueError(f"Invalid CUDA compute capability: {compute_cap!r}")
    return f"sm_{parts[0]}{parts[1]}"


def parse_nvidia_smi(csv_output: str) -> GpuInfo:
    """Parse a single CSV line from nvidia-smi into a GpuInfo instance."""
    lines = [line.strip() for line in csv_output.strip().splitlines() if line.strip()]
    if not lines:
        raise ValueError("Unexpected nvidia-smi output: empty output")

    parts = [part.strip() for part in lines[0].split(",")]
    if len(parts) < 3:
        raise ValueError(f"Unexpected nvidia-smi output: {lines[0]!r}")

    name = parts[0]
    try:
        vram_mb = int(float(parts[1]))
    except ValueError as exc:
        raise ValueError(f"Unexpected nvidia-smi VRAM value: {parts[1]!r}") from exc

    compute_cap = parts[2]
    cuda_arch = _compute_cap_to_sm(compute_cap)
    tier = _classify_tier(name, vram_mb)
    return GpuInfo(
        name=name,
        vram_mb=vram_mb,
        compute_cap=compute_cap,
        cuda_arch=cuda_arch,
        tier=tier,
    )


def detect_gpu() -> GpuInfo:
    """Run nvidia-smi and return the detected primary GPU info."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Failed to query GPU via nvidia-smi: {exc}") from exc

    return parse_nvidia_smi(proc.stdout)
