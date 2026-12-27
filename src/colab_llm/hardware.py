"""GPU hardware auto-detection for Google Colab runtimes via nvidia-smi."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GpuInfo:
    """Detected NVIDIA GPU hardware profile."""

    name: str
    vram_mb: int
    compute_cap: str
    cuda_arch: str
    tier: str
    driver_version: str = ""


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


_PARTITION_RE = re.compile(r"^(nvme\d+n\d+|mmcblk\d+|loop\d+)p\d+$")
_SIMPLE_PART_RE = re.compile(r"^([a-zA-Z]+)\d+$")


def _parse_nvidia_smi_line(line: str) -> GpuInfo:
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 3:
        raise ValueError(f"Unexpected nvidia-smi output: {line!r}")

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
        driver_version=parts[3] if len(parts) >= 4 else "",
    )


def parse_nvidia_smi_all(csv_output: str) -> list[GpuInfo]:
    """Parse all non-empty CSV lines from nvidia-smi into GpuInfo instances."""
    lines = [line.strip() for line in csv_output.strip().splitlines() if line.strip()]
    if not lines:
        raise ValueError("Unexpected nvidia-smi output: empty output")
    return [_parse_nvidia_smi_line(line) for line in lines]


def parse_nvidia_smi(csv_output: str) -> GpuInfo:
    """Parse the first CSV line from nvidia-smi into a GpuInfo instance."""
    lines = [line.strip() for line in csv_output.strip().splitlines() if line.strip()]
    if not lines:
        raise ValueError("Unexpected nvidia-smi output: empty output")
    return _parse_nvidia_smi_line(lines[0])


def detect_gpu() -> GpuInfo:
    """Run nvidia-smi and return the primary GPU profile."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,compute_cap,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Failed to query GPU via nvidia-smi: {exc}") from exc

    return parse_nvidia_smi(proc.stdout)


def detect_system_ram_gb(meminfo_path: Path = Path("/proc/meminfo")) -> float:
    """Return total system RAM in GiB from /proc/meminfo, or from os.sysconf when unavailable."""
    if meminfo_path.exists():
        for line in meminfo_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) / (1024.0 * 1024.0)
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return (pages * page_size) / (1024.0**3)
        except (ValueError, OSError):
            pass
    return 0.0


def _parse_float(val: str) -> float | None:
    cleaned = val.strip()
    if not cleaned or cleaned.upper() in ("N/A", "[N/A]", "NOT SUPPORTED"):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_int(val: str) -> int | None:
    parsed = _parse_float(val)
    return int(parsed) if parsed is not None else None


def _disk_stats(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if not target.exists():
        target = Path("/")
    try:
        total, used, free = shutil.disk_usage(target)
        total_gb = round(total / (1024.0**3), 2)
        used_gb = round(used / (1024.0**3), 2)
        free_gb = round(free / (1024.0**3), 2)
        used_pct = round((used / total) * 100.0, 2) if total > 0 else 0.0
    except OSError:
        total_gb = used_gb = free_gb = used_pct = 0.0
    return {
        "mount_path": str(target),
        "total_gb": total_gb,
        "used_gb": used_gb,
        "free_gb": free_gb,
        "used_pct": used_pct,
    }


def _block_device_candidates(dev_name: str) -> list[str]:
    candidates = [dev_name]
    m_part = _PARTITION_RE.match(dev_name)
    if m_part:
        candidates.append(m_part.group(1))
    else:
        m_simple = _SIMPLE_PART_RE.match(dev_name)
        if m_simple and m_simple.group(1) != dev_name:
            candidates.append(m_simple.group(1))
    return candidates


def detect_disk_rotational(
    path: str | Path,
    sys_block_root: Path = Path("/sys/block"),
    *,
    mounts_path: Path = Path("/proc/mounts"),
) -> bool | None:
    """Return True for a rotational HDD, False for an SSD or NVMe drive, or None when unknown."""
    if not sys_block_root.is_dir() or not mounts_path.is_file():
        return None
    target = str(path).replace("\\", "/")
    best_mp = ""
    best_source = ""
    try:
        lines = mounts_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        fields = line.split()
        if len(fields) < 2:
            continue
        source = fields[0]
        mp = fields[1].replace("\\040", " ")
        mp_prefix = "/" if mp == "/" else mp.rstrip("/") + "/"
        if (target == mp or target.startswith(mp_prefix)) and len(mp) >= len(best_mp):
            best_mp = mp
            best_source = source
    if not best_source.startswith("/dev/"):
        return None
    source_path = Path(best_source)
    if source_path.is_symlink():
        try:
            dev_name = source_path.resolve().name
        except OSError:
            dev_name = source_path.name
    else:
        dev_name = source_path.name
    for candidate in _block_device_candidates(dev_name):
        rot_file = sys_block_root / candidate / "queue" / "rotational"
        try:
            val = rot_file.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if val == "0":
            return False
        if val == "1":
            return True
        return None
    return None


_UNSET: Any = object()
_GPU_ALL_QUERY = (
    "name,memory.total,compute_cap,driver_version,"
    "clocks.max.graphics,clocks.max.memory,power.limit,"
    "memory.used,memory.free,utilization.gpu,utilization.memory,"
    "clocks.current.graphics,clocks.current.memory,temperature.gpu,power.draw,"
    "pcie.link.gen.current,pcie.link.width.current"
)


def _parse_gpu_profile_fields(
    name: str,
    driver_version: str,
    vram_total: str,
    max_graphics_clock: str,
    max_mem_clock: str,
    power_limit: str,
    *,
    pcie_gen: str | None = None,
    pcie_width: str | None = None,
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "name": name or None,
        "driver_version": driver_version or None,
        "vram_total_mb": _parse_int(vram_total),
        "max_graphics_clock_mhz": _parse_int(max_graphics_clock),
        "max_mem_clock_mhz": _parse_int(max_mem_clock),
        "power_limit_w": _parse_float(power_limit),
    }
    if pcie_gen is not None:
        info["pcie_link_gen"] = _parse_int(pcie_gen)
    if pcie_width is not None:
        info["pcie_link_width"] = _parse_int(pcie_width)
    return info


def _parse_gpu_snapshot_fields(parts: list[str]) -> dict[str, Any]:
    vram_used = _parse_int(parts[0])
    vram_free = _parse_int(parts[1])
    vram_total = (
        (vram_used + vram_free) if vram_used is not None and vram_free is not None else None
    )
    vram_used_pct = (
        round((vram_used / vram_total) * 100.0, 2)
        if vram_used is not None and vram_total and vram_total > 0
        else None
    )
    return {
        "vram_total_mb": vram_total,
        "vram_used_mb": vram_used,
        "vram_free_mb": vram_free,
        "vram_used_pct": vram_used_pct,
        "gpu_util_pct": _parse_int(parts[2]),
        "mem_util_pct": _parse_int(parts[3]),
        "graphics_clock_mhz": _parse_int(parts[4]),
        "mem_clock_mhz": _parse_int(parts[5]),
        "temperature_c": _parse_int(parts[6]),
        "power_draw_w": _parse_float(parts[7]),
    }


def detect_gpu_and_metrics() -> tuple[GpuInfo, dict[str, Any] | None, dict[str, Any] | None]:
    """Run one nvidia-smi call and return (GpuInfo, hw_gpu_info, snapshot_gpu_info)."""
    cmd = [
        "nvidia-smi",
        f"--query-gpu={_GPU_ALL_QUERY}",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return detect_gpu(), None, None

    lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Unexpected nvidia-smi output: empty output")
    parts = [p.strip() for p in lines[0].split(",")]
    gpu = parse_nvidia_smi(",".join(parts[:4]))
    gpu_info = (
        _parse_gpu_profile_fields(
            parts[0],
            parts[3],
            parts[1],
            parts[4],
            parts[5],
            parts[6],
            pcie_gen=parts[15] if len(parts) >= 16 else None,
            pcie_width=parts[16] if len(parts) >= 17 else None,
        )
        if len(parts) >= 7
        else None
    )
    gpu_snap = _parse_gpu_snapshot_fields(parts[7:15]) if len(parts) >= 15 else None
    return gpu, gpu_info, gpu_snap


def collect_hardware_profile(
    cpuinfo_path: Path = Path("/proc/cpuinfo"),
    meminfo_path: Path = Path("/proc/meminfo"),
    disk_path: str | Path = "/content",
    *,
    gpu_info: Any = _UNSET,
    gpus: Any = _UNSET,
) -> dict[str, Any]:
    """Collect static CPU, RAM, GPU, and disk specifications without raising on missing tools."""
    cpu_model: str | None = None
    cpu_mhz: float | None = None
    core_ids: set[str] = set()
    if cpuinfo_path.exists():
        for line in cpuinfo_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if ":" not in line:
                continue
            key, val = (p.strip() for p in line.split(":", 1))
            if key == "model name" and cpu_model is None and val:
                cpu_model = val
            elif key == "cpu MHz" and cpu_mhz is None:
                cpu_mhz = _parse_float(val)
            elif key == "core id" and val:
                core_ids.add(val)

    if cpu_model is None:
        cpu_model = platform.processor() or None

    resolved_gpu_info: dict[str, Any] | None = None
    resolved_gpus: list[dict[str, Any]] | None = None
    if gpus is not _UNSET:
        resolved_gpus = list(gpus) if gpus is not None else None
        if gpu_info is not _UNSET:
            resolved_gpu_info = gpu_info
        elif resolved_gpus:
            resolved_gpu_info = resolved_gpus[0]
    elif gpu_info is not _UNSET:
        resolved_gpu_info = gpu_info
        resolved_gpus = [gpu_info] if gpu_info is not None else None
    else:
        cmd = [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,clocks.max.graphics,clocks.max.memory,power.limit,pcie.link.gen.current,pcie.link.width.current",
            "--format=csv,noheader,nounits",
        ]
        try:
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=10)
            lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
            parsed_gpus: list[dict[str, Any]] = []
            for line in lines:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 6:
                    parsed_gpus.append(
                        _parse_gpu_profile_fields(
                            parts[0],
                            parts[1],
                            parts[2],
                            parts[3],
                            parts[4],
                            parts[5],
                            pcie_gen=parts[6] if len(parts) >= 7 else None,
                            pcie_width=parts[7] if len(parts) >= 8 else None,
                        )
                    )
            if parsed_gpus:
                resolved_gpus = parsed_gpus
                resolved_gpu_info = parsed_gpus[0]
        except (OSError, subprocess.SubprocessError):
            resolved_gpu_info = None
            resolved_gpus = None

    disk = _disk_stats(disk_path)
    return {
        "cpu": {
            "model": cpu_model,
            "physical_cores": len(core_ids) if core_ids else None,
            "logical_threads": os.cpu_count(),
            "mhz": cpu_mhz,
        },
        "ram": {"total_gb": round(detect_system_ram_gb(meminfo_path=meminfo_path), 2)},
        "gpu": resolved_gpu_info,
        "gpu_count": len(resolved_gpus) if resolved_gpus else 0,
        "gpus": resolved_gpus,
        "disk": {
            "mount_path": disk["mount_path"],
            "total_gb": disk["total_gb"],
            "rotational": detect_disk_rotational(disk["mount_path"]),
        },
    }


def collect_resource_snapshot(
    disk_path: str | Path = "/content",
    meminfo_path: Path = Path("/proc/meminfo"),
    server_pid: int | None = None,
    proc_root: Path = Path("/proc"),
    *,
    gpu_snap: Any = _UNSET,
) -> dict[str, Any]:
    """Collect a current RAM, GPU, and disk utilization snapshot."""
    total_gb = round(detect_system_ram_gb(meminfo_path=meminfo_path), 2)
    available_gb: float | None = None
    cached_gb: float | None = None
    if meminfo_path.exists():
        for line in meminfo_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    available_gb = round(int(parts[1]) / (1024.0 * 1024.0), 2)
            elif line.startswith("Cached:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    cached_gb = round(int(parts[1]) / (1024.0 * 1024.0), 2)

    server_rss_gb: float | None = None
    if server_pid is not None:
        status_path = proc_root / str(server_pid) / "status"
        try:
            for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        server_rss_gb = round(int(parts[1]) / (1024.0 * 1024.0), 2)
                    break
        except OSError:
            server_rss_gb = None

    used_gb = round(max(0.0, total_gb - available_gb), 2) if available_gb is not None else None
    used_pct = (
        round((used_gb / total_gb) * 100.0, 2) if used_gb is not None and total_gb > 0 else None
    )

    resolved_gpu_snap: dict[str, Any] | None = None
    if gpu_snap is not _UNSET:
        resolved_gpu_snap = gpu_snap
    else:
        cmd = [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.free,utilization.gpu,utilization.memory,clocks.current.graphics,clocks.current.memory,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ]
        try:
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=10)
            lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
            if lines:
                parts = [p.strip() for p in lines[0].split(",")]
                if len(parts) >= 8:
                    resolved_gpu_snap = _parse_gpu_snapshot_fields(parts)
        except (OSError, subprocess.SubprocessError):
            resolved_gpu_snap = None

    disk = _disk_stats(disk_path)
    return {
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ram": {
            "total_gb": total_gb,
            "available_gb": available_gb,
            "used_gb": used_gb,
            "used_pct": used_pct,
            "cached_gb": cached_gb,
            "server_rss_gb": server_rss_gb,
        },
        "gpu": resolved_gpu_snap,
        "disk": {
            "total_gb": disk["total_gb"],
            "used_gb": disk["used_gb"],
            "free_gb": disk["free_gb"],
            "used_pct": disk["used_pct"],
        },
    }
