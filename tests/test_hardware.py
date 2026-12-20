import pytest

from colab_llm.hardware import GpuInfo, detect_gpu, parse_nvidia_smi


@pytest.mark.parametrize(
    "csv_line,expected_tier,expected_arch",
    [
        ("Tesla T4, 15360, 7.5", "t4_16gb", "sm_75"),
        ("Tesla V100-SXM2-16GB, 16384, 7.0", "v100_16gb", "sm_70"),
        ("NVIDIA L4, 23034, 8.9", "l4_24gb", "sm_89"),
        ("NVIDIA A100-SXM4-40GB, 40960, 8.0", "a100_40gb", "sm_80"),
        ("NVIDIA A100-SXM4-80GB, 81920, 8.0", "a100_80gb", "sm_80"),
        ("NVIDIA H100 80GB HBM3, 81559, 9.0", "h100_80gb", "sm_90"),
    ],
)
def test_parse_nvidia_smi_maps_all_colab_gpus(csv_line, expected_tier, expected_arch):
    info = parse_nvidia_smi(csv_line)
    assert isinstance(info, GpuInfo)
    assert info.tier == expected_tier
    assert info.cuda_arch == expected_arch


def test_parse_nvidia_smi_distinguishes_a100_40gb_and_80gb_by_vram():
    a100_40 = parse_nvidia_smi("NVIDIA A100, 40960, 8.0")
    a100_80 = parse_nvidia_smi("NVIDIA A100, 81920, 8.0")
    assert a100_40.tier == "a100_40gb"
    assert a100_80.tier == "a100_80gb"


def test_parse_nvidia_smi_rejects_malformed_output():
    with pytest.raises(ValueError, match="Unexpected nvidia-smi output"):
        parse_nvidia_smi("invalid line")


def test_detect_gpu_raises_when_nvidia_smi_fails(monkeypatch):
    def fake_run(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi not found")

    monkeypatch.setattr("subprocess.run", fake_run)
    with pytest.raises(RuntimeError, match="nvidia-smi"):
        detect_gpu()


def test_detect_system_ram_gb_from_proc_meminfo(tmp_path) -> None:
    from colab_llm.hardware import detect_system_ram_gb

    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       55574528 kB\nMemFree:        1000000 kB\n", encoding="utf-8"
    )
    ram_gb = detect_system_ram_gb(meminfo_path=meminfo)
    assert round(ram_gb, 1) == 53.0


def test_detect_system_ram_gb_free_tier(tmp_path) -> None:
    from colab_llm.hardware import detect_system_ram_gb

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       13316915 kB\n", encoding="utf-8")
    ram_gb = detect_system_ram_gb(meminfo_path=meminfo)
    assert round(ram_gb, 1) == 12.7


def test_collect_hardware_profile_with_mocks(tmp_path, monkeypatch) -> None:
    from colab_llm.hardware import collect_hardware_profile

    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(
        "processor\t: 0\n"
        "model name\t: Intel(R) Xeon(R) CPU @ 2.20GHz\n"
        "cpu MHz\t\t: 2200.000\n"
        "core id\t\t: 0\n"
        "processor\t: 1\n"
        "model name\t: Intel(R) Xeon(R) CPU @ 2.20GHz\n"
        "cpu MHz\t\t: 2200.000\n"
        "core id\t\t: 0\n",
        encoding="utf-8",
    )
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       55574528 kB\n", encoding="utf-8")

    class _FakeProc:
        stdout = "NVIDIA L4, 550.90.07, 23034, 2040, 6251, 72.00\n"

    monkeypatch.setattr("colab_llm.hardware.subprocess.run", lambda *a, **kw: _FakeProc())
    monkeypatch.setattr(
        "colab_llm.hardware.shutil.disk_usage",
        lambda p: (253055008768, 43808669696, 209246339072),
    )

    prof = collect_hardware_profile(cpuinfo_path=cpuinfo, meminfo_path=meminfo, disk_path=tmp_path)
    assert prof["cpu"]["model"] == "Intel(R) Xeon(R) CPU @ 2.20GHz"
    assert prof["cpu"]["physical_cores"] == 1
    assert prof["cpu"]["mhz"] == 2200.0
    assert round(prof["ram"]["total_gb"], 1) == 53.0
    assert prof["gpu"]["name"] == "NVIDIA L4"
    assert prof["gpu"]["driver_version"] == "550.90.07"
    assert prof["gpu"]["vram_total_mb"] == 23034
    assert prof["gpu"]["power_limit_w"] == 72.0
    assert prof["disk"]["total_gb"] > 200.0


def test_collect_resource_snapshot_with_mocks_and_fallback(tmp_path, monkeypatch) -> None:
    from colab_llm.hardware import collect_resource_snapshot

    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       55574528 kB\nMemAvailable:   45088768 kB\n",
        encoding="utf-8",
    )

    class _FakeProc:
        stdout = "21913, 1121, 0, 0, 210, 6251, 44, 24.50\n"

    monkeypatch.setattr("colab_llm.hardware.subprocess.run", lambda *a, **kw: _FakeProc())
    monkeypatch.setattr(
        "colab_llm.hardware.shutil.disk_usage",
        lambda p: (253055008768, 43808669696, 209246339072),
    )

    snap = collect_resource_snapshot(disk_path=tmp_path, meminfo_path=meminfo)
    assert "ts_utc" in snap
    assert round(snap["ram"]["total_gb"], 1) == 53.0
    assert round(snap["ram"]["available_gb"], 1) == 43.0
    assert snap["ram"]["used_pct"] > 0.0
    assert snap["gpu"]["vram_used_mb"] == 21913
    assert snap["gpu"]["vram_free_mb"] == 1121
    assert snap["gpu"]["temperature_c"] == 44
    assert snap["gpu"]["power_draw_w"] == 24.5
    assert snap["disk"]["used_pct"] > 0.0

    def _boom(*a, **kw):
        raise OSError("no nvidia-smi")

    monkeypatch.setattr("colab_llm.hardware.subprocess.run", _boom)
    snap_fallback = collect_resource_snapshot(disk_path=tmp_path, meminfo_path=tmp_path / "missing")
    assert snap_fallback["gpu"] is None
    assert snap_fallback["ram"]["total_gb"] >= 0.0


def test_collect_resource_snapshot_includes_cached_gb_and_server_rss(tmp_path, monkeypatch) -> None:
    from colab_llm.hardware import collect_resource_snapshot

    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       53467000 kB\nMemAvailable:   49020000 kB\nCached:         15728640 kB\n",
        encoding="utf-8",
    )
    proc_root = tmp_path / "proc"
    (proc_root / "12345").mkdir(parents=True)
    (proc_root / "12345" / "status").write_text(
        "Name:\tllama-server\nVmRSS:\t 4194304 kB\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "colab_llm.hardware.subprocess.run", lambda *a, **kw: (_ for _ in ()).throw(OSError())
    )

    snap = collect_resource_snapshot(
        disk_path=tmp_path,
        meminfo_path=meminfo,
        server_pid=12345,
        proc_root=proc_root,
    )
    assert snap["ram"]["cached_gb"] == 15.0
    assert snap["ram"]["server_rss_gb"] == 4.0


def test_collect_resource_snapshot_handles_missing_pid_gracefully(tmp_path, monkeypatch) -> None:
    from colab_llm.hardware import collect_resource_snapshot

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 1048576 kB\nMemAvailable: 524288 kB\n", encoding="utf-8")
    monkeypatch.setattr(
        "colab_llm.hardware.subprocess.run", lambda *a, **kw: (_ for _ in ()).throw(OSError())
    )

    snap = collect_resource_snapshot(
        disk_path=tmp_path,
        meminfo_path=meminfo,
        server_pid=999999,
        proc_root=tmp_path / "proc",
    )
    assert snap["ram"]["cached_gb"] is None
    assert snap["ram"]["server_rss_gb"] is None


def test_parse_nvidia_smi_reads_driver_version() -> None:
    info = parse_nvidia_smi("Tesla T4, 15360, 7.5, 550.54.15\n")
    assert info.driver_version == "550.54.15"
    assert info.tier == "t4_16gb"


def test_parse_nvidia_smi_without_driver_column_defaults_empty() -> None:
    assert parse_nvidia_smi("Tesla T4, 15360, 7.5\n").driver_version == ""


def test_detect_gpu_and_metrics_single_nvidia_smi_call_matches_schemas(
    tmp_path, monkeypatch
) -> None:
    from colab_llm.hardware import (
        collect_hardware_profile,
        collect_resource_snapshot,
        detect_gpu_and_metrics,
    )

    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(
        "processor\t: 0\nmodel name\t: Intel Xeon\ncpu MHz\t\t: 2200.0\ncore id\t\t: 0\n",
        encoding="utf-8",
    )
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       55574528 kB\nMemAvailable:   45088768 kB\n",
        encoding="utf-8",
    )
    calls: list[list[str]] = []

    class _FakeProc:
        stdout = (
            "NVIDIA L4, 23034, 8.9, 550.90.07, 2040, 6251, 72.00, "
            "21913, 1121, 0, 0, 210, 6251, 44, 24.50\n"
        )

    def _fake_run(cmd, **kw):
        calls.append(cmd)
        return _FakeProc()

    monkeypatch.setattr("colab_llm.hardware.subprocess.run", _fake_run)
    monkeypatch.setattr(
        "colab_llm.hardware.shutil.disk_usage",
        lambda p: (253055008768, 43808669696, 209246339072),
    )

    gpu, gpu_hw, gpu_snap = detect_gpu_and_metrics()
    prof = collect_hardware_profile(
        cpuinfo_path=cpuinfo, meminfo_path=meminfo, disk_path=tmp_path, gpu_info=gpu_hw
    )
    snap = collect_resource_snapshot(disk_path=tmp_path, meminfo_path=meminfo, gpu_snap=gpu_snap)

    assert len(calls) == 1
    assert gpu == GpuInfo(
        name="NVIDIA L4",
        vram_mb=23034,
        compute_cap="8.9",
        cuda_arch="sm_89",
        tier="l4_24gb",
        driver_version="550.90.07",
    )
    assert prof["gpu"] == {
        "name": "NVIDIA L4",
        "driver_version": "550.90.07",
        "vram_total_mb": 23034,
        "max_graphics_clock_mhz": 2040,
        "max_mem_clock_mhz": 6251,
        "power_limit_w": 72.0,
    }
    assert snap["gpu"] == {
        "vram_total_mb": 23034,
        "vram_used_mb": 21913,
        "vram_free_mb": 1121,
        "vram_used_pct": 95.13,
        "gpu_util_pct": 0,
        "mem_util_pct": 0,
        "graphics_clock_mhz": 210,
        "mem_clock_mhz": 6251,
        "temperature_c": 44,
        "power_draw_w": 24.5,
    }


def test_collect_hardware_helpers_skip_subprocess_when_explicit_none(tmp_path, monkeypatch) -> None:
    from colab_llm.hardware import collect_hardware_profile, collect_resource_snapshot

    def _fail(*a, **kw):
        raise AssertionError("subprocess.run should not be called")

    monkeypatch.setattr("colab_llm.hardware.subprocess.run", _fail)
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       13316915 kB\n", encoding="utf-8")

    prof = collect_hardware_profile(meminfo_path=meminfo, disk_path=tmp_path, gpu_info=None)
    snap = collect_resource_snapshot(disk_path=tmp_path, meminfo_path=meminfo, gpu_snap=None)
    assert prof["gpu"] is None
    assert snap["gpu"] is None


def test_detect_gpu_and_metrics_falls_back_to_detect_gpu_on_extended_query_error(
    monkeypatch,
) -> None:
    import subprocess

    from colab_llm.hardware import detect_gpu_and_metrics

    calls: list[list[str]] = []

    class _FakeProc:
        stdout = "Tesla T4, 15360, 7.5, 550.54.15\n"

    def _fake_run(cmd, **kw):
        calls.append(cmd)
        if len(calls) == 1:
            raise subprocess.CalledProcessError(2, cmd)
        return _FakeProc()

    monkeypatch.setattr("colab_llm.hardware.subprocess.run", _fake_run)
    gpu, gpu_hw, gpu_snap = detect_gpu_and_metrics()
    assert len(calls) == 2
    assert gpu.tier == "t4_16gb"
    assert gpu_hw is None
    assert gpu_snap is None
