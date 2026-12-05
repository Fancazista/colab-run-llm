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
