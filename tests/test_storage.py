import os
import sys
import threading
import types
from pathlib import Path

import pytest

from colab_llm.storage import (
    ModelBundlePaths,
    ModelPathResult,
    download_gguf_to_drive,
    download_mmproj_to_drive,
    download_model_bundle_to_drive,
    download_mtp_to_drive,
    ensure_drive_layout,
    prepare_model_for_serving,
    resolve_gguf_files,
    resolve_mmproj_file,
    resolve_mtp_file,
)


def test_resolve_gguf_files_matches_single_file_and_ignores_mmproj():
    repo_files = [
        "README.md",
        "mmproj-model-f16.gguf",
        "Inkling-2-Mini-26B-Q4_K_M.gguf",
        "Inkling-2-Mini-26B-Q8_0.gguf",
    ]
    resolved = resolve_gguf_files(repo_files, quant="Q4_K_M", fallback_quant="IQ4_XS")
    assert resolved == ("Inkling-2-Mini-26B-Q4_K_M.gguf",)


def test_resolve_gguf_files_matches_multishard_and_orders_shards():
    repo_files = [
        "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
        "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
        "Qwen4-35B-A3B-Q4_K_M.gguf",
    ]
    resolved = resolve_gguf_files(repo_files, quant="Q8_0")
    assert resolved == (
        "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
        "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
    )


def test_resolve_gguf_files_uses_fallback_quant():
    repo_files = ["Qwen3.8-27B-IQ4_XS.gguf", "Qwen3.8-27B-Q8_0.gguf"]
    resolved = resolve_gguf_files(repo_files, quant="Q4_K_M", fallback_quant="IQ4_XS")
    assert resolved == ("Qwen3.8-27B-IQ4_XS.gguf",)


def test_resolve_gguf_files_filters_by_filename_contains():
    repo_files = [
        "Qwen3.8-27B-CODER-IQ3_M.gguf",
        "Qwen3.8-27B-CODER-MAX-MTP-IQ3_M.gguf",
        "Qwen3.8-27B-CODER-MAX-MTP-IQ2_M.gguf",
    ]
    resolved = resolve_gguf_files(
        repo_files,
        quant="IQ3_M",
        fallback_quant="IQ2_M",
        filename_contains="MAX-MTP",
    )
    assert resolved == ("Qwen3.8-27B-CODER-MAX-MTP-IQ3_M.gguf",)


def test_resolve_gguf_files_disambiguates_turbofcfusion_from_tbrill():
    repo_files = [
        "Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-IQ3_M.gguf",
        "Qwen3.8-27B-TBrill-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-IQ3_M.gguf",
        "Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-IQ3_M.gguf",
    ]
    resolved = resolve_gguf_files(
        repo_files,
        quant="IQ3_M",
        fallback_quant="IQ2_M",
        filename_contains="27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP",
    )
    assert resolved == (
        "Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-IQ3_M.gguf",
    )


def test_resolve_gguf_files_ignores_mtp_sidecars():
    repo_files = [
        "README.md",
        "mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf",
        "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
        "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
        "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
    ]
    resolved = resolve_gguf_files(repo_files, quant="Q4_K_M")
    assert resolved == ("Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",)

    with pytest.raises(FileNotFoundError, match="No GGUF files found"):
        resolve_gguf_files(repo_files, quant="Q8_0")


def test_resolve_openuncensored_qwen4_real_repo_layout_zero_collisions():
    repo_files = [
        ".gitattributes",
        "README.md",
        "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
        "Qwen4-35B-A3B-Uncensored-Q6_K.gguf",
        "Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
        "mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf",
        "mtp-Qwen4-35B-A3B-Uncensored-BF16.gguf",
        "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
        "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
    ]
    assert resolve_gguf_files(repo_files, quant="Q4_K_M") == (
        "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
    )
    assert resolve_gguf_files(repo_files, quant="Q6_K", fallback_quant="Q4_K_M") == (
        "Qwen4-35B-A3B-Uncensored-Q6_K.gguf",
    )
    assert resolve_gguf_files(repo_files, quant="Q8_0", fallback_quant="Q6_K") == (
        "Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
    )
    assert (
        resolve_mmproj_file(repo_files, "mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf")
        == "mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf"
    )


def test_resolve_gguf_files_raises_when_neither_quant_found():
    with pytest.raises(FileNotFoundError, match="No GGUF files found"):
        resolve_gguf_files(["README.md"], quant="Q4_K_M", fallback_quant="IQ4_XS")


def test_ensure_drive_layout_creates_expected_directories(tmp_path):
    layout = ensure_drive_layout(tmp_path / "colab-llm")
    assert layout["models"].is_dir()
    assert layout["bin"].is_dir()
    assert layout["logs"].is_dir()


def test_stages_multishard_to_local_ssd_when_enough_free_space(tmp_path, monkeypatch):
    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    shard1 = drive_dir / "model-00001-of-00002.gguf"
    shard2 = drive_dir / "model-00002-of-00002.gguf"
    shard1.write_bytes(b"1" * 1024)
    shard2.write_bytes(b"2" * 1024)

    ssd_dir = tmp_path / "ssd"
    monkeypatch.setattr("shutil.disk_usage", lambda _: (10_000, 1_000, 9_000))
    res = prepare_model_for_serving([shard1, shard2], ssd_dir, prefer_local_ssd=True)
    assert isinstance(res, ModelPathResult)
    assert res.source == "local_ssd"
    assert res.use_no_mmap is False
    assert res.model_path == ssd_dir / shard1.name
    assert len(res.shard_paths) == 2
    assert all(p.exists() for p in res.shard_paths)


def test_falls_back_to_drive_no_mmap_when_ssd_low(tmp_path, monkeypatch):
    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    shard1 = drive_dir / "model.gguf"
    shard1.write_bytes(b"0" * 1024)

    ssd_dir = tmp_path / "ssd"
    monkeypatch.setattr("shutil.disk_usage", lambda _: (10_000, 9_500, 500))
    res = prepare_model_for_serving([shard1], ssd_dir, prefer_local_ssd=True)
    assert res.source == "drive_direct"
    assert res.use_no_mmap is True
    assert res.model_path == shard1


def test_prepare_model_for_serving_creates_nested_missing_ssd_dir_before_disk_usage(
    tmp_path, monkeypatch
):
    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    shard1 = drive_dir / "model.gguf"
    shard1.write_bytes(b"0" * 1024)

    ssd_dir = tmp_path / "missing_parent" / "models" / "m1"
    probed_paths: list[Path] = []

    def fake_disk_usage(path):
        p = Path(path)
        assert p.exists(), f"disk_usage called on non-existent path: {p}"
        probed_paths.append(p)
        return (10_000, 1_000, 9_000)

    monkeypatch.setattr("shutil.disk_usage", fake_disk_usage)
    res = prepare_model_for_serving([shard1], ssd_dir, prefer_local_ssd=True)
    assert probed_paths == [ssd_dir]
    assert ssd_dir.is_dir()
    assert res.source == "local_ssd"
    assert res.model_path == ssd_dir / shard1.name


def test_prepare_model_for_serving_skips_copy_when_already_on_local_ssd(tmp_path):
    local_dir = tmp_path / "colab-llm" / "models"
    local_dir.mkdir(parents=True)
    shard1 = local_dir / "model-00001-of-00002.gguf"
    shard2 = local_dir / "model-00002-of-00002.gguf"
    shard1.write_bytes(b"1" * 1024)
    shard2.write_bytes(b"2" * 1024)

    ssd_dir = tmp_path / "ssd_staging"
    res = prepare_model_for_serving(
        [shard1, shard2],
        ssd_dir,
        prefer_local_ssd=True,
        already_on_local_ssd=True,
    )
    assert isinstance(res, ModelPathResult)
    assert res.source == "local_ssd"
    assert res.use_no_mmap is False
    assert res.model_path == shard1
    assert res.shard_paths == (shard1, shard2)
    assert not ssd_dir.exists()


def test_download_gguf_sets_hf_xet_high_performance_and_skips_sha256_by_default(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("HF_XET_HIGH_PERFORMANCE", raising=False)
    monkeypatch.delenv("HF_HUB_ENABLE_HF_TRANSFER", raising=False)

    fake_hub = types.ModuleType("huggingface_hub")

    class _FakeHfApi:
        def __init__(self, token=None):
            self.token = token

        def list_repo_files(self, repo_id: str):
            return ["Qwen4-35B-A3B-Mix-31G.gguf"]

    def _fake_download(repo_id: str, filename: str, local_dir: str, token=None):
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"GGUF_DATA")
        return str(dst)

    fake_hub.HfApi = _FakeHfApi
    fake_hub.hf_hub_download = _fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    paths = download_gguf_to_drive(
        hf_repo="orcarouter/Qwen4-35B-A3B-abliterated-GGUF",
        quant="Mix-31G",
        fallback_quant="Mix-33G",
        drive_models_dir=tmp_path,
    )
    assert os.environ.get("HF_XET_HIGH_PERFORMANCE") == "1"
    assert "HF_HUB_ENABLE_HF_TRANSFER" not in os.environ
    assert len(paths) == 1
    assert not paths[0].with_suffix(paths[0].suffix + ".sha256").exists()

    paths_verified = download_gguf_to_drive(
        hf_repo="orcarouter/Qwen4-35B-A3B-abliterated-GGUF",
        quant="Mix-31G",
        fallback_quant="Mix-33G",
        drive_models_dir=tmp_path,
        verify_sha256=True,
        skip_hub_check_if_cached=False,
    )
    assert paths_verified[0].with_suffix(paths_verified[0].suffix + ".sha256").exists()


def test_download_gguf_cache_hit_skips_hub_calls(tmp_path, monkeypatch):
    repo_dir = tmp_path / "orcarouter--Qwen4-35B-A3B-abliterated-GGUF"
    repo_dir.mkdir(parents=True)
    cached = repo_dir / "Qwen4-35B-A3B-abliterated-Mix-31G.gguf"
    cached.write_bytes(b"CACHED_WEIGHTS")

    fake_hub = types.ModuleType("huggingface_hub")

    class _FailHfApi:
        def __init__(self, token=None):
            raise AssertionError("HfApi should not be called on local cache hit")

    def _fail_download(*args, **kwargs):
        raise AssertionError("hf_hub_download should not be called on local cache hit")

    fake_hub.HfApi = _FailHfApi
    fake_hub.hf_hub_download = _fail_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    paths = download_gguf_to_drive(
        hf_repo="orcarouter/Qwen4-35B-A3B-abliterated-GGUF",
        quant="Mix-31G",
        fallback_quant="Mix-33G",
        drive_models_dir=tmp_path,
    )
    assert paths == (cached,)


def test_resolve_mmproj_file_exact_match_and_missing():
    repo_files = [
        "Model-Q4_K_M.gguf",
        "mmproj-model-bf16.gguf",
        "subdir/mmproj-Q8_0.gguf",
    ]
    assert resolve_mmproj_file(repo_files, "mmproj-model-bf16.gguf") == "mmproj-model-bf16.gguf"
    assert resolve_mmproj_file(repo_files, "mmproj-Q8_0.gguf") == "subdir/mmproj-Q8_0.gguf"
    assert resolve_gguf_files(repo_files, quant="Q4_K_M") == ("Model-Q4_K_M.gguf",)
    with pytest.raises(FileNotFoundError, match="mmproj-missing.gguf"):
        resolve_mmproj_file(repo_files, "mmproj-missing.gguf")


def test_download_and_stage_mmproj_with_model(tmp_path, monkeypatch):
    fake_hub = types.ModuleType("huggingface_hub")

    class _FakeHfApi:
        def __init__(self, token=None):
            self.token = token

        def list_repo_files(self, repo_id: str):
            return ["Model-Q4_K_M.gguf", "mmproj-model-bf16.gguf"]

    def _fake_download(repo_id: str, filename: str, local_dir: str, token=None):
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"DATA" * 256)
        return str(dst)

    fake_hub.HfApi = _FakeHfApi
    fake_hub.hf_hub_download = _fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    drive_models = tmp_path / "drive_models"
    model_paths = download_gguf_to_drive("org/repo", "Q4_K_M", None, drive_models)
    mmproj_drive = download_mmproj_to_drive("org/repo", "mmproj-model-bf16.gguf", drive_models)
    assert mmproj_drive.name == "mmproj-model-bf16.gguf"
    assert mmproj_drive.exists()

    ssd_dir = tmp_path / "ssd"
    monkeypatch.setattr("shutil.disk_usage", lambda _: (100_000, 1_000, 99_000))
    res = prepare_model_for_serving(
        model_paths, ssd_dir, prefer_local_ssd=True, mmproj_path=mmproj_drive
    )
    assert res.source == "local_ssd"
    assert res.mmproj_path == ssd_dir / "mmproj-model-bf16.gguf"
    assert res.mmproj_path.exists()

    res_direct = prepare_model_for_serving(
        model_paths, ssd_dir, prefer_local_ssd=False, mmproj_path=mmproj_drive
    )
    assert res_direct.source == "drive_direct"
    assert res_direct.mmproj_path == mmproj_drive


def test_resolve_gguf_files_matches_four_new_hf_repo_layouts():
    glm47_files = [
        "GLM-4.7-Flash-Uncen-Hrt-NEO-CODE-MAX-imat-D_AU-IQ2_M.gguf",
        "GLM-4.7-Flash-Uncen-Hrt-NEO-CODE-MAX-imat-D_AU-IQ3_M.gguf",
        "GLM-4.7-Flash-Uncen-Hrt-NEO-CODE-MAX-imat-D_AU-Q4_K_M.gguf",
        "GLM-4.7-Flash-Uncen-Hrt-NEO-CODE-MAX-imat-D_AU-Q8_0.gguf",
    ]
    assert resolve_gguf_files(glm47_files, quant="IQ3_M", fallback_quant="IQ2_M") == (
        "GLM-4.7-Flash-Uncen-Hrt-NEO-CODE-MAX-imat-D_AU-IQ3_M.gguf",
    )

    qwen35_files = [
        "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q8_0.gguf",
        "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.f16.gguf",
        "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.mmproj-Q8_0.gguf",
        "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.mmproj-f16.gguf",
    ]
    assert resolve_gguf_files(qwen35_files, quant="Q8_0") == (
        "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q8_0.gguf",
    )
    assert resolve_gguf_files(qwen35_files, quant="f16") == (
        "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.f16.gguf",
    )
    assert resolve_mmproj_file(qwen35_files, "mmproj-Q8_0.gguf") == (
        "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.mmproj-Q8_0.gguf"
    )

    glm53_files = [
        "UD-IQ1_S/GLM-5.3-Flash-UD-IQ1_S-00003-of-00003.gguf",
        "UD-IQ1_S/GLM-5.3-Flash-UD-IQ1_S-00001-of-00003.gguf",
        "UD-IQ1_S/GLM-5.3-Flash-UD-IQ1_S-00002-of-00003.gguf",
        "mmproj-model-bf16.gguf",
    ]
    assert resolve_gguf_files(glm53_files, quant="UD-IQ1_S") == (
        "UD-IQ1_S/GLM-5.3-Flash-UD-IQ1_S-00001-of-00003.gguf",
        "UD-IQ1_S/GLM-5.3-Flash-UD-IQ1_S-00002-of-00003.gguf",
        "UD-IQ1_S/GLM-5.3-Flash-UD-IQ1_S-00003-of-00003.gguf",
    )

    ds_v4_vision_files = [
        "Huihui-DeepSeek-V4-Flash-Vision-Exp-abliterated-Q3_K.gguf",
        "Huihui-DeepSeek-V4-Flash-Vision-Exp-abliterated-Q4_K.gguf",
        "mmproj-model-bf16.gguf",
    ]
    assert resolve_gguf_files(ds_v4_vision_files, quant="Q3_K") == (
        "Huihui-DeepSeek-V4-Flash-Vision-Exp-abliterated-Q3_K.gguf",
    )


def test_resolve_mtp_file_exact_suffix_and_missing():
    repo_files = [
        "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
        "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
        "subdir/mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
    ]
    assert (
        resolve_mtp_file(repo_files, "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")
        == "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
    )
    assert (
        resolve_mtp_file(repo_files, "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf")
        == "subdir/mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf"
    )
    with pytest.raises(FileNotFoundError, match="mtp-missing.gguf"):
        resolve_mtp_file(repo_files, "mtp-missing.gguf")


def test_download_mtp_to_drive_cache_hit_and_download(tmp_path, monkeypatch):
    fake_hub = types.ModuleType("huggingface_hub")
    download_calls: list[str] = []

    class _FakeHfApi:
        def __init__(self, token=None):
            self.token = token

        def list_repo_files(self, repo_id: str):
            return ["Model-Q4_K_M.gguf", "mtp-Model-Q8_0.gguf"]

    def _fake_download(repo_id: str, filename: str, local_dir: str, token=None):
        download_calls.append(filename)
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"MTP_WEIGHTS" * 64)
        return str(dst)

    fake_hub.HfApi = _FakeHfApi
    fake_hub.hf_hub_download = _fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    drive_models = tmp_path / "drive_models"
    mtp_path = download_mtp_to_drive(
        "org/repo", "mtp-Model-Q8_0.gguf", drive_models, verify_sha256=True
    )
    assert mtp_path.name == "mtp-Model-Q8_0.gguf"
    assert mtp_path.exists()
    assert mtp_path.with_suffix(mtp_path.suffix + ".sha256").exists()
    assert download_calls == ["mtp-Model-Q8_0.gguf"]

    class _FailHfApi:
        def __init__(self, token=None):
            raise AssertionError("HfApi should not be called on local MTP cache hit")

    fake_hub.HfApi = _FailHfApi
    cached_mtp = download_mtp_to_drive("org/repo", "mtp-Model-Q8_0.gguf", drive_models)
    assert cached_mtp == mtp_path


def test_prepare_model_for_serving_stages_mtp_and_counts_space(tmp_path, monkeypatch):
    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    shard = drive_dir / "model.gguf"
    mtp = drive_dir / "mtp-model-Q8_0.gguf"
    shard.write_bytes(b"A" * 1000)
    mtp.write_bytes(b"B" * 1000)

    ssd_dir = tmp_path / "ssd"
    monkeypatch.setattr("shutil.disk_usage", lambda _: (10_000, 8_000, 2_000))
    res_low = prepare_model_for_serving([shard], ssd_dir, prefer_local_ssd=True, mtp_path=mtp)
    assert res_low.source == "drive_direct"
    assert res_low.use_no_mmap is True
    assert res_low.mtp_path == mtp

    monkeypatch.setattr("shutil.disk_usage", lambda _: (10_000, 1_000, 9_000))
    res_ssd = prepare_model_for_serving([shard], ssd_dir, prefer_local_ssd=True, mtp_path=mtp)
    assert res_ssd.source == "local_ssd"
    assert res_ssd.use_no_mmap is False
    assert res_ssd.mtp_path == ssd_dir / mtp.name
    assert res_ssd.mtp_path.exists()

    res_local = prepare_model_for_serving(
        [shard], tmp_path / "unused_ssd", already_on_local_ssd=True, mtp_path=mtp
    )
    assert res_local.source == "local_ssd"
    assert res_local.mtp_path == mtp


def test_match_quant_files_ignores_ngram_and_ple_sidecars() -> None:
    files = [
        "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
        "Qwen4-35B-A3B-ple-Q8_0.gguf",
        "Qwen4-35B-A3B-Q8_0.gguf",
    ]
    assert resolve_gguf_files(files, "Q8_0") == ("Qwen4-35B-A3B-Q8_0.gguf",)


def test_resolve_and_stage_ple_sidecar(tmp_path: Path) -> None:
    from colab_llm.storage import resolve_ple_file

    repo_files = [
        "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
        "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
    ]
    assert (
        resolve_ple_file(repo_files, "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf")
        == "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
    )

    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    shard = drive_dir / "model-00001-of-00002.gguf"
    ple = drive_dir / "ngram-Q8_0.gguf"
    shard.write_bytes(b"123456")
    ple.write_bytes(b"abcdef")

    ssd_dir = tmp_path / "ssd"
    res = prepare_model_for_serving(
        drive_gguf_paths=[shard],
        local_ssd_dir=ssd_dir,
        prefer_local_ssd=True,
        ple_path=ple,
    )
    assert res.source == "local_ssd"
    assert res.ple_path == ssd_dir / "ngram-Q8_0.gguf"
    assert res.ple_path.exists()


def test_ensure_drive_layout_creates_nv_cache(tmp_path):
    layout = ensure_drive_layout(tmp_path)
    assert "nv_cache" in layout
    assert layout["nv_cache"] == tmp_path / "nv-cache"
    assert layout["nv_cache"].is_dir()


def test_resolve_gguf_files_ignores_control_vector():
    repo_files = [
        "a-cvec-IQ3_XXS.gguf",
        "a-control-vector-IQ3_XXS.gguf",
        "a-control_vector-IQ3_XXS.gguf",
        "z-model-IQ3_XXS.gguf",
    ]
    assert resolve_gguf_files(repo_files, quant="IQ3_XXS") == ("z-model-IQ3_XXS.gguf",)


def test_resolve_control_vector_file_exact_and_missing():
    from colab_llm.storage import resolve_control_vector_file

    repo_files = [
        "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "qwen4-35b-a3b-cvec-nht.gguf",
    ]
    assert (
        resolve_control_vector_file(repo_files, "qwen4-35b-a3b-cvec-nht.gguf")
        == "qwen4-35b-a3b-cvec-nht.gguf"
    )
    with pytest.raises(FileNotFoundError, match="missing-cvec.gguf"):
        resolve_control_vector_file(repo_files, "missing-cvec.gguf")


def test_download_control_vector_to_drive_cached(tmp_path, monkeypatch):
    from colab_llm.storage import download_control_vector_to_drive

    repo_dir = tmp_path / "alesha-pro--Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF"
    repo_dir.mkdir(parents=True)
    cached = repo_dir / "qwen4-35b-a3b-cvec-nht.gguf"
    cached.write_bytes(b"CVEC_DATA")

    fake_hub = types.ModuleType("huggingface_hub")

    class _FailHfApi:
        def __init__(self, token=None):
            raise AssertionError("HfApi should not be called on local cache hit")

    def _fail_download(*args, **kwargs):
        raise AssertionError("hf_hub_download should not be called on local cache hit")

    fake_hub.HfApi = _FailHfApi
    fake_hub.hf_hub_download = _fail_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    path = download_control_vector_to_drive(
        hf_repo="alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF",
        control_vector_filename="qwen4-35b-a3b-cvec-nht.gguf",
        drive_models_dir=tmp_path,
    )
    assert path == cached


def test_prepare_model_for_serving_stages_control_vector(tmp_path, monkeypatch):
    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    shard = drive_dir / "model-IQ3_XXS.gguf"
    cvec = drive_dir / "qwen4-35b-a3b-cvec-nht.gguf"
    shard.write_bytes(b"123456")
    cvec.write_bytes(b"cvec_payload")

    ssd_dir = tmp_path / "ssd"
    monkeypatch.setattr("shutil.disk_usage", lambda _: (100_000, 1_000, 99_000))
    res = prepare_model_for_serving(
        drive_gguf_paths=[shard],
        local_ssd_dir=ssd_dir,
        prefer_local_ssd=True,
        control_vector_path=cvec,
    )
    assert res.source == "local_ssd"
    assert res.control_vector_path == ssd_dir / "qwen4-35b-a3b-cvec-nht.gguf"
    assert res.control_vector_path.exists()

    res_direct = prepare_model_for_serving(
        drive_gguf_paths=[shard],
        local_ssd_dir=ssd_dir,
        prefer_local_ssd=False,
        control_vector_path=cvec,
    )
    assert res_direct.source == "drive_direct"
    assert res_direct.control_vector_path == cvec

    res_already = prepare_model_for_serving(
        drive_gguf_paths=[shard],
        local_ssd_dir=ssd_dir,
        already_on_local_ssd=True,
        control_vector_path=cvec,
    )
    assert res_already.source == "local_ssd"
    assert res_already.control_vector_path == cvec


def test_prepare_model_keeps_reserve_free_for_engine_prepare(tmp_path, monkeypatch):
    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    shard = drive_dir / "model.gguf"
    shard.write_bytes(b"0" * 1024)
    monkeypatch.setattr("shutil.disk_usage", lambda _: (10_000, 1_000, 9_000))
    res = prepare_model_for_serving([shard], tmp_path / "ssd", reserve_bytes=8_000)
    assert res.source == "drive_direct"


def test_prepare_model_counts_already_staged_files_on_rerun(tmp_path, monkeypatch):
    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    shard = drive_dir / "model.gguf"
    shard.write_bytes(b"0" * 1024)
    ssd = tmp_path / "ssd"
    ssd.mkdir()
    (ssd / "model.gguf").write_bytes(b"0" * 1024)
    monkeypatch.setattr("shutil.disk_usage", lambda _: (10_000, 9_500, 500))
    res = prepare_model_for_serving([shard], ssd)
    assert res.source == "local_ssd"
    assert res.model_path == ssd / "model.gguf"


def test_download_model_bundle_lists_each_unique_repo_once(tmp_path, monkeypatch):
    fake_hub = types.ModuleType("huggingface_hub")
    list_calls: list[str] = []
    download_calls: list[tuple[str, str]] = []
    lock = threading.Lock()

    class _FakeHfApi:
        def __init__(self, token=None):
            self.token = token

        def list_repo_files(self, repo_id: str):
            with lock:
                list_calls.append(repo_id)
            if repo_id == "org/main":
                return [
                    "model-Q4_K_M-00001-of-00002.gguf",
                    "model-Q4_K_M-00002-of-00002.gguf",
                    "mmproj-F16.gguf",
                    "ngram/model-ngram-Q8_0.gguf",
                    "cvec-nht.gguf",
                ]
            if repo_id == "org/mtp-repo":
                return ["mtp-model-Q8_0.gguf"]
            raise AssertionError(f"Unexpected repo_id: {repo_id}")

    def _fake_download(repo_id: str, filename: str, local_dir: str, token=None):
        with lock:
            download_calls.append((repo_id, filename))
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"PAYLOAD")
        return str(dst)

    fake_hub.HfApi = _FakeHfApi
    fake_hub.hf_hub_download = _fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    bundle = download_model_bundle_to_drive(
        hf_repo="org/main",
        quant="Q4_K_M",
        fallback_quant=None,
        drive_models_dir=tmp_path,
        mmproj_repo="org/main",
        mmproj_filename="mmproj-F16.gguf",
        mtp_repo="org/mtp-repo",
        mtp_filename="mtp-model-Q8_0.gguf",
        ple_repo="org/main",
        ple_filename="ngram/model-ngram-Q8_0.gguf",
        control_vector_repo="org/main",
        control_vector_filename="cvec-nht.gguf",
        verify_sha256=True,
        max_workers=3,
    )
    assert isinstance(bundle, ModelBundlePaths)
    assert list_calls == ["org/main", "org/mtp-repo"]
    assert [p.name for p in bundle.shard_paths] == [
        "model-Q4_K_M-00001-of-00002.gguf",
        "model-Q4_K_M-00002-of-00002.gguf",
    ]
    assert bundle.mmproj_path is not None and bundle.mmproj_path.name == "mmproj-F16.gguf"
    assert bundle.mtp_path is not None and bundle.mtp_path.name == "mtp-model-Q8_0.gguf"
    assert bundle.ple_path is not None and bundle.ple_path.name == "model-ngram-Q8_0.gguf"
    assert (
        bundle.control_vector_path is not None
        and bundle.control_vector_path.name == "cvec-nht.gguf"
    )
    for p in (
        *bundle.shard_paths,
        bundle.mmproj_path,
        bundle.mtp_path,
        bundle.ple_path,
        bundle.control_vector_path,
    ):
        assert p.with_suffix(p.suffix + ".sha256").exists()


def test_download_model_bundle_runs_concurrently_and_preserves_shard_order(tmp_path, monkeypatch):
    fake_hub = types.ModuleType("huggingface_hub")
    barrier = threading.Barrier(3, timeout=5.0)
    shard2_done = threading.Event()
    completion_order: list[str] = []
    lock = threading.Lock()

    class _FakeHfApi:
        def __init__(self, token=None):
            pass

        def list_repo_files(self, repo_id: str):
            return [
                "m-Q4_K_M-00001-of-00002.gguf",
                "m-Q4_K_M-00002-of-00002.gguf",
                "mmproj-F16.gguf",
            ]

    def _fake_download(repo_id: str, filename: str, local_dir: str, token=None):
        barrier.wait()
        if filename.endswith("00001-of-00002.gguf"):
            assert shard2_done.wait(timeout=5.0), "shard 2 should finish before shard 1"
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(filename.encode("utf-8"))
        with lock:
            completion_order.append(filename)
        if filename.endswith("00002-of-00002.gguf"):
            shard2_done.set()
        return str(dst)

    fake_hub.HfApi = _FakeHfApi
    fake_hub.hf_hub_download = _fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    bundle = download_model_bundle_to_drive(
        hf_repo="org/concurrent",
        quant="Q4_K_M",
        fallback_quant=None,
        drive_models_dir=tmp_path,
        mmproj_repo="org/concurrent",
        mmproj_filename="mmproj-F16.gguf",
        max_workers=3,
    )
    assert completion_order.index("m-Q4_K_M-00002-of-00002.gguf") < completion_order.index(
        "m-Q4_K_M-00001-of-00002.gguf"
    )
    assert [p.name for p in bundle.shard_paths] == [
        "m-Q4_K_M-00001-of-00002.gguf",
        "m-Q4_K_M-00002-of-00002.gguf",
    ]


def test_download_gguf_propagates_exception_without_hanging_sibling(tmp_path, monkeypatch):
    fake_hub = types.ModuleType("huggingface_hub")
    release_sibling = threading.Event()
    entered_both = threading.Barrier(2, timeout=5.0)

    class _FakeHfApi:
        def __init__(self, token=None):
            pass

        def list_repo_files(self, repo_id: str):
            return [
                "m-Q4_K_M-00001-of-00002.gguf",
                "m-Q4_K_M-00002-of-00002.gguf",
            ]

    def _fake_download(repo_id: str, filename: str, local_dir: str, token=None):
        entered_both.wait()
        if filename.endswith("00002-of-00002.gguf"):
            raise RuntimeError("boom on shard 2")
        release_sibling.wait(timeout=5.0)
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"OK")
        return str(dst)

    fake_hub.HfApi = _FakeHfApi
    fake_hub.hf_hub_download = _fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    try:
        with pytest.raises(RuntimeError, match="boom on shard 2"):
            download_gguf_to_drive(
                hf_repo="org/failing",
                quant="Q4_K_M",
                fallback_quant=None,
                drive_models_dir=tmp_path,
                max_workers=2,
            )
    finally:
        release_sibling.set()


def test_download_model_bundle_cached_files_bypass_hub_api(tmp_path, monkeypatch):
    repo_dir = tmp_path / "org--cached"
    repo_dir.mkdir(parents=True)
    shard = repo_dir / "model-Q4_K_M.gguf"
    mmproj = repo_dir / "mmproj-F16.gguf"
    shard.write_bytes(b"WEIGHTS")
    mmproj.write_bytes(b"VISION")

    fake_hub = types.ModuleType("huggingface_hub")

    class _FailHfApi:
        def __init__(self, token=None):
            raise AssertionError("HfApi must not be called when all artifacts are cached")

    def _fail_download(*args, **kwargs):
        raise AssertionError("hf_hub_download must not be called when all artifacts are cached")

    fake_hub.HfApi = _FailHfApi
    fake_hub.hf_hub_download = _fail_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    bundle = download_model_bundle_to_drive(
        hf_repo="org/cached",
        quant="Q4_K_M",
        fallback_quant=None,
        drive_models_dir=tmp_path,
        mmproj_repo="org/cached",
        mmproj_filename="mmproj-F16.gguf",
    )
    assert bundle.shard_paths == (shard,)
    assert bundle.mmproj_path == mmproj


def test_download_model_bundle_partial_cache_lists_only_uncached_repo(tmp_path, monkeypatch):
    main_dir = tmp_path / "org--main"
    main_dir.mkdir(parents=True)
    shard = main_dir / "model-Q4_K_M.gguf"
    shard.write_bytes(b"CACHED_MAIN")

    list_calls: list[str] = []
    fake_hub = types.ModuleType("huggingface_hub")

    class _FakeHfApi:
        def __init__(self, token=None):
            pass

        def list_repo_files(self, repo_id: str):
            list_calls.append(repo_id)
            return ["mtp-model-Q8_0.gguf"]

    def _fake_download(repo_id: str, filename: str, local_dir: str, token=None):
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"MTP")
        return str(dst)

    fake_hub.HfApi = _FakeHfApi
    fake_hub.hf_hub_download = _fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    bundle = download_model_bundle_to_drive(
        hf_repo="org/main",
        quant="Q4_K_M",
        fallback_quant=None,
        drive_models_dir=tmp_path,
        mtp_repo="org/mtp",
        mtp_filename="mtp-model-Q8_0.gguf",
    )
    assert list_calls == ["org/mtp"]
    assert bundle.shard_paths == (shard,)
    assert bundle.mtp_path is not None and bundle.mtp_path.name == "mtp-model-Q8_0.gguf"


def test_sync_dir_skip_unchanged_copies_new_and_resized_only(tmp_path: Path, monkeypatch) -> None:
    import shutil

    from colab_llm.storage import sync_dir_skip_unchanged

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    (src / "sub").mkdir(parents=True)
    unchanged = src / "sub" / "a.bin"
    resized = src / "b.bin"
    unchanged.write_bytes(b"1234")
    resized.write_bytes(b"12345")

    copied_paths: list[str] = []
    real_copy2 = shutil.copy2

    def _spy_copy2(s, d, *args, **kwargs):
        copied_paths.append(Path(s).name)
        return real_copy2(s, d, *args, **kwargs)

    monkeypatch.setattr(shutil, "copy2", _spy_copy2)

    assert sync_dir_skip_unchanged(src, dst) == (2, 0)
    assert sorted(copied_paths) == ["a.bin", "b.bin"]

    copied_paths.clear()
    assert sync_dir_skip_unchanged(src, dst) == (0, 2)
    assert copied_paths == []

    resized.write_bytes(b"123456789")
    added = src / "c.bin"
    added.write_bytes(b"new")
    assert sync_dir_skip_unchanged(src, dst) == (2, 1)
    assert sorted(copied_paths) == ["b.bin", "c.bin"]
    assert (dst / "b.bin").read_bytes() == b"123456789"
    assert (dst / "c.bin").read_bytes() == b"new"


def test_sync_nv_cache_disabled_skips_drive_access(tmp_path: Path) -> None:
    from colab_llm.storage import start_nv_cache_sync, sync_nv_cache

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    (src / "k.bin").write_bytes(b"abc")

    assert sync_nv_cache(src, dst, enabled=False) == (0, 0)
    assert not dst.exists()
    assert start_nv_cache_sync(src, dst, enabled=False) is None
    assert not dst.exists()


def test_sync_nv_cache_handles_oserror_safely(tmp_path: Path, monkeypatch) -> None:
    import shutil

    from colab_llm.storage import start_nv_cache_sync, sync_nv_cache

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    (src / "k.bin").write_bytes(b"abc")

    def _boom(*_args, **_kwargs):
        raise OSError("drive fuse disconnect")

    monkeypatch.setattr(shutil, "copy2", _boom)

    assert sync_nv_cache(src, dst, enabled=True) == (0, 0)

    errors: list[OSError] = []
    thread = start_nv_cache_sync(src, dst, enabled=True, on_error=errors.append)
    assert thread is not None
    thread.join(timeout=5.0)
    assert len(errors) == 1
    assert "drive fuse disconnect" in str(errors[0])


def test_start_nv_cache_sync_single_writer_guard(tmp_path: Path, monkeypatch) -> None:
    import shutil
    import threading

    from colab_llm.storage import start_nv_cache_sync, sync_nv_cache

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    (src / "k.bin").write_bytes(b"abc")

    entered = threading.Event()
    release = threading.Event()
    real_copy2 = shutil.copy2

    def _slow_copy2(s, d, *args, **kwargs):
        entered.set()
        release.wait(timeout=5.0)
        return real_copy2(s, d, *args, **kwargs)

    monkeypatch.setattr(shutil, "copy2", _slow_copy2)

    first = start_nv_cache_sync(src, dst, enabled=True)
    assert first is not None
    assert entered.wait(timeout=5.0)

    assert start_nv_cache_sync(src, dst, enabled=True) is None
    assert sync_nv_cache(src, dst, enabled=True) == (0, 0)

    release.set()
    first.join(timeout=5.0)
    assert (dst / "k.bin").read_bytes() == b"abc"


def test_sync_dir_skip_unchanged_skips_vanishing_source_file(tmp_path: Path, monkeypatch) -> None:
    import shutil

    from colab_llm.storage import sync_dir_skip_unchanged

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    vanishing = src / "0_vanish.tmp"
    keeper = src / "1_keep.bin"
    vanishing.write_bytes(b"gone")
    keeper.write_bytes(b"kept")

    real_copy2 = shutil.copy2

    def _vanish_then_copy(s, d, *args, **kwargs):
        if Path(s).name == "0_vanish.tmp":
            Path(s).unlink()
            raise FileNotFoundError(str(s))
        return real_copy2(s, d, *args, **kwargs)

    monkeypatch.setattr(shutil, "copy2", _vanish_then_copy)

    assert sync_dir_skip_unchanged(src, dst) == (1, 0)
    assert (dst / "1_keep.bin").read_bytes() == b"kept"
    assert not (dst / "0_vanish.tmp").exists()
    assert list(dst.glob("*.tmp-*")) == []


@pytest.mark.parametrize(
    "sidecar_name",
    [
        "Qwen4-35B-A3B-Vision.strata",
        "Qwen4-35B-A3B-MTP.strata",
        "Qwen4-35B-A3B-DMTP5.strata",
        "Qwen4-35B-A3B-Engram-Q8.strata",
    ],
)
def test_download_bundle_hits_cache_for_strata_sidecars(
    tmp_path: Path, monkeypatch, sidecar_name: str
) -> None:
    repo_dir = tmp_path / "sc117--Qwen4-35B-A3B-abliterated-Strata"
    repo_dir.mkdir(parents=True)
    main_pack = repo_dir / "Qwen4-35B-A3B-SQ16.strata"
    main_pack.write_bytes(b"PACK")
    sidecar = repo_dir / sidecar_name
    sidecar.write_bytes(b"SIDECAR")
    # Ensure exact match beats a longer filename sharing a similar prefix.
    if sidecar_name == "Qwen4-35B-A3B-MTP.strata":
        (repo_dir / "Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata").write_bytes(b"OTHER")

    fake_hub = types.ModuleType("huggingface_hub")

    class _FailHfApi:
        def __init__(self, token=None):
            raise AssertionError("HfApi must not be called when .strata sidecar is cached")

    def _fail_download(*args, **kwargs):
        raise AssertionError("hf_hub_download must not be called when .strata sidecar is cached")

    fake_hub.HfApi = _FailHfApi
    fake_hub.hf_hub_download = _fail_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    bundle = download_model_bundle_to_drive(
        hf_repo="sc117/Qwen4-35B-A3B-abliterated-Strata",
        quant="SQ16",
        fallback_quant=None,
        drive_models_dir=tmp_path,
        mtp_filename=sidecar_name,
    )
    assert bundle.shard_paths == (main_pack,)
    assert bundle.mtp_path == sidecar


def test_resolve_aux_gguf_file_handles_strata_exact_and_suffix() -> None:
    from colab_llm.storage import _resolve_aux_gguf_file

    repo_files = [
        "Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata",
        "Qwen4-35B-A3B-MTP.strata",
        "sub/Qwen4-35B-A3B-Vision.strata",
    ]
    assert (
        _resolve_aux_gguf_file(repo_files, "Qwen4-35B-A3B-MTP.strata", label="MTP sidecar")
        == "Qwen4-35B-A3B-MTP.strata"
    )
    assert (
        _resolve_aux_gguf_file(repo_files, "Vision.strata", label="Vision sidecar")
        == "sub/Qwen4-35B-A3B-Vision.strata"
    )


def test_gsq_rco_1_of_2_cache_hit_with_separate_ple(tmp_path: Path, monkeypatch) -> None:
    repo_dir = tmp_path / "ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF"
    (repo_dir / "ngram").mkdir(parents=True)
    shard1 = repo_dir / "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
    ple = repo_dir / "ngram" / "Qwen4-35B-A3B-ngram-Q8_0.gguf"
    shard1.write_bytes(b"SHARD1")
    ple.write_bytes(b"PLE")

    fake_hub = types.ModuleType("huggingface_hub")

    class _FailHfApi:
        def __init__(self, token=None):
            raise AssertionError("HfApi must not be called for cached GSQ-RCO 1-of-2 + PLE")

    def _fail_download(*args, **kwargs):
        raise AssertionError("hf_hub_download must not be called for cached GSQ-RCO 1-of-2 + PLE")

    fake_hub.HfApi = _FailHfApi
    fake_hub.hf_hub_download = _fail_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    bundle = download_model_bundle_to_drive(
        hf_repo="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        quant="IQ3_S",
        fallback_quant=None,
        drive_models_dir=tmp_path,
        ple_filename="ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
    )
    assert bundle.shard_paths == (shard1,)
    assert bundle.ple_path == ple

    shards = download_gguf_to_drive(
        hf_repo="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        quant="IQ3_S",
        fallback_quant=None,
        drive_models_dir=tmp_path,
        ple_filename="ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
    )
    assert shards == (shard1,)


def test_gsq_rco_1_of_2_cache_hit_with_cross_repo_ple(tmp_path: Path, monkeypatch) -> None:
    main_dir = tmp_path / "org--gsq-main"
    ple_dir = tmp_path / "org--gsq-ple"
    main_dir.mkdir(parents=True)
    (ple_dir / "ngram").mkdir(parents=True)
    shard1 = main_dir / "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
    ple = ple_dir / "ngram" / "Qwen4-35B-A3B-ngram-Q8_0.gguf"
    shard1.write_bytes(b"SHARD1")
    ple.write_bytes(b"PLE")

    fake_hub = types.ModuleType("huggingface_hub")

    class _FailHfApi:
        def __init__(self, token=None):
            raise AssertionError("HfApi must not be called for cached cross-repo GSQ-RCO + PLE")

    fake_hub.HfApi = _FailHfApi
    fake_hub.hf_hub_download = lambda *a, **kw: (_ for _ in ()).throw(
        AssertionError("hf_hub_download must not be called")
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    bundle = download_model_bundle_to_drive(
        hf_repo="org/gsq-main",
        quant="IQ3_S",
        fallback_quant=None,
        drive_models_dir=tmp_path,
        ple_repo="org/gsq-ple",
        ple_filename="ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
    )
    assert bundle.shard_paths == (shard1,)
    assert bundle.ple_path == ple


def test_incomplete_genuine_multishard_still_misses_cache(tmp_path: Path, monkeypatch) -> None:
    repo_dir = tmp_path / "sc117--Qwen4-35B-A3B-abliterated-UD-GGUF"
    repo_dir.mkdir(parents=True)
    shard1 = repo_dir / "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"
    shard1.write_bytes(b"PARTIAL_SHARD1")

    list_calls: list[str] = []
    download_calls: list[str] = []
    fake_hub = types.ModuleType("huggingface_hub")

    class _FakeHfApi:
        def __init__(self, token=None):
            pass

        def list_repo_files(self, repo_id: str):
            list_calls.append(repo_id)
            return [
                "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
                "Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf",
            ]

    def _fake_download(repo_id: str, filename: str, local_dir: str, token=None):
        download_calls.append(filename)
        dst = Path(local_dir) / filename
        dst.write_bytes(b"DATA")
        return str(dst)

    fake_hub.HfApi = _FakeHfApi
    fake_hub.hf_hub_download = _fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    bundle = download_model_bundle_to_drive(
        hf_repo="sc117/Qwen4-35B-A3B-abliterated-UD-GGUF",
        quant="IQ2_XS",
        fallback_quant=None,
        drive_models_dir=tmp_path,
    )
    assert list_calls == ["sc117/Qwen4-35B-A3B-abliterated-UD-GGUF"]
    assert len(bundle.shard_paths) == 2
    assert "Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf" in download_calls

    list_calls.clear()
    download_calls.clear()
    shards = download_gguf_to_drive(
        hf_repo="sc117/Qwen4-35B-A3B-abliterated-UD-GGUF",
        quant="IQ2_XS",
        fallback_quant=None,
        drive_models_dir=tmp_path,
        skip_hub_check_if_cached=True,
    )
    assert list_calls == []
    assert len(shards) == 2


@pytest.mark.parametrize(
    "present_shards, ple_present",
    [
        (["M-IQ3_S-00001-of-00002.gguf"], False),
        (["M-IQ3_S-00002-of-00002.gguf"], True),
        (["M-IQ3_S-00001-of-00003.gguf", "M-IQ3_S-00003-of-00003.gguf"], True),
    ],
)
def test_find_cached_gguf_files_rejects_missing_ple_or_wrong_shard_gap(
    tmp_path: Path, present_shards: list[str], ple_present: bool
) -> None:
    from colab_llm.storage import _find_cached_gguf_files

    for name in present_shards:
        (tmp_path / name).write_bytes(b"DATA")
    if ple_present:
        (tmp_path / "ngram").mkdir()
        (tmp_path / "ngram" / "M-ngram-Q8_0.gguf").write_bytes(b"PLE")

    assert (
        _find_cached_gguf_files(
            tmp_path,
            quant="IQ3_S",
            allow_missing_last_shard=ple_present,
        )
        is None
    )


def test_prepare_model_warns_on_drive_direct_fallback(tmp_path: Path, monkeypatch, caplog) -> None:
    import logging

    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    shard = drive_dir / "model.gguf"
    shard.write_bytes(b"0" * 1_000)

    ssd_dir = tmp_path / "ssd"
    monkeypatch.setattr(
        "shutil.disk_usage", lambda _: (100_000_000_000, 95_000_000_000, 5_000_000_000)
    )

    with caplog.at_level(logging.WARNING, logger="colab_llm.storage"):
        res = prepare_model_for_serving(
            [shard],
            ssd_dir,
            prefer_local_ssd=True,
            reserve_bytes=12_000_000_000,
        )

    assert res.source == "drive_direct"
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    msg = warnings[0]
    assert "drive_direct" in msg
    assert "free=5.00 GB" in msg
    assert "required=12.00 GB" in msg
    assert "reserve=12.00 GB" in msg


def test_prepare_model_does_not_warn_when_already_on_local_ssd_or_opted_out(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    import logging

    local_dir = tmp_path / "local"
    local_dir.mkdir()
    shard = local_dir / "model.gguf"
    shard.write_bytes(b"0" * 1_000)
    monkeypatch.setattr("shutil.disk_usage", lambda _: (10_000, 9_500, 500))

    with caplog.at_level(logging.WARNING, logger="colab_llm.storage"):
        res_local = prepare_model_for_serving(
            [shard],
            tmp_path / "unused",
            prefer_local_ssd=True,
            already_on_local_ssd=True,
        )
        res_opt_out = prepare_model_for_serving(
            [shard],
            tmp_path / "unused",
            prefer_local_ssd=False,
        )

    assert res_local.source == "local_ssd"
    assert res_opt_out.source == "drive_direct"
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
