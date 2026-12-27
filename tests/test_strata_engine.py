"""Tests for Strata engine integration: install and cache, launch command, environment, model view, and server handle."""

import io
import json
import os
import subprocess
import sys
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from colab_llm import strata_engine
from colab_llm.hardware import GpuInfo
from colab_llm.profiles import resolve_profile
from colab_llm.storage import ModelPathResult
from colab_llm.strata_engine import (
    StrataServer,
    build_strata_env,
    build_strata_launch_cmd,
    build_strata_model_dir,
    needs_cuda12,
    resolve_strata_binary,
    start_strata_server,
    strata_install_url,
    write_strata_run_defaults,
)


def test_install_url_latest_and_tag():
    assert strata_install_url("latest").endswith("/releases/latest/download/install.sh")
    assert strata_install_url("v0.2.29").endswith("/releases/download/v0.2.29/install.sh")
    assert strata_install_url("0.2.29").endswith("/releases/download/0.2.29/install.sh")


@pytest.mark.parametrize("bad", ["", "../x", "v0.2", "latest; rm -rf /", "v0.2.29/../../x"])
def test_install_url_rejects_bad_version(bad):
    with pytest.raises(ValueError):
        strata_install_url(bad)


class _FakeInstall:
    """Fake Strata terminal whose file on disk marks it as installed."""

    def __init__(self, home: Path, version: str = "strata 0.2.29") -> None:
        self.home = home
        self.bin_path = home / ".local/bin/strata"
        self.data_home = home / ".local/share/strata"
        self.version = version
        self.install_calls: list[str] = []

    def install(self, version: str) -> None:
        self.install_calls.append(version)
        self.bin_path.parent.mkdir(parents=True, exist_ok=True)
        self.bin_path.write_text("#!/bin/sh\n", encoding="utf-8")
        (self.data_home / "components").mkdir(parents=True, exist_ok=True)
        (self.data_home / "components" / "engine.bin").write_bytes(b"engine")

    def version_fn(self, binary: Path) -> str | None:
        return self.version if binary.is_file() else None

    def resolve(self, version: str, drive_bin_dir: Path, install_fn=None):
        return resolve_strata_binary(
            version,
            drive_bin_dir,
            bin_path=self.bin_path,
            data_home=self.data_home,
            home=self.home,
            install_fn=install_fn or self.install,
            version_fn=self.version_fn,
        )


def test_resolve_reuses_working_binary_without_install(tmp_path: Path):
    fake = _FakeInstall(tmp_path / "home")
    fake.install("seed")
    fake.install_calls.clear()
    assert fake.resolve("v0.2.29", tmp_path / "drive") == (fake.bin_path, "strata 0.2.29")
    assert fake.install_calls == []


def test_resolve_installs_and_caches_pinned_tag(tmp_path: Path):
    fake = _FakeInstall(tmp_path / "home")
    drive = tmp_path / "drive"
    assert fake.resolve("v0.2.29", drive) == (fake.bin_path, "strata 0.2.29")
    assert fake.install_calls == ["v0.2.29"]
    assert (drive / "strata" / "v0.2.29.tar.gz").is_file()


def test_resolve_restores_pinned_tag_from_drive_tarball(tmp_path: Path):
    drive = tmp_path / "drive"
    _FakeInstall(tmp_path / "home1").resolve("v0.2.29", drive)
    fresh = _FakeInstall(tmp_path / "home2")
    assert fresh.resolve("v0.2.29", drive) == (fresh.bin_path, "strata 0.2.29")
    assert fresh.install_calls == []
    assert (fresh.data_home / "components" / "engine.bin").read_bytes() == b"engine"


def test_resolve_rejects_tar_traversal_and_logs_warning(tmp_path: Path, caplog):
    drive = tmp_path / "drive"
    cache = drive / "strata" / "v0.2.29.tar.gz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(cache, "w:gz") as tf:
        data = b"pwned"
        info = tarfile.TarInfo(name="../escape.txt")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    fresh = _FakeInstall(tmp_path / "home")
    with caplog.at_level("WARNING"):
        fresh.resolve("v0.2.29", drive)
    assert not (tmp_path / "escape.txt").exists()
    assert fresh.install_calls == ["v0.2.29"]
    assert "Strata cache restore failed" in caplog.text


def test_resolve_latest_installs_and_does_not_cache(tmp_path: Path):
    fake = _FakeInstall(tmp_path / "home")
    drive = tmp_path / "drive"
    fake.resolve("latest", drive)
    assert fake.install_calls == ["latest"]
    assert not (drive / "strata").exists()


def test_resolve_reinstalls_when_pinned_version_differs(tmp_path: Path):
    fake = _FakeInstall(tmp_path / "home", version="strata 0.2.28")
    fake.install("seed")
    fake.install_calls.clear()

    def install_new(version: str) -> None:
        fake.install(version)
        fake.version = "strata 0.2.29"

    assert fake.resolve("v0.2.29", tmp_path / "drive", install_fn=install_new)[1] == (
        "strata 0.2.29"
    )
    assert fake.install_calls == ["v0.2.29"]


def test_resolve_raises_when_install_leaves_no_working_binary(tmp_path: Path):
    fake = _FakeInstall(tmp_path / "home")
    with pytest.raises(RuntimeError, match="Strata install failed"):
        fake.resolve("latest", tmp_path / "drive", install_fn=lambda v: None)


ISTA = "ista-daslab/qwen4-35b-a3b-gsq-rco"
T4 = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb", "550.54.15")
BIN = Path("/root/.local/bin/strata")


def _strata_profile(mode="parallel"):
    return resolve_profile(ISTA, T4, mode, Path("profiles"), engine="strata")


def test_launch_cmd_exact_order():
    cmd = build_strata_launch_cmd(
        BIN, _strata_profile(), Path("/m"), Path("/d"), 18080, enable_vision=True
    )
    assert cmd == [
        str(BIN), "launch",
        "--model-path", str(Path("/m")),
        "--custom-label", ISTA.replace("/", "--"),
        "--data-dir", str(Path("/d")),
        "--context", "65536",
        "--kv", "int8",
        "--parallel", "2",
        "--mtp", "auto",
        "--vision", "on",
        "--tune", "skip",
        "--access", "local",
        "--port", "18080",
        "--api-key-env", "STRATA_API_KEY",
        "--no-tui", "--yes", "--restart",
        "--output", "json",
        "--family", "qwen4-35b-a3b", "--model", "GSQ-RCO-IQ2_S",
        "--set", "STRATA_SPEC_COST=1",
    ]  # fmt: skip


def test_launch_cmd_vision_off_and_set_and_effort():
    from dataclasses import replace

    profile = _strata_profile("single")
    profile = replace(
        profile,
        strata=replace(profile.strata, effort="low", set_args=("prefill=65536", "STRATA_X=1")),
    )
    cmd = build_strata_launch_cmd(BIN, profile, Path("/m"), Path("/d"), 1, enable_vision=False)
    assert cmd[cmd.index("--vision") + 1] == "off"
    assert cmd[-6:] == ["--effort", "low", "--set", "prefill=65536", "--set", "STRATA_X=1"]


def test_launch_cmd_never_contains_api_key():
    key = "sk-secret-123"
    env = build_strata_env(key, T4, base_env={})
    cmd = build_strata_launch_cmd(BIN, _strata_profile(), Path("/m"), Path("/d"), 1, True)
    assert env["STRATA_API_KEY"] == key
    assert not any(key in arg for arg in cmd)


def test_launch_cmd_requires_strata_profile():
    llama_profile = resolve_profile(ISTA, T4, "single", Path("profiles"))
    with pytest.raises(ValueError, match="strata"):
        build_strata_launch_cmd(BIN, llama_profile, Path("/m"), Path("/d"), 1, True)


@pytest.mark.parametrize(
    "arch,driver,expected",
    [
        ("sm_75", "550.54.15", True),
        ("sm_89", "580.65.06", False),
        ("sm_70", "590.10", True),
        ("sm_80", "", True),
        ("sm_90", "garbage", True),
    ],
)
def test_needs_cuda12(arch, driver, expected):
    gpu = GpuInfo("x", 1, "0.0", arch, "t4_16gb", driver)
    assert needs_cuda12(gpu) is expected


def test_env_sets_key_and_cuda12():
    env = build_strata_env("k", T4, base_env={"PATH": "/bin"})
    assert env == {"PATH": "/bin", "STRATA_API_KEY": "k", "STRATA_CUDA": "12"}
    new_gpu = GpuInfo("L4", 23034, "8.9", "sm_89", "l4_24gb", "580.65.06")
    assert "STRATA_CUDA" not in build_strata_env("k", new_gpu, base_env={})


def test_env_rejects_blank_key():
    with pytest.raises(ValueError, match="api_key"):
        build_strata_env("  ", T4, base_env={})


def _model_res(tmp_path: Path, **sidecars) -> ModelPathResult:
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    shards = []
    for name in ("m-00001-of-00002.gguf", "m-00002-of-00002.gguf"):
        (src / name).write_bytes(b"x")
        shards.append(src / name)
    extra = {}
    for key, name in sidecars.items():
        (src / name).write_bytes(b"y")
        extra[key] = src / name
    return ModelPathResult(
        model_path=shards[0], shard_paths=tuple(shards), use_no_mmap=False,
        source="local_ssd", **extra,
    )  # fmt: skip


def test_model_dir_holds_only_shards_and_mtp(tmp_path: Path):
    res = _model_res(
        tmp_path,
        ple_path="ngram-Q8_0.gguf",
        mmproj_path="mmproj.gguf",
        control_vector_path="cv.gguf",
        mtp_path="mtp.gguf",
    )
    view = tmp_path / "view"
    (view).mkdir()
    (view / "stale.gguf").write_bytes(b"old")
    assert build_strata_model_dir(res, view) == view
    assert sorted(p.name for p in view.iterdir()) == [
        "m-00001-of-00002.gguf", "m-00002-of-00002.gguf", "mtp.gguf",
    ]  # fmt: skip
    assert os.path.samefile(view / "mtp.gguf", res.mtp_path)


def test_model_dir_names_ple_as_missing_last_shard(tmp_path: Path):
    src = tmp_path / "src"
    (src / "ngram").mkdir(parents=True)
    shard1 = src / "Q-IQ2_S-00001-of-00002.gguf"
    shard1.write_bytes(b"x")
    ple = src / "ngram" / "Q-ngram-Q8_0.gguf"
    ple.write_bytes(b"p")
    res = ModelPathResult(
        model_path=shard1, shard_paths=(shard1,), use_no_mmap=False,
        source="local_ssd", ple_path=ple,
    )  # fmt: skip
    view = build_strata_model_dir(res, tmp_path / "view")
    assert sorted(p.name for p in view.iterdir()) == [
        "Q-IQ2_S-00001-of-00002.gguf", "Q-IQ2_S-00002-of-00002.gguf",
    ]  # fmt: skip
    assert os.path.samefile(view / "Q-IQ2_S-00002-of-00002.gguf", ple)


def test_model_dir_falls_back_to_symlink_when_hardlink_fails(tmp_path, monkeypatch):
    res = _model_res(tmp_path)
    linked: list[str] = []

    def no_hardlink(src, dst):
        raise OSError("cross-device link")

    def fake_symlink(src, dst):
        linked.append(Path(dst).name)
        Path(dst).write_bytes(b"x")

    monkeypatch.setattr(os, "link", no_hardlink)
    monkeypatch.setattr(os, "symlink", fake_symlink)
    build_strata_model_dir(res, tmp_path / "view")
    assert sorted(linked) == ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"]


def test_model_dir_duplicate_basename_raises(tmp_path: Path):
    res = _model_res(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    (other / "m-00001-of-00002.gguf").write_bytes(b"z")
    from dataclasses import replace

    res = replace(res, mtp_path=other / "m-00001-of-00002.gguf")
    with pytest.raises(ValueError, match="m-00001-of-00002.gguf"):
        build_strata_model_dir(res, tmp_path / "view")


def test_run_defaults_preserves_other_keys_and_clears_stale_aliases(tmp_path: Path):
    (tmp_path / "run-defaults.json").write_text(
        '{"undeclared_tool_calls": "call", "aliases": ["old-model"]}',
        encoding="utf-8",
    )
    path = write_strata_run_defaults(
        {"temp": 0.7, "top_p": 0.95, "top_k": 20.0, "min_p": 0.0}, tmp_path
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {
        "undeclared_tool_calls": "call",
        "sampling": {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
    }
    assert isinstance(data["sampling"]["top_k"], int)
    assert list(tmp_path.glob("*.tmp")) == []


def test_run_defaults_handles_corrupt_json_and_replaces_aliases(tmp_path: Path):
    (tmp_path / "run-defaults.json").write_text("{corrupt", encoding="utf-8")
    path = write_strata_run_defaults(
        {"temp": 0.6, "top_p": 0.9, "top_k": 40, "min_p": 0.05},
        tmp_path,
        aliases=["new-model"],
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {
        "aliases": ["new-model"],
        "sampling": {"temperature": 0.6, "top_p": 0.9, "top_k": 40, "min_p": 0.05},
    }
    assert list(tmp_path.glob("*.tmp")) == []


class _Launcher:
    def __init__(self, rc=None):
        self.rc = rc
        self.terminated = False

    def poll(self):
        return self.rc

    def terminate(self):
        self.terminated = True


def _server(launcher, probes):
    seq = list(probes)
    ticks = iter(range(0, 10_000, 15))
    return StrataServer(
        launcher,
        BIN,
        {"STRATA_API_KEY": "k"},
        18080,
        port_probe=lambda h, p: seq.pop(0),
        clock=lambda: float(next(ticks)),
    )


def test_poll_none_while_launcher_running_even_if_port_closed():
    srv = _server(_Launcher(rc=None), [False] * 10)
    assert [srv.poll() for _ in range(5)] == [None] * 5
    assert srv.pid is None


def test_poll_returns_launcher_failure_code():
    assert _server(_Launcher(rc=2), []).poll() == 2


def test_poll_tolerates_transient_port_failures():
    srv = _server(_Launcher(rc=0), [False, False, True, False, False])
    assert [srv.poll() for _ in range(5)] == [None] * 5


def test_poll_reports_dead_after_threshold_consecutive_failures():
    srv = _server(_Launcher(rc=0), [False, False, False, False])
    assert [srv.poll() for _ in range(4)] == [None, None, None, 1]


def test_terminate_runs_launch_stop(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs["env"]))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(strata_engine.subprocess, "run", fake_run)
    launcher = _Launcher(rc=None)
    _server(launcher, []).terminate()
    assert calls == [([str(BIN), "launch", "--stop"], {"STRATA_API_KEY": "k"})]
    assert launcher.terminated


def test_start_strata_server_writes_log(tmp_path: Path):
    log = tmp_path / "logs" / "strata.log"
    srv = start_strata_server(
        BIN, [sys.executable, "-c", "print('ok')"], dict(os.environ), 18080, log_path=log
    )
    srv._launcher.wait(timeout=30)
    assert log.read_text(encoding="utf-8").strip() == "ok"


def test_poll_tolerates_closed_port_right_after_launcher_returns():
    clock = iter([0.0, 0.5, 1.0, 1.5, 2.0])
    srv = StrataServer(
        _Launcher(rc=0), BIN, {}, 18080, port_probe=lambda h, p: False, clock=lambda: next(clock)
    )
    assert [srv.poll() for _ in range(5)] == [None] * 5


def test_poll_reports_dead_after_port_closed_for_grace_period():
    times = [0.0, 20.0, 44.0, 46.0]
    srv = StrataServer(
        _Launcher(rc=0), BIN, {}, 18080, port_probe=lambda h, p: False,
        failure_grace_s=45.0, clock=lambda: times.pop(0),
    )  # fmt: skip
    assert [srv.poll() for _ in range(4)] == [None, None, None, 1]


def test_resolve_leaves_no_partial_cache_when_tar_write_fails(tmp_path, monkeypatch):
    import tarfile

    def broken_add(self, *args, **kwargs):
        raise OSError("drive disconnected")

    monkeypatch.setattr(tarfile.TarFile, "add", broken_add)
    fake = _FakeInstall(tmp_path / "home")
    drive = tmp_path / "drive"
    fake.resolve("v0.2.29", drive)
    assert list((drive / "strata").iterdir()) == []


def test_default_install_pins_feed_for_tag(monkeypatch):
    seen = {}

    def fake_retrieve(url, dest):
        seen["url"] = url
        Path(dest).write_text("#!/bin/sh\n", encoding="utf-8")

    def fake_run(cmd, **kwargs):
        seen["env"] = kwargs["env"]
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(strata_engine.urllib.request, "urlretrieve", fake_retrieve)
    monkeypatch.setattr(strata_engine.subprocess, "run", fake_run)
    strata_engine._default_install("v0.2.29")
    assert seen["env"]["STRATA_FEED"] == (
        "https://github.com/Niko1221/Strata/releases/download/v0.2.29"
    )
    monkeypatch.delenv("STRATA_FEED", raising=False)
    strata_engine._default_install("latest")
    assert "STRATA_FEED" not in seen["env"]


def test_resolve_restores_cache_with_absolute_symlinks(tmp_path: Path):
    import io
    import tarfile

    home = tmp_path / "home"
    fake = _FakeInstall(home)
    drive = tmp_path / "drive"
    cache = drive / "strata" / "v0.2.29.tar.gz"
    cache.parent.mkdir(parents=True)
    with tarfile.open(cache, "w:gz") as tf:
        link = tarfile.TarInfo(".local/share/strata/terminal/current")
        link.type = tarfile.SYMTYPE
        link.linkname = "/root/.local/share/strata/terminal/0.2.29"
        tf.addfile(link)
        data = b"#!/bin/sh\n"
        info = tarfile.TarInfo(".local/bin/strata")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    assert fake.resolve("v0.2.29", drive) == (fake.bin_path, "strata 0.2.29")
    assert fake.install_calls == []


def test_start_without_log_never_uses_unread_pipe(monkeypatch):
    seen = {}

    def fake_popen(cmd, **kwargs):
        seen.update(kwargs)
        return subprocess.Popen

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    start_strata_server(BIN, ["strata"], {}, 18080, log_path=None)
    assert seen["stdout"] is not subprocess.PIPE


def test_run_defaults_lists_model_id_alias(tmp_path: Path):
    path = write_strata_run_defaults(
        {"temp": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.0}, tmp_path, aliases=[ISTA]
    )
    assert json.loads(path.read_text(encoding="utf-8"))["aliases"] == [ISTA]


def test_prepare_bytes_is_twice_the_shards(tmp_path: Path):
    from colab_llm.strata_engine import strata_prepare_bytes

    res = _model_res(tmp_path, ple_path="ngram.gguf")
    assert strata_prepare_bytes(res.shard_paths) == 4


def test_launch_cmd_names_the_build_of_the_files_present(tmp_path: Path):
    (tmp_path / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf").write_bytes(b"x")
    cmd = build_strata_launch_cmd(BIN, _strata_profile(), tmp_path, Path("/d"), 18080, False)
    assert cmd[cmd.index("--model") + 1] == "GSQ-RCO-IQ3_XXS"


@pytest.mark.parametrize(
    ("ram_gb", "keep"),
    [(12.7, 5), (24.0, 5), (31.9, 7), (32.0, None), (51.0, None), (167.0, None)],
)
def test_launch_cmd_keeps_ram_free_only_on_low_ram_runtimes(ram_gb, keep):
    cmd = build_strata_launch_cmd(
        BIN, _strata_profile(), Path("/m"), Path("/d"), 18080, False, system_ram_gb=ram_gb
    )
    keep_args = [a for a in cmd if a.startswith("STRATA_RAM_KEEP_GIB=")]
    if keep is None:
        assert keep_args == []
    else:
        assert keep_args == [f"STRATA_RAM_KEEP_GIB={keep}"]
        assert cmd[cmd.index(f"STRATA_RAM_KEEP_GIB={keep}") - 1] == "--set"


@pytest.mark.parametrize("ram_gb", [12.7, 167.0])
def test_launch_cmd_explicit_ram_keep_override_wins(ram_gb):
    from dataclasses import replace

    profile = _strata_profile("single")
    profile = replace(profile, strata=replace(profile.strata, set_args=("STRATA_RAM_KEEP_GIB=4",)))
    cmd = build_strata_launch_cmd(
        BIN, profile, Path("/m"), Path("/d"), 18080, False, system_ram_gb=ram_gb
    )
    assert [a for a in cmd if a.startswith("STRATA_RAM_KEEP_GIB=")] == ["STRATA_RAM_KEEP_GIB=4"]


@pytest.mark.parametrize(("ram_gb", "mmap"), [(12.7, True), (51.0, False)])
def test_launch_cmd_maps_ple_table_when_ram_cannot_hold_it(ram_gb, mmap):
    cmd = build_strata_launch_cmd(
        BIN, _strata_profile(), Path("/m"), Path("/d"), 18080, False, system_ram_gb=ram_gb
    )
    assert ("ple-io=mmap" in cmd) is mmap


@pytest.mark.parametrize(("ram_gb", "refuse"), [(12.7, True), (51.0, False)])
def test_launch_cmd_maps_experts_when_ram_cannot_hold_the_arena(ram_gb, refuse):
    cmd = build_strata_launch_cmd(
        BIN, _strata_profile(), Path("/m"), Path("/d"), 18080, False, system_ram_gb=ram_gb
    )
    assert ("mmap-experts=on" in cmd) is refuse
    assert "STRATA_ARENA_FILE_CACHE=0" not in cmd


@pytest.mark.parametrize(
    ("model_id", "files", "gpu", "ram_gb", "want_ple_io", "want_mmap_experts"),
    [
        (
            "alesha-pro/inkling-2-mini-gsq-rco-uncensored",
            ("m-00001-of-00002.gguf", "m-00002-of-00002.gguf"),
            T4,
            12.7,
            False,
            False,
        ),
        (
            "davidau/inkling-2-mini-26b",
            ("m-00001-of-00002.gguf", "m-00002-of-00002.gguf"),
            T4,
            12.7,
            False,
            False,
        ),
        ("ista-daslab/qwen4-35b-a3b-gsq-rco", (), T4, 12.7, True, True),
        ("sc117/qwen4-35b-a3b-abliterated-strata", ("model.strata",), T4, 12.7, True, False),
        (
            "sc117/qwen4-35b-a3b-abliterated-ud",
            (),
            GpuInfo("L4", 23034, "8.9", "sm_89", "l4_24gb", "580.65.06"),
            12.7,
            False,
            True,
        ),
        (
            "sc117/qwen4-35b-a3b-abliterated-ud",
            ("Q-UD-IQ4_XS-00001-of-00002.gguf", "Q-UD-IQ4_XS-00002-of-00002.gguf"),
            GpuInfo("L4", 23034, "8.9", "sm_89", "l4_24gb", "580.65.06"),
            12.7,
            True,
            True,
        ),
        (
            "sc117/qwen4-35b-a3b-abliterated-ud",
            ("Q-UD-IQ3_XXS-00001-of-00002.gguf",),
            GpuInfo("L4", 23034, "8.9", "sm_89", "l4_24gb", "580.65.06"),
            12.7,
            True,
            True,
        ),
        (
            "sc117/qwen4-35b-a3b-abliterated-ud",
            ("Q-UD-IQ4_XS-00001-of-00001.gguf",),
            GpuInfo("L4", 23034, "8.9", "sm_89", "l4_24gb", "580.65.06"),
            12.7,
            False,
            True,
        ),
        (
            "sc117/qwen4-35b-a3b-abliterated-ud",
            ("Q-UD-IQ4_XS.gguf",),
            GpuInfo("L4", 23034, "8.9", "sm_89", "l4_24gb", "580.65.06"),
            12.7,
            False,
            True,
        ),
        (
            "alesha-pro/qwen3.8-flash-next-abliterated-gsq-rco",
            ("FN-Q2_0-00001-of-00002.gguf", "FN-Q2_0-00002-of-00002.gguf"),
            GpuInfo("L4", 23034, "8.9", "sm_89", "l4_24gb", "580.65.06"),
            12.7,
            True,
            True,
        ),
        (
            "alesha-pro/qwen3.8-flash-next-abliterated-gsq-rco-coder",
            ("FNC-IQ1_M-00001-of-00002.gguf", "FNC-IQ1_M-00002-of-00002.gguf"),
            GpuInfo("L4", 23034, "8.9", "sm_89", "l4_24gb", "580.65.06"),
            12.7,
            True,
            True,
        ),
        (
            "alesha-pro/qwen3.8-flash-next-abliterated-gsq-rco",
            ("FN-Q2_0-00001-of-00002.gguf", "FN-Q2_0-00002-of-00002.gguf"),
            GpuInfo("L4", 23034, "8.9", "sm_89", "l4_24gb", "580.65.06"),
            32.0,
            False,
            False,
        ),
        (
            "alesha-pro/qwen3.8-flash-next-abliterated-gsq-rco-coder",
            ("FNC-IQ1_M-00001-of-00002.gguf", "FNC-IQ1_M-00002-of-00002.gguf"),
            GpuInfo("L4", 23034, "8.9", "sm_89", "l4_24gb", "580.65.06"),
            32.0,
            False,
            False,
        ),
    ],
)
def test_launch_cmd_gates_low_ram_flags_by_engine_capability(
    tmp_path: Path,
    model_id: str,
    files: tuple[str, ...],
    gpu: GpuInfo,
    ram_gb: float,
    want_ple_io: bool,
    want_mmap_experts: bool,
) -> None:
    profile = resolve_profile(model_id, gpu, "single", Path("profiles"), engine="strata")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    for name in files:
        (model_dir / name).touch()
    cmd = build_strata_launch_cmd(
        BIN, profile, model_dir, tmp_path / "data", 18080, False, system_ram_gb=ram_gb
    )
    assert ("ple-io=mmap" in cmd) is want_ple_io
    assert ("mmap-experts=on" in cmd) is want_mmap_experts


def test_launch_cmd_explicit_ple_io_and_mmap_experts_overrides_win(tmp_path: Path) -> None:
    from dataclasses import replace

    l4 = GpuInfo("L4", 23034, "8.9", "sm_89", "l4_24gb", "580.65.06")
    profile = resolve_profile(
        "sc117/qwen4-35b-a3b-abliterated-ud", l4, "single", Path("profiles"), engine="strata"
    )
    profile = replace(
        profile,
        strata=replace(profile.strata, set_args=("ple-io=direct", "mmap-experts=off")),
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "Q-UD-IQ4_XS-00001-of-00002.gguf").touch()
    (model_dir / "Q-UD-IQ4_XS-00002-of-00002.gguf").touch()
    cmd = build_strata_launch_cmd(
        BIN, profile, model_dir, tmp_path / "data", 18080, False, system_ram_gb=12.7
    )
    assert [a for a in cmd if a.startswith("ple-io=")] == ["ple-io=direct"]
    assert [a for a in cmd if a.startswith("mmap-experts=")] == ["mmap-experts=off"]


@pytest.mark.parametrize(
    ("model_id", "gpu", "enable_vision", "want_vision"),
    [
        ("ista-daslab/qwen4-35b-a3b-gsq-rco", T4, True, "on"),
        ("ista-daslab/qwen4-35b-a3b-gsq-rco", T4, False, "off"),
        (
            "sc117/qwen4-35b-a3b-abliterated-ud",
            GpuInfo("L4", 23034, "8.9", "sm_89", "l4_24gb", "580.65.06"),
            True,
            "off",
        ),
        ("sc117/qwen4-35b-a3b-abliterated-strata", T4, True, "off"),
        ("davidau/inkling-2-mini-26b", T4, True, "off"),
    ],
)
def test_launch_cmd_aligns_vision_flag_with_profile_has_vision(
    model_id: str, gpu: GpuInfo, enable_vision: bool, want_vision: str
) -> None:
    profile = resolve_profile(model_id, gpu, "single", Path("profiles"), engine="strata")
    cmd = build_strata_launch_cmd(
        BIN, profile, Path("/m"), Path("/d"), 18080, enable_vision=enable_vision
    )
    assert cmd[cmd.index("--vision") + 1] == want_vision


def test_strata_data_home_follows_xdg_data_home(tmp_path: Path, monkeypatch) -> None:
    from colab_llm.strata_engine import strata_data_home

    assert strata_data_home({"XDG_DATA_HOME": str(tmp_path)}) == tmp_path / "strata"
    assert strata_data_home({"XDG_DATA_HOME": ""}) == Path.home() / ".local" / "share" / "strata"
    assert strata_data_home({}) == Path.home() / ".local" / "share" / "strata"

    home = tmp_path / "home"
    bin_path = home / ".local" / "bin" / "strata"
    xdg_in_home = home / "custom-data"
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg_in_home))
    custom_data = xdg_in_home / "strata"
    drive = tmp_path / "drive"

    def fake_install(version: str) -> None:
        bin_path.parent.mkdir(parents=True, exist_ok=True)
        bin_path.write_text("#!/bin/sh\n", encoding="utf-8")
        (custom_data / "components").mkdir(parents=True, exist_ok=True)
        (custom_data / "components" / "engine.bin").write_bytes(b"ok")

    seen_data = None
    orig_add = tarfile.TarFile.add

    def spy_add(self, name, *args, **kwargs):
        nonlocal seen_data
        if Path(name) == custom_data:
            seen_data = Path(name)
        return orig_add(self, name, *args, **kwargs)

    monkeypatch.setattr(tarfile.TarFile, "add", spy_add)
    resolve_strata_binary(
        "v0.2.44",
        drive,
        bin_path=bin_path,
        home=home,
        install_fn=fake_install,
        version_fn=lambda p: "strata 0.2.44" if p.is_file() else None,
    )
    assert seen_data == custom_data


def test_strata_log_sources_follow_xdg_state_home(tmp_path: Path) -> None:
    from colab_llm.strata_engine import strata_log_sources

    sources = strata_log_sources({"XDG_STATE_HOME": str(tmp_path)})
    assert (tmp_path / "strata" / "launch", "*.log") in sources
    assert (tmp_path / "strata" / "launch", "*.json") in sources
    assert (tmp_path / "strata" / "runtime", "*.server.log") in sources
    assert all(p.endswith(".log") for d, p in sources if d.name == "runtime")
    home_default = strata_log_sources({})[0][0]
    assert home_default == Path.home() / ".local" / "state" / "strata" / "launch"


def test_fetch_strata_metrics_sends_the_key_and_returns_none_when_down() -> None:
    import http.server
    import threading

    from colab_llm.strata_engine import fetch_strata_metrics

    seen: dict[str, str | None] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen["path"], seen["auth"] = self.path, self.headers.get("Authorization")
            body = json.dumps({"totals": {"output_tokens": 3}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_address[1]
        assert fetch_strata_metrics(port, "k1") == {"totals": {"output_tokens": 3}}
        assert seen == {"path": "/metrics", "auth": "Bearer k1"}
    finally:
        srv.shutdown()
        srv.server_close()
    assert fetch_strata_metrics(port, "k1", timeout=0.5) is None


def test_resolve_does_not_take_a_longer_version_for_the_pinned_one(tmp_path: Path):
    fake = _FakeInstall(tmp_path / "home", version="strata 0.2.29 (build 0.1.78)")
    fake.install("seed")
    fake.install_calls.clear()

    def install_pinned(version: str) -> None:
        fake.install(version)
        fake.version = "strata 0.2.2 (build 0.1.70)"

    assert fake.resolve("v0.2.2", tmp_path / "drive", install_fn=install_pinned)[1] == (
        "strata 0.2.2 (build 0.1.70)"
    )
    assert fake.install_calls == ["v0.2.2"]


def test_strata_prepare_bytes_counts_only_what_is_left_to_write(tmp_path: Path):
    from colab_llm.strata_engine import strata_prepare_bytes

    shard = tmp_path / "m.gguf"
    shard.write_bytes(b"0" * 100)
    data = tmp_path / "strata-data"
    assert strata_prepare_bytes([shard], data) == 200
    (data / "models").mkdir(parents=True)
    (data / "models" / "trunk.gguf").write_bytes(b"0" * 150)
    assert strata_prepare_bytes([shard], data) == 50
    (data / "packs").mkdir()
    (data / "packs" / "experts.bin").write_bytes(b"0" * 80)
    assert strata_prepare_bytes([shard], data) == 0


def test_strata_server_wait_returns_once_the_port_closes_and_times_out_otherwise():
    import subprocess

    from colab_llm.strata_engine import StrataServer

    class _Launcher:
        def poll(self):
            return 0

    port_open = iter([True, True, False])
    srv = StrataServer(_Launcher(), Path("strata"), {}, 1, port_probe=lambda h, p: next(port_open))
    assert srv.wait(timeout=5, interval=0) == 0
    stuck = StrataServer(_Launcher(), Path("strata"), {}, 1, port_probe=lambda h, p: True)
    with pytest.raises(subprocess.TimeoutExpired):
        stuck.wait(timeout=0.05, interval=0.01)


def test_ensure_strata_tokenizer_keeps_raw_hf_files_under_models_dir(tmp_path: Path, monkeypatch):
    import sys
    import types

    from colab_llm.strata_engine import ensure_strata_tokenizer

    calls: list[str] = []

    def fake_snapshot_download(repo_id, allow_patterns, local_dir, token=None):
        calls.append(local_dir)
        tok = Path(local_dir) / "tokenizer"
        tok.mkdir(parents=True, exist_ok=True)
        (tok / "tokenizer.json").write_text(
            json.dumps(
                {
                    "model": {"vocab": {"a": 0, "b": 2}, "merges": [["a", "b"]]},
                    "added_tokens": [{"id": 3, "content": "<|eos|>", "special": True}],
                }
            ),
            encoding="utf-8",
        )
        (tok / "merges.txt").write_bytes(b"a b\n")

    fake_hub = types.SimpleNamespace(snapshot_download=fake_snapshot_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    data_dir = tmp_path / "strata-data"
    tok_dir = ensure_strata_tokenizer(
        "SC117/Qwen4-35B-A3B-abliterated-Strata",
        data_dir,
        "sc117/qwen4-35b-a3b-abliterated-strata",
    )

    raw_tok_dir = data_dir / "models" / "qwen4-35b-a3b" / "tokenizer"
    assert calls == [str(data_dir / "models" / "qwen4-35b-a3b")]
    assert (raw_tok_dir / "tokenizer.json").is_file()
    assert (raw_tok_dir / "merges.txt").read_bytes() == b"a b\n"
    assert tok_dir == (
        data_dir
        / "packs"
        / "qwen4-35b-a3b-custom-sc117-qwen4-35b-a3b-abliterated-strata"
        / "tokenizer"
    )
    assert (tok_dir / "merges.txt").read_bytes() == b"a b"
    vocab = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8"))
    token_types = json.loads((tok_dir / "token_type.json").read_text(encoding="utf-8"))
    assert vocab == {"a": 0, "b": 2, "<|eos|>": 3, "<|unused_1|>": 1}
    assert token_types == [1, 1, 1, 3]

    ensure_strata_tokenizer(
        "SC117/Qwen4-35B-A3B-abliterated-Strata",
        data_dir,
        "sc117/qwen4-35b-a3b-abliterated-strata",
    )
    assert len(calls) == 1


@pytest.mark.parametrize("raw_merges", [b"a b\n", b"a b\r\n"])
def test_ensure_strata_tokenizer_strips_trailing_nl_without_redownload_loop(
    tmp_path: Path, monkeypatch, raw_merges: bytes
) -> None:
    import types

    from colab_llm.strata_engine import ensure_strata_tokenizer

    calls: list[str] = []

    def fake_snapshot_download(repo_id, allow_patterns, local_dir, token=None):
        calls.append(local_dir)
        tok = Path(local_dir) / "tokenizer"
        tok.mkdir(parents=True, exist_ok=True)
        (tok / "tokenizer.json").write_text(
            json.dumps({"model": {"vocab": {"a": 0, "b": 1}}, "added_tokens": []}),
            encoding="utf-8",
        )
        (tok / "merges.txt").write_bytes(raw_merges)

    fake_hub = types.SimpleNamespace(snapshot_download=fake_snapshot_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    data_dir = tmp_path / "strata-data"
    tok_dir = ensure_strata_tokenizer(
        "org/repo", data_dir, "org/model", family_slug="custom-family"
    )
    raw_merges_path = data_dir / "models" / "custom-family" / "tokenizer" / "merges.txt"
    assert calls == [str(data_dir / "models" / "custom-family")]
    assert raw_merges_path.read_bytes() == raw_merges
    assert (tok_dir / "merges.txt").read_bytes() == b"a b"
    assert not (data_dir / "models" / "qwen4-35b-a3b").exists()

    ensure_strata_tokenizer("org/repo", data_dir, "org/model", family_slug="custom-family")
    assert len(calls) == 1

    (tok_dir / "merges.txt").write_bytes(raw_merges)
    ensure_strata_tokenizer("org/repo", data_dir, "org/model", family_slug="custom-family")
    assert len(calls) == 1
    assert (tok_dir / "merges.txt").read_bytes() == b"a b"
    assert raw_merges_path.read_bytes() == raw_merges


def test_strata_health_ok_verifies_service_identity():
    payload_box: list[tuple[int, dict]] = [(200, {"service": "strata", "status": "ok"})]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            return

        def do_GET(self) -> None:
            status, body = payload_box[0]
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        assert strata_engine._strata_health_ok("127.0.0.1", port) is True
        payload_box[0] = (200, {"status": "ok"})
        assert strata_engine._strata_health_ok("127.0.0.1", port) is False
        payload_box[0] = (503, {"service": "strata", "status": "loading"})
        assert strata_engine._strata_health_ok("127.0.0.1", port) is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_find_strata_pid_reads_newest_live_ready_json_only(tmp_path: Path):
    rt = tmp_path / "strata" / "runtime"
    rt.mkdir(parents=True)
    (rt / "launch-old-1.ready.json").write_text(
        json.dumps({"bound_port": 18080, "created_at": 10.0, "pid": 111}),
        encoding="utf-8",
    )
    (rt / "launch-new-2.ready.json").write_text(
        json.dumps({"bound_port": 18080, "created_at": 20.0, "pid": 222}),
        encoding="utf-8",
    )
    (rt / "launch-dead-3.ready.json").write_text(
        json.dumps({"bound_port": 18080, "created_at": 30.0, "pid": 333}),
        encoding="utf-8",
    )
    (rt / "launch-other-4.ready.json").write_text(
        json.dumps({"bound_port": 19000, "created_at": 40.0, "pid": 444}),
        encoding="utf-8",
    )
    (rt / "launch-secret.json").write_text(
        json.dumps({"bound_port": 18080, "created_at": 50.0, "pid": 555, "token": "nope"}),
        encoding="utf-8",
    )
    env = {"XDG_STATE_HOME": str(tmp_path)}
    alive = {111, 222, 444, 555}
    assert strata_engine._find_strata_pid(18080, env, alive_fn=lambda p: p in alive) == 222
    assert strata_engine._find_strata_pid(9999, env, alive_fn=lambda p: p in alive) is None

    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        srv = StrataServer(
            proc,
            Path("strata"),
            env,
            18080,
            port_probe=lambda h, p: True,
            pid_probe=lambda p, e: strata_engine._find_strata_pid(
                p, e, alive_fn=lambda x: x == 222
            ),
        )
        assert srv.pid == 222
    finally:
        proc.wait(timeout=5)


def test_strata_health_ok_checks_loaded_flag_backcompat():
    payload_box: list[tuple[int, dict]] = [
        (200, {"service": "strata", "status": "ok", "loaded": True})
    ]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            return

        def do_GET(self) -> None:
            status, body = payload_box[0]
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        assert strata_engine._strata_health_ok("127.0.0.1", port) is True
        payload_box[0] = (200, {"service": "strata", "status": "ok", "loaded": False})
        assert strata_engine._strata_health_ok("127.0.0.1", port) is False
        payload_box[0] = (200, {"service": "strata", "status": "ok", "loaded": None})
        assert strata_engine._strata_health_ok("127.0.0.1", port) is False
        payload_box[0] = (200, {"service": "strata", "status": "ok", "loaded": 1})
        assert strata_engine._strata_health_ok("127.0.0.1", port) is False
        payload_box[0] = (200, {"service": "strata", "status": "ok"})
        assert strata_engine._strata_health_ok("127.0.0.1", port) is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_poll_allows_slow_startup_while_pid_alive_then_fails_post_ready_crash():
    t_slow = [0.0, 30.0, 60.0, 120.0, 599.0, 601.0]
    slow = StrataServer(
        _Launcher(rc=0),
        BIN,
        {},
        18080,
        failure_grace_s=45.0,
        startup_grace_s=600.0,
        port_probe=lambda h, p: False,
        pid_probe=lambda p, e: 4242,
        clock=lambda: t_slow.pop(0),
    )
    assert [slow.poll() for _ in range(6)] == [None, None, None, None, None, 1]

    t_dead = [0.0, 20.0, 44.0, 46.0]
    dead = StrataServer(
        _Launcher(rc=0),
        BIN,
        {},
        18080,
        failure_grace_s=45.0,
        startup_grace_s=600.0,
        port_probe=lambda h, p: False,
        pid_probe=lambda p, e: None,
        clock=lambda: t_dead.pop(0),
    )
    assert [dead.poll() for _ in range(4)] == [None, None, None, 1]

    probes = [True, False, False, False]
    t_crash = [0.0, 10.0, 54.0, 56.0]
    crashed = StrataServer(
        _Launcher(rc=0),
        BIN,
        {},
        18080,
        failure_grace_s=45.0,
        startup_grace_s=600.0,
        port_probe=lambda h, p: probes.pop(0),
        pid_probe=lambda p, e: 4242,
        clock=lambda: t_crash.pop(0),
    )
    assert [crashed.poll() for _ in range(4)] == [None, None, None, 1]


def test_resolve_logs_warning_when_cache_save_fails_outside_home(tmp_path: Path, caplog):
    home = tmp_path / "home"
    outside_bin = tmp_path / "outside" / "strata"
    drive = tmp_path / "drive"

    def install_outside(version: str) -> None:
        outside_bin.parent.mkdir(parents=True, exist_ok=True)
        outside_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    with caplog.at_level("WARNING"):
        res_bin, res_ver = resolve_strata_binary(
            "v0.2.44",
            drive,
            bin_path=outside_bin,
            data_home=tmp_path / "outside-data",
            home=home,
            install_fn=install_outside,
            version_fn=lambda p: "strata 0.2.44" if p.is_file() else None,
        )
    assert (res_bin, res_ver) == (outside_bin, "strata 0.2.44")
    assert "Strata cache save failed" in caplog.text
    assert "ValueError" in caplog.text
    assert not (drive / "strata" / "v0.2.44.tar.gz.partial").exists()
    assert not (drive / "strata" / "v0.2.44.tar.gz").exists()


@pytest.mark.parametrize("simulate_pre_312", [False, True])
@pytest.mark.parametrize(
    "case",
    [
        "symlink_then_child",
        "nested_symlink_then_child",
        "dot_prefixed_symlink_child",
        "dotdot_through_symlink",
        "reverse_order_child_then_symlink",
        "hardlink_through_symlink",
        "hardlink_to_symlink",
        "overwrite_symlink_with_file",
    ],
)
def test_safe_extract_tar_rejects_symlink_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, simulate_pre_312: bool, case: str
):
    if simulate_pre_312:
        if hasattr(tarfile, "fully_trusted_filter"):
            monkeypatch.setattr(
                tarfile.TarFile,
                "extraction_filter",
                staticmethod(tarfile.fully_trusted_filter),
                raising=False,
            )
        monkeypatch.delattr(tarfile, "tar_filter", raising=False)

    outside = tmp_path / "outside"
    outside.mkdir()
    target = tmp_path / "home"
    target.mkdir()

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:

        def add_sym(name: str, linkname: str) -> None:
            info = tarfile.TarInfo(name=name)
            info.type = tarfile.SYMTYPE
            info.linkname = linkname
            tf.addfile(info)

        def add_lnk(name: str, linkname: str) -> None:
            info = tarfile.TarInfo(name=name)
            info.type = tarfile.LNKTYPE
            info.linkname = linkname
            tf.addfile(info)

        def add_file(name: str) -> None:
            data = b"pwned"
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

        if case == "symlink_then_child":
            add_sym("a", str(outside) if str(outside).startswith("/") else "/outside")
            add_file("a/pwn.txt")
        elif case == "nested_symlink_then_child":
            add_sym("x/y", "/outside")
            add_file("x/y/file.txt")
        elif case == "dot_prefixed_symlink_child":
            add_sym("a", "/outside")
            add_file("./a/pwn.txt")
        elif case == "dotdot_through_symlink":
            add_sym("a", "/outside")
            add_file("a/sub/../pwn.txt")
        elif case == "reverse_order_child_then_symlink":
            add_file("a/pwn.txt")
            add_sym("a", "/outside")
        elif case == "hardlink_through_symlink":
            add_sym("a", "/outside")
            add_lnk("pwn.txt", "a/secret.txt")
        elif case == "hardlink_to_symlink":
            add_sym("a", "/outside")
            add_lnk("pwn.txt", "a")
        elif case == "overwrite_symlink_with_file":
            add_sym("a", "/outside")
            add_file("a")

    buf.seek(0)
    with tarfile.open(fileobj=buf, mode="r:gz") as tf, pytest.raises(tarfile.TarError):
        strata_engine._safe_extract_tar(tf, target)
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("simulate_pre_312", [False, True])
def test_safe_extract_tar_allows_strata_abs_symlink_and_sibling_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, simulate_pre_312: bool
):
    if simulate_pre_312:
        if hasattr(tarfile, "fully_trusted_filter"):
            monkeypatch.setattr(
                tarfile.TarFile,
                "extraction_filter",
                staticmethod(tarfile.fully_trusted_filter),
                raising=False,
            )
        monkeypatch.delattr(tarfile, "tar_filter", raising=False)

    target = tmp_path / "home"
    target.mkdir()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        sym = tarfile.TarInfo(".local/share/strata/terminal/current")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "/root/.local/share/strata/terminal/0.2.44"
        tf.addfile(sym)

        data = b"engine"
        f_sib = tarfile.TarInfo(".local/share/strata/terminal/0.2.44/engine")
        f_sib.size = len(data)
        tf.addfile(f_sib, io.BytesIO(data))

        f_pref = tarfile.TarInfo(".local/share/strata/terminal/current-extra/ok")
        f_pref.size = len(data)
        tf.addfile(f_pref, io.BytesIO(data))

    buf.seek(0)
    with tarfile.open(fileobj=buf, mode="r:gz") as tf:
        strata_engine._safe_extract_tar(tf, target)
    assert (target / ".local/share/strata/terminal/0.2.44/engine").read_bytes() == b"engine"
    assert (target / ".local/share/strata/terminal/current-extra/ok").read_bytes() == b"engine"


def test_pid_alive_verifies_proc_cmdline_and_rejects_reused_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    proc_root = tmp_path / "proc"
    for pid, cmdline in (
        (1001, b"/usr/bin/python3\x00-m\x00http.server\x008080\x00"),
        (1002, b"/usr/bin/python3\x00-m\x00serve.server\x00--port\x0018080\x00"),
        (1003, b"/root/.local/bin/strata\x00serve\x00"),
        (1004, b""),
    ):
        d = proc_root / str(pid)
        d.mkdir(parents=True)
        (d / "cmdline").write_bytes(cmdline)

    monkeypatch.setattr(strata_engine.os, "kill", lambda pid, sig: None)
    assert strata_engine._pid_alive(1001, proc_root=proc_root) is False
    assert strata_engine._pid_alive(1002, proc_root=proc_root) is True
    assert strata_engine._pid_alive(1003, proc_root=proc_root) is True
    assert strata_engine._pid_alive(1004, proc_root=proc_root) is False
    assert strata_engine._pid_alive(9999, proc_root=proc_root) is False
    assert strata_engine._pid_alive(1001, proc_root=tmp_path / "no-proc") is True


def test_latest_strata_log_path_picks_newest_non_empty_log(tmp_path: Path):
    launch_dir = tmp_path / "strata" / "launch"
    runtime_dir = tmp_path / "strata" / "runtime"
    launch_dir.mkdir(parents=True)
    runtime_dir.mkdir(parents=True)
    env = {"XDG_STATE_HOME": str(tmp_path)}
    assert strata_engine.latest_strata_log_path(env) is None

    setup_log = launch_dir / "qwen.setup.log"
    setup_log.write_text("downloading pack\n", encoding="utf-8")
    os.utime(setup_log, (100.0, 100.0))

    engine_log = launch_dir / "qwen.engine.log"
    engine_log.write_text("loading weights\n", encoding="utf-8")
    os.utime(engine_log, (200.0, 200.0))

    empty_log = launch_dir / "qwen2.engine.log"
    empty_log.write_text("", encoding="utf-8")
    os.utime(empty_log, (300.0, 300.0))
    cfg_json = launch_dir / "qwen.json"
    cfg_json.write_text('{"token": "secret"}', encoding="utf-8")
    os.utime(cfg_json, (400.0, 400.0))

    assert strata_engine.latest_strata_log_path(env) == engine_log

    srv_log = runtime_dir / "default.server.log"
    srv_log.write_text("server listening\n", encoding="utf-8")
    os.utime(srv_log, (500.0, 500.0))
    assert strata_engine.latest_strata_log_path(env) == srv_log


def test_strata_vision_override_disables_vision_despite_mmproj(tmp_path: Path) -> None:
    from colab_llm.profiles import resolve_profile

    gpu = GpuInfo("NVIDIA A100-SXM4-40GB", 40960, "8.0", "sm_80", "a100_40gb", "580.82.07")
    profile = resolve_profile(
        "sc117/qwen4-35b-a3b-abliterated-ud",
        gpu,
        "single",
        Path("profiles"),
        engine="strata",
    )
    assert profile.has_vision is True
    assert profile.strata is not None
    assert profile.strata.vision is False
    cmd = strata_engine.build_strata_launch_cmd(
        Path("/usr/bin/strata"),
        profile,
        tmp_path / "model",
        tmp_path / "data",
        port=18080,
        enable_vision=True,
    )
    idx = cmd.index("--vision")
    assert cmd[idx + 1] == "off"


def test_build_strata_env_sets_qwen4_mtp_sidecar(tmp_path: Path) -> None:
    gpu = GpuInfo("NVIDIA A100-SXM4-40GB", 40960, "8.0", "sm_80", "a100_40gb", "580.82.07")
    sidecar = tmp_path / "mtp-rt-blk40"
    env = strata_engine.build_strata_env(
        "test-key",
        gpu,
        base_env={},
        mtp_sidecar=sidecar,
    )
    assert env["STRATA_QWEN4_MTP_SIDECAR"] == str(sidecar)
    env_no_sidecar = strata_engine.build_strata_env("test-key", gpu, base_env={})
    assert "STRATA_QWEN4_MTP_SIDECAR" not in env_no_sidecar


def test_build_strata_env_gates_qwen4_mtp_sidecar_by_family(tmp_path: Path) -> None:
    gpu = GpuInfo("NVIDIA Tesla T4", 15360, "7.5", "sm_75", "t4_16gb", "580.82.07")
    sidecar = tmp_path / "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"
    env_qwen4 = strata_engine.build_strata_env(
        "test-key", gpu, base_env={}, mtp_sidecar=sidecar, family="qwen4-35b-a3b"
    )
    assert env_qwen4["STRATA_QWEN4_MTP_SIDECAR"] == str(sidecar)
    for fam in ("glimmer", "nemochonk"):
        env_other = strata_engine.build_strata_env(
            "test-key", gpu, base_env={}, mtp_sidecar=sidecar, family=fam
        )
        assert "STRATA_QWEN4_MTP_SIDECAR" not in env_other


def test_extract_engine_start_ts_and_detect_memlock_limit(tmp_path: Path) -> None:
    log_path = tmp_path / "engine.log"
    log_path.write_text(
        "[strata] 2026-12-27 03:04:53 engine started: /root/.local/bin/strata --serve\n",
        encoding="utf-8",
    )
    ts = strata_engine.extract_engine_start_ts(log_path)
    assert ts is not None
    assert ts.strftime("%Y-%m-%dT%H:%M:%SZ") == "2026-12-27T03:04:53Z"
    assert strata_engine.extract_engine_start_ts(tmp_path / "missing.log") is None
    limit = strata_engine.detect_memlock_limit()
    assert limit is None or limit == "unlimited" or limit.isdigit()


def test_build_strata_launch_cmd_omits_custom_label_for_glimmer(tmp_path: Path) -> None:
    gpu = GpuInfo("NVIDIA Tesla T4", 15360, "7.5", "sm_75", "t4_16gb", "580.82.07")
    profile = resolve_profile(
        "ista-daslab/muse-glimmer-1.5-30b-gsq-rco",
        gpu,
        "single",
        Path(__file__).resolve().parent.parent / "profiles",
        engine="strata",
    )
    cmd = build_strata_launch_cmd(
        tmp_path / "strata",
        profile,
        tmp_path / "model",
        tmp_path / "data",
        port=18080,
        enable_vision=True,
    )
    assert "--custom-label" not in cmd
    assert "--family" in cmd and cmd[cmd.index("--family") + 1] == "glimmer"
