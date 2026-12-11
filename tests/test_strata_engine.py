"""Strata engine integration: install/cache, launch command, env, model view, server handle."""

from pathlib import Path

import pytest

from colab_llm.strata_engine import resolve_strata_binary, strata_install_url


def test_install_url_latest_and_tag():
    assert strata_install_url("latest").endswith("/releases/latest/download/install.sh")
    assert strata_install_url("v0.2.29").endswith("/releases/download/v0.2.29/install.sh")
    assert strata_install_url("0.2.29").endswith("/releases/download/0.2.29/install.sh")


@pytest.mark.parametrize("bad", ["", "../x", "v0.2", "latest; rm -rf /", "v0.2.29/../../x"])
def test_install_url_rejects_bad_version(bad):
    with pytest.raises(ValueError):
        strata_install_url(bad)


class _FakeInstall:
    """Fake Strata terminal: a file on disk whose presence means 'installed'."""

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
