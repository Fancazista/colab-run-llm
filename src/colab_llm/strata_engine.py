"""Install, launch, and lifecycle management for Strata (niko1221/strata) as a headless inference engine."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import posixpath
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

from colab_llm.hardware import GpuInfo
from colab_llm.profiles import ResolvedProfile
from colab_llm.storage import SHARD_RE, ModelPathResult

STRATA_REPO_URL = "https://github.com/Niko1221/Strata"
STRATA_API_KEY_ENV = "STRATA_API_KEY"
DEFAULT_STRATA_BIN = Path.home() / ".local/bin/strata"
STRATA_DATA_HOME = Path.home() / ".local/share/strata"
STRATA_CONFIG_DIR = Path.home() / ".config/strata"
_STRATA_TAG_RE = re.compile(r"^v?\d+\.\d+\.\d+(\.\d+)?$")
# Strata v0.2.44 engine parsers: q4lite was retired in v0.2.34 (QWEN4_35B.md:9, Q4LITE_BACKENDS = ());
# main strata (engine/src/program/generate.cpp, omitted by cli-flags-engine.md which only extracts
# *_main*.cpp) supports --ple-io (DETAILS.md:1282,1712; ORCA_Q4_K_S.md:33) and --mmap-experts
# (DETAILS.md:266; UNSLOTH_Q4.md:128) for Qwen4-35B-A3B and Qwen3.8-Flash-Next (qwen, coder per
# AI_REFERENCE.md:63-64). dsv41 supports --mmap-experts (cli-flags-engine.md:181). Neither flag
# exists on inkling2 (cli-flags-engine.md).
_PLE_IO_FAMILIES: frozenset[str | None] = frozenset({"qwen4-35b-a3b", "qwen", "coder", None})
_MMAP_EXPERTS_FAMILIES: frozenset[str | None] = frozenset(
    {"qwen4-35b-a3b", "qwen", "coder", "deepseek41"}
)
_LOW_RAM_THRESHOLD_GB = 32.0
_PROC_ROOT = Path("/proc")
_STRATA_PROC_MARKERS = ("strata", "serve.server", "serve/server.py")
_logger = logging.getLogger(__name__)


def strata_data_home(environ: Mapping[str, str] | None = None) -> Path:
    """Return Strata's XDG data directory (respecting XDG_DATA_HOME)."""
    env = os.environ if environ is None else environ
    return Path(env.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "strata"


def _strict_posix_ancestors(raw_name: str) -> set[str]:
    """Return every strict POSIX ancestor prefix (raw and normalized) of a tar member path."""
    ancestors: set[str] = set()
    parts = [p for p in raw_name.rstrip("/").split("/") if p]
    raw_stack: list[str] = []
    norm_stack: list[str] = []
    for part in parts[:-1]:
        if part == ".":
            continue
        raw_stack.append(part)
        ancestors.add("/".join(raw_stack))
        if part == "..":
            if norm_stack:
                norm_stack.pop()
        else:
            norm_stack.append(part)
            ancestors.add("/".join(norm_stack))
    return ancestors


def _safe_extract_tar(tf: tarfile.TarFile, target_dir: Path) -> None:
    root = target_dir.resolve()
    validated: list[tarfile.TarInfo] = []
    symlink_paths: set[str] = set()
    for member in tf.getmembers():
        if member.isdev():
            raise tarfile.TarError(f"Refusing device/FIFO entry in archive: {member.name!r}")
        member_path = Path(member.name)
        if member.name.startswith("/") or member_path.is_absolute():
            raise tarfile.TarError(f"Refusing absolute archive entry: {member.name!r}")
        dest = (root / member_path).resolve()
        if not dest.is_relative_to(root):
            raise tarfile.TarError(f"Refusing archive path escape: {member.name!r}")
        if member.islnk():
            link_target = (root / member.linkname).resolve()
            if not link_target.is_relative_to(root):
                raise tarfile.TarError(f"Refusing archive hardlink escape: {member.name!r}")
        elif member.issym():
            # Allow POSIX absolute symlinks created by install.sh; on Windows Path("/...").is_absolute() is False.
            if not member.linkname.startswith("/") and not (
                (dest.parent / member.linkname).resolve().is_relative_to(root)
            ):
                raise tarfile.TarError(f"Refusing archive symlink escape: {member.name!r}")
            symlink_paths.add(posixpath.normpath(member.name))
        validated.append(member)
    if symlink_paths:
        for member in validated:
            norm_name = posixpath.normpath(member.name)
            if not member.issym() and norm_name in symlink_paths:
                raise tarfile.TarError(
                    f"Refusing archive entry overwriting symlink: {member.name!r}"
                )
            for ancestor in _strict_posix_ancestors(member.name):
                if ancestor in symlink_paths:
                    raise tarfile.TarError(
                        f"Refusing archive entry through symlink {ancestor!r}: {member.name!r}"
                    )
            if member.islnk():
                norm_link = posixpath.normpath(member.linkname)
                if norm_link in symlink_paths or any(
                    anc in symlink_paths for anc in _strict_posix_ancestors(member.linkname)
                ):
                    raise tarfile.TarError(
                        f"Refusing archive hardlink through symlink: {member.name!r} -> {member.linkname!r}"
                    )
    if hasattr(tarfile, "tar_filter"):
        tf.extractall(root, members=validated, filter="tar")
    else:
        tf.extractall(root, members=validated)


def strata_install_url(version: str) -> str:
    """Return the upstream install.sh URL for 'latest' or a release tag like 'v0.2.29'."""
    if version == "latest":
        return f"{STRATA_REPO_URL}/releases/latest/download/install.sh"
    if not _STRATA_TAG_RE.fullmatch(version):
        raise ValueError(
            f"Invalid STRATA_VERSION {version!r}: expected 'latest' or a tag like 'v0.2.29'"
        )
    return f"{STRATA_REPO_URL}/releases/download/{version}/install.sh"


def strata_version(
    binary: Path,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> str | None:
    """Return `strata --version` output, or None when the binary is missing or broken."""
    try:
        proc = runner([str(binary), "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return (proc.stdout or "").strip() or None


def _default_install(version: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "install.sh"
        urllib.request.urlretrieve(strata_install_url(version), script)
        env = dict(os.environ)
        if version != "latest":
            # install.sh downloads from releases/latest unless STRATA_FEED names the tag's folder
            env["STRATA_FEED"] = f"{STRATA_REPO_URL}/releases/download/{version}"
        subprocess.run(
            ["sh", str(script)], stdin=subprocess.DEVNULL, env=env, check=True, timeout=900
        )


def _version_matches(reported: str, version: str) -> bool:
    found = re.search(r"\d+(?:\.\d+)+", reported)
    return version == "latest" or (found is not None and found.group() == version.lstrip("v"))


def resolve_strata_binary(
    version: str,
    drive_bin_dir: Path,
    bin_path: Path = DEFAULT_STRATA_BIN,
    data_home: Path | None = None,
    home: Path | None = None,
    install_fn: Callable[[str], None] | None = None,
    version_fn: Callable[[Path], str | None] = strata_version,
) -> tuple[Path, str]:
    """Return the Strata binary path and reported version. Reuse an installed copy, restore it from Drive, or install it."""
    strata_install_url(version)
    home = home or Path.home()
    resolved_data_home = strata_data_home() if data_home is None else data_home
    cache = drive_bin_dir / "strata" / f"{version}.tar.gz"

    reported = version_fn(bin_path)
    if reported is not None and _version_matches(reported, version):
        return bin_path, reported

    if version != "latest" and cache.is_file():
        try:
            with tarfile.open(cache, "r:gz") as tf:
                _safe_extract_tar(tf, home)
        except (OSError, tarfile.TarError) as exc:
            _logger.warning(
                "Strata cache restore failed for %s (%s); reinstalling.",
                version,
                type(exc).__name__,
            )
        reported = version_fn(bin_path)
        if reported is not None and _version_matches(reported, version):
            return bin_path, reported

    try:
        (install_fn or _default_install)(version)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Strata install failed for version {version!r}: {exc}") from exc
    reported = version_fn(bin_path)
    if reported is None:
        raise RuntimeError(
            f"Strata install failed for version {version!r}: {bin_path} does not run"
        )

    if version != "latest":
        partial = cache.with_name(cache.name + ".partial")
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(partial, "w:gz") as tf:
                for path in (bin_path, resolved_data_home):
                    if path.exists():
                        tf.add(path, arcname=path.relative_to(home).as_posix())
            os.replace(partial, cache)
        except (OSError, ValueError, tarfile.TarError) as exc:
            _logger.warning(
                "Strata cache save failed for %s (%s: %s); continuing without Drive cache.",
                version,
                type(exc).__name__,
                exc,
            )
            with contextlib.suppress(OSError):
                partial.unlink()
    return bin_path, reported


def needs_cuda12(gpu: GpuInfo) -> bool:
    """Return True when Strata requires its CUDA 12 engine on a pre-Turing GPU or a driver older than 580."""
    try:
        if int(gpu.cuda_arch.removeprefix("sm_")) < 75:
            return True
        return int(gpu.driver_version.split(".")[0]) < 580
    except ValueError:
        return True


def strata_prepare_bytes(shard_paths: Sequence[Path], data_dir: Path | None = None) -> int:
    """Return the bytes Strata still needs to write on first launch.

    This equals twice the shard size minus bytes already written in data_dir.
    """
    total = 2 * sum(Path(p).stat().st_size for p in shard_paths)
    if data_dir is not None and Path(data_dir).is_dir():
        written = 0
        for f in Path(data_dir).rglob("*"):
            with contextlib.suppress(OSError):
                if f.is_file():
                    written += f.stat().st_size
        total -= written
    return max(0, total)


def build_strata_model_dir(model_res: ModelPathResult, view_dir: Path) -> Path:
    """Gather model shards and any MTP sidecar into one folder for ``strata launch --model-path``.

    Strata counts every extra .gguf file as a second model and exits with code 5. Exclude mmproj
    because Strata ships its own vision module, and link the PLE table only under the missing last shard name.
    """
    files = [*model_res.shard_paths, model_res.mtp_path]
    sources = [Path(f) for f in files if f is not None]
    links = [(src, src.name) for src in sources]
    # ISTA GSQ-RCO repos publish shard 1 only; the last shard is the shared ngram PLE table.
    m = SHARD_RE.search(Path(model_res.shard_paths[-1]).name)
    if m and model_res.ple_path is not None and int(m.group(1)) == int(m.group(2)) - 1:
        last = f"-{int(m.group(2)):05d}-of-{m.group(2)}.gguf"
        name = Path(model_res.shard_paths[-1]).name[: m.start()] + last
        links.append((Path(model_res.ple_path), name))
    elif (
        model_res.ple_path is not None
        and Path(model_res.shard_paths[0]).suffix.lower() == ".strata"
    ):
        links.append((Path(model_res.ple_path), Path(model_res.ple_path).name))
    names = [n for _, n in links]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"Model files share a name, cannot build Strata view: {duplicates}")
    if view_dir.exists():
        shutil.rmtree(view_dir)
    view_dir.mkdir(parents=True)
    for src, name in links:
        dst = view_dir / name
        try:
            os.link(src, dst)
        except OSError:
            os.symlink(src, dst)
    return view_dir


def _build_of_files(model_dir: Path, build: str, quant: str) -> str:
    """Return the build name parsed from the first shard in model_dir, or fall back to ``build``."""
    prefix = build[: len(build) - len(quant)] if build.endswith(quant) else ""
    if prefix and model_dir.is_dir():
        for path in sorted(model_dir.glob("*-00001-of-*.gguf")):
            start, m = path.name.find(prefix), SHARD_RE.search(path.name)
            if start >= 0 and m:
                return path.name[start : m.start()]
    return build


def _has_ple_table(profile: ResolvedProfile, model_dir: Path) -> bool:
    """Return True when the model has a PLE sidecar or a multi-shard GGUF whose second shard holds the PLE table."""
    if profile.ple_filename is not None:
        return True
    if not model_dir.is_dir():
        return False
    for path in model_dir.glob("*.gguf"):
        m = SHARD_RE.search(path.name)
        if m and int(m.group(2)) >= 2:
            return True
    return False


_ENGINE_START_RE = re.compile(
    r"^\[strata\]\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\s+engine started:",
    re.MULTILINE,
)


def extract_engine_start_ts(engine_log_path: Path) -> datetime | None:
    """Return UTC start timestamp from the first '[strata] ... engine started:' line, if present."""
    if not engine_log_path.is_file():
        return None
    with contextlib.suppress(OSError):
        text = engine_log_path.read_text(encoding="utf-8", errors="replace")[:8192]
        match = _ENGINE_START_RE.search(text)
        if match:
            return datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S").replace(
                tzinfo=timezone.utc
            )
    return None


def detect_memlock_limit() -> str | None:
    """Return RLIMIT_MEMLOCK soft limit as 'unlimited' or byte string, or None when unavailable."""
    try:
        import resource  # POSIX only; absent on Windows.
    except ImportError:
        return None
    soft, _hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if soft == resource.RLIM_INFINITY:
        return "unlimited"
    return str(soft)


# Strata v0.2.44 `setup` rejects --custom-label for glimmer (exit code 6).
_NO_CUSTOM_LABEL_FAMILIES: frozenset[str | None] = frozenset({"glimmer"})


def build_strata_launch_cmd(
    binary: Path,
    profile: ResolvedProfile,
    model_dir: Path,
    data_dir: Path,
    port: int,
    enable_vision: bool,
    system_ram_gb: float | None = None,
) -> list[str]:
    """Build the headless ``strata launch`` command. Strata reads the API key from STRATA_API_KEY."""
    cfg = profile.strata
    if cfg is None:
        raise ValueError(
            f"Profile {profile.model_id!r} was not resolved for strata (engine='strata')"
        )
    model_path_arg = model_dir
    if cfg.family is None and cfg.build is None and model_dir.is_dir():
        strata_files = sorted(model_dir.glob("*.strata"))
        if len(strata_files) == 1:
            model_path_arg = strata_files[0]
    cmd = [str(binary), "launch", "--model-path", str(model_path_arg)]
    if cfg.family not in _NO_CUSTOM_LABEL_FAMILIES:
        cmd.extend(["--custom-label", profile.model_id.replace("/", "--")])
    cmd.extend(
        [
            "--data-dir", str(data_dir),
            "--context", str(profile.ctx_per_slot),  # strata gives every slot the whole --context
            "--kv", cfg.kv,
            "--parallel", str(profile.parallel),
            "--mtp", cfg.mtp,
            "--vision",
            "on" if profile.effective_vision("strata", enable_vision=enable_vision) else "off",
            "--tune", cfg.tune,
            "--access", "local",
            "--port", str(port),
            "--api-key-env", STRATA_API_KEY_ENV,
            "--no-tui", "--yes", "--restart",
            "--output", "json",
        ]
    )  # fmt: skip
    if cfg.family is not None:
        cmd.extend(["--family", cfg.family])
    if cfg.build is not None:
        cmd.extend(["--model", _build_of_files(model_dir, cfg.build, profile.quant)])
    if cfg.effort is not None:
        cmd.extend(["--effort", cfg.effort])
    if system_ram_gb is not None and system_ram_gb < _LOW_RAM_THRESHOLD_GB:
        # Upstream passes STRATA_RAM_KEEP_GIB only for desktop "Leave 20% for my work" and omits it on
        # headless serve (DETAILS.md:957). Keep it on <32 GB runtimes so T4 Free's 9 GiB expert
        # arena does not hit the 12.7 GB cgroup limit.
        if not any(a.startswith("STRATA_RAM_KEEP_GIB=") for a in cfg.set_args):
            keep = min(8, max(5, math.ceil(0.2 * system_ram_gb)))
            cmd.extend(["--set", f"STRATA_RAM_KEEP_GIB={keep}"])
        if (
            cfg.family in _PLE_IO_FAMILIES
            and _has_ple_table(profile, model_dir)
            and not any(a.startswith("ple-io=") for a in cfg.set_args)
        ):
            cmd.extend(["--set", "ple-io=mmap"])
        if (
            cfg.family in _MMAP_EXPERTS_FAMILIES
            and model_path_arg.suffix.lower() != ".strata"
            and not any(a.startswith("mmap-experts=") for a in cfg.set_args)
        ):
            cmd.extend(["--set", "mmap-experts=on"])
    for setting in cfg.set_args:
        cmd.extend(["--set", setting])
    return cmd


_MTP_ENV_BY_FAMILY: dict[str | None, str] = {
    None: "STRATA_QWEN4_MTP_SIDECAR",
    "qwen4-35b-a3b": "STRATA_QWEN4_MTP_SIDECAR",
}


def build_strata_env(
    api_key: str,
    gpu: GpuInfo,
    base_env: Mapping[str, str] | None = None,
    mtp_sidecar: Path | None = None,
    family: str | None = None,
) -> dict[str, str]:
    """Build the process environment with STRATA_API_KEY, STRATA_CUDA=12, and family-gated MTP sidecar."""
    if not api_key or not api_key.strip():
        raise ValueError("api_key must be a non-empty string")
    env = dict(os.environ if base_env is None else base_env)
    env[STRATA_API_KEY_ENV] = api_key
    if needs_cuda12(gpu):
        env["STRATA_CUDA"] = "12"
    if mtp_sidecar is not None and (mtp_env := _MTP_ENV_BY_FAMILY.get(family)):
        env[mtp_env] = str(mtp_sidecar)
    return env


def ensure_strata_tokenizer(
    hf_repo: str,
    data_dir: Path,
    model_id: str,
    family_slug: str = "qwen4-35b-a3b",
    hf_token: str | None = None,
) -> Path:
    """Download tokenizer/ from hf_repo into Strata's custom pack directory and write vocab.json."""
    slug = re.sub(r"[^a-z0-9]+", "-", model_id.lower()).strip("-")
    pack_dir = data_dir / "packs" / f"{family_slug}-custom-{slug}"
    tok_dir = pack_dir / "tokenizer"
    raw_model_dir = data_dir / "models" / family_slug
    raw_tok_dir = raw_model_dir / "tokenizer"
    vocab_path = tok_dir / "vocab.json"
    token_type_path = tok_dir / "token_type.json"
    merges_path = tok_dir / "merges.txt"
    vocab_ok = False
    if vocab_path.is_file() and token_type_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            loaded_v = json.loads(vocab_path.read_text(encoding="utf-8"))
            loaded_t = json.loads(token_type_path.read_text(encoding="utf-8"))
            vocab_ok = (
                isinstance(loaded_v, dict)
                and isinstance(loaded_t, list)
                and len(loaded_v) == len(loaded_t)
                and len(loaded_v) > 0
            )
    has_raw_tok = (raw_tok_dir / "tokenizer.json").is_file()
    if not (vocab_ok and merges_path.is_file() and has_raw_tok):
        from huggingface_hub import snapshot_download

        # Strata >= 0.2.35 looks for untouched HF tokenizer files in <data>/models/<family>/tokenizer
        # (pinned size/SHA-256), not in <data>/packs/<tag>/tokenizer where converted files live.
        raw_model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            hf_repo,
            allow_patterns=["tokenizer/*"],
            local_dir=str(raw_model_dir),
            token=hf_token,
        )
        if raw_tok_dir.is_dir():
            tok_dir.mkdir(parents=True, exist_ok=True)
            shutil.copytree(raw_tok_dir, tok_dir, dirs_exist_ok=True)
        tok_json_path = tok_dir / "tokenizer.json"
        if tok_json_path.is_file():
            tok_data = json.loads(tok_json_path.read_text(encoding="utf-8"))
            tok_model = tok_data.get("model", {})
            vocab = dict(tok_model.get("vocab", {}))
            special_ids: set[int] = set()
            for entry in tok_data.get("added_tokens", []):
                tid = entry.get("id")
                content = entry.get("content")
                if isinstance(tid, int) and isinstance(content, str):
                    vocab.setdefault(content, tid)
                    if entry.get("special"):
                        special_ids.add(tid)
            if vocab:
                n_tokens = max(vocab.values()) + 1
                used_ids = set(vocab.values())
                for tid in range(n_tokens):
                    if tid not in used_ids:
                        vocab[f"<|unused_{tid}|>"] = tid
                vocab_path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
                token_types = [3 if i in special_ids else 1 for i in range(n_tokens)]
                token_type_path.write_text(json.dumps(token_types), encoding="utf-8")
            if "merges" in tok_model:
                lines = [
                    " ".join(m) if isinstance(m, list) else str(m) for m in tok_model["merges"]
                ]
                merges_path.write_text("\n".join(lines), encoding="utf-8")
    # Strip trailing LF/CRLF on the materialized copy only (leaving raw_tok_dir untouched for
    # SHA-256 checks) so repos whose tokenizer.json omits "merges" never loop re-downloading.
    if merges_path.is_file():
        raw_merges = merges_path.read_bytes()
        stripped_merges = raw_merges.rstrip(b"\r\n")
        if stripped_merges != raw_merges:
            merges_path.write_bytes(stripped_merges)
    return tok_dir


def write_strata_run_defaults(
    sampling: Mapping[str, float],
    config_dir: Path = STRATA_CONFIG_DIR,
    aliases: Sequence[str] = (),
) -> Path:
    """Merge sampling defaults and sync /v1/models aliases atomically in run-defaults.json."""
    path = config_dir / "run-defaults.json"
    data: dict = {}
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict):
            data = {}
    data["sampling"] = {
        "temperature": sampling["temp"],
        "top_p": sampling["top_p"],
        "top_k": int(sampling["top_k"]),
        "min_p": sampling["min_p"],
    }
    if aliases:
        data["aliases"] = list(aliases)
    else:
        data.pop("aliases", None)
    config_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=config_dir, prefix=".run-defaults-", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, indent=2) + "\n")
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise
    return path


def _strata_health_ok(host: str, port: int, timeout: float = 2.0) -> bool:
    req = urllib.request.Request(
        f"http://{host}:{port}/health",
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(data, dict)
        and data.get("service") == "strata"
        and data.get("status") == "ok"
        and ("loaded" not in data or data.get("loaded") is True)
    )


def _proc_matches_strata(pid: int, proc_root: Path = _PROC_ROOT) -> bool | None:
    """Return True if the PID matches Strata, False if not, or None when proc_root is unavailable."""
    if not proc_root.is_dir():
        return None
    proc_dir = proc_root / str(pid)
    if not proc_dir.is_dir():
        return False
    try:
        cmdline = (proc_dir / "cmdline").read_bytes().decode("utf-8", "replace").lower()
    except OSError:
        return False
    if any(marker in cmdline for marker in _STRATA_PROC_MARKERS):
        return True
    try:
        exe = os.readlink(proc_dir / "exe").lower()
    except OSError:
        exe = ""
    return any(marker in exe for marker in _STRATA_PROC_MARKERS)


def _pid_alive(pid: int, proc_root: Path = _PROC_ROOT) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    matched = _proc_matches_strata(pid, proc_root=proc_root)
    return True if matched is None else matched


def _find_strata_pid(
    port: int,
    environ: Mapping[str, str] | None = None,
    alive_fn: Callable[[int], bool] | None = None,
    proc_root: Path = _PROC_ROOT,
) -> int | None:
    env = os.environ if environ is None else environ
    runtime_dir = (
        Path(env.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "strata" / "runtime"
    )
    if not runtime_dir.is_dir():
        return None
    best: tuple[float, int] | None = None
    for path in runtime_dir.glob("launch-*.ready.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or data.get("bound_port") != port:
            continue
        pid = data.get("pid")
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            continue
        created_at = data.get("created_at")
        score = float(created_at) if isinstance(created_at, (int, float)) else 0.0
        is_alive = alive_fn(pid) if alive_fn is not None else _pid_alive(pid, proc_root=proc_root)
        if (best is None or score > best[0]) and is_alive:
            best = (score, pid)
    return best[1] if best is not None else None


class StrataServer:
    """Popen-like handle providing poll, terminate, wait, kill, and pid for a detached ``strata launch --no-tui`` server."""

    def __init__(
        self,
        launcher: subprocess.Popen,
        binary: Path,
        env: Mapping[str, str],
        port: int,
        host: str = "127.0.0.1",
        failure_grace_s: float = 45.0,
        startup_grace_s: float = 600.0,
        port_probe: Callable[[str, int], bool] = _strata_health_ok,
        pid_probe: Callable[[int, Mapping[str, str]], int | None] = _find_strata_pid,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._launcher = launcher
        self._binary = binary
        self._env = dict(env)
        self._port = port
        self._host = host
        self._failure_grace_s = failure_grace_s
        self._startup_grace_s = startup_grace_s
        self._port_probe = port_probe
        self._pid_probe = pid_probe
        self._clock = clock
        self._closed_since: float | None = None
        self._ever_healthy: bool = False

    @property
    def pid(self) -> int | None:
        """Return the detached serve.server PID from launch-*.ready.json while it is alive, or None."""
        return self._pid_probe(self._port, self._env)

    def poll(self) -> int | None:
        """Return None while alive, the launcher exit code on failure, or 1 after the port stays closed."""
        rc = self._launcher.poll()
        if rc is None:
            return None
        if rc != 0:
            return rc
        now = self._clock()
        if self._port_probe(self._host, self._port):
            self._ever_healthy = True
            self._closed_since = None
            return None
        if self._closed_since is None:
            self._closed_since = now
        grace_s = (
            self._startup_grace_s
            if not self._ever_healthy and self._pid_probe(self._port, self._env) is not None
            else self._failure_grace_s
        )
        return 1 if now - self._closed_since >= grace_s else None

    def terminate(self) -> None:
        """Stop the Strata server with ``strata launch --stop``, then terminate the launcher if it is still running."""
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                [str(self._binary), "launch", "--stop"],
                env=self._env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=60,
            )
        if self._launcher.poll() is None:
            self._launcher.terminate()

    def wait(self, timeout: float | None = None, interval: float = 0.5) -> int:
        """Wait until the launcher exits and the port closes."""
        deadline = None if timeout is None else self._clock() + timeout
        while self._launcher.poll() is None or self._port_probe(self._host, self._port):
            if deadline is not None and self._clock() >= deadline:
                raise subprocess.TimeoutExpired("strata launch", timeout)
            time.sleep(interval)
        return self._launcher.poll() or 0

    def kill(self) -> None:
        """Kill the launcher process after wait() times out."""
        if self._launcher.poll() is None:
            self._launcher.kill()


def start_strata_server(
    binary: Path,
    cmd: Sequence[str],
    env: Mapping[str, str],
    port: int,
    log_path: Path | None = None,
    host: str = "127.0.0.1",
    truncate_log: bool = False,
) -> StrataServer:
    """Run `strata launch` in the background and return a watchdog-compatible handle."""
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("wb" if truncate_log else "ab") as log_fh:
            launcher = subprocess.Popen(
                list(cmd), env=dict(env), stdin=subprocess.DEVNULL,
                stdout=log_fh, stderr=subprocess.STDOUT,
            )  # fmt: skip
    else:
        launcher = subprocess.Popen(
            list(cmd), env=dict(env), stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        )  # fmt: skip
    return StrataServer(launcher, binary, env, port, host=host)


def strata_log_sources(environ: Mapping[str, str] | None = None) -> list[tuple[Path, str]]:
    """Return (folder, glob) pairs for Strata log files under the XDG state directory.

    The launch directory contains each launch configuration, setup log, and engine log.
    The runtime directory stores server logs next to the control token, so include only *.server.log there.
    """
    env = os.environ if environ is None else environ
    state = Path(env.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "strata"
    return [
        (state / "launch", "*.log"),
        (state / "launch", "*.json"),
        (state / "runtime", "*.server.log"),
    ]


def latest_strata_log_path(
    environ: Mapping[str, str] | None = None,
    *,
    since_mtime: float | None = None,
) -> Path | None:
    """Return the most recently modified non-empty Strata *.log file, if any."""
    best: tuple[int, Path] | None = None
    for folder, pattern in strata_log_sources(environ):
        if not pattern.endswith(".log") or not folder.is_dir():
            continue
        for path in folder.glob(pattern):
            try:
                st = path.stat()
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode) or st.st_size == 0:
                continue
            if since_mtime is not None and st.st_mtime < since_mtime:
                continue
            if best is None or st.st_mtime_ns > best[0]:
                best = (st.st_mtime_ns, path)
    return best[1] if best is not None else None


def fetch_strata_metrics(
    port: int, api_key: str, host: str = "127.0.0.1", timeout: float = 4.0
) -> dict | None:
    """Fetch JSON metrics from GET /metrics, or return None when the server is unreachable."""
    req = urllib.request.Request(
        f"http://{host}:{port}/metrics",
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None
