"""Google Drive storage layout, Hugging Face single and split GGUF resolution, and local SSD staging."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import re
import shutil
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
DEFAULT_DOWNLOAD_MAX_WORKERS = 3
_logger = logging.getLogger(__name__)
_NV_CACHE_LOCKS_GUARD = threading.Lock()
_NV_CACHE_LOCKS: dict[Path, threading.Lock] = {}


@dataclass(frozen=True)
class ModelBundlePaths:
    """Resolved Drive or local paths for model weight shards and optional sidecars."""

    shard_paths: tuple[Path, ...]
    mmproj_path: Path | None = None
    mtp_path: Path | None = None
    ple_path: Path | None = None
    control_vector_path: Path | None = None


@dataclass(frozen=True)
class ModelPathResult:
    """Resolved model path and I/O strategy for llama-server."""

    model_path: Path
    shard_paths: tuple[Path, ...]
    use_no_mmap: bool
    source: Literal["local_ssd", "drive_direct"]
    mmproj_path: Path | None = None
    mtp_path: Path | None = None
    ple_path: Path | None = None
    control_vector_path: Path | None = None


def ensure_drive_layout(drive_root: Path) -> dict[str, Path]:
    """Create and return the standard persistent directory layout on Google Drive."""
    layout = {
        "models": drive_root / "models",
        "bin": drive_root / "bin",
        "logs": drive_root / "logs",
        "nv_cache": drive_root / "nv-cache",
    }
    for directory in layout.values():
        directory.mkdir(parents=True, exist_ok=True)
    return layout


def _match_quant_files(
    repo_files: Sequence[str],
    quant: str,
    filename_contains: str | None = None,
) -> list[str]:
    token_re = re.compile(rf"(?:^|[^A-Za-z0-9]){re.escape(quant)}(?:[^A-Za-z0-9]|$)", re.IGNORECASE)
    needle = filename_contains.lower() if filename_contains else None
    candidates: list[str] = []
    for path in repo_files:
        lower = path.lower()
        if not (lower.endswith(".gguf") or lower.endswith(".strata")):
            continue
        name_lower = Path(path).name.lower()
        if (
            "mmproj" in name_lower
            or name_lower.startswith("mtp-")
            or (lower.endswith(".strata") and ("-mtp" in name_lower or "-vision" in name_lower))
            or "ngram" in name_lower
            or "-ple-" in name_lower
            or name_lower.startswith("ple-")
            or "cvec" in name_lower
            or "control-vector" in name_lower
            or "control_vector" in name_lower
        ):
            continue
        if needle and needle not in name_lower:
            continue
        if token_re.search(path):
            candidates.append(path)
    return sorted(candidates)


def resolve_gguf_files(
    repo_files: Sequence[str],
    quant: str,
    fallback_quant: str | None = None,
    filename_contains: str | None = None,
) -> tuple[str, ...]:
    """Resolve single or multi-shard GGUF files for a target quantization, with an optional fallback."""
    for candidate_quant in (quant, fallback_quant):
        if not candidate_quant:
            continue
        matched = _match_quant_files(
            repo_files,
            candidate_quant,
            filename_contains=filename_contains,
        )
        if not matched:
            continue

        sharded = [f for f in matched if SHARD_RE.search(f)]
        if sharded:
            return tuple(sorted(sharded))
        return (matched[0],)

    raise FileNotFoundError(
        f"No GGUF files found for quant={quant!r} (fallback={fallback_quant!r}, "
        f"filename_contains={filename_contains!r})"
    )


def _resolve_aux_gguf_file(repo_files: Sequence[str], filename: str, label: str) -> str:
    """Resolve an auxiliary GGUF file by exact match first, then by filename suffix."""
    target = filename.strip()
    ordered = sorted(repo_files)
    for path in ordered:
        if path == target or Path(path).name == target:
            return path
    for path in ordered:
        if Path(path).name.endswith(target):
            return path
    raise FileNotFoundError(f"{label} file not found in repository: {filename!r}")


def resolve_mmproj_file(repo_files: Sequence[str], mmproj_filename: str) -> str:
    """Resolve a Vision mmproj GGUF file by exact match first, then by filename suffix."""
    return _resolve_aux_gguf_file(repo_files, mmproj_filename, label="Vision mmproj")


def resolve_mtp_file(repo_files: Sequence[str], mtp_filename: str) -> str:
    """Resolve an MTP draft sidecar GGUF file by exact match first, then by filename suffix."""
    return _resolve_aux_gguf_file(repo_files, mtp_filename, label="MTP sidecar")


def resolve_ple_file(repo_files: Sequence[str], ple_filename: str) -> str:
    """Resolve a PLE or n-gram sidecar GGUF file by exact match first, then by filename suffix."""
    return _resolve_aux_gguf_file(repo_files, ple_filename, label="PLE sidecar")


def resolve_control_vector_file(repo_files: Sequence[str], control_vector_filename: str) -> str:
    """Resolve a control vector GGUF file by exact match first, then by filename suffix."""
    return _resolve_aux_gguf_file(repo_files, control_vector_filename, label="Control vector")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _list_cached_model_files(repo_dir: Path) -> list[str]:
    if not repo_dir.is_dir():
        return []
    return [
        p.relative_to(repo_dir).as_posix()
        for p in (*repo_dir.rglob("*.gguf"), *repo_dir.rglob("*.strata"))
        if p.is_file() and p.stat().st_size > 0
    ]


def _find_cached_gguf_files(
    repo_dir: Path,
    quant: str,
    fallback_quant: str | None = None,
    filename_contains: str | None = None,
    *,
    allow_missing_last_shard: bool = False,
) -> tuple[Path, ...] | None:
    local_rel_files = _list_cached_model_files(repo_dir)
    if not local_rel_files:
        return None
    try:
        selected = resolve_gguf_files(
            local_rel_files,
            quant=quant,
            fallback_quant=fallback_quant,
            filename_contains=filename_contains,
        )
    except FileNotFoundError:
        return None
    shard_match = SHARD_RE.search(selected[0])
    if shard_match is not None:
        expected_total = int(shard_match.group(2))
        indices: set[int] = set()
        for rel in selected:
            match = SHARD_RE.search(rel)
            if match is None or int(match.group(2)) != expected_total:
                return None
            indices.add(int(match.group(1)))
        if indices != set(range(1, expected_total + 1)) and not (
            allow_missing_last_shard
            and expected_total >= 2
            and indices == set(range(1, expected_total))
        ):
            return None
    return tuple(repo_dir / rel for rel in selected)


def _write_sha256_sidecar(local_path: Path) -> None:
    sidecar = local_path.with_suffix(local_path.suffix + ".sha256")
    if not sidecar.exists():
        sidecar.write_text(_sha256_file(local_path), encoding="utf-8")


def _download_one_file(
    hf_hub_download: Callable[..., str],
    hf_repo: str,
    rel_path: str,
    repo_dir: Path,
    hf_token: str | None,
    verify_sha256: bool,
) -> Path:
    local_path = Path(
        hf_hub_download(
            repo_id=hf_repo,
            filename=rel_path,
            local_dir=str(repo_dir),
            token=hf_token,
        )
    )
    if verify_sha256:
        _write_sha256_sidecar(local_path)
    return local_path


def _download_files(
    hf_hub_download: Callable[..., str],
    jobs: Sequence[tuple[str, str, Path]],
    hf_token: str | None,
    verify_sha256: bool,
    max_workers: int,
) -> list[Path]:
    if not jobs:
        return []
    if len(jobs) == 1 or max_workers <= 1:
        return [
            _download_one_file(
                hf_hub_download, hf_repo, rel_path, repo_dir, hf_token, verify_sha256
            )
            for hf_repo, rel_path, repo_dir in jobs
        ]

    pool = ThreadPoolExecutor(max_workers=min(max_workers, len(jobs)))
    futures = []
    try:
        futures = [
            pool.submit(
                _download_one_file,
                hf_hub_download,
                hf_repo,
                rel_path,
                repo_dir,
                hf_token,
                verify_sha256,
            )
            for hf_repo, rel_path, repo_dir in jobs
        ]
        results: list[Path | None] = [None] * len(futures)
        fut_to_idx = {fut: idx for idx, fut in enumerate(futures)}
        for fut in as_completed(futures):
            results[fut_to_idx[fut]] = fut.result()
        return [p for p in results if p is not None]
    except BaseException:
        for fut in futures:
            fut.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)


def _find_cached_aux_gguf_file(repo_dir: Path, filename: str, label: str) -> Path | None:
    local_rel_files = _list_cached_model_files(repo_dir)
    if not local_rel_files:
        return None
    try:
        cached_rel = _resolve_aux_gguf_file(local_rel_files, filename, label=label)
    except FileNotFoundError:
        return None
    return repo_dir / cached_rel


def download_gguf_to_drive(
    hf_repo: str,
    quant: str,
    fallback_quant: str | None,
    drive_models_dir: Path,
    hf_token: str | None = None,
    repo_files: Sequence[str] | None = None,
    filename_contains: str | None = None,
    verify_sha256: bool = False,
    skip_hub_check_if_cached: bool = True,
    max_workers: int = DEFAULT_DOWNLOAD_MAX_WORKERS,
    ple_filename: str | None = None,
) -> tuple[Path, ...]:
    """Download single or multi-shard GGUF files from Hugging Face using hf_xet."""
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

    repo_dir = drive_models_dir / hf_repo.replace("/", "--")
    repo_dir.mkdir(parents=True, exist_ok=True)

    if skip_hub_check_if_cached and repo_files is None:
        has_cached_ple = (
            ple_filename is not None
            and _find_cached_aux_gguf_file(repo_dir, ple_filename, label="PLE sidecar") is not None
        )
        cached = _find_cached_gguf_files(
            repo_dir,
            quant=quant,
            fallback_quant=fallback_quant,
            filename_contains=filename_contains,
            allow_missing_last_shard=has_cached_ple,
        )
        if cached is not None:
            if verify_sha256:
                for local_path in cached:
                    _write_sha256_sidecar(local_path)
            return cached

    from huggingface_hub import HfApi, hf_hub_download

    files_list = (
        list(repo_files)
        if repo_files is not None
        else HfApi(token=hf_token).list_repo_files(repo_id=hf_repo)
    )
    selected = resolve_gguf_files(
        files_list,
        quant=quant,
        fallback_quant=fallback_quant,
        filename_contains=filename_contains,
    )

    jobs = [(hf_repo, rel_path, repo_dir) for rel_path in selected]
    downloaded = _download_files(
        hf_hub_download,
        jobs,
        hf_token=hf_token,
        verify_sha256=verify_sha256,
        max_workers=max_workers,
    )
    return tuple(downloaded)


def _download_aux_gguf_to_drive(
    hf_repo: str,
    filename: str,
    label: str,
    drive_models_dir: Path,
    hf_token: str | None = None,
    repo_files: Sequence[str] | None = None,
    verify_sha256: bool = False,
    skip_hub_check_if_cached: bool = True,
) -> Path:
    """Download an auxiliary GGUF file such as an mmproj or MTP sidecar into the model directory."""
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

    repo_dir = drive_models_dir / hf_repo.replace("/", "--")
    repo_dir.mkdir(parents=True, exist_ok=True)

    if skip_hub_check_if_cached and repo_files is None:
        cached_path = _find_cached_aux_gguf_file(repo_dir, filename, label=label)
        if cached_path is not None:
            if verify_sha256:
                _write_sha256_sidecar(cached_path)
            return cached_path

    from huggingface_hub import HfApi, hf_hub_download

    files_list = (
        list(repo_files)
        if repo_files is not None
        else HfApi(token=hf_token).list_repo_files(repo_id=hf_repo)
    )
    rel_path = _resolve_aux_gguf_file(files_list, filename, label=label)
    return _download_one_file(
        hf_hub_download,
        hf_repo,
        rel_path,
        repo_dir,
        hf_token,
        verify_sha256,
    )


def download_model_bundle_to_drive(
    hf_repo: str,
    quant: str,
    fallback_quant: str | None,
    drive_models_dir: Path,
    hf_token: str | None = None,
    filename_contains: str | None = None,
    mmproj_repo: str | None = None,
    mmproj_filename: str | None = None,
    mtp_repo: str | None = None,
    mtp_filename: str | None = None,
    ple_repo: str | None = None,
    ple_filename: str | None = None,
    control_vector_repo: str | None = None,
    control_vector_filename: str | None = None,
    verify_sha256: bool = False,
    skip_hub_check_if_cached: bool = True,
    max_workers: int = DEFAULT_DOWNLOAD_MAX_WORKERS,
) -> ModelBundlePaths:
    """Download model weights and optional sidecars concurrently. Fetch each repository file listing once."""
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

    def _repo_dir(repo_id: str) -> Path:
        path = drive_models_dir / repo_id.replace("/", "--")
        path.mkdir(parents=True, exist_ok=True)
        return path

    sidecar_specs: list[tuple[str, str, str, str]] = []
    for key, repo_id, filename, label in (
        ("mmproj", mmproj_repo or hf_repo, mmproj_filename, "Vision mmproj"),
        ("mtp", mtp_repo or hf_repo, mtp_filename, "MTP sidecar"),
        ("ple", ple_repo or hf_repo, ple_filename, "PLE sidecar"),
        (
            "control_vector",
            control_vector_repo or hf_repo,
            control_vector_filename,
            "Control vector",
        ),
    ):
        if filename:
            sidecar_specs.append((key, repo_id, filename, label))

    sidecar_paths: dict[str, Path | None] = {
        "mmproj": None,
        "mtp": None,
        "ple": None,
        "control_vector": None,
    }
    uncached_sidecars: list[tuple[str, str, str, str, Path]] = []
    for key, repo_id, filename, label in sidecar_specs:
        sdir = _repo_dir(repo_id)
        if skip_hub_check_if_cached:
            cached_aux = _find_cached_aux_gguf_file(sdir, filename, label=label)
            if cached_aux is not None:
                if verify_sha256:
                    _write_sha256_sidecar(cached_aux)
                sidecar_paths[key] = cached_aux
                continue
        uncached_sidecars.append((key, repo_id, filename, label, sdir))

    main_dir = _repo_dir(hf_repo)
    cached_shards: tuple[Path, ...] | None = None
    if skip_hub_check_if_cached:
        cached_shards = _find_cached_gguf_files(
            main_dir,
            quant=quant,
            fallback_quant=fallback_quant,
            filename_contains=filename_contains,
            allow_missing_last_shard=sidecar_paths["ple"] is not None,
        )
        if cached_shards is not None and verify_sha256:
            for local_path in cached_shards:
                _write_sha256_sidecar(local_path)

    needed_repos: list[str] = []
    if cached_shards is None:
        needed_repos.append(hf_repo)
    for _, repo_id, _, _, _ in uncached_sidecars:
        if repo_id not in needed_repos:
            needed_repos.append(repo_id)

    if needed_repos:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi(token=hf_token)
        repo_files_by_repo = {
            repo_id: list(api.list_repo_files(repo_id=repo_id)) for repo_id in needed_repos
        }

        jobs: list[tuple[str, str, Path]] = []
        shard_slice: slice | None = None
        if cached_shards is None:
            selected_shards = resolve_gguf_files(
                repo_files_by_repo[hf_repo],
                quant=quant,
                fallback_quant=fallback_quant,
                filename_contains=filename_contains,
            )
            start = len(jobs)
            for rel_path in selected_shards:
                jobs.append((hf_repo, rel_path, main_dir))
            shard_slice = slice(start, len(jobs))

        sidecar_indices: list[tuple[str, int]] = []
        for key, repo_id, filename, label, sdir in uncached_sidecars:
            rel_path = _resolve_aux_gguf_file(repo_files_by_repo[repo_id], filename, label=label)
            sidecar_indices.append((key, len(jobs)))
            jobs.append((repo_id, rel_path, sdir))

        downloaded = _download_files(
            hf_hub_download,
            jobs,
            hf_token=hf_token,
            verify_sha256=verify_sha256,
            max_workers=max_workers,
        )
        if shard_slice is not None:
            cached_shards = tuple(downloaded[shard_slice])
        for key, idx in sidecar_indices:
            sidecar_paths[key] = downloaded[idx]

    assert cached_shards is not None
    return ModelBundlePaths(
        shard_paths=cached_shards,
        mmproj_path=sidecar_paths["mmproj"],
        mtp_path=sidecar_paths["mtp"],
        ple_path=sidecar_paths["ple"],
        control_vector_path=sidecar_paths["control_vector"],
    )


def download_mmproj_to_drive(
    hf_repo: str,
    mmproj_filename: str,
    drive_models_dir: Path,
    hf_token: str | None = None,
    repo_files: Sequence[str] | None = None,
    verify_sha256: bool = False,
    skip_hub_check_if_cached: bool = True,
) -> Path:
    """Download a Vision mmproj GGUF file from Hugging Face into the model directory."""
    return _download_aux_gguf_to_drive(
        hf_repo=hf_repo,
        filename=mmproj_filename,
        label="Vision mmproj",
        drive_models_dir=drive_models_dir,
        hf_token=hf_token,
        repo_files=repo_files,
        verify_sha256=verify_sha256,
        skip_hub_check_if_cached=skip_hub_check_if_cached,
    )


def download_mtp_to_drive(
    hf_repo: str,
    mtp_filename: str,
    drive_models_dir: Path,
    hf_token: str | None = None,
    repo_files: Sequence[str] | None = None,
    verify_sha256: bool = False,
    skip_hub_check_if_cached: bool = True,
) -> Path:
    """Download an MTP draft sidecar GGUF file from Hugging Face into the model directory."""
    return _download_aux_gguf_to_drive(
        hf_repo=hf_repo,
        filename=mtp_filename,
        label="MTP sidecar",
        drive_models_dir=drive_models_dir,
        hf_token=hf_token,
        repo_files=repo_files,
        verify_sha256=verify_sha256,
        skip_hub_check_if_cached=skip_hub_check_if_cached,
    )


def download_ple_to_drive(
    hf_repo: str,
    ple_filename: str,
    drive_models_dir: Path,
    hf_token: str | None = None,
    repo_files: Sequence[str] | None = None,
    verify_sha256: bool = False,
    skip_hub_check_if_cached: bool = True,
) -> Path:
    """Download a PLE or n-gram sidecar GGUF file from Hugging Face into the model directory."""
    return _download_aux_gguf_to_drive(
        hf_repo=hf_repo,
        filename=ple_filename,
        label="PLE sidecar",
        drive_models_dir=drive_models_dir,
        hf_token=hf_token,
        repo_files=repo_files,
        verify_sha256=verify_sha256,
        skip_hub_check_if_cached=skip_hub_check_if_cached,
    )


def download_control_vector_to_drive(
    hf_repo: str,
    control_vector_filename: str,
    drive_models_dir: Path,
    hf_token: str | None = None,
    repo_files: Sequence[str] | None = None,
    verify_sha256: bool = False,
    skip_hub_check_if_cached: bool = True,
) -> Path:
    """Download a Control Vector GGUF file from Hugging Face into the model directory."""
    return _download_aux_gguf_to_drive(
        hf_repo=hf_repo,
        filename=control_vector_filename,
        label="Control vector",
        drive_models_dir=drive_models_dir,
        hf_token=hf_token,
        repo_files=repo_files,
        verify_sha256=verify_sha256,
        skip_hub_check_if_cached=skip_hub_check_if_cached,
    )


def prepare_model_for_serving(
    drive_gguf_paths: Sequence[Path],
    local_ssd_dir: Path,
    prefer_local_ssd: bool = True,
    safety_factor: float = 1.2,
    already_on_local_ssd: bool = False,
    mmproj_path: Path | None = None,
    mtp_path: Path | None = None,
    ple_path: Path | None = None,
    control_vector_path: Path | None = None,
    reserve_bytes: int = 0,
) -> ModelPathResult:
    """Stage GGUF shards and optional mmproj, MTP, PLE, or control vector sidecars to local SSD when space is available. Otherwise serve them from Drive."""
    if not drive_gguf_paths:
        raise ValueError("drive_gguf_paths must contain at least one GGUF file")

    paths = tuple(Path(p) for p in drive_gguf_paths)
    mmproj = Path(mmproj_path) if mmproj_path is not None else None
    mtp = Path(mtp_path) if mtp_path is not None else None
    ple = Path(ple_path) if ple_path is not None else None
    cvec = Path(control_vector_path) if control_vector_path is not None else None
    if already_on_local_ssd:
        return ModelPathResult(
            model_path=paths[0],
            shard_paths=paths,
            use_no_mmap=False,
            source="local_ssd",
            mmproj_path=mmproj,
            mtp_path=mtp,
            ple_path=ple,
            control_vector_path=cvec,
        )

    if not prefer_local_ssd:
        return ModelPathResult(
            model_path=paths[0],
            shard_paths=paths,
            use_no_mmap=True,
            source="drive_direct",
            mmproj_path=mmproj,
            mtp_path=mtp,
            ple_path=ple,
            control_vector_path=cvec,
        )

    total_bytes = sum(p.stat().st_size for p in paths)
    if mmproj is not None:
        total_bytes += mmproj.stat().st_size
    if mtp is not None:
        total_bytes += mtp.stat().st_size
    if ple is not None:
        total_bytes += ple.stat().st_size
    if cvec is not None:
        total_bytes += cvec.stat().st_size
    local_ssd_dir.mkdir(parents=True, exist_ok=True)
    _, _, free_bytes = shutil.disk_usage(local_ssd_dir)

    for src in (*paths, mmproj, mtp, ple, cvec):
        if src is not None:
            dst = local_ssd_dir / src.name
            if dst.is_file() and dst.stat().st_size == src.stat().st_size:
                total_bytes -= src.stat().st_size
    required_bytes = int(total_bytes * safety_factor) + reserve_bytes
    if free_bytes >= required_bytes:
        staged: list[Path] = []
        for src in paths:
            dst = local_ssd_dir / src.name
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dst)
            staged.append(dst)
        staged_mmproj: Path | None = None
        if mmproj is not None:
            dst_mmproj = local_ssd_dir / mmproj.name
            if not dst_mmproj.exists() or dst_mmproj.stat().st_size != mmproj.stat().st_size:
                shutil.copy2(mmproj, dst_mmproj)
            staged_mmproj = dst_mmproj
        staged_mtp: Path | None = None
        if mtp is not None:
            dst_mtp = local_ssd_dir / mtp.name
            if not dst_mtp.exists() or dst_mtp.stat().st_size != mtp.stat().st_size:
                shutil.copy2(mtp, dst_mtp)
            staged_mtp = dst_mtp
        staged_ple: Path | None = None
        if ple is not None:
            dst_ple = local_ssd_dir / ple.name
            if not dst_ple.exists() or dst_ple.stat().st_size != ple.stat().st_size:
                shutil.copy2(ple, dst_ple)
            staged_ple = dst_ple
        staged_cvec: Path | None = None
        if cvec is not None:
            dst_cvec = local_ssd_dir / cvec.name
            if not dst_cvec.exists() or dst_cvec.stat().st_size != cvec.stat().st_size:
                shutil.copy2(cvec, dst_cvec)
            staged_cvec = dst_cvec
        return ModelPathResult(
            model_path=staged[0],
            shard_paths=tuple(staged),
            use_no_mmap=False,
            source="local_ssd",
            mmproj_path=staged_mmproj,
            mtp_path=staged_mtp,
            ple_path=staged_ple,
            control_vector_path=staged_cvec,
        )

    _logger.warning(
        "Insufficient local SSD space for staging (free=%.2f GB, required=%.2f GB, "
        "reserve=%.2f GB); falling back to drive_direct (Google Drive FUSE).",
        free_bytes / 1e9,
        required_bytes / 1e9,
        reserve_bytes / 1e9,
    )
    return ModelPathResult(
        model_path=paths[0],
        shard_paths=paths,
        use_no_mmap=True,
        source="drive_direct",
        mmproj_path=mmproj,
        mtp_path=mtp,
        ple_path=ple,
        control_vector_path=cvec,
    )


def _get_nv_cache_lock(dst: Path) -> threading.Lock:
    key = dst.resolve(strict=False)
    with _NV_CACHE_LOCKS_GUARD:
        lock = _NV_CACHE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _NV_CACHE_LOCKS[key] = lock
        return lock


def sync_dir_skip_unchanged(src: Path, dst: Path) -> tuple[int, int]:
    """Copy missing or size-changed files from src to dst atomically.

    Return (copied_count, skipped_count).
    """
    if not src.is_dir():
        return (0, 0)
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    skipped = 0
    for root, _dirs, files in os.walk(src):
        rel = Path(root).relative_to(src)
        target_dir = dst / rel
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in files:
            src_file = Path(root) / name
            dst_file = target_dir / name
            try:
                src_size = src_file.stat().st_size
            except FileNotFoundError:
                continue
            try:
                if dst_file.is_file() and dst_file.stat().st_size == src_size:
                    skipped += 1
                    continue
            except OSError:
                pass
            tmp_file = target_dir / f".{name}.tmp-{os.getpid()}-{threading.get_ident()}"
            try:
                shutil.copy2(src_file, tmp_file)
                os.replace(tmp_file, dst_file)
            except FileNotFoundError:
                with contextlib.suppress(OSError):
                    tmp_file.unlink(missing_ok=True)
                if not src_file.exists():
                    continue
                raise
            except OSError:
                with contextlib.suppress(OSError):
                    tmp_file.unlink(missing_ok=True)
                raise
            copied += 1
    return (copied, skipped)


def sync_nv_cache(src: Path, dst: Path, *, enabled: bool = True) -> tuple[int, int]:
    """Synchronize CUDA JIT cache directory synchronously with single-writer guard."""
    if not enabled or not src.is_dir():
        return (0, 0)
    lock = _get_nv_cache_lock(dst)
    if not lock.acquire(blocking=False):
        return (0, 0)
    try:
        return sync_dir_skip_unchanged(src, dst)
    except OSError:
        return (0, 0)
    finally:
        lock.release()


def start_nv_cache_sync(
    src: Path,
    dst: Path,
    *,
    enabled: bool = True,
    on_error: Callable[[OSError], None] | None = None,
) -> threading.Thread | None:
    """Start a background CUDA JIT cache write-back thread with single-writer guard."""
    if not enabled or not src.is_dir():
        return None
    lock = _get_nv_cache_lock(dst)
    if not lock.acquire(blocking=False):
        return None

    def _worker() -> None:
        try:
            sync_dir_skip_unchanged(src, dst)
        except OSError as exc:
            if on_error is not None:
                on_error(exc)
        finally:
            lock.release()

    thread = threading.Thread(target=_worker, name="nv-cache-sync", daemon=True)
    thread.start()
    return thread
