#!/usr/bin/env python3
"""Discover and rank cross-repo Hugging Face GGUF artifacts for a target base model."""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parents[1] / "references" / "trusted_owners.yaml"
_UNCENSORED_KEYWORDS = ("uncensored", "abliterated", "heretic", "oblivion", "erotica")


def load_trusted_owners(path: Path = DEFAULT_REGISTRY_PATH) -> list[dict[str, Any]]:
    """Load the trusted HF owners registry YAML."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("owners"), list):
        return []
    return [dict(item) for item in data["owners"] if isinstance(item, dict) and item.get("owner")]


def load_trusted_repos(path: Path = DEFAULT_REGISTRY_PATH) -> list[str]:
    """Load trusted HF repo IDs from the registry YAML."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("trusted_repos"), list):
        return []
    return [str(r).strip() for r in data["trusted_repos"] if isinstance(r, str) and "/" in r]


def classify_gguf_files(paths: Sequence[str]) -> dict[str, list[str]]:
    """Classify repository GGUF paths into weights, mmproj, mtp, and ple buckets."""
    buckets: dict[str, list[str]] = {"weights": [], "mmproj": [], "mtp": [], "ple": []}
    for path in sorted(paths):
        lower = path.lower()
        if not lower.endswith(".gguf"):
            continue
        name = Path(path).name.lower()
        if "mmproj" in name:
            buckets["mmproj"].append(path)
        elif name.startswith("mtp-") or "/mtp/" in f"/{lower}":
            buckets["mtp"].append(path)
        elif (
            "ngram" in name
            or "-ple-" in name
            or name.startswith("ple-")
            or "/ngram/" in f"/{lower}"
        ):
            buckets["ple"].append(path)
        else:
            buckets["weights"].append(path)
    return buckets


def _infer_variant(repo_id: str, owner_variant: str = "base") -> str:
    lower = repo_id.lower()
    if any(kw in lower for kw in _UNCENSORED_KEYWORDS):
        return "uncensored"
    return owner_variant


def rank_candidates(
    repos: Sequence[dict[str, Any]],
    *,
    variant: str = "any",
    goal: str = "balanced",
    prefer_owners: set[str] | None = None,
    prefer_repos: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Rank discovered repositories according to variant policy, goal, and user preferences."""
    pref_owners = {o.lower() for o in (prefer_owners or set())}
    pref_repos = {r.lower() for r in (prefer_repos or set())}

    scored: list[dict[str, Any]] = []
    for item in repos:
        repo_id = str(item["repo"])
        owner = str(item.get("owner", repo_id.split("/")[0]))
        repo_variant = str(item.get("variant") or _infer_variant(repo_id))
        files = item.get("files") or {}
        has_weights = bool(files.get("weights"))
        has_aux = bool(files.get("mmproj") or files.get("mtp") or files.get("ple"))

        if variant == "uncensored":
            eligible_for_weights = has_weights and repo_variant == "uncensored"
        elif variant == "base":
            eligible_for_weights = has_weights and repo_variant == "base"
        else:
            eligible_for_weights = has_weights

        score = 0
        if repo_id.lower() in pref_repos:
            score += 100
        if owner.lower() in pref_owners:
            score += 50
        if eligible_for_weights:
            score += 20
        if files.get("mtp"):
            score += 10 if goal in ("max_speed", "balanced") else 4
        if files.get("ple"):
            score += 10 if goal in ("max_speed", "max_context", "balanced") else 2
        if files.get("mmproj"):
            score += 5
        if goal == "max_quality" and owner.lower() in ("ggml-org", "bartowski", "unsloth"):
            score += 8

        enriched = dict(item)
        enriched["variant"] = repo_variant
        enriched["eligible_for_weights"] = eligible_for_weights
        enriched["eligible_for_aux"] = has_aux
        enriched["score"] = score
        scored.append(enriched)

    scored.sort(key=lambda r: (-int(r["score"]), str(r["repo"]).lower()))
    return scored


def resolve_hf_token(cache_token_path: Path | None = None) -> str | None:
    """Resolve HF_TOKEN from environment variables, .env in cwd or parent directories, or ~/.cache/huggingface/token."""
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val

    cur = Path.cwd().resolve()
    for directory in (cur, *cur.parents):
        env_file = directory / ".env"
        if env_file.is_file():
            for raw_line in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
                    continue
                v = v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
                    v = v[1:-1]
                if v:
                    return v
        if (directory / ".git").exists():
            break

    token_path = cache_token_path or (Path.home() / ".cache" / "huggingface" / "token")
    if token_path.is_file():
        val = token_path.read_text(encoding="utf-8", errors="replace").strip()
        if val:
            return val
    return None


def _fetch_json(url: str, timeout_s: float = 10.0, token: str | None = None) -> Any:
    headers = {"User-Agent": "colab-run-llm-audit/2.0"}
    tok = token if token is not None else resolve_hf_token()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as err:
        if err.code in (401, 403):
            hint = (
                "HF_TOKEN is set, so the repo may be gated, private, or removed"
                if tok
                else "HF_TOKEN is not set; add HF_TOKEN=hf_... to .env or environment"
            )
            print(f"ERROR: HTTP {err.code} ({err.reason}) for {url}. {hint}.", file=sys.stderr)
        raise


def _query_owner_repos(owner: str, query: str) -> list[str]:
    encoded = urllib.parse.urlencode({"author": owner, "search": query, "limit": 5})
    url = f"https://huggingface.co/api/models?{encoded}"
    data = _fetch_json(url, timeout_s=10.0)
    if not isinstance(data, list):
        return []
    return [str(m["id"]) for m in data if isinstance(m, dict) and m.get("id")]


def _inspect_repo_tree(repo_id: str, owner_variant: str) -> dict[str, Any]:
    tree = _fetch_json(
        f"https://huggingface.co/api/models/{repo_id}/tree/main?recursive=true", timeout_s=10.0
    )
    paths = [
        str(item["path"]) for item in tree if isinstance(item, dict) and item.get("type") == "file"
    ]
    files = classify_gguf_files(paths)
    return {
        "repo": repo_id,
        "owner": repo_id.split("/")[0],
        "variant": _infer_variant(repo_id, owner_variant),
        "files": files,
    }


def _parse_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Discover and rank cross-repo Hugging Face GGUF artifacts for a base model."
    )
    parser.add_argument(
        "--query", required=True, help="Base model search query, for example Qwen4-35B-A3B."
    )
    parser.add_argument("--variant", choices=("any", "base", "uncensored"), default="any")
    parser.add_argument(
        "--goal",
        choices=("balanced", "max_speed", "max_quality", "max_context"),
        default="balanced",
    )
    parser.add_argument(
        "--extra-owners", default="", help="Comma-separated extra HF owners to query"
    )
    parser.add_argument(
        "--extra-repos", default="", help="Comma-separated explicit owner/repo IDs to inspect"
    )
    parser.add_argument(
        "--prefer-owners", default="", help="Comma-separated owners to boost in ranking"
    )
    parser.add_argument(
        "--prefer-repos", default="", help="Comma-separated repos to boost in ranking"
    )
    parser.add_argument("--exclude-owners", default="", help="Comma-separated owners to exclude")
    parser.add_argument(
        "--strict-owners", action="store_true", help="Only search --extra-owners / --extra-repos"
    )
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY_PATH)
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    args = parser.parse_args(argv)

    exclude = {o.lower() for o in _parse_csv(args.exclude_owners)}
    owner_variants: dict[str, str] = {}
    owners: list[str] = []
    if not args.strict_owners and args.registry.is_file():
        for entry in load_trusted_owners(args.registry):
            o = str(entry["owner"])
            if o.lower() not in exclude:
                owners.append(o)
                owner_variants[o.lower()] = str(entry.get("variant", "base"))
    for o in _parse_csv(args.extra_owners):
        if o.lower() not in exclude and o.lower() not in owner_variants:
            owners.append(o)
            owner_variants[o.lower()] = "base"

    candidate_repo_ids: set[str] = set(_parse_csv(args.extra_repos))
    if not args.strict_owners and args.registry.is_file():
        q = args.query.strip().lower()
        for repo_id in load_trusted_repos(args.registry):
            owner = repo_id.split("/", 1)[0].lower()
            if owner not in exclude and (not q or q in repo_id.lower()):
                candidate_repo_ids.add(repo_id)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(_query_owner_repos, owner, args.query): owner for owner in owners}
        for fut in as_completed(futs):
            owner = futs[fut]
            try:
                for repo_id in fut.result():
                    candidate_repo_ids.add(repo_id)
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                print(f"WARNING: HF query failed for owner {owner}: {exc}", file=sys.stderr)

    inspected: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {
            pool.submit(
                _inspect_repo_tree,
                repo_id,
                owner_variants.get(repo_id.split("/")[0].lower(), "base"),
            ): repo_id
            for repo_id in sorted(candidate_repo_ids)
        }
        for fut in as_completed(futs):
            repo_id = futs[fut]
            try:
                inspected.append(fut.result())
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                print(f"WARNING: HF tree fetch failed for {repo_id}: {exc}", file=sys.stderr)

    ranked = rank_candidates(
        inspected,
        variant=args.variant,
        goal=args.goal,
        prefer_owners=set(_parse_csv(args.prefer_owners)),
        prefer_repos=set(_parse_csv(args.prefer_repos)),
    )

    if args.as_json:
        print(json.dumps(ranked, indent=2))
    else:
        for r in ranked:
            f = r["files"]
            print(
                f"[{r['score']:>3}] {r['repo']} (variant={r['variant']}, "
                f"weights={len(f['weights'])}, mmproj={len(f['mmproj'])}, "
                f"mtp={len(f['mtp'])}, ple={len(f['ple'])}, "
                f"eligible_weights={r['eligible_for_weights']})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
