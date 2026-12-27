#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "jsonschema",
#   "pillow",
#   "pyyaml",
# ]
# ///
"""Synchronize notebooks/colab_serve.ipynb, docs/models.md, README.md counts, and assets/social-preview.png from profiles/*/*.yaml."""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from colab_llm.profiles import strata_can_run  # noqa: E402

PROFILES_DIR = REPO_ROOT / "profiles"
SCHEMA_PATH = PROFILES_DIR / "schema.json"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "colab_serve.ipynb"
MODELS_DOC_PATH = REPO_ROOT / "docs" / "models.md"
README_PATH = REPO_ROOT / "README.md"
SOCIAL_PREVIEW_PATH = REPO_ROOT / "assets" / "social-preview.png"
SOCIAL_PREVIEW_RENDER_VERSION = "1"
SOCIAL_PREVIEW_KEYS = {
    "profiles": "colab_run_llm_profiles",
    "tiers": "colab_run_llm_tiers",
    "render_version": "colab_run_llm_render_version",
}
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

START_MARKER = "<!-- PROFILES_TABLE_START -->"
END_MARKER = "<!-- PROFILES_TABLE_END -->"

VARIANT_LABELS = {
    "abliterated": "`abliterated`",
    "uncensored": "`uncensored`",
    "heretic": "`heretic`",
    "cvec-uncensored": "`cvec-uncensored`",
    "finetune": "`finetune`",
    "base": "`base`",
}


def load_all_profiles(profiles_dir: Path = PROFILES_DIR) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    for path in sorted(profiles_dir.rglob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "model_id" in data:
            profiles.append(data)
    return sorted(profiles, key=lambda p: p["model_id"])


def _fmt_ctx(ctx: int) -> str:
    if ctx >= 1048576:
        return "1M"
    if ctx % 1024 == 0:
        return f"{ctx // 1024}k"
    return str(ctx)


def _fmt_mode(cfg: dict[str, Any], label: str) -> str:
    if not cfg.get("supported"):
        return f"**{label}:** *Unsupported*"
    quant = cfg["quant"]
    is_strata = "context" in cfg and "ctx_size" not in cfg
    ctx = _fmt_ctx(int(cfg["context"] if is_strata else cfg["ctx_size"]))
    kv = cfg["kv"] if is_strata else cfg["cache_type_k"]
    vram = cfg["estimated_vram_gb"]
    flags = cfg.get("extra_flags") or []
    extras: list[str] = []
    if is_strata:
        extras.append("Strata")
        if cfg.get("mtp", "auto") != "off":
            extras.append("MTP")
        if cfg.get("effort"):
            extras.append(f"`effort={cfg['effort']}`")
    else:
        if "--n-cpu-moe" in flags:
            idx = flags.index("--n-cpu-moe")
            extras.append(f"`--n-cpu-moe {flags[idx + 1]}`")
        elif cfg.get("ngl", 99) < 99:
            extras.append(f"`ngl={cfg['ngl']}`")
        else:
            extras.append("full GPU")
        if cfg.get("mtp_filename") or ("--spec-type" in flags and "draft-mtp" in flags):
            extras.append("MTP")
    extra_str = ", ".join(extras)
    return f"**{label}:** `{quant}`, {ctx}, `{kv}` KV, {extra_str}, ~{vram:.1f} GB"


def _fmt_tier_cell(tier_cfg: dict[str, Any]) -> str:
    s_cfg = tier_cfg["single"]
    p_cfg = tier_cfg["parallel"]
    if not s_cfg.get("supported") and not p_cfg.get("supported"):
        return "*Unsupported*"
    p_label = f"P ({p_cfg['parallel']})" if p_cfg.get("supported") else "P"
    return f"{_fmt_mode(s_cfg, 'S')}<br>{_fmt_mode(p_cfg, p_label)}"


def _tier_summary(tiers: dict[str, Any]) -> str:
    supported = [
        t
        for t, m in tiers.items()
        if m["single"].get("supported") or m["parallel"].get("supported")
    ]
    if len(supported) == 6:
        return "All 6 tiers (`t4_16gb` to `h100_80gb`)"
    return ", ".join(f"`{t}`" for t in supported)


def _has_supported_modes(tiers: dict[str, Any]) -> bool:
    return any(
        m["single"].get("supported") or m["parallel"].get("supported") for m in tiers.values()
    )


def _profile_engines(p: dict[str, Any]) -> tuple[bool, bool, dict[str, Any]]:
    has_llama = _has_supported_modes(p["tiers"])
    strata_tiers = (p.get("strata") or {}).get("tiers") or {}
    has_strata = strata_can_run(p) and _has_supported_modes(strata_tiers)
    return has_llama, has_strata, strata_tiers


def render_readme_section(profiles: list[dict[str, Any]]) -> str:
    lines: list[str] = [
        START_MARKER,
        f"### Included models ({len(profiles)})",
        "",
        "| Model slug (`<owner>/<model>`) | Variant | Architecture | Engines | Tier support | Vision | Control vector | Hugging Face repo | Sampling (`temp / top_p / top_k / min_p`) |",
        "| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- | :--- |",
    ]
    for p in profiles:
        slug = p["model_id"]
        variant = VARIANT_LABELS.get(p.get("variant", ""), f"`{p.get('variant', 'unknown')}`")
        arch = f"**{p['architecture'].upper()}**"
        has_llama, has_strata, strata_tiers = _profile_engines(p)
        engine_list = [e for e, ok in (("`llama.cpp`", has_llama), ("`strata`", has_strata)) if ok]
        engines = ", ".join(engine_list) if engine_list else "*None*"
        if has_llama and has_strata:
            llama_tiers_str = _tier_summary(p["tiers"])
            strata_tiers_str = _tier_summary(strata_tiers)
            tiers_str = (
                llama_tiers_str
                if llama_tiers_str == strata_tiers_str
                else f"`llama.cpp`: {llama_tiers_str}; `strata`: {strata_tiers_str}"
            )
        else:
            tiers_str = _tier_summary(p["tiers"] if has_llama else strata_tiers)
        vision = f"Yes (`{p['mmproj_filename']}`)" if p.get("mmproj_filename") else "No"
        if p.get("control_vector_filename"):
            cvec_parts = [f"`{p['control_vector_filename']}`"]
            if p.get("control_vector_scale") is not None:
                cvec_parts.append(f"`scale={p['control_vector_scale']}`")
            if p.get("control_vector_layer_range"):
                s_l, e_l = p["control_vector_layer_range"]
                cvec_parts.append(f"`L{s_l}-{e_l}`")
            cvec = f"Yes ({', '.join(cvec_parts)})"
        else:
            cvec = "No"
        hf_repo = f"[`{p['hf_repo']}`](https://huggingface.co/{p['hf_repo']})"
        s = p["sampling"]
        sampling = f"`{s['temp']} / {s['top_p']} / {s['top_k']} / {s['min_p']}`"
        lines.append(
            f"| `{slug}` | {variant} | {arch} | {engines} | {tiers_str} | {vision} | {cvec} | {hf_repo} | {sampling} |"
        )

    lines.extend(
        [
            "",
            "### Key tier configurations (`single` / `parallel`)",
            "",
            "> `v100_16gb` mirrors `t4_16gb` with `flash_attn: auto`, and `h100_80gb` mirrors `a100_80gb`.",
            "",
            "| Model (`<owner>/<model>`) | `t4_16gb` (16 GB) | `l4_24gb` (24 GB) | `a100_40gb` (40 GB) | `a100_80gb` (80 GB) |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for p in profiles:
        slug = p["model_id"]
        has_llama, has_strata, strata_tiers = _profile_engines(p)
        if has_llama and has_strata:
            rows = [
                (f"**`{slug}`** (`llama.cpp`)", p["tiers"]),
                (f"**`{slug}`** (`strata`)", strata_tiers),
            ]
        elif has_strata:
            rows = [(f"**`{slug}`**", strata_tiers)]
        else:
            rows = [(f"**`{slug}`**", p["tiers"])]
        for label, t in rows:
            lines.append(
                f"| {label} | {_fmt_tier_cell(t['t4_16gb'])} | {_fmt_tier_cell(t['l4_24gb'])} "
                f"| {_fmt_tier_cell(t['a100_40gb'])} | {_fmt_tier_cell(t['a100_80gb'])} |"
            )
    lines.append(END_MARKER)
    return "\n".join(lines)


def sync_notebook_text(nb_text: str, slugs: list[str], profile_count: int, tier_count: int) -> str:
    nb = json.loads(nb_text)
    param_list = json.dumps(slugs)
    pattern = re.compile(r'^(MODEL_SLUG\s*=\s*"[^"]*"\s*#@param\s*)\[.*\](\s*)$')
    counts_pattern = re.compile(r"\d+ VRAM-calibrated profiles across \d+ GPU tiers")
    replaced = False
    counts_replaced = False
    for cell in nb.get("cells", []):
        source = cell.get("source", [])
        for i, line in enumerate(source):
            m = pattern.match(line.rstrip("\n"))
            if m:
                newline = "\n" if line.endswith("\n") else ""
                source[i] = f"{m.group(1)}{param_list}{m.group(2)}{newline}"
                replaced = True
            updated_line, count = counts_pattern.subn(
                f"{profile_count} VRAM-calibrated profiles across {tier_count} GPU tiers",
                line,
            )
            if count:
                source[i] = updated_line
                counts_replaced = True
    if not replaced:
        raise RuntimeError("Could not find MODEL_SLUG #@param line in notebooks/colab_serve.ipynb")
    if not counts_replaced:
        raise RuntimeError("Could not find profile/tier count line in notebooks/colab_serve.ipynb")
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


def sync_readme_text(readme_text: str, profiles: list[dict[str, Any]]) -> str:
    if START_MARKER not in readme_text or END_MARKER not in readme_text:
        raise RuntimeError(f"Missing {START_MARKER} / {END_MARKER} markers in docs/models.md")
    new_block = render_readme_section(profiles)
    pattern = re.compile(
        rf"{re.escape(START_MARKER)}.*?{re.escape(END_MARKER)}",
        re.DOTALL,
    )
    return pattern.sub(new_block, readme_text, count=1)


def load_tier_names(schema_path: Path = SCHEMA_PATH) -> list[str]:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    return list(schema["properties"]["tiers"]["required"])


def sync_readme_counts_text(readme_text: str, profile_count: int, tiers: list[str]) -> str:
    tier_count = len(tiers)
    first_tier, last_tier = tiers[0], tiers[-1]
    replacements = [
        (
            re.compile(
                r"\*\*\d+ VRAM-calibrated profiles\.\*\*.*?across \d+ GPU tiers \(`[^`]+` through `[^`]+`\)\."
            ),
            (
                f"**{profile_count} VRAM-calibrated profiles.** Detects the GPU via `nvidia-smi` "
                f"and validates every YAML profile against `profiles/schema.json` across "
                f"{tier_count} GPU tiers (`{first_tier}` through `{last_tier}`)."
            ),
            "profiles/GPU-tiers bullet",
        ),
        (
            re.compile(r"Auto-generated table of all \d+ included models"),
            f"Auto-generated table of all {profile_count} included models",
            "docs/models.md summary row",
        ),
    ]
    updated = readme_text
    for pattern, repl, label in replacements:
        updated, count = pattern.subn(repl, updated, count=1)
        if count != 1:
            raise RuntimeError(f"Could not find {label} in README.md")
    return updated


def read_png_text_chunks(path: Path) -> dict[str, str]:
    """Read PNG tEXt key-value chunks with the standard library only."""
    try:
        data = path.read_bytes()
    except OSError:
        return {}
    if not data.startswith(_PNG_SIGNATURE):
        return {}
    offset = len(_PNG_SIGNATURE)
    chunks: dict[str, str] = {}
    while offset + 8 <= len(data):
        length, ctype = struct.unpack(">I4s", data[offset : offset + 8])
        offset += 8
        chunk_end = offset + length
        if chunk_end + 4 > len(data):
            return {}
        if ctype == b"tEXt":
            raw = data[offset:chunk_end]
            sep = raw.find(b"\x00")
            if sep > 0:
                chunks[raw[:sep].decode("latin-1")] = raw[sep + 1 :].decode("latin-1")
        elif ctype == b"IEND":
            break
        offset = chunk_end + 4
    return chunks


def expected_social_preview_meta(profile_count: int, tier_count: int) -> dict[str, str]:
    return {
        SOCIAL_PREVIEW_KEYS["profiles"]: str(profile_count),
        SOCIAL_PREVIEW_KEYS["tiers"]: str(tier_count),
        SOCIAL_PREVIEW_KEYS["render_version"]: SOCIAL_PREVIEW_RENDER_VERSION,
    }


def social_preview_in_sync(path: Path, profile_count: int, tier_count: int) -> bool:
    meta = read_png_text_chunks(path)
    expected = expected_social_preview_meta(profile_count, tier_count)
    return all(meta.get(key) == value for key, value in expected.items())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sync notebook, docs/models.md, README.md counts, and social-preview.png from profiles/*/*.yaml"
    )
    parser.add_argument(
        "--check", action="store_true", help="Exit non-zero if files are out of sync"
    )
    parser.add_argument(
        "--force-social-preview",
        action="store_true",
        help="Regenerate assets/social-preview.png even when its metadata matches",
    )
    args = parser.parse_args(argv)

    profiles = load_all_profiles()
    tiers = load_tier_names()
    slugs = [p["model_id"] for p in profiles]

    nb_old = NOTEBOOK_PATH.read_text(encoding="utf-8")
    nb_new = sync_notebook_text(nb_old, slugs, len(profiles), len(tiers))

    models_old = MODELS_DOC_PATH.read_text(encoding="utf-8")
    models_new = sync_readme_text(models_old, profiles)

    readme_old = README_PATH.read_text(encoding="utf-8")
    readme_new = sync_readme_counts_text(readme_old, len(profiles), tiers)

    preview_ok = social_preview_in_sync(SOCIAL_PREVIEW_PATH, len(profiles), len(tiers))

    out_of_sync: list[str] = []
    if nb_old != nb_new:
        out_of_sync.append(str(NOTEBOOK_PATH.relative_to(REPO_ROOT)))
    if models_old != models_new:
        out_of_sync.append(str(MODELS_DOC_PATH.relative_to(REPO_ROOT)))
    if readme_old != readme_new:
        out_of_sync.append(str(README_PATH.relative_to(REPO_ROOT)))
    if not preview_ok:
        out_of_sync.append(str(SOCIAL_PREVIEW_PATH.relative_to(REPO_ROOT)))

    if args.check:
        if out_of_sync:
            print("Out of sync:", ", ".join(out_of_sync), file=sys.stderr)
            print("Run: uv run scripts/sync_profiles.py", file=sys.stderr)
            return 1
        print(f"OK: {len(profiles)} profiles, {len(tiers)} tiers in sync.")
        return 0

    if nb_old != nb_new:
        NOTEBOOK_PATH.write_text(nb_new, encoding="utf-8")
    if models_old != models_new:
        MODELS_DOC_PATH.write_text(models_new, encoding="utf-8")
    if readme_old != readme_new:
        README_PATH.write_text(readme_new, encoding="utf-8")
    if args.force_social_preview or not preview_ok:
        scripts_dir = str(REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        # Lazy import avoids a circular import with generate_social_preview.py and keeps --check Pillow-free.
        try:
            from generate_social_preview import render_social_preview
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Pillow is required to regenerate assets/social-preview.png. "
                "Run: uv run scripts/sync_profiles.py"
            ) from exc
        render_social_preview(len(profiles), len(tiers), SOCIAL_PREVIEW_PATH)
        if str(SOCIAL_PREVIEW_PATH.relative_to(REPO_ROOT)) not in out_of_sync:
            out_of_sync.append(str(SOCIAL_PREVIEW_PATH.relative_to(REPO_ROOT)))
    print(f"Synced {len(profiles)} profiles. Updated: {out_of_sync or ['(no changes)']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
