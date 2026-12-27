#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "jsonschema",
#   "pillow",
#   "pyyaml",
# ]
# ///
"""Generate the 1280x640 GitHub social preview image using the samuele.lol Open Graph style."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from sync_profiles import (  # noqa: E402
    expected_social_preview_meta,
    load_all_profiles,
    load_tier_names,
)

FONTS_DIR = REPO_ROOT / "assets" / "fonts"
DEFAULT_OUTPUT = REPO_ROOT / "assets" / "social-preview.png"

WIDTH, HEIGHT = 1280, 640
BG = "#000000"
HAIRLINE = "#1f1f1f"
WHITE = "#ffffff"
OFF_WHITE = "#ededed"
SILVER = "#a1a1a1"
MARGIN_X = 90
BORDER_INSET = 38


def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS_DIR / name), size)


def render_social_preview(
    profile_count: int, tier_count: int, output_path: Path = DEFAULT_OUTPUT
) -> Path:
    img = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(img)

    draw.rectangle(
        [BORDER_INSET, BORDER_INSET, WIDTH - BORDER_INSET, HEIGHT - BORDER_INSET],
        outline=HAIRLINE,
        width=1,
    )

    crumb = "github.com / Fancazista"
    f_crumb = _font("geist-mono-regular.ttf", 21)
    draw.text((MARGIN_X, 90), crumb, font=f_crumb, fill=SILVER)
    cb = draw.textbbox((MARGIN_X, 90), crumb, font=f_crumb)
    draw.rectangle([cb[2] + 12, 91, cb[2] + 24, 114], fill=WHITE)

    title = "colab-run-llm"
    f_title = _font("geist-mono-bold.ttf", 62)
    title_y = 200
    draw.text((MARGIN_X, title_y), title, font=f_title, fill=WHITE)
    tb = draw.textbbox((MARGIN_X, title_y), title, font=f_title)
    draw.rectangle([tb[2] + 18, title_y + 10, tb[2] + 44, title_y + 64], fill=WHITE)

    draw.text(
        (MARGIN_X, 304),
        "OpenAI & Anthropic API on Google Colab",
        font=_font("inter-semibold.ttf", 32),
        fill=OFF_WHITE,
    )
    draw.text(
        (MARGIN_X, 366),
        "Run 26B to 35B GGUF models on T4, L4, A100, or H100 via llama.cpp or Strata.",
        font=_font("inter-regular.ttf", 24),
        fill=SILVER,
    )
    draw.text(
        (MARGIN_X, 404),
        "Ready for Claude Code, pi, Hermes, and DeepSeek Harness.",
        font=_font("inter-regular.ttf", 24),
        fill=SILVER,
    )

    div_y = 496
    draw.line([(MARGIN_X, div_y), (WIDTH - MARGIN_X, div_y)], fill=HAIRLINE, width=1)

    footer_left = f"{profile_count} profiles · {tier_count} GPU tiers · MIT"
    draw.text((MARGIN_X, 530), footer_left, font=_font("geist-mono-regular.ttf", 21), fill=SILVER)

    host = "samuele.lol"
    f_host = _font("geist-mono-bold.ttf", 21)
    hb = draw.textbbox((0, 0), host, font=f_host)
    draw.text((WIDTH - MARGIN_X - (hb[2] - hb[0]), 530), host, font=f_host, fill=OFF_WHITE)

    pnginfo = PngInfo()
    for key, value in expected_social_preview_meta(profile_count, tier_count).items():
        pnginfo.add_text(key, value)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG", optimize=True, pnginfo=pnginfo)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate assets/social-preview.png")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="Output PNG path")
    args = parser.parse_args(argv)

    profile_count = len(load_all_profiles())
    tier_count = len(load_tier_names())
    out = render_social_preview(profile_count, tier_count, args.out)
    print(f"Generated {out} ({WIDTH}x{HEIGHT}, {profile_count} profiles, {tier_count} GPU tiers)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
