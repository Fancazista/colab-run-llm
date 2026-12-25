"""Render dual-theme (light/dark) 2x PNG visuals using samuele.lol design tokens.

Usage:
    python scripts/render_visuals.py --all
    python scripts/render_visuals.py --diagram architecture
    python scripts/render_visuals.py --bench assets/visuals/src/benchmarks-t4.json
    python scripts/render_visuals.py --check
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parent.parent
VISUALS_DIR = REPO_ROOT / "assets" / "visuals"
SRC_DIR = VISUALS_DIR / "src"

ThemeName = Literal["light", "dark"]


@dataclass(frozen=True)
class ThemeTokens:
    name: ThemeName
    bg: str
    surface: str
    hairline: str
    ink_max: str
    ink_primary: str
    ink_secondary: str
    ink_muted: str
    error: str


THEMES: dict[ThemeName, ThemeTokens] = {
    "light": ThemeTokens(
        name="light",
        bg="#ffffff",
        surface="#f5f5f5",
        hairline="#e5e5e5",
        ink_max="#000000",
        ink_primary="#171717",
        ink_secondary="#333333",
        ink_muted="#666666",
        error="#dc2626",
    ),
    "dark": ThemeTokens(
        name="dark",
        bg="#000000",
        surface="#1a1a1a",
        hairline="#1f1f1f",
        ink_max="#ffffff",
        ink_primary="#ededed",
        ink_secondary="#a1a1a1",
        ink_muted="#888888",
        error="#f87171",
    ),
}

DIAGRAMS: dict[str, tuple[int, int]] = {
    "architecture": (960, 520),
    "tunnels": (960, 440),
}


@dataclass(frozen=True)
class BenchRow:
    label: str
    sublabel: str
    eval_tok_s: float
    vram_used_gb: float
    vram_total_gb: float
    cold_run_min: float


def load_bench_rows(path: Path) -> list[BenchRow]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict) and "results" in raw:
        items = raw["results"]
    else:
        items = [raw]

    rows: list[BenchRow] = []
    for item in items:
        if "eval_tok_s" in item:
            rows.append(
                BenchRow(
                    label=str(item["label"]),
                    sublabel=str(item["sublabel"]),
                    eval_tok_s=float(item["eval_tok_s"]),
                    vram_used_gb=float(item["vram_used_gb"]),
                    vram_total_gb=float(item["vram_total_gb"]),
                    cold_run_min=float(item["cold_run_min"]),
                )
            )
        else:
            bench = item["benchmark"]
            timings = item["timings_s"]
            gpu = item["gpu"]
            after = item.get("resource_snapshots", {}).get("after_server_ready", {})
            vram_used_mb = float(after.get("gpu", {}).get("memory_used_mb", 0.0))
            vram_total_mb = float(gpu.get("vram_mb", 15360.0))
            profile = str(item.get("profile", "model")).split("/")[-1]
            engine = str(item.get("engine", "unknown"))
            quant = str(item.get("quant", ""))
            rows.append(
                BenchRow(
                    label=profile,
                    sublabel=f"{engine} · {quant}" if quant else engine,
                    eval_tok_s=float(bench["eval_tok_s"]),
                    vram_used_gb=round(vram_used_mb / 1024.0, 2),
                    vram_total_gb=round(vram_total_mb / 1024.0, 1),
                    cold_run_min=round(float(timings["total_s"]) / 60.0, 2),
                )
            )
    return rows


def render_bench_html(rows: list[BenchRow], title: str) -> str:
    max_tok_s = max(r.eval_tok_s for r in rows) * 1.15
    max_vram = max(r.vram_total_gb for r in rows)
    max_cold = max(r.cold_run_min for r in rows) * 1.15

    panels = [
        (
            "Decode speed",
            "tok/s · higher is faster",
            max_tok_s,
            lambda r: r.eval_tok_s,
            lambda r: f"{r.eval_tok_s:.2f}",
        ),
        (
            "VRAM used",
            "GiB on T4 · 14.9 GiB ceiling",
            max_vram,
            lambda r: r.vram_used_gb,
            lambda r: f"{r.vram_used_gb:.1f} / {r.vram_total_gb:.1f}",
        ),
        (
            "Total cold run",
            "minutes · download + setup",
            max_cold,
            lambda r: r.cold_run_min,
            lambda r: f"{int(r.cold_run_min)}m {int(round((r.cold_run_min % 1) * 60)):02d}s",
        ),
    ]

    panel_blocks: list[str] = []
    for p_title, p_sub, p_max, val_fn, fmt_fn in panels:
        bar_rows: list[str] = []
        for idx, row in enumerate(rows):
            val = val_fn(row)
            pct = max(2.0, min(100.0, (val / p_max) * 100.0))
            fill_var = "var(--ink-max)" if idx == 0 else "var(--ink-muted)"
            bar_rows.append(
                f"""
                <div class="bar-row">
                  <div class="bar-meta">
                    <span class="bar-label">{html.escape(row.label)}</span>
                    <span class="bar-sub">{html.escape(row.sublabel)}</span>
                  </div>
                  <div class="bar-track-wrap">
                    <div class="bar-track">
                      <div class="bar-fill" style="width: {pct:.1f}%; background: {fill_var};"></div>
                    </div>
                    <span class="bar-value">{html.escape(fmt_fn(row))}</span>
                  </div>
                </div>"""
            )
        panel_blocks.append(
            f"""
            <div class="panel">
              <div class="panel-head">
                <span class="panel-title">{html.escape(p_title)}</span>
                <span class="panel-sub">{html.escape(p_sub)}</span>
              </div>
              {"".join(bar_rows)}
            </div>"""
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  :root {{
    --bg: #ffffff;
    --surface: #f5f5f5;
    --hairline: #e5e5e5;
    --ink-max: #000000;
    --ink-primary: #171717;
    --ink-secondary: #333333;
    --ink-muted: #666666;
  }}
  :root.dark {{
    --bg: #000000;
    --surface: #1a1a1a;
    --hairline: #1f1f1f;
    --ink-max: #ffffff;
    --ink-primary: #ededed;
    --ink-secondary: #a1a1a1;
    --ink-muted: #888888;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 960px;
    height: 540px;
    background: var(--bg);
    color: var(--ink-primary);
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{
    padding: 36px 44px;
    display: flex;
    flex-direction: column;
    gap: 28px;
  }}
  h1 {{
    font-size: 22px;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--ink-primary);
    line-height: 1.3;
  }}
  .panels {{
    display: flex;
    flex-direction: column;
    gap: 24px;
  }}
  .panel {{
    display: flex;
    flex-direction: column;
    gap: 10px;
    padding-top: 14px;
    border-top: 1px solid var(--hairline);
  }}
  .panel-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
  }}
  .panel-title {{
    font-size: 14px;
    font-weight: 600;
    color: var(--ink-primary);
  }}
  .panel-sub {{
    font-family: "Geist Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12px;
    color: var(--ink-muted);
  }}
  .bar-row {{
    display: grid;
    grid-template-columns: 300px 1fr;
    gap: 20px;
    align-items: center;
  }}
  .bar-meta {{
    display: flex;
    flex-direction: column;
    gap: 2px;
  }}
  .bar-label {{
    font-family: "Geist Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13px;
    color: var(--ink-primary);
  }}
  .bar-sub {{
    font-family: "Geist Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12px;
    color: var(--ink-muted);
  }}
  .bar-track-wrap {{
    display: grid;
    grid-template-columns: 1fr 116px;
    gap: 14px;
    align-items: center;
  }}
  .bar-track {{
    height: 18px;
    background: var(--surface);
    border-radius: 4px;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 4px;
  }}
  .bar-value {{
    font-family: "Geist Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13px;
    font-variant-numeric: tabular-nums;
    color: var(--ink-primary);
    text-align: right;
  }}
</style>
</head>
<body>
  <div class="wrap">
    <h1>{html.escape(title)}</h1>
    <div class="panels">
      {"".join(panel_blocks)}
    </div>
  </div>
</body>
</html>
"""


def find_chrome() -> str:
    for candidate in ("google-chrome", "google-chrome.cmd", "chrome", "msedge"):
        found = shutil.which(candidate)
        if found:
            return found
    raise FileNotFoundError("Could not find google-chrome (or chrome/msedge) on PATH.")


def apply_theme(source_html: str, theme: ThemeName) -> str:
    if theme == "dark":
        return source_html.replace('<html lang="en">', '<html lang="en" class="dark">', 1)
    return source_html


def screenshot_html(
    chrome: str,
    source_html: str,
    out_png: Path,
    width: int,
    height: int,
) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".html", encoding="utf-8", delete=False
    ) as tmp:
        tmp.write(source_html)
        tmp_path = Path(tmp.name)
    try:
        file_url = tmp_path.resolve().as_uri()
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--force-device-scale-factor=2",
            f"--window-size={width},{height}",
            "--hide-scrollbars",
            f"--screenshot={out_png.resolve()}",
            file_url,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    finally:
        tmp_path.unlink(missing_ok=True)


def render_diagram(chrome: str, name: str) -> None:
    src = SRC_DIR / f"{name}.html"
    if not src.exists():
        raise FileNotFoundError(f"Missing diagram source: {src}")
    width, height = DIAGRAMS[name]
    raw_html = src.read_text(encoding="utf-8")
    for theme in ("light", "dark"):
        out = VISUALS_DIR / f"{name}-{theme}.png"
        screenshot_html(chrome, apply_theme(raw_html, theme), out, width, height)
        print(f"rendered {out.relative_to(REPO_ROOT)}")


def render_bench(chrome: str, bench_json: Path) -> None:
    rows = load_bench_rows(bench_json)
    stem = bench_json.stem
    raw_html = render_bench_html(rows, "Measured on a free Colab T4 (12.67 GiB RAM)")
    for theme in ("light", "dark"):
        out = VISUALS_DIR / f"{stem}-{theme}.png"
        screenshot_html(chrome, apply_theme(raw_html, theme), out, 960, 540)
        print(f"rendered {out.relative_to(REPO_ROOT)}")


def check_outputs() -> int:
    expected: list[Path] = []
    for name in DIAGRAMS:
        for theme in ("light", "dark"):
            expected.append(VISUALS_DIR / f"{name}-{theme}.png")
    for bench_json in sorted(SRC_DIR.glob("benchmarks-*.json")):
        for theme in ("light", "dark"):
            expected.append(VISUALS_DIR / f"{bench_json.stem}-{theme}.png")

    missing = [p for p in expected if not p.exists() or p.stat().st_size == 0]
    if missing:
        for path in missing:
            print(f"missing or empty: {path.relative_to(REPO_ROOT)}", file=sys.stderr)
        return 1
    print(f"ok: {len(expected)} visual PNGs present")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="Render all diagrams and benchmark JSONs."
    )
    parser.add_argument("--diagram", choices=sorted(DIAGRAMS), help="Render one named diagram.")
    parser.add_argument("--bench", type=Path, help="Render a benchmark JSON file.")
    parser.add_argument(
        "--check", action="store_true", help="Verify all paired PNGs exist and are non-empty."
    )
    args = parser.parse_args()

    if args.check:
        return check_outputs()

    chrome = find_chrome()
    if args.all:
        for name in DIAGRAMS:
            render_diagram(chrome, name)
        for bench_json in sorted(SRC_DIR.glob("benchmarks-*.json")):
            render_bench(chrome, bench_json)
        return 0
    if args.diagram:
        render_diagram(chrome, args.diagram)
        return 0
    if args.bench:
        render_bench(chrome, args.bench)
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
