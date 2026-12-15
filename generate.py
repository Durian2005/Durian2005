#!/usr/bin/env python3
"""Generate a neofetch-style GitHub profile README card (colored SVG).

Inputs : config.yml, assets/avatar.png
Outputs: assets/profile-dark.svg, assets/profile-light.svg, README.md,
         optional preview.html

Usage  : python generate.py [--preview]
"""
from __future__ import annotations

import argparse
import colorsys
import html
import re
import unicodedata
from collections import deque
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parent
RAMP = " .:-=+*#%@"  # sparse -> dense
START = "<!-- PROFILE:START -->"
END = "<!-- PROFILE:END -->"

FONT_SIZE = 12
CELL = 7.2  # advance width of one monospace cell at 12px
LINE = 19.5  # line height
PAD = 18

PALETTE = {
    "dark": {
        "fg": "#e6edf3",
        "dim": "#484f58",
        "dash": "#3d444d",
        "label": "#79c0ff",
        "title": "#ffa657",
        "user": "#7ee787",
        "at": "#8b949e",
        "host": "#79c0ff",
        "diamonds": ["#f778ba", "#79c0ff", "#d2a8ff", "#7ee787"],
        "ink": "#e6edf3",  # line-art stroke colour
    },
    "light": {
        "fg": "#1f2328",
        "dim": "#8c959f",
        "dash": "#afb8c1",
        "label": "#0969da",
        "title": "#bc4c00",
        "user": "#116329",
        "at": "#57606a",
        "host": "#0969da",
        "diamonds": ["#bf3989", "#0969da", "#8250df", "#1a7f37"],
        "ink": "#1f2328",
    },
}


# --------------------------------------------------------------------------- text
def disp_w(text: str) -> int:
    """Terminal display width: CJK / fullwidth characters count as 2 columns."""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


# ----------------------------------------------------------------------- avatar
def background_mask(img: Image.Image) -> Image.Image:
    """Remove sky / foliage connected to the image border. 255 = keep, 0 = drop."""
    w, h = img.size
    blurred = img.filter(ImageFilter.GaussianBlur(3))
    px = blurred.load()

    def is_bgish(x: int, y: int) -> bool:
        r, g, b = px[x, y]
        hh, ss, _ = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
        deg = hh * 360
        return (120 <= deg <= 225 and ss >= 0.05) or (50 <= deg < 120 and ss >= 0.10)

    seen = [[False] * w for _ in range(h)]
    queue: deque[tuple[int, int]] = deque()

    def seed(x: int, y: int) -> None:
        if not seen[y][x] and is_bgish(x, y):
            seen[y][x] = True
            queue.append((x, y))

    for x in range(w):
        seed(x, 0)
        seed(x, h - 1)
    for y in range(h):
        seed(0, y)
        seed(w - 1, y)

    while queue:
        x, y = queue.popleft()
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < w and 0 <= ny < h and not seen[ny][nx] and is_bgish(nx, ny):
                seen[ny][nx] = True
                queue.append((nx, ny))

    mask = Image.new("L", (w, h), 255)
    mp = mask.load()
    for y in range(h):
        for x in range(w):
            if seen[y][x]:
                mp[x, y] = 0
    return mask


def _hex(rgb: tuple[float, float, float]) -> str:
    return "#%02x%02x%02x" % tuple(max(0, min(255, int(round(v * 255)))) for v in rgb)


def _tune(rgb: tuple[float, float, float], theme: str) -> str:
    """Make the sampled colour readable on the theme background."""
    r, g, b = (v / 255 for v in rgb)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    if theme == "dark":
        s = min(1.0, s * 1.15)
        l = min(0.95, max(0.5, l))
    else:
        s = min(1.0, s * 1.4)
        l = min(0.6, max(0.22, l * 0.52))
    return _hex(colorsys.hls_to_rgb(h, l, s))


BLOCK_THRESHOLD = 0.40
BLOCK_CHARS = {0: " ", 1: "\u2584", 2: "\u2580", 3: "\u2588"}


def prepare_lineart(path: Path, cols: int, rows: int, crop: list[int] | None = None,
                    glyph: str = "block") -> dict:
    """Line-art mode: dark strokes on white become monochrome symbols, background blank.

    glyph='block': half-block cells (row = 2 vertical samples) -> crisp pixel look,
                   eyes / mouth / hands stay readable.
    glyph='ascii': density ramp (" .:-=+*#%@") for a classic ASCII feel.
    White margins are trimmed automatically unless an explicit crop is given.
    """
    img = Image.open(path).convert("L").filter(ImageFilter.GaussianBlur(0.6))
    if crop:
        img = img.crop(tuple(int(v) for v in crop))
    else:
        arr = np.asarray(img)
        ys, xs = np.where(arr < 128)
        if len(xs):
            w, h = img.size
            pad = 15
            img = img.crop((
                max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
                min(w, int(xs.max()) + pad + 1), min(h, int(ys.max()) + pad + 1),
            ))

    if glyph == "block":
        # one cell = 1 horizontal x 2 vertical samples
        a = np.asarray(img.resize((cols, rows * 2), Image.LANCZOS), dtype=np.float32) / 255.0
        d = 1.0 - a
        glyphs = []
        for r in range(rows):
            s = ""
            for c in range(cols):
                bits = (2 if d[2 * r, c] > BLOCK_THRESHOLD else 0)
                bits |= (1 if d[2 * r + 1, c] > BLOCK_THRESHOLD else 0)
                s += BLOCK_CHARS[bits]
            glyphs.append(s)
        metrics = {"cell": CELL, "line": 12.0}
    else:
        lum = np.asarray(img.resize((cols, rows), Image.LANCZOS), dtype=np.float32) / 255.0
        d = np.clip((1.0 - lum - 0.10) / 0.40, 0.0, 1.0) ** 0.75
        levels = len(RAMP) - 1
        glyphs = [
            "".join(RAMP[int(round(d[r, c] * levels))] if d[r, c] > 0.03 else " " for c in range(cols))
            for r in range(rows)
        ]
        metrics = {"cell": CELL, "line": LINE}

    out = {}
    for theme in ("dark", "light"):
        fill = PALETTE[theme]["ink"]
        out[theme] = (glyphs, [[fill] * cols for _ in range(rows)])
    metrics["block"] = glyph == "block"
    out["metrics"] = metrics
    return out


def prepare_art(path: Path, cols: int, rows: int, contrast: float, remove_bg: bool,
                crop: list[int] | None = None) -> dict:
    """Return glyph grids + per-cell colours for both themes."""
    img = Image.open(path).convert("RGB")
    mask = background_mask(img) if remove_bg else None
    if crop:
        box = tuple(int(v) for v in crop)
        img = img.crop(box)
        if mask:
            mask = mask.crop(box)

    gray = img.convert("L").filter(ImageFilter.MedianFilter(5)).filter(ImageFilter.GaussianBlur(1.0))
    g = np.asarray(gray, dtype=np.float32) / 255.0
    base = np.asarray(gray.filter(ImageFilter.GaussianBlur(20)), dtype=np.float32) / 255.0
    local = np.clip(0.5 + (g - base) * contrast + (base - 0.5) * 0.5, 0.0, 1.0)
    enh = ImageOps.autocontrast(Image.fromarray((local * 255).astype(np.uint8)), cutoff=1)

    lum = np.asarray(enh.resize((cols, rows), Image.LANCZOS), dtype=np.float32) / 255.0
    rgb = np.asarray(img.resize((cols, rows), Image.LANCZOS), dtype=np.uint8)
    m = np.asarray(mask.resize((cols, rows), Image.LANCZOS)) if mask else None

    levels = len(RAMP) - 1
    dark_glyphs, light_glyphs, dark_colors, light_colors = [], [], [], []
    for r in range(rows):
        gd, gl, cd, cl = [], [], [], []
        for c in range(cols):
            if m is not None and m[r, c] < 140:
                gd.append(" ")
                gl.append(" ")
                cd.append("")
                cl.append("")
                continue
            gd.append(RAMP[int(round(lum[r, c] * levels))])
            gl.append(RAMP[int(round((1.0 - lum[r, c]) * levels))])
            colour = tuple(int(v) for v in rgb[r, c])
            cd.append(_tune(colour, "dark"))
            cl.append(_tune(colour, "light"))
        dark_glyphs.append(gd)
        light_glyphs.append(gl)
        dark_colors.append(cd)
        light_colors.append(cl)
    return {
        "dark": (dark_glyphs, dark_colors),
        "light": (light_glyphs, light_colors),
        "metrics": {"cell": CELL, "line": LINE, "block": False},
    }


# ------------------------------------------------------------------------ panel
def _cell(label: str, value: str, width: int, indent: int = 2) -> str:
    prefix = f"{' ' * indent}{label}: "
    dots = max(2, width - disp_w(prefix) - 1 - disp_w(value))
    return prefix + "." * dots + " " + value


def render_panel(cfg: dict) -> list[str]:
    handle = str(cfg.get("handle") or cfg["username"]).lower()
    host = str(cfg.get("host", "github"))
    header_prefix = f"{handle}@{host} "

    entries: list[tuple] = []
    for i, section in enumerate(cfg.get("sections", [])):
        if i:
            entries.append(("sep",))
        title = section.get("title")
        if title:
            entries.append(("section", str(title)))
        for label, value in section.get("items", []) or []:
            entries.append(("item", str(label), str(value)))

    need = disp_w(header_prefix) + 10
    for e in entries:
        if e[0] == "item":
            need = max(need, disp_w(f"  {e[1]}: ") + 1 + 2 + disp_w(e[2]))
        elif e[0] == "section":
            need = max(need, disp_w(f"  \u25c6 {e[1]} ") + 8)
    width = need

    lines: list[str] = [header_prefix + "-" * max(1, width - disp_w(header_prefix))]
    for e in entries:
        if e[0] == "sep":
            lines.append("  .")
        elif e[0] == "section":
            tag = f"  \u25c6 {e[1]} "
            lines.append(tag + "-" * max(1, width - disp_w(tag)))
        elif e[0] == "item":
            lines.append(_cell(e[1], e[2], width))
    return lines


# -------------------------------------------------------------------------- svg
ITEM_RE = re.compile(r"^(?P<indent>\s*)(?P<label>[^:]+): (?P<dots>\.+) (?P<value>.*)$")


def _esc(ch: str) -> str:
    return html.escape(ch, quote=False)


def _panel_cells(panel: list[str], theme: str, handle: str, host: str):
    """Turn panel lines into coloured cells: (column, char, fill, bold)."""
    pal = PALETTE[theme]
    header_prefix = f"{handle}@{host} "
    diamond_idx = 0
    rows = []
    for line in panel:
        cells = []
        col = 0

        def put(text: str, fill: str, bold: bool = False) -> None:
            nonlocal col
            for ch in text:
                if ch != " ":
                    cells.append((col, ch, fill, bold))
                col += disp_w(ch)

        if line.startswith(header_prefix):
            put(handle, pal["user"], True)
            put("@", pal["at"])
            put(host, pal["host"], True)
            put(line[len(header_prefix) - 1:], pal["dash"])
        elif line.lstrip().startswith("\u25c6 "):
            solid = line.index("\u25c6")
            put(line[:solid], pal["dim"])
            put("\u25c6", pal["diamonds"][diamond_idx % len(pal["diamonds"])])
            diamond_idx += 1
            rest = line[solid + 1:]
            m = re.match(r"^( (.*?) )(-+)$", rest)
            if m:
                put(m.group(1), pal["title"], True)
                put(m.group(3), pal["dash"])
            else:
                put(rest, pal["title"], True)
        elif line.strip() == ".":
            put(line, pal["dim"])
        else:
            m = ITEM_RE.match(line)
            if m:
                put(m.group("indent") + m.group("label") + ":", pal["label"])
                put(" ", pal["fg"])
                put(m.group("dots"), pal["dim"])
                put(" " + m.group("value"), pal["fg"])
            else:
                put(line, pal["fg"])
        rows.append(cells)
    return rows


def build_svg(art: dict, panel: list[str], theme: str, handle: str, host: str,
              align: str) -> str:
    glyphs, colors = art[theme]
    art_rows, art_cols = len(glyphs), len(glyphs[0])
    metrics = art.get("metrics") or {"cell": CELL, "line": LINE}
    acell, aline = float(metrics["cell"]), float(metrics["line"])

    panel_rows = _panel_cells(panel, theme, handle, host)
    panel_cols = max((disp_w(line) for line in panel), default=0)
    gap = 2 * CELL
    art_w = art_cols * acell
    art_h = art_rows * aline
    panel_h = len(panel_rows) * LINE
    content_h = max(art_h, panel_h)
    art_y0 = (content_h - art_h) / 2 if align == "center" else 0.0
    panel_y0 = (content_h - panel_h) / 2 if align == "center" else 0.0

    width = int(PAD * 2 + art_w + gap + panel_cols * CELL + 4)
    height = int(PAD * 2 + content_h + 4)
    art_x0 = PAD
    panel_x0 = PAD + art_w + gap

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(handle)}@'
        f'{html.escape(host)} terminal profile card">',
        f'<title>{html.escape(handle)}@{html.escape(host)}</title>',
        f'<g font-family="ui-monospace, SFMono-Regular, \'SF Mono\', Menlo, Consolas, '
        f'\'DejaVu Sans Mono\', \'Liberation Mono\', monospace" font-size="{FONT_SIZE}" '
        f'xml:space="preserve">',
    ]

    def emit(cells, x0: float, y: float, cell: float, stroke: float = 0.0) -> None:
        run = []

        def flush() -> None:
            if not run:
                return
            fill, bold = run[0][2], run[0][3]
            xs = " ".join(f"{x0 + c * cell:.1f}" for c, *_ in run)
            text = "".join(_esc(ch) for _, ch, _, _ in run)
            weight = ' font-weight="600"' if bold else ""
            pen = f' stroke="{fill}" stroke-width="{stroke}" stroke-linejoin="round"' if stroke else ""
            parts.append(f'<text x="{xs}" y="{y:.1f}" fill="{fill}"{weight}{pen}>{text}</text>')
            run.clear()

        for item in cells:
            if run and (item[0] != run[-1][0] + 1 or item[2] != run[0][2] or item[3] != run[0][3]):
                flush()
            run.append(item)
        flush()

    for r in range(art_rows):
        y = PAD + art_y0 + r * aline + aline * 0.78
        row = [(c, glyphs[r][c], colors[r][c], False) for c in range(art_cols) if glyphs[r][c] != " "]
        if row:
            emit(row, art_x0, y, acell, stroke=0.4 if metrics.get("block") else 0.0)

    for i, cells in enumerate(panel_rows):
        if cells:
            emit(sorted(cells, key=lambda t: t[0]), panel_x0, PAD + panel_y0 + i * LINE + LINE * 0.74, CELL)

    parts.append("</g>")
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def write_readme(alt: str) -> bool:
    path = ROOT / "README.md"
    fence = (
        "<picture>\n"
        '  <source media="(prefers-color-scheme: dark)" srcset="assets/profile-dark.svg">\n'
        '  <source media="(prefers-color-scheme: light)" srcset="assets/profile-light.svg">\n'
        f'  <img alt="{html.escape(alt)}" src="assets/profile-light.svg">\n'
        "</picture>"
    )
    new = (
        "<!-- This README is generated by generate.py. Edits between the markers are overwritten. -->\n\n"
        + START + "\n" + fence + "\n" + END + "\n"
    )
    if path.exists():
        old = path.read_text(encoding="utf-8")
        if START in old and END in old:
            new = old.split(START, 1)[0] + START + "\n" + fence + "\n" + END + old.split(END, 1)[1]
    if path.exists() and path.read_text(encoding="utf-8") == new:
        return False
    path.write_text(new, encoding="utf-8", newline="\n")
    return True


def write_preview(owner: str) -> None:
    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>README preview</title>
<style>
:root {{ color-scheme: dark; --page:#010409; --card:#0d1117; --head:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; }}
body.light {{ color-scheme: light; --page:#f6f8fa; --card:#ffffff; --head:#f6f8fa; --border:#d0d7de; --fg:#1f2328; --muted:#656d76; }}
body {{ margin:0; padding:24px; background:var(--page); font-family:-apple-system,"Segoe UI","Noto Sans",sans-serif; }}
.toolbar {{ max-width:920px; margin:0 auto 12px; display:flex; justify-content:flex-end; }}
.toolbar button {{ font:inherit; font-size:13px; padding:5px 12px; border-radius:6px; border:1px solid var(--border); background:var(--head); color:var(--fg); cursor:pointer; }}
.card {{ max-width:920px; margin:0 auto; border:1px solid var(--border); border-radius:8px; background:var(--card); overflow:hidden; }}
.card-head {{ background:var(--head); border-bottom:1px solid var(--border); padding:10px 16px; font-size:14px; color:var(--muted); }}
.card-head b {{ color:var(--fg); font-weight:500; }}
.card-body {{ padding:16px; overflow-x:auto; }}
.card-body img {{ display:block; }}
#light {{ display:none; }}
body.light #dark {{ display:none; }}
body.light #light {{ display:block; }}
</style>
</head>
<body>
<div class="toolbar"><button onclick="document.body.classList.toggle('light')">切换浅色 / 深色</button></div>
<div class="card">
  <div class="card-head"><b>{html.escape(owner)}</b> / README.md</div>
  <div class="card-body">
    <img id="dark" src="assets/profile-dark.svg" alt="dark preview">
    <img id="light" src="assets/profile-light.svg" alt="light preview">
  </div>
</div>
</body>
</html>
"""
    (ROOT / "preview.html").write_text(page, encoding="utf-8", newline="\n")


# ------------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", help="also write preview.html")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / "config.yml").read_text(encoding="utf-8"))
    username = str(cfg["username"])
    handle = str(cfg.get("handle") or username).lower()
    host = str(cfg.get("host", "github"))

    ascii_cfg = cfg.get("ascii") or {}
    ascii_args = dict(
        cols=int(ascii_cfg.get("cols", 44)),
        rows=int(ascii_cfg.get("rows", 28)),
        crop=ascii_cfg.get("crop"),
    )
    if str(ascii_cfg.get("mode", "photo")) == "lineart":
        art = prepare_lineart(
            ROOT / cfg.get("avatar", "assets/avatar.png"),
            glyph=str(ascii_cfg.get("glyph", "block")),
            **ascii_args,
        )
    else:
        art = prepare_art(
            ROOT / cfg.get("avatar", "assets/avatar.png"),
            contrast=float(ascii_cfg.get("contrast", 2.0)),
            remove_bg=bool(ascii_cfg.get("remove_background", True)),
            **ascii_args,
        )
    panel = render_panel(cfg)
    align = str(cfg.get("panel_align", "center"))

    out_dir = ROOT / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    for theme in ("dark", "light"):
        svg = build_svg(art, panel, theme, handle, host, align)
        (out_dir / f"profile-{theme}.svg").write_text(svg, encoding="utf-8", newline="\n")
        print(f"assets/profile-{theme}.svg ({len(svg) // 1024} KB)")

    changed = write_readme(f"{handle}@{host} profile card")
    print("README.md", "updated" if changed else "unchanged")
    if args.preview:
        write_preview(username)
        print("preview.html written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
