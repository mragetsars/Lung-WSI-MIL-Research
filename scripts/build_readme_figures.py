#!/usr/bin/env python3
"""Build the README's portable, transparent Geist SVGs from recorded evidence."""

import argparse
import base64
import re
import subprocess
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
HISTORICAL_SLIDE = "eea648b2bbf2a9cf5d1a270facd6f9db8252c0e9:assets/attention_visualization.png"
THEME = """<style>
  .ink { fill:#171717 } .muted { fill:#525252 } .accent { fill:#0058b8 }
  .line { fill:none;stroke:#a3a3a3 } .rule { stroke:#d4d4d4 }
  .card { fill:none;stroke:#d4d4d4 }
  .key { fill:#e4f0ff } .active { fill:#b45400 }
  @media (prefers-color-scheme:dark) {
    .ink { fill:#ededed } .muted { fill:#a3a3a3 } .accent { fill:#62aaff }
    .line { stroke:#737373 } .rule { stroke:#404040 } .card { stroke:#404040 }
    .key { fill:#142a47 } .active { fill:#f5b44c }
  }
</style>"""


class SVG:
    def __init__(self, fonts, width, height, title, description):
        self.fonts = fonts
        self.size = f'width="{width}" height="{height}" viewBox="0 0 {width} {height}"'
        self.title = title
        self.description = description
        self.glyphs = {}
        self.elements = []

    def add(self, *elements):
        self.elements.extend(elements)

    def text(self, x, y, value, size, role="ink", *, font="regular", anchor="start"):
        glyphs, cmap, units = self.fonts[font]
        scale = size / units
        advance = 0
        uses = []
        for character in value:
            name = cmap[ord(character)]
            glyph_id = f"{font}-{ord(character):x}"
            if glyph_id not in self.glyphs:
                pen = SVGPathPen(glyphs)
                glyphs[name].draw(pen)
                self.glyphs[glyph_id] = pen.getCommands()
            if self.glyphs[glyph_id]:
                uses.append(f'<use href="#{glyph_id}" x="{advance}"/>')
            advance += glyphs[name].width
        offset = {"start": 0, "middle": advance / 2, "end": advance}[anchor]
        paint = f'fill="{role}"' if role.startswith("#") else f'class="{role}"'
        transform = f"translate({x - offset * scale:.3f} {y}) scale({scale:.5f} {-scale:.5f})"
        self.add(f'<g {paint} aria-label={quoteattr(value)} transform="{transform}">')
        self.add(*uses, "</g>")

    def save(self, name):
        defs = [f'<path id="{key}" d="{value}"/>' for key, value in self.glyphs.items() if value]
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" {self.size} role="img" '
            'aria-labelledby="figure-title figure-description">',
            f'<title id="figure-title">{escape(self.title)}</title>',
            f'<desc id="figure-description">{escape(self.description)}</desc>',
            THEME,
            "<defs>",
            *defs,
            "</defs>",
            *self.elements,
            "</svg>",
        ]
        (ASSETS / f"{name}.svg").write_text("\n".join(parts) + "\n", encoding="utf-8")


def load_fonts(root):
    fonts = {}
    for key, path in {
        "regular": "Geist/ttf/Geist-Regular.ttf",
        "medium": "Geist/ttf/Geist-Medium.ttf",
        "semibold": "Geist/ttf/Geist-SemiBold.ttf",
        "mono": "GeistMono/ttf/GeistMono-Medium.ttf",
    }.items():
        font = TTFont(root / "fonts" / path)
        fonts[key] = font.getGlyphSet(), font.getBestCmap(), font["head"].unitsPerEm
    return fonts


def project_status(fonts):
    svg = SVG(fonts, 410, 36, "Project stack and status", "Python, PyTorch. Research in progress.")
    for x, width, text in (
        (2, 88, "Python"),
        (98, 102, "PyTorch"),
        (208, 198, "Research in progress"),
    ):
        svg.add(f'<rect class="card" x="{x}" y="2" width="{width}" height="32" rx="8"/>')
        if x == 208:
            svg.add('<circle class="active" cx="224" cy="18" r="3.5"/>')
        svg.text(x + (29 if x == 208 else 14), 23, text, 15, font="medium")
    svg.save("project-status")


def pipeline(fonts):
    phases = (
        (
            "Prepare slides",
            (
                ("Cohort audit", "Patient-grouped splits"),
                ("WSI preprocessing", "Read and standardize slides"),
                ("Tissue detection", "Build a binary tissue mask"),
                ("Patch extraction", "512 × 512 at effective 5×"),
            ),
        ),
        (
            "Extract features",
            (
                ("Patch quality control", "Keep patches >20% tissue"),
                ("Multi-view transforms", "Original · Aug1 · Aug2"),
                ("HDF5 storage", "Aligned views and metadata"),
                ("Frozen KimiaNet", "1,024 features per patch"),
            ),
        ),
        (
            "Train and evaluate",
            (
                ("AMIL training", "Attention-based slide bags"),
                ("Checkpoint selection", "Validation AUROC and loss"),
                ("Held-out evaluation", "5 seeds × 5 folds"),
                ("Research outputs", "Predictions, metrics, attention"),
            ),
        ),
    )
    svg = SVG(
        fonts,
        1056,
        520,
        "Whole-slide workflow",
        " ".join(
            f"{phase}: " + ", ".join(name for name, _ in stages) + "." for phase, stages in phases
        ),
    )
    svg.text(18, 44, "Whole-slide workflow", 36, font="semibold")
    svg.text(18, 71, "TCGA-LUSC · Three-view AMIL reference", 19, "muted")
    for row, (phase, stages) in enumerate(phases):
        y = 116 + row * 140
        svg.text(18, y, phase, 20, font="semibold")
        svg.add(f'<path class="rule" d="M18 {y + 11}H1038"/>')
        for col, (title, detail) in enumerate(stages):
            x = 18 + col * 258
            svg.add(
                f'<rect class="card" x="{x}" y="{y + 23}" width="246" height="83" rx="10"/>',
                f'<rect class="key" x="{x + 12}" y="{y + 34}" width="29" height="21" rx="5"/>',
            )
            svg.text(
                x + 26.5,
                y + 49,
                f"{row * 4 + col + 1:02}",
                13,
                "accent",
                font="mono",
                anchor="middle",
            )
            svg.text(x + 48, y + 50, title, 17, font="semibold")
            svg.text(x + 12, y + 81, detail, 15.5, "muted")
        # Short connectors stay inside the gutters between cards.
        for x in (265, 523, 781):
            svg.add(f'<path class="line" d="m{x + 3} {y + 61} 4 4 -4 4"/>')
    svg.save("pipeline-overview")


BLUE_SCALE = [(224, 241, 255), (151, 201, 255), (79, 157, 236), (19, 94, 177), (7, 42, 93)]


def heat_color(auc):
    scaled = (auc - 0.90) * 40
    lo = min(3, int(scaled))
    mix = scaled - lo
    rgb = [
        round(a * (1 - mix) + b * mix)
        for a, b in zip(BLUE_SCALE[lo], BLUE_SCALE[lo + 1], strict=True)
    ]
    return "#" + "".join(f"{channel:02x}" for channel in rgb)


def relative_luminance(color):
    channels = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return sum(c * w for c, w in zip(linear, (0.2126, 0.7152, 0.0722), strict=True))


def contrast_text(color):
    lightness = relative_luminance(color) + 0.05
    return "#ffffff" if 1.05 / lightness > lightness / 0.05 else "#000000"


def heldout_heatmap(fonts):
    source = ROOT / "docs/results/all-fold-tests-2026-11-04.md"
    table = source.read_text(encoding="utf-8").split("## Confidence intervals")[0]
    rows = defaultdict(dict)
    for seed, fold, primary, auc in re.findall(
        r"^\| (\d+) \| (\d+) \| (Yes|—) \| \d+ \| [\d.]+ \| ([\d.]+) \|", table, re.M
    ):
        rows[int(seed)][int(fold)] = (float(auc), primary == "Yes")
    if sorted(rows) != [2, 3, 5, 7, 11] or any(
        sorted(folds) != [1, 2, 3, 4, 5] or sum(primary for _, primary in folds.values()) != 1
        for folds in rows.values()
    ):
        raise ValueError("The source report must give five folds and one primary model per seed.")
    svg = SVG(
        fonts,
        1000,
        503,
        "Held-out AUROC",
        "Slide-level AUROC across five seeds and five folds. Asterisks mark validation-selected primary checkpoints. Exact values are listed in the README table.",
    )
    svg.text(21, 46, "Held-out AUROC", 38, font="semibold")
    svg.text(21, 75, "25 frozen checkpoints · Slide-level evaluation", 19, "muted")
    for fold in range(1, 6):
        svg.text(174 + (fold - 1) * 172, 122, f"Fold {fold}", 18, font="medium", anchor="middle")
    for row, (seed, folds) in enumerate(sorted(rows.items())):
        y = 137 + row * 57
        svg.text(21, y + 32, f"Seed {seed}", 17, "muted", font="medium")
        for fold, (value, primary) in sorted(folds.items()):
            x = 91 + (fold - 1) * 172
            color = heat_color(value)
            foreground = contrast_text(color)
            svg.add(f'<rect x="{x}" y="{y}" width="166" height="50" rx="7" fill="{color}"/>')
            if primary:
                svg.add(
                    f'<rect x="{x + 3}" y="{y + 3}" width="160" height="44" rx="5" fill="none" stroke="{foreground}" stroke-opacity=".72"/>'
                )
            svg.text(
                x + 83,
                y + 32,
                f"{value:.4f}" + (" *" if primary else ""),
                22,
                foreground,
                font="mono",
                anchor="middle",
            )
    gradient = "".join(
        f'<stop offset="{i / 4}" stop-color="{heat_color(0.90 + 0.025 * i)}"/>' for i in range(5)
    )
    svg.add(f'<defs><linearGradient id="auc-scale">{gradient}</linearGradient></defs>')
    svg.add('<path class="rule" d="M21 438H945"/>')
    svg.text(21, 472, "* Validation-selected primary checkpoint", 17, "muted")
    svg.text(557, 472, "0.90", 15, "muted", font="mono")
    svg.add('<rect x="607" y="459" width="275" height="12" rx="6" fill="url(#auc-scale)"/>')
    svg.text(895, 472, "1.00", 15, "muted", font="mono")
    svg.save("heldout-auroc")


def attention(fonts):
    original = subprocess.check_output(["git", "show", HISTORICAL_SLIDE], cwd=ROOT)
    svg = SVG(
        fonts,
        1184,
        515,
        "Patch-level attention",
        "Archived TCGA-85-6798-01A-01-BS1 example. The three panels show the original slide thumbnail, attention on observed patches, and the patch-aligned overlay. Axes use level-0 pixels and the color scale shows within-slide attention percentile.",
    )
    svg.text(20, 48, "Patch-level attention", 38, font="semibold")
    svg.text(20, 82, "TCGA-85-6798-01A-01-BS1", 17, "muted", font="mono")
    svg.text(1164, 82, "Seed 2 · Fold 3 · Original", 17, "muted", anchor="end")
    svg.add('<path class="rule" d="M20 99H1164"/>')
    panels = (
        ("Source thumbnail", (170, 148, 615, 465)),
        ("Observed-patch attention", (802, 148, 1241, 465)),
        ("Patch-aligned overlay", (1558, 148, 1999, 465)),
    )
    with Image.open(BytesIO(original)) as screenshot:
        for i, (title, box) in enumerate(panels):
            x, y, width, height = 57 + 383 * i, 146, 336, 241
            svg.text(x, 130, title, 22, font="semibold")
            # Crop the original plot area losslessly to keep the archived evidence intact.
            payload = BytesIO()
            screenshot.crop(box).save(payload, format="PNG", optimize=True)
            data = base64.b64encode(payload.getvalue()).decode("ascii")
            svg.add(
                f'<image x="{x}" y="{y}" width="{width}" height="{height}" preserveAspectRatio="none" href="data:image/png;base64,{data}"/>'
            )
            svg.add(f'<rect class="line" x="{x}" y="{y}" width="{width}" height="{height}"/>')
            for tick in range(5):
                px = x + width * 0.21 * tick
                svg.add(f'<path class="line" d="M{px:.1f} {y + height}v5"/>')
                svg.text(
                    px,
                    413,
                    f"{20 * tick}k" if tick else "0",
                    15,
                    "muted",
                    font="mono",
                    anchor="middle",
                )
            for tick in range(4):
                py = y + height * 0.276 * tick
                svg.add(f'<path class="line" d="M{x - 5} {py:.1f}h5"/>')
                svg.text(
                    x - 9,
                    round(py + 5),
                    f"{20 * tick}k" if tick else "0",
                    15,
                    "muted",
                    font="mono",
                    anchor="end",
                )
    svg.add('<path class="rule" d="M20 440H1164"/>')
    # Viridis is the source map's percentile palette and remains unchanged.
    svg.add("""<defs><linearGradient id="attention-scale">
  <stop stop-color="#440154"/><stop offset=".25" stop-color="#3b528b"/>
  <stop offset=".50" stop-color="#21918c"/><stop offset=".75" stop-color="#5ec962"/>
  <stop offset="1" stop-color="#fde725"/>
</linearGradient></defs>""")
    svg.text(20, 475, "Axes in level-0 pixels", 17, "muted")
    svg.text(584, 475, "Within-slide attention percentile", 17, "muted")
    svg.add('<rect x="856" y="463" width="308" height="12" rx="6" fill="url(#attention-scale)"/>')
    for tick in range(5):
        svg.text(856 + 77 * tick, 499, str(25 * tick), 15, "muted", font="mono", anchor="middle")
    svg.save("patch-attention")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--geist-source", type=Path, required=True, help="Checkout of vercel/geist-font v1.8.2"
    )
    fonts = load_fonts(parser.parse_args().geist_source)
    project_status(fonts)
    pipeline(fonts)
    heldout_heatmap(fonts)
    attention(fonts)


if __name__ == "__main__":
    main()
