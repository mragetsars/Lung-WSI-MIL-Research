"""Render paired patient intervals from the public supplementary table."""

import csv
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / "docs/research/robustness"
ROWS = [
    ("All 12 settings", "all", "x", "a"),
    ("Excluding JPEG", "without_jpeg", "x", "a"),
    ("Fold averaging", "all", "fold_mean", "a"),
    ("Training settings", "all", "optimizer", "fold_mean"),
    ("Adding perturbed views", "all", "multiview", "optimizer"),
    ("Adding consistency", "all", "x", "multiview"),
]


def render(path=REPORT / "contrasts.csv"):
    with path.open(encoding="utf-8") as f:
        rows = {
            (r["scope"], r["left"], r["right"]): r
            for r in csv.DictReader(f)
            if r["metric"] == "drop_reduction"
        }

    def x(v):
        return 325 + 12000 * v

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="416" viewBox="0 0 1040 416" role="img" aria-labelledby="title desc">',
        '<title id="title">Reduction in AUROC loss under perturbation</title>',
        '<desc id="desc">The first two rows compare X with A. The last four rows show successive changes. Patient bootstrap intervals cross zero for training settings and consistency.</desc>',
        "<style>text{font-family:Arial,sans-serif;font-size:17px;fill:#24292f}.bar{stroke:#17659f;fill:#17659f}.rule{stroke:#8b949e}.head{font-weight:bold}@media(prefers-color-scheme:dark){text{fill:#e6edf3}.bar{stroke:#79c0ff;fill:#79c0ff}}</style>",
    ]

    def label(a, b, s, attrs=""):
        parts.append(f'<text x="{a}" y="{b}" {attrs}>{s}</text>')

    def line(a, b, c, d, attrs='class="rule"'):
        parts.append(f'<line x1="{a}" y1="{b}" x2="{c}" y2="{d}" {attrs}/>')

    label(10, 26, "X versus A", 'class="head"')
    label(325, 26, "Reduction in AUROC loss →", 'class="head"')
    label(759, 26, "Estimate  [95% CI]", 'class="head"')
    line(10, 132, 1020, 132)
    label(10, 164, "Successive changes", 'class="head"')
    for tick in range(4):
        pos = x(tick / 100)
        line(
            pos,
            38,
            pos,
            361,
            'class="rule" stroke-width="1.8"'
            if tick == 0
            else 'class="rule" stroke-dasharray="3 5" opacity=".55"',
        )
        label(pos, 388, f"{tick / 100:.2f}", 'text-anchor="middle"')
    for (name, *key), y in zip(ROWS, [64, 106, 200, 244, 288, 332], strict=True):
        row = rows[tuple(key)]
        est, lo, hi = (float(row[k]) for k in ("estimate", "lo", "hi"))
        label(10, y + 6, name)
        label(759, y + 6, f"{est:+.4f}  [{lo:+.4f}, {hi:+.4f}]".replace("-", "−"))
        parts.append('<g class="bar" stroke-width="2.5">')
        line(x(lo), y, x(hi), y, "")
        for z in (lo, hi):
            line(x(z), y - 6, x(z), y + 6, "")
        parts.append(f'<circle cx="{x(est)}" cy="{y}" r="5"/></g>')
    return "\n".join(parts + ["</svg>", ""])


if __name__ == "__main__":
    (REPORT / "effects.svg").write_bytes(render().encode())
