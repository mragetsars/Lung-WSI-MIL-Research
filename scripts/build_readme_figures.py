"""Plot the final test and paired results from the published tables."""

import csv
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "docs" / "results"


def render(source):
    """Return a transparent, scalable dot plot with a fixed scale across branches."""
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    models = sorted({row["model"] for row in rows})
    seeds = sorted({int(row["seed"]) for row in rows})
    values = {(int(r["seed"]), r["model"]): float(r["auc"]) for r in rows}
    if len(values) != len(rows) or len(values) != len(models) * len(seeds):
        raise ValueError("Expected one observation for every model and split.")
    low = min(94, int(min(values.values()) * 100) - 1)
    left, right = 106, 640
    bottom = 77 + 43 * len(seeds)

    def x(value):
        return left + (right - left) * (100 * value - low) / (100 - low)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 {bottom + 47}" role="img" aria-labelledby="title desc">',
        '<title id="title">Clean test AUROC by split</title>',
        '<desc id="desc">Higher values are better. Numbers on the right give the AUROC for each marker.</desc>',
        "<style>",
        "text {font: 17px sans-serif; fill: #222; font-variant-numeric: tabular-nums}",
        ".header {font-weight: bold}",
        "line {stroke: #888; stroke-opacity: 0.45}",
        "circle {fill: #1f77b4}",
        "path {fill: #555}",
        "@media (prefers-color-scheme: dark) {text {fill: #eee} circle {fill: #75b9e6} path {fill: #ccc}}",
        "</style>",
    ]

    def label(cx, cy, value, style=""):
        out.append(
            f'<text x="{cx:.1f}" y="{cy}" text-anchor="middle" class="{style}">{value}</text>'
        )

    def mark(cx, cy, model):
        if model == "a":
            out.append(f'<path d="M{cx:.2f} {cy - 7}l7 7-7 7-7-7Z"/>')
        else:
            out.append(f'<circle cx="{cx:.2f}" cy="{cy}" r="6"/>')

    label(46, 35, "Seed", "header")
    label((left + right) / 2, 35, "Clean test AUROC", "header")
    for tick in range(low, 101):
        cx = x(tick / 100)
        out.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="56" y2="{bottom}"/>')
        label(cx, bottom + 29, f"{tick / 100:.2f}")
    for i, model in enumerate(models):
        col = 725 + i * 100
        mark(col - 25, 29, model)
        label(col, 35, model.upper(), "header")
        for j, seed in enumerate(seeds):
            cy = 88 + 43 * j
            value = values[seed, model]
            if i == 0:
                label(46, cy + 6, seed)
                out.append(f'<line x1="{left}" x2="{right}" y1="{cy}" y2="{cy}"/>')
            mark(x(value), cy + 7 * (2 * i + 1 - len(models)), model)
            label(col, cy + 6, f"{value:.4f}")
    out.append("</svg>")
    return "\n".join(out) + "\n"


def render_comparison(source):
    """Compare the two published methods at each prespecified operating point."""
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    model = "x"
    title = "Mean test AUROC by image perturbation"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 350" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>',
        f'<desc id="desc">Mean across five splits. The dashed line shows A and the solid line shows {model.upper()}.</desc>',
        "<style>",
        "text {font: 17px sans-serif; fill: #222; text-anchor: middle}",
        "line {stroke: #888; stroke-opacity: 0.45}",
        "polyline {stroke-width: 2.75; fill: none; stroke-linejoin: round}",
        ".ref {stroke: #555; stroke-dasharray: 8 4}",
        ".model {stroke: #1f77b4}",
        "@media (prefers-color-scheme: dark) {text {fill: #eee} .ref {stroke: #ccc} .model {stroke: #75b9e6}}",
        "</style>",
        f'<text x="440" y="24" style="font-weight:bold">{title}</text>',
    ]

    def label(x, y, txt):
        out.append(f'<text x="{x:.2f}" y="{y:.2f}">{txt}</text>')

    def line(key, points):
        series = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        style = "ref" if key == "a" else "model"
        out.append(f'<polyline class="{style}" points="{series}"/>')

    for key, x in [("a", 355), (model, 452)]:
        line(key, [(x, 51), (x + 40, 51)])
        label(x + 59, 57, key.upper())
    for tick in range(80, 101, 5):
        y = 282 - 9 * (tick - 80)
        label(34, y + 6, f"{tick / 100:.2f}")
        out.append(f'<line x1="75" x2="850" y1="{y}" y2="{y}"/>')
    for idx, (family, caption) in enumerate(
        [("stain", "H&amp;E gain"), ("defocus", "Defocus"), ("jpeg", "JPEG"), ("noise", "Noise")]
    ):
        left = 83 + idx * 201
        label(left + 78, 84, caption)
        for level in (1, 2, 3):
            label(left + 78 * (level - 1), 308, str(level))
        for key in ("a", model):
            points = []
            for level in (1, 2, 3):
                scores = [
                    float(r["auc"])
                    for r in rows
                    if r["condition"] == f"{family}-{level}" and r["model"] == key
                ]
                if len(scores) != 5:
                    raise ValueError("Expected five AUROC values per condition and model.")
                points.append((left + 78 * (level - 1), 282 - 900 * (mean(scores) - 0.80)))
            line(key, points)
    label(460, 340, "Severity level within each family")
    out.append("</svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    (RESULTS / "test.svg").write_text(render(RESULTS / "test.csv"), encoding="utf-8", newline="\n")
    (RESULTS / "comparison.svg").write_text(
        render_comparison(RESULTS / "stress.csv"), encoding="utf-8", newline="\n"
    )
