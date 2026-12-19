"""Publication-exportable ROC/PR and confusion plots without a GUI backend."""

import os
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from lung_wsi_mil.evaluation.metrics import prediction_curves

INK = "#171717"
MUTED = "#525252"
BORDER = "#a3a3a3"
GRID = "#d4d4d4"
CHART_COLORS = ("#0070f3", "#087f73", "#784cc0", "#ad3d76", "#ad590d")
DARK_COLORS = {
    INK: "#ededed",
    MUTED: "#a3a3a3",
    BORDER: "#737373",
    GRID: "#404040",
    **dict(zip(CHART_COLORS, ("#62aaff", "#56c8b5", "#b59af4", "#ee8fbe", "#f5b44c"), strict=True)),
}


def style_axis(axis, *, grid=None):
    """Set high-contrast labels and fine dividers without covering the plot data."""
    axis.title.set(color=INK, weight="semibold")
    axis.xaxis.label.set_color(MUTED)
    axis.yaxis.label.set_color(MUTED)
    axis.tick_params(color=BORDER, labelcolor=MUTED, length=3)
    for name, spine in axis.spines.items():
        spine.set(visible=name in {"bottom", "left"}, color=BORDER, linewidth=0.7)
    if grid:
        axis.set_axisbelow(True)
        axis.grid(axis=grid, color=GRID, linewidth=0.6)
    legend = axis.get_legend()
    if legend:
        legend.set_frame_on(False)
        legend.get_title().set_color(MUTED)
        for label in legend.get_texts():
            label.set_color(INK)


def _add_svg_color_scheme(path):
    svg = path.read_text(encoding="utf-8")
    # Matplotlib emits inline fill and stroke declarations. Target only the
    # theme colors, leaving the scientific image and palette values intact.
    rules = "\n".join(
        f'[style*="{channel}: {light}"]{{{channel}:{dark}!important}}'
        for light, dark in DARK_COLORS.items()
        for channel in ("fill", "stroke")
    )
    style = f"<style>@media (prefers-color-scheme: dark) {{\n{rules}\n}}</style>"
    end = svg.index(">", svg.index("<svg ")) + 1
    path.write_text(f"{svg[:end]}\n{style}{svg[end:]}", encoding="utf-8")


def save_figure(figure, stem, *, formats=("png", "svg")):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(figure)
    for extension in formats:
        path = stem.with_suffix("." + extension)
        temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
        try:
            figure.savefig(
                temporary, format=extension, dpi=220, bbox_inches="tight", transparent=True
            )
            if extension == "svg":
                _add_svg_color_scheme(temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    figure.clear()


def plot_seed_metrics(records, metrics, stem, *, title):
    labels = [row["y_true"] for row in records]
    probabilities = [row["probability_tumor"] for row in records]
    curves = prediction_curves(labels, probabilities)
    figure = Figure(figsize=(12, 3.7), layout="constrained")
    roc_axis, pr_axis, matrix_axis = figure.subplots(1, 3)
    if curves["roc"] is not None:
        roc_axis.plot(
            curves["roc"]["false_positive_rate"],
            curves["roc"]["true_positive_rate"],
            color=CHART_COLORS[0],
            linewidth=2,
            label=f"AUROC {metrics['auroc']:.3f}",
        )
        pr_axis.step(
            curves["precision_recall"]["recall"],
            curves["precision_recall"]["precision"],
            where="post",
            color=CHART_COLORS[1],
            linewidth=2,
            label=f"AP {metrics['average_precision']:.3f}",
        )
        roc_axis.legend(loc="lower right")
        pr_axis.legend(loc="lower left")
    roc_axis.plot([0, 1], [0, 1], "--", color=BORDER, linewidth=1)
    pr_axis.axhline(metrics["positive_prevalence"], linestyle="--", color=BORDER, linewidth=1)
    for axis in (roc_axis, pr_axis):
        axis.set(xlim=(0, 1), ylim=(0, 1.02))
    roc_axis.set(xlabel="False-positive rate", ylabel="Sensitivity", title="ROC · Original only")
    pr_axis.set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
    counts = metrics["confusion_matrix"]
    matrix = np.asarray([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]])
    matrix_axis.pcolormesh([-0.5, 0.5, 1.5], [-0.5, 0.5, 1.5], matrix, cmap="Blues", vmin=0)
    for row in range(2):
        for column in range(2):
            matrix_axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > matrix.max() * 0.72 else "black",
                fontfamily="monospace",
            )
    matrix_axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Normal", "Tumor"],
        yticklabels=["Normal", "Tumor"],
        xlabel="Predicted",
        ylabel="True",
        title=f"Confusion · threshold {metrics['threshold']:g}",
        ylim=(1.5, -0.5),
        aspect="equal",
    )
    style_axis(roc_axis, grid="both")
    style_axis(pr_axis, grid="both")
    style_axis(matrix_axis)
    figure.suptitle(title, fontsize=13, color=INK, weight="semibold")
    save_figure(figure, stem)


def plot_repeated_roc(seed_results, stem, *, title):
    figure = Figure(figsize=(6.3, 5.2), layout="constrained")
    axis = figure.subplots()
    for index, (seed, records, metrics) in enumerate(seed_results):
        curves = prediction_curves(
            [row["y_true"] for row in records], [row["probability_tumor"] for row in records]
        )
        if curves["roc"] is not None:
            axis.plot(
                curves["roc"]["false_positive_rate"],
                curves["roc"]["true_positive_rate"],
                linewidth=1.8,
                color=CHART_COLORS[index % len(CHART_COLORS)],
                label=f"Seed {seed}: {metrics['auroc']:.3f}",
            )
    axis.plot([0, 1], [0, 1], "--", color=BORDER, linewidth=1)
    axis.set(
        xlabel="False-positive rate", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1.02), title=title
    )
    if axis.get_legend_handles_labels()[0]:
        axis.legend(loc="lower right", title="Separate held-out splits")
    style_axis(axis, grid="both")
    save_figure(figure, stem)


def plot_reliability_diagram(report, stem, *, title):
    """Plot tumor-probability and top-label calibration."""

    figure = Figure(
        figsize=(10, 4.5),
        layout="constrained",
    )

    axes = figure.subplots(1, 2)

    specifications = (
        (
            report["bins"],
            report["ece"],
            "Tumor probability calibration",
            "Mean predicted tumor probability",
            "Observed tumor frequency",
        ),
        (
            report["top_label_bins"],
            report["top_label_ece"],
            "Top-label calibration",
            "Mean predicted confidence",
            "Observed accuracy",
        ),
    )

    for axis, spec in zip(axes, specifications, strict=True):
        bins, ece, heading, xlabel, ylabel = spec

        observed = [row for row in bins if row["count"] > 0]

        largest_bin = max(row["count"] for row in observed)

        axis.plot(
            [0, 1],
            [0, 1],
            "--",
            color=BORDER,
            linewidth=1.2,
            label="Perfect calibration",
        )

        axis.scatter(
            [row["mean_score"] for row in observed],
            [row["observed_rate"] for row in observed],
            s=[25 + 100 * row["count"] / largest_bin for row in observed],
            color=CHART_COLORS[0],
            label=f"ECE = {ece:.4f}",
            zorder=3,
        )

        axis.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel=xlabel,
            ylabel=ylabel,
            title=heading,
            aspect="equal",
        )

        axis.legend(loc="upper left")
        style_axis(axis, grid="both")

    figure.suptitle(
        f"{title} | Brier = {report['brier_score']:.4f}",
        fontsize=12,
        color=INK,
        weight="semibold",
    )

    save_figure(figure, stem)


def plot_risk_coverage(report, stem, *, title):
    """Plot the exact right-endpoint AURC convention."""
    figure = Figure(
        figsize=(6.3, 5.2),
        layout="constrained",
    )
    axis = figure.subplots()

    points = report["points"]

    coverage = [0.0] + [row["coverage"] for row in points]

    risk = [points[0]["risk"]] + [row["risk"] for row in points]

    axis.step(
        coverage,
        risk,
        where="pre",
        linewidth=2,
        color=CHART_COLORS[0],
        label=f"AURC = {report['aurc']:.4f}",
    )

    axis.axhline(
        report["full_coverage_risk"],
        linestyle="--",
        color=BORDER,
        label="Full-coverage risk",
    )

    axis.set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="Coverage",
        ylabel="Classification error among accepted slides",
        title=title,
    )

    axis.legend(loc="best")
    style_axis(axis, grid="both")

    save_figure(figure, stem)


def plot_uncertainty_distribution(report, stem, *, title):
    """Use common bins per measure and normalize within each correctness group."""
    figure = Figure(figsize=(5.4 * len(report["groups"]), 4.2), layout="constrained")
    axes = np.atleast_1d(figure.subplots(1, len(report["groups"])))
    for axis, name in zip(axes, report["groups"], strict=True):
        upper = np.log(2) if name == "entropy" else 0.25
        edges = np.linspace(0, upper + 1e-8, 11)
        for ok, label, color in (
            (True, "Correct", CHART_COLORS[0]),
            (False, "Incorrect", CHART_COLORS[2]),
        ):
            values = [
                row["uncertainty"]
                for row in report["rows"]
                if row["measure"] == name and row["correct"] == ok
            ]
            if values:
                axis.hist(
                    values,
                    bins=edges,
                    weights=np.ones(len(values)) / len(values),
                    histtype="step",
                    linewidth=2,
                    color=color,
                    label=f"{label} (n={len(values)})",
                )
            else:
                axis.plot([], [], color=color, label=f"{label} (n=0)")
        axis.set(
            xlabel=name.capitalize(),
            ylabel="Fraction within correctness group",
            title=name.capitalize(),
            xlim=(0, upper + 1e-8),
        )
        axis.legend(loc="best")
        style_axis(axis, grid="both")
    figure.suptitle(title, fontsize=12, color=INK, weight="semibold")
    save_figure(figure, stem)


def plot_mc_sensitivity(report, stem, *, title):
    figure = Figure(figsize=(9, 3.8), layout="constrained")
    axes = figure.subplots(1, 2)
    rows = report["rows"]
    counts = [row["mc_samples"] for row in rows]
    for name, label, color in (
        ("mean_absolute_probability_difference_vs_full", "Probability MAE", CHART_COLORS[0]),
        ("mean_absolute_variance_difference_vs_full", "Variance MAE", CHART_COLORS[2]),
    ):
        axes[0].plot(counts, [row[name] for row in rows], marker="o", color=color, label=label)
    axes[0].set(
        xlabel="MC passes (nested prefixes)",
        ylabel="Mean absolute difference",
        title="Stability vs full T",
        xticks=counts,
    )
    axes[0].legend()
    axes[1].plot(
        counts,
        [row["mean_cumulative_pass_seconds"] for row in rows],
        marker="o",
        color=CHART_COLORS[1],
    )
    axes[1].set(
        xlabel="MC passes",
        ylabel="Mean cumulative seconds / WSI",
        title="Prefix runtime",
        xticks=counts,
    )
    for axis in axes:
        style_axis(axis, grid="both")
    figure.suptitle(title, fontsize=12, color=INK, weight="semibold")
    save_figure(figure, stem)


def plot_map_comparison(attention_dir, uncertainty_dir, preprocessing, record, stem, *, title):
    """Present the source, attention and uncertainty on the same spatial footprint."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from PIL import Image

    from lung_wsi_mil.experiments.artifacts import read_json

    attention_dir, uncertainty_dir, preprocessing = map(
        Path, (attention_dir, uncertainty_dir, preprocessing)
    )
    coverage_a = np.load(attention_dir / "coverage.npy", allow_pickle=False)
    coverage_u = np.load(uncertainty_dir / "coverage.npy", allow_pickle=False)
    if not np.array_equal(coverage_a, coverage_u):
        raise ValueError("Attention and uncertainty raster coverage mismatch.")
    qc = read_json(preprocessing / "result.json").get("files", {}).get("qc") or {}
    thumbnail = qc.get("thumbnail")
    figure = Figure(figsize=(11, 4), layout="constrained")
    axes = figure.subplots(1, 3)
    if thumbnail:
        with Image.open(preprocessing / thumbnail) as source:
            axes[0].imshow(np.array(source.convert("RGB")))
    else:
        axes[0].text(
            0.5,
            0.5,
            "Source thumbnail unavailable",
            ha="center",
            va="center",
            transform=axes[0].transAxes,
        )
    axes[0].set_title("Source WSI thumbnail")
    for axis, directory, overlay, heatmap, name in (
        (axes[1], attention_dir, "overlay.png", "heatmap.png", "Attention percentile"),
        (
            axes[2],
            uncertainty_dir,
            "uncertainty_overlay.png",
            "uncertainty_heatmap.png",
            "Patch MC variance",
        ),
    ):
        path = directory / overlay
        if not path.is_file():
            path = directory / heatmap
        with Image.open(path) as source:
            axis.imshow(np.array(source))
        axis.set_title(name)
    for axis in axes:
        axis.set_axis_off()
    figure.colorbar(
        ScalarMappable(norm=Normalize(0, 100), cmap="viridis"),
        ax=axes[1],
        fraction=0.05,
        label="Within-slide percentile",
    )
    figure.colorbar(
        ScalarMappable(norm=Normalize(0, 0.25), cmap="magma"),
        ax=axes[2],
        fraction=0.05,
        label="MC probability variance",
    )
    figure.suptitle(
        f"{title}\nP(tumor)={record['probability_tumor']:.3f} | entropy={record['predictive_entropy']:.3f} | variance={record['predictive_variance']:.5f}",
        fontsize=11,
        color=INK,
        weight="semibold",
    )
    save_figure(figure, stem)
