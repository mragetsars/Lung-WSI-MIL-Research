"""Descriptive attention maps for prespecified categories of corruption errors."""

import numpy as np


def example_errors(errors):
    """Select one joint error and one example in either direction when present."""
    ranked = errors.sort_values(
        ["max_probability_shift", "condition", "seed", "slide_id"],
        ascending=[False, True, True, True],
    )
    a, x = ranked.a_degradation_error, ranked.candidate_degradation_error
    for name, mask in (("reference_only", a & ~x), ("candidate_only", ~a & x), ("both", a & x)):
        if mask.any():
            yield name, next(ranked.loc[mask].itertuples())


def render_attention_case(path, coords, targeted, weights, record, scope, reference_name):
    from matplotlib import pyplot as plt
    from matplotlib.colors import Normalize

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 6), layout="constrained")
    relative = np.concatenate([array for pair in weights for array in pair]) * len(coords)
    norm = Normalize(vmin=0, vmax=float(relative.max()))
    for role, axes_row, pair in zip((reference_name, "Candidate"), axes, weights, strict=True):
        for state, axis, attention in zip(("Clean", record.condition), axes_row, pair, strict=True):
            mapped = axis.scatter(
                coords[:, 0],
                coords[:, 1],
                c=attention * len(coords),
                cmap="viridis",
                norm=norm,
                marker="s",
                s=18,
                linewidths=0,
            )
            if state != "Clean":
                axis.scatter(
                    coords[targeted, 0],
                    coords[targeted, 1],
                    facecolors="none",
                    edgecolors="#e36b48",
                    marker="s",
                    s=28,
                    linewidths=0.6,
                )
            axis.set_title(f"{role} · {state}")
            axis.set_aspect("equal")
            axis.invert_yaxis()
            axis.axis("off")
    fig.colorbar(mapped, ax=axes, label="Attention / uniform attention", shrink=0.7)
    fig.suptitle(f"{scope}\n{record.slide_id} · seed {record.seed}")
    fig.savefig(path, dpi=250, transparent=True)
    plt.close(fig)
