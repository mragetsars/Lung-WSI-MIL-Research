"""Patient-paired estimands, diagnostic tables, and publication figures."""

import matplotlib
import numpy as np
from sklearn.metrics import roc_auc_score

from lung_wsi_mil.evaluation.metrics import binary_metrics
from lung_wsi_mil.robustness.conditions import CONDITIONS, LEVELS, UNSEEN_FAMILIES

matplotlib.use("Agg")

SUITE = ("clean", *CONDITIONS)
UNSEEN = tuple(key for key in CONDITIONS if key.split("-")[0] in UNSEEN_FAMILIES)


def paired_metrics(frame, threshold):
    """Report each seed before any macro averaging or exploratory case selection."""
    records = []
    for (seed, condition), group in frame.groupby(["seed", "condition"], sort=False):
        for model in ("a", "candidate"):
            y, p, clean = group.y_true, group[model], group[f"{model}_clean"]
            metric = binary_metrics(y, p, threshold=threshold)
            records.append(
                {
                    "seed": seed,
                    "condition": condition,
                    "model": model,
                    "slides": len(group),
                    "patients": group.patient_id.nunique(),
                    "auroc": metric["auroc"],
                    "average_precision": metric["average_precision"],
                    "sensitivity": metric["sensitivity"],
                    "specificity": metric["specificity"],
                    "balanced_accuracy": metric["balanced_accuracy"],
                    "mean_absolute_probability_change": float(abs(p - clean).mean()),
                    "prediction_flip_fraction": float(
                        ((p >= threshold) != (clean >= threshold)).mean()
                    ),
                    "clean_correct_to_wrong_fraction": float(
                        (((clean >= threshold) == y) & ((p >= threshold) != y)).mean()
                    ),
                    "mean_attention_tv": group[f"{model}_attention_tv"].mean(),
                    "mean_abs_feature_logit_shift": group[f"{model}_feature_shift"].abs().mean(),
                    "mean_abs_attention_logit_shift": group[f"{model}_attention_shift"]
                    .abs()
                    .mean(),
                    "mean_forward_ms": group[f"{model}_forward_ms"].mean(),
                    "mean_clean_attention_on_affected": group[f"{model}_clean_affected"].mean(),
                    "mean_shifted_attention_on_affected": group[f"{model}_shifted_affected"].mean(),
                }
            )
    return records


def _weighted_auc(label, score, weights):
    """Vectorized, tie-aware AUROC with one column per observed slide."""
    order = np.argsort(score, kind="stable")
    sorted_scores = score[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    y = label[order]
    w = weights[:, order]
    positive = np.add.reduceat(w * y, starts, axis=1)
    negative = np.add.reduceat(w * (1 - y), starts, axis=1)
    below = np.cumsum(negative, axis=1) - negative
    return (positive * (below + 0.5 * negative)).sum(axis=1) / (
        positive.sum(axis=1) * negative.sum(axis=1)
    )


def paired_intervals(frame, *, resamples=1000, seed=54421):
    """Use shared patient multiplicities across arms, severities, and outer seeds."""
    patients = sorted(frame.patient_id.unique())
    index = {patient: i for i, patient in enumerate(patients)}
    rng = np.random.default_rng(seed)
    point, draws = {}, {}
    seed_frames = list(frame.groupby("seed", sort=True))
    for key in SUITE:
        point[key] = []
        draws[key] = []
    # Work in small batches to bound the weights, and reject single-class draws
    # jointly so every replicate has the same seed composition.
    clean = [group[group.condition == "clean"] for _, group in seed_frames]
    clean_idx = [[index[p] for p in group.patient_id] for group in clean]
    accepted = attempted = 0
    while accepted < resamples:
        size = min(128, resamples - accepted)
        weights = rng.multinomial(
            len(patients), np.full(len(patients), 1 / len(patients)), size=size
        )
        good = np.ones(size, dtype=bool)
        for group, positions in zip(clean, clean_idx, strict=True):
            y = group.y_true.to_numpy().astype(bool)
            good &= (weights[:, np.asarray(positions)[y]].sum(axis=1) > 0) & (
                weights[:, np.asarray(positions)[~y]].sum(axis=1) > 0
            )
        weights = weights[good]
        attempted += size
        if attempted > 20 * resamples:
            raise ValueError("Too many single-class patient resamples for joint intervals.")
        if not len(weights):
            continue
        for key in SUITE:
            deltas = []
            for _, group in seed_frames:
                subset = group[group.condition == key]
                positions = [index[p] for p in subset.patient_id]
                y = subset.y_true.to_numpy()
                deltas.append(
                    _weighted_auc(y, subset.candidate.to_numpy(), weights[:, positions])
                    - _weighted_auc(y, subset.a.to_numpy(), weights[:, positions])
                )
            draws[key].append(np.mean(deltas, axis=0))
        accepted += len(weights)
    for (_, key), group in frame.groupby(["seed", "condition"]):
        point[key].append(
            roc_auc_score(group.y_true, group.candidate) - roc_auc_score(group.y_true, group.a)
        )
    point = {key: float(np.mean(value)) for key, value in point.items()}
    draws = {key: np.concatenate(value) for key, value in draws.items()}
    result = []
    for name, keys in (
        ("Clean", ("clean",)),
        ("Unseen families", UNSEEN),
        ("All corruptions", CONDITIONS),
        *((key, (key,)) for key in CONDITIONS),
    ):
        for clean_adjusted in (False, True) if name != "Clean" else (False,):
            estimate = np.mean([point[key] for key in keys])
            samples = np.mean([draws[key] for key in keys], axis=0)
            if clean_adjusted:
                estimate -= point["clean"]
                samples -= draws["clean"]
            lower, upper = np.quantile(samples, (0.025, 0.975))
            result.append(
                {
                    "endpoint": name,
                    "contrast": "reduction in clean-to-corrupted AUROC drop"
                    if clean_adjusted
                    else "candidate minus reference",
                    "estimate": float(estimate),
                    "lower_95": float(lower),
                    "upper_95": float(upper),
                    "accepted_draws": accepted,
                    "attempted_draws": attempted,
                }
            )
    return result


def render_report(directory, metrics, contrasts, reference_name, candidate_name, scope):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6), sharex=True, sharey=True, layout="constrained")
    colors = {"a": "#454f68", "candidate": "#137e71"}
    labels = {"a": reference_name, "candidate": candidate_name}
    for axis, family in zip(axes.flat, LEVELS, strict=True):
        keys = ["clean", *(f"{family}-{n}" for n in (1, 2, 3))]
        for model in colors:
            per_seed = metrics[metrics.model == model].pivot(
                index="seed", columns="condition", values="auroc"
            )
            values = per_seed[keys].to_numpy()
            axis.plot(range(4), values.T, color=colors[model], alpha=0.15, linewidth=0.7)
            axis.plot(
                range(4), values.mean(axis=0), marker="o", color=colors[model], label=labels[model]
            )
        axis.set_title(family.title())
        axis.set_xticks(range(4), ["Clean", "1", "2", "3"])
        axis.grid(axis="y", alpha=0.22)
    axes[0, 0].legend(frameon=False)
    fig.supxlabel("Corruption severity")
    fig.supylabel("Slide AUROC")
    fig.suptitle(scope)
    fig.savefig(directory / "severity_curves.svg", transparent=True)
    fig.savefig(directory / "severity_curves.png", dpi=300, transparent=True)
    plt.close(fig)

    chosen = [row for row in contrasts if row["contrast"] == "candidate minus reference"][:3]
    fig, axis = plt.subplots(figsize=(6.3, 2.7), layout="constrained")
    for row_index, row in enumerate(chosen):
        y = len(chosen) - row_index - 1
        axis.hlines(y, row["lower_95"], row["upper_95"], color=colors["candidate"], linewidth=2)
        axis.scatter(row["estimate"], y, color=colors["candidate"], zorder=3)
    axis.axvline(0, color="#454f68", linewidth=1, linestyle="--")
    axis.set_yticks(range(len(chosen)), [row["endpoint"] for row in reversed(chosen)])
    axis.set_xlabel(f"AUROC difference ({candidate_name} minus {reference_name})")
    axis.set_title(scope)
    fig.savefig(directory / "paired_auroc.svg", transparent=True)
    fig.savefig(directory / "paired_auroc.png", dpi=300, transparent=True)
    plt.close(fig)
