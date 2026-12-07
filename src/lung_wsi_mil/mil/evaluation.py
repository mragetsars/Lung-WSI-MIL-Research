"""Original-only inference and validation with exact padding/coordinate alignment."""

import hashlib
import math
import time

import numpy as np
import torch
from torch import nn

from lung_wsi_mil.evaluation.metrics import binary_metrics
from lung_wsi_mil.mil.losses import binary_cross_entropy_loss
from lung_wsi_mil.mil.training import _prepare_batch, _resolve_device


def _synchronize(device):
    """Include completion of queued accelerator operations in timing."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _filtered_patch_predictions(model, bag, variance, cutoff, slide_id):
    """Deterministic re-inference with a matched-size random subset control."""
    keep = np.flatnonzero(variance <= cutoff)
    retained = len(keep)
    seed = int.from_bytes(hashlib.sha256(slide_id.encode("utf-8")).digest()[:8], "little")
    if not retained:
        return {"retained_patches": 0, "filtered_probability": None,
                "random_probability": None, "random_subset_seed": str(seed)}
    rng = np.random.default_rng(seed)
    random_indices = np.sort(rng.choice(len(variance), size=retained, replace=False))

    def predict(indices):
        indices = torch.as_tensor(indices, dtype=torch.long, device=bag.device)
        probability, _, _ = model(bag.index_select(0, indices))
        value = float(probability.item())
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid filtered-bag probability.")
        return value

    return {"retained_patches": retained, "filtered_probability": predict(keep),
            "random_probability": predict(random_indices), "random_subset_seed": str(seed)}


def mc_dropout_predict(
    model: nn.Module,
    features: torch.Tensor,
    *,
    num_samples: int = 30,
) -> dict[str, object]:
    """Run repeated stochastic AMIL inference while keeping other modules in eval mode.

    Returns CPU tensors containing slide-probability samples and attention
    samples, together with their means, population variance, and elapsed time.
    Model parameters are never updated, and all module training flags are
    restored to their original states.
    """
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
        raise ValueError("num_samples must be a positive integer.")

    if not isinstance(features, torch.Tensor):
        raise TypeError("features must be a torch.Tensor.")

    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError("features must be a nonempty [N, D] tensor.")

    target_device = _resolve_device(model, None)
    if features.device != target_device:
        raise ValueError("features and model parameters must use the same device.")

    dropout_modules = [
        module
        for module in model.modules()
        if isinstance(module, nn.Dropout) and module.p > 0
    ]
    if not dropout_modules:
        raise ValueError("MC Dropout requires at least one Dropout layer with p > 0.")

    module_states = [(module, module.training) for module in model.modules()]
    probability_samples = []
    prediction_samples = []
    attention_samples = []
    patch_probability_samples = []
    cumulative_pass_seconds = []
    _synchronize(target_device)
    started = time.perf_counter()

    try:
        model.eval()
        for module in dropout_modules:
            module.train()

        with torch.inference_mode():
            for _ in range(num_samples):
                output = model(
                    features,
                    return_patch_probabilities=True,
                )

                if not isinstance(output, (tuple, list)) or len(output) != 4:
                    raise ValueError(
                        "AMIL must return (probability, prediction, "
                        "attention, patch_probabilities)."
                    )

                probability, prediction, attention, patch_probabilities = output

                if not isinstance(probability, torch.Tensor) or probability.numel() != 1:
                    raise ValueError("AMIL must return one probability per WSI.")
                if not torch.isfinite(probability).all().item():
                    raise ValueError("MC probability contains NaN or Inf.")

                probability_value = probability.reshape(())
                if not 0.0 <= float(probability_value.item()) <= 1.0:
                    raise ValueError("MC probability must be in [0, 1].")

                if not isinstance(prediction, torch.Tensor) or prediction.numel() != 1:
                    raise ValueError("AMIL must return one binary prediction per WSI.")
                if (
                    not torch.isfinite(prediction).all().item()
                    or float(prediction.item()) not in (0.0, 1.0)
                ):
                    raise ValueError("MC prediction must be a finite binary value.")

                if not isinstance(attention, torch.Tensor):
                    raise TypeError("AMIL attention output must be a tensor.")
                if attention.shape != (1, features.shape[0]):
                    raise ValueError("Attention must have shape [1, number_of_patches].")
                if (
                    not torch.isfinite(attention).all().item()
                    or (attention < 0).any().item()
                    or not torch.allclose(
                        attention.sum(dim=1),
                        torch.ones(1, device=attention.device, dtype=attention.dtype),
                        rtol=0,
                        atol=1e-5,
                    )
                ):
                    raise ValueError("Attention weights must be finite and sum to one.")

                if not isinstance(patch_probabilities, torch.Tensor):
                    raise TypeError("Patch probabilities must be a tensor.")

                if patch_probabilities.shape != (1, features.shape[0]):
                    raise ValueError(
                        "Patch probabilities must have shape "
                        "[1, number_of_patches]."
                    )

                if (
                    not torch.isfinite(patch_probabilities).all().item()
                    or (patch_probabilities < 0).any().item()
                    or (patch_probabilities > 1).any().item()
                ):
                    raise ValueError(
                        "Patch probabilities must be finite and in [0, 1]."
                    )

                probability_samples.append(probability_value.detach())
                prediction_samples.append(prediction.reshape(()).detach())
                attention_samples.append(attention.squeeze(0).detach())
                patch_probability_samples.append(
                    patch_probabilities.squeeze(0).detach()
                )
                _synchronize(target_device)
                cumulative_pass_seconds.append(time.perf_counter() - started)

        probabilities = torch.stack(probability_samples).cpu()
        predictions = torch.stack(prediction_samples).cpu()
        attentions = torch.stack(attention_samples).cpu()
        patch_probabilities = torch.stack(
            patch_probability_samples
        ).cpu()

        mean_patch_probability = patch_probabilities.mean(dim=0)
        variance_patch_probability = patch_probabilities.var(
            dim=0,
            unbiased=False,
        )

        mean_probability = float(probabilities.mean().item())
        variance_probability = float(probabilities.var(unbiased=False).item())
        mean_attention = attentions.mean(dim=0)
        _synchronize(target_device)
        elapsed = time.perf_counter() - started

    finally:
        for module, was_training in module_states:
            module.training = was_training

    if mean_probability in (0.0, 1.0):
        predictive_entropy = 0.0
    else:
        predictive_entropy = -(
            mean_probability * math.log(mean_probability)
            + (1.0 - mean_probability) * math.log1p(-mean_probability)
        )

    return {
        "probability_samples": probabilities,
        "prediction_samples": predictions,
        "attention_samples": attentions,
        "patch_probability_samples": patch_probabilities,
        "mean_patch_probability": mean_patch_probability,
        "variance_patch_probability": variance_patch_probability,
        "mean_probability": mean_probability,
        "variance_probability": variance_probability,
        "predictive_entropy": float(predictive_entropy),
        "mean_attention": mean_attention,
        "cumulative_pass_seconds": cumulative_pass_seconds,
        "num_samples": num_samples,
        "inference_time_seconds": float(elapsed),
    }



def _binary_entropy(probability):
    if probability <= 0.0 or probability >= 1.0:
        return 0.0
    return float(
        -probability * math.log(probability)
        -(1.0 - probability) * math.log1p(-probability)
    )


def evaluate_model(
    model,
    dataloader,
    *,
    device=None,
    threshold=0.5,
    attention_callback=None,
    patch_uncertainty_callback=None,
    mc_samples_callback=None,
    patch_filter_threshold=None,
    mc_samples=0,
):
    """Evaluate Original-only bags with optional MC Dropout uncertainty."""
    if (
        isinstance(mc_samples, bool)
        or not isinstance(mc_samples, int)
        or mc_samples < 0
    ):
        raise ValueError("mc_samples must be a nonnegative integer.")

    if mc_samples > 0 and not any(
        isinstance(module, nn.Dropout) and module.p > 0
        for module in model.modules()
    ):
        raise ValueError("MC evaluation requires an active Dropout layer.")

    if patch_uncertainty_callback is not None and not callable(
        patch_uncertainty_callback
    ):
        raise TypeError("patch_uncertainty_callback must be callable.")

    if mc_samples_callback is not None and not callable(mc_samples_callback):
        raise TypeError("mc_samples_callback must be callable.")
    if patch_filter_threshold is not None and (
        not mc_samples or isinstance(patch_filter_threshold, bool)
        or not math.isfinite(patch_filter_threshold)
        or not 0 <= patch_filter_threshold <= 0.25 + 1e-8
    ):
        raise ValueError("Patch filtering requires MC inference and a valid variance threshold.")

    target_device = _resolve_device(model, device)
    module_states = [(module, module.training) for module in model.modules()]
    records, seen = [], set()
    patch_filter_predictions = []
    model.eval()

    try:
        with torch.inference_mode():
            for batch in dataloader:
                bags, labels, slide_ids = _prepare_batch(
                    batch, model, target_device
                )
                coordinates, patient_ids, augmented = batch[1], batch[4], batch[5]

                if bool(augmented.any()):
                    raise ValueError(
                        "Validation/test must use an Original-only loader (view_indices=(0,))."
                    )
                if coordinates.dtype != torch.int64:
                    raise ValueError("Coordinates must be int64.")

                for index, slide_id in enumerate(slide_ids):
                    if slide_id in seen:
                        raise ValueError(f"Duplicate evaluation slide: {slide_id}")
                    seen.add(slide_id)

                    bag = bags[index]
                    coords = coordinates[index]
                    padding = torch.isneginf(bag).all(dim=1)
                    mask = padding.cpu()
                    count = int((~mask).sum())

                    if (
                        not count
                        or bool(mask[:count].any())
                        or bool((~mask[count:]).any())
                    ):
                        raise ValueError(
                            "Padding must be a complete contiguous tail after a nonempty bag."
                        )

                    if (
                        not bool(torch.all(coords[mask] == -1))
                        or bool((coords[~mask] < 0).any())
                    ):
                        raise ValueError(
                            "Coordinate padding must align exactly with embedding padding."
                        )

                    bag = bag[:count]
                    coords = coords[:count]

                    patch_mean_probability = None
                    patch_variance_probability = None

                    if not bool(torch.isfinite(bag).all()):
                        raise ValueError("Unpadded embeddings must be finite.")

                    if mc_samples > 0:
                        mc_result = mc_dropout_predict(
                            model, bag, num_samples=mc_samples
                        )
                        probability = float(mc_result["mean_probability"])
                        predictive_variance = float(
                            mc_result["variance_probability"]
                        )
                        predictive_entropy = float(
                            mc_result["predictive_entropy"]
                        )
                        inference_time = float(
                            mc_result["inference_time_seconds"]
                        )
                        patch_mean_probability = (
                            mc_result["mean_patch_probability"].numpy()
                        )
                        patch_variance_probability = (
                            mc_result["variance_patch_probability"].numpy()
                        )

                        if (
                            patch_mean_probability.shape != (count,)
                            or patch_variance_probability.shape != (count,)
                        ):
                            raise ValueError(
                                "Patch uncertainty must align with the unpadded bag."
                            )

                        weights = (
                            mc_result["mean_attention"]
                            .unsqueeze(0)
                            .numpy()
                        )
                    else:
                        _synchronize(target_device)
                        started = time.perf_counter()
                        probability_tensor, prediction_tensor, attention = model(bag)
                        _synchronize(target_device)
                        inference_time = time.perf_counter() - started

                        if (
                            probability_tensor.numel() != 1
                            or not bool(torch.isfinite(probability_tensor).all())
                        ):
                            raise ValueError(
                                "Model must return one finite probability per bag."
                            )

                        if (
                            prediction_tensor.numel() != 1
                            or float(prediction_tensor.item())
                            not in (0.0, 1.0)
                        ):
                            raise ValueError(
                                "Model must return one binary prediction per bag."
                            )

                        probability = float(probability_tensor.item())

                        if float(prediction_tensor.item()) != int(
                            probability >= threshold
                        ):
                            raise ValueError(
                                "Model prediction does not match the frozen threshold."
                            )

                        predictive_variance = None
                        predictive_entropy = _binary_entropy(probability)
                        weights = attention.detach().cpu().numpy()

                    if not math.isfinite(probability) or not 0 <= probability <= 1:
                        raise ValueError("Model probability must be finite and in [0,1].")

                    if (
                        weights.shape != (1, count)
                        or not np.isfinite(weights).all()
                        or (weights < 0).any()
                        or not np.isclose(weights.sum(), 1, atol=1e-5)
                    ):
                        raise ValueError(
                            "Attention must be finite, nonnegative, [1,N] and sum to one."
                        )

                    record = {
                        "slide_id": slide_id,
                        "patient_id": patient_ids[index],
                        "y_true": int(labels[index].item()),
                        "probability_tumor": probability,
                        "threshold": float(threshold),
                        "y_pred": int(probability >= threshold),
                        "predictive_variance": predictive_variance,
                        "predictive_entropy": predictive_entropy,
                        "mc_samples": mc_samples,
                        "inference_time_seconds": float(inference_time),
                        "view": "Original",
                        "patch_count": count,
                    }

                    records.append(record)

                    if mc_samples > 0 and mc_samples_callback is not None:
                        mc_samples_callback(record, mc_result["probability_samples"].numpy(),
                                            mc_result["cumulative_pass_seconds"])
                    if patch_filter_threshold is not None:
                        patch_filter_predictions.append({
                            "slide_id": slide_id, "patient_id": record["patient_id"],
                            "y_true": record["y_true"], "patch_count": count,
                            **_filtered_patch_predictions(model, bag, patch_variance_probability,
                                                          patch_filter_threshold, slide_id),
                        })

                    if attention_callback is not None:
                        attention_callback(
                            record, coords.cpu().numpy(), weights[0]
                        )

                    if (
                        patch_uncertainty_callback is not None
                        and mc_samples > 0
                    ):
                        patch_uncertainty_callback(
                            record,
                            coords.cpu().numpy(),
                            patch_mean_probability,
                            patch_variance_probability,
                        )

    finally:
        for module, was_training in module_states:
            module.training = was_training

    if not records:
        raise ValueError("Evaluation loader produced no slides.")

    probabilities = [
        record["probability_tumor"] for record in records
    ]
    labels = [record["y_true"] for record in records]

    loss = binary_cross_entropy_loss(
        torch.tensor(probabilities, dtype=torch.float64),
        torch.tensor(labels, dtype=torch.float64),
    )

    return {
        "loss": float(loss.item()),
        "num_slides": len(records),
        "predictions": records,
        "patch_filter_predictions": patch_filter_predictions,
        "metrics": binary_metrics(
            labels, probabilities, threshold=threshold
        ),
    }
