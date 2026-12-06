"""Single-bag attention MIL with a probability, prediction, and attention output."""

import math

import torch
import torch.nn as nn

from lung_wsi_mil.mil.initialization import initialize_weights


class AMIL(nn.Module):
    def __init__(
        self,
        input_dim: int = 1024,
        attention_dim: int = 128,
        k: int = 1,
        threshold: float = 0.5,
        initialization: str = "xavier",
        dropout_rate: float = 0.0,
    ):
        super().__init__()

        if input_dim <= 0:
            raise ValueError("input_dim must be greater than 0.")

        if attention_dim <= 0:
            raise ValueError("attention_dim must be greater than 0.")

        if k != 1:
            raise ValueError("This AMIL implementation supports only k=1.")

        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1.")

        if (
            isinstance(dropout_rate, bool)
            or not isinstance(dropout_rate, (int, float))
            or not math.isfinite(dropout_rate)
            or not 0.0 <= dropout_rate < 1.0
        ):
            raise ValueError("dropout_rate must be a finite number in [0, 1).")

        self.input_dim = input_dim
        self.attention_dim = attention_dim
        self.k = k
        self.threshold = threshold
        self.initialization = initialization
        self.dropout_rate = float(dropout_rate)

        self.attention_hidden = nn.Sequential(
            nn.Linear(input_dim, attention_dim),
            nn.Tanh(),
            nn.Dropout(p=self.dropout_rate),
        )

        self.patch_dropout = nn.Dropout(p=self.dropout_rate)

        self.attention_score = nn.Linear(
            attention_dim,
            k,
        )

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 1),
            nn.Sigmoid(),
        )

        initialize_weights(
            self,
            initialization,
        )

    def _validate_input(
        self,
        x: torch.Tensor,
    ) -> None:
        if not isinstance(x, torch.Tensor):
            raise TypeError("AMIL input must be a torch.Tensor.")

        if not x.is_floating_point():
            raise TypeError("AMIL input must have a floating-point dtype.")

        if x.ndim != 2:
            raise ValueError(
                f"Expected input with shape [N, {self.input_dim}], "
                f"but got tensor with shape {tuple(x.shape)}."
            )

        if x.shape[1] != self.input_dim:
            raise ValueError(f"Expected feature dimension {self.input_dim}, but got {x.shape[1]}.")

        if x.shape[0] == 0:
            raise ValueError("AMIL received an empty bag with zero instances.")

        if not torch.isfinite(x).all():
            raise ValueError(
                "AMIL input contains NaN or Inf values. "
                "Padding must be removed before calling the model."
            )

    def _compute_attention_weights(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        attention_hidden = self.attention_hidden(x)

        attention_scores = self.attention_score(attention_hidden)

        attention_scores = attention_scores.transpose(
            1,
            0,
        )

        attention_weights = torch.softmax(
            attention_scores,
            dim=1,
        )

        return attention_weights

    def _aggregate_bag(
        self,
        x: torch.Tensor,
        attention_weights: torch.Tensor,
    ) -> torch.Tensor:
        bag_representation = torch.mm(
            attention_weights,
            x,
        )

        return bag_representation

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_patch_probabilities: bool = False,
    ):
        self._validate_input(x)

        if not isinstance(return_patch_probabilities, bool):
            raise TypeError("return_patch_probabilities must be a bool.")

        attention_weights = self._compute_attention_weights(x)

        patch_features = self.patch_dropout(x)
        patch_logits = self.classifier[0](patch_features)

        bag_logit = torch.mm(attention_weights, patch_logits)

        y_prob = self.classifier[1](bag_logit)
        y_hat = (y_prob >= self.threshold).float()

        if return_patch_probabilities:
            patch_probabilities = self.classifier[1](
                patch_logits
            ).transpose(1, 0)

            return (
                y_prob,
                y_hat,
                attention_weights,
                patch_probabilities,
            )

        return (
            y_prob,
            y_hat,
            attention_weights,
        )
