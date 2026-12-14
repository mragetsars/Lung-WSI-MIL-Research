"""Parity, view alignment and stability of the Model X ensemble."""

import numpy as np
import torch

from lung_wsi_mil.mil.amil import AMIL
from lung_wsi_mil.workflows.robust_ensemble import (
    VIEWS,
    attention_stats,
    masked_amil,
    paired_loss,
    predict,
)


def test_padded_forward_matches_individual_heads_and_excludes_padding():
    torch.manual_seed(7)
    model = AMIL(input_dim=5, attention_dim=4).eval()
    bags = torch.randn(8, 5)
    logits, weights = predict(model, bags, np.array([2, 5, 1]), np.array([2, 0, 1]))
    expected = [model(x) for x in (bags[7:], bags[:2], bags[2:7])]
    torch.testing.assert_close(logits.sigmoid(), torch.cat([r[0].view(-1) for r in expected]))
    torch.testing.assert_close(weights, torch.cat([r[2].view(-1) for r in expected]))


def test_paired_gradient_ignores_padding_and_penalizes_disagreement():
    model = AMIL(input_dim=3, attention_dim=2)
    features = torch.randn(2, 4, 3, 3, requires_grad=True)
    mask = torch.tensor([[[True, False, False]], [[True, True, True]]])
    logits, weights = masked_amil(model, features, mask)
    assert weights[0, :, 1:].count_nonzero() == 0
    loss = paired_loss(logits, torch.tensor([0.0, 1.0]), 2.0)
    loss.backward()
    assert features.grad[0, :, 1:].count_nonzero() == 0
    assert features.grad[1].isfinite().all()
    examples = torch.tensor([[-2.0, 2.0, -2.0, 2.0]])
    label = torch.ones(1)
    assert paired_loss(examples, label, 2) > paired_loss(examples, label, 0)
    shared = examples[:, :1].expand(-1, 4)
    torch.testing.assert_close(paired_loss(shared, label, 2), paired_loss(shared, label, 0))
    assert not any(key.startswith("noise") for key in VIEWS)


def test_attention_statistics_keep_bag_boundaries():
    a = np.r_[1.0, 1.0, np.zeros(10)]
    b = np.r_[1.0, np.zeros(10), 1.0]
    result = attention_stats(a, b, np.array([1, 11]))
    np.testing.assert_allclose(result, [[0, 1], [1, 0.9]])
