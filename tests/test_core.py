import numpy as np
import torch

from nrb_paper.metrics import nrb, summary
from nrb_paper.models import build_model


def test_models_accept_cifar_shape():
    x = torch.randn(2, 3, 32, 32)
    assert build_model("cnn")(x).shape == (2, 10)
    assert build_model("tinyvit")(x).shape == (2, 10)


def test_nrb_sign_and_summary():
    score = nrb(np.array([0.3]), np.array([0.1]))
    assert score[0] > 0
    assert np.isclose(summary(np.array([0.1, 0.2, 0.3]), 7, 100)["mean_nrb"], 0.2)
