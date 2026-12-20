"""Trusted local model: quadratic regression with Gaussian noise."""

import numpy as np
from scipy import stats

from app.models import Parameter, RegressionModel


def predict(x, a, b, c):
    return a * x**2 + b * x + c


def prior(theta):
    return stats.norm.logpdf(theta[:3], scale=100).sum() + stats.gamma.logpdf(
        theta[3], a=1
    )


model = RegressionModel(
    "Quadratic regression",
    (
        Parameter("a", 1),
        Parameter("b", 0),
        Parameter("c", 0),
        Parameter("sigma", 1, True),
    ),
    predict,
    np.array([[-1, 1], [0, 0], [1, 1]]),
    prior,
)
