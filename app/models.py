"""Small model contracts and a Gaussian regression wrapper."""

import importlib.util
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Parameter:
    name: str
    initial: float
    positive: bool = False
    proposal_scale: float = 1.0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Parameter name must be nonempty.")
        if not isinstance(self.positive, bool):
            raise TypeError("Parameter positivity must be a boolean.")
        if not np.isscalar(self.initial) or not np.isfinite(self.initial):
            raise ValueError("Initial values must be finite scalars.")
        if (
            not np.isscalar(self.proposal_scale)
            or not np.isfinite(self.proposal_scale)
            or self.proposal_scale <= 0
        ):
            raise ValueError("Parameter proposal scale must be positive and finite.")
        if self.positive and self.initial <= 0:
            raise ValueError("Positive parameters must start above zero.")


class Model(Protocol):
    name: str
    parameters: tuple[Parameter, ...]

    def log_density(self, theta: np.ndarray) -> float:
        """Return a scalar log density, or -inf outside support."""
        ...


def validate_model(model: Model) -> None:
    if not isinstance(model.name, str) or not model.name.strip():
        raise ValueError("Model name must be nonempty.")
    if not model.parameters or not all(
        isinstance(p, Parameter) for p in model.parameters
    ):
        raise ValueError("Model must have parameter definitions.")
    names = [p.name for p in model.parameters]
    if len(set(names)) != len(names):
        raise ValueError("Parameter names must be unique.")
    if not callable(model.log_density):
        raise TypeError("Model must define log_density.")


def scalar_density(value) -> float:
    if np.ndim(value) != 0:
        raise ValueError("Log density must be a scalar.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Log density must be a real scalar.") from exc
    if np.isnan(result) or np.isposinf(result):
        raise ValueError("Log density must be finite or -inf.")
    return result


class RegressionModel:
    """A prediction function, observations, Gaussian noise and explicit prior."""

    def __init__(
        self,
        name: str,
        parameters: tuple[Parameter, ...],
        function: Callable,
        data: np.ndarray,
        log_prior: Callable,
        noise: str = "sigma",
    ):
        self.name = name
        self.parameters = tuple(parameters)
        validate_model(self)
        names = [p.name for p in self.parameters]
        if noise not in names or not self.parameters[names.index(noise)].positive:
            raise ValueError("Noise must name a positive parameter.")
        if not callable(function) or not callable(log_prior):
            raise TypeError("Prediction and prior must be callable.")
        self.noise_index = names.index(noise)
        self.function = function
        self.log_prior = log_prior
        self.data = np.array(data, dtype=float, copy=True)
        if (
            self.data.ndim != 2
            or self.data.shape[1] != 2
            or not len(self.data)
            or not np.isfinite(self.data).all()
        ):
            raise ValueError("Regression data must contain finite x and y columns.")
        self.data.setflags(write=False)
        initial = np.array([p.initial for p in self.parameters])
        self.predict(self.data[:, 0], initial)
        if not np.isfinite(self.log_density(initial)):
            raise ValueError("Initial values must have finite log density.")

    def predict(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        values = {
            p.name: float(theta[i])
            for i, p in enumerate(self.parameters)
            if i != self.noise_index
        }
        prediction = np.asarray(self.function(x, **values), dtype=float)
        if prediction.shape != x.shape or not np.isfinite(prediction).all():
            raise ValueError("Predictions must be finite and match x shape.")
        return prediction

    def log_density(self, theta: np.ndarray) -> float:
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (len(self.parameters),) or not np.isfinite(theta).all():
            raise ValueError("Parameter values must be finite and match the model.")
        if any(p.positive and theta[i] <= 0 for i, p in enumerate(self.parameters)):
            return -np.inf
        prior = scalar_density(self.log_prior(theta))
        if prior == -np.inf:
            return prior
        prediction = self.predict(self.data[:, 0], theta)
        return scalar_density(
            prior
            + stats.norm.logpdf(
                self.data[:, 1], loc=prediction, scale=theta[self.noise_index]
            ).sum()
        )


def load_model(path: Path) -> Model:
    """Execute a trusted local Python file exposing a `model` object."""
    spec = importlib.util.spec_from_file_location("local_mcmc_model", path)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load model file.")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(spec.name)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        model = module.model
        validate_model(model)
    except BaseException:
        if previous is None:
            sys.modules.pop(spec.name, None)
        else:
            sys.modules[spec.name] = previous
        raise
    return model


def linear_function(x, a, b):
    return a * x + b


def linear_prior(theta, coefficient_scale=100):
    a, b, sigma = theta
    return (
        stats.norm.logpdf(a, scale=coefficient_scale)
        + stats.norm.logpdf(b, scale=coefficient_scale)
        + stats.gamma.logpdf(sigma, a=1)
    )


def linear_regression(data: np.ndarray) -> RegressionModel:
    data = np.asarray(data, dtype=float)
    if (
        data.ndim != 2
        or data.shape[1] != 2
        or not len(data)
        or not np.isfinite(data).all()
    ):
        raise ValueError("Data must contain finite x and y columns.")
    a, b = np.linalg.lstsq(
        np.column_stack((data[:, 0], np.ones(len(data)))), data[:, 1], rcond=None
    )[0]
    sigma = max(float(np.std(data[:, 1] - linear_function(data[:, 0], a, b))), 0.1)
    return RegressionModel(
        "Linear regression",
        (
            Parameter("a", a, proposal_scale=0.03),
            Parameter("b", b),
            Parameter("sigma", sigma, True),
        ),
        linear_function,
        data,
        linear_prior,
    )
