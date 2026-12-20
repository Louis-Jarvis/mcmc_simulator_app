from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from app.mcmc import MetropolisHastings, log_prior
from app.models import Parameter, RegressionModel, linear_regression, load_model


class NormalModel:
    name = "Normal"
    parameters = (Parameter("x", 0),)

    def log_density(self, theta):
        return -(theta[0] ** 2) / 2


def test_seeded_batches_continue_the_same_chain():
    whole = MetropolisHastings(NormalModel(), [0], seed=4).advance(50)
    sampler = MetropolisHastings(NormalModel(), [0], seed=4)
    chunks = np.concatenate([sampler.advance(17).draws, sampler.advance(33).draws])
    np.testing.assert_array_equal(whole.draws, chunks)


def test_standard_normal_target_has_expected_moments():
    draws = (
        MetropolisHastings(NormalModel(), [0], seed=7, scale=1)
        .advance(12000)
        .draws[2000:, 0]
    )
    assert abs(draws.mean()) < 0.1
    assert abs(draws.var() - 1) < 0.15


def test_rejections_are_recorded_and_batches_are_owned():
    class PointModel(NormalModel):
        def log_density(self, theta):
            return 0 if theta[0] == 0 else -np.inf

    sampler = MetropolisHastings(PointModel(), [0], seed=2)
    batch = sampler.advance(5)
    sampler.advance(5)
    np.testing.assert_array_equal(batch.draws, np.zeros((5, 1)))
    assert not batch.statistics["accepted"].any()
    assert not batch.draws.flags.writeable


def test_positive_gamma_proposal_samples_exponential_target():
    class Exponential:
        name = "Exponential"
        parameters = (Parameter("x", 1, positive=True),)

        def log_density(self, theta):
            return -theta[0] if theta[0] > 0 else -np.inf

    draws = (
        MetropolisHastings(Exponential(), [1], seed=9, scale=0.005)
        .advance(30000)
        .draws[3000:, 0]
    )
    assert np.all(draws > 0)
    assert abs(draws.mean() - 1) < 0.12


@pytest.mark.parametrize(
    ("initial", "proposal", "accepted"), [(1.0, 2.0, True), (2.0, 1.0, False)]
)
def test_gamma_hastings_correction_controls_acceptance(
    monkeypatch, initial, proposal, accepted
):
    class Exponential:
        name = "Exponential"
        parameters = (Parameter("x", 1, positive=True, proposal_scale=2),)

        def log_density(self, theta):
            return -theta[0] / 2

    class FixedRandom:
        def gamma(self, shape, scale):
            assert shape == initial
            assert scale == 1
            return proposal

        def random(self):
            return 0.8

    monkeypatch.setattr(np.random, "default_rng", lambda seed: FixedRandom())
    batch = MetropolisHastings(Exponential(), [initial], scale=0.001).advance(1)
    # Gamma(rate=1) gives log q(1|2) - log q(2|1) = 1.
    assert batch.statistics["accepted"][0] == accepted
    assert batch.draws[0, 0] == (proposal if accepted else initial)


@pytest.mark.parametrize("value", [np.nan, np.inf, [0]])
def test_invalid_model_density_is_reported(value):
    class Invalid(NormalModel):
        def log_density(self, theta):
            return value

    with pytest.raises(ValueError, match="density"):
        MetropolisHastings(Invalid(), [0])


def test_negative_infinity_proposals_are_rejected():
    class Bounded(NormalModel):
        def log_density(self, theta):
            return 0 if abs(theta[0]) < 0.1 else -np.inf

    draws = MetropolisHastings(Bounded(), [0], seed=1, scale=1).advance(100).draws
    assert np.all(np.abs(draws) < 0.1)


def test_prior_uses_coefficient_scale_not_noise():
    expected = (
        stats.norm.logpdf(2, scale=100)
        + stats.norm.logpdf(3, scale=100)
        + stats.gamma.logpdf(0.5, a=1)
    )
    assert log_prior([2, 3, 0.5]) == pytest.approx(expected)


def test_linear_regression_full_posterior_matches_reference():
    model = linear_regression(np.array([[0.0, 1.0], [1.0, 4.0]]))
    # At (a, b, sigma) = (2, 1, 0.5), residuals are 0 and 1.
    # Sum Gaussian observation log densities, two N(0, 100) priors,
    # and the exponential(1) noise prior.
    assert model.log_density(np.array([2.0, 1.0, 0.5])) == pytest.approx(
        -14.000050143674981
    )


def test_examples_load_and_regression_supports_four_parameters():
    for name, count in (("general_model.py", 1), ("regression_model.py", 4)):
        model = load_model(Path(__file__).parents[1] / "examples" / name)
        batch = MetropolisHastings(
            model, [p.initial for p in model.parameters]
        ).advance(3)
        assert batch.draws.shape == (3, count)


def test_bad_metadata_and_predictions_fail():
    with pytest.raises(ValueError, match="unique"):

        class Duplicate(NormalModel):
            parameters = (Parameter("x", 0), Parameter("x", 0))

        MetropolisHastings(Duplicate(), [0, 0])
    with pytest.raises(ValueError, match="Predictions"):
        RegressionModel(
            "bad",
            (Parameter("a", 1), Parameter("sigma", 1, True)),
            lambda x, a: np.full_like(x, np.nan),
            np.array([[1.0, 2.0]]),
            lambda theta: 0,
        )


def test_load_model_supports_dataclass_with_postponed_annotations(tmp_path):
    path = tmp_path / "model.py"
    path.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "from app.models import Parameter\n"
        "@dataclass\n"
        "class LocalModel:\n"
        "    name: str = 'Local'\n"
        "    parameters = (Parameter('x', 0),)\n"
        "    def log_density(self, theta):\n"
        "        return -theta[0] ** 2\n"
        "model = LocalModel()\n"
    )
    model = load_model(path)
    assert model.name == "Local"
    assert model.log_density([2]) == -4
