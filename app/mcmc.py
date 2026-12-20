"""Core implementation of the Metropolis-Hastings algorithm for Bayesian Linear
Regression. This is a direct implementation of the approach taken in the Medium article
"Mastering Bayesian Linear Regression from Scratch" by Tino Nucera.
See README.md for more details.
"""

import numpy as np
from scipy import stats

from app.models import scalar_density, validate_model
from app.sampling import SampleBatch

NUM_PARAMETERS = 3

# this is an extra parameter that helps to adjust the spread of the distribution
# See here
# https://medium.com/@tinonucera/bayesian-linear-regression-from-scratch-a-metropolis-hastings-implementation-63526857f191
OMEGA = 500


def generate_initial_theta():
    theta = np.zeros((3, 1))
    theta[:2, 0] = stats.multivariate_normal(0, 1).rvs(2)
    theta[2, 0] = stats.gamma(a=1, scale=1).rvs()

    return theta.flatten()


def propose_theta(theta: np.ndarray, k: float) -> np.ndarray:
    """Propose a new parameter value, theta_prime, given the current parameter vector
    theta where theta=[a,b,sigma]
    """

    theta_prime = np.zeros(3)

    previous_a_b = theta[0:2]
    previous_sigma = theta[2]

    # a and b - proposed based on the previous value of theta
    theta_prime[0:2] = stats.multivariate_normal(
        mean=previous_a_b, cov=np.eye(2) * k**2
    ).rvs(1)

    # sigma
    theta_prime[2] = stats.gamma(
        a=previous_sigma * k * OMEGA, scale=1 / (k * OMEGA)
    ).rvs()

    return theta_prime


def log_likelihood(data: np.ndarray, theta: np.ndarray) -> np.float64:
    """Evaluate the likelhood of the data given a specific parameter vector.
    We are assuming the conditional distribution of the response Y|X is normal
    with mean a + b*X and variance sigma^2.
    """

    # TODO
    xs = data[:, 0]
    ys = data[:, 1]

    a, b, sigma = theta

    # we use the log-likeihood so that we are summing instead of multiplying
    # this is to avoid numerical issues with small numbers
    log_lik = stats.norm.logpdf(ys, loc=a * xs + b, scale=sigma)
    return np.sum(log_lik)


def log_prior(theta, sigma=100) -> np.float64:
    """Evaluate the log-prior of the parameter vector theta."""
    # Similar to the proposal distriibution we will assume a normal prior for a and b
    # as well as a gamma prior for sigma

    a, b, noise = theta
    # assuming independence we can sum these together
    log_prior = stats.norm.logpdf(a, loc=0, scale=sigma)
    log_prior += stats.norm.logpdf(b, loc=0, scale=sigma)
    log_prior += stats.gamma.logpdf(noise, a=1, scale=1)

    return log_prior


def log_posterior(data: np.ndarray, theta: np.ndarray) -> np.float64:
    return log_likelihood(data, theta) + log_prior(theta)


def proposal_ratio(theta, theta_prime, k=10):
    """Calculate the ratio of the proposal distribution at the old value of theta with
    respect to the new value of theta (prime)."""
    # This is the proposal distribution ratio
    # first, we calculate of the pdf of the proposal distribution at the old value of
    # theta with respect to the new value of theta. And then we do the exact opposite.
    prop_ratio = stats.multivariate_normal.logpdf(
        theta[:2], mean=theta_prime[:2], cov=np.eye(2) * k**2
    )
    prop_ratio += stats.gamma.logpdf(
        theta[2], a=theta_prime[2] * k * 500, scale=1 / (500 * k)
    )
    prop_ratio -= stats.multivariate_normal.logpdf(
        theta_prime[:2], mean=theta[:2], cov=np.eye(2) * k**2
    )
    prop_ratio -= stats.gamma.logpdf(
        theta_prime[2], a=theta[2] * k * 500, scale=1 / (500 * k)
    )
    return prop_ratio


class MetropolisHastings:
    """Stateful normal/gamma Metropolis–Hastings sampler."""

    def __init__(self, model, initial, seed=42, scale=0.1):
        validate_model(model)
        self.model = model
        self.theta = np.array(initial, dtype=float, copy=True)
        self.positive = np.array([p.positive for p in model.parameters])
        if (
            self.theta.shape != (len(model.parameters),)
            or not np.isfinite(self.theta).all()
            or np.any(self.theta[self.positive] <= 0)
        ):
            raise ValueError(
                "Initial values must be finite, in support and match parameters."
            )
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            self.scales = scale * np.array([p.proposal_scale for p in model.parameters])
            rates = self.scales[self.positive] * OMEGA
        if (
            not np.isfinite(self.scales).all()
            or np.any(self.scales <= 0)
            or not np.isfinite(rates).all()
            or np.any(rates <= 0)
            or not np.isfinite(1 / rates).all()
        ):
            raise ValueError("Effective proposal scales are invalid.")
        self.rng = np.random.default_rng(seed)
        self.log_density = scalar_density(model.log_density(self.theta.copy()))
        if not np.isfinite(self.log_density):
            raise ValueError("Initial log density must be finite.")

    def advance(self, num_draws):
        if (
            isinstance(num_draws, bool)
            or not isinstance(num_draws, (int, np.integer))
            or num_draws <= 0
        ):
            raise ValueError("num_draws must be a positive integer.")
        draws = np.empty((num_draws, len(self.theta)))
        accepted = np.zeros(num_draws, dtype=bool)
        densities = np.empty(num_draws)
        for i in range(num_draws):
            proposal = self.theta.copy()
            correction = 0.0
            valid = True
            for j, positive in enumerate(self.positive):
                if positive:
                    rate = self.scales[j] * OMEGA
                    shape = self.theta[j] * rate
                    if not np.isfinite(shape) or shape <= 0:
                        valid = False
                        break
                    proposal[j] = self.rng.gamma(shape, 1 / rate)
                    if not np.isfinite(proposal[j]) or proposal[j] <= 0:
                        valid = False
                        break
                    reverse_shape = proposal[j] * rate
                    if not np.isfinite(reverse_shape) or reverse_shape <= 0:
                        valid = False
                        break
                    correction += stats.gamma.logpdf(
                        self.theta[j], a=reverse_shape, scale=1 / rate
                    ) - stats.gamma.logpdf(proposal[j], a=shape, scale=1 / rate)
                else:
                    proposal[j] = self.rng.normal(self.theta[j], self.scales[j])
            if valid and np.isfinite(proposal).all() and np.isfinite(correction):
                proposed = scalar_density(self.model.log_density(proposal.copy()))
                if (
                    np.log(max(self.rng.random(), np.finfo(float).tiny))
                    < proposed - self.log_density + correction
                ):
                    self.theta = proposal
                    self.log_density = proposed
                    accepted[i] = True
            draws[i] = self.theta
            densities[i] = self.log_density
        return SampleBatch(draws, {"accepted": accepted, "log_density": densities})
