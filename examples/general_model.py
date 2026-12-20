"""Trusted local model: a standard normal target."""

from app.models import Parameter


class StandardNormal:
    name = "Standard normal"
    parameters = (Parameter("x", 0.0),)

    def log_density(self, theta):
        return -0.5 * theta[0] ** 2


model = StandardNormal()
