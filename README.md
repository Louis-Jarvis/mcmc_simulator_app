# MCMC simulator

A local Qt desktop application for exploring Metropolis–Hastings sampling. The default model is Bayesian linear regression on the included synthetic x/y data. Run, pause, step, reset and replay the chain; distributions and summaries exclude warmup. Save samples exports the complete run as CSV with warmup markers, independent of the replay position.

## Setup and launch

Python 3.10 or 3.11 is supported. Create and activate a virtual environment, then install dependencies and run:

```sh
python -m pip install numpy scipy PySide6 pyqtgraph
python main.py
python main.py --data data/synthetic_data.csv
python main.py --model examples/general_model.py
```

`--data` selects the x/y CSV for the default regression; custom models supply their own data. Model files execute as Python code and must be trusted. The previous Streamlit interface has been replaced by the desktop app.

## Your own model

A trusted Python file exports `model`, with a name, parameter definitions and a scalar log density. Return negative infinity outside support. For example:

```python
import numpy as np
from app.models import Parameter

class NormalTarget:
    name = "Standard normal"
    parameters = (Parameter("x", 0.0, proposal_scale=1.0),)

    def log_density(self, theta):
        return -0.5 * theta[0] ** 2

model = NormalTarget()
```

Launch it with `python main.py --model path/to/model.py`. General targets need no data or fit. A model with `data` (an x/y array) and `predict(x, theta)` also gets a fit plot. See `examples/regression_model.py` for a four-parameter regression using `RegressionModel`, and `examples/general_model.py` for a general density. Initial values must have finite log density; positive parameters must start above zero.

The included regression uses independent normal coefficient priors with scale 100 and a gamma noise prior. This corrects the old implementation's accidental use of observation sigma as coefficient prior scale. The proposal scale control multiplies each parameter's `proposal_scale`. For unconstrained parameters this is the normal proposal standard deviation; for positive parameters it sets the gamma rate through `500 * effective_scale`, with shape equal to the current value times that rate. The asymmetric gamma proposal includes the reverse/forward correction.

Sampler extensions belong in the `SAMPLER_SETTINGS` registry in `app/desktop.py`: a settings widget supplies `make_sampler(model, initial, seed)` and the sampler supplies `advance(num_draws)` returning a `SampleBatch`. See `app/sampling.py` for the interface.

The sampler runs on a Python thread. A slow user callback cannot be interrupted safely: reset and close wait for the current callback to return. Keep callbacks finite and avoid blocking operations.

## Tests

```sh
python -m pip install pytest pytest-qt hypothesis ruff
QT_QPA_PLATFORM=offscreen python -m pytest
python -m ruff check .
```

Generate replacement example data with `python scripts/generate_data.py`.
