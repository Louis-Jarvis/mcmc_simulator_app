# Contributing

## Set up

Use Python 3.10 or 3.11. From the repository root, create and activate a virtual environment, then install the application and development dependencies:

```sh
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
python -m pip install numpy scipy PySide6 pyqtgraph pytest pytest-qt hypothesis ruff tox
```

Alternatively, install Pipenv and run `pipenv install --dev` and `pipenv shell`. The [Pipfile](Pipfile) selects Python 3.10; use a matching interpreter for that workflow.

## Run the app

```sh
python main.py
python main.py --data data/synthetic_data.csv
python main.py --model examples/general_model.py
```

`--data` selects an x/y CSV for the default regression model. A custom model supplies its own data if needed. Model files are executed as Python code: load only files you trust. To regenerate the included example CSV, run `python scripts/generate_data.py` from the repository root; this overwrites `data/synthetic_data.csv`.

## Check changes

```sh
QT_QPA_PLATFORM=offscreen python -m pytest
python -m ruff check .
python -m tox
```

The offscreen Qt setting allows desktop tests to run without a display. Tox runs tests for Python 3.10 and 3.11 and a Ruff lint environment; install both interpreters to run the full matrix. See [tox.ini](tox.ini) for its environment definitions. Add focused tests for behavior changes, including failure cases where relevant. For UI changes, run the app and check the affected workflow in the actual Qt window at both normal and supported minimum sizes, and have a person review its appearance before accepting the design.

Keep implementations simple and readable. Put imports at module scope; use a local import only when technically necessary and explain why.

## Models and samplers

The [Model protocol and Parameter definitions](app/models.py) describe a model's name, parameters and scalar `log_density`. Return negative infinity outside support and start at a finite density; positive parameters must start above zero. See the [general target](examples/general_model.py) and [regression model](examples/regression_model.py) examples. Models exposing `data` and `predict(x, theta)` can also show a fit plot. Keep callbacks finite and avoid blocking: sampling runs on a Python thread, and reset or close waits for a slow callback to return.

The only included algorithm is seeded Metropolis–Hastings. The [Sampler protocol and SampleBatch](app/sampling.py) define `advance(num_draws)` and its return value; [MetropolisHastings](app/mcmc.py) is the existing implementation. To add an algorithm, implement that interface and add a settings widget with `make_sampler(model, initial, seed)` to the `SAMPLER_SETTINGS` registry in [app/desktop.py](app/desktop.py). The [runner](app/runner.py) owns execution and history.

Preserve numerical correctness before optimizing speed. Test reproducibility with fixed seeds, rejected proposals retaining the current state, support boundaries, and any changes to priors or acceptance calculations. The default regression's coefficient prior scale is 100, independent of observation sigma. The effective proposal scale is the UI scale multiplied by each parameter's scale: for unconstrained parameters it is the normal proposal standard deviation; for positive parameters the gamma proposal rate is `500 * effective_scale` and its shape is current value times that rate. Account for the asymmetric proposal correction when changing that kernel. Explain intentional changes to statistical behavior and measure performance separately from correctness.

## Pull requests

Describe the problem, the change, and how you checked it. Note changes to statistical behavior or compatibility, and include screenshots for visible UI changes. Link the relevant issue and keep the change focused.
