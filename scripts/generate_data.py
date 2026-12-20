"""Generate the example x/y CSV."""

from pathlib import Path

import numpy as np


def main():
    rng = np.random.default_rng(42)
    x = np.arange(0, 100, 0.1)
    y = 3 * x + 20 + 5 * rng.normal(size=len(x))
    np.savetxt(
        Path("data") / "synthetic_data.csv",
        np.column_stack((x, y)),
        delimiter=",",
        header="x,y",
        comments="",
    )


if __name__ == "__main__":
    main()
