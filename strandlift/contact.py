"""Estimate the two lateral contact patches from a neutral mesh."""

from time import perf_counter_ns

import numpy as np


def fit(vertices):
    start = perf_counter_ns()
    x, y, z = np.asarray(vertices, dtype=np.float64).T
    h = float(z.max())
    if not 0.09 < h < 0.28 or not np.isfinite(vertices).all():
        raise ValueError("Check head frame and metre units")
    window = (abs(y) < 0.24 * h) & (z > 0.046 * h) & (z < 0.50 * h)
    sides = []
    for sign in (1, -1):
        band = window & (x * sign > 0.25 * h)
        if not band.any():
            raise ValueError("No lateral head region")
        width = float((sign * x[band]).max())
        outer = band & (sign * x > width - 0.075 * h)
        if outer.sum() < 20:
            raise ValueError("Insufficient lateral samples")
        low, high = np.percentile(z[outer], [5, 95])
        sides.append(
            {
                "sign": sign,
                "apex": width - 0.002,
                "center_y": float(np.median(y[outer])),
                "center_z": float((low + high) * 0.5),
                "vertices": int(outer.sum()),
            }
        )
    return {
        "height": h,
        "scale": h / 0.176,
        "sides": sides,
        "fit_ms": (perf_counter_ns() - start) / 1e6,
    }


def packed(params):
    return np.array(
        [
            *[s[k] for s in params["sides"] for k in ("apex", "center_y", "center_z")],
            params["scale"],
            1 / params["scale"],
        ],
        dtype="f",
    )
