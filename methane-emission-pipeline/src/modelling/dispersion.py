"""
src/modelling/dispersion.py
----------------------------
Atmospheric Gaussian plume dispersion model for methane.

This module provides:
  - GaussianPlumeModel: forward model mapping (source position, flux) → PIC grid
  - StabilityClass: Pasquill-Gifford parameterisation
  - ForwardModelGrid: pre-computes a PIC lookup table for fast inversion
  - fit_source_to_pic: simple least-squares inversion using the forward model

Reference:
  Seinfeld, J. H. & Pandis, S. N. (2016). Atmospheric Chemistry and Physics.
  Gifford, F. A. (1976). Turbulent Diffusion-Typing Schemes. Nuclear Safety, 17(1).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pasquill-Gifford stability classes
# ---------------------------------------------------------------------------

@dataclass
class StabilityClass:
    """Dispersion coefficients for a P-G stability class."""
    name: str
    ay: float
    by: float
    az: float
    bz: float
    description: str = ""

    def sigma_y(self, x_m: np.ndarray) -> np.ndarray:
        return self.ay * np.maximum(x_m, 1e-3) ** self.by

    def sigma_z(self, x_m: np.ndarray) -> np.ndarray:
        return self.az * np.maximum(x_m, 1e-3) ** self.bz


STABILITY_CLASSES = {
    "A": StabilityClass("A", 0.22, 0.894, 0.20, 0.894, "Very unstable"),
    "B": StabilityClass("B", 0.16, 0.894, 0.12, 0.894, "Unstable"),
    "C": StabilityClass("C", 0.11, 0.894, 0.08, 0.894, "Slightly unstable"),
    "D": StabilityClass("D", 0.08, 0.894, 0.06, 0.894, "Neutral"),
    "E": StabilityClass("E", 0.06, 0.894, 0.03, 0.894, "Slightly stable"),
    "F": StabilityClass("F", 0.04, 0.894, 0.016, 0.894, "Stable"),
}


# ---------------------------------------------------------------------------
# Core forward model
# ---------------------------------------------------------------------------

class GaussianPlumeModel:
    """
    Gaussian plume forward model.

    Given a source position and emission rate, computes either:
      - Volumetric concentration C(x, y, z) in ppm
      - Path-integrated concentration PIC along a set of Lidar beams in ppm·m

    Parameters
    ----------
    wind_speed_ms : float
        Mean wind speed (m/s).
    wind_direction_deg : float
        Meteorological wind direction (degrees from north, clockwise).
    stability_class : str
        Pasquill-Gifford class (A–F).
    lidar_pos : array-like, shape (3,)
        Lidar instrument position (x, y, z) in metres (local ENU frame).
    """

    def __init__(
        self,
        wind_speed_ms: float = 3.0,
        wind_direction_deg: float = 270.0,
        stability_class: str = "D",
        lidar_pos: Optional[np.ndarray] = None,
    ):
        self.wind_speed = wind_speed_ms
        self.wind_dir = wind_direction_deg
        self.sc = STABILITY_CLASSES[stability_class.upper()]
        self.lidar_pos = np.array(lidar_pos) if lidar_pos is not None else np.zeros(3)

        # Precompute wind rotation matrix
        wind_rad = np.radians(270.0 - wind_direction_deg)
        self.cos_w = np.cos(wind_rad)
        self.sin_w = np.sin(wind_rad)

        # Unit conversion: g/m³ CH4 → ppm at 15°C, 1 atm
        self.g_m3_to_ppm = 1e6 * 8.314 * 288.15 / (16.04 * 101325)  # ~1397

    def concentration(
        self,
        xr: np.ndarray,
        yr: np.ndarray,
        zr: np.ndarray,
        source_x: float,
        source_y: float,
        source_height: float,
        flux_gs: float,
    ) -> np.ndarray:
        """Volumetric concentration (ppm) at receptor grid points."""
        dx = xr - source_x
        dy = yr - source_y

        x_wind = dx * self.cos_w + dy * self.sin_w
        y_wind = -dx * self.sin_w + dy * self.cos_w

        downwind = x_wind > 0
        conc = np.zeros_like(xr, dtype=float)

        if not np.any(downwind):
            return conc

        xw = x_wind[downwind]
        yw = y_wind[downwind]
        zw = zr[downwind]

        sy = self.sc.sigma_y(xw)
        sz = self.sc.sigma_z(xw)

        numerator = flux_gs
        denominator = 2 * np.pi * self.wind_speed * sy * sz

        term_y = np.exp(-yw**2 / (2 * sy**2))
        term_z = (
            np.exp(-(zw - source_height)**2 / (2 * sz**2))
            + np.exp(-(zw + source_height)**2 / (2 * sz**2))
        )

        conc[downwind] = (numerator / denominator) * term_y * term_z * self.g_m3_to_ppm
        return conc

    def pic_for_beams(
        self,
        beams_df: pd.DataFrame,
        source_x: float,
        source_y: float,
        source_height: float,
        flux_gs: float,
        n_steps: int = 150,
    ) -> np.ndarray:
        """
        Compute predicted PIC (ppm·m) for each beam in beams_df.

        Parameters
        ----------
        beams_df : DataFrame with columns azimuth_deg, elevation_deg, range_m
        source_x, source_y, source_height : source position (metres)
        flux_gs : emission rate (g/s)
        n_steps : number of integration steps per beam

        Returns
        -------
        np.ndarray, shape (n_beams,)
        """
        pics = np.zeros(len(beams_df))

        for i, row in beams_df.iterrows():
            az_rad = np.radians(row["azimuth_deg"])
            el_rad = np.radians(row["elevation_deg"])

            bx = np.cos(el_rad) * np.sin(az_rad)
            by = np.cos(el_rad) * np.cos(az_rad)
            bz = np.sin(el_rad)

            ranges = np.linspace(0, row["range_m"], n_steps)
            dr = ranges[1] - ranges[0]

            xr = self.lidar_pos[0] + ranges * bx
            yr = self.lidar_pos[1] + ranges * by
            zr = self.lidar_pos[2] + ranges * bz

            conc = self.concentration(xr, yr, zr,
                                      source_x, source_y, source_height, flux_gs)
            pics[i] = np.trapezoid(conc, dx=dr)

        return pics

    def residuals(
        self,
        params: np.ndarray,
        beams_df: pd.DataFrame,
        observed_pics: np.ndarray,
        source_height: float = 0.5,
    ) -> float:
        """Least-squares cost for optimiser: sum((predicted - observed)²)."""
        sx, sy, flux = params
        if flux <= 0:
            return 1e12
        predicted = self.pic_for_beams(beams_df, sx, sy, source_height, flux)
        return float(np.sum((predicted - observed_pics)**2))


# ---------------------------------------------------------------------------
# Single-source inversion
# ---------------------------------------------------------------------------

def fit_single_source(
    beams_df: pd.DataFrame,
    model: GaussianPlumeModel,
    x_bounds: tuple = (-100, 200),
    y_bounds: tuple = (-100, 200),
    flux_bounds: tuple = (0.1, 50.0),
    source_height: float = 0.5,
    n_restarts: int = 8,
    seed: int = 42,
) -> dict:
    """
    Fit a single Gaussian plume source to observed PIC measurements.

    Uses multi-start Nelder-Mead optimisation to avoid local minima.

    Returns
    -------
    dict with keys: x_m, y_m, flux_gs, residual, n_restarts_used
    """
    observed = beams_df["pic_ppm_m"].values
    rng = np.random.default_rng(seed)

    best_result = None
    best_cost = np.inf

    for _ in range(n_restarts):
        x0 = [
            rng.uniform(*x_bounds),
            rng.uniform(*y_bounds),
            rng.uniform(*flux_bounds),
        ]
        bounds = [x_bounds, y_bounds, flux_bounds]

        result = minimize(
            model.residuals,
            x0,
            args=(beams_df, observed, source_height),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 500, "ftol": 1e-9},
        )

        if result.fun < best_cost:
            best_cost = result.fun
            best_result = result

    sx, sy, flux = best_result.x
    logger.info(
        "Inversion result: x=%.1f m, y=%.1f m, flux=%.2f g/s, residual=%.4f",
        sx, sy, flux, best_cost
    )

    return {
        "x_m": sx,
        "y_m": sy,
        "flux_gs": flux,
        "residual": best_cost,
        "n_restarts_used": n_restarts,
    }


# ---------------------------------------------------------------------------
# Bootstrap uncertainty quantification
# ---------------------------------------------------------------------------

def bootstrap_inversion(
    beams_df: pd.DataFrame,
    model: GaussianPlumeModel,
    n_bootstrap: int = 200,
    ci: float = 0.95,
    seed: int = 99,
) -> dict:
    """
    Estimate uncertainty in source position and flux via bootstrap resampling.

    Returns
    -------
    dict with point estimate and confidence intervals for x, y, flux.
    """
    rng = np.random.default_rng(seed)
    n = len(beams_df)
    results = []

    for i in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        sample = beams_df.iloc[idx].reset_index(drop=True)
        try:
            r = fit_single_source(sample, model, n_restarts=3, seed=int(rng.integers(1e6)))
            results.append(r)
        except Exception:
            continue

    xs = np.array([r["x_m"] for r in results])
    ys = np.array([r["y_m"] for r in results])
    fluxes = np.array([r["flux_gs"] for r in results])

    alpha = (1 - ci) / 2
    lo, hi = alpha * 100, (1 - alpha) * 100

    point = fit_single_source(beams_df, model)

    return {
        "x_m": point["x_m"],
        "y_m": point["y_m"],
        "flux_gs": point["flux_gs"],
        "x_ci": (float(np.percentile(xs, lo)), float(np.percentile(xs, hi))),
        "y_ci": (float(np.percentile(ys, lo)), float(np.percentile(ys, hi))),
        "flux_ci": (float(np.percentile(fluxes, lo)), float(np.percentile(fluxes, hi))),
        "n_bootstrap": len(results),
    }
