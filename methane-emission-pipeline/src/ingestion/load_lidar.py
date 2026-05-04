"""
src/ingestion/load_lidar.py
---------------------------
Lidar data ingestion, schema validation, and synthetic scene generation.

A real QLM instrument produces a NetCDF or CSV export of path-integrated
concentration (PIC) values, one row per beam, with columns:
    beam_id, azimuth_deg, elevation_deg, range_m, pic_ppm_m, timestamp_utc

This module handles:
  1. Loading real instrument files with strict schema validation.
  2. Generating synthetic scenes for algorithm development and testing.
  3. Exporting validated DataFrames to a canonical Parquet format used
     downstream by the preprocessing stage.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

LIDAR_SCHEMA = {
    "beam_id": "int64",
    "azimuth_deg": "float64",
    "elevation_deg": "float64",
    "range_m": "float64",
    "pic_ppm_m": "float64",
    "timestamp_utc": "datetime64[ns]",
}

REQUIRED_COLUMNS = list(LIDAR_SCHEMA.keys())


# ---------------------------------------------------------------------------
# Dataclass for scene configuration
# ---------------------------------------------------------------------------

@dataclass
class SceneConfig:
    """Parameters for a synthetic Lidar measurement scene."""

    # Lidar instrument position (metres, local ENU frame)
    lidar_x: float = 0.0
    lidar_y: float = 0.0
    lidar_height_m: float = 1.5

    # Beam geometry
    n_beams: int = 72                   # number of azimuth angles
    azimuth_range: tuple = (0.0, 360.0) # degrees
    elevation_deg: float = 5.0          # single elevation for simplicity
    max_range_m: float = 200.0

    # Wind
    wind_speed_ms: float = 3.0          # m/s
    wind_direction_deg: float = 270.0   # meteorological convention (from west)
    stability_class: str = "D"          # Pasquill-Gifford A-F

    # Sources: list of (x_m, y_m, height_m, flux_gs) tuples
    sources: list = field(default_factory=lambda: [
        (50.0, 10.0, 0.5, 5.0),
        (80.0, -20.0, 0.5, 2.5),
    ])

    # Noise
    noise_ppm_m: float = 0.5            # Gaussian noise std on PIC
    seed: int = 42


# ---------------------------------------------------------------------------
# Gaussian plume forward model (kept here for synthetic generation;
# the full model lives in src/modelling/dispersion.py)
# ---------------------------------------------------------------------------

# Pasquill-Gifford dispersion coefficients (σy = a * x^b, σz = c * x^d)
# Values from Seinfeld & Pandis Table 18.2 (simplified for class D)
_PG_COEFFS = {
    "A": dict(ay=0.22, by=0.894, az=0.20, bz=0.894),
    "B": dict(ay=0.16, by=0.894, az=0.12, bz=0.894),
    "C": dict(ay=0.11, by=0.894, az=0.08, bz=0.894),
    "D": dict(ay=0.08, by=0.894, az=0.06, bz=0.894),
    "E": dict(ay=0.06, by=0.894, az=0.03, bz=0.894),
    "F": dict(ay=0.04, by=0.894, az=0.016, bz=0.894),
}


def _sigma(x_m: np.ndarray, coeff_a: float, coeff_b: float) -> np.ndarray:
    """Dispersion width (metres) at downwind distance x_m."""
    x_m = np.maximum(x_m, 1e-3)  # avoid log(0)
    return coeff_a * x_m ** coeff_b


def gaussian_plume_concentration(
    xr: np.ndarray,
    yr: np.ndarray,
    zr: np.ndarray,
    source_x: float,
    source_y: float,
    source_height: float,
    flux_gs: float,
    wind_speed: float,
    wind_dir_deg: float,
    stability: str = "D",
) -> np.ndarray:
    """
    Compute methane concentration (ppm) at receptor points (xr, yr, zr).

    Parameters
    ----------
    xr, yr, zr : array-like
        Receptor positions in metres (ENU frame).
    source_x, source_y, source_height : float
        Source position.
    flux_gs : float
        Emission rate in g/s.
    wind_speed : float
        Wind speed in m/s.
    wind_dir_deg : float
        Meteorological wind direction (degrees from north, clockwise).
    stability : str
        Pasquill-Gifford stability class.

    Returns
    -------
    np.ndarray
        Concentration in ppm (parts per million by volume).
    """
    c = _PG_COEFFS[stability.upper()]

    # Rotate to wind-aligned frame
    wind_rad = np.radians(270.0 - wind_dir_deg)  # convert met to math convention
    cos_w, sin_w = np.cos(wind_rad), np.sin(wind_rad)

    dx = xr - source_x
    dy = yr - source_y

    x_wind = dx * cos_w + dy * sin_w   # downwind distance
    y_wind = -dx * sin_w + dy * cos_w  # crosswind distance

    # Only receptors downwind contribute
    downwind_mask = x_wind > 0

    conc = np.zeros_like(xr, dtype=float)

    if not np.any(downwind_mask):
        return conc

    xw = x_wind[downwind_mask]
    yw = y_wind[downwind_mask]
    zw = zr[downwind_mask]

    sigma_y = _sigma(xw, c["ay"], c["by"])
    sigma_z = _sigma(xw, c["az"], c["bz"])

    # Gaussian plume formula (reflection at ground)
    # Units: Q in g/s, u in m/s → concentration in g/m³
    # Convert to ppm: 1 g/m³ CH4 = 1e6 / 16.04 * 22.4 / 1000 ppm ≈ 1397 ppm at STP
    g_per_m3_to_ppm = 1e6 / (16.04 / 22.4)  # ~1397 ppm / (g/m³)

    term_y = np.exp(-yw**2 / (2 * sigma_y**2))
    term_z_direct = np.exp(-(zw - source_height)**2 / (2 * sigma_z**2))
    term_z_reflect = np.exp(-(zw + source_height)**2 / (2 * sigma_z**2))

    conc_gm3 = (
        flux_gs / (2 * np.pi * wind_speed * sigma_y * sigma_z)
        * term_y
        * (term_z_direct + term_z_reflect)
    )

    conc[downwind_mask] = conc_gm3 * g_per_m3_to_ppm

    return conc


# ---------------------------------------------------------------------------
# PIC integration along a beam
# ---------------------------------------------------------------------------

def integrate_pic_along_beam(
    lidar_pos: np.ndarray,
    azimuth_deg: float,
    elevation_deg: float,
    max_range_m: float,
    sources: list,
    wind_speed: float,
    wind_dir_deg: float,
    stability: str,
    n_integration_steps: int = 200,
) -> float:
    """
    Numerically integrate concentration along a single Lidar beam to get PIC.

    Returns PIC in ppm·m.
    """
    az_rad = np.radians(azimuth_deg)
    el_rad = np.radians(elevation_deg)

    # Unit vector along beam
    bx = np.cos(el_rad) * np.sin(az_rad)
    by = np.cos(el_rad) * np.cos(az_rad)
    bz = np.sin(el_rad)

    ranges = np.linspace(0, max_range_m, n_integration_steps)
    dr = ranges[1] - ranges[0]

    xr = lidar_pos[0] + ranges * bx
    yr = lidar_pos[1] + ranges * by
    zr = lidar_pos[2] + ranges * bz

    total_conc = np.zeros(n_integration_steps)

    for (sx, sy, sh, flux) in sources:
        total_conc += gaussian_plume_concentration(
            xr, yr, zr,
            source_x=sx, source_y=sy, source_height=sh,
            flux_gs=flux,
            wind_speed=wind_speed,
            wind_dir_deg=wind_dir_deg,
            stability=stability,
        )

    # Trapezoidal integration
    pic = np.trapezoid(total_conc, dx=dr)
    return float(pic)


# ---------------------------------------------------------------------------
# Synthetic scene generator
# ---------------------------------------------------------------------------

def generate_synthetic_scene(config: SceneConfig) -> pd.DataFrame:
    """
    Generate a DataFrame of synthetic Lidar PIC measurements for a scene.

    Returns a DataFrame conforming to LIDAR_SCHEMA.
    """
    rng = np.random.default_rng(config.seed)

    azimuths = np.linspace(
        config.azimuth_range[0],
        config.azimuth_range[1],
        config.n_beams,
        endpoint=False,
    )

    lidar_pos = np.array([config.lidar_x, config.lidar_y, config.lidar_height_m])

    records = []
    logger.info("Generating %d synthetic beams …", config.n_beams)

    for beam_id, az in enumerate(azimuths):
        pic_clean = integrate_pic_along_beam(
            lidar_pos=lidar_pos,
            azimuth_deg=az,
            elevation_deg=config.elevation_deg,
            max_range_m=config.max_range_m,
            sources=config.sources,
            wind_speed=config.wind_speed_ms,
            wind_dir_deg=config.wind_direction_deg,
            stability=config.stability_class,
        )
        noise = rng.normal(0, config.noise_ppm_m)
        pic_noisy = max(0.0, pic_clean + noise)

        records.append({
            "beam_id": beam_id,
            "azimuth_deg": az,
            "elevation_deg": config.elevation_deg,
            "range_m": config.max_range_m,
            "pic_ppm_m": pic_noisy,
            "timestamp_utc": pd.Timestamp("2024-06-01 12:00:00") + pd.Timedelta(seconds=beam_id),
        })

    df = pd.DataFrame(records)
    df = df.astype({k: v for k, v in LIDAR_SCHEMA.items() if k != "timestamp_utc"})
    logger.info("Scene generated: %d beams, peak PIC = %.2f ppm·m", len(df), df["pic_ppm_m"].max())
    return df


# ---------------------------------------------------------------------------
# Loader for real instrument files
# ---------------------------------------------------------------------------

def load_lidar_csv(filepath: str | Path) -> pd.DataFrame:
    """
    Load a QLM instrument CSV export and validate schema.

    Raises
    ------
    ValueError
        If required columns are missing or data fails range checks.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path, parse_dates=["timestamp_utc"])

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Range validation
    assert df["azimuth_deg"].between(0, 360).all(), "azimuth_deg out of range"
    assert df["elevation_deg"].between(-90, 90).all(), "elevation_deg out of range"
    assert (df["pic_ppm_m"] >= 0).all(), "negative PIC values detected"
    assert (df["range_m"] > 0).all(), "non-positive range values detected"

    logger.info("Loaded %d beams from %s", len(df), path.name)
    return df[REQUIRED_COLUMNS]


def save_parquet(df: pd.DataFrame, output_dir: str | Path, name: str = "lidar_scene") -> Path:
    """Save validated DataFrame to Parquet for downstream pipeline stages."""
    out = Path(output_dir) / f"{name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    logger.info("Saved to %s", out)
    return out


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Lidar data loader / synthetic generator")
    parser.add_argument("--generate-synthetic", action="store_true",
                        help="Generate a synthetic Lidar scene")
    parser.add_argument("--n-sources", type=int, default=2)
    parser.add_argument("--n-beams", type=int, default=72)
    parser.add_argument("--output-dir", default="data/synthetic")
    parser.add_argument("--input-csv", default=None,
                        help="Load a real instrument CSV instead")
    args = parser.parse_args()

    if args.generate_synthetic:
        config = SceneConfig(n_beams=args.n_beams)
        if args.n_sources == 1:
            config.sources = [(50.0, 0.0, 0.5, 5.0)]
        elif args.n_sources >= 3:
            config.sources = [
                (50.0, 10.0, 0.5, 5.0),
                (80.0, -20.0, 0.5, 2.5),
                (35.0, -5.0, 0.5, 1.5),
            ]
        df = generate_synthetic_scene(config)
        save_parquet(df, args.output_dir, name=f"synthetic_{args.n_sources}sources")
    elif args.input_csv:
        df = load_lidar_csv(args.input_csv)
        save_parquet(df, args.output_dir, name="real_scene")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
