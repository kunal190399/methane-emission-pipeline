"""
src/processing/preprocess.py
-----------------------------
Preprocessing and noise filtering for Lidar PIC measurements.

Stages:
  1. Outlier detection and removal (IQR + z-score)
  2. Beam-angle normalisation
  3. Rolling median smoothing across azimuth
  4. Background (ambient CH4) subtraction
  5. Feature-ready normalisation (min-max, optional log transform)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.signal import medfilt

logger = logging.getLogger(__name__)

# Approximate global background CH4 concentration (ppm·m for 200 m path)
BACKGROUND_CH4_PPM_M = 0.4 * 200 * 1e-6 * 1e6  # ~0.4 ppm ambient × 200 m path


def remove_outliers(df: pd.DataFrame, column: str = "pic_ppm_m",
                    z_thresh: float = 3.5, iqr_factor: float = 3.0) -> pd.DataFrame:
    """
    Remove outlier PIC measurements using combined z-score and IQR filter.

    Outliers can arise from hard targets (retroreflectors, buildings) or
    instrument glitches. Two independent criteria are applied; a point must
    fail BOTH to be dropped (conservative removal).
    """
    vals = df[column].values

    # Z-score filter
    z_scores = np.abs((vals - np.mean(vals)) / (np.std(vals) + 1e-9))
    z_mask = z_scores > z_thresh

    # IQR filter
    q1, q3 = np.percentile(vals, 25), np.percentile(vals, 75)
    iqr = q3 - q1
    iqr_mask = (vals < q1 - iqr_factor * iqr) | (vals > q3 + iqr_factor * iqr)

    outlier_mask = z_mask & iqr_mask
    n_removed = outlier_mask.sum()

    if n_removed > 0:
        logger.warning("Removed %d outlier beams (%.1f%%)", n_removed,
                       100 * n_removed / len(df))

    return df[~outlier_mask].copy()


def subtract_background(df: pd.DataFrame,
                        background_ppm_m: float = BACKGROUND_CH4_PPM_M,
                        use_percentile: bool = True) -> pd.DataFrame:
    """
    Subtract ambient CH4 background from PIC measurements.

    If use_percentile=True, estimates background from the 5th percentile
    of measurements in the current scene (beams pointing away from sources
    measure only ambient CH4). Otherwise uses the fixed constant.
    """
    df = df.copy()

    if use_percentile:
        background = np.percentile(df["pic_ppm_m"].values, 5)
        logger.info("Estimated scene background: %.4f ppm·m", background)
    else:
        background = background_ppm_m

    df["pic_ppm_m_raw"] = df["pic_ppm_m"]
    df["pic_ppm_m"] = (df["pic_ppm_m"] - background).clip(lower=0.0)
    df["background_ppm_m"] = background

    return df


def smooth_azimuth(df: pd.DataFrame, kernel_size: int = 5) -> pd.DataFrame:
    """
    Apply rolling median filter along the azimuth sequence to reduce shot noise.

    Assumes df is sorted by azimuth_deg (or beam_id).
    """
    df = df.sort_values("azimuth_deg").copy()

    smoothed = medfilt(df["pic_ppm_m"].values, kernel_size=kernel_size)
    df["pic_ppm_m_smooth"] = smoothed

    return df


def compute_beam_vectors(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add Cartesian unit vector components for each beam direction.

    These are used as features in the ML source localisation model.
    """
    df = df.copy()
    az_rad = np.radians(df["azimuth_deg"].values)
    el_rad = np.radians(df["elevation_deg"].values)

    df["beam_dx"] = np.cos(el_rad) * np.sin(az_rad)
    df["beam_dy"] = np.cos(el_rad) * np.cos(az_rad)
    df["beam_dz"] = np.sin(el_rad)

    return df


def normalise_pic(df: pd.DataFrame, log_transform: bool = True) -> pd.DataFrame:
    """
    Normalise PIC values for ML consumption.

    Log transform compresses the dynamic range — useful because PIC values
    span several orders of magnitude depending on proximity to sources.
    """
    df = df.copy()
    pic = df["pic_ppm_m"].values

    if log_transform:
        df["pic_log"] = np.log1p(pic)  # log(1 + pic) safe for pic=0
        mu = df["pic_log"].mean()
        std = df["pic_log"].std() + 1e-9
        df["pic_norm"] = (df["pic_log"] - mu) / std
    else:
        mu = pic.mean()
        std = pic.std() + 1e-9
        df["pic_norm"] = (pic - mu) / std

    df["pic_norm_mean"] = mu
    df["pic_norm_std"] = std

    return df


def run_preprocessing(
    input_path: str | Path,
    output_path: Optional[str | Path] = None,
    outlier_z_thresh: float = 3.5,
    smooth_kernel: int = 5,
    log_transform: bool = True,
) -> pd.DataFrame:
    """
    Run the full preprocessing pipeline on a Parquet file from load_lidar.

    Parameters
    ----------
    input_path : path to input Parquet
    output_path : if given, saves processed DataFrame to this Parquet path
    outlier_z_thresh : z-score threshold for outlier removal
    smooth_kernel : median filter kernel size (must be odd)
    log_transform : whether to log-transform PIC for normalisation

    Returns
    -------
    pd.DataFrame
        Fully preprocessed and feature-enriched DataFrame.
    """
    logger.info("Loading %s", input_path)
    df = pd.read_parquet(input_path)
    logger.info("Input shape: %s", df.shape)

    df = remove_outliers(df, z_thresh=outlier_z_thresh)
    df = subtract_background(df)
    df = smooth_azimuth(df, kernel_size=smooth_kernel)
    df = compute_beam_vectors(df)
    df = normalise_pic(df, log_transform=log_transform)

    logger.info("Preprocessed shape: %s", df.shape)
    logger.info("Peak PIC (background-subtracted): %.3f ppm·m",
                df["pic_ppm_m"].max())

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
        logger.info("Saved preprocessed data to %s", out)

    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess Lidar PIC measurements")
    parser.add_argument("--input", default="data/synthetic/synthetic_2sources.parquet")
    parser.add_argument("--output", default="data/synthetic/preprocessed.parquet")
    args = parser.parse_args()

    run_preprocessing(args.input, args.output)
