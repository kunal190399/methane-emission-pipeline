"""
src/visualisation/plot_results.py
-----------------------------------
Publication-quality plots for the methane emission pipeline.

Produces:
  1. Polar PIC scan plot — azimuth vs PIC (ppm·m)
  2. Source localisation map — overhead view with true vs predicted source
  3. Concentration field map — 2D Gaussian plume heat map
  4. Residual plot — predicted vs observed PIC
  5. Training metrics plot — RMSE and R² per output
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from matplotlib.colors import LogNorm

logger = logging.getLogger(__name__)

# Consistent colour palette
COLOURS = {
    "lidar": "#2563EB",   # blue
    "source_true": "#16A34A",  # green
    "source_pred": "#DC2626",  # red
    "plume": "#F97316",   # orange
    "neutral": "#6B7280",  # grey
}


def _savefig(fig: plt.Figure, output_path: Optional[str | Path], name: str):
    if output_path:
        out = Path(output_path) / f"{name}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        logger.info("Saved %s", out)


def plot_polar_scan(
    beams_df: pd.DataFrame,
    title: str = "Lidar PIC scan",
    output_path: Optional[str | Path] = None,
) -> plt.Figure:
    """
    Polar plot of PIC measurements vs azimuth angle.

    High-PIC beams indicate the angular sector containing emission sources.
    """
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(7, 7))

    az = np.radians(beams_df["azimuth_deg"].values)
    pics = beams_df["pic_ppm_m"].values

    ax.plot(az, pics, lw=1.2, color=COLOURS["lidar"], alpha=0.8)
    ax.fill(az, pics, alpha=0.15, color=COLOURS["lidar"])

    # Mark peak
    peak_idx = np.argmax(pics)
    ax.plot(az[peak_idx], pics[peak_idx], "o",
            color=COLOURS["source_pred"], ms=8, zorder=5,
            label=f"Peak: {pics[peak_idx]:.2f} ppm·m")

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)  # clockwise (meteorological convention)
    ax.set_title(title, pad=20, fontsize=12)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_rlabel_position(45)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

    _savefig(fig, output_path, "polar_scan")
    return fig


def plot_localisation_map(
    beams_df: pd.DataFrame,
    predicted: dict,
    true_sources: Optional[list] = None,
    lidar_pos: tuple = (0, 0),
    scene_size: float = 150.0,
    output_path: Optional[str | Path] = None,
) -> plt.Figure:
    """
    Top-down map showing Lidar beams, true source(s), and predicted source.

    Parameters
    ----------
    beams_df : scene DataFrame with pic_ppm_m and azimuth_deg
    predicted : dict with x_m, y_m (and optionally x_ci, y_ci for error ellipse)
    true_sources : list of (x, y) tuples
    lidar_pos : (x, y) of instrument
    scene_size : half-width of scene in metres
    """
    fig, ax = plt.subplots(figsize=(8, 8))

    # Draw beams, colour-coded by PIC value
    pics = beams_df["pic_ppm_m"].values
    azimuths_deg = beams_df["azimuth_deg"].values
    ranges = beams_df.get("range_m", pd.Series(np.full(len(beams_df), 200.0))).values

    vmin, vmax = np.percentile(pics, 5), pics.max()
    cmap = plt.cm.YlOrRd

    for az, pic, rng in zip(azimuths_deg, pics, ranges):
        az_rad = np.radians(az)
        bx = np.sin(az_rad)
        by = np.cos(az_rad)
        norm_pic = (pic - vmin) / (vmax - vmin + 1e-9)
        colour = cmap(norm_pic)
        ax.plot(
            [lidar_pos[0], lidar_pos[0] + rng * bx],
            [lidar_pos[1], lidar_pos[1] + rng * by],
            lw=0.6, color=colour, alpha=0.5,
        )

    # Colourbar
    sm = plt.cm.ScalarMappable(cmap=cmap,
                                norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label("PIC (ppm·m)", fontsize=10)

    # True sources
    if true_sources:
        for i, (sx, sy) in enumerate(true_sources):
            ax.plot(sx, sy, "*", ms=16, color=COLOURS["source_true"],
                    zorder=6, label="True source" if i == 0 else None)
            ax.annotate(f"Source {i+1}", (sx, sy), textcoords="offset points",
                        xytext=(8, 8), fontsize=9, color=COLOURS["source_true"])

    # Predicted source
    ax.plot(predicted["x_m"], predicted["y_m"], "^",
            ms=14, color=COLOURS["source_pred"], zorder=6,
            label=f"Predicted (flux={predicted.get('flux_gs', 0):.1f} g/s)")

    # Error ellipse from bootstrap CI
    if "x_ci" in predicted and "y_ci" in predicted:
        w = predicted["x_ci"][1] - predicted["x_ci"][0]
        h = predicted["y_ci"][1] - predicted["y_ci"][0]
        ellipse = Ellipse(
            (predicted["x_m"], predicted["y_m"]),
            width=w, height=h,
            fill=False, edgecolor=COLOURS["source_pred"],
            linestyle="--", linewidth=1.2, alpha=0.7,
        )
        ax.add_patch(ellipse)

    # Lidar instrument
    ax.plot(*lidar_pos, "D", ms=10, color=COLOURS["lidar"],
            zorder=7, label="Lidar")

    ax.set_xlim(-scene_size * 0.3, scene_size)
    ax.set_ylim(-scene_size * 0.6, scene_size * 0.6)
    ax.set_aspect("equal")
    ax.set_xlabel("Easting (m)", fontsize=10)
    ax.set_ylabel("Northing (m)", fontsize=10)
    ax.set_title("Source localisation map", fontsize=12)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3, lw=0.5)

    _savefig(fig, output_path, "localisation_map")
    return fig


def plot_concentration_field(
    model,           # GaussianPlumeModel instance
    source_x: float,
    source_y: float,
    flux_gs: float,
    source_height: float = 0.5,
    z_height: float = 1.5,
    scene_size: float = 150.0,
    resolution: int = 200,
    output_path: Optional[str | Path] = None,
) -> plt.Figure:
    """2D concentration field at height z_height (metres)."""
    xs = np.linspace(-20, scene_size, resolution)
    ys = np.linspace(-scene_size / 2, scene_size / 2, resolution)
    Xg, Yg = np.meshgrid(xs, ys)
    Zg = np.full_like(Xg, z_height)

    C = model.concentration(
        Xg.ravel(), Yg.ravel(), Zg.ravel(),
        source_x, source_y, source_height, flux_gs
    ).reshape(resolution, resolution)

    fig, ax = plt.subplots(figsize=(9, 5))

    vmin_nonzero = C[C > 0].min() if (C > 0).any() else 1e-3
    im = ax.pcolormesh(Xg, Yg, C + 1e-6,
                       norm=LogNorm(vmin=max(vmin_nonzero, 1e-3), vmax=C.max()),
                       cmap="hot_r", shading="auto")

    contours = ax.contour(Xg, Yg, C, levels=6, colors="white",
                          linewidths=0.6, alpha=0.5)
    ax.clabel(contours, inline=True, fontsize=7, fmt="%.1f")

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("CH₄ concentration (ppm)", fontsize=10)

    ax.plot(source_x, source_y, "*", ms=14, color="cyan",
            zorder=6, label="Source")
    ax.plot(0, 0, "D", ms=9, color=COLOURS["lidar"], zorder=6, label="Lidar")

    # Wind arrow
    wind_rad = np.radians(270.0 - model.wind_dir)
    ax.annotate("", xy=(source_x + 20 * np.cos(wind_rad),
                         source_y + 20 * np.sin(wind_rad)),
                xytext=(source_x, source_y),
                arrowprops=dict(arrowstyle="->", color="white", lw=1.5))

    ax.set_xlabel("Easting (m)", fontsize=10)
    ax.set_ylabel("Northing (m)", fontsize=10)
    ax.set_title(f"CH₄ concentration field at z = {z_height} m", fontsize=12)
    ax.legend(fontsize=9)
    ax.set_aspect("equal")

    _savefig(fig, output_path, "concentration_field")
    return fig


def plot_predicted_vs_observed(
    observed: np.ndarray,
    predicted: np.ndarray,
    output_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Scatter plot of predicted vs observed PIC for model diagnostics."""
    fig, ax = plt.subplots(figsize=(6, 6))

    lim = max(observed.max(), predicted.max()) * 1.05
    ax.scatter(observed, predicted, alpha=0.5, s=15,
               color=COLOURS["lidar"], edgecolors="none")
    ax.plot([0, lim], [0, lim], "--", color=COLOURS["neutral"],
            lw=1.0, label="1:1 line")

    residuals = predicted - observed
    rmse = np.sqrt(np.mean(residuals**2))
    ax.text(0.05, 0.93, f"RMSE = {rmse:.3f} ppm·m", transform=ax.transAxes,
            fontsize=10, color=COLOURS["neutral"])

    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Observed PIC (ppm·m)", fontsize=10)
    ax.set_ylabel("Predicted PIC (ppm·m)", fontsize=10)
    ax.set_title("Model fit: predicted vs observed", fontsize=12)
    ax.legend(fontsize=9)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3, lw=0.5)

    _savefig(fig, output_path, "predicted_vs_observed")
    return fig


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Generate pipeline result plots")
    parser.add_argument("--input", default="data/synthetic/preprocessed.parquet")
    parser.add_argument("--output-dir", default="docs/figures")
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    fig1 = plot_polar_scan(df, output_path=args.output_dir)
    plt.show()
