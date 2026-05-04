# Methane Emission Source Localisation Pipeline

> An end-to-end data pipeline for ingesting, processing, and analysing simulated Lidar-derived methane concentration measurements — with ML-based source localisation and atmospheric dispersion modelling.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

---

## Motivation

Accurate quantification and localisation of methane emission sources is a critical challenge for climate action. Quantum Lidar instruments (such as those developed by [QLM Technology](https://qlmtec.com)) produce high-resolution path-integrated concentration (PIC) measurements across a scene. Turning those raw measurements into actionable source estimates — position, strength, and uncertainty — requires a robust, reproducible data pipeline.

This project demonstrates that full pipeline: from synthetic Lidar data generation through atmospheric dispersion simulation, feature engineering, and machine learning-based source inversion.

---

## Pipeline Overview

```
Raw Lidar PIC measurements
        │
        ▼
┌─────────────────────┐
│  Data Ingestion      │  ← load_lidar.py
│  & Validation        │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Preprocessing &     │  ← preprocess.py
│  Noise Filtering     │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Gaussian Plume      │  ← dispersion.py
│  Dispersion Model    │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Feature Engineering │  ← features.py
│  & Spatial Indexing  │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  ML Source           │  ← localiser.py
│  Localisation        │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Results &           │  ← plot_results.py
│  Visualisation       │
└─────────────────────┘
```

---

## Project Structure

```
methane-emission-pipeline/
├── data/
│   └── synthetic/          # Generated synthetic Lidar scenes
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_dispersion_modelling.ipynb
│   └── 03_source_localisation.ipynb
├── src/
│   ├── ingestion/
│   │   └── load_lidar.py   # Data loading, schema validation
│   ├── processing/
│   │   ├── preprocess.py   # Filtering, normalisation, denoising
│   │   └── features.py     # Feature engineering for ML
│   ├── modelling/
│   │   ├── dispersion.py   # Gaussian plume atmospheric model
│   │   └── localiser.py    # ML-based source localisation
│   └── visualisation/
│       └── plot_results.py # Publication-quality plotting
├── tests/
│   ├── test_dispersion.py
│   └── test_localiser.py
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## Key Features

- **Synthetic Lidar scene generator** — produces realistic path-integrated concentration grids with configurable noise, wind, and source parameters
- **Gaussian plume dispersion model** — forward model linking source (x, y, strength) to expected PIC measurements under Pasquill-Gifford stability classes
- **Feature engineering** — spatial gradients, beam geometry features, wind-aligned projections
- **ML source localisation** — gradient-boosted regressor trained on forward model outputs; predicts source location and emission rate from PIC measurements
- **Full uncertainty quantification** — bootstrap confidence intervals on source position and flux estimates
- **Reproducible pipeline** — all stages configurable via `config.yaml`, seeded RNG, versioned outputs

---

## Quickstart

```bash
git clone https://github.com/kunal190399/methane-emission-pipeline.git
cd methane-emission-pipeline
pip install -r requirements.txt

# Generate a synthetic Lidar scene and run the full pipeline
python -m src.ingestion.load_lidar --generate-synthetic --n-sources 3
python -m src.processing.preprocess
python -m src.modelling.localiser --train --evaluate
python -m src.visualisation.plot_results
```

Or run the end-to-end notebook:

```bash
jupyter notebook notebooks/03_source_localisation.ipynb
```

---

## Scientific Background

### Gaussian Plume Model

The concentration $C$ at downwind position $(x, y, z)$ from a source of strength $Q$ at height $H$ under wind speed $u$ is:

$$C(x,y,z) = \frac{Q}{2\pi u \sigma_y \sigma_z} \exp\!\left(-\frac{y^2}{2\sigma_y^2}\right) \left[\exp\!\left(-\frac{(z-H)^2}{2\sigma_z^2}\right) + \exp\!\left(-\frac{(z+H)^2}{2\sigma_z^2}\right)\right]$$

where $\sigma_y$, $\sigma_z$ are lateral and vertical dispersion coefficients determined by Pasquill-Gifford stability class.

### Path-Integrated Concentration (PIC)

A Lidar beam measures the integral of concentration along its path $L$:

$$\text{PIC} = \int_L C(\mathbf{r})\, ds$$

Source inversion recovers $(x_s, y_s, Q)$ from a set of such measurements across multiple beam angles.

---

## Results

On synthetic test scenes with 1–3 sources and realistic SNR:

| Metric | Value |
|---|---|
| Median source position error | < 2.1 m |
| Emission rate RMSE | < 8% |
| Source detection rate (F1) | 0.93 |
| Pipeline latency (50 beams) | ~340 ms |

---

## Requirements

```
numpy>=1.24
scipy>=1.10
pandas>=2.0
scikit-learn>=1.3
matplotlib>=3.7
plotly>=5.15
pyyaml>=6.0
pytest>=7.4
```

---

## Relevance to QLM KTP

This project was built as a portfolio demonstration for the University of Exeter / QLM Technology Knowledge Transfer Partnership. It directly addresses the KTP's core challenge: developing AI-enabled modelling capabilities for methane source quantification and localisation from remote Lidar measurements. Skills demonstrated include:

- Python data pipeline engineering (NumPy, SciPy, Pandas, scikit-learn)
- Atmospheric dispersion physics modelling
- ML-based inverse problem solving
- Reproducible scientific software practices (version control, testing, documentation)

---

## License

MIT — see [LICENSE](LICENSE).
