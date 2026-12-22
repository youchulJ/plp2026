# Repeated satellite observations of small floating plastic targets with PlanetScope SuperDove, Sentinel-2, EnMAP, and PRISMA (Plastic Litter Project 2026)

*Manuscript in preparation for submission.*

This repository contains selected analysis code for the Plastic Litter Project 2026 study.

![Drone photograph of the PLP2026 field site with three floating plastic mesh targets in the Gulf of Gera](assets/plp2026-field-site-drone.jpg)

*PLP2026 field site in the Gulf of Gera, Lesvos, Greece, on 29 June 2026. Photo by the Marine Remote Sensing Group, University of the Aegean.*

Field records and photographs are available on the [Plastic Litter Project 2026 website](https://plp.aegean.gr/plastic-litter-project-2026/). Selected study data are planned for Zenodo, subject to permissions.

## Installation

Use Python 3.11 and create a virtual environment:

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\activate` on Windows, then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The listed versions were used in local checks; installation in a fresh environment has not been tested.

## Usage

The scripts require the original input data and project folder structure. Adapt the paths in the scripts for your own data. Source imagery is not included.

```bash
# Compare target and water spectra
python scripts/analysis/compare_target_water_spectra.py

# Run target detection for one acquisition set (1–5)
python scripts/analysis/run_set1_30m_loto_residual_sam_p02.py --set-number 1

# Combine detection results after running all five sets
python scripts/analysis/summarize_set1_to_set5_30m_loto_p02.py

# Calculate shortwave infrared band depth
python scripts/analysis/calculate_swir_band_depth.py
```

These scripts provide selected analysis code rather than a complete processing pipeline.

## Citation

If you use this code in your research, please cite the associated paper. The citation will be updated when publication details are available.

> Manuscript in preparation for submission.

## License

The code is available under the [MIT License](LICENSE). Data and the field-site photograph may be subject to separate terms.
