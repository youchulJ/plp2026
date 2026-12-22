# Repeated satellite observations of small floating plastic targets with PlanetScope SuperDove, Sentinel-2, EnMAP, and PRISMA (Plastic Litter Project 2026)

*Manuscript in preparation for submission.*

## Study Overview

This study examines repeated satellite observations of three floating high-density polyethylene (HDPE) mesh targets deployed in the Gulf of Gera, Lesvos, Greece. The targets had nominal areas of 18, 45, and 90 m² and were observed in five near-coincident acquisition sets using PlanetScope SuperDove, Sentinel-2, EnMAP, and PRISMA.

The analysis compares target–water reflectance differences and evaluates target detection using the Spectral Angle Mapper (SAM). For each target, the reference spectrum was derived from the other two targets in the same image, and the detection threshold was based on target-free water locations. The study also compares shortwave infrared spectral features of the targets and nearby water using EnMAP and PRISMA.

The assessment concerns known artificial targets. Distinguishing plastic from other floating materials requires further comparisons and field verification.

![Drone photograph of the PLP2026 field site with three floating plastic mesh targets in the Gulf of Gera](assets/plp2026-field-site-drone.jpg)

*Drone view of the PLP2026 field site and the three floating plastic mesh targets in the Gulf of Gera, Lesvos, Greece, on 29 June 2026. Photo by the Marine Remote Sensing Group, University of the Aegean.*

Field experiment records and photographs are described on the [Plastic Litter Project 2026 website](https://plp.aegean.gr/plastic-litter-project-2026/).

## Repository Contents

- **Available:** Study overview, field-site photograph, and selected analysis code.
- **Planned:** Selected study data on Zenodo, subject to permissions.

## Analysis code

These are the project scripts used for target–water spectral comparison, leave-one-target-out spectral angle mapper (SAM) analysis, and continuum-removed band depth (CRBD). They are shared as a reference to the analysis implementation, not as a standalone pipeline.

- `scripts/analysis/make_set1_to_set4_sensorwise_delta_comparison.py`: assembles and plots target–water differences for Sets 1–5 from previously extracted spectra. Despite its filename, it includes Set 5.
- `scripts/analysis/run_set1_30m_loto_residual_sam_p02.py`: runs the within-image, leave-one-target-out SAM evaluation for a selected set (`--set-number 1` through `5`), using the second percentile of water-control angles. `summarize_set1_to_set5_30m_loto_p02.py` combines the five summaries.
- `scripts/analysis/make_set1_to_set5_shungu_continuum_removal_rhorc.py`: calculates CRBD for EnMAP and PRISMA spectra in Sets 1–5.

The remaining scripts in this directory are dependencies of the SAM analysis. The scripts retain the original project-relative input and output paths and expect the original input data and folder structure. They will require adaptation for another dataset and may write results or figures under `DATA/` when run. They do not include atmospheric correction or all processing steps needed to reproduce the manuscript from original satellite products.

From the project root, after arranging the inputs at the paths specified in the scripts, the entry points are:

```bash
python scripts/analysis/make_set1_to_set4_sensorwise_delta_comparison.py
python scripts/analysis/run_set1_30m_loto_residual_sam_p02.py --set-number 1
python scripts/analysis/summarize_set1_to_set5_30m_loto_p02.py
python scripts/analysis/make_set1_to_set5_shungu_continuum_removal_rhorc.py
```

The SAM command must be run separately for each set before running the summary. The code uses Python, NumPy, pandas, Matplotlib, SciPy, rasterio, pyproj and xarray. Local checks used Python 3.11.15, NumPy 2.4.6, pandas 3.0.3, Matplotlib 3.11.0, SciPy 1.17.1, rasterio 1.4.4, pyproj 3.7.2 and xarray 2026.4.0; this is not a complete environment lockfile. Source imagery is not included; the manuscript describes the data sources. Selected derived data are planned for Zenodo, subject to permission and availability.

## Citation

If you use this code in your research, please cite the associated paper. The manuscript is in preparation; the citation below will be updated when publication details are available.

> Jeong, Y., Garaba, S. P., and Topouzelis, K. *Repeated satellite observations of small floating plastic targets with PlanetScope SuperDove, Sentinel-2, EnMAP, and PRISMA (Plastic Litter Project 2026).* Manuscript in preparation.

## License

The code is available under the [MIT License](LICENSE). The license applies to the code; data and the field-site photograph may be subject to separate terms.
