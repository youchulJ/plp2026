from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from pyproj import Transformer

from plot_4sensor_newdate_pixel_windows import (
    plot_geolocated_rgb,
    shifted_window_polygon,
)


WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = (
    WORKSPACE
    / "DATA/coregistration_test"
    / "s2_20260625_enmap_20260625_prisma_20260624_planet_20260624"
)
S2_L2R = (
    WORKSPACE
    / "DATA/S2/01_20260625/03_acolite_rhorc/02_rhorc_output/01_s2_l2r_rhorc_roi"
    / "S2C_MSI_2026_06_25_09_09_31_T35SMD_L2R.nc"
)
ENMAP_L2R = (
    WORKSPACE
    / "DATA/EnMAP/02_20260625/03_acolite_rhorc/02_rhorc_output/02_product_002_complete_l2r_rhorc"
    / "ENMAP_HSI_2026_06_25_09_36_32_L2R.nc"
)
PRISMA_L2R = (
    WORKSPACE
    / "DATA/PRISMA/01_20260624/03_acolite_rhorc/02_rhorc_output/01_product_001_l2r_rhorc_roi"
    / "PRISMA_2026_06_24_09_12_12_L2R_epsg32635_30m.nc"
)
PLANET_L2R = (
    WORKSPACE
    / "DATA/Planet/01_20260624/03_acolite_rhorc/02_rhorc_output/01_planet_l2r_rhorc"
    / "PlanetScope_2545_2026_06_24_09_05_49_L2R.nc"
)

LOCATIONS = {
    # Confirmed coordinates from the existing 2026-06-25/24 workflow.
    "T1": (26.52445516313816, 39.03884546349079),
    "T2": (26.524586937249342, 39.03933863421824),
    "T3": (26.52492186750675, 39.03965795479451),
    "W01": (26.524342591945945, 39.044273033570704),
}
SENSORS = ("S2", "EnMAP", "PRISMA", "Planet")
SENSOR_DATES = {
    "S2": "2026-06-25",
    "EnMAP": "2026-06-25",
    "PRISMA": "2026-06-24",
    "Planet": "2026-06-24",
}


def sensor_date_label(sensor: str) -> str:
    return f"{sensor} · {SENSOR_DATES[sensor]}"
WINDOW_CONFIGS = {
    # Paper-scale recommended footprint, matching the 2026-06-29/30 workflow.
    # Odd S2/Planet sizes remain geometrically centred on the selected target.
    "01_recommended_50m": {"S2": 5, "EnMAP": 2, "PRISMA": 2, "Planet": 17},
    # Baseline approximately 30 m footprint.
    "02_baseline_30m": {"S2": 3, "EnMAP": 1, "PRISMA": 1, "Planet": 10},
}
WINDOW_FOOTPRINTS = {
    "01_recommended_50m": "about 50-60 m x 50-60 m",
    "02_baseline_30m": "about 30 m x 30 m",
}
SENSOR_COLORS = {
    "S2": "#1f77b4",
    "EnMAP": "#e66101",
    "PRISMA": "#009e73",
    "Planet": "#7b3294",
}
LOCATION_COLORS = {
    "T1": "#d62728",
    "T2": "#ff7f0e",
    "T3": "#9467bd",
    "W01": "#1f4e79",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract and plot four-sensor new-date target/Water rhorc spectra."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    return parser.parse_args()


def rhorc_bands(ds: xr.Dataset) -> list[tuple[int, str]]:
    bands: list[tuple[int, str]] = []
    for name in ds.data_vars:
        if not name.startswith("rhorc_"):
            continue
        try:
            bands.append((int(name.removeprefix("rhorc_")), name))
        except ValueError:
            pass
    return sorted(bands)


def nearest_lonlat(ds: xr.Dataset, lon: float, lat: float) -> tuple[int, int]:
    lon_grid = ds["lon"].values.astype(float)
    lat_grid = ds["lat"].values.astype(float)
    distance = (lon_grid - lon) ** 2 + (lat_grid - lat) ** 2
    return tuple(int(value) for value in np.unravel_index(np.nanargmin(distance), distance.shape))


def shifted_raster_index(path: Path, lon: float, lat: float) -> tuple[int, int]:
    east, north = Transformer.from_crs(4326, 32635, always_xy=True).transform(lon, lat)
    with rasterio.open(path) as src:
        row, col = src.index(east, north)
        if not (0 <= row < src.height and 0 <= col < src.width):
            raise ValueError(f"Coordinate {lon}, {lat} is outside {path}")
    return int(row), int(col)


def window_slices(row: int, col: int, size: int, height: int, width: int) -> tuple[slice, slice]:
    r0 = row - size // 2
    c0 = col - size // 2
    r1 = r0 + size
    c1 = c0 + size
    if r0 < 0 or c0 < 0 or r1 > height or c1 > width:
        raise ValueError(f"{size}x{size} window at {row}, {col} exceeds {height}x{width}")
    return slice(r0, r1), slice(c0, c1)


def extract_at_cells(
    sensor: str,
    l2r: Path,
    cells: dict[str, tuple[int, int]],
    window: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    spectra: list[dict[str, object]] = []
    positions: list[dict[str, object]] = []
    with xr.open_dataset(l2r) as ds:
        height = int(ds.sizes["y"])
        width = int(ds.sizes["x"])
        bands = rhorc_bands(ds)
        for location, (row, col) in cells.items():
            rs, cs = window_slices(row, col, window, height, width)
            matched_lon = float(ds["lon"].isel(y=row, x=col).values)
            matched_lat = float(ds["lat"].isel(y=row, x=col).values)
            requested_lon, requested_lat = LOCATIONS[location]
            positions.append(
                {
                    "sensor": sensor,
                    "location": location,
                    "requested_lon": requested_lon,
                    "requested_lat": requested_lat,
                    "row": row,
                    "col": col,
                    "window": f"{window}x{window}",
                    "matched_lon_original_grid": matched_lon,
                    "matched_lat_original_grid": matched_lat,
                }
            )
            for wavelength, variable in bands:
                values = ds[variable].isel(y=rs, x=cs).values.astype(float)
                finite = values[np.isfinite(values)]
                spectra.append(
                    {
                        "sensor": sensor,
                        "location": location,
                        "wavelength_nm": wavelength,
                        "rhorc_mean": float(np.mean(finite)) if finite.size else np.nan,
                        "rhorc_std": float(np.std(finite)) if finite.size else np.nan,
                        "n_valid": int(finite.size),
                        "row": row,
                        "col": col,
                        "window": f"{window}x{window}",
                    }
                )
    return pd.DataFrame(spectra), pd.DataFrame(positions)


def get_cells(root: Path) -> dict[str, dict[str, tuple[int, int]]]:
    cells: dict[str, dict[str, tuple[int, int]]] = {sensor: {} for sensor in SENSORS}
    with xr.open_dataset(S2_L2R) as ds:
        for name, (lon, lat) in LOCATIONS.items():
            cells["S2"][name] = nearest_lonlat(ds, lon, lat)

    enmap_info = json.loads(
        (root / "01_s2_reference_coregistration/01_enmap_to_s2_verified_ws128/arosics_coreg_info.json").read_text(
            encoding="utf-8"
        )
    )
    # Select EnMAP from the AROSICS-corrected grid.  The written GeoTIFF origin
    # is the authoritative applied offset; using the legacy row/column list
    # would leave the corrected EnMAP centres roughly one pixel away.
    original_map = enmap_info["original map info"]
    updated_map = enmap_info["updated map info"]
    dx = float(updated_map[3]) - float(original_map[3])
    dy = float(updated_map[4]) - float(original_map[4])
    with xr.open_dataset(ENMAP_L2R) as ds:
        for name, (lon, lat) in LOCATIONS.items():
            cells["EnMAP"][name] = nearest_lonlat(ds, lon - dx, lat - dy)

    prisma_shifted = root / "01_s2_reference_coregistration/02_prisma_to_s2_verified_ws256/prisma_rhorc_665_shifted_to_s2.tif"
    planet_shifted = root / "01_s2_reference_coregistration/03_planet_to_s2_verified_ws256/planet_rhorc_red_shifted_to_s2.tif"
    for name, (lon, lat) in LOCATIONS.items():
        cells["PRISMA"][name] = shifted_raster_index(prisma_shifted, lon, lat)
        cells["Planet"][name] = shifted_raster_index(planet_shifted, lon, lat)
    return cells


def add_hyperspectral_cautions(ax: plt.Axes, sensor: str) -> None:
    if sensor == "EnMAP":
        ax.axvspan(900, 1000, color="0.75", alpha=0.25, lw=0)
    if sensor in {"EnMAP", "PRISMA"}:
        ax.axvspan(1350, 1500, color="0.75", alpha=0.25, lw=0)
        ax.axvspan(1800, 2050, color="0.75", alpha=0.25, lw=0)


def add_publication_exclusions(ax: plt.Axes, sensor: str | None = None) -> None:
    """Match the exclusion styling used in the supplied reference figures."""
    if sensor in {None, "EnMAP"}:
        ax.axvspan(900, 1000, facecolor="#f2c66d", alpha=0.13, lw=0, zorder=0)
    if sensor in {None, "EnMAP", "PRISMA"}:
        for left, right in ((1350, 1500), (1800, 2050)):
            ax.axvspan(
                left,
                right,
                facecolor="#d9d9d9",
                edgecolor="#bdbdbd",
                hatch="///",
                alpha=0.22,
                linewidth=0.0,
                zorder=0,
            )


def publication_axis_style(ax: plt.Axes) -> None:
    ax.grid(True, color="#b8b8b8", alpha=0.30, linewidth=0.55)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(0.8)
    ax.tick_params(labelsize=8.5, width=0.7, colors="#222222")


def plot_reference_style_matrix(
    spectra: pd.DataFrame, output: Path, windows: dict[str, int]
) -> None:
    """Reference style 1: target rows by sensor columns."""
    targets = ("T1", "T2", "T3")
    fig, axes = plt.subplots(3, 4, figsize=(19.2, 11.0), constrained_layout=False)

    sensor_limits: dict[str, tuple[float, float]] = {}
    for sensor in SENSORS:
        values = spectra[
            spectra.sensor.eq(sensor) & spectra.location.isin((*targets, "W01"))
        ].rhorc_mean.to_numpy(float)
        finite = values[np.isfinite(values)]
        low = min(0.0, float(np.min(finite)) * 0.92)
        high = float(np.max(finite)) * 1.08
        sensor_limits[sensor] = (low, high)

    for row_index, location in enumerate(targets):
        for col_index, sensor in enumerate(SENSORS):
            ax = axes[row_index, col_index]
            subset = spectra[spectra.sensor.eq(sensor)]
            target = subset[subset.location.eq(location)].sort_values("wavelength_nm")
            water = subset[subset.location.eq("W01")].sort_values("wavelength_nm")
            if sensor == "S2":
                target = target[target.wavelength_nm.le(900)]
                water = water[water.wavelength_nm.le(900)]
            marker = "o" if sensor == "S2" else "s" if sensor == "Planet" else None
            markevery = 1 if sensor in {"S2", "Planet"} else None

            add_publication_exclusions(ax, sensor)
            ax.plot(
                target.wavelength_nm,
                target.rhorc_mean,
                color=SENSOR_COLORS[sensor],
                linewidth=1.65,
                marker=marker,
                markersize=3.0,
                markevery=markevery,
                label="Target",
                zorder=3,
            )
            ax.plot(
                water.wavelength_nm,
                water.rhorc_mean,
                color=SENSOR_COLORS[sensor],
                linewidth=1.35,
                linestyle="--",
                marker=marker,
                markersize=2.5,
                markevery=markevery,
                alpha=0.82,
                label="Water",
                zorder=3,
            )
            ax.set_xlim(400, 900 if sensor in {"S2", "Planet"} else 2400)
            ax.set_ylim(*sensor_limits[sensor])
            ax.set_title(
                f"Target {row_index + 1:02d} · {sensor_date_label(sensor)} "
                f"({windows[sensor]}×{windows[sensor]})",
                fontsize=11.5,
                pad=6,
            )
            if col_index == 0:
                ax.set_ylabel(r"$\rho_{rc}$", fontsize=11)
            if row_index == len(targets) - 1:
                ax.set_xlabel("Wavelength (nm)", fontsize=10)
            if row_index == 0:
                ax.legend(loc="best", fontsize=8, frameon=True)
            publication_axis_style(ax)

    fig.suptitle(
        "Target-wise raw rhorc: Target (solid) and Water (dashed)",
        fontsize=16,
        y=0.995,
    )
    fig.subplots_adjust(
        left=0.055,
        right=0.995,
        bottom=0.065,
        top=0.955,
        wspace=0.23,
        hspace=0.28,
    )
    fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def plot_reference_style_overlay(
    spectra: pd.DataFrame, output: Path, windows: dict[str, int]
) -> None:
    """Reference style 2: all sensors overlaid within each target row."""
    targets = ("T1", "T2", "T3")
    fig, axes = plt.subplots(3, 1, figsize=(17.2, 12.0), sharex=True)

    relevant = spectra[spectra.location.isin((*targets, "W01"))].rhorc_mean.to_numpy(float)
    finite = relevant[np.isfinite(relevant)]
    ylim = (min(0.0, float(np.min(finite)) * 0.92), float(np.max(finite)) * 1.08)

    for row_index, (ax, location) in enumerate(zip(axes, targets)):
        add_publication_exclusions(ax, None)
        for sensor in SENSORS:
            subset = spectra[spectra.sensor.eq(sensor)]
            target = subset[subset.location.eq(location)].sort_values("wavelength_nm")
            water = subset[subset.location.eq("W01")].sort_values("wavelength_nm")
            if sensor == "S2":
                target = target[target.wavelength_nm.le(900)]
                water = water[water.wavelength_nm.le(900)]
            marker = "o" if sensor == "S2" else "s" if sensor == "Planet" else None
            ax.plot(
                target.wavelength_nm,
                target.rhorc_mean,
                color=SENSOR_COLORS[sensor],
                linewidth=1.65,
                marker=marker,
                markersize=3.0,
                label=f"{sensor_date_label(sensor)} target",
                zorder=3,
            )
            ax.plot(
                water.wavelength_nm,
                water.rhorc_mean,
                color=SENSOR_COLORS[sensor],
                linewidth=1.25,
                linestyle="--",
                marker=marker,
                markersize=2.4,
                alpha=0.78,
                label=f"{sensor_date_label(sensor)} Water",
                zorder=3,
            )
        ax.set_xlim(400, 2400)
        ax.set_ylim(*ylim)
        ax.set_ylabel(r"$\rho_{rc}$", fontsize=11)
        ax.set_title(f"Target {row_index + 1:02d}", fontsize=12, pad=5)
        publication_axis_style(ax)

    axes[-1].set_xlabel("Wavelength (nm)", fontsize=11)
    color_handles = [
        Line2D([0], [0], color=SENSOR_COLORS[sensor], lw=2.0, label=sensor_date_label(sensor))
        for sensor in SENSORS
    ]
    style_handles = [
        Line2D([0], [0], color="#333333", lw=1.7, linestyle="-", label="Target"),
        Line2D([0], [0], color="#333333", lw=1.4, linestyle="--", label="Water"),
        Patch(facecolor="#f2c66d", alpha=0.18, label="EnMAP-only caution (900–1000 nm)"),
        Patch(facecolor="#d9d9d9", edgecolor="#bdbdbd", hatch="///", alpha=0.28, label="Common caution"),
    ]
    axes[0].legend(
        handles=color_handles + style_handles,
        loc="upper right",
        ncol=4,
        fontsize=8.3,
        frameon=True,
    )
    fig.suptitle(
        "Target-wise S2, EnMAP, PRISMA and Planet raw rhorc\n"
        f"S2 {windows['S2']}×{windows['S2']} · "
        f"EnMAP {windows['EnMAP']}×{windows['EnMAP']} · "
        f"PRISMA {windows['PRISMA']}×{windows['PRISMA']} · "
        f"Planet {windows['Planet']}×{windows['Planet']}",
        fontsize=16,
        y=0.995,
    )
    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.06, top=0.925, hspace=0.15)
    fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def target_minus_water_series(
    spectra: pd.DataFrame, sensor: str, location: str
) -> pd.DataFrame:
    subset = spectra[spectra.sensor.eq(sensor)]
    target = subset[subset.location.eq(location)][
        ["wavelength_nm", "rhorc_mean"]
    ].rename(columns={"rhorc_mean": "target"})
    water = subset[subset.location.eq("W01")][
        ["wavelength_nm", "rhorc_mean"]
    ].rename(columns={"rhorc_mean": "water"})
    result = target.merge(water, on="wavelength_nm", validate="one_to_one")
    if sensor == "S2":
        result = result[result.wavelength_nm.le(900)]
    result["delta_rhorc"] = result["target"] - result["water"]
    return result.sort_values("wavelength_nm")


def plot_reference_style_subtraction_combined(
    spectra: pd.DataFrame, output: Path, windows: dict[str, int]
) -> None:
    """Combined reference layout: target-wise and sensor-wise subtraction."""
    targets = ("T1", "T2", "T3")
    target_colors = {"T1": "#d62728", "T2": "#1f77b4", "T3": "#2ca02c"}
    target_markers = {"T1": "o", "T2": "v", "T3": "s"}

    series: dict[tuple[str, str], pd.DataFrame] = {
        (sensor, location): target_minus_water_series(spectra, sensor, location)
        for sensor in SENSORS
        for location in targets
    }
    all_delta = np.concatenate(
        [frame.delta_rhorc.to_numpy(float) for frame in series.values()]
    )
    finite = all_delta[np.isfinite(all_delta)]
    ymin = min(0.0, float(np.min(finite)) * 1.10)
    ymax = max(0.0, float(np.max(finite)) * 1.10)
    padding = max((ymax - ymin) * 0.04, 0.001)
    ylim = (ymin - padding if ymin < 0 else 0.0, ymax + padding)

    fig = plt.figure(figsize=(21.0, 14.2))
    grid = fig.add_gridspec(
        12,
        2,
        left=0.050,
        right=0.995,
        bottom=0.060,
        top=0.895,
        wspace=0.085,
        hspace=1.35,
        width_ratios=(1.05, 1.0),
    )
    target_axes = [fig.add_subplot(grid[row * 4 : (row + 1) * 4, 0]) for row in range(3)]
    sensor_axes = [fig.add_subplot(grid[row * 3 : (row + 1) * 3, 1]) for row in range(4)]

    for row_index, (ax, location) in enumerate(zip(target_axes, targets)):
        add_publication_exclusions(ax, None)
        for sensor in SENSORS:
            frame = series[(sensor, location)]
            marker = "o" if sensor == "S2" else "s" if sensor == "Planet" else None
            ax.plot(
                frame.wavelength_nm,
                frame.delta_rhorc,
                color=SENSOR_COLORS[sensor],
                linewidth=1.55,
                marker=marker,
                markersize=2.8,
                label=sensor_date_label(sensor),
                zorder=3,
            )
        ax.axhline(0, color="#555555", linewidth=0.75, alpha=0.70)
        ax.set_xlim(400, 2400)
        ax.set_ylim(*ylim)
        ax.set_ylabel(r"$\Delta\rho_{rc}$", fontsize=10.5)
        ax.set_title(f"Target {row_index + 1:02d}", fontsize=11, pad=4)
        if row_index == len(targets) - 1:
            ax.set_xlabel("Wavelength (nm)", fontsize=10)
        publication_axis_style(ax)

    left_handles = [
        Line2D([0], [0], color=SENSOR_COLORS[sensor], lw=1.8, label=sensor_date_label(sensor))
        for sensor in SENSORS
    ] + [
        Patch(facecolor="#f2c66d", alpha=0.18, label="EnMAP-only caution"),
        Patch(facecolor="#d9d9d9", edgecolor="#bdbdbd", hatch="///", alpha=0.28, label="Common caution"),
    ]
    target_axes[0].legend(
        handles=left_handles,
        loc="upper right",
        ncol=3,
        fontsize=7.7,
        frameon=True,
    )

    for row_index, (ax, sensor) in enumerate(zip(sensor_axes, SENSORS)):
        add_publication_exclusions(ax, sensor)
        for location in targets:
            frame = series[(sensor, location)]
            ax.plot(
                frame.wavelength_nm,
                frame.delta_rhorc,
                color=target_colors[location],
                linewidth=1.45,
                marker=target_markers[location],
                markersize=2.7,
                label=f"Target {int(location[-1]):02d}",
                zorder=3,
            )
        ax.axhline(0, color="#555555", linewidth=0.75, alpha=0.70)
        ax.set_xlim(400, 900 if sensor in {"S2", "Planet"} else 2400)
        ax.set_ylim(*ylim)
        ax.set_ylabel(r"$\Delta\rho_{rc}$", fontsize=10.0)
        ax.set_title(sensor_date_label(sensor), fontsize=11, pad=3)
        if row_index == len(SENSORS) - 1:
            ax.set_xlabel("Wavelength (nm)", fontsize=10)
        publication_axis_style(ax)

    sensor_axes[0].legend(loc="upper right", ncol=3, fontsize=7.8, frameon=True)

    window_text = (
        f"S2 {windows['S2']}×{windows['S2']} · "
        f"EnMAP {windows['EnMAP']}×{windows['EnMAP']} · "
        f"PRISMA {windows['PRISMA']}×{windows['PRISMA']} · "
        f"Planet {windows['Planet']}×{windows['Planet']}"
    )
    fig.text(
        0.285,
        0.965,
        "Target-wise four-sensor Target-minus-Water rhorc\n" + window_text,
        ha="center",
        va="top",
        fontsize=14,
    )
    fig.text(
        0.765,
        0.965,
        "Sensor-wise Target 01, 02 and 03 Target-minus-Water rhorc\n" + window_text,
        ha="center",
        va="top",
        fontsize=14,
    )
    fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def plot_by_sensor(
    spectra: pd.DataFrame, output: Path, delta: bool, windows: dict[str, int]
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for ax, sensor in zip(axes.ravel(), SENSORS):
        subset = spectra[spectra.sensor.eq(sensor)]
        for location in ("T1", "T2", "T3"):
            target = subset[subset.location.eq(location)].sort_values("wavelength_nm")
            x = target.wavelength_nm.to_numpy(float)
            y = target.rhorc_mean.to_numpy(float)
            if delta:
                water = subset[subset.location.eq("W01")].sort_values("wavelength_nm")
                y = y - water.rhorc_mean.to_numpy(float)
                label = f"{location} - Water"
            else:
                label = location
            ax.plot(x, y, "o-" if sensor in {"S2", "Planet"} else "-", ms=3, lw=1.4, color=LOCATION_COLORS[location], label=label)
        if not delta:
            water = subset[subset.location.eq("W01")].sort_values("wavelength_nm")
            ax.plot(water.wavelength_nm, water.rhorc_mean, "--", lw=1.8, color=LOCATION_COLORS["W01"], label="Water")
        ax.axhline(0, color="0.3", lw=0.7, alpha=0.6) if delta else None
        add_hyperspectral_cautions(ax, sensor)
        ax.set_xlim(400, 900 if sensor in {"S2", "Planet"} else 2400)
        ax.set_title(f"{sensor_date_label(sensor)} · {windows[sensor]}x{windows[sensor]}")
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Target - Water rhorc" if delta else "rhorc reflectance")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, ncol=2)
    fig.suptitle("Target minus Water rhorc by sensor" if delta else "Target and Water rhorc by sensor", fontsize=15)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_by_target(
    spectra: pd.DataFrame, output: Path, delta: bool, windows: dict[str, int]
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    for ax, location in zip(axes, ("T1", "T2", "T3")):
        for sensor in SENSORS:
            subset = spectra[spectra.sensor.eq(sensor)]
            target = subset[subset.location.eq(location)].sort_values("wavelength_nm")
            water = subset[subset.location.eq("W01")].sort_values("wavelength_nm")
            x = target.wavelength_nm.to_numpy(float)
            y = target.rhorc_mean.to_numpy(float)
            style = "o-" if sensor in {"S2", "Planet"} else "-"
            if delta:
                y = y - water.rhorc_mean.to_numpy(float)
                ax.plot(x, y, style, ms=3, lw=1.35, color=SENSOR_COLORS[sensor], label=sensor_date_label(sensor))
            else:
                ax.plot(x, y, style, ms=3, lw=1.35, color=SENSOR_COLORS[sensor], label=f"{sensor_date_label(sensor)} target")
                ax.plot(water.wavelength_nm, water.rhorc_mean, "--", lw=1.0, color=SENSOR_COLORS[sensor], alpha=0.65, label=f"{sensor_date_label(sensor)} Water")
        if delta:
            ax.axhline(0, color="0.3", lw=0.7, alpha=0.6)
        ax.set_xlim(400, 2400)
        ax.set_title(location)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Target - Water rhorc" if delta else "rhorc reflectance")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle("Four-sensor Target minus Water rhorc" if delta else "Four-sensor Target and Water rhorc", fontsize=15)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_delta_table(spectra: pd.DataFrame, output: Path) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for sensor in SENSORS:
        subset = spectra[spectra.sensor.eq(sensor)]
        water = subset[subset.location.eq("W01")][["wavelength_nm", "rhorc_mean"]].rename(columns={"rhorc_mean": "water_rhorc"})
        for location in ("T1", "T2", "T3"):
            target = subset[subset.location.eq(location)][["wavelength_nm", "rhorc_mean"]].rename(columns={"rhorc_mean": "target_rhorc"})
            merged = target.merge(water, on="wavelength_nm", validate="one_to_one")
            merged.insert(0, "location", location)
            merged.insert(0, "sensor", sensor)
            merged["target_minus_w01_rhorc"] = merged.target_rhorc - merged.water_rhorc
            rows.append(merged)
    result = pd.concat(rows, ignore_index=True)
    result.to_csv(output, index=False)
    return result


def plot_planet_location_map(
    cells: dict[str, tuple[int, int]],
    output: Path,
    windows: dict[str, int],
    footprint_label: str,
    shifted_path: Path,
) -> None:
    with xr.open_dataset(PLANET_L2R) as ds:
        raw = np.dstack(
            [
                ds["rhorc_666"].values.astype(float),
                ds["rhorc_566"].values.astype(float),
                ds["rhorc_492"].values.astype(float),
            ]
        )
    rgb = np.zeros_like(raw, dtype=float)
    for channel in range(3):
        values = raw[:, :, channel]
        low, high = np.nanpercentile(values, (2, 98))
        rgb[:, :, channel] = np.clip((values - low) / (high - low), 0, 1)
    fig, ax = plt.subplots(figsize=(7.2, 10), constrained_layout=True)
    view = (26.5225, 26.5267, 39.0378, 39.0450)
    with rasterio.open(shifted_path) as src:
        rows, cols = np.indices((src.height, src.width), dtype=float)
        x = src.transform.c + (cols + 0.5) * src.transform.a + (rows + 0.5) * src.transform.b
        y = src.transform.f + (cols + 0.5) * src.transform.d + (rows + 0.5) * src.transform.e
        transformer = Transformer.from_crs(src.crs, 4326, always_xy=True)
        lon, lat = transformer.transform(x, y)
        lon = np.asarray(lon)
        lat = np.asarray(lat)
        plot_geolocated_rgb(ax, rgb, lon, lat, view)
        for location, (row, col) in cells.items():
            color = LOCATION_COLORS[location]
            center_lon = float(lon[row, col])
            center_lat = float(lat[row, col])
            polygon = shifted_window_polygon(
                src,
                row,
                col,
                windows["Planet"],
                edgecolor=color,
                linewidth=1.5,
            )
            ax.add_patch(polygon)
            ax.scatter(center_lon, center_lat, s=35, marker="+", linewidths=1.7, color=color)
            ax.text(center_lon + 0.00008, center_lat + 0.00005, location, color=color, fontsize=9, fontweight="bold", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.5})
    ax.set_xlim(view[0], view[1])
    ax.set_ylim(view[2], view[3])
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(
        f"S2-reference extraction locations on Planet rhorc RGB · {SENSOR_DATES['Planet']}\n"
        f"Planet windows shown as {windows['Planet']}x{windows['Planet']} "
        f"({footprint_label})"
    )
    ax.grid(True, color="white", alpha=0.35, linewidth=0.5)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    output_root = root / "03_target_water_rhorc_comparison_s2_reference"
    output_root.mkdir(parents=True, exist_ok=True)
    cells = get_cells(root)
    source_paths = {"S2": S2_L2R, "EnMAP": ENMAP_L2R, "PRISMA": PRISMA_L2R, "Planet": PLANET_L2R}
    summary_rows: list[dict[str, object]] = []
    for window_set, windows in WINDOW_CONFIGS.items():
        outdir = output_root / window_set
        outdir.mkdir(parents=True, exist_ok=True)
        spectra_frames: list[pd.DataFrame] = []
        position_frames: list[pd.DataFrame] = []
        for sensor, l2r in source_paths.items():
            spectra, positions = extract_at_cells(
                sensor, l2r, cells[sensor], windows[sensor]
            )
            spectra_frames.append(spectra)
            position_frames.append(positions)
            pixel_size = 3 if sensor == "Planet" else 10 if sensor == "S2" else 30
            summary_rows.append(
                {
                    "window_set": window_set,
                    "sensor": sensor,
                    "window": f"{windows[sensor]}x{windows[sensor]}",
                    "nominal_pixel_size_m": pixel_size,
                    "nominal_footprint_m": windows[sensor] * pixel_size,
                }
            )
        spectra = pd.concat(spectra_frames, ignore_index=True)
        positions = pd.concat(position_frames, ignore_index=True)
        spectra.to_csv(outdir / "all_target_and_w01_rhorc.csv", index=False)
        positions.to_csv(outdir / "coordinates_and_windows_used.csv", index=False)
        save_delta_table(spectra, outdir / "target_minus_w01_rhorc.csv")
        plot_planet_location_map(
            cells["Planet"],
            outdir / "00_extraction_locations_on_planet_rhorc_rgb.png",
            windows,
            WINDOW_FOOTPRINTS[window_set],
            root / "01_s2_reference_coregistration/03_planet_to_s2_verified_ws256/planet_rhorc_red_shifted_to_s2.tif",
        )
        plot_by_sensor(
            spectra,
            outdir / "01_target_and_w01_rhorc_by_sensor.png",
            delta=False,
            windows=windows,
        )
        plot_by_sensor(
            spectra,
            outdir / "02_target_minus_w01_rhorc_by_sensor.png",
            delta=True,
            windows=windows,
        )
        plot_by_target(
            spectra,
            outdir / "03_target_and_w01_rhorc_by_target.png",
            delta=False,
            windows=windows,
        )
        plot_by_target(
            spectra,
            outdir / "04_target_minus_w01_rhorc_by_target.png",
            delta=True,
            windows=windows,
        )
        plot_reference_style_matrix(
            spectra,
            outdir / "05_reference_style_target_sensor_matrix.png",
            windows=windows,
        )
        plot_reference_style_overlay(
            spectra,
            outdir / "06_reference_style_target_overlay.png",
            windows=windows,
        )
        plot_reference_style_subtraction_combined(
            spectra,
            outdir / "07_reference_style_target_minus_w01_combined.png",
            windows=windows,
        )
        print(f"Saved outputs: {outdir}")
    pd.DataFrame(summary_rows).to_csv(output_root / "window_sets_summary.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
