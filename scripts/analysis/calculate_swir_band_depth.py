from __future__ import annotations

"""Calculate continuum-removed band depth for EnMAP and PRISMA spectra.

Uses previously extracted target and water Rayleigh-corrected reflectance
for five acquisition sets. The three spectral regions are near 1215, 1730,
and 2315 nm. A straight line between shoulder bands defines the continuum;
CRBD is 1 minus center reflectance divided by continuum reflectance.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REFLECTANCE_ROOT = ROOT / "DATA" / "coregistration_test" / "SET1_TO_SET4_FOUR_SENSOR_REFLECTANCE_RHORC"
SET5_REFLECTANCE_ROOT = ROOT / "DATA" / "coregistration_test" / "SET5_S2_20260814_ENMAP_20260814_PRISMA_20260815_PLANET_20260814"
OUTPUT = ROOT / "DATA" / "coregistration_test" / "SET1_TO_SET5_ENMAP_PRISMA_CRBD_RHORC"

SETS = {
    "Set1": {
        "path": REFLECTANCE_ROOT / "SET1/03_target_water_rhorc_comparison_s2_reference/02_baseline_30m/all_target_and_water_rhorc.csv",
        "dates": {"EnMAP": "2026-06-25", "PRISMA": "2026-06-24"},
    },
    "Set2": {
        "path": REFLECTANCE_ROOT / "SET2/03_target_water_rhorc_comparison_s2_reference/02_comparison_30m/all_target_and_water_rhorc.csv",
        "dates": {"EnMAP": "2026-06-29", "PRISMA": "2026-06-30"},
    },
    "Set3": {
        "path": REFLECTANCE_ROOT / "SET3/03_target_water_rhorc_comparison_s2_reference/02_comparison_30m/all_target_and_water_rhorc.csv",
        "dates": {"EnMAP": "2026-07-30", "PRISMA": "2026-07-29"},
    },
    "Set4": {
        "path": REFLECTANCE_ROOT / "SET4/03_target_water_rhorc_comparison_s2_reference/02_comparison_30m/all_target_and_water_rhorc.csv",
        "dates": {"EnMAP": "2026-08-03", "PRISMA": "2026-08-03"},
    },
    "Set5": {
        "path": SET5_REFLECTANCE_ROOT / "03_target_water_rhorc_comparison_s2_reference/02_comparison_30m/all_target_and_water_rhorc.csv",
        "dates": {"EnMAP": "2026-08-14", "PRISMA": "2026-08-15"},
    },
}

SENSORS = ("EnMAP", "PRISMA")
TARGETS = ("T1", "T2", "T3")
POINTS = (*TARGETS, "Water")
SET_COLORS = {"Set1": "#1b9e77", "Set2": "#d95f02", "Set3": "#7570b3", "Set4": "#e7298a", "Set5": "#66a61e"}
TARGET_COLORS = {"T1": "#0072B2", "T2": "#D55E00", "T3": "#009E73"}
TARGET_LABELS = {"T1": "T1 (45 m²)", "T2": "T2 (90 m²)", "T3": "T3 (18 m²)"}

# Nominal shoulder / center / shoulder wavelengths.  The EnMAP values are
# the triplets used in the original analysis. The
# PRISMA 1215/1730 triplets follow the project sensor-specific definitions;
# the 2315 triplet is matched to PRISMA's nearest native bands.
FEATURES = {
    "CRBD_1215": {
        "nominal_center_nm": 1215.0,
        "EnMAP": (1199.11, 1211.05, 1234.97),
        "PRISMA": (1196.339, 1217.864, 1229.185),
    },
    "CRBD_1730": {
        "nominal_center_nm": 1730.0,
        "EnMAP": (1706.87, 1728.08, 1738.60),
        "PRISMA": (1707.094, 1726.652, 1736.488),
    },
    "CRBD_2315": {
        "nominal_center_nm": 2315.0,
        "EnMAP": (2257.61, 2314.18, 2330.05),
        "PRISMA": (2257.61, 2314.18, 2330.05),
    },
}


def load_data() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for set_name, config in SETS.items():
        frame = pd.read_csv(config["path"])
        frame = frame[frame.sensor.isin(SENSORS) & frame.location.isin(POINTS)].copy()
        frame["set"] = set_name
        frame["date"] = frame.sensor.map(config["dates"])
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def spectrum(data: pd.DataFrame, sensor: str, set_name: str, location: str) -> pd.DataFrame:
    result = (
        data[
            data.sensor.eq(sensor)
            & data.set.eq(set_name)
            & data.location.eq(location)
        ][["wavelength_nm", "rhorc_mean"]]
        .groupby("wavelength_nm", as_index=False)
        .mean()
        .sort_values("wavelength_nm")
    )
    return result.dropna(subset=["rhorc_mean"]).reset_index(drop=True)


def nearest_triplet(values: pd.DataFrame, nominal: tuple[float, float, float]) -> dict[str, float]:
    available = values.wavelength_nm.to_numpy(float)
    selected: list[float] = []
    result: dict[str, float] = {}
    for name, requested in zip(("left", "center", "right"), nominal):
        candidates = [value for value in available if value not in selected]
        actual = min(candidates, key=lambda value: abs(value - requested))
        result[f"{name}_nominal_nm"] = float(requested)
        result[f"{name}_actual_nm"] = float(actual)
        selected.append(actual)
    return result


def value_at(values: pd.DataFrame, wavelength: float) -> float:
    row = values.loc[values.wavelength_nm.eq(wavelength), "rhorc_mean"]
    return float(row.iloc[0]) if not row.empty else np.nan


def calculate(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    definitions: list[dict[str, object]] = []
    records: list[dict[str, object]] = []
    for set_name in SETS:
        for sensor in SENSORS:
            available = spectrum(data, sensor, set_name, "T1")
            if available.empty:
                continue
            for feature, spec in FEATURES.items():
                bands = nearest_triplet(available, spec[sensor])
                left_nm = bands["left_actual_nm"]
                center_nm = bands["center_actual_nm"]
                right_nm = bands["right_actual_nm"]
                definitions.append(
                    {
                        "set": set_name,
                        "sensor": sensor,
                        "feature": feature,
                        "nominal_center_nm": spec["nominal_center_nm"],
                        **bands,
                    }
                )
                for location in POINTS:
                    values = spectrum(data, sensor, set_name, location)
                    left_r = value_at(values, left_nm)
                    center_r = value_at(values, center_nm)
                    right_r = value_at(values, right_nm)
                    if np.all(np.isfinite([left_r, center_r, right_r])) and right_nm > left_nm:
                        continuum = left_r + (right_r - left_r) * ((center_nm - left_nm) / (right_nm - left_nm))
                        absolute_depth = continuum - center_r
                        relative_depth = 1.0 - center_r / continuum if abs(continuum) > 1e-12 else np.nan
                    else:
                        continuum = absolute_depth = relative_depth = np.nan
                    records.append(
                        {
                            "set": set_name,
                            "date": SETS[set_name]["dates"][sensor],
                            "sensor": sensor,
                            "location": location,
                            "point_type": "water" if location == "Water" else "target",
                            "feature": feature,
                            "left_nm": left_nm,
                            "center_nm": center_nm,
                            "right_nm": right_nm,
                            "left_rhorc": left_r,
                            "center_rhorc": center_r,
                            "right_rhorc": right_r,
                            "continuum_at_center": continuum,
                            "absolute_depth_continuum_minus_center": absolute_depth,
                            "crbd_relative_depth": relative_depth,
                            "positive_absorption_shape": bool(relative_depth > 0) if np.isfinite(relative_depth) else False,
                        }
                    )
    return pd.DataFrame(records), pd.DataFrame(definitions)


def decorate_spectrum_axis(ax: plt.Axes, sensor: str) -> None:
    ax.set_xlim(400, 2400)
    # EnMAP has an additional unreliable transition interval around 1 µm.
    # Keep it visibly separate from the shared atmospheric-water masks.
    if sensor == "EnMAP":
        ax.axvspan(900, 1000, color="0.75", alpha=0.14, lw=0)
    ax.axvspan(1350, 1500, color="0.75", alpha=0.14, lw=0)
    ax.axvspan(1800, 2050, color="0.75", alpha=0.14, lw=0)
    ax.grid(alpha=0.20)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("rhorc")


def invalid_intervals(sensor: str) -> tuple[tuple[float, float], ...]:
    intervals: list[tuple[float, float]] = [(1350.0, 1500.0), (1800.0, 2050.0)]
    if sensor == "EnMAP":
        intervals.insert(0, (900.0, 1000.0))
    return tuple(intervals)


def valid_spectrum_segments(values: pd.DataFrame, sensor: str) -> list[pd.DataFrame]:
    """Split a spectrum at masked atmospheric/sensor intervals."""
    segments: list[pd.DataFrame] = []
    lower = 800.0
    for start, end in (*invalid_intervals(sensor), (2400.0, 2400.0)):
        segment = values[values.wavelength_nm.between(lower, start, inclusive="left")].copy()
        if len(segment) >= 3:
            segments.append(segment)
        lower = end
    return segments


def upper_hull_continuum(segment: pd.DataFrame) -> np.ndarray:
    """Return a piecewise-linear upper convex-hull continuum for one valid segment."""
    x = segment.wavelength_nm.to_numpy(float)
    y = segment.rhorc_mean.to_numpy(float)
    hull: list[int] = []
    for index in range(len(x)):
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            cross = (x[b] - x[a]) * (y[index] - y[b]) - (y[b] - y[a]) * (x[index] - x[b])
            if cross >= 0:
                hull.pop()
            else:
                break
        hull.append(index)
    return np.interp(x, x[hull], y[hull])


def plot_set1_full_spectrum_continuum_removal(data: pd.DataFrame) -> Path:
    """Set1 method figure: raw rhorc above its full-spectrum continuum removal."""
    set_name = "Set1"
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.2), sharex="col", constrained_layout=True)
    for col, sensor in enumerate(SENSORS):
        raw_ax, cr_ax = axes[:, col]
        for location in POINTS:
            color = TARGET_COLORS.get(location, "0.15")
            style = "--" if location == "Water" else "-"
            width = 1.05 if location == "Water" else 1.3
            label = "Water" if location == "Water" else TARGET_LABELS[location]
            values = spectrum(data, sensor, set_name, location)
            for segment_index, segment in enumerate(valid_spectrum_segments(values, sensor)):
                raw_ax.plot(
                    segment.wavelength_nm,
                    segment.rhorc_mean,
                    color=color,
                    lw=width,
                    ls=style,
                    label=label if segment_index == 0 else None,
                )
                continuum = upper_hull_continuum(segment)
                cr_ax.plot(
                    segment.wavelength_nm,
                    segment.rhorc_mean / continuum,
                    color=color,
                    lw=width,
                    ls=style,
                    label=label if segment_index == 0 else None,
                )
        for ax in (raw_ax, cr_ax):
            for start, end in invalid_intervals(sensor):
                ax.axvspan(start, end, color="0.75", alpha=0.14, lw=0, zorder=0)
            for wavelength, color in ((1215.0, "#7b3294"), (1730.0, "#008837"), (2315.0, "#c51b7d")):
                ax.axvline(wavelength, color=color, lw=0.9, ls="--", alpha=0.85)
            ax.set_xlim(800, 2400)
            ax.grid(alpha=0.20)
        raw_ax.set_title(f"Set1 · {sensor} · {SETS[set_name]['dates'][sensor]}")
        raw_ax.set_ylabel("rhorc")
        cr_ax.set_ylabel(r"Continuum-removed $R/R_{cont}$")
        cr_ax.set_xlabel("Wavelength (nm)")
        cr_ax.axhline(1.0, color="0.25", lw=0.8)
        cr_ax.set_ylim(-0.02, 1.08)
        if col == 0:
            raw_ax.legend(fontsize=8, ncol=2, loc="upper left")
    fig.suptitle("Set1 — Target and water rhorc before and after continuum removal", fontsize=16)
    path = OUTPUT / "05_set1_full_spectrum_continuum_removal_enmap_prisma.png"
    fig.savefig(path, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_set1_to_set5_full_spectrum_continuum_removal(
    data: pd.DataFrame,
    selected_sets: tuple[str, ...] | None = None,
    filename: str = "06_set1_to_set5_full_spectrum_continuum_removal_enmap_prisma.png",
    title: str | None = "Set1–Set5 — Target and water rhorc before and after continuum removal",
    dpi: int = 260,
    output: Path | None = None,
) -> Path:
    """Raw-versus-continuum-removed method figure for one or more Sets."""
    if selected_sets is None:
        selected_sets = tuple(SETS)
    fig, axes = plt.subplots(
        2 * len(selected_sets),
        2,
        figsize=(14.5, 6.25 * len(selected_sets)),
        sharex="col",
        constrained_layout=True,
    )
    axes = np.atleast_2d(axes)
    for set_index, set_name in enumerate(selected_sets):
        raw_row = set_index * 2
        cr_row = raw_row + 1
        for col, sensor in enumerate(SENSORS):
            raw_ax = axes[raw_row, col]
            cr_ax = axes[cr_row, col]
            for location in POINTS:
                color = TARGET_COLORS.get(location, "0.15")
                style = "--" if location == "Water" else "-"
                width = 1.0 if location == "Water" else 1.15
                label = "Water" if location == "Water" else TARGET_LABELS[location]
                values = spectrum(data, sensor, set_name, location)
                for segment_index, segment in enumerate(valid_spectrum_segments(values, sensor)):
                    raw_line, = raw_ax.plot(
                        segment.wavelength_nm,
                        segment.rhorc_mean,
                        color=color,
                        lw=width,
                        ls=style,
                        label=label if segment_index == 0 else None,
                    )
                    continuum = upper_hull_continuum(segment)
                    cr_line, = cr_ax.plot(
                        segment.wavelength_nm,
                        segment.rhorc_mean / continuum,
                        color=color,
                        lw=width,
                        ls=style,
                        label=label if segment_index == 0 else None,
                    )
                    if color.lower() == "#feda75":
                        effect = [patheffects.Stroke(linewidth=2.4, foreground="#5b4a35"), patheffects.Normal()]
                        raw_line.set_path_effects(effect)
                        cr_line.set_path_effects(effect)
            for ax in (raw_ax, cr_ax):
                for start, end in invalid_intervals(sensor):
                    ax.axvspan(start, end, color="0.75", alpha=0.14, lw=0, zorder=0)
                feature_colors = ("#7b3294", "#008837", "#c51b7d")
                if TARGET_COLORS["T1"].lower() == "#d62976":
                    feature_colors = ("#4f5bd5", "#962fbf", "#d62976")
                for wavelength, color in zip((1215.0, 1730.0, 2315.0), feature_colors):
                    ax.axvline(wavelength, color=color, lw=0.8, ls="--", alpha=0.8)
                ax.set_xlim(800, 2400)
                ax.grid(alpha=0.16)
            raw_ax.set_title(f"{set_name} · {sensor} · {SETS[set_name]['dates'][sensor]}", fontsize=11)
            cr_ax.set_title(f"{set_name} · {sensor} · continuum removed", fontsize=10)
            raw_ax.set_ylabel("rhorc")
            cr_ax.set_ylabel(r"$R/R_{cont}$")
            cr_ax.axhline(1.0, color="0.25", lw=0.75)
            cr_ax.set_ylim(-0.02, 1.08)
            if col == 0:
                raw_ax.text(
                    -0.16,
                    0.50,
                    set_name,
                    transform=raw_ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=11,
                    fontweight="bold",
                )
            if set_index == len(selected_sets) - 1:
                cr_ax.set_xlabel("Wavelength (nm)")
            if set_index == 0 and col == 0:
                raw_ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    if title:
        fig.suptitle(title, fontsize=16)
    path = output or OUTPUT / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_diagnostic_bands(data: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(len(SETS), 2, figsize=(14.5, 3.65 * len(SETS)), sharex=False, constrained_layout=True)
    for row, set_name in enumerate(SETS):
        for col, sensor in enumerate(SENSORS):
            ax = axes[row, col]
            for location in TARGETS:
                values = spectrum(data, sensor, set_name, location)
                ax.plot(values.wavelength_nm, values.rhorc_mean, color=TARGET_COLORS[location], lw=1.15, label=location)
            water = spectrum(data, sensor, set_name, "Water")
            ax.plot(water.wavelength_nm, water.rhorc_mean, color="0.15", lw=1.05, ls="--", label="Water")
            for wavelength, color in ((1215.0, "#7b3294"), (1730.0, "#008837"), (2315.0, "#c51b7d")):
                ax.axvline(wavelength, color=color, lw=1.0, ls="--", alpha=0.85)
            decorate_spectrum_axis(ax, sensor)
            ax.set_title(f"{set_name} · {sensor} · {SETS[set_name]['dates'][sensor]}")
            if row == 0 and col == 0:
                ax.legend(fontsize=8, ncol=4, loc="upper left")
    fig.suptitle("Step 1 — Diagnostic bands in target and Water rhorc spectra", fontsize=17)
    path = OUTPUT / "01_diagnostic_bands_enmap_prisma_set1_to_set5.png"
    fig.savefig(path, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_triplet_geometry(data: pd.DataFrame, definitions: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(3, 2, figsize=(14.5, 11.5), constrained_layout=True)
    for row, feature in enumerate(FEATURES):
        for col, sensor in enumerate(SENSORS):
            ax = axes[row, col]
            definition = definitions[(definitions.sensor.eq(sensor)) & definitions.feature.eq(feature)]
            x_center = float(definition.center_actual_nm.mean())
            x_left = float(definition.left_actual_nm.mean())
            x_right = float(definition.right_actual_nm.mean())
            pad = max(35.0, 0.45 * (x_right - x_left))
            for set_name in SETS:
                values = pd.concat(
                    [spectrum(data, sensor, set_name, location).assign(location=location) for location in TARGETS],
                    ignore_index=True,
                )
                target_mean = values.groupby("wavelength_nm", as_index=False).rhorc_mean.mean()
                crop = target_mean[target_mean.wavelength_nm.between(x_left - pad, x_right + pad)]
                color = SET_COLORS[set_name]
                ax.plot(crop.wavelength_nm, crop.rhorc_mean, color=color, lw=1.35, label=set_name)
                row_def = definition[definition.set.eq(set_name)].iloc[0]
                left_nm, center_nm, right_nm = row_def.left_actual_nm, row_def.center_actual_nm, row_def.right_actual_nm
                left_r = value_at(target_mean, left_nm)
                center_r = value_at(target_mean, center_nm)
                right_r = value_at(target_mean, right_nm)
                continuum = left_r + (right_r - left_r) * ((center_nm - left_nm) / (right_nm - left_nm))
                ax.plot([left_nm, right_nm], [left_r, right_r], color=color, lw=1.15, ls="--", alpha=0.9)
                ax.scatter([left_nm, center_nm, right_nm], [left_r, center_r, right_r], color=color, s=22, zorder=4)
                ax.vlines(center_nm, center_r, continuum, color=color, lw=2.0, alpha=0.9)
            ax.axvline(x_center, color="0.35", lw=0.7, ls=":")
            ax.set_xlim(x_left - pad, x_right + pad)
            ax.set_title(f"{sensor} · {feature.replace('CRBD_', '')} nm")
            ax.set_xlabel("Wavelength (nm)")
            ax.set_ylabel("Target mean rhorc")
            ax.grid(alpha=0.20)
            if row == 0 and col == 0:
                ax.legend(fontsize=8, ncol=2, loc="best")
    fig.suptitle("Step 2 — Local continuum construction: shoulder → center → shoulder", fontsize=16)
    path = OUTPUT / "02_local_continuum_lines_set1_to_set5.png"
    fig.savefig(path, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_continuum_removed(data: pd.DataFrame, definitions: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(3, 2, figsize=(14.5, 11.5), constrained_layout=True)
    for row, feature in enumerate(FEATURES):
        for col, sensor in enumerate(SENSORS):
            ax = axes[row, col]
            definition = definitions[(definitions.sensor.eq(sensor)) & definitions.feature.eq(feature)]
            x_left = float(definition.left_actual_nm.mean())
            x_right = float(definition.right_actual_nm.mean())
            x_center = float(definition.center_actual_nm.mean())
            for set_name in SETS:
                target_values = pd.concat(
                    [spectrum(data, sensor, set_name, location).assign(location=location) for location in TARGETS],
                    ignore_index=True,
                )
                target_mean = target_values.groupby("wavelength_nm", as_index=False).rhorc_mean.mean()
                row_def = definition[definition.set.eq(set_name)].iloc[0]
                left_nm, center_nm, right_nm = row_def.left_actual_nm, row_def.center_actual_nm, row_def.right_actual_nm
                left_r = value_at(target_mean, left_nm)
                right_r = value_at(target_mean, right_nm)
                crop = target_mean[target_mean.wavelength_nm.between(left_nm, right_nm)].copy()
                continuum = left_r + (right_r - left_r) * ((crop.wavelength_nm - left_nm) / (right_nm - left_nm))
                crop["relative_reflectance"] = crop.rhorc_mean / continuum
                ax.plot(crop.wavelength_nm, crop.relative_reflectance, color=SET_COLORS[set_name], lw=1.35, label=set_name)

                water = spectrum(data, sensor, set_name, "Water")
                water_crop = water[water.wavelength_nm.between(left_nm, right_nm)].copy()
                water_left = value_at(water, left_nm)
                water_right = value_at(water, right_nm)
                water_continuum = water_left + (water_right - water_left) * ((water_crop.wavelength_nm - left_nm) / (right_nm - left_nm))
                water_crop["relative_reflectance"] = water_crop.rhorc_mean / water_continuum
                ax.plot(water_crop.wavelength_nm, water_crop.relative_reflectance, color=SET_COLORS[set_name], lw=0.8, ls=":", alpha=0.55)
            ax.axhline(1.0, color="0.25", lw=0.8)
            ax.axvline(x_center, color="0.35", lw=0.7, ls=":")
            ax.set_xlim(x_left, x_right)
            ax.set_title(f"{sensor} · {feature.replace('CRBD_', '')} nm")
            ax.set_xlabel("Wavelength (nm)")
            ax.set_ylabel(r"Continuum-removed $R/R_{cont}$ from rhorc")
            ax.grid(alpha=0.20)
            if row == 0 and col == 0:
                handles = [
                    Line2D([0], [0], color=SET_COLORS[name], lw=1.6, label=name)
                    for name in SETS
                ]
                handles.extend(
                    [
                        Line2D([0], [0], color="0.2", lw=1.4, ls="-", label="Solid: target mean R/Rcont"),
                        Line2D([0], [0], color="0.2", lw=1.1, ls=":", label="Dotted: Water R/Rcont"),
                    ]
                )
                ax.legend(handles=handles, fontsize=7.5, ncol=2, loc="best")
    fig.suptitle("Step 3 — Target and water rhorc after continuum removal", fontsize=16)
    path = OUTPUT / "03_continuum_removed_spectra_set1_to_set5.png"
    fig.savefig(path, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_crbd_summary(
    results: pd.DataFrame,
    title: str | None = "Step 4 — Continuum-removed relative band depth (CRBD)",
    dpi: int = 260,
    output: Path | None = None,
) -> Path:
    features = list(FEATURES)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.2), constrained_layout=True, sharey=False)
    for row, sensor in enumerate(SENSORS):
        for col, feature in enumerate(features):
            ax = axes[row, col]
            subset = results[results.sensor.eq(sensor) & results.feature.eq(feature)]
            x = np.arange(1, len(SETS) + 1, dtype=float)
            for target in TARGETS:
                values = subset[subset.location.eq(target)].set_index("set").reindex(SETS).crbd_relative_depth.to_numpy(float)
                ax.plot(
                    x,
                    values,
                    color=TARGET_COLORS[target],
                    marker="o",
                    lw=1.15,
                    ms=4,
                    label=TARGET_LABELS[target],
                )
            water = subset[subset.location.eq("Water")].set_index("set").reindex(SETS).crbd_relative_depth.to_numpy(float)
            ax.plot(x, water, color="0.15", marker="s", mfc="white", lw=1.1, ls="--", ms=4, label="Water")
            ax.axhline(0, color="0.35", lw=0.8)
            ax.set_xticks(x, list(SETS))
            ax.set_title(f"{sensor} · {feature.replace('CRBD_', 'CRBD ')}")
            ax.set_ylabel(r"Relative band depth $1-R_c/R_{cont}$")
            ax.grid(axis="y", alpha=0.20)
            if row == 0 and col == 0:
                ax.legend(fontsize=8, ncol=2, loc="best")
    if title:
        fig.suptitle(title, fontsize=16)
    path = output or OUTPUT / "04_crbd_summary_set1_to_set5_with_target_sizes.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def write_readme(definitions: pd.DataFrame) -> None:
    rows = []
    for sensor in SENSORS:
        for feature in FEATURES:
            d = definitions[definitions.sensor.eq(sensor) & definitions.feature.eq(feature)]
            if d.empty:
                continue
            first = d.iloc[0]
            rows.append(
                f"| {sensor} | {feature} | {first.center_actual_nm:.0f} | {first.left_actual_nm:.0f} | {first.right_actual_nm:.0f} |"
            )
    text = """# SET1–SET5 EnMAP/PRISMA CRBD from corrected rhorc

This is a diagnostic CRBD package for the EnMAP and PRISMA SET1–SET5 target
and Water spectra. SET1–SET4 use the corrected four-sensor reflectance
package. SET5 uses the corrected 30 m target/Water rhorc extraction from its
validated SET5 S2-reference workflow. This package does not change
coordinates, ROI, AROSICS results or the residual-SAM workflow.

## Calculation

For each diagnostic feature, the two shoulder bands and the center band are
selected in the native sensor wavelengths. The local continuum is the straight
line between the shoulder reflectances:

`R_cont(center) = R_left + (R_right - R_left) * (center-left)/(right-left)`

The normalized continuum-removed band depth is:

`CRBD = 1 - R_center / R_cont(center)`

Positive CRBD means the center is below the local continuum, i.e. an
absorption-like shape. The unnormalized value `continuum - center` is also
saved in the CSV for a simple sign/magnitude check.

## Native bands used in this test

| Sensor | Feature | Actual center (nm) | Actual left shoulder (nm) | Actual right shoulder (nm) |
|---|---:|---:|---:|---:|
""" + "\n".join(rows) + """

## Outputs

- `01_diagnostic_bands_enmap_prisma_set1_to_set5.png`: target and Water rhorc spectra with the 1215, 1730 and 2315 nm diagnostic bands.
- `02_local_continuum_lines_set1_to_set5.png`: the shoulder-to-center-to-shoulder construction.
- `03_continuum_removed_spectra_set1_to_set5.png`: normalized continuum-removed spectral windows.
- `04_crbd_summary_set1_to_set5_with_target_sizes.png`: same comparison with target sizes in the legend.
- `05_set1_full_spectrum_continuum_removal_enmap_prisma.png`: Set1 full valid-range rhorc above the matching upper-hull continuum-removed spectra; masked intervals are intentionally left as gaps.
- `06_set1_to_set5_full_spectrum_continuum_removal_enmap_prisma.png`: the same raw-versus-continuum-removed view for Set1–Set5.
- `07_set1_set2_full_spectrum_continuum_removal_enmap_prisma.png`: compact paper-oriented view for Set1–Set2.
- `08_set3_set4_full_spectrum_continuum_removal_enmap_prisma.png`: compact paper-oriented view for Set3–Set4.
- `09_set5_full_spectrum_continuum_removal_enmap_prisma.png`: compact Set5 view.
- `csv/crbd_values_set1_to_set5.csv`: values for T1–T3 and Water.
- `csv/triplet_definitions_set1_to_set5.csv`: nominal and actual native bands.

This is a diagnostic spectral-shape test, not a final plastic classification.
The 1730 and 2315 nm regions should be checked carefully for water-vapour
absorption, signal-to-noise and mixed-pixel effects before they are used as a
final decision rule.
"""
    (OUTPUT / "README.md").write_text(text, encoding="utf-8")


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "csv").mkdir(exist_ok=True)
    data = load_data()
    results, definitions = calculate(data)
    data.to_csv(OUTPUT / "csv" / "input_target_water_rhorc_set1_to_set5.csv", index=False, encoding="utf-8-sig")
    results.to_csv(OUTPUT / "csv" / "crbd_values_set1_to_set5.csv", index=False, encoding="utf-8-sig")
    definitions.to_csv(OUTPUT / "csv" / "triplet_definitions_set1_to_set5.csv", index=False, encoding="utf-8-sig")
    outputs = [
        plot_diagnostic_bands(data),
        plot_triplet_geometry(data, definitions),
        plot_continuum_removed(data, definitions),
        plot_crbd_summary(results),
        plot_set1_full_spectrum_continuum_removal(data),
        plot_set1_to_set5_full_spectrum_continuum_removal(data),
        plot_set1_to_set5_full_spectrum_continuum_removal(
            data,
            selected_sets=("Set1", "Set2"),
            filename="07_set1_set2_full_spectrum_continuum_removal_enmap_prisma.png",
            title="Set1–Set2 — Target and water rhorc before and after continuum removal",
        ),
        plot_set1_to_set5_full_spectrum_continuum_removal(
            data,
            selected_sets=("Set3", "Set4"),
            filename="08_set3_set4_full_spectrum_continuum_removal_enmap_prisma.png",
            title="Set3–Set4 — Target and water rhorc before and after continuum removal",
        ),
        plot_set1_to_set5_full_spectrum_continuum_removal(
            data,
            selected_sets=("Set5",),
            filename="09_set5_full_spectrum_continuum_removal_enmap_prisma.png",
            title="Set5 — Target and water rhorc before and after continuum removal",
        ),
    ]
    write_readme(definitions)
    for path in outputs:
        print(path)
    print(OUTPUT / "csv" / "crbd_values_set1_to_set5.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

