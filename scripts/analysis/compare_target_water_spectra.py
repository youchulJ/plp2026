from __future__ import annotations

"""Compare Set 1–5 target-minus-water rhorc by sensor without re-extracting data."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
import numpy as np
import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[2]
OUTPUT = WORKSPACE / "DATA/coregistration_test/SET1_TO_SET5_TARGET_MINUS_WATER_RHORC_COMPARISON"
REFLECTANCE_ROOT = WORKSPACE / "DATA/coregistration_test/SET1_TO_SET4_FOUR_SENSOR_REFLECTANCE_RHORC"
SETS = {
    "Set1": {
        "path": REFLECTANCE_ROOT / "SET1/03_target_water_rhorc_comparison_s2_reference/02_baseline_30m/target_minus_water_rhorc.csv",
        "dates": {"S2": "06-25", "EnMAP": "06-25", "PRISMA": "06-24", "Planet": "06-24"},
    },
    "Set2": {
        "path": REFLECTANCE_ROOT / "SET2/03_target_water_rhorc_comparison_s2_reference/02_comparison_30m/target_minus_water_rhorc.csv",
        "dates": {"S2": "06-30", "EnMAP": "06-29", "PRISMA": "06-30", "Planet": "06-30"},
    },
    "Set3": {
        "path": REFLECTANCE_ROOT / "SET3/03_target_water_rhorc_comparison_s2_reference/02_comparison_30m/target_minus_water_rhorc.csv",
        "dates": {"S2": "07-30", "EnMAP": "07-30", "PRISMA": "07-29", "Planet": "07-31"},
    },
    "Set4": {
        "path": REFLECTANCE_ROOT / "SET4/03_target_water_rhorc_comparison_s2_reference/02_comparison_30m/target_minus_water_rhorc.csv",
        "dates": {"S2": "08-04", "EnMAP": "08-03", "PRISMA": "08-03", "Planet": "08-04"},
    },
    "Set5": {
        "path": WORKSPACE / "DATA/coregistration_test/SET5_S2_20260814_ENMAP_20260814_PRISMA_20260815_PLANET_20260814/03_target_water_rhorc_comparison_s2_reference/02_comparison_30m/target_minus_water_rhorc.csv",
        "dates": {"S2": "08-14", "EnMAP": "08-14", "PRISMA": "08-15", "Planet": "08-14"},
    },
}
# Publication order: first the comparable VNIR sensors, then hyperspectral
# extension, and finally the PRISMA-specific result requiring extra QC.
SENSORS = ("S2", "Planet", "EnMAP", "PRISMA")
TARGETS = (("T1", "T1 · 45 m²"), ("T2", "T2 · 90 m²"), ("T3", "T3 · 18 m²"))
SET_COLORS = {"Set1": "#1b9e77", "Set2": "#d95f02", "Set3": "#7570b3", "Set4": "#e7298a", "Set5": "#66a61e"}
PAIR_GROUPS = {
    "set1_set2": ("Set1", "Set2"),
    "set3_set4": ("Set3", "Set4"),
    "set4_set5": ("Set4", "Set5"),
}


def apply_sensor_spectral_mask(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the established sensor-specific comparison wavelengths.

    S2/Planet use the VNIR interval through 900 nm.  EnMAP additionally
    excludes its 900–1000 nm interval, while both hyperspectral sensors omit
    the atmospheric-water-vapour intervals at 1350–1500 and 1800–2050 nm.
    """
    wavelength = pd.to_numeric(frame["wavelength_nm"], errors="coerce").to_numpy(float)
    keep = np.zeros(len(frame), dtype=bool)
    for sensor in SENSORS:
        sensor_rows = frame.sensor.eq(sensor).to_numpy()
        if sensor in {"S2", "Planet"}:
            sensor_keep = np.isfinite(wavelength) & (wavelength >= 400.0) & (wavelength <= 900.0)
        else:
            sensor_keep = np.isfinite(wavelength) & (wavelength >= 400.0) & (wavelength <= 2400.0)
            for left, right in ((1350.0, 1500.0), (1800.0, 2050.0)):
                sensor_keep &= ~((wavelength >= left) & (wavelength <= right))
            if sensor == "EnMAP":
                sensor_keep &= ~((wavelength >= 900.0) & (wavelength <= 1000.0))
        keep |= sensor_rows & sensor_keep
    return frame.loc[keep].copy()


def load() -> pd.DataFrame:
    frames = []
    for set_name, config in SETS.items():
        frame = pd.read_csv(config["path"])
        delta_columns = [
            column
            for column in frame.columns
            if column.lower() in {"target_minus_water_rhorc", "target_minus_w01_rhorc"}
        ]
        if not delta_columns:
            raise ValueError(f"No target-minus-water rhorc column found in {config['path']}")
        frame = frame.rename(columns={delta_columns[0]: "target_minus_water_rhorc"})
        frame["set"] = set_name
        frame["date"] = frame.sensor.map(config["dates"])
        frames.append(apply_sensor_spectral_mask(frame))
    return pd.concat(frames, ignore_index=True)


def decorate(ax: plt.Axes, sensor: str) -> None:
    if sensor == "EnMAP":
        ax.axvspan(900, 1000, color="#d9d9d9", alpha=0.20, lw=0, hatch="///")
    if sensor in {"EnMAP", "PRISMA"}:
        for left, right in ((1350, 1500), (1800, 2050)):
            ax.axvspan(left, right, color="#d9d9d9", alpha=0.20, lw=0, hatch="///")
    ax.axhline(0, color="0.35", lw=0.7)
    ax.grid(True, alpha=0.25)
    ax.set_xlim(400, 900 if sensor in {"S2", "Planet"} else 2400)


def positive_focused_ylim(values: np.ndarray) -> tuple[float, float]:
    """Keep the zero reference visible without wasting equal space below it."""
    finite = values[np.isfinite(values)]
    low = min(0.0, float(np.min(finite)))
    high = max(0.0, float(np.max(finite)))
    span = max(high - low, 0.001)
    return low - span * 0.08, high + span * 0.12


def plot_sensor(data: pd.DataFrame, sensor: str, output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.9), sharey=True, constrained_layout=True)
    subset_sensor = data[data.sensor.eq(sensor)]
    values = subset_sensor.target_minus_water_rhorc.to_numpy(float)
    ylim = positive_focused_ylim(values)
    for ax, (target, label) in zip(axes, TARGETS):
        for set_name in SETS:
            frame = subset_sensor[(subset_sensor.location.eq(target)) & (subset_sensor.set.eq(set_name))].sort_values("wavelength_nm")
            date = frame.date.iloc[0]
            marker = "o" if sensor in {"S2", "Planet"} else None
            ax.plot(frame.wavelength_nm, frame.target_minus_water_rhorc, color=SET_COLORS[set_name], lw=1.55, marker=marker, ms=2.8, label=f"{set_name} ({date})")
        decorate(ax, sensor)
        ax.set_ylim(*ylim)
        ax.set_title(label)
        ax.set_xlabel("Wavelength (nm)")
    axes[0].set_ylabel("Target − Water rhorc")
    axes[0].legend(fontsize=8, ncol=2, loc="best")
    fig.suptitle(f"{sensor}: Set1–Set5 Target − Water rhorc", fontsize=15)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_all(
    data: pd.DataFrame,
    output: Path,
    title: str | None = "Set1–Set5: sensor-wise Target − Water rhorc",
    dpi: int = 300,
) -> None:
    fig, axes = plt.subplots(4, 3, figsize=(17, 17), constrained_layout=True)
    for row, sensor in enumerate(SENSORS):
        subset_sensor = data[data.sensor.eq(sensor)]
        values = subset_sensor.target_minus_water_rhorc.to_numpy(float)
        ylim = positive_focused_ylim(values)
        for col, (target, label) in enumerate(TARGETS):
            ax = axes[row, col]
            for set_name in SETS:
                frame = subset_sensor[(subset_sensor.location.eq(target)) & (subset_sensor.set.eq(set_name))].sort_values("wavelength_nm")
                date = frame.date.iloc[0]
                marker = "o" if sensor in {"S2", "Planet"} else None
                line, = ax.plot(frame.wavelength_nm, frame.target_minus_water_rhorc, color=SET_COLORS[set_name], lw=1.25, marker=marker, ms=2.0, label=f"{set_name} ({date})")
                if SET_COLORS[set_name].lower() == "#feda75":
                    line.set_path_effects([patheffects.Stroke(linewidth=2.4, foreground="#5b4a35"), patheffects.Normal()])
            decorate(ax, sensor)
            ax.set_ylim(*ylim)
            ax.set_title(f"{sensor} · {label}")
            if row == len(SENSORS) - 1:
                ax.set_xlabel("Wavelength (nm)")
            if col == 0:
                ax.set_ylabel("Target − Water rhorc")
            if col == 0:
                ax.legend(
                    fontsize=7.2,
                    ncol=2,
                    loc="upper left",
                )
    if title:
        fig.suptitle(title, fontsize=17)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_pair_sensor(data: pd.DataFrame, sensor: str, pair: tuple[str, str], output: Path) -> None:
    """One sensor, three targets, with only the two comparable sets overlaid."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.9), sharey=True, constrained_layout=True)
    subset_sensor = data[(data.sensor.eq(sensor)) & (data.set.isin(pair))]
    ylim = positive_focused_ylim(subset_sensor.target_minus_water_rhorc.to_numpy(float))
    for ax, (target, label) in zip(axes, TARGETS):
        for set_name in pair:
            frame = subset_sensor[(subset_sensor.location.eq(target)) & (subset_sensor.set.eq(set_name))].sort_values("wavelength_nm")
            date = frame.date.iloc[0]
            marker = "o" if sensor in {"S2", "Planet"} else None
            ax.plot(frame.wavelength_nm, frame.target_minus_water_rhorc, color=SET_COLORS[set_name], lw=1.65, marker=marker, ms=3.0, label=f"{set_name} ({date})")
        decorate(ax, sensor)
        ax.set_ylim(*ylim)
        ax.set_title(label)
        ax.set_xlabel("Wavelength (nm)")
    axes[0].set_ylabel("Target − Water rhorc")
    axes[0].legend(fontsize=8.5, loc="best")
    fig.suptitle(f"{sensor}: {pair[0]} vs {pair[1]} Target − Water rhorc", fontsize=15)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pair_all(data: pd.DataFrame, pair: tuple[str, str], output: Path) -> None:
    """Four sensor rows and three target columns for one two-set comparison."""
    fig, axes = plt.subplots(4, 3, figsize=(17, 17), constrained_layout=True)
    for row, sensor in enumerate(SENSORS):
        subset_sensor = data[(data.sensor.eq(sensor)) & (data.set.isin(pair))]
        ylim = positive_focused_ylim(subset_sensor.target_minus_water_rhorc.to_numpy(float))
        for col, (target, label) in enumerate(TARGETS):
            ax = axes[row, col]
            for set_name in pair:
                frame = subset_sensor[(subset_sensor.location.eq(target)) & (subset_sensor.set.eq(set_name))].sort_values("wavelength_nm")
                date = frame.date.iloc[0]
                marker = "o" if sensor in {"S2", "Planet"} else None
                ax.plot(frame.wavelength_nm, frame.target_minus_water_rhorc, color=SET_COLORS[set_name], lw=1.35, marker=marker, ms=2.1, label=f"{set_name} ({date})")
            decorate(ax, sensor)
            ax.set_ylim(*ylim)
            ax.set_title(f"{sensor} · {label}")
            if row == len(SENSORS) - 1:
                ax.set_xlabel("Wavelength (nm)")
            if col == 0:
                ax.set_ylabel("Target − Water rhorc")
            if row == 0 and col == 0:
                ax.legend(fontsize=7.5, loc="best")
    fig.suptitle(f"{pair[0]} vs {pair[1]}: sensor-wise Target − Water rhorc", fontsize=17)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = load()
    data.to_csv(OUTPUT / "set1_to_set5_target_minus_water_rhorc.csv", index=False)
    for sensor in SENSORS:
        plot_sensor(data, sensor, OUTPUT / f"{sensor.lower()}_set1_to_set5_target_minus_water_rhorc.png")
    # Preserve the original figure and write the reordered version separately.
    plot_all(data, OUTPUT / "all_sensors_set1_to_set5_target_minus_water_rhorc_reordered.png")
    pair_output = OUTPUT / "set_pairs_by_sensor"
    pair_output.mkdir(exist_ok=True)
    for pair_name, pair in PAIR_GROUPS.items():
        plot_pair_all(data, pair, pair_output / f"{pair_name}_all_sensors_target_minus_water_rhorc.png")
        for sensor in SENSORS:
            plot_pair_sensor(data, sensor, pair, pair_output / f"{pair_name}_{sensor.lower()}_target_minus_water_rhorc.png")
    (OUTPUT / "README.md").write_text(
        "# SET1–SET5 sensor-wise Target–Water rhorc comparison\n\n"
        "Rebuilt from the corrected SET1–SET4 package plus the new SET5 30 m comparison CSV. The SET5 target coordinates and sensor-specific coregistration are recorded in the SET5 workflow folder.\n"
        "T1 = 45 m², T2 = 90 m², T3 = 18 m². The comparison applies the established sensor-specific spectral masks: S2/Planet 400–900 nm; EnMAP/PRISMA 400–2400 nm excluding 1350–1500 and 1800–2050 nm; EnMAP additionally excluding 900–1000 nm.\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

