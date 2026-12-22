from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import Polygon, Rectangle
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from pyproj import Geod, Transformer


WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = (
    WORKSPACE
    / "DATA/coregistration_test"
    / "s2_20260630_enmap_20260629_prisma_20260630_planet_20260630"
)

SENSOR_PATHS = {
    "S2": (
        WORKSPACE
        / "DATA/S2/03_20260630/03_acolite_rhorc/02_rhorc_output/01_s2_l2r_rhorc_roi"
        / "S2B_MSI_2026_06_30_09_09_29_T35SMD_L2R.nc"
    ),
    "Planet": (
        WORKSPACE
        / "DATA/Planet/03_20260630/03_acolite_rhorc/02_rhorc_output/01_planet_l2r_rhorc"
        / "PlanetScope_250d_2026_06_30_09_45_19_L2R.nc"
    ),
    "EnMAP": (
        WORKSPACE
        / "DATA/EnMAP/03_20260629/03_acolite_rhorc/02_rhorc_output/03_product_003_complete_l2r_rhorc"
        / "ENMAP_HSI_2026_06_29_09_40_05_L2R.nc"
    ),
    "PRISMA": (
        WORKSPACE
        / "DATA/PRISMA/02_20260630/03_acolite_rhorc/02_rhorc_output/01_product_001_l2r_rhorc_roi"
        / "PRISMA_2026_06_30_09_15_31_L2R_epsg32635_30m.nc"
    ),
}

SHIFTED_RASTERS = {
    "Planet": (
        DEFAULT_ROOT
        / "01_s2_reference_coregistration/03d_planet_to_s2_verified_ws128/planet_rhorc_red_shifted_to_s2.tif"
    ),
    "PRISMA": (
        DEFAULT_ROOT
        / "01_s2_reference_coregistration/02b_prisma_to_s2_target_local_ws256/prisma_rhorc_red_shifted_to_s2.tif"
    ),
}

ENMAP_COREG_INFO = (
    DEFAULT_ROOT
    / "01_s2_reference_coregistration/01d_enmap_to_s2_target_local_ws256/arosics_coreg_info.json"
)

WINDOW_SETS = ("01_recommended_50m", "02_comparison_30m")

SENSORS = ("S2", "Planet", "EnMAP", "PRISMA")
LOCATIONS = ("T1", "T2", "T3", "Water")
DISPLAY = {
    "T1": "Target 01",
    "T2": "Target 02",
    "T3": "Target 03",
    "Water": "Water",
}
SENSOR_DATES = {
    "S2": "2026-06-30",
    "Planet": "2026-06-30",
    "EnMAP": "2026-06-29",
    "PRISMA": "2026-06-30",
}


@dataclass(frozen=True)
class Match:
    row: int
    col: int
    lon: float
    lat: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot the four-sensor RGB views and the exact extraction windows "
            "used for the 2026-06-29/30 comparison."
        )
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    # About 50% closer than the original 0.012-degree overview.
    parser.add_argument("--medium-radius-deg", type=float, default=0.00768)
    # High-zoom view retained from the user-approved last comparison.
    parser.add_argument("--high-radius-deg", type=float, default=0.00384)
    return parser.parse_args()


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "savefig.dpi": 300,
        }
    )


def rhorc_bands(ds: xr.Dataset) -> list[int]:
    bands: list[int] = []
    for name in ds.data_vars:
        if not name.startswith("rhorc_"):
            continue
        try:
            bands.append(int(name.removeprefix("rhorc_")))
        except ValueError:
            pass
    if not bands:
        raise ValueError("No rhorc bands found.")
    return sorted(bands)


def build_rgb(ds: xr.Dataset) -> tuple[np.ndarray, tuple[int, int, int]]:
    available = rhorc_bands(ds)
    selected = tuple(
        min(available, key=lambda wavelength: abs(wavelength - target))
        for target in (665, 560, 490)
    )
    raw = np.dstack(
        [ds[f"rhorc_{wavelength}"].values.astype(np.float32) for wavelength in selected]
    )
    rgb = np.zeros_like(raw, dtype=np.float32)
    for channel in range(3):
        values = raw[:, :, channel]
        valid = np.isfinite(values)
        if not np.any(valid):
            continue
        low, high = np.nanpercentile(values[valid], (2, 98))
        if high > low:
            rgb[:, :, channel] = np.clip((values - low) / (high - low), 0, 1)
    return np.nan_to_num(rgb, nan=0.0), selected


def extraction_window_slices(
    row: int, col: int, size: int, height: int, width: int
) -> tuple[slice, slice]:
    """Match extract_plot_4sensor_newdate_rhorc.py exactly, including even windows."""
    r0 = row - size // 2
    c0 = col - size // 2
    r1 = r0 + size
    c1 = c0 + size
    if r0 < 0 or c0 < 0 or r1 > height or c1 > width:
        raise ValueError(f"{size}x{size} window at ({row}, {col}) exceeds the raster")
    return slice(r0, r1), slice(c0, c1)


def nearest_nc_match(ds: xr.Dataset, lon: float, lat: float) -> Match:
    lon_grid = ds["lon"].values.astype(float)
    lat_grid = ds["lat"].values.astype(float)
    distance = (lon_grid - lon) ** 2 + (lat_grid - lat) ** 2
    row, col = np.unravel_index(np.nanargmin(distance), distance.shape)
    return Match(
        row=int(row),
        col=int(col),
        lon=float(lon_grid[row, col]),
        lat=float(lat_grid[row, col]),
    )


def explicit_nc_match(ds: xr.Dataset, row: int, col: int) -> Match:
    return Match(
        row=row,
        col=col,
        lon=float(ds["lon"].values[row, col]),
        lat=float(ds["lat"].values[row, col]),
    )


def shifted_match(src: rasterio.io.DatasetReader, row: int, col: int) -> Match:
    x, y = src.xy(row, col)
    lon, lat = Transformer.from_crs(src.crs, 4326, always_xy=True).transform(x, y)
    return Match(row=row, col=col, lon=float(lon), lat=float(lat))


def nc_window_rectangle(
    ds: xr.Dataset,
    row: int,
    col: int,
    size: int,
    shift_lon: float = 0.0,
    shift_lat: float = 0.0,
    **kwargs: object,
) -> Rectangle:
    lon = ds["lon"].values.astype(float)
    lat = ds["lat"].values.astype(float)
    rs, cs = extraction_window_slices(row, col, size, *lon.shape)
    local_lon = lon[rs, cs]
    local_lat = lat[rs, cs]
    neighbor = lon[
        max(rs.start - 1, 0) : min(rs.stop + 1, lon.shape[0]),
        max(cs.start - 1, 0) : min(cs.stop + 1, lon.shape[1]),
    ]
    neighbor_lat = lat[
        max(rs.start - 1, 0) : min(rs.stop + 1, lat.shape[0]),
        max(cs.start - 1, 0) : min(cs.stop + 1, lat.shape[1]),
    ]
    dlon = float(np.nanmedian(np.abs(np.diff(neighbor, axis=1))))
    dlat = float(np.nanmedian(np.abs(np.diff(neighbor_lat, axis=0))))
    west = float(np.nanmin(local_lon) - dlon / 2 + shift_lon)
    east = float(np.nanmax(local_lon) + dlon / 2 + shift_lon)
    south = float(np.nanmin(local_lat) - dlat / 2 + shift_lat)
    north = float(np.nanmax(local_lat) + dlat / 2 + shift_lat)
    return Rectangle((west, south), east - west, north - south, fill=False, **kwargs)


def shifted_window_rectangle(
    src: rasterio.io.DatasetReader, row: int, col: int, size: int, **kwargs: object
) -> Rectangle:
    rs, cs = extraction_window_slices(row, col, size, src.height, src.width)
    left, top = src.transform * (cs.start, rs.start)
    right, bottom = src.transform * (cs.stop, rs.stop)
    transformer = Transformer.from_crs(src.crs, 4326, always_xy=True)
    lon, lat = transformer.transform(
        [left, left, right, right], [bottom, top, bottom, top]
    )
    return Rectangle(
        (min(lon), min(lat)),
        max(lon) - min(lon),
        max(lat) - min(lat),
        fill=False,
        **kwargs,
    )


def shifted_extent(src: rasterio.io.DatasetReader) -> tuple[float, float, float, float]:
    transformer = Transformer.from_crs(src.crs, 4326, always_xy=True)
    lon, lat = transformer.transform(
        [src.bounds.left, src.bounds.left, src.bounds.right, src.bounds.right],
        [src.bounds.bottom, src.bounds.top, src.bounds.bottom, src.bounds.top],
    )
    return float(min(lon)), float(max(lon)), float(min(lat)), float(max(lat))


def grid_window_polygon(
    lon: np.ndarray,
    lat: np.ndarray,
    row: int,
    col: int,
    size: int,
    **kwargs: object,
) -> Polygon:
    """Return the true four-corner footprint of an extraction window.

    Pixel-edge coordinates are calculated from the four adjacent pixel centres.
    All extraction locations in this workflow are well away from array edges.
    """
    rs, cs = extraction_window_slices(row, col, size, *lon.shape)

    def corner(row_edge: int, col_edge: int) -> tuple[float, float]:
        if not (0 < row_edge < lon.shape[0] and 0 < col_edge < lon.shape[1]):
            raise ValueError("Window polygon touches an unsupported dataset edge")
        return (
            float(np.nanmean(lon[row_edge - 1 : row_edge + 1, col_edge - 1 : col_edge + 1])),
            float(np.nanmean(lat[row_edge - 1 : row_edge + 1, col_edge - 1 : col_edge + 1])),
        )

    vertices = [
        corner(rs.start, cs.start),
        corner(rs.start, cs.stop),
        corner(rs.stop, cs.stop),
        corner(rs.stop, cs.start),
    ]
    return Polygon(vertices, closed=True, fill=False, **kwargs)


def nc_window_polygon(
    ds: xr.Dataset,
    row: int,
    col: int,
    size: int,
    shift_lon: float = 0.0,
    shift_lat: float = 0.0,
    **kwargs: object,
) -> Polygon:
    lon = ds["lon"].values.astype(float) + shift_lon
    lat = ds["lat"].values.astype(float) + shift_lat
    return grid_window_polygon(lon, lat, row, col, size, **kwargs)


def shifted_window_polygon(
    src: rasterio.io.DatasetReader,
    row: int,
    col: int,
    size: int,
    **kwargs: object,
) -> Polygon:
    rs, cs = extraction_window_slices(row, col, size, src.height, src.width)
    pixel_corners = [
        (cs.start, rs.start),
        (cs.stop, rs.start),
        (cs.stop, rs.stop),
        (cs.start, rs.stop),
    ]
    projected = [src.transform * corner for corner in pixel_corners]
    transformer = Transformer.from_crs(src.crs, 4326, always_xy=True)
    lon, lat = transformer.transform(
        [point[0] for point in projected], [point[1] for point in projected]
    )
    return Polygon(list(zip(lon, lat)), closed=True, fill=False, **kwargs)


def build_corrected_coordinate_grids(
    datasets: dict[str, xr.Dataset],
    shifted: dict[str, rasterio.io.DatasetReader],
    enmap_shift: tuple[float, float],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    grids: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sensor, ds in datasets.items():
        if sensor == "S2":
            grids[sensor] = (
                ds["lon"].values.astype(float),
                ds["lat"].values.astype(float),
            )
        elif sensor == "EnMAP":
            grids[sensor] = (
                ds["lon"].values.astype(float) + enmap_shift[0],
                ds["lat"].values.astype(float) + enmap_shift[1],
            )
        else:
            src = shifted[sensor]
            rows, cols = np.indices((src.height, src.width), dtype=float)
            x = (
                src.transform.c
                + (cols + 0.5) * src.transform.a
                + (rows + 0.5) * src.transform.b
            )
            y = (
                src.transform.f
                + (cols + 0.5) * src.transform.d
                + (rows + 0.5) * src.transform.e
            )
            transformer = Transformer.from_crs(src.crs, 4326, always_xy=True)
            lon, lat = transformer.transform(x, y)
            grids[sensor] = (np.asarray(lon), np.asarray(lat))
    return grids


def plot_geolocated_rgb(
    ax: plt.Axes,
    rgb: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    view: tuple[float, float, float, float],
) -> None:
    """Draw only the local RGB subset on its actual per-pixel coordinates."""
    mask = (
        (lon >= view[0])
        & (lon <= view[1])
        & (lat >= view[2])
        & (lat <= view[3])
    )
    rows, cols = np.where(mask)
    if not rows.size:
        raise ValueError("No RGB pixels intersect the requested view")
    r0 = max(int(rows.min()) - 2, 0)
    r1 = min(int(rows.max()) + 3, lon.shape[0])
    c0 = max(int(cols.min()) - 2, 0)
    c1 = min(int(cols.max()) + 3, lon.shape[1])
    ax.pcolormesh(
        lon[r0:r1, c0:c1],
        lat[r0:r1, c0:c1],
        rgb[r0:r1, c0:c1],
        shading="nearest",
        rasterized=True,
        zorder=1,
    )


def align_rgb_to_coordinate_grid(
    sensor: str, rgb: np.ndarray, lon: np.ndarray, lat: np.ndarray
) -> np.ndarray:
    """Align a NetCDF RGB array with a shifted-raster coordinate grid.

    AROSICS can trim a single trailing row/column when it writes a corrected
    raster.  The source NetCDF still retains that boundary pixel.  Cropping
    this non-overlapping edge keeps RGB values and shifted coordinates paired
    without changing any selected target or extraction window.
    """
    if lon.shape != lat.shape:
        raise ValueError(f"{sensor} longitude/latitude grid shapes differ")
    expected = lon.shape
    actual = rgb.shape[:2]
    if actual == expected:
        return rgb
    row_delta = actual[0] - expected[0]
    col_delta = actual[1] - expected[1]
    if 0 <= row_delta <= 1 and 0 <= col_delta <= 1:
        return rgb[: expected[0], : expected[1], :]
    raise ValueError(
        f"{sensor} RGB {actual} cannot be aligned to coordinate grid {expected}"
    )

def nc_extent(
    ds: xr.Dataset, shift_lon: float = 0.0, shift_lat: float = 0.0
) -> tuple[float, float, float, float]:
    lon = ds["lon"].values.astype(float)
    lat = ds["lat"].values.astype(float)
    return (
        float(np.nanmin(lon) + shift_lon),
        float(np.nanmax(lon) + shift_lon),
        float(np.nanmin(lat) + shift_lat),
        float(np.nanmax(lat) + shift_lat),
    )


def target_extent(lon: float, lat: float, radius: float) -> tuple[float, float, float, float]:
    return lon - radius, lon + radius, lat - radius, lat + radius


def draw_corrected_pixel_grid(
    ax: plt.Axes,
    sensor: str,
    ds: xr.Dataset,
    shifted: rasterio.io.DatasetReader | None,
    row: int,
    col: int,
    enmap_shift: tuple[float, float],
) -> None:
    margin = 6 if sensor == "S2" else 15 if sensor == "Planet" else 3
    r0 = max(row - margin, 0)
    r1 = min(row + margin + 1, int(ds.sizes["y"]))
    c0 = max(col - margin, 0)
    c1 = min(col + margin + 1, int(ds.sizes["x"]))
    for rr in range(r0, r1):
        for cc in range(c0, c1):
            if shifted is not None:
                rect = shifted_window_polygon(shifted, rr, cc, 1)
            else:
                dx, dy = enmap_shift if sensor == "EnMAP" else (0.0, 0.0)
                rect = nc_window_polygon(
                    ds, rr, cc, 1, shift_lon=dx, shift_lat=dy
                )
            rect.set_edgecolor("white")
            rect.set_linewidth(0.22)
            rect.set_alpha(0.50)
            rect.set_zorder(3)
            ax.add_patch(rect)


def load_positions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["location"] = frame["location"].replace(
        {"W01": "Water", "WATER": "Water", "water": "Water"}
    )
    expected = {(sensor, location) for sensor in SENSORS for location in LOCATIONS}
    actual = set(zip(frame["sensor"], frame["location"]))
    if actual != expected:
        raise ValueError(f"Unexpected sensor/location rows in {path}")
    frame["window_size"] = frame["window"].str.split("x").str[0].astype(int)
    return frame


def make_figure(
    output: Path,
    datasets: dict[str, xr.Dataset],
    rgbs: dict[str, np.ndarray],
    bands: dict[str, tuple[int, int, int]],
    shifted: dict[str, rasterio.io.DatasetReader],
    coordinate_grids: dict[str, tuple[np.ndarray, np.ndarray]],
    positions: pd.DataFrame,
    enmap_shift: tuple[float, float],
    radius: float,
    pixel_grid: bool,
    raw_projected: dict[str, rasterio.io.DatasetReader] | None = None,
) -> None:
    fig, axes = plt.subplots(4, 4, figsize=(18.6, 17.1))
    for row_index, location in enumerate(LOCATIONS):
        reference = positions[
            positions["sensor"].eq("S2") & positions["location"].eq(location)
        ].iloc[0]
        reference_lon = float(reference["requested_lon"])
        reference_lat = float(reference["requested_lat"])
        view = target_extent(reference_lon, reference_lat, radius)

        for col_index, sensor in enumerate(SENSORS):
            ax = axes[row_index, col_index]
            ds = datasets[sensor]
            record = positions[
                positions["sensor"].eq(sensor)
                & positions["location"].eq(location)
            ].iloc[0]
            row = int(record["row"])
            col = int(record["col"])
            size = int(record["window_size"])
            if sensor == "S2":
                corrected_match = explicit_nc_match(ds, row, col)
            elif sensor == "EnMAP":
                dx, dy = enmap_shift
                original_match = explicit_nc_match(ds, row, col)
                corrected_match = Match(
                    row=row,
                    col=col,
                    lon=original_match.lon + dx,
                    lat=original_match.lat + dy,
                )
            else:
                corrected_match = shifted_match(shifted[sensor], row, col)

            corrected_lon, corrected_lat = coordinate_grids[sensor]
            plot_geolocated_rgb(
                ax,
                align_rgb_to_coordinate_grid(
                    sensor, rgbs[sensor], corrected_lon, corrected_lat
                ),
                corrected_lon,
                corrected_lat,
                view,
            )
            ax.set_xlim(view[0], view[1])
            ax.set_ylim(view[2], view[3])
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            ax.ticklabel_format(axis="both", style="plain", useOffset=False)
            if pixel_grid:
                ax.grid(False)
            else:
                ax.grid(True, color="0.5", alpha=0.30, linewidth=0.45)

            if pixel_grid:
                draw_corrected_pixel_grid(
                    ax,
                    sensor,
                    ds,
                    shifted.get(sensor),
                    row,
                    col,
                    enmap_shift,
                )

            if sensor == "S2":
                corrected_rect = nc_window_polygon(
                    ds,
                    row,
                    col,
                    size,
                    edgecolor="#00d084",
                    linewidth=1.6,
                    label=f"S2 reference ({size}x{size})",
                    zorder=6,
                )
            elif sensor == "EnMAP":
                dx, dy = enmap_shift
                corrected_rect = nc_window_polygon(
                    ds,
                    row,
                    col,
                    size,
                    shift_lon=dx,
                    shift_lat=dy,
                    edgecolor="#e32636",
                    linewidth=1.7,
                    label=f"After AROSICS ({size}x{size})",
                    zorder=6,
                )
                raw_rect = nc_window_polygon(
                    ds, row, col, size, edgecolor="#ffb000", linewidth=1.5,
                    linestyle="--", label=f"Original ({size}x{size})", zorder=7,
                )
                ax.add_patch(raw_rect)
            else:
                corrected_rect = shifted_window_polygon(
                    shifted[sensor],
                    row,
                    col,
                    size,
                    edgecolor="#e32636",
                    linewidth=1.7,
                    label=f"After AROSICS ({size}x{size})",
                    zorder=6,
                )
                if raw_projected is not None and sensor in raw_projected:
                    raw_rect = shifted_window_polygon(
                        raw_projected[sensor], row, col, size,
                        edgecolor="#ffb000", linewidth=1.5, linestyle="--",
                        label=f"Original ({size}x{size})", zorder=7,
                    )
                else:
                    raw_rect = nc_window_polygon(
                        ds, row, col, size, edgecolor="#ffb000", linewidth=1.5,
                        linestyle="--", label=f"Original ({size}x{size})", zorder=7,
                    )
                ax.add_patch(raw_rect)
            ax.add_patch(corrected_rect)
            reference_suffix = " · Reference" if sensor == "S2" else ""
            ax.set_title(
                f"{DISPLAY[location]} · {sensor} · {SENSOR_DATES[sensor]}"
                f"{reference_suffix}"
            )
            ax.legend(fontsize=5.8 if pixel_grid else 6.2, loc="upper right")

            if row_index == len(LOCATIONS) - 1:
                ax.text(
                    0.012,
                    0.018,
                    f"RGB: {bands[sensor][0]}/{bands[sensor][1]}/{bands[sensor][2]} nm",
                    transform=ax.transAxes,
                    fontsize=6,
                    bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none", "pad": 1.5},
                    zorder=9,
                )

    window_text = ", ".join(
        f"{sensor} {int(positions[positions['sensor'].eq(sensor)]['window_size'].iloc[0])}x"
        f"{int(positions[positions['sensor'].eq(sensor)]['window_size'].iloc[0])}"
        for sensor in SENSORS
    )
    fig.suptitle(
        ("Pixel-level visual check" if pixel_grid else "Four-sensor projection check")
        + f": {window_text}; S2 reference coordinates",
        y=0.992,
        fontsize=11,
    )
    fig.subplots_adjust(
        left=0.045,
        right=0.992,
        bottom=0.04,
        top=0.965,
        wspace=0.20,
        hspace=0.27,
    )
    fig.savefig(output, dpi=150, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def build_audit(
    datasets: dict[str, xr.Dataset],
    shifted: dict[str, rasterio.io.DatasetReader],
    positions: pd.DataFrame,
    enmap_shift: tuple[float, float],
) -> pd.DataFrame:
    geod = Geod(ellps="WGS84")
    rows: list[dict[str, object]] = []
    for location in LOCATIONS:
        reference = positions[
            positions["sensor"].eq("S2") & positions["location"].eq(location)
        ].iloc[0]
        requested_lon = float(reference["requested_lon"])
        requested_lat = float(reference["requested_lat"])
        for sensor in SENSORS:
            ds = datasets[sensor]
            record = positions[
                positions["sensor"].eq(sensor)
                & positions["location"].eq(location)
            ].iloc[0]
            row = int(record["row"])
            col = int(record["col"])
            size = int(record["window_size"])
            raw = nearest_nc_match(ds, requested_lon, requested_lat)
            raw_rect = nc_window_polygon(ds, raw.row, raw.col, size)
            if sensor == "S2":
                corrected = explicit_nc_match(ds, row, col)
                corrected_rect = nc_window_polygon(ds, row, col, size)
            elif sensor == "EnMAP":
                original = explicit_nc_match(ds, row, col)
                corrected = Match(
                    row=row,
                    col=col,
                    lon=original.lon + enmap_shift[0],
                    lat=original.lat + enmap_shift[1],
                )
                corrected_rect = nc_window_polygon(
                    ds,
                    row,
                    col,
                    size,
                    shift_lon=enmap_shift[0],
                    shift_lat=enmap_shift[1],
                )
            else:
                corrected = shifted_match(shifted[sensor], row, col)
                corrected_rect = shifted_window_polygon(
                    shifted[sensor], row, col, size
                )
            corrected_inside = MplPath(corrected_rect.get_xy()).contains_point(
                (requested_lon, requested_lat), radius=1e-12
            )
            raw_inside = MplPath(raw_rect.get_xy()).contains_point(
                (requested_lon, requested_lat), radius=1e-12
            )
            _, _, corrected_distance = geod.inv(
                requested_lon, requested_lat, corrected.lon, corrected.lat
            )
            _, _, raw_distance = geod.inv(
                requested_lon, requested_lat, raw.lon, raw.lat
            )
            rows.append(
                {
                    "location": location,
                    "sensor": sensor,
                    "requested_lon": requested_lon,
                    "requested_lat": requested_lat,
                    "window": record["window"],
                    "selected_row": row,
                    "selected_col": col,
                    "selected_original_lon": float(record["matched_lon_original_grid"]),
                    "selected_original_lat": float(record["matched_lat_original_grid"]),
                    "selected_corrected_lon": corrected.lon,
                    "selected_corrected_lat": corrected.lat,
                    "corrected_center_to_requested_m": corrected_distance,
                    "requested_inside_corrected_window": corrected_inside,
                    "original_nearest_row": raw.row,
                    "original_nearest_col": raw.col,
                    "original_nearest_lon": raw.lon,
                    "original_nearest_lat": raw.lat,
                    "original_nearest_center_to_requested_m": raw_distance,
                    "requested_inside_original_nearest_window": raw_inside,
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    configure_style()
    args = parse_args()
    root = args.root.resolve()
    output_root = root / "04_four_sensor_pixel_window_visual_check"
    output_root.mkdir(parents=True, exist_ok=True)
    enmap_info_path = root / ENMAP_COREG_INFO.relative_to(DEFAULT_ROOT)
    enmap_info = json.loads(enmap_info_path.read_text(encoding="utf-8"))
    # Use the map offset actually written by AROSICS correct_shifts(), not the
    # oppositely signed detected displacement in corrected_shifts_map.
    original_map = enmap_info["original map info"]
    updated_map = enmap_info["updated map info"]
    enmap_shift = (
        float(updated_map[3]) - float(original_map[3]),
        float(updated_map[4]) - float(original_map[4]),
    )

    with ExitStack() as stack:
        datasets = {
            sensor: stack.enter_context(xr.open_dataset(path))
            for sensor, path in SENSOR_PATHS.items()
        }
        shifted = {
            sensor: stack.enter_context(rasterio.open(path))
            for sensor, path in SHIFTED_RASTERS.items()
        }
        rgbs: dict[str, np.ndarray] = {}
        bands: dict[str, tuple[int, int, int]] = {}
        for sensor in SENSORS:
            rgbs[sensor], bands[sensor] = build_rgb(datasets[sensor])
        coordinate_grids = build_corrected_coordinate_grids(
            datasets, shifted, enmap_shift
        )

        for window_set in WINDOW_SETS:
            positions_path = (
                root
                / "03_target_water_rhorc_comparison_s2_reference"
                / window_set
                / "coordinates_and_windows_used.csv"
            )
            positions = load_positions(positions_path)
            outdir = output_root / window_set
            outdir.mkdir(parents=True, exist_ok=True)
            audit = build_audit(datasets, shifted, positions, enmap_shift)
            audit.to_csv(outdir / "pixel_window_visual_audit.csv", index=False)
            make_figure(
                outdir / "01_four_sensor_windows_medium_zoom.png",
                datasets,
                rgbs,
                bands,
                shifted,
                coordinate_grids,
                positions,
                enmap_shift,
                args.medium_radius_deg,
                pixel_grid=False,
            )
            make_figure(
                outdir / "02_four_sensor_windows_high_zoom.png",
                datasets,
                rgbs,
                bands,
                shifted,
                coordinate_grids,
                positions,
                enmap_shift,
                args.high_radius_deg,
                pixel_grid=False,
            )
            print(
                audit[
                    [
                        "location",
                        "sensor",
                        "window",
                        "selected_row",
                        "selected_col",
                        "corrected_center_to_requested_m",
                    ]
                ].to_string(index=False)
            )
            print(f"Saved outputs: {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
