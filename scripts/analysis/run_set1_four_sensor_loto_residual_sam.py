from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.path import Path as MplPath
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy.ndimage import (
    binary_closing,
    binary_erosion,
    binary_fill_holes,
    label,
)
from scipy.spatial import cKDTree
import xarray as xr

from extract_plot_4sensor_20260625_24_rhorc import (
    DEFAULT_ROOT,
    ENMAP_L2R,
    LOCATIONS,
    PLANET_L2R,
    PRISMA_L2R,
    S2_L2R,
    rhorc_bands,
)


TARGETS = ("T1", "T2", "T3")
WATER_ID = "W01"
MAP_BOUNDS = (26.5207, 26.5287, 39.0353, 39.0433)  # reference-style target zoom
ANGLE_PERCENTILES = (1.0, 5.0, 10.0)
AMPLITUDE_PERCENTILE = 95.0


@dataclass(frozen=True)
class SensorSpec:
    name: str
    date: str
    nc_path: Path
    window: int
    shifted_tif: Path | None = None
    enmap_info_path: Path | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Four-sensor leave-one-target-out residual SAM analysis."
    )
    parser.add_argument(
        "--set-number", type=int, choices=(1, 2, 3, 4, 5), default=1,
        help="Acquisition set to analyse (default: 1).",
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="Retained for backwards compatibility; paths are selected by --set-number.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Default: ROOT/06_set1_four_sensor_loto_residual_sam",
    )
    parser.add_argument(
        "--manual-shoreline-csv",
        type=Path,
        default=None,
        help="Optional common geographic shoreline line CSV to exclude before SAM.",
    )
    parser.add_argument(
        "--manual-buffer-m",
        type=float,
        default=0.0,
        help="Buffer around manual shoreline lines in metres.",
    )
    parser.add_argument(
        "--manual-polygons-json",
        type=Path,
        default=None,
        help="Optional sensor-specific geographic exclusion polygons in JSON.",
    )
    return parser.parse_args()


def set_paths(set_number: int) -> dict[str, object]:
    """Return native-resolution inputs and registration products for one SET."""
    project = Path(__file__).resolve().parents[2]
    configurations = {
        1: {
            "date": {"S2": "2026-06-25", "Planet": "2026-06-24", "EnMAP": "2026-06-25", "PRISMA": "2026-06-24"},
            "nc": {"S2": S2_L2R, "Planet": PLANET_L2R, "EnMAP": ENMAP_L2R, "PRISMA": PRISMA_L2R},
            "coreg": project / "DATA/coregistration_test/SET1_S2_20260625_ENMAP_20260625_PRISMA_20260624_PLANET_20260624/01_s2_reference_coregistration",
            "planet_shift": "03_planet_to_s2_verified_ws256/planet_rhorc_red_shifted_to_s2.tif",
            "prisma_shift": "02_prisma_to_s2_verified_ws256/prisma_rhorc_665_shifted_to_s2.tif",
            "enmap_info": "01_enmap_to_s2_verified_ws128/arosics_coreg_info.json",
            "window_dir": "02_baseline_30m",
        },
        2: {
            "date": {"S2": "2026-06-30", "Planet": "2026-06-30", "EnMAP": "2026-06-29", "PRISMA": "2026-06-30"},
            "nc": {"S2": "DATA/S2/03_20260630/03_acolite_rhorc/02_rhorc_output/01_s2_l2r_rhorc_roi/S2B_MSI_2026_06_30_09_09_29_T35SMD_L2R.nc", "Planet": "DATA/Planet/03_20260630/03_acolite_rhorc/02_rhorc_output/01_planet_l2r_rhorc/PlanetScope_250d_2026_06_30_09_45_19_L2R.nc", "EnMAP": "DATA/EnMAP/03_20260629/03_acolite_rhorc/02_rhorc_output/03_product_003_complete_l2r_rhorc/ENMAP_HSI_2026_06_29_09_40_05_L2R.nc", "PRISMA": "DATA/PRISMA/02_20260630/03_acolite_rhorc/02_rhorc_output/01_product_001_l2r_rhorc_roi/PRISMA_2026_06_30_09_15_31_L2R_epsg32635_30m.nc"},
            "coreg": project / "DATA/coregistration_test/SET2_S2_20260630_ENMAP_20260629_PRISMA_20260630_PLANET_20260630/01_s2_reference_coregistration",
            "planet_shift": "03d_planet_to_s2_verified_ws128/planet_rhorc_red_shifted_to_s2.tif", "prisma_shift": "02b_prisma_to_s2_target_local_ws256/prisma_rhorc_red_shifted_to_s2.tif", "enmap_info": "01d_enmap_to_s2_target_local_ws256/arosics_coreg_info.json", "window_dir": "02_comparison_30m",
        },
        3: {
            "date": {"S2": "2026-07-30", "Planet": "2026-07-31", "EnMAP": "2026-07-30", "PRISMA": "2026-07-29"},
            "nc": {"S2": "DATA/S2/04_20260730/03_acolite_rhorc/02_rhorc_output/01_s2_l2r_rhorc_roi/S2B_MSI_2026_07_30_09_09_32_T35SMD_L2R.nc", "Planet": "DATA/Planet/04_20260731/03_acolite_rhorc/02_rhorc_output/01_planet_l2r_rhorc_roi/PlanetScope_253c_2026_07_31_09_37_55_L2R.nc", "EnMAP": "DATA/EnMAP/05_20260730/03_acolite_rhorc/02_rhorc_output/02_product_002_complete_l2r_rhorc/ENMAP_HSI_2026_07_30_09_44_26_L2R.nc", "PRISMA": "DATA/PRISMA/04_20260729/03_acolite_rhorc/02_rhorc_output/04_product_001_l2r_rhorc_roi_epsg32635_30m_corrected/PRISMA_2026_07_29_09_15_23_L2R_epsg32635_30m.nc"},
            "coreg": project / "DATA/coregistration_test/SET3_S2_20260730_ENMAP_20260730_PRISMA_20260729_PLANET_20260731/01_s2_reference_coregistration",
            "planet_shift": "03e_planet_to_s2_projected_ws128/planet_rhorc_red_shifted_to_s2.tif", "prisma_shift": project / "DATA/coregistration_test/SET1_TO_SET4_FOUR_SENSOR_REFLECTANCE_RHORC/SET3/01_s2_reference_arosics/prisma_rhorc_red_shifted_to_s2.tif", "enmap_info": "01d_enmap_to_s2_target_local_ws256/arosics_coreg_info.json", "window_dir": "02_comparison_30m",
        },
        4: {
            "date": {"S2": "2026-08-04", "Planet": "2026-08-04", "EnMAP": "2026-08-03", "PRISMA": "2026-08-03"},
            "nc": {"S2": "DATA/S2/05_20260804/03_acolite_rhorc/02_rhorc_output/01_s2_l2r_rhorc_roi/S2C_MSI_2026_08_04_09_09_32_T35SMD_L2R.nc", "Planet": "DATA/Planet/05_20260804/03_acolite_rhorc/02_rhorc_output/01_planet_l2r_rhorc_roi/PlanetScope_24fe_2026_08_04_09_36_11_L2R.nc", "EnMAP": "DATA/EnMAP/06_20260803/03_acolite_rhorc/02_rhorc_output/02_product_002_complete_l2r_rhorc/ENMAP_HSI_2026_08_03_09_48_04_L2R.nc", "PRISMA": "DATA/PRISMA/05_20260803/03_acolite_rhorc/02_rhorc_output/04_product_001_l2r_rhorc_roi_epsg32635_30m_corrected/PRISMA_2026_08_03_09_02_09_L2R_epsg32635_30m.nc"},
            "coreg": project / "DATA/coregistration_test/SET4_S2_20260804_ENMAP_20260803_PRISMA_20260803_PLANET_20260804/01_s2_reference_coregistration",
            "planet_shift": "03d_planet_to_s2_projected_ws128/planet_rhorc_red_shifted_to_s2.tif", "prisma_shift": project / "DATA/coregistration_test/SET1_TO_SET4_FOUR_SENSOR_REFLECTANCE_RHORC/SET4/01_s2_reference_arosics/prisma_rhorc_red_shifted_to_s2.tif", "enmap_info": "01d_enmap_to_s2_target_local_ws256/arosics_coreg_info.json", "window_dir": "02_comparison_30m",
        },
        5: {
            "date": {"S2": "2026-08-14", "Planet": "2026-08-14", "EnMAP": "2026-08-14", "PRISMA": "2026-08-15"},
            "nc": {"S2": "DATA/S2/06_20260814/03_acolite_rhorc/02_rhorc_output/01_s2_l2r_rhorc_roi/S2C_MSI_2026_08_14_09_09_30_T35SMD_L2R.nc", "Planet": "DATA/Planet/06_20260814/03_acolite_rhorc/02_rhorc_output/01_planet_l2r_rhorc_roi/PlanetScope_2575_2026_08_14_09_04_13_L2R.nc", "EnMAP": "DATA/EnMAP/07_20260814/03_acolite_rhorc/02_rhorc_output/02_product_002_complete_l2r_rhorc/ENMAP_HSI_2026_08_14_09_33_49_L2R.nc", "PRISMA": "DATA/PRISMA/07_20260815/03_acolite_rhorc/02_rhorc_output/02_product_001_l2r_rhorc_roi_epsg32635_30m/PRISMA_2026_08_15_09_08_38_L2R_epsg32635_30m.nc"},
            "coreg": project / "DATA/coregistration_test/SET5_S2_20260814_ENMAP_20260814_PRISMA_20260815_PLANET_20260814/01_s2_reference_coregistration",
            "planet_shift": "03e_planet_to_s2_projected_ws128/planet_rhorc_red_shifted_to_s2.tif", "prisma_shift": "01_s2_reference_arosics/prisma_rhorc_665_shifted_to_s2.tif", "enmap_info": "01d_enmap_to_s2_target_local_ws256/arosics_coreg_info.json", "window_dir": "02_comparison_30m",
        },
    }
    config = configurations[set_number]
    config["nc"] = {name: path if isinstance(path, Path) else project / path for name, path in config["nc"].items()}
    coreg = config["coreg"]
    for key in ("planet_shift", "prisma_shift"):
        if not isinstance(config[key], Path):
            config[key] = coreg / config[key]
    config["enmap_info"] = coreg / config["enmap_info"]
    return config


def cells_for_set(set_number: int, config: dict[str, object]) -> dict[str, dict[str, tuple[int, int]]]:
    project = Path(__file__).resolve().parents[2]
    csv_path = project / "DATA/coregistration_test/SET1_TO_SET4_FOUR_SENSOR_REFLECTANCE_RHORC" / f"SET{set_number}" / "03_target_water_rhorc_comparison_s2_reference" / str(config["window_dir"]) / "coordinates_and_windows_used.csv"
    positions = pd.read_csv(csv_path)
    positions["location"] = positions["location"].replace({"Water": WATER_ID, "WATER": WATER_ID})
    result: dict[str, dict[str, tuple[int, int]]] = {}
    for sensor, rows in positions.groupby("sensor"):
        indexed = rows.set_index("location")
        missing = set((*TARGETS, WATER_ID)).difference(indexed.index)
        if missing:
            raise RuntimeError(f"SET{set_number}/{sensor}: missing locations {sorted(missing)}")
        result[str(sensor)] = {name: (int(indexed.loc[name, "row"]), int(indexed.loc[name, "col"])) for name in (*TARGETS, WATER_ID)}
    return result


def specs(config: dict[str, object]) -> tuple[SensorSpec, ...]:
    dates = config["date"]
    files = config["nc"]
    return (
        SensorSpec("S2", dates["S2"], files["S2"], 1),
        SensorSpec("Planet", dates["Planet"], files["Planet"], 1, config["planet_shift"]),
        SensorSpec("EnMAP", dates["EnMAP"], files["EnMAP"], 1, enmap_info_path=config["enmap_info"]),
        SensorSpec("PRISMA", dates["PRISMA"], files["PRISMA"], 1, config["prisma_shift"]),
    )


def unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Cannot normalize a zero/non-finite residual spectrum.")
    return vector / norm


def consensus(vectors: np.ndarray) -> np.ndarray:
    return unit(np.mean(np.vstack([unit(row) for row in vectors]), axis=0))


def sam_map(cube: np.ndarray, template: np.ndarray) -> np.ndarray:
    dot = np.einsum("ijk,k->ij", cube, template)
    norms = np.linalg.norm(cube, axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        cosine = dot / norms
    angle = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    angle[(norms <= 1e-12) | ~np.isfinite(norms)] = np.nan
    return angle


def band_selection(sensor: str, ds: xr.Dataset) -> list[tuple[int, str]]:
    selected: list[tuple[int, str]] = []
    for wavelength, variable in rhorc_bands(ds):
        if not (400 <= wavelength <= 2400):
            continue
        if sensor in {"S2", "Planet"}:
            if wavelength <= 900:
                selected.append((wavelength, variable))
            continue
        if sensor == "EnMAP" and 900 <= wavelength <= 1000:
            continue
        if 1350 <= wavelength <= 1500 or 1800 <= wavelength <= 2050:
            continue
        selected.append((wavelength, variable))
    if len(selected) < 6:
        raise RuntimeError(f"{sensor}: only {len(selected)} usable rhorc bands")
    return selected


def nearest_band(bands: list[tuple[int, str]], wavelength: float) -> str:
    return min(bands, key=lambda item: abs(item[0] - wavelength))[1]


def corrected_full_lonlat(
    spec: SensorSpec,
    ds: xr.Dataset,
) -> tuple[np.ndarray, np.ndarray]:
    if spec.shifted_tif is not None:
        with rasterio.open(spec.shifted_tif) as src:
            if (src.height, src.width) != (int(ds.sizes["y"]), int(ds.sizes["x"])):
                raise RuntimeError(f"{spec.name}: shifted raster and L2R shapes differ")
            rows, cols = np.indices((src.height, src.width))
            east, north = rasterio.transform.xy(
                src.transform, rows, cols, offset="center"
            )
            transformer = Transformer.from_crs(src.crs, 4326, always_xy=True)
            lon, lat = transformer.transform(np.asarray(east), np.asarray(north))
            shape = (src.height, src.width)
            return (
                np.asarray(lon, float).reshape(shape),
                np.asarray(lat, float).reshape(shape),
            )

    lon = ds["lon"].values.astype(float)
    lat = ds["lat"].values.astype(float)
    if spec.name == "EnMAP":
        if spec.enmap_info_path is None:
            raise RuntimeError("EnMAP coregistration metadata was not configured")
        info = json.loads(spec.enmap_info_path.read_text(encoding="utf-8"))
        original = info["original map info"]
        updated = info["updated map info"]
        lon = lon + (float(updated[3]) - float(original[3]))
        lat = lat + (float(updated[4]) - float(original[4]))
    return lon, lat


def crop_slices(
    lon: np.ndarray,
    lat: np.ndarray,
    bounds: tuple[float, float, float, float],
    padding: int,
) -> tuple[slice, slice]:
    west, east, south, north = bounds
    inside = (
        np.isfinite(lon)
        & np.isfinite(lat)
        & (lon >= west)
        & (lon <= east)
        & (lat >= south)
        & (lat <= north)
    )
    rows, cols = np.where(inside)
    if rows.size == 0:
        raise RuntimeError("Requested common ROI is outside the sensor grid")
    r0 = max(0, int(rows.min()) - padding)
    r1 = min(lon.shape[0], int(rows.max()) + padding + 1)
    c0 = max(0, int(cols.min()) - padding)
    c1 = min(lon.shape[1], int(cols.max()) + padding + 1)
    return slice(r0, r1), slice(c0, c1)


def moving_window(
    array: np.ndarray,
    row_slice: slice,
    col_slice: slice,
    size: int,
) -> np.ndarray:
    if size == 1:
        return array[row_slice, col_slice].astype(float)
    r0, r1 = int(row_slice.start), int(row_slice.stop)
    c0, c1 = int(col_slice.start), int(col_slice.stop)
    before = size // 2
    after = size - before
    if r0 < before or c0 < before or r1 + after - 1 > array.shape[0] or c1 + after - 1 > array.shape[1]:
        raise RuntimeError("Moving window reaches a source-grid edge")
    expanded = array[
        r0 - before : r1 + after - 1,
        c0 - before : c1 + after - 1,
    ].astype(float)
    windows = np.lib.stride_tricks.sliding_window_view(expanded, (size, size))
    with np.errstate(invalid="ignore"):
        return np.nanmean(windows, axis=(-2, -1))


def window_value(array: np.ndarray, row: int, col: int, size: int) -> float:
    before = size // 2
    after = size - before
    values = array[row - before : row + after, col - before : col + after]
    return float(np.nanmean(values))


def largest_component(mask: np.ndarray) -> np.ndarray:
    labels, count = label(mask, structure=np.ones((3, 3), dtype=int))
    if count == 0:
        return mask.copy()
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def build_s2_master_mask(s2_path: Path, index_name: str = "NDWI") -> dict[str, object]:
    """Build one S2-derived water mask for all four sensor grids."""
    with xr.open_dataset(s2_path) as ds:
        lon = ds["lon"].values.astype(float)
        lat = ds["lat"].values.astype(float)
        row_slice, col_slice = crop_slices(lon, lat, MAP_BOUNDS, padding=6)
        lon = lon[row_slice, col_slice]
        lat = lat[row_slice, col_slice]
        bands = rhorc_bands(ds)
        green_name = nearest_band(bands, 560.0)
        nir_name = nearest_band(bands, 865.0)
        green = ds[green_name].values.astype(float)[row_slice, col_slice]
        if index_name.upper() == "NDWI":
            second = ds[nir_name].values.astype(float)[row_slice, col_slice]
        elif index_name.upper() == "MNDWI":
            second = ds["rhorc_1612"].values.astype(float)[row_slice, col_slice]
        else:
            raise ValueError(f"Unsupported mask index: {index_name}")
    with np.errstate(divide="ignore", invalid="ignore"):
        index = (green - second) / (green + second)
    water = np.isfinite(index) & (index > 0.0)
    water = largest_component(water)
    water = binary_fill_holes(binary_closing(water, iterations=1))
    points = np.column_stack((lon.ravel(), lat.ravel()))
    finite = np.isfinite(points).all(axis=1)
    return {
        "tree": cKDTree(points[finite]),
        "water": water.ravel()[finite],
        "index_name": index_name.upper(),
        "lon_grid": lon,
        "lat_grid": lat,
        "water_grid": water,
        "index_grid": index,
    }


def sample_s2_master(
    master: dict[str, object],
    lon: np.ndarray,
    lat: np.ndarray,
) -> np.ndarray:
    points = np.column_stack((lon.ravel(), lat.ravel()))
    _, indices = master["tree"].query(points, k=1)
    return np.asarray(master["water"], dtype=bool)[indices].reshape(lon.shape)


def build_native_ndwi_mask(
    ds: xr.Dataset,
    all_bands: list[tuple[int, str]],
    row_slice: slice,
    col_slice: slice,
) -> tuple[np.ndarray, str]:
    """Return the sensor-native Green/NIR NDWI water mask for the plotting ROI."""
    green_name = nearest_band(all_bands, 560.0)
    nir_name = nearest_band(all_bands, 865.0)
    green = ds[green_name].values.astype(float)[row_slice, col_slice]
    nir = ds[nir_name].values.astype(float)[row_slice, col_slice]
    with np.errstate(divide="ignore", invalid="ignore"):
        ndwi = (green - nir) / (green + nir)
    water = np.isfinite(ndwi) & (ndwi > 0.0)
    water = largest_component(water)
    water = binary_fill_holes(binary_closing(water, iterations=1))
    return water, f"native NDWI ({green_name.replace('rhorc_', '')}/{nir_name.replace('rhorc_', '')} nm)"


def load_manual_shoreline_csv(path: Path | None) -> dict[str, np.ndarray]:
    if path is None:
        return {}
    frame = pd.read_csv(path)
    required = {"line_id", "order", "longitude", "latitude"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            f"Manual shoreline CSV is missing columns: {sorted(missing)}"
        )
    lines: dict[str, np.ndarray] = {}
    for line_id, group in frame.sort_values(["line_id", "order"]).groupby("line_id"):
        points = group[["longitude", "latitude"]].to_numpy(dtype=float)
        if len(points) >= 2:
            lines[str(line_id)] = points
    if not lines:
        raise ValueError(f"No usable shoreline lines found in {path}")
    return lines


def manual_shoreline_exclusion_mask(
    lon: np.ndarray,
    lat: np.ndarray,
    lines: dict[str, np.ndarray],
    buffer_m: float,
) -> np.ndarray:
    if not lines or buffer_m <= 0:
        return np.zeros(lon.shape, dtype=bool)
    mean_lat = float(np.nanmean(lat))
    lon_scale = 111320.0 * np.cos(np.deg2rad(mean_lat))
    lat_scale = 111320.0
    dense_points: list[np.ndarray] = []
    for points in lines.values():
        for start, end in zip(points[:-1], points[1:]):
            start_xy = np.array([start[0] * lon_scale, start[1] * lat_scale])
            end_xy = np.array([end[0] * lon_scale, end[1] * lat_scale])
            distance = float(np.linalg.norm(end_xy - start_xy))
            count = max(2, int(np.ceil(distance / 5.0)) + 1)
            fraction = np.linspace(0.0, 1.0, count)[:, None]
            dense_points.append(start_xy + fraction * (end_xy - start_xy))
    shoreline_xy = np.vstack(dense_points)
    tree = cKDTree(shoreline_xy)
    points_xy = np.column_stack(
        (lon.ravel() * lon_scale, lat.ravel() * lat_scale)
    )
    distance, _ = tree.query(points_xy, k=1)
    return (distance <= buffer_m).reshape(lon.shape)


def load_manual_polygons_json(path: Path | None) -> dict[str, list[np.ndarray]]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    polygons: dict[str, list[np.ndarray]] = {}
    for sensor, sensor_polygons in payload.items():
        parsed: list[np.ndarray] = []
        for polygon in sensor_polygons:
            points = np.asarray(polygon, dtype=float)
            if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
                raise ValueError(f"Invalid polygon for {sensor}")
            parsed.append(points)
        polygons[str(sensor)] = parsed
    return polygons


def manual_polygon_exclusion_mask(
    lon: np.ndarray,
    lat: np.ndarray,
    polygons: list[np.ndarray],
) -> np.ndarray:
    if not polygons:
        return np.zeros(lon.shape, dtype=bool)
    points = np.column_stack((lon.ravel(), lat.ravel()))
    excluded = np.zeros(len(points), dtype=bool)
    for polygon in polygons:
        # A small positive radius includes pixels whose centres fall directly
        # on the hand-drawn polygon boundary as part of the exclusion.
        excluded |= MplPath(polygon).contains_points(points, radius=1e-5)
    return excluded.reshape(lon.shape)


def stretch_rgb(rgb: np.ndarray, water: np.ndarray) -> np.ndarray:
    result = np.empty_like(rgb, dtype=float)
    valid_domain = np.isfinite(rgb).all(axis=2)
    sample_mask = valid_domain & (water | ~water)
    for index in range(3):
        values = rgb[:, :, index][sample_mask]
        low, high = np.nanpercentile(values, [2, 98])
        if not np.isfinite(high - low) or high <= low:
            low, high = np.nanmin(values), np.nanmax(values)
        result[:, :, index] = np.clip((rgb[:, :, index] - low) / (high - low), 0, 1)
    result[~valid_domain] = 0
    return result


def centres_to_edges(centres: np.ndarray) -> np.ndarray:
    """Convert a 2-D geolocation-centre grid to an extrapolated corner grid."""
    values = np.asarray(centres, dtype=float)
    if min(values.shape) < 2:
        raise ValueError("At least a 2x2 centre grid is required")
    padded = np.pad(values, 1, mode="edge")
    padded[0, 1:-1] = 2.0 * values[0, :] - values[1, :]
    padded[-1, 1:-1] = 2.0 * values[-1, :] - values[-2, :]
    padded[1:-1, 0] = 2.0 * values[:, 0] - values[:, 1]
    padded[1:-1, -1] = 2.0 * values[:, -1] - values[:, -2]
    padded[0, 0] = 2.0 * padded[1, 1] - padded[2, 2]
    padded[0, -1] = 2.0 * padded[1, -2] - padded[2, -3]
    padded[-1, 0] = 2.0 * padded[-2, 1] - padded[-3, 2]
    padded[-1, -1] = 2.0 * padded[-2, -2] - padded[-3, -3]
    return 0.25 * (
        padded[:-1, :-1]
        + padded[1:, :-1]
        + padded[:-1, 1:]
        + padded[1:, 1:]
    )


def window_polygon(
    lon_edges: np.ndarray,
    lat_edges: np.ndarray,
    row: int,
    col: int,
    size: int,
) -> np.ndarray | None:
    before = size // 2
    after = size - before
    r0, r1 = row - before, row + after
    c0, c1 = col - before, col + after
    if r0 < 0 or c0 < 0 or r1 >= lon_edges.shape[0] or c1 >= lon_edges.shape[1]:
        return None
    return np.asarray(
        [
            [lon_edges[r0, c0], lat_edges[r0, c0]],
            [lon_edges[r0, c1], lat_edges[r0, c1]],
            [lon_edges[r1, c1], lat_edges[r1, c1]],
            [lon_edges[r1, c0], lat_edges[r1, c0]],
            [lon_edges[r0, c0], lat_edges[r0, c0]],
        ],
        dtype=float,
    )


def local_cell_areas_m2(lon_edges: np.ndarray, lat_edges: np.ndarray) -> np.ndarray:
    """Approximate geographic cell areas in the small study ROI (m²)."""
    latitude0 = float(np.nanmean(lat_edges))
    x = lon_edges * (111320.0 * np.cos(np.deg2rad(latitude0)))
    y = lat_edges * 110574.0
    return 0.5 * np.abs(
        x[:-1, :-1] * y[:-1, 1:]
        + x[:-1, 1:] * y[1:, 1:]
        + x[1:, 1:] * y[1:, :-1]
        + x[1:, :-1] * y[:-1, :-1]
        - y[:-1, :-1] * x[:-1, 1:]
        - y[:-1, 1:] * x[1:, 1:]
        - y[1:, 1:] * x[1:, :-1]
        - y[1:, :-1] * x[:-1, :-1]
    )


def draw_candidate_pixels(
    ax: plt.Axes,
    result: dict[str, object],
    gate: np.ndarray,
    color: str = "#ef3b2c",
) -> None:
    spec: SensorSpec = result["spec"]
    lon_edges = np.asarray(result["lon_edges"])
    lat_edges = np.asarray(result["lat_edges"])
    segments: list[np.ndarray] = []
    rows, cols = np.where(gate)
    for row, col in zip(rows, cols):
        polygon = window_polygon(lon_edges, lat_edges, int(row), int(col), 1)
        if polygon is not None:
            segments.append(polygon)
    if segments:
        ax.add_collection(
            LineCollection(
                segments,
                colors=color,
                linewidths=0.55 if spec.name == "Planet" else 0.9,
                alpha=0.72,
                zorder=6,
            )
        )


def draw_selected_target_pixel(
    ax: plt.Axes,
    result: dict[str, object],
    target: str,
    color: str = "#ef3b2c",
    linewidth: float = 1.7,
    facecolor: str = "none",
    alpha: float = 1.0,
    linestyle: str = "solid",
) -> np.ndarray:
    spec: SensorSpec = result["spec"]
    source_row, source_col = result["cells"][target]
    local_row = int(source_row) - int(result["row0"])
    local_col = int(source_col) - int(result["col0"])
    polygon = window_polygon(
        np.asarray(result["lon_edges"]),
        np.asarray(result["lat_edges"]),
        local_row,
        local_col,
        1,
    )
    if polygon is None:
        raise RuntimeError(f"{spec.name}/{target}: candidate pixel outside plotting crop")
    ax.add_patch(
        Polygon(
            polygon[:-1],
            closed=True,
            facecolor=facecolor,
            edgecolor=color,
            linewidth=linewidth,
            linestyle=linestyle,
            alpha=alpha,
            zorder=9,
        )
    )
    return polygon


def mark_square(mask: np.ndarray, row: int, col: int, radius: int) -> None:
    r0, r1 = max(0, row - radius), min(mask.shape[0], row + radius + 1)
    c0, c1 = max(0, col - radius), min(mask.shape[1], col + radius + 1)
    if r0 < r1 and c0 < c1:
        mask[r0:r1, c0:c1] = True


def analyze_sensor(
    spec: SensorSpec,
    cells: dict[str, tuple[int, int]],
    master_mask: dict[str, object],
    manual_shoreline_lines: dict[str, np.ndarray] | None = None,
    manual_buffer_m: float = 0.0,
    manual_polygons: list[np.ndarray] | None = None,
) -> dict[str, object]:
    with xr.open_dataset(spec.nc_path) as ds:
        lon_full, lat_full = corrected_full_lonlat(spec, ds)
        # A SET1-only two-pixel margin can remove every valid control cell on
        # coarser later-date grids.  Keep a common 14-pixel native margin so
        # each target neighbourhood has an independent surrounding-water null.
        padding = max(spec.window // 2 + 2, 14)
        row_slice, col_slice = crop_slices(lon_full, lat_full, MAP_BOUNDS, padding)
        r0, r1 = int(row_slice.start), int(row_slice.stop)
        c0, c1 = int(col_slice.start), int(col_slice.stop)
        lon = lon_full[row_slice, col_slice]
        lat = lat_full[row_slice, col_slice]
        all_bands = rhorc_bands(ds)
        selected = band_selection(spec.name, ds)

        # Use one SET-specific S2 NDWI water domain on every registered grid.
        # Native NDWI can leave no usable PRISMA control cells on later SETs;
        # a common domain makes the five-set control null comparable.
        water = sample_s2_master(master_mask, lon, lat)
        mask_label = "SET-specific S2 NDWI projected to registered grid"
        manual_exclusion = manual_shoreline_exclusion_mask(
            lon,
            lat,
            manual_shoreline_lines or {},
            manual_buffer_m,
        )
        manual_exclusion |= manual_polygon_exclusion_mask(
            lon,
            lat,
            manual_polygons or [],
        )
        if np.any(manual_exclusion):
            water = water & ~manual_exclusion
            if manual_polygons:
                mask_label += " + sensor-specific manual polygon exclusion"
            if manual_shoreline_lines and manual_buffer_m > 0:
                mask_label += f" + common manual shoreline exclusion ({manual_buffer_m:g} m)"
        lon_edges = centres_to_edges(lon)
        lat_edges = centres_to_edges(lat)
        cell_area_m2 = local_cell_areas_m2(lon_edges, lat_edges)

        rgb_names = [nearest_band(all_bands, value) for value in (665, 560, 490)]
        rgb = np.dstack(
            [ds[name].values.astype(float)[row_slice, col_slice] for name in rgb_names]
        )

        cube_layers: list[np.ndarray] = []
        water_spectrum: list[float] = []
        target_spectra: dict[str, list[float]] = {target: [] for target in TARGETS}
        kept_bands: list[tuple[int, str]] = []
        for wavelength, variable in selected:
            array = ds[variable].values.astype(float)
            water_value = window_value(array, *cells[WATER_ID], spec.window)
            target_values = {
                target: window_value(array, *cells[target], spec.window)
                for target in TARGETS
            }
            layer = moving_window(array, row_slice, col_slice, spec.window)
            if not np.isfinite(water_value):
                continue
            if not all(np.isfinite(value) for value in target_values.values()):
                continue
            if float(np.mean(np.isfinite(layer))) < 0.95:
                continue
            kept_bands.append((wavelength, variable))
            cube_layers.append(layer)
            water_spectrum.append(water_value)
            for target in TARGETS:
                target_spectra[target].append(target_values[target])

    cube = np.dstack(cube_layers)
    water_vector = np.asarray(water_spectrum, dtype=float)
    residual = cube - water_vector.reshape(1, 1, -1)
    target_residuals = np.vstack(
        [np.asarray(target_spectra[target]) - water_vector for target in TARGETS]
    )

    exclusion = np.zeros(water.shape, dtype=bool)
    target_exclusion = np.zeros(water.shape, dtype=bool)
    footprint_radius = max(1, spec.window // 2)
    buffer_radius = footprint_radius + 2
    for name in (*TARGETS, WATER_ID):
        source_row, source_col = cells[name]
        local_row, local_col = source_row - r0, source_col - c0
        mark_square(exclusion, local_row, local_col, buffer_radius)
        if name in TARGETS:
            mark_square(target_exclusion, local_row, local_col, buffer_radius)

    eroded = binary_erosion(water, iterations=max(1, footprint_radius))
    finite_cube = np.isfinite(residual).all(axis=2)
    control_domain = eroded & ~exclusion & finite_cube
    evaluation_domain = water & finite_cube
    for target in TARGETS:
        source_row, source_col = cells[target]
        mark_square(
            evaluation_domain,
            source_row - r0,
            source_col - c0,
            footprint_radius,
        )
        mark_square(
            water,
            source_row - r0,
            source_col - c0,
            footprint_radius,
        )

    evaluations: list[dict[str, object]] = []
    score_rows: list[dict[str, object]] = []
    candidate_rows: list[dict[str, object]] = []
    for heldout_index, heldout in enumerate(TARGETS):
        references = [index for index in range(3) if index != heldout_index]
        template = consensus(target_residuals[references, :])
        angle = sam_map(residual, template)
        rms = np.sqrt(np.nanmean(residual ** 2, axis=2))
        control = control_domain & np.isfinite(angle) & np.isfinite(rms)
        if int(control.sum()) < 20:
            raise RuntimeError(f"{spec.name}/{heldout}: only {int(control.sum())} controls")
        control_angle = angle[control]
        control_rms = rms[control]
        angle_thresholds = np.nanpercentile(control_angle, ANGLE_PERCENTILES)
        rms_threshold = float(np.nanpercentile(control_rms, AMPLITUDE_PERCENTILE))
        evaluation_water_area_m2 = float(np.nansum(cell_area_m2[evaluation_domain]))

        source_row, source_col = cells[heldout]
        local_row, local_col = source_row - r0, source_col - c0
        target_angle = float(angle[local_row, local_col])
        target_rms = float(rms[local_row, local_col])
        angle_rank = 100.0 * float(np.mean(control_angle <= target_angle))
        rms_rank = 100.0 * float(np.mean(control_rms <= target_rms))
        target_matched = evaluation_domain & np.isfinite(angle) & (angle <= target_angle)

        gates: dict[str, np.ndarray] = {}
        angle_gates: dict[str, np.ndarray] = {}
        counts: dict[str, int] = {}
        angle_counts: dict[str, int] = {}
        false_counts: dict[str, int] = {}
        angle_false_counts: dict[str, int] = {}
        passes: dict[str, bool] = {}
        angle_passes: dict[str, bool] = {}
        for percentile, threshold in zip(ANGLE_PERCENTILES, angle_thresholds):
            key = f"P{int(percentile):02d}"
            angle_gate = (
                evaluation_domain
                & np.isfinite(angle)
                & (angle <= float(threshold))
            )
            gate = (
                angle_gate
                & np.isfinite(rms)
                & (rms >= rms_threshold)
            )
            angle_gates[key] = angle_gate
            gates[key] = gate
            angle_counts[key] = int(angle_gate.sum())
            counts[key] = int(gate.sum())
            angle_false_counts[key] = int((angle_gate & ~target_exclusion).sum())
            false_counts[key] = int((gate & ~target_exclusion).sum())
            angle_area = float(np.nansum(cell_area_m2[angle_gate]))
            angle_false_area = float(
                np.nansum(cell_area_m2[angle_gate & ~target_exclusion])
            )
            gate_area = float(np.nansum(cell_area_m2[gate]))
            false_area = float(np.nansum(cell_area_m2[gate & ~target_exclusion]))
            angle_passes[key] = bool(target_angle <= float(threshold))
            passes[key] = bool(
                target_angle <= float(threshold) and target_rms >= rms_threshold
            )
            # Stored below using the percentile key, after all gates are built.
            if percentile == 1.0:
                p01_area, p01_false_area, p01_joint_area, p01_joint_false_area = (
                    angle_area,
                    angle_false_area,
                    gate_area,
                    false_area,
                )
            elif percentile == 5.0:
                p05_area, p05_false_area, p05_joint_area, p05_joint_false_area = (
                    angle_area,
                    angle_false_area,
                    gate_area,
                    false_area,
                )
            else:
                p10_area, p10_false_area, p10_joint_area, p10_joint_false_area = (
                    angle_area,
                    angle_false_area,
                    gate_area,
                    false_area,
                )

        evaluation = {
            "sensor": spec.name,
            "date": spec.date,
            "window": f"{spec.window}x{spec.window}",
            "heldout": heldout,
            "reference_targets": "+".join(TARGETS[index] for index in references),
            "bands": len(kept_bands),
            "target_sam_deg": target_angle,
            "water_angle_percentile": angle_rank,
            "target_residual_rms": target_rms,
            "water_rms_percentile": rms_rank,
            "water_controls_n": int(control.sum()),
            "water_sam_p01_deg": float(angle_thresholds[0]),
            "water_sam_p05_deg": float(angle_thresholds[1]),
            "water_sam_p10_deg": float(angle_thresholds[2]),
            "water_residual_rms_p95": rms_threshold,
            "candidate_n_p01_angle": angle_counts["P01"],
            "candidate_n_p05_angle": angle_counts["P05"],
            "candidate_n_p10_angle": angle_counts["P10"],
            "evaluation_water_area_m2": evaluation_water_area_m2,
            "candidate_area_p01_angle_m2": p01_area,
            "candidate_area_p05_angle_m2": p05_area,
            "candidate_area_p10_angle_m2": p10_area,
            "false_candidate_area_p01_angle_m2": p01_false_area,
            "false_candidate_area_p05_angle_m2": p05_false_area,
            "false_candidate_area_p10_angle_m2": p10_false_area,
            "candidate_water_fraction_p01_angle_pct": 100.0 * p01_area / evaluation_water_area_m2,
            "candidate_water_fraction_p05_angle_pct": 100.0 * p05_area / evaluation_water_area_m2,
            "candidate_water_fraction_p10_angle_pct": 100.0 * p10_area / evaluation_water_area_m2,
            "false_candidate_water_fraction_p05_angle_pct": 100.0 * p05_false_area / evaluation_water_area_m2,
            "candidate_n_p01_joint": counts["P01"],
            "candidate_n_p05_joint": counts["P05"],
            "candidate_n_p10_joint": counts["P10"],
            "false_candidate_n_p01_joint": false_counts["P01"],
            "false_candidate_n_p05_joint": false_counts["P05"],
            "false_candidate_n_p10_joint": false_counts["P10"],
            "false_candidate_n_p01_angle": angle_false_counts["P01"],
            "false_candidate_n_p05_angle": angle_false_counts["P05"],
            "false_candidate_n_p10_angle": angle_false_counts["P10"],
            "heldout_pass_p01_angle": angle_passes["P01"],
            "heldout_pass_p05_angle": angle_passes["P05"],
            "heldout_pass_p10_angle": angle_passes["P10"],
            "heldout_pass_p01_joint": passes["P01"],
            "heldout_pass_p05_joint": passes["P05"],
            "heldout_pass_p10_joint": passes["P10"],
            "target_matched_candidate_n": int(target_matched.sum()),
            "target_matched_false_candidate_n": int(
                (target_matched & ~target_exclusion).sum()
            ),
        }
        evaluations.append(evaluation)

        control_rows, control_cols = np.where(control)
        for rr, cc in zip(control_rows, control_cols):
            score_rows.append(
                {
                    "sensor": spec.name,
                    "heldout": heldout,
                    "lon": float(lon[rr, cc]),
                    "lat": float(lat[rr, cc]),
                    "sam_deg": float(angle[rr, cc]),
                    "residual_rms": float(rms[rr, cc]),
                }
            )
        cand_rows, cand_cols = np.where(angle_gates["P10"])
        for rr, cc in zip(cand_rows, cand_cols):
            candidate_rows.append(
                {
                    "sensor": spec.name,
                    "heldout": heldout,
                    "lon": float(lon[rr, cc]),
                    "lat": float(lat[rr, cc]),
                    "sam_deg": float(angle[rr, cc]),
                    "residual_rms": float(rms[rr, cc]),
                    "outside_all_target_buffers": bool(~target_exclusion[rr, cc]),
                    "p01_angle": bool(angle_gates["P01"][rr, cc]),
                    "p05_angle": bool(angle_gates["P05"][rr, cc]),
                    "p10_angle": True,
                    "p01_joint_rms_p95": bool(gates["P01"][rr, cc]),
                    "p05_joint_rms_p95": bool(gates["P05"][rr, cc]),
                    "p10_joint_rms_p95": bool(gates["P10"][rr, cc]),
                }
            )
        evaluation["angle_map"] = angle
        evaluation["rms_map"] = rms
        evaluation["control_mask"] = control
        evaluation["p01_gate"] = gates["P01"]
        evaluation["p01_angle"] = angle_gates["P01"]
        evaluation["p05_angle"] = angle_gates["P05"]
        evaluation["p10_angle"] = angle_gates["P10"]
        evaluation["evaluation_domain"] = evaluation_domain
        evaluation["target_matched"] = target_matched

    # Descriptive pooled-template analysis: all three known target residuals
    # construct one representative target direction. It is intentionally not
    # leave-one-out validation, because every target contributes to the template.
    pooled_template = consensus(target_residuals)
    pooled_angle = sam_map(residual, pooled_template)
    pooled_control = control_domain & np.isfinite(pooled_angle)
    pooled_controls = pooled_angle[pooled_control]
    pooled_thresholds = np.nanpercentile(pooled_controls, ANGLE_PERCENTILES)
    pooled_gates = {
        f"P{int(percentile):02d}": (
            evaluation_domain & np.isfinite(pooled_angle) & (pooled_angle <= float(threshold))
        )
        for percentile, threshold in zip(ANGLE_PERCENTILES, pooled_thresholds)
    }
    pooled_target_rows: list[dict[str, object]] = []
    for target in TARGETS:
        source_row, source_col = cells[target]
        local_row, local_col = source_row - r0, source_col - c0
        target_angle = float(pooled_angle[local_row, local_col])
        pooled_target_rows.append(
            {
                "sensor": spec.name,
                "date": spec.date,
                "target": target,
                "target_sam_deg": target_angle,
                "water_angle_percentile": 100.0 * float(np.mean(pooled_controls <= target_angle)),
                "passes_p01": bool(target_angle <= float(pooled_thresholds[0])),
                "passes_p05": bool(target_angle <= float(pooled_thresholds[1])),
                "passes_p10": bool(target_angle <= float(pooled_thresholds[2])),
            }
        )
    pooled = {
        "template": pooled_template,
        "angle_map": pooled_angle,
        "control_mask": pooled_control,
        "p01_gate": pooled_gates["P01"],
        "p05_gate": pooled_gates["P05"],
        "p10_gate": pooled_gates["P10"],
        "water_sam_p01_deg": float(pooled_thresholds[0]),
        "water_sam_p05_deg": float(pooled_thresholds[1]),
        "water_sam_p10_deg": float(pooled_thresholds[2]),
        "candidate_n_p05": int(pooled_gates["P05"].sum()),
        "target_rows": pd.DataFrame(pooled_target_rows),
    }

    return {
        "spec": spec,
        "lon": lon,
        "lat": lat,
        "lon_edges": centres_to_edges(lon),
        "lat_edges": centres_to_edges(lat),
        "rgb": stretch_rgb(rgb, water),
        "water_mask": water,
        "manual_exclusion_mask": manual_exclusion,
        "mask_index": mask_label,
        "row0": r0,
        "col0": c0,
        "cells": cells,
        "wavelengths": np.asarray([item[0] for item in kept_bands]),
        "evaluations": evaluations,
        "summary": pd.DataFrame([{k: v for k, v in row.items() if not isinstance(v, np.ndarray)} for row in evaluations]),
        "scores": pd.DataFrame(score_rows),
        "candidates": pd.DataFrame(candidate_rows),
        "pooled": pooled,
    }


def plot_maps(
    results: list[dict[str, object]],
    output: Path,
    gate_field: str,
    gate_label: str,
    count_field: str,
) -> None:
    fig, axes = plt.subplots(4, 3, figsize=(15.2, 17.6), sharex=True, sharey=True)
    west, east, south, north = MAP_BOUNDS
    for row_index, result in enumerate(results):
        spec: SensorSpec = result["spec"]
        lon = np.asarray(result["lon"])
        lat = np.asarray(result["lat"])
        rgb = np.asarray(result["rgb"]).copy()
        water = np.asarray(result["water_mask"])
        display = rgb.copy()
        display[~water] = 0.88
        for col_index, evaluation in enumerate(result["evaluations"]):
            ax = axes[row_index, col_index]
            ax.imshow(
                display,
                extent=(float(np.nanmin(lon)), float(np.nanmax(lon)), float(np.nanmin(lat)), float(np.nanmax(lat))),
                origin="upper",
                interpolation="nearest",
            )
            gate = np.asarray(evaluation[gate_field])
            draw_candidate_pixels(ax, result, gate)
            heldout = str(evaluation["heldout"])
            for target in TARGETS:
                draw_selected_target_pixel(ax, result, target)
                target_lon, target_lat = LOCATIONS[target]
                ax.scatter(
                    target_lon,
                    target_lat,
                    marker="x",
                    s=42,
                    color="#00a6d6" if target == heldout else "#8e24aa",
                    linewidths=1.7,
                    zorder=8,
                )
            ax.set_xlim(west, east)
            ax.set_ylim(south, north)
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
            ax.grid(color="white", alpha=0.18, linewidth=0.6)
            percentile_key = {
                "p01_angle": "p01",
                "p05_angle": "p05",
                "p10_angle": "p10",
                "p01_gate": "p01",
            }[gate_field]
            threshold_value = float(evaluation[f"water_sam_{percentile_key}_deg"])
            passed = bool(evaluation[f"heldout_pass_{percentile_key}_angle"])
            ax.set_title(
                f"{spec.name} · {spec.date} - hold out {heldout}\n"
                f"{percentile_key.upper()}: SAM ≤ {threshold_value:.2f}°; "
                f"held-out {evaluation['target_sam_deg']:.2f}°; "
                f"{'PASS' if passed else 'FAIL'}",
                fontsize=9.2,
                pad=7,
            )
            add_scale_bar(ax)
            if row_index == 3:
                ax.set_xlabel("Longitude (°E)")
            if col_index == 0:
                ax.set_ylabel("Latitude (°N)")
    fig.suptitle(
        "Set 1 leave-one-target-out residual SAM: Target−Water versus surrounding water\n"
        f"Candidate gate: {gate_label} · sensor-native 1×1 spectra and candidate pixels",
        fontsize=14,
        y=0.995,
    )
    handles = [
        Line2D([], [], marker="s", color="#ef3b2c", markerfacecolor="none", linestyle="None", label="Candidates"),
        Line2D([], [], marker="x", color="#00a6d6", linestyle="None", label="Held-out target"),
        Line2D([], [], marker="x", color="#8e24aa", linestyle="None", label="Reference targets"),
        Line2D([], [], marker="s", color="0.75", markerfacecolor="0.88", linestyle="None", label="NDWI-masked land"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 0.965))
    fig.subplots_adjust(top=0.925, bottom=0.05, left=0.065, right=0.985, hspace=0.27, wspace=0.12)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_reference_style_p01_maps(results: list[dict[str, object]], output: Path) -> None:
    """Reference-style native-pixel P01 candidate map, with Planet as row two."""
    # Compact manuscript layout: one shared legend sits inside the figure header.
    fig, axes = plt.subplots(4, 3, figsize=(11.2, 13.2), sharex=True, sharey=True)
    west, east, south, north = MAP_BOUNDS
    for row_index, result in enumerate(results):
        spec: SensorSpec = result["spec"]
        lon = np.asarray(result["lon"])
        lat = np.asarray(result["lat"])
        display = np.asarray(result["rgb"]).copy()
        display[~np.asarray(result["water_mask"], dtype=bool)] = 0.88
        for col_index, evaluation in enumerate(result["evaluations"]):
            ax = axes[row_index, col_index]
            ax.imshow(
                display,
                extent=(
                    float(np.nanmin(lon)),
                    float(np.nanmax(lon)),
                    float(np.nanmin(lat)),
                    float(np.nanmax(lat)),
                ),
                origin="upper",
                interpolation="nearest",
            )
            draw_candidate_pixels(ax, result, np.asarray(evaluation["p01_angle"]))
            heldout = str(evaluation["heldout"])
            for target in TARGETS:
                target_color = "#8e24aa" if target == heldout else "#00a6d6"
                draw_selected_target_pixel(
                    ax,
                    result,
                    target,
                    color=target_color,
                    linewidth=1.15,
                    facecolor=target_color,
                    alpha=0.86,
                )
            threshold = float(evaluation["water_sam_p01_deg"])
            passed = bool(evaluation["heldout_pass_p01_angle"])
            ax.set_title(
                f"{spec.name} · {spec.date} - hold out {heldout}\n"
                f"P01 threshold {threshold:.2f}°; held-out {evaluation['target_sam_deg']:.2f}°; "
                f"{'PASS' if passed else 'FAIL'}; n={int(evaluation['candidate_n_p01_angle'])}",
                fontsize=9.1,
                pad=7,
            )
            ax.set_xlim(west, east)
            ax.set_ylim(south, north)
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
            ax.grid(color="white", alpha=0.18, linewidth=0.6)
            add_scale_bar(ax)
            if row_index == 3:
                ax.set_xlabel("Longitude (°E)")
            if col_index == 0:
                ax.set_ylabel("Latitude (°N)")
    handles = [
        Line2D([], [], marker="s", color="#ef3b2c", markerfacecolor="none", linestyle="None", label="Candidate pixel"),
        Patch(facecolor="#8e24aa", edgecolor="#8e24aa", alpha=0.86, label="Held-out target pixel"),
        Patch(facecolor="#00a6d6", edgecolor="#00a6d6", alpha=0.86, label="Reference target pixels"),
        Line2D([], [], marker="s", color="0.75", markerfacecolor="0.88", linestyle="None", label="Masked land"),
    ]
    fig.suptitle(
        "Set 1 P01 leave-one-target-out residual-SAM validation\n"
        "Two-target mean Target-Water residual template; P01 threshold from control-water SAM",
        fontsize=14,
        y=0.995,
    )
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 0.95), fontsize=10.5, markerscale=1.15, handlelength=1.8, columnspacing=1.4)
    fig.subplots_adjust(top=0.875, bottom=0.045, left=0.06, right=0.99, hspace=0.18, wspace=0.08)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def p02_angle_gate(
    result: dict[str, object], evaluation: dict[str, object]
) -> tuple[float, np.ndarray, bool]:
    """Return the P02 control-water angle gate for one held-out evaluation."""
    angle = np.asarray(evaluation["angle_map"])
    control = np.asarray(evaluation["control_mask"], dtype=bool)
    domain = np.asarray(evaluation["evaluation_domain"], dtype=bool)
    threshold = float(np.nanpercentile(angle[control], 2.0))
    gate = domain & np.isfinite(angle) & (angle <= threshold)
    heldout = str(evaluation["heldout"])
    source_row, source_col = result["cells"][heldout]
    local_row = int(source_row) - int(result["row0"])
    local_col = int(source_col) - int(result["col0"])
    return threshold, gate, bool(angle[local_row, local_col] <= threshold)


def plot_reference_style_p02_maps(
    results: list[dict[str, object]], output: Path, set_number: int
) -> None:
    """Primary P02 LOTO map with direct visual PASS/FAIL encoding."""
    fig, axes = plt.subplots(4, 3, figsize=(14.8, 18.0), sharex=True, sharey=True)
    west, east, south, north = MAP_BOUNDS
    for row_index, result in enumerate(results):
        spec: SensorSpec = result["spec"]
        lon = np.asarray(result["lon"])
        lat = np.asarray(result["lat"])
        display = np.asarray(result["rgb"]).copy()
        display[~np.asarray(result["water_mask"], dtype=bool)] = 0.88
        for col_index, evaluation in enumerate(result["evaluations"]):
            ax = axes[row_index, col_index]
            ax.imshow(
                display,
                extent=(float(np.nanmin(lon)), float(np.nanmax(lon)), float(np.nanmin(lat)), float(np.nanmax(lat))),
                origin="upper", interpolation="nearest",
            )
            threshold, gate, passed = p02_angle_gate(result, evaluation)
            draw_candidate_pixels(ax, result, gate)
            heldout = str(evaluation["heldout"])
            # Only the held-out target is highlighted: reference-target boxes
            # overlap dense P02 candidates and obscure the validation outcome.
            draw_selected_target_pixel(
                ax,
                result,
                heldout,
                color="#7f0000" if passed else "#111111",
                linewidth=2.15,
                facecolor="#c62828" if passed else "white",
                alpha=0.98,
            )
            ax.set_title(
                f"{spec.name} - {spec.date} - hold out {heldout}\n"
                f"P02 threshold {threshold:.2f} deg; held-out {evaluation['target_sam_deg']:.2f} deg; "
                f"{'PASS' if passed else 'FAIL'}; n={int(gate.sum())}",
                fontsize=7.0, pad=3,
            )
            ax.set_xlim(west, east)
            ax.set_ylim(south, north)
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
            ax.grid(color="white", alpha=0.18, linewidth=0.6)
            add_scale_bar(ax)
            if row_index == 3:
                ax.set_xlabel("Longitude (deg E)", fontsize=8)
            if col_index == 0:
                ax.set_ylabel("Latitude (deg N)", fontsize=8)
            ax.tick_params(labelsize=7)
    handles = [
        Line2D([], [], color="#ef3b2c", linewidth=0.8, label="P02 candidate"),
        Patch(facecolor="#c62828", edgecolor="#7f0000", label="Held-out: PASS"),
        Patch(facecolor="white", edgecolor="#111111", linewidth=1.5, label="Held-out: FAIL"),
        Patch(facecolor="0.88", edgecolor="0.65", label="Masked land"),
    ]
    fig.suptitle(
        f"SET {set_number} — P02 leave-one-target-out residual-SAM validation",
        fontsize=12, y=0.992,
    )
    # One in-map legend: the grey masked-land area in the first S2 panel
    # preserves map content while keeping the key physically inside the plot.
    axes[0, 0].legend(handles=handles, loc="lower right", ncol=1, frameon=True,
                      fontsize=6.6, handlelength=1.2, borderpad=0.35,
                      labelspacing=0.35)
    fig.subplots_adjust(top=0.94, bottom=0.055, left=0.075, right=0.99,
                        hspace=0.15, wspace=0.08)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_target_matched_maps_intermediate(results: list[dict[str, object]], output: Path) -> None:
    """Superseded target-matched visual diagnostic retained during figure iteration."""
    fig, axes = plt.subplots(4, 3, figsize=(14.8, 18.0), sharex=True, sharey=True)
    west, east, south, north = MAP_BOUNDS
    for row_index, result in enumerate(results):
        spec: SensorSpec = result["spec"]
        lon = np.asarray(result["lon"])
        lat = np.asarray(result["lat"])
        display = np.asarray(result["rgb"]).copy()
        display[~np.asarray(result["water_mask"], dtype=bool)] = 0.88
        for col_index, evaluation in enumerate(result["evaluations"]):
            ax = axes[row_index, col_index]
            ax.imshow(
                display,
                extent=(
                    float(np.nanmin(lon)), float(np.nanmax(lon)),
                    float(np.nanmin(lat)), float(np.nanmax(lat)),
                ),
                origin="upper", interpolation="nearest",
            )
            draw_candidate_pixels(ax, result, np.asarray(evaluation["target_matched"]))
            heldout = str(evaluation["heldout"])
            for target in TARGETS:
                draw_selected_target_pixel(
                    ax, result, target, color="#ef3b2c", linewidth=1.8,
                    facecolor="none", alpha=1.0,
                )
            ax.set_title(
                f"{spec.name} Â· {spec.date} - hold out {heldout}\n"
                f"target-matched SAM â‰¤ {evaluation['target_sam_deg']:.2f}Â°; "
                f"water rank P{evaluation['water_angle_percentile']:.2f}; "
                f"n={int(evaluation['target_matched_candidate_n'])}",
                fontsize=9.0, pad=7,
            )
            ax.set_xlim(west, east)
            ax.set_ylim(south, north)
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
            ax.grid(color="white", alpha=0.18, linewidth=0.6)
            add_scale_bar(ax)
            if row_index == 3:
                ax.set_xlabel("Longitude (Â°E)")
            if col_index == 0:
                ax.set_ylabel("Latitude (Â°N)")
    handles = [
        Line2D([], [], marker="s", color="#ef3b2c", markerfacecolor="none", linestyle="None", label="Candidate"),
        Patch(facecolor="#8e24aa", edgecolor="#8e24aa", alpha=0.86, label="Held-out target pixel"),
        Patch(facecolor="#00a6d6", edgecolor="#00a6d6", alpha=0.86, label="Reference target pixels"),
        Line2D([], [], marker="s", color="0.75", markerfacecolor="0.88", linestyle="None", label="Masked land"),
    ]
    fig.suptitle(
        "Set 1 leave-one-target-out residual SAM diagnostic: target-matched native-pixel candidates\n"
        "Held-out target is included by construction; use water rank and n for comparison",
        fontsize=14, y=0.995,
    )
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 0.95), fontsize=10.5, markerscale=1.15, handlelength=1.8, columnspacing=1.4)
    fig.subplots_adjust(top=0.875, bottom=0.045, left=0.06, right=0.99, hspace=0.18, wspace=0.08)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_target_matched_maps(
    results: list[dict[str, object]], output: Path, set_number: int
) -> None:
    """Final target-matched diagnostic with filled target pixels and no X markers."""
    fig, axes = plt.subplots(4, 3, figsize=(14.8, 18.0), sharex=True, sharey=True)
    west, east, south, north = MAP_BOUNDS
    for row_index, result in enumerate(results):
        spec: SensorSpec = result["spec"]
        lon = np.asarray(result["lon"])
        lat = np.asarray(result["lat"])
        display = np.asarray(result["rgb"]).copy()
        display[~np.asarray(result["water_mask"], dtype=bool)] = 0.88
        for col_index, evaluation in enumerate(result["evaluations"]):
            ax = axes[row_index, col_index]
            ax.imshow(
                display,
                extent=(float(np.nanmin(lon)), float(np.nanmax(lon)), float(np.nanmin(lat)), float(np.nanmax(lat))),
                origin="upper", interpolation="nearest",
            )
            draw_candidate_pixels(ax, result, np.asarray(evaluation["target_matched"]))
            heldout = str(evaluation["heldout"])
            for target in TARGETS:
                draw_selected_target_pixel(
                    ax, result, target, color="#ef3b2c", linewidth=1.8,
                    facecolor="none", alpha=1.0,
                )
            ax.set_title(
                f"{spec.name} - {spec.date} - hold out {heldout}\n"
                f"SAM <= {evaluation['target_sam_deg']:.2f} deg; "
                f"control-water P{evaluation['water_angle_percentile']:.2f}; "
                f"n={int(evaluation['target_matched_candidate_n'])}",
                fontsize=9.0, pad=7,
            )
            ax.set_xlim(west, east)
            ax.set_ylim(south, north)
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
            ax.grid(color="white", alpha=0.18, linewidth=0.6)
            add_scale_bar(ax)
            if row_index == 3:
                ax.set_xlabel("Longitude (deg E)")
            if col_index == 0:
                ax.set_ylabel("Latitude (deg N)")
    handles = [
        Line2D([], [], marker="s", color="#ef3b2c", markerfacecolor="none", linestyle="None", label="Candidate pixel"),
        Patch(facecolor="#8e24aa", edgecolor="#8e24aa", alpha=0.86, label="Held-out target pixel"),
        Patch(facecolor="#00a6d6", edgecolor="#00a6d6", alpha=0.86, label="Reference target pixels"),
        Line2D([], [], marker="s", color="0.75", markerfacecolor="0.88", linestyle="None", label="Masked land"),
    ]
    fig.suptitle(
        f"Set {set_number} held-out-target residual-SAM diagnostic\n"
        "Threshold = held-out target SAM; target inclusion is by construction",
        fontsize=14, y=0.995,
    )
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 0.95), fontsize=10.5, markerscale=1.15, handlelength=1.8, columnspacing=1.4)
    fig.subplots_adjust(top=0.875, bottom=0.045, left=0.06, right=0.99, hspace=0.18, wspace=0.08)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_pooled_target_template_p05_maps(
    results: list[dict[str, object]], output: Path, set_number: int
) -> None:
    """Descriptive pooled T1+T2+T3 residual-template comparison against water."""
    # Extra vertical space keeps the two-line title, legend, and panel titles separate.
    fig, axes = plt.subplots(1, 4, figsize=(13.6, 4.25), sharex=True, sharey=True)
    west, east, south, north = MAP_BOUNDS
    for ax, result in zip(axes, results):
        spec: SensorSpec = result["spec"]
        pooled = result["pooled"]
        lon = np.asarray(result["lon"])
        lat = np.asarray(result["lat"])
        display = np.asarray(result["rgb"]).copy()
        display[~np.asarray(result["water_mask"], dtype=bool)] = 0.88
        ax.imshow(
            display,
            extent=(float(np.nanmin(lon)), float(np.nanmax(lon)), float(np.nanmin(lat)), float(np.nanmax(lat))),
            origin="upper", interpolation="nearest",
        )
        draw_candidate_pixels(ax, result, np.asarray(pooled["p05_gate"]))
        for target in TARGETS:
            draw_selected_target_pixel(
                ax, result, target, color="#ef3b2c", linewidth=2.25,
                facecolor="none", alpha=1.0,
            )
        target_rows = pooled["target_rows"].set_index("target")
        rank_text = ", ".join(
            f"{target}=P{float(target_rows.loc[target, 'water_angle_percentile']):.1f}"
            for target in TARGETS
        )
        ax.set_title(
            f"{spec.name} - {spec.date}\n"
            f"P05 SAM <= {float(pooled['water_sam_p05_deg']):.2f} deg; "
            f"n={int(pooled['candidate_n_p05'])}\n{rank_text}",
            fontsize=7.0, pad=3,
        )
        ax.set_xlim(west, east)
        ax.set_ylim(south, north)
        # Keep the compact four-panel layout readable at manuscript scale.
        ax.set_xticks([26.522, 26.525, 26.528])
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        ax.grid(color="white", alpha=0.18, linewidth=0.6)
        ax.set_xlabel("Longitude (deg E)", fontsize=8)
        ax.tick_params(labelsize=7)
        add_scale_bar(ax)
    axes[0].set_ylabel("Latitude (deg N)", fontsize=8)
    handles = [
        Line2D([], [], color="#ef3b2c", linewidth=0.65, label="P05 candidate"),
        Line2D([], [], color="#ef3b2c", linewidth=2.25, label="T1-T3 pixels used in mean template"),
        Line2D([], [], marker="s", color="0.75", markerfacecolor="0.88", linestyle="None", label="Masked land"),
    ]
    fig.suptitle(
        f"SET {set_number} — mean Target-Water residual SAM (descriptive spatial diagnostic)",
        fontsize=11, y=0.992,
    )
    # A single legend sits in the masked-land area of the final panel, avoiding
    # both repeated legends and a detached header strip.
    axes[-1].legend(handles=handles, loc="lower right", ncol=1, frameon=True,
                    fontsize=6.6, handlelength=1.2, borderpad=0.35,
                    labelspacing=0.35)
    fig.subplots_adjust(top=0.88, bottom=0.15, left=0.065, right=0.995, wspace=0.09)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_pooled_target_template_ecdf(
    results: list[dict[str, object]], output: Path, set_number: int
) -> None:
    """Show each mean-template target SAM against its sensor's control-water ECDF."""
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.65))
    for ax, result in zip(axes, results):
        spec: SensorSpec = result["spec"]
        pooled = result["pooled"]
        values = np.sort(np.asarray(pooled["angle_map"])[np.asarray(pooled["control_mask"])])
        y = np.arange(1, values.size + 1, dtype=float) / float(values.size)
        ax.step(values, y, where="post", color="#333333", linewidth=1.35, label="Control water")
        ax.axhline(0.05, color="0.55", linestyle="--", linewidth=0.9)
        p05 = float(pooled["water_sam_p05_deg"])
        ax.axvline(p05, color="#ef3b2c", linestyle="--", linewidth=1.0, label="P05 threshold")
        target_rows = pooled["target_rows"].set_index("target")
        for target in TARGETS:
            value = float(target_rows.loc[target, "target_sam_deg"])
            rank = float(target_rows.loc[target, "water_angle_percentile"]) / 100.0
            ax.scatter(value, rank, s=28, color="#00a6d6", edgecolor="white",
                       linewidth=0.4, zorder=5,
                       label="Target" if target == "T1" else "_nolegend_")
            ax.annotate(target, (value, rank), xytext=(3, 3), textcoords="offset points",
                        fontsize=6.6, color="#006d8f", zorder=6)
        ax.set_title(f"{spec.name} - {spec.date}", fontsize=8.5)
        ax.set_xlabel("SAM to mean template (deg)", fontsize=8)
        ax.set_ylim(-0.01, 1.02)
        ax.grid(color="0.82", linewidth=0.55, alpha=0.65)
        if ax is axes[0]:
            ax.set_ylabel("Control-water cumulative fraction", fontsize=8)
        ax.tick_params(labelsize=7)
    handles, labels = axes[0].get_legend_handles_labels()
    ordered: dict[str, object] = {}
    for handle, label_name in zip(handles, labels):
        ordered.setdefault(label_name, handle)
    # Place the legend directly above the panel row rather than leaving a large header gap.
    axes[-1].legend(ordered.values(), ordered.keys(), loc="lower right", ncol=1,
                    frameon=True, fontsize=6.6, markerscale=0.9,
                    handlelength=1.2, borderpad=0.35, labelspacing=0.35)
    fig.suptitle(
        f"SET {set_number} — Target-Water residual SAM against control water",
        fontsize=11, y=0.992,
    )
    fig.subplots_adjust(top=0.88, bottom=0.18, left=0.065, right=0.995, wspace=0.12)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def add_scale_bar(ax: plt.Axes, metres: float = 200.0) -> None:
    west, east, south, north = MAP_BOUNDS
    latitude = 0.5 * (south + north)
    width = metres / (111320.0 * np.cos(np.deg2rad(latitude)))
    x0 = west + 0.08 * (east - west)
    y0 = north - 0.10 * (north - south)
    ax.plot([x0, x0 + width], [y0, y0], color="black", lw=3.0, solid_capstyle="butt", zorder=12)
    ax.text(x0 + width / 2, y0 + 0.00015, f"{int(metres)} m", ha="center", va="bottom", fontsize=8.5, color="black", zorder=12)


def overlay_percentile_classes(
    ax: plt.Axes,
    result: dict[str, object],
    evaluation: dict[str, object],
) -> None:
    """Plot nested P01/P05/P10 candidate classes as native-grid cells."""
    p01 = np.asarray(evaluation["p01_angle"], dtype=bool)
    p05 = np.asarray(evaluation["p05_angle"], dtype=bool)
    p10 = np.asarray(evaluation["p10_angle"], dtype=bool)
    classes = (
        (p10 & ~p05, "#fee08b", 0.62),
        (p05 & ~p01, "#fdae61", 0.70),
        (p01, "#d73027", 0.82),
    )
    lon_edges = np.asarray(result["lon_edges"])
    lat_edges = np.asarray(result["lat_edges"])
    for mask, color, alpha in classes:
        if not bool(mask.any()):
            continue
        values = np.where(mask, 1.0, np.nan)
        ax.pcolormesh(
            lon_edges,
            lat_edges,
            values,
            cmap=ListedColormap([color]),
            shading="flat",
            alpha=alpha,
            zorder=5,
        )


def plot_primary_percentile_heatmap(summary: pd.DataFrame, output: Path) -> None:
    """Paper-facing summary: target rank relative to each sensor's water."""
    sensors = ("S2", "Planet", "EnMAP", "PRISMA")
    figure, axis = plt.subplots(figsize=(9.6, 6.1))
    colour_for_rank = (
        (1.0, "#d73027", "P01 or lower"),
        (5.0, "#fc8d59", "P01–P05"),
        (10.0, "#fee08b", "P05–P10"),
        (np.inf, "#e7e7e7", "> P10"),
    )
    for row, sensor in enumerate(sensors):
        sensor_rows = summary.loc[summary["sensor"].eq(sensor)].set_index("heldout")
        for col, target in enumerate(TARGETS):
            record = sensor_rows.loc[target]
            rank = float(record["water_angle_percentile"])
            colour, category = next(
                (fill, label) for ceiling, fill, label in colour_for_rank if rank <= ceiling
            )
            axis.add_patch(
                Polygon(
                    [[col, row], [col + 1, row], [col + 1, row + 1], [col, row + 1]],
                    closed=True,
                    facecolor=colour,
                    edgecolor="white",
                    linewidth=2.2,
                )
            )
            p05_status = "PASS" if bool(record["heldout_pass_p05_angle"]) else "FAIL"
            axis.text(
                col + 0.5,
                row + 0.42,
                f"P{rank:.2f}",
                ha="center",
                va="center",
                fontsize=14,
                fontweight="bold",
            )
            axis.text(
                col + 0.5,
                row + 0.72,
                f"P05 {p05_status}",
                ha="center",
                va="center",
                fontsize=10.2,
            )
    axis.set_xlim(0, 3)
    axis.set_ylim(4, 0)
    axis.set_xticks(np.arange(3) + 0.5, ["Held-out T1", "Held-out T2", "Held-out T3"])
    axis.set_yticks(
        np.arange(4) + 0.5,
        [
            "S2 · 2026-06-25",
            "Planet · 2026-06-24",
            "EnMAP · 2026-06-25",
            "PRISMA · 2026-06-24",
        ],
    )
    axis.tick_params(length=0, labelsize=11)
    for spine in axis.spines.values():
        spine.set_visible(False)
    handles = [
        Patch(facecolor=fill, edgecolor="none", label=label)
        for _, fill, label in colour_for_rank
    ]
    axis.legend(
        handles=handles,
        title="Held-out target rank within control-water SAM",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=4,
        frameon=False,
        fontsize=9.5,
        title_fontsize=10,
    )
    axis.set_title(
        "Set 1 residual-SAM separation at sensor-native 1×1 resolution\n"
        "Cell value: held-out Target−Water SAM percentile among control-water residuals",
        fontsize=14,
        pad=14,
    )
    figure.subplots_adjust(bottom=0.22, left=0.22, right=0.98, top=0.86)
    figure.savefig(output, dpi=260, bbox_inches="tight")
    plt.close(figure)


def plot_hierarchical_percentile_maps(results: list[dict[str, object]], output: Path) -> None:
    """Primary spatial figure: P01/P05/P10 shown once as nested native cells."""
    figure, axes = plt.subplots(4, 3, figsize=(15.3, 17.2), sharex=True, sharey=True)
    west, east, south, north = MAP_BOUNDS
    for row, result in enumerate(results):
        spec: SensorSpec = result["spec"]
        lon = np.asarray(result["lon"])
        lat = np.asarray(result["lat"])
        display = np.asarray(result["rgb"]).copy()
        display[~np.asarray(result["water_mask"], dtype=bool)] = 0.88
        for col, evaluation in enumerate(result["evaluations"]):
            axis = axes[row, col]
            axis.imshow(
                display,
                extent=(
                    float(np.nanmin(lon)),
                    float(np.nanmax(lon)),
                    float(np.nanmin(lat)),
                    float(np.nanmax(lat)),
                ),
                origin="upper",
                interpolation="nearest",
                zorder=1,
            )
            overlay_percentile_classes(axis, result, evaluation)
            heldout = str(evaluation["heldout"])
            for target in TARGETS:
                colour = "#00a6d6" if target == heldout else "#8e24aa"
                draw_selected_target_pixel(axis, result, target, color=colour, linewidth=1.8)
                axis.scatter(
                    *LOCATIONS[target],
                    marker="x",
                    s=30,
                    color=colour,
                    linewidths=1.35,
                    zorder=10,
                )
            rank = float(evaluation["water_angle_percentile"])
            p05_status = "PASS" if bool(evaluation["heldout_pass_p05_angle"]) else "FAIL"
            axis.set_title(
                f"{spec.name} · {spec.date} · hold out {heldout}\n"
                f"Target rank P{rank:.2f}; P05 {p05_status}",
                fontsize=9.3,
                pad=5,
            )
            axis.set_xlim(west, east)
            axis.set_ylim(south, north)
            axis.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
            axis.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
            axis.grid(color="white", alpha=0.16, linewidth=0.6)
            add_scale_bar(axis)
            if row == 3:
                axis.set_xlabel("Longitude (°E)")
            if col == 0:
                axis.set_ylabel("Latitude (°N)")
    handles = [
        Patch(facecolor="#d73027", alpha=0.82, label="P01 or lower"),
        Patch(facecolor="#fdae61", alpha=0.70, label="P01–P05"),
        Patch(facecolor="#fee08b", alpha=0.62, label="P05–P10"),
        Line2D([], [], marker="x", color="#00a6d6", linestyle="None", label="Held-out target pixel"),
        Line2D([], [], marker="x", color="#8e24aa", linestyle="None", label="Two reference target pixels"),
        Patch(facecolor="0.88", edgecolor="0.75", label="S2-NDWI masked land"),
    ]
    figure.suptitle(
        "Set 1 spatial residual-SAM diagnostic at sensor-native 1×1 resolution\n"
        "Nested control-water percentile classes; coloured cells are exact sensor-grid pixels",
        fontsize=14,
        y=0.995,
    )
    figure.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.952),
        frameon=True,
        fontsize=9.1,
    )
    figure.subplots_adjust(top=0.875, bottom=0.05, left=0.065, right=0.985, hspace=0.28, wspace=0.12)
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def plot_p05_area_context(summary: pd.DataFrame, output: Path) -> None:
    """Supporting table: P05 candidate coverage, not a sensor-performance metric."""
    sensors = ("S2", "Planet", "EnMAP", "PRISMA")
    figure, axis = plt.subplots(figsize=(13.4, 5.8))
    axis.axis("off")
    rows: list[list[str]] = []
    for sensor in sensors:
        sensor_rows = summary.loc[summary["sensor"].eq(sensor)].set_index("heldout")
        for target in TARGETS:
            record = sensor_rows.loc[target]
            rows.append(
                [
                    f"{sensor} · {record['date']}",
                    target,
                    f"{float(record['candidate_area_p05_angle_m2']):,.0f}",
                    f"{float(record['candidate_water_fraction_p05_angle_pct']):.2f}",
                    f"{float(record['false_candidate_water_fraction_p05_angle_pct']):.2f}",
                ]
            )
    table = axis.table(
        cellText=rows,
        colLabels=[
            "Sensor · acquisition",
            "Held out",
            "P05 candidate\narea (m²)",
            "P05 valid-water\narea (%)",
            "P05 outside target\nbuffers (%)",
        ],
        cellLoc="center",
        colLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.7)
    table.scale(1.0, 1.48)
    for (row, _), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#d9eaf7")
            cell.set_text_props(weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#f6f6f6")
    axis.set_title(
        "Set 1 P05 candidate coverage context\n"
        "Coverage is reported to describe map clutter; it is not a cross-sensor detection-performance score.",
        fontsize=12.5,
        pad=16,
    )
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def plot_s2_mask_comparison(
    ndwi_master: dict[str, object],
    mndwi_master: dict[str, object],
    output: Path,
) -> None:
    with xr.open_dataset(S2_L2R) as ds:
        lon_full = ds["lon"].values.astype(float)
        lat_full = ds["lat"].values.astype(float)
        row_slice, col_slice = crop_slices(lon_full, lat_full, MAP_BOUNDS, padding=6)
        rgb = np.dstack(
            [
                ds[name].values.astype(float)[row_slice, col_slice]
                for name in ("rhorc_667", "rhorc_561", "rhorc_489")
            ]
        )
    lon = np.asarray(ndwi_master["lon_grid"])
    lat = np.asarray(ndwi_master["lat_grid"])
    ndwi_water = np.asarray(ndwi_master["water_grid"], dtype=bool)
    mndwi_water = np.asarray(mndwi_master["water_grid"], dtype=bool)
    rgb = stretch_rgb(rgb, ndwi_water)
    panels = [("RGB", np.ones(ndwi_water.shape, dtype=bool)), ("S2 NDWI > 0", ndwi_water), ("S2 MNDWI > 0", mndwi_water)]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.9), sharex=True, sharey=True)
    west, east, south, north = MAP_BOUNDS
    for ax, (title, water) in zip(axes, panels):
        display = rgb.copy()
        display[~water] = 0.88
        ax.imshow(
            display,
            extent=(float(np.nanmin(lon)), float(np.nanmax(lon)), float(np.nanmin(lat)), float(np.nanmax(lat))),
            origin="upper",
            interpolation="nearest",
        )
        for target in TARGETS:
            ax.scatter(*LOCATIONS[target], marker="x", color="#8e24aa", s=38, lw=1.5, zorder=8)
        ax.set_xlim(west, east)
        ax.set_ylim(south, north)
        ax.set_title(f"{title}\nwater pixels: {int(water.sum())}", fontsize=11)
        ax.set_xlabel("Longitude (°E)")
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        add_scale_bar(ax)
    axes[0].set_ylabel("Latitude (°N)")
    fig.suptitle("Set 1 S2-derived common land-mask comparison", fontsize=14, y=0.99)
    fig.subplots_adjust(top=0.84, bottom=0.12, left=0.06, right=0.99, wspace=0.10)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_sensor_mask_check(results: list[dict[str, object]], output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 10.8), sharex=True, sharey=True)
    west, east, south, north = MAP_BOUNDS
    for ax, result in zip(axes.ravel(), results):
        spec: SensorSpec = result["spec"]
        lon = np.asarray(result["lon"])
        lat = np.asarray(result["lat"])
        display = np.asarray(result["rgb"]).copy()
        display[~np.asarray(result["water_mask"], dtype=bool)] = 0.88
        ax.imshow(
            display,
            extent=(float(np.nanmin(lon)), float(np.nanmax(lon)), float(np.nanmin(lat)), float(np.nanmax(lat))),
            origin="upper",
            # Keep every sensor on the same native-pixel display style.
            # Smoothing the rendered image would blur the coarser EnMAP and
            # PRISMA pixels without changing the underlying mask.
            interpolation="nearest",
        )
        for target in TARGETS:
            draw_selected_target_pixel(ax, result, target, color="#ef3b2c", linewidth=2.0)
        add_scale_bar(ax)
        ax.set_xlim(west, east)
        ax.set_ylim(south, north)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_title(f"{spec.name} · {spec.date}", fontsize=11.5, pad=8)
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
    handles = [
        Patch(facecolor="0.88", edgecolor="0.65", label="Masked land"),
        Line2D([], [], marker="s", linestyle="none", color="#ef3b2c",
               markerfacecolor="none", markersize=9, label="Target-containing pixel"),
    ]
    fig.suptitle("Set 1 water-mask check", fontsize=16, y=0.985)
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        frameon=True,
        bbox_to_anchor=(0.5, 0.945),
        fontsize=11,
        markerscale=1.15,
        handlelength=1.8,
        columnspacing=1.8,
    )
    fig.subplots_adjust(top=0.855, bottom=0.06, left=0.075, right=0.99, hspace=0.15, wspace=0.08)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_common_manual_mask_audit(
    results: list[dict[str, object]],
    output: Path,
    buffer_m: float,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 10.6), sharex=True, sharey=True)
    west, east, south, north = MAP_BOUNDS
    for ax, result in zip(axes.ravel(), results):
        spec: SensorSpec = result["spec"]
        lon = np.asarray(result["lon"])
        lat = np.asarray(result["lat"])
        display = np.asarray(result["rgb"]).copy()
        water = np.asarray(result["water_mask"], dtype=bool)
        manual = np.asarray(result["manual_exclusion_mask"], dtype=bool)
        display[~water] = 0.88
        ax.imshow(
            display,
            extent=(float(np.nanmin(lon)), float(np.nanmax(lon)), float(np.nanmin(lat)), float(np.nanmax(lat))),
            origin="upper",
            interpolation="nearest",
        )
        if np.any(manual):
            overlay = np.zeros((*manual.shape, 4), dtype=float)
            overlay[manual] = (0.95, 0.15, 0.08, 0.72)
            ax.imshow(
                overlay,
                extent=(float(np.nanmin(lon)), float(np.nanmax(lon)), float(np.nanmin(lat)), float(np.nanmax(lat))),
                origin="upper",
                interpolation="nearest",
            )
        for target in TARGETS:
            draw_selected_target_pixel(ax, result, target, color="#ef3b2c", linewidth=2.0)
        add_scale_bar(ax)
        ax.set_xlim(west, east)
        ax.set_ylim(south, north)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_title(f"{spec.name} · {spec.date}\nNDWI + common manual shoreline buffer", fontsize=10.5, pad=7)
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
    handles = [
        Patch(facecolor="0.88", edgecolor="0.65", label="Excluded by NDWI / invalid"),
        Patch(facecolor=(0.95, 0.15, 0.08, 0.72), edgecolor="#b2182b", label=f"Common manual shoreline buffer ({buffer_m:g} m)"),
        Line2D([], [], marker="s", linestyle="none", color="#ef3b2c", markerfacecolor="none", markersize=7, label="Target-containing pixel"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(
        "Set 1 common geographic shoreline mask applied to all sensor grids\n"
        "Same longitude/latitude exclusion geometry; rasterized separately on each corrected grid",
        fontsize=14,
        y=0.995,
    )
    fig.subplots_adjust(top=0.88, bottom=0.07, left=0.08, right=0.99, hspace=0.20, wspace=0.13)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def candidate_pixel_table(results: list[dict[str, object]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for result in results:
        spec: SensorSpec = result["spec"]
        lon = np.asarray(result["lon"])
        lat = np.asarray(result["lat"])
        for target in TARGETS:
            source_row, source_col = result["cells"][target]
            local_row = int(source_row) - int(result["row0"])
            local_col = int(source_col) - int(result["col0"])
            polygon = window_polygon(
                np.asarray(result["lon_edges"]),
                np.asarray(result["lat_edges"]),
                local_row,
                local_col,
                1,
            )
            if polygon is None:
                raise RuntimeError(f"{spec.name}/{target}: missing candidate-pixel polygon")
            requested_lon, requested_lat = LOCATIONS[target]
            inside = bool(MplPath(polygon[:-1]).contains_point((requested_lon, requested_lat), radius=1e-12))
            for corner_index, (corner_lon, corner_lat) in enumerate(polygon[:-1], start=1):
                rows.append(
                    {
                        "sensor": spec.name,
                        "date": spec.date,
                        "target": target,
                        "spectral_window": "1x1",
                        "displayed_candidate_pixel": "1x1 native pixel",
                        "source_row": int(source_row),
                        "source_col": int(source_col),
                        "selected_center_lon": float(lon[local_row, local_col]),
                        "selected_center_lat": float(lat[local_row, local_col]),
                        "requested_lon": requested_lon,
                        "requested_lat": requested_lat,
                        "requested_coordinate_inside_footprint": inside,
                        "corner": corner_index,
                        "corner_lon": float(corner_lon),
                        "corner_lat": float(corner_lat),
                    }
                )
    return pd.DataFrame(rows)


def plot_target_matched_maps_legacy(results: list[dict[str, object]], output: Path) -> None:
    """Legacy X-marker implementation retained only for backward code reference."""
    fig, axes = plt.subplots(4, 3, figsize=(14.8, 18.0), sharex=True, sharey=True)
    west, east, south, north = MAP_BOUNDS
    for row_index, result in enumerate(results):
        spec: SensorSpec = result["spec"]
        lon = np.asarray(result["lon"])
        lat = np.asarray(result["lat"])
        display = np.asarray(result["rgb"]).copy()
        water = np.asarray(result["water_mask"])
        display[~water] = 0.88
        for col_index, evaluation in enumerate(result["evaluations"]):
            ax = axes[row_index, col_index]
            ax.imshow(
                display,
                extent=(float(np.nanmin(lon)), float(np.nanmax(lon)), float(np.nanmin(lat)), float(np.nanmax(lat))),
                origin="upper",
                interpolation="nearest",
            )
            gate = np.asarray(evaluation["target_matched"])
            draw_candidate_pixels(ax, result, gate)
            heldout = str(evaluation["heldout"])
            for target in TARGETS:
                draw_selected_target_pixel(ax, result, target)
                target_lon, target_lat = LOCATIONS[target]
                ax.scatter(
                    target_lon,
                    target_lat,
                    marker="x",
                    s=46,
                    color="#00a6d6" if target == heldout else "#8e24aa",
                    linewidths=1.8,
                    zorder=10,
                )
            add_scale_bar(ax)
            ax.set_xlim(west, east)
            ax.set_ylim(south, north)
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
            ax.set_title(
                f"{spec.name} · {spec.date} · hold out {heldout}\n"
                f"required SAM ≤ {evaluation['target_sam_deg']:.2f}°; "
                f"water rank P{evaluation['water_angle_percentile']:.2f}; "
                f"n={evaluation['target_matched_candidate_n']}",
                fontsize=9.3,
                pad=7,
            )
            if row_index == 3:
                ax.set_xlabel("Longitude (°E)")
            if col_index == 0:
                ax.set_ylabel("Latitude (°N)")
    fig.suptitle(
        "Set 1 target-matched residual-SAM diagnostic: each held-out target is included by construction\n"
        "Sensor-specific NDWI masks (Planet uses projected S2 NDWI) · sensor-native 1×1 spectra and candidates",
        fontsize=14,
        y=0.995,
    )
    handles = [
        Line2D([], [], marker="s", color="#ef3b2c", markerfacecolor="none", linestyle="None", label="Candidate"),
        Line2D([], [], marker="x", color="#00a6d6", linestyle="None", label="Held-out target"),
        Line2D([], [], marker="x", color="#8e24aa", linestyle="None", label="Reference targets"),
        Line2D([], [], marker="s", color="0.75", markerfacecolor="0.88", linestyle="None", label="Masked land"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.965), frameon=True)
    fig.subplots_adjust(top=0.925, bottom=0.05, left=0.065, right=0.985, hspace=0.28, wspace=0.12)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_sensor_percentile_grid(result: dict[str, object], output: Path) -> None:
    """Reference-style 3 targets x P01/P05/P10 panel for one sensor."""
    spec: SensorSpec = result["spec"]
    lon = np.asarray(result["lon"])
    lat = np.asarray(result["lat"])
    display = np.asarray(result["rgb"]).copy()
    display[~np.asarray(result["water_mask"], dtype=bool)] = 0.88
    columns = (
        ("P01", "p01_angle", "water_sam_p01_deg", "heldout_pass_p01_angle"),
        ("P05", "p05_angle", "water_sam_p05_deg", "heldout_pass_p05_angle"),
        ("P10", "p10_angle", "water_sam_p10_deg", "heldout_pass_p10_angle"),
    )
    fig, axes = plt.subplots(3, 3, figsize=(14.7, 14.5), sharex=True, sharey=True)
    west, east, south, north = MAP_BOUNDS
    for row_index, evaluation in enumerate(result["evaluations"]):
        heldout = str(evaluation["heldout"])
        for col_index, (label_name, gate_field, threshold_field, pass_field) in enumerate(columns):
            ax = axes[row_index, col_index]
            ax.imshow(
                display,
                extent=(float(np.nanmin(lon)), float(np.nanmax(lon)), float(np.nanmin(lat)), float(np.nanmax(lat))),
                origin="upper",
                interpolation="nearest",
            )
            draw_candidate_pixels(ax, result, np.asarray(evaluation[gate_field]))
            for target in TARGETS:
                draw_selected_target_pixel(ax, result, target)
                ax.scatter(
                    *LOCATIONS[target],
                    marker="x",
                    s=46,
                    color="#00a6d6" if target == heldout else "#8e24aa",
                    linewidths=1.8,
                    zorder=10,
                )
            add_scale_bar(ax)
            ax.set_xlim(west, east)
            ax.set_ylim(south, north)
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.set_title(
                f"Hold out {heldout} - {label_name}\n"
                f"threshold {evaluation[threshold_field]:.2f}°; "
                f"held-out {evaluation['target_sam_deg']:.2f}°; "
                f"{'PASS' if bool(evaluation[pass_field]) else 'FAIL'}",
                fontsize=10.5,
                pad=7,
            )
            if row_index == 2:
                ax.set_xlabel("Longitude (°E)")
            if col_index == 0:
                ax.set_ylabel("Latitude (°N)")
    handles = [
        Line2D([], [], marker="s", color="#ef3b2c", markerfacecolor="none", linestyle="None", label="Candidate / target-location pixel"),
        Line2D([], [], marker="x", color="#00a6d6", linestyle="None", label="Held-out target"),
        Line2D([], [], marker="x", color="#8e24aa", linestyle="None", label="Two reference targets"),
        Line2D([], [], marker="s", color="0.75", markerfacecolor="0.88", linestyle="None", label="Masked land"),
    ]
    fig.suptitle(
        f"{spec.name} · {spec.date}: sensor-native 1×1 Target−Water residual SAM\n"
        "Control-water lower-tail thresholds P01, P05 and P10 · common S2 NDWI mask",
        fontsize=14,
        y=0.995,
    )
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.955), frameon=True)
    fig.subplots_adjust(top=0.91, bottom=0.055, left=0.065, right=0.99, hspace=0.24, wspace=0.12)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_ecdf(results: list[dict[str, object]], output: Path) -> None:
    fig, axes = plt.subplots(4, 3, figsize=(14.5, 12.8), sharex=False, sharey=True)
    for row_index, result in enumerate(results):
        spec: SensorSpec = result["spec"]
        scores: pd.DataFrame = result["scores"]
        for col_index, evaluation in enumerate(result["evaluations"]):
            ax = axes[row_index, col_index]
            heldout = str(evaluation["heldout"])
            values = np.sort(scores.loc[scores.heldout.eq(heldout), "sam_deg"].to_numpy(float))
            ecdf = 100.0 * np.arange(1, values.size + 1) / values.size
            ax.plot(values, ecdf, color="#4d4d4d", lw=1.8, label="Control water")
            for key, color in (("water_sam_p01_deg", "#ef3b2c"), ("water_sam_p05_deg", "#fdae61"), ("water_sam_p10_deg", "#fee08b")):
                ax.axvline(float(evaluation[key]), color=color, lw=1.1, alpha=0.9)
            ax.axvline(float(evaluation["target_sam_deg"]), color="#8e24aa", lw=2.0, label="Held-out target")
            ax.scatter([float(evaluation["target_sam_deg"])], [float(evaluation["water_angle_percentile"])], color="#8e24aa", s=35, zorder=5)
            lower_tail_max = max(
                8.0,
                1.8 * float(evaluation["water_sam_p10_deg"]),
                1.5 * float(evaluation["target_sam_deg"]),
            )
            ax.set_xlim(0, lower_tail_max)
            ax.set_title(
                f"{spec.name} · {spec.date} · {heldout}\n"
                f"target rank P{evaluation['water_angle_percentile']:.2f}; RMS rank P{evaluation['water_rms_percentile']:.2f}",
                fontsize=9.5,
                pad=6,
            )
            ax.set_ylim(0, 100)
            ax.grid(alpha=0.25)
            if row_index == 3:
                ax.set_xlabel("Residual SAM angle (degrees)")
            if col_index == 0:
                ax.set_ylabel("Control-water ECDF (%)")
    handles = [
        Line2D([], [], color="#4d4d4d", lw=1.8, label="Control water"),
        Line2D([], [], color="#8e24aa", lw=2, label="Held-out target"),
        Line2D([], [], color="#ef3b2c", lw=1.2, label="Water P01"),
        Line2D([], [], color="#fdae61", lw=1.2, label="Water P05"),
        Line2D([], [], color="#fee08b", lw=1.2, label="Water P10"),
    ]
    fig.suptitle(
        "Set 1 residual-SAM separation relative to each sensor's own control water (lower-tail view)",
        fontsize=14,
        y=0.995,
    )
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.945), frameon=True, fontsize=10.5, markerscale=1.15, handlelength=1.8, columnspacing=1.2)
    fig.subplots_adjust(top=0.89, bottom=0.055, left=0.06, right=0.99, hspace=0.24, wspace=0.10)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_table(summary: pd.DataFrame, output: Path) -> None:
    table = summary[
        [
            "sensor",
            "date",
            "window",
            "heldout",
            "target_sam_deg",
            "water_angle_percentile",
            "target_residual_rms",
            "water_rms_percentile",
            "water_sam_p01_deg",
            "water_residual_rms_p95",
            "candidate_n_p05_angle",
            "false_candidate_n_p05_angle",
            "heldout_pass_p05_angle",
            "heldout_pass_p01_joint",
        ]
    ].copy()
    for column in (
        "target_sam_deg",
        "water_angle_percentile",
        "target_residual_rms",
        "water_rms_percentile",
        "water_sam_p01_deg",
        "water_residual_rms_p95",
    ):
        table[column] = table[column].map(lambda value: f"{value:.4f}")
    table = table.rename(
        columns={
            "sensor": "Sensor",
            "date": "Date",
            "window": "Window",
            "heldout": "Held\nout",
            "target_sam_deg": "Target\nSAM (°)",
            "water_angle_percentile": "Water angle\nrank (%)",
            "target_residual_rms": "Target\nresidual RMS",
            "water_rms_percentile": "Water RMS\nrank (%)",
            "water_sam_p01_deg": "Water SAM\nP01 (°)",
            "water_residual_rms_p95": "Water RMS\nP95",
            "candidate_n_p05_angle": "P05 angle\ncandidates",
            "false_candidate_n_p05_angle": "P05 outside\ntarget buffers",
            "heldout_pass_p05_angle": "Target passes\nP05",
            "heldout_pass_p01_joint": "Passes strict\nP01+RMS P95",
        }
    )
    fig, ax = plt.subplots(figsize=(20.5, 6.2))
    ax.axis("off")
    artist = ax.table(
        cellText=table.values,
        colLabels=table.columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
    )
    artist.auto_set_font_size(False)
    artist.set_fontsize(7.8)
    artist.scale(1.0, 1.55)
    for (row, col), cell in artist.get_celld().items():
        if row == 0:
            cell.set_facecolor("#d9eaf7")
            cell.set_text_props(weight="bold")
            cell.set_height(cell.get_height() * 1.65)
        elif row % 2 == 0:
            cell.set_facecolor("#f5f5f5")
    ax.set_title(
        "Set 1 four-sensor leave-one-target-out residual-SAM summary\n"
        "Primary shape diagnostic: SAM ≤ control-water P05; strict P01+RMS P95 retained as sensitivity test",
        fontsize=13,
        pad=16,
    )
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_readme(output: Path, summary: pd.DataFrame) -> None:
    compact = summary[
        [
            "sensor",
            "date",
            "window",
            "heldout",
            "target_sam_deg",
            "water_angle_percentile",
            "water_rms_percentile",
            "candidate_n_p05_angle",
            "false_candidate_n_p05_angle",
            "heldout_pass_p05_angle",
            "heldout_pass_p01_joint",
        ]
    ].copy()
    headers = [str(column) for column in compact.columns]
    markdown_rows = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in compact.itertuples(index=False, name=None):
        values: list[str] = []
        for value in row:
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        markdown_rows.append("| " + " | ".join(values) + " |")
    lines = [
        "# Set 1 four-sensor leave-one-target-out residual SAM",
        "",
        "## Inputs and fixed design",
        "",
        "- Set 1: S2/EnMAP 2026-06-25; PRISMA/Planet 2026-06-24.",
        "- S2 is the geometric reference for all three non-S2 sensors.",
        "- Sensor-native SAM spectra and mapped candidate cells use 1x1 pixels for S2, Planet, EnMAP, and PRISMA.",
        "- The physically matched S2 3x3 / Planet 10x10 windows belong to the separate rhorc comparison workflow and are not used in this native-resolution SAM analysis.",
        "- The fixed publication label is `Water` (internal compatibility ID: `W01`).",
        "- Identical geographic map bounds are used for all sensors.",
        "",
        "## Method",
        "",
        "1. For every candidate pixel/window, compute the residual spectrum `D = rhorc(candidate) - rhorc(Water)`.",
        "2. Hold out one target. Normalize the other two target residuals, average them, and normalize the mean to form the reference signature.",
        "3. Build one SET-specific S2 NDWI (Green-NIR > 0) water mask and project it to every registered sensor grid, so all sensors use the same water-domain definition.",
        "4. Compute SAM between the reference signature and all residual spectra in the resulting open-water domain.",
        "5. Remove target/Water neighborhoods and erode the shoreline before estimating the control-water distributions.",
        "6. The primary shape-only diagnostics retain the control-water P01, P05, and P10 lower tails.",
        "7. A strict joint sensitivity gate additionally requires residual RMS >= the control-water P95; it is not used as the primary map because it can reject real low-fraction targets.",
        "",
        "The RMS diagnostic remains essential: a Water-minus-Water residual is near zero, so its SAM angle is numerically unstable. However, the Set 1 targets do not reach the water-RMS P95, so that deliberately strict joint gate is reported as a sensitivity test rather than adopted as the detection rule.",
        "",
        "## Interpretation",
        "",
        "- Compare each held-out target with the control-water distribution from the same sensor.",
        "- Smaller water-angle percentile means stronger shape separation.",
        "- Larger water-RMS percentile means stronger residual magnitude relative to ordinary water variability.",
        "- Do not compare absolute SAM angles directly across sensors because their band sets and spectral responses differ.",
        "- This is a diagnostic leave-one-target-out result, not an independent final accuracy assessment.",
        "- The target-matched map deliberately uses the held-out target angle as its threshold, so target inclusion in that figure is by construction.",
        "- No MNDWI is used. Every sensor uses the SET-specific S2 NDWI mask projected to its corrected grid. The manual shoreline polygon, when supplied, is rasterized independently on each native grid.",
        "- Red outlines are exact sensor-native 1x1 pixel polygons calculated from corrected pixel-corner grids, not fixed-size display markers.",
        "- `set1_exact_native_candidate_pixel_corners.csv` records every target-location pixel corner and verifies whether the requested coordinate lies inside it.",
        "",
        "## Figure roles for manuscript comparison",
        "",
        "- `01_p02_s2_planet_enmap_prisma.png`: P02 leave-one-target-out validation map. Rows are S2, Planet, EnMAP, and PRISMA; columns are held-out T1, T2, and T3. Red outlines are P02 candidates; green/purple filled native pixels identify PASS/FAIL held-out targets and cyan pixels identify references. `n` is the candidate-pixel count within that panel.",
        "- `08_target_matched_s2_planet_enmap_prisma.png`: target-matched spatial diagnostic in the same layout. It uses the held-out target SAM value as its threshold, so it reports water rank and `n`, not PASS/FAIL. It is supporting spatial context, not the accuracy result.",
        "- `09_mean_target_template_p05_s2_planet_enmap_prisma.png` and `10_mean_target_template_control_water_ecdf.png`: descriptive mean-template diagnostics. T1, T2, and T3 contribute equally through their L2-normalized Target-Water residuals; their spatial P05 candidates and their ranks within each sensor's surrounding-water distribution are shown. Because all targets construct the mean template, these figures are not independent validation.",
        "- `set1_mean_target_template_summary.csv`: mean-template SAM values, water ranks, and P01/P05/P10 status for T1, T2, and T3.",
        "- For cross-sensor inference, use the held-out control-water percentile and P05 pass fraction in `set1_loto_residual_sam_summary.csv`, not raw candidate `n`, because native pixel areas differ substantially among sensors.",
        "- `00b_sensor_specific_ndwi_mask_check.png`: concise mask audit. Panel titles show sensor and date only; the legend identifies masked land and target-containing pixels.",
        "",
        "## Reproduction",
        "",
        "```powershell",
        "D:\\remotesensing_env\\python.exe scripts\\analysis\\run_set1_four_sensor_loto_residual_sam.py",
        "```",
        "",
        "## Output summary",
        "",
        *markdown_rows,
        "",
    ]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_number = args.set_number
    config = set_paths(set_number)
    project = Path(__file__).resolve().parents[2]
    output = (
        args.output.resolve()
        if args.output is not None
        else project / "DATA/analysis_results/SET1_TO_SET5_MEAN_TEMPLATE_AND_LOTO" / f"SET{set_number}"
    )
    output.mkdir(parents=True, exist_ok=True)
    cells_by_sensor = cells_for_set(set_number, config)
    master_mask = build_s2_master_mask(config["nc"]["S2"], "NDWI")
    manual_shoreline_lines = load_manual_shoreline_csv(args.manual_shoreline_csv)
    manual_polygon_sets = load_manual_polygons_json(args.manual_polygons_json)
    results: list[dict[str, object]] = []
    for spec in specs(config):
        print(f"Analyzing {spec.name} ({spec.date}) ...", flush=True)
        results.append(
            analyze_sensor(
                spec,
                cells_by_sensor[spec.name],
                master_mask,
                manual_shoreline_lines,
                args.manual_buffer_m,
                manual_polygon_sets.get(spec.name, []),
            )
        )

    summary = pd.concat([result["summary"] for result in results], ignore_index=True)
    scores = pd.concat([result["scores"] for result in results], ignore_index=True)
    candidates = pd.concat([result["candidates"] for result in results], ignore_index=True)
    pooled_summary = pd.concat(
        [result["pooled"]["target_rows"] for result in results],
        ignore_index=True,
    )
    summary.to_csv(output / "set1_loto_residual_sam_summary.csv", index=False)
    scores.to_csv(output / "set1_control_water_scores.csv", index=False)
    candidates.to_csv(output / "set1_p01_p05_p10_angle_candidates.csv", index=False)
    pooled_summary.to_csv(output / "set1_mean_target_template_summary.csv", index=False)
    footprints = candidate_pixel_table(results)
    footprints.to_csv(output / "set1_exact_native_candidate_pixel_corners.csv", index=False)
    if not bool(footprints["requested_coordinate_inside_footprint"].all()):
        failed = footprints.loc[
            ~footprints["requested_coordinate_inside_footprint"],
            ["sensor", "target"],
        ].drop_duplicates()
        print(
            "QA warning: requested coordinate lies outside the selected native "
            "pixel after registration; the extraction row/column remains the "
            "authoritative target location:\n" + failed.to_string(index=False),
            flush=True,
        )
    p02_rows: list[dict[str, object]] = []
    for result in results:
        spec: SensorSpec = result["spec"]
        for evaluation in result["evaluations"]:
            threshold, gate, passed = p02_angle_gate(result, evaluation)
            p02_rows.append(
                {
                    "sensor": spec.name,
                    "date": spec.date,
                    "heldout": evaluation["heldout"],
                    "target_sam_deg": evaluation["target_sam_deg"],
                    "control_water_p02_threshold_deg": threshold,
                    "control_water_percentile_of_target": evaluation["water_angle_percentile"],
                    "heldout_pass_p02": passed,
                    "candidate_pixel_n_p02": int(gate.sum()),
                }
            )
    pd.DataFrame(p02_rows).to_csv(output / "set1_p02_loto_validation_summary.csv", index=False)
    plot_sensor_mask_check(results, output / "00b_sensor_specific_ndwi_mask_check.png")
    if manual_shoreline_lines and args.manual_buffer_m > 0:
        plot_common_manual_mask_audit(
            results,
            output / "00c_common_manual_shoreline_mask_audit.png",
            args.manual_buffer_m,
        )
    plot_reference_style_p02_maps(
        results,
        output / "01_p02_s2_planet_enmap_prisma.png",
        set_number,
    )
    plot_target_matched_maps(
        results,
        output / "08_target_matched_s2_planet_enmap_prisma.png",
        set_number,
    )
    plot_pooled_target_template_p05_maps(
        results,
        output / "09_mean_target_template_p05_s2_planet_enmap_prisma.png",
        set_number,
    )
    plot_pooled_target_template_ecdf(
        results,
        output / "10_mean_target_template_control_water_ecdf.png",
        set_number,
    )
    write_readme(output, summary)
    print(summary.to_string(index=False))
    print(f"Saved: {output}")
    return
    plot_primary_percentile_heatmap(
        summary,
        output / "05_paper_primary_target_percentile_heatmap.png",
    )
    plot_hierarchical_percentile_maps(
        results,
        output / "06_paper_nested_p01_p05_p10_spatial_maps.png",
    )
    plot_p05_area_context(
        summary,
        output / "07_p05_candidate_coverage_context.png",
    )
    plot_target_matched_maps(
        results,
        output / "00_set1_target_matched_residual_sam_reference_style.png",
    )
    for result in results:
        sensor_slug = str(result["spec"].name).lower()
        plot_sensor_percentile_grid(
            result,
            output / f"04_{sensor_slug}_native_1x1_p01_p05_p10_maps.png",
        )
    plot_maps(
        results,
        output / "01a_set1_loto_residual_sam_p01_angle_maps.png",
        "p01_angle",
        "SAM ≤ control-water P01",
        "candidate_n_p01_angle",
    )
    plot_maps(
        results,
        output / "01b_set1_loto_residual_sam_p05_angle_maps.png",
        "p05_angle",
        "SAM ≤ control-water P05",
        "candidate_n_p05_angle",
    )
    plot_maps(
        results,
        output / "01c_set1_loto_residual_sam_p10_angle_maps.png",
        "p10_angle",
        "SAM ≤ control-water P10",
        "candidate_n_p10_angle",
    )
    plot_maps(
        results,
        output / "01d_set1_loto_residual_sam_p01_joint_rms_p95_maps.png",
        "p01_gate",
        "SAM ≤ P01 + residual RMS ≥ P95",
        "candidate_n_p01_joint",
    )
    plot_ecdf(results, output / "02_set1_control_water_angle_ecdf.png")
    plot_table(summary, output / "03_set1_loto_summary_table.png")
    write_readme(output, summary)
    print(summary.to_string(index=False))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
