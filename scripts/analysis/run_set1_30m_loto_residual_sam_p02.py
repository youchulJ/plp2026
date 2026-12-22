"""Per-SET leave-one-target-out residual SAM with matched ~30 m support and P02."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import run_set1_four_sensor_loto_residual_sam as legacy
from paper_map_labels import draw_target

WINDOWS = {"S2": 3, "Planet": 10, "EnMAP": 1, "PRISMA": 1}
PASS_COLOR = "#ef4444"
FAIL_COLOR = "#00BFC4"
CANDIDATE_COLOR = "#f4c542"
PAPER_OUT = ROOT / "DATA/PAPER FIGURE/result4"
READABLE_LABELS = False


def target_neighborhood(result: dict[str, object]) -> np.ndarray:
    shape = np.asarray(result["water_mask"]).shape
    mask = np.zeros(shape, dtype=bool)
    radius = max(1, result["spec"].window // 2) + 2
    for target in legacy.TARGETS:
        row, col = result["cells"][target]
        legacy.mark_square(mask, row - result["row0"], col - result["col0"], radius)
    return mask


def map_panel(ax: plt.Axes, result: dict[str, object], fold: dict[str, object],
              passed: bool, panel: int) -> None:
    display = np.asarray(result["rgb"]).copy()
    display[~np.asarray(result["water_mask"])] = 0.88
    lon, lat = np.asarray(result["lon"]), np.asarray(result["lat"])
    ax.imshow(display, extent=(float(np.nanmin(lon)), float(np.nanmax(lon)),
                               float(np.nanmin(lat)), float(np.nanmax(lat))),
              origin="upper", interpolation="nearest")
    legacy.draw_candidate_pixels(ax, result, fold["p02_candidate"],
                                 color=CANDIDATE_COLOR)
    if READABLE_LABELS and ax.collections:
        ax.collections[-1].set_alpha(0.50)
    target = str(fold["heldout"])
    polygon = legacy.draw_selected_target_pixel(
        ax, result, target, color=PASS_COLOR, linewidth=1.5 if passed and not READABLE_LABELS else 0.0
    )
    if READABLE_LABELS:
        draw_target(ax, polygon, target, passed, PASS_COLOR, FAIL_COLOR, fontsize=14)
    if not passed and not READABLE_LABELS:
        for first, last in ((0, 2), (1, 3)):
            ax.plot(polygon[[first, last], 0], polygon[[first, last], 1],
                    color=FAIL_COLOR, linewidth=0.8, zorder=11)
    west, east = float(np.min(polygon[:, 0])), float(np.max(polygon[:, 0]))
    south, north = float(np.min(polygon[:, 1])), float(np.max(polygon[:, 1]))
    if not READABLE_LABELS:
        ax.text(east - 0.20 * (east - west), north - 0.20 * (north - south),
                target, color=PASS_COLOR if passed else FAIL_COLOR, fontsize=7,
                weight="bold", ha="left", va="bottom", zorder=12)
    ax.set_xlim(legacy.MAP_BOUNDS[0], legacy.MAP_BOUNDS[1])
    ax.set_ylim(legacy.MAP_BOUNDS[2], legacy.MAP_BOUNDS[3])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.tick_params(labelsize=10)
    import matplotlib.patheffects as pe
    ax.text(.025, .975, f"({chr(97+panel)})", transform=ax.transAxes,
            fontsize=14, fontweight="bold", color="white", ha="left", va="top",
            path_effects=[pe.withStroke(linewidth=2, foreground="#333333")], zorder=30)


def main() -> None:
    global READABLE_LABELS
    parser = argparse.ArgumentParser()
    parser.add_argument("--set-number", type=int, choices=(1, 2, 3, 4, 5), default=1)
    parser.add_argument("--palette", choices=("instagram_gradient", "yj"))
    parser.add_argument("--paper-output", type=Path)
    parser.add_argument("--readable-labels", action="store_true")
    parser.add_argument("--font", default="Courier New")
    args = parser.parse_args()
    READABLE_LABELS = args.readable_labels
    set_number = args.set_number
    if args.palette == "instagram_gradient":
        global PASS_COLOR, FAIL_COLOR, CANDIDATE_COLOR, PAPER_OUT
        PASS_COLOR = "#d62976"
        FAIL_COLOR = "#4f5bd5"
        CANDIDATE_COLOR = "#feda75"
        PAPER_OUT = PAPER_OUT / "instagram_gradient"
        plt.rcParams.update({"font.family": "Courier New", "pdf.fonttype": 42})
    if args.palette == "yj":
        PASS_COLOR, FAIL_COLOR, CANDIDATE_COLOR = "#CC79A7", "#0072B2", "#E69F00"
    if args.paper_output:
        PAPER_OUT = args.paper_output
    out = ROOT / f"DATA/coregistration_test/SET{set_number}_30M_LOTO_RESIDUAL_SAM_P02_20260928"
    if args.palette:
        out = PAPER_OUT / "map_analysis"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": args.font, "pdf.fonttype":42})
    config = legacy.set_paths(set_number)
    cells = legacy.cells_for_set(set_number, config)
    master = legacy.build_s2_master_mask(config["nc"]["S2"], "NDWI")
    results = []
    records = []
    water_rows = []
    for original in legacy.specs(config):
        spec = replace(original, window=WINDOWS[original.name])
        print(f"Analyzing {spec.name} ({spec.window}x{spec.window})", flush=True)
        result = legacy.analyze_sensor(spec, cells[spec.name], master)
        near_targets = target_neighborhood(result)
        for fold in result["evaluations"]:
            score = np.asarray(fold["angle_map"])
            control = np.asarray(fold["control_mask"])
            water_scores = score[control]
            cutoff = float(np.percentile(water_scores, 2))
            evaluation = np.asarray(fold["evaluation_domain"])
            candidate = evaluation & np.isfinite(score) & (score <= cutoff)
            target = str(fold["heldout"])
            row, col = result["cells"][target]
            center = (row - result["row0"], col - result["col0"])
            target_score = float(fold["target_sam_deg"])
            if not np.isclose(score[center], target_score, atol=1e-7):
                raise RuntimeError(f"{spec.name}/{target}: target score mismatch")
            passed = target_score <= cutoff
            fold["p02_candidate"] = candidate
            fold["p02_cutoff_deg"] = cutoff
            fold["p02_pass"] = passed
            records.append({
                "sensor": spec.name,
                "heldout": target,
                "reference_targets": fold["reference_targets"],
                "support_window": f"{spec.window}x{spec.window}",
                "band_count": len(result["wavelengths"]),
                "fixed_water_id": "W01",
                "control_n": int(control.sum()),
                "water_p02_cutoff_deg": cutoff,
                "heldout_score_deg": target_score,
                "margin_p02_minus_score_deg": cutoff - target_score,
                "heldout_pass_p02": passed,
                "heldout_water_percentile": 100.0 * float(np.mean(water_scores <= target_score)),
                "valid_support_centers": int(evaluation.sum()),
                "candidate_support_centers": int(candidate.sum()),
                "candidate_near_known_targets_n": int((candidate & near_targets).sum()),
                "candidate_outside_known_targets_n": int((candidate & ~near_targets).sum()),
            })
            for value in water_scores:
                water_rows.append({"sensor": spec.name, "heldout": target,
                                   "water_score_deg": float(value),
                                   "at_or_below_p02": bool(value <= cutoff)})
        results.append(result)

    summary = pd.DataFrame(records)
    summary.to_csv(out / f"set{set_number}_30m_loto_p02_summary.csv", index=False,
                   encoding="utf-8-sig")
    pd.DataFrame(water_rows).to_csv(out / f"set{set_number}_30m_loto_water_control_scores.csv",
                                    index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(4, 3, figsize=(13.5, 16.2), constrained_layout=True)
    fig.get_layout_engine().set(hspace=0.065)
    for row, result in enumerate(results):
        for col, fold in enumerate(result["evaluations"]):
            map_panel(axes[row, col], result, fold, bool(fold["p02_pass"]),
                      row * 3 + col)
            ax = axes[row, col]
            ax.tick_params(labelbottom=row == 3, labelleft=col == 0)
            ax.set_xticks(np.arange(26.522,26.529,.002))
            if row == 0:
                ax.set_title(f"Held out: {fold['heldout']}", fontsize=15, fontweight="bold", pad=30)
            if col == 0:
                ax.text(0, 1.018, result['spec'].name, transform=ax.transAxes,
                        fontsize=15, fontweight="bold", ha="left", va="bottom")
                ax.set_ylabel("Latitude", fontsize=12, labelpad=12)
            if row == 3:
                ax.set_xlabel("Longitude", fontsize=12)
    fig.legend(handles=[
        Patch(facecolor="none", edgecolor=CANDIDATE_COLOR, label="P02 candidate"),
        Patch(facecolor="none", edgecolor=PASS_COLOR, label="Held-out target: pass"),
        Line2D([], [], marker="x", linestyle="none", color=FAIL_COLOR,
               markersize=7, markeredgewidth=0.9, label="Held-out target: fail"),
    ], loc="outside lower center", ncol=3, fontsize=12)
    # Row separators use the actual text bounds, leaving clear space on both sides.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for row in range(3):
        bottom = min(ax.get_tightbbox(renderer).y0 for ax in axes[row]) / fig.bbox.height
        top = max(ax.get_tightbbox(renderer).y1 for ax in axes[row+1]) / fig.bbox.height
        y = (bottom + top) / 2
        fig.add_artist(Line2D([axes[0,0].get_position().x0, axes[0,2].get_position().x1], [y,y], transform=fig.transFigure, color="#777777", linewidth=0.7))
    font_suffix = "courier_new" if args.font == "Courier New" else "arial"
    figure_name = f"set{set_number}_30m_loto_p02_candidate_maps" + (f"_{args.palette}_{font_suffix}" if args.palette else "")
    if not args.palette or set_number != 1:
        fig.savefig(out / f"{figure_name}.png", dpi=350,
                    facecolor="white")
        fig.savefig(out / f"{figure_name}.pdf", facecolor="white")
    if set_number == 1:
        PAPER_OUT.mkdir(parents=True, exist_ok=True)
        fig.savefig(PAPER_OUT / f"{figure_name}.png", dpi=350, facecolor="white")
        fig.savefig(PAPER_OUT / f"{figure_name}.pdf", facecolor="white")
        plt.rcParams["svg.fonttype"] = "path"
        fig.savefig(PAPER_OUT / f"{figure_name}.svg", facecolor="white")
    plt.close(fig)
    readme = f"""# SET{set_number} matched-support LOTO residual SAM, water P02

Each fold withholds one target from the residual reference. The other two
target-minus-W01 residuals are unit-normalized, averaged, and normalized again.
All mapped supports and water controls are scored by SAM to this reference.
Spatial supports are S2 3x3, Planet 10x10, EnMAP 1x1, PRISMA 1x1, matching the
three-target pooled map. The same SET{set_number} S2-derived NDWI mask is projected to
each sensor. Control water excludes shoreline-adjacent supports and the three
target and W01 neighborhoods. The second percentile of water-control scores
is recalculated for each sensor and held-out target; a target passes if its
score is at or below that cutoff. These are scene-calibrated internal holdout
results, not transfer to another date or an independent false-positive rate.

Candidate counts are support centers; S2 and Planet windows overlap, and
off-target candidates are unconfirmed rather than verified false positives.
The fixed W01 background is shared within each sensor and fold. A held-out
target is absent from the reference vector, but all known target neighborhoods
are excluded when calibrating water P02.

Files: set{set_number}_30m_loto_p02_summary.csv, set{set_number}_30m_loto_water_control_scores.csv,
set{set_number}_30m_loto_p02_candidate_maps.png/.pdf.
"""
    readme += f"\n## SET{set_number} outcomes\n\n"
    readme += (f"{int(summary.heldout_pass_p02.sum())} of 12 held-out targets passed "
               "their fold-specific water P02 cutoff.\n\n")
    readme += "| Sensor | Held-out target | References | Water P02 (deg) | Target SAM (deg) | Pass |\n"
    readme += "|---|---|---|---:|---:|---|\n"
    for record in records:
        readme += (f"| {record['sensor']} | {record['heldout']} | "
                   f"{record['reference_targets']} | "
                   f"{record['water_p02_cutoff_deg']:.2f} | "
                   f"{record['heldout_score_deg']:.2f} | "
                   f"{'yes' if record['heldout_pass_p02'] else 'no'} |\n")
    pass_counts = summary.groupby("sensor").heldout_pass_p02.sum()
    readme += ("\nThe pass counts are "
               + ", ".join(f"{sensor} {int(pass_counts[sensor])}/3"
                           for sensor in ("S2", "Planet", "EnMAP", "PRISMA"))
               + ". These within-scene holdouts do not establish performance "
                 "on other acquisition sets or unseen waters.\n")
    (out / "README.md").write_text(readme, encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"Outputs: {out}")


if __name__ == "__main__":
    main()
