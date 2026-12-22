"""Consolidate the five within-SET LOTO residual SAM runs."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "DATA/coregistration_test"
OUT = BASE / "SET1_TO_SET5_30M_LOTO_RESIDUAL_SAM_P02_20260928"
SENSORS = ("S2", "Planet", "EnMAP", "PRISMA")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames = []
    for set_number in range(1, 6):
        folder = BASE / f"SET{set_number}_30M_LOTO_RESIDUAL_SAM_P02_20260928"
        frame = pd.read_csv(folder / f"set{set_number}_30m_loto_p02_summary.csv")
        if len(frame) != 12 or set(frame.sensor) != set(SENSORS):
            raise ValueError(f"SET{set_number}: expected 12 folds across four sensors")
        if frame.groupby("sensor").heldout.nunique().ne(3).any():
            raise ValueError(f"SET{set_number}: missing held-out target")
        frame.insert(0, "set", set_number)
        frames.append(frame)
    all_folds = pd.concat(frames, ignore_index=True)
    all_folds.to_csv(OUT / "set1_to_set5_loto_p02_all_folds.csv", index=False)

    rows = []
    for (set_number, sensor), fold in all_folds.groupby(["set", "sensor"], sort=False):
        rows.append({
            "set": set_number,
            "sensor": sensor,
            "selected_n_of_3": int(fold.heldout_pass_p02.sum()),
            "selected_targets": ",".join(fold.loc[fold.heldout_pass_p02, "heldout"]),
            "p02_min_deg": float(fold.water_p02_cutoff_deg.min()),
            "p02_max_deg": float(fold.water_p02_cutoff_deg.max()),
            "target_score_min_deg": float(fold.heldout_score_deg.min()),
            "target_score_max_deg": float(fold.heldout_score_deg.max()),
            "candidate_outside_known_targets_min_n": int(fold.candidate_outside_known_targets_n.min()),
            "candidate_outside_known_targets_max_n": int(fold.candidate_outside_known_targets_n.max()),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "set1_to_set5_loto_p02_sensor_set_summary.csv", index=False)

    lines = [
        "# SET1–5 within-SET leave-one-target-out residual SAM",
        "",
        "Each sensor and SET used the same matched spatial-support rule as the SET1 analysis. In each of three folds, two target-minus-W01 residuals formed the unit-normalized reference. The withheld target and mapped supports were scored against it. The water-control P02 cutoff was recalibrated for that sensor, SET, and fold. No target or numeric threshold was transferred between SETs.",
        "",
        "| SET | S2 | Planet | EnMAP | PRISMA | Total |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for set_number in range(1, 6):
        subset = summary.loc[summary["set"] == set_number].set_index("sensor")
        counts = [int(subset.loc[sensor, "selected_n_of_3"]) for sensor in SENSORS]
        lines.append(f"| {set_number} | " + " | ".join(f"{n}/3" for n in counts)
                     + f" | {sum(counts)}/12 |")
    totals = all_folds.groupby("sensor").heldout_pass_p02.sum()
    lines.append("| All SETs | " + " | ".join(f"{int(totals[sensor])}/15" for sensor in SENSORS)
                 + f" | {int(all_folds.heldout_pass_p02.sum())}/60 |")
    lines += [
        "",
        "These are within-scene target holdouts. The P02 percentile is the same decision rule, but each fold has a different numeric cutoff. Thus the results do not measure transfer of a fixed SET1 reference or cutoff to later scenes. Calibration water selection is about 2% by construction and is not an independent false-positive estimate. Support centers overlap in S2 and Planet, and candidates outside known target neighborhoods have unknown composition.",
        "",
        "A P02 pass indicates a target angle in the low tail of its sensor/fold water-angle distribution; it does not require a universally small absolute angle. In SET3 PRISMA, T1 and T2 pass with target angles of 50.62° and 44.72° because their fold cutoffs are 51.33° and 49.39°, respectively. These cases require caution before describing a strong target spectral match.",
        "",
        "Files: `set1_to_set5_loto_p02_all_folds.csv` contains all 60 target scores, cutoffs, ranks, and candidate counts; `set1_to_set5_loto_p02_sensor_set_summary.csv` contains the 20 sensor–SET summaries. Each SET folder contains its 12-panel PNG/PDF maps and water-control score CSV.",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
