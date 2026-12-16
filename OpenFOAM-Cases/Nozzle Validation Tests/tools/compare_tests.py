#!/usr/bin/env python3
"""Create a NOZZLES comparison table from two or more nozzle test summaries."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


NUMERIC_METRICS = (
    "mass_closure_error_percent",
    "throat_area_weighted_mach",
    "stagnation_enthalpy_variation_percent",
    "stagnation_pressure_loss_percent",
    "exit_mass_weighted_entropy_change_j_kg_k",
    "axial_thrust_n",
    "thrust_coefficient",
    "center_thrust_share_percent",
    "middle_thrust_share_percent",
    "rim_thrust_share_percent",
)


def read_summary(path: Path) -> dict[str, str]:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise ValueError(f"Expected one summary row in {path}, found {len(rows)}")
    row = rows[0]
    row["summary_path"] = str(path.resolve())
    return row


def percent_change(value: float, baseline: float) -> float | None:
    if baseline == 0:
        return None
    return 100.0 * (value - baseline) / abs(baseline)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    root = args.root.resolve()
    paths = sorted(root.glob("Test_*/Validation_Results/01_Validation_Summary.csv"))
    if len(paths) < 2:
        raise SystemExit("At least two completed test summaries are required")

    rows = [read_summary(path) for path in paths]
    baseline = rows[0]
    output = args.output or root / "Comparison_Summary.csv"
    header = list(rows[0])
    for metric in NUMERIC_METRICS:
        header.append(f"{metric}_change_vs_{baseline['test_id']}_percent")

    rendered: list[dict[str, str]] = []
    for row in rows:
        result = dict(row)
        for metric in NUMERIC_METRICS:
            change = percent_change(float(row[metric]), float(baseline[metric]))
            result[f"{metric}_change_vs_{baseline['test_id']}_percent"] = (
                "" if change is None else f"{change:.8g}"
            )
        rendered.append(result)

    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        writer.writerows(rendered)

    markdown = output.with_suffix(".md")
    selected = (
        "mass_closure_error_percent",
        "stagnation_pressure_loss_percent",
        "axial_thrust_n",
        "thrust_coefficient",
        "rim_thrust_share_percent",
    )
    lines = [
        '',
        "",
        "# NOZZLES nozzle-test comparison",
        "",
        f"Baseline: `{baseline['test_id']}`",
        "",
        "| Test | " + " | ".join(selected) + " |",
        "|---|" + "---:|" * len(selected),
    ]
    for row in rows:
        lines.append(
            "| " + row["test_id"] + " | "
            + " | ".join(f"{float(row[name]):.6g}" for name in selected)
            + " |"
        )
    markdown.write_text("\n".join(lines) + "\n")
    print(f"Wrote {output}")
    print(f"Wrote {markdown}")


if __name__ == "__main__":
    main()

