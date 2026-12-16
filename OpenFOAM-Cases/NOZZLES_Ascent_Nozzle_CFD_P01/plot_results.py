"""NOZZLES | Graph saved nozzle CFD results without launching OpenFOAM."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


def cea_reference(package, case_name, point):
    geometries = {
        "01_Earth_Departure_Bell": "bell",
        "02_Earth_Departure_Staged_Ellipse": "ellipse",
    }
    path = package / "cea-lox-rp1.json"
    if case_name not in geometries or not path.is_file():
        return {}
    data = json.loads(path.read_text())
    return data.get("points", {}).get(point, {}).get("stations", {}).get(geometries[case_name], {})


def create_graphs(run, package):
    # Imports happen after argument parsing so --help works without the dependencies.
    try:
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import image as mpl_image
        import report_thrust
        import flow_diagnostics
    except ImportError as exc:
        raise RuntimeError(
            f"Missing plotting dependency: {exc}. Use ParaView's pvpython with numpy, "
            "matplotlib and vtkmodules available. Set PV_PYTHON to its executable when using Allgraphs."
        ) from exc

    marker = run / ".nozzles-work"
    if not marker.is_file():
        raise ValueError(f"Missing {marker}. Pass the work/<operating-point> directory created by Allrun.")
    case_name, separator, point = marker.read_text().strip().partition(":")
    if not separator or not point:
        raise ValueError(f"Invalid work-folder marker in {marker}")
    if any(run.glob("processor[0-9]*")):
        raise ValueError("This reporter expects a serial or reconstructed case. Reconstruct parallel results yourself first.")
    logo = None
    reference = cea_reference(package, case_name, point)
    print(f"Reading saved flow fields from {run}", flush=True)
    print("Extracting the near-lip flow at each saved time. Large meshes may take several minutes.", flush=True)
    diagnostics = flow_diagnostics.DiagnosticCollector(run, package, case_name)
    rows = report_thrust.report(run, diagnostics=diagnostics)
    rows.sort(key=lambda row: row["time_s"])
    times = np.array([row["time_s"] for row in rows], dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Saved times must be finite, positive and distinct.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = run / "graphs" / stamp
    output.mkdir(parents=True, exist_ok=False)
    print(f"Graph output directory: {output}", flush=True)
    with (output / "thrust.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#151515", "text.color": "#151515",
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })
    written, skipped = [], []
    series_styles = (("#151515", "-", "o"), ("#737373", "--", "s"), ("#a0a0a0", ":", "^"))

    def graph(filename, title, ylabel, series, note, reference_value=None, zero_line=False):
        arrays = []
        for key, label, factor in series:
            values = np.array([np.nan if row.get(key) is None else row[key] for row in rows], dtype=float) * factor
            arrays.append((label, values))
        if not any(np.isfinite(values).any() for _, values in arrays):
            skipped.append(f"{filename}: no matching inlet mass-flow data was available.")
            return
        fig, ax = plt.subplots(figsize=(10.5, 6.5))
        try:
            fig.subplots_adjust(left=0.13, right=0.95, bottom=0.21, top=0.75)
            fig.text(0.13, 0.91, title, fontsize=20, weight="bold")
            fig.text(0.13, 0.85, f"{case_name}  |  {point}", fontsize=10)
            for (label, values), (color, linestyle, shape) in zip(arrays, series_styles):
                # NaNs create gaps where an inlet sample is unavailable.
                ax.plot(times, values, label=label, color=color, linestyle=linestyle,
                        marker=shape, markersize=4, linewidth=1.6)
            if reference_value is not None:
                ax.axhline(reference_value, color="#555555", linestyle=":", linewidth=1.1,
                           label="CEA ideal equilibrium reference")
            if zero_line:
                ax.axhline(0, color="#a0a0a0", linewidth=0.8)
            ax.set_xlabel("Saved simulation time (s)")
            ax.set_ylabel(ylabel)
            ax.grid(axis="both", alpha=0.18, color="#555555")
            ax.legend(loc="best", frameon=False, fontsize=9)
            if len(times) == 1:
                ax.set_xlim(max(0, times[0] - max(0.001, times[0] * 0.1)), times[0] + max(0.001, times[0] * 0.1))
                fig.text(0.13, 0.12, "One saved time is available. A time trend requires additional saved times.", fontsize=9)
            fig.text(0.13, 0.075, note, fontsize=9)
            fig.text(0.13, 0.035, "NOZZLES  |  Saved CFD fields  |  Near-lip section 2 mm upstream of the exit", fontsize=8, color="#555555")
            target = output / filename
            temporary = target.with_suffix(".png.tmp")
            fig.savefig(temporary, format="png", dpi=220)
            temporary.replace(target)
            written.append(filename)
            print(f"Saved {target}", flush=True)
        finally:
            plt.close(fig)

    thrust_reference = reference.get("ideal_axial_thrust_at_ambient_N")
    graph("01_gross_thrust.png", "Gross axial thrust", "Gross axial thrust (MN)",
          [("gross_axial_thrust_N", "CFD gross thrust", 1e-6)],
          "Watch for a settled value or a repeatable fluctuation. Full installed engine force is outside this calculation.",
          reference_value=thrust_reference * 1e-6 if thrust_reference is not None else None)
    graph("02_specific_impulse.png", "Gross specific impulse", "Gross specific impulse (s)",
          [("gross_Isp_using_inlet_mdot_s", "Gross thrust / inlet propellant flow / standard gravity", 1)],
          "Interpret Isp after the flow settles and inlet and exit flow agree. The CEA and CFD gas models differ.",
          reference_value=reference.get("ideal_Isp_at_ambient_s"))
    graph("03_mass_flow.png", "Inlet and near-exit mass flow", "Net mass flow (kg/s)",
          [("inlet_net_mdot_kg_s", "Inlet", 1), ("near_lip_net_mdot_kg_s", "Near exit", 1)],
          "A startup difference can reflect gas accumulating inside the nozzle. Inspect agreement after the transient.")
    graph("04_flow_imbalance.png", "Inlet-to-exit flow difference", "(Near-exit flow - inlet flow) / inlet flow (%)",
          [("relative_mass_imbalance", "Relative flow difference", 100)],
          "The inlet-to-exit difference includes transient storage. It is a diagnostic, with zero shown as a reference.",
          zero_line=True)
    graph("05_near_exit_backflow.png", "Reverse flow at the nozzle exit", "Near-lip section area with negative axial velocity (%)",
          [("backflow_area_fraction", "Near-exit backflow area", 100)],
          "This measures reverse flow on the nozzle cut. Inspect the full plume separately in ParaView.", zero_line=True)
    graph("06_thrust_components.png", "Contributions to gross thrust", "Axial force contribution (MN)",
          [("axial_momentum_N", "Exhaust momentum", 1e-6),
           ("ambient_referenced_pressure_N", "Pressure relative to ambient", 1e-6),
           ("gross_axial_thrust_N", "Total gross thrust", 1e-6)],
          "A negative pressure contribution indicates exit pressure below ambient on average.", zero_line=True)

    additional, diagnostic_messages, diagnostic_notes = flow_diagnostics.write_graphs(
        diagnostics, rows, run, output, logo, case_name, point, plt)
    written.extend(additional)
    skipped.extend(diagnostic_messages)

    solver_log = run / "log.rhoCentralFoam"
    normal_end = False
    if solver_log.is_file():
        with solver_log.open(errors="replace") as stream:
            normal_end = any(line.strip() == "End" for line in stream)
    summary = [
        "NOZZLES", f"Run directory: {run}", f"Graph output: {output}",
        f"Saved samples: {len(rows)}", f"Saved time range (s): {times[0]:.12g} to {times[-1]:.12g}",
        f"Normal solver End marker found: {'yes' if normal_end else 'no; graphs may describe a partial run'}",
        "", "What the graphs test",
        "1. Gross thrust and its time variation.",
        "2. Gross specific impulse, using inlet propellant mass flow.",
        "3. Agreement between inlet and near-exit mass flow.",
        "4. Relative inlet-to-exit flow difference, including transient storage.",
        "5. Reverse-flow area on the nozzle's near-lip cut.",
        "6. Momentum and ambient-referenced pressure contributions to gross thrust.",
        "7. Throat/near-exit Mach, pressure ratio, and storage-aware sampled mass balance.",
        "8. Final centerline speed, Mach, static pressure and temperature.",
        "9. Final full-domain axial slices of speed, Mach, pressure, temperature and signed axial velocity.",
        "10. Courant/timestep history, actual U/e correction residuals, and full-domain field extrema.",
        "", "Interpretation",
        "Each result uses the nozzlePassage zone and the saved positive flow times.",
        "The CEA lines are ideal equilibrium references. The CFD uses a constant-property gas surrogate.",
        "These histories do not establish grid independence, wall heat flux, or full installed engine performance.",
        "No pass/fail tolerance or time-averaging interval has been assumed.",
        "", "Additional diagnostic interpretation", *diagnostic_notes,
        "", "Written files", "thrust.csv", "flow_diagnostics.csv", *written,
    ]
    for filename in ("centerline_profile.csv", "solver_diagnostics.csv"):
        if (output / filename).is_file():
            summary.append(filename)
    if skipped:
        summary.extend(["", "Diagnostic warnings or skipped graphs", *skipped,
                        "The inletMassFlux output is needed for inlet-based Isp and mass-balance comparisons."])
    (output / "GRAPH_SUMMARY.txt").write_text("\n".join(summary) + "\n")
    print(f"Finished. Saved {len(written)} graphs and the underlying CSV in {output}", flush=True)
    for message in skipped:
        print(message if message.startswith("WARNING") else f"Diagnostic note: {message}", flush=True)
    if not normal_end:
        print("The solver log has no normal End marker. Check whether this is a partial or interrupted run.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Completed work/<operating-point> directory")
    args = parser.parse_args()
    try:
        create_graphs(args.run.resolve(), Path(__file__).resolve().parent)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(2, f"Graph generation stopped: {exc}\n")


if __name__ == "__main__":
    main()
