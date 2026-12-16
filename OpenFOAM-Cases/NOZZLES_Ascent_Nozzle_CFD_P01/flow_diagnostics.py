"""NOZZLES | Additional diagnostics from saved fields; never launches OpenFOAM."""
import csv
import json
from pathlib import Path
import re

import numpy as np

R_UNIVERSAL = 8314.46261815324  # J/(kmol K); molWeight is kg/kmol.


def mach_number(velocity, temperature, gamma, mol_weight):
    """Use the same constant-property perfect-gas model as this case."""
    temperature = np.asarray(temperature, dtype=float)
    if gamma <= 1 or mol_weight <= 0:
        raise ValueError("Invalid perfect-gas constants")
    sound_squared = gamma * (R_UNIVERSAL / mol_weight) * temperature
    speed = np.linalg.norm(np.asarray(velocity, dtype=float), axis=-1)
    return np.divide(speed, np.sqrt(np.where(sound_squared > 0, sound_squared, np.nan)))


def storage_balance(times, mass, inlet, outlet):
    """A sampled control-volume check, including unsteady gas storage.

    This is not the solver's discrete continuity residual. Saved-time spacing,
    flux reconstruction and one-sided endpoint derivatives affect this check.
    """
    times, mass, inlet, outlet = [np.asarray(x, dtype=float) for x in (times, mass, inlet, outlet)]
    if len(times) < 2:
        return np.full(len(times), np.nan), np.full(len(times), np.nan)
    if np.any(np.diff(times) <= 0):
        raise ValueError("Mass-balance times must increase strictly")
    rate = np.gradient(mass, times, edge_order=1)
    defect = rate + outlet - inlet
    relative = np.divide(100 * defect, np.abs(inlet), out=np.full(len(times), np.nan),
                         where=np.isfinite(inlet) & (np.abs(inlet) > 1e-12))
    return rate, relative


def parse_solver_log(path):
    """Keep actual iterative U/e residuals; exclude diagonal bookkeeping zeros."""
    records, current, pending = {}, None, {}
    if not Path(path).is_file():
        return []
    with Path(path).open(errors="replace") as stream:
        for line in stream:
            match = re.match(r"^deltaT = (\S+)", line)
            if match:
                pending["deltaT_s"] = float(match[1])
            match = re.match(r"^Mean and max Courant Numbers = (\S+) (\S+)", line)
            if match:
                pending.update(mean_Co=float(match[1]), max_Co=float(match[2]))
            match = re.match(r"^Time = (\S+)", line)
            if match:
                current = {"time_s": float(match[1]), **pending}
                records[current["time_s"]] = current
                pending = {}
            if current is None:
                continue
            match = re.match(r"^ExecutionTime = (\S+) s\s+ClockTime = (\S+) s", line)
            if match:
                current.update(cpu_s=float(match[1]), wall_s=float(match[2]))
            match = re.match(r"^smoothSolver:\s+Solving for (Ux|Uy|Uz|e), Initial residual = ([^,]+)", line)
            if match:
                current[f"{match[1]}_initial_residual"] = float(match[2])
    return [records[t] for t in sorted(records)]


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def field_arrays(mesh):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    result = {}
    for name in ("rho", "p", "T", "U"):
        array = mesh.GetCellData().GetArray(name)
        if array is None:
            raise ValueError(f"Saved field {name} is missing")
        result[name] = vtk_to_numpy(array)
    return result


def cut_arrays(mesh, origin, normal):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkCommonDataModel import vtkPlane
    from vtkmodules.vtkFiltersCore import vtkCutter
    plane = vtkPlane()
    plane.SetOrigin(*origin)
    plane.SetNormal(*normal)
    cutter = vtkCutter()
    cutter.SetInputData(mesh)
    cutter.SetCutFunction(plane)
    cutter.GenerateTrianglesOn()
    cutter.Update()
    cut = cutter.GetOutput()
    if not cut.GetNumberOfCells() or cut.GetNumberOfCells() != cut.GetNumberOfPolys():
        raise ValueError("Empty or non-polygonal diagnostic slice")
    polys = cut.GetPolys()
    if not np.all(np.diff(vtk_to_numpy(polys.GetOffsetsArray())) == 3):
        raise ValueError("Diagnostic slice did not triangulate")
    xyz = vtk_to_numpy(cut.GetPoints().GetData()).copy()
    triangles = vtk_to_numpy(polys.GetConnectivityArray()).reshape(-1, 3).copy()
    fields = {key: value.copy() for key, value in field_arrays(cut).items()}
    return xyz, triangles, fields


def section_statistics(mesh, z, gamma, mol_weight):
    xyz, triangles, fields = cut_arrays(mesh, (0, 0, z), (0, 0, 1))
    points = xyz[triangles]
    area = np.abs(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])[:, 2]) / 2
    total = area.sum()
    if total <= 0:
        raise ValueError("Zero diagnostic section area")
    mach = mach_number(fields["U"], fields["T"], gamma, mol_weight)
    if not np.isfinite(mach).all():
        raise ValueError("Nonphysical temperature/velocity on a diagnostic section")
    return {
        "mach_area_mean": float(np.sum(area * mach) / total),
        "mach_min": float(mach.min()), "mach_max": float(mach.max()),
        "supersonic_area_fraction": float(np.sum(area[mach > 1]) / total),
        "p_area_mean_Pa": float(np.sum(area * fields["p"]) / total),
        "T_area_mean_K": float(np.sum(area * fields["T"]) / total),
        "speed_area_mean_m_s": float(np.sum(area * np.linalg.norm(fields["U"], axis=1)) / total),
    }


def clipped_cell_volumes(mesh, z):
    """Exact geometric volume weights upstream of the near-lip thrust cut."""
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    from vtkmodules.vtkCommonDataModel import vtkPlane, vtkUnstructuredGrid
    from vtkmodules.vtkFiltersGeneral import vtkClipDataSet
    from vtkmodules.vtkFiltersVerdict import vtkCellSizeFilter
    source = vtkUnstructuredGrid()
    source.ShallowCopy(mesh)
    ids = numpy_to_vtk(np.arange(mesh.GetNumberOfCells(), dtype=np.int64), deep=True)
    ids.SetName("nozzles_original_cell")
    source.GetCellData().AddArray(ids)
    plane = vtkPlane()
    plane.SetOrigin(0, 0, z)
    plane.SetNormal(0, 0, -1)  # Keep positive implicit values: z <= cut.
    clip = vtkClipDataSet()
    clip.SetInputData(source)
    clip.SetClipFunction(plane)
    clip.SetValue(0)
    sizes = vtkCellSizeFilter()
    sizes.SetInputConnection(clip.GetOutputPort())
    sizes.ComputeAreaOff()
    sizes.ComputeLengthOff()
    sizes.ComputeVertexCountOff()
    sizes.ComputeVolumeOn()
    sizes.Update()
    data = sizes.GetOutput().GetCellData()
    original = vtk_to_numpy(data.GetArray("nozzles_original_cell")).astype(np.int64)
    volumes = vtk_to_numpy(data.GetArray("Volume"))
    if not np.isfinite(volumes).all() or np.any(volumes < 0):
        raise ValueError("Invalid clipped cell volume")
    weights = np.bincount(original, weights=volumes, minlength=mesh.GetNumberOfCells())
    if not weights.sum() > 0:
        raise ValueError("Empty storage control volume")
    return weights


def axis_profile(mesh, geometry, near_lip, gamma, mol_weight):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkPolyData
    from vtkmodules.vtkFiltersCore import vtkProbeFilter
    inlet, throat = geometry["inlet_z_m"], geometry["throat_z_m"]
    z = np.unique(np.r_[np.linspace(inlet + 1e-6, near_lip, 241), throat])
    points = vtkPoints()
    points.SetDataTypeToDouble()
    for value in z:
        points.InsertNextPoint(0, 0, float(value))
    line = vtkPolyData()
    line.SetPoints(points)
    # Reader-generated point averages must not silently replace cell probes.
    source = mesh.NewInstance()
    source.ShallowCopy(mesh)
    source.GetPointData().Initialize()
    probe = vtkProbeFilter()
    probe.SetInputData(line)
    probe.SetSourceData(source)
    probe.Update()
    data = probe.GetOutput().GetPointData()
    valid = vtk_to_numpy(data.GetArray("vtkValidPointMask")).astype(bool)
    fields = {}
    for key in ("p", "T", "U"):
        if data.GetArray(key) is None:
            raise ValueError(f"Cannot probe centerline {key}")
        fields[key] = vtk_to_numpy(data.GetArray(key)).copy()
    speed = np.linalg.norm(fields["U"], axis=1)
    mach = mach_number(fields["U"], fields["T"], gamma, mol_weight)
    # Leave gaps at failed probes instead of silently connecting across them.
    for values in (speed, mach, fields["p"], fields["T"]):
        values[~valid] = np.nan
    return [{"z_m": float(z[i]), "valid": int(valid[i]), "speed_m_s": float(speed[i]),
             "Mach": float(mach[i]), "p_Pa": float(fields["p"][i]), "T_K": float(fields["T"][i])}
            for i in range(len(z))]


class DiagnosticCollector:
    required_fields = ("T",)

    def __init__(self, run, package, case_name):
        import report_thrust
        self.geometry = json.loads((run.parent.parent / "geometry/source/geometry-basis.json").read_text())
        settings = run / "system/operatingPoint"
        self.gamma = report_thrust.read_scalar(settings, "gammaModel")
        self.mol_weight = report_thrust.read_scalar(settings, "molWeight")
        self.ambient = report_thrust.read_scalar(settings, "pAmbient")
        text = (run / "system/controlDict").read_text()
        match = re.search(r"\bnearLip\s*\{[^}]*?\bpoint\s*\(\s*0\s+0\s+([^\s)]+)", text, re.S)
        if not match:
            raise ValueError("Cannot find near-lip plane for diagnostics")
        self.near_lip = float(match[1])
        self.max_co = report_thrust.read_scalar(run / "system/controlDict", "maxCo")
        self.rows, self.warnings = {}, []
        self.weights = None
        self.slice = None
        self.profile = []
        self.last_time = None
        self.log = parse_solver_log(run / "log.rhoCentralFoam")

    def observe(self, time, nozzle, internal, last=False):
        self.last_time = time
        row = {}
        try:
            domain = field_arrays(internal)
            for key in ("rho", "p", "T"):
                values = domain[key]
                finite = np.isfinite(values)
                row[f"{key}_min"] = float(values[finite].min()) if finite.any() else np.nan
                row[f"{key}_max"] = float(values[finite].max()) if finite.any() else np.nan
                row[f"{key}_invalid_cells"] = int(np.sum(~finite | (values <= 0)))
            fields = field_arrays(nozzle)
            if self.weights is None:
                self.weights = clipped_cell_volumes(nozzle, self.near_lip)
            if len(self.weights) != nozzle.GetNumberOfCells():
                raise ValueError("Mesh topology changed; static-volume weights cannot be reused")
            row["stored_gas_kg"] = float(np.sum(self.weights * fields["rho"]))
            for label, z in (("throat", self.geometry["throat_z_m"]), ("near_exit", self.near_lip)):
                row.update({f"{label}_{key}": value for key, value in
                            section_statistics(nozzle, z, self.gamma, self.mol_weight).items()})
            row["near_exit_pressure_over_ambient"] = row["near_exit_p_area_mean_Pa"] / self.ambient
        except ValueError as exc:
            self.warnings.append(f"t={time:g} s diagnostics: {exc}")
        self.rows[time] = row
        if last:
            try:
                self.profile = axis_profile(nozzle, self.geometry, self.near_lip, self.gamma, self.mol_weight)
                self.slice = cut_arrays(internal, (0, 0, 0), (0, 1, 0))
            except ValueError as exc:
                self.warnings.append(f"Final profile/slice unavailable: {exc}")


def write_graphs(collector, base_rows, run, output, logo, case_name, point, plt):
    """Write independent branded diagnostics; keep the original six plots intact."""
    from matplotlib.collections import PolyCollection
    written, skipped = [], list(collector.warnings)
    rows = [{"time_s": row["time_s"], **collector.rows.get(row["time_s"], {})} for row in base_rows]
    times = np.array([row["time_s"] for row in rows])

    def values(key, source=rows):
        return np.array([np.nan if row.get(key) is None else row[key] for row in source], dtype=float)

    rate, defect = storage_balance(times, values("stored_gas_kg"),
                                   values("inlet_net_mdot_kg_s", base_rows),
                                   values("near_lip_net_mdot_kg_s", base_rows))
    for index, row in enumerate(rows):
        row.update(storage_rate_kg_s=float(rate[index]), sampled_mass_balance_defect_pct=float(defect[index]))
        row["near_exit_plus_storage_kg_s"] = base_rows[index]["near_lip_net_mdot_kg_s"] + rate[index]
        row["inlet_net_mdot_kg_s"] = base_rows[index]["inlet_net_mdot_kg_s"]
        row["near_lip_net_mdot_kg_s"] = base_rows[index]["near_lip_net_mdot_kg_s"]
    write_csv(output / "flow_diagnostics.csv", rows)
    write_csv(output / "centerline_profile.csv", collector.profile)
    write_csv(output / "solver_diagnostics.csv", collector.log)

    def frame(title, count=1, note="", footer="Saved CFD fields"):
        fig, axes = plt.subplots(count, 1, figsize=(10.5, 6.8 if count == 1 else 8.5), squeeze=False)
        fig.subplots_adjust(left=.13, right=.91, bottom=.18, top=.77, hspace=.42)
        fig.text(.13, .92, title, fontsize=18, weight="bold")
        fig.text(.13, .865, f"{case_name}  |  {point}", fontsize=10)
        fig.text(.13, .075, note, fontsize=9)
        fig.text(.13, .035, f"NOZZLES  |  {footer}", fontsize=8, color="#555555")
        for ax in axes[:, 0]:
            ax.grid(alpha=.16)
        return fig, axes[:, 0]

    def save(fig, filename):
        try:
            temporary = (output / filename).with_suffix(".png.tmp")
            fig.savefig(temporary, format="png", dpi=220)
            temporary.replace(output / filename)
            written.append(filename)
            print(f"Saved {output / filename}", flush=True)
        finally:
            plt.close(fig)

    def history(filename, title, ylabel, series, note, line=None, band=None):
        if not any(np.isfinite(values(key)).any() for key, _ in series):
            skipped.append(f"{filename}: required saved fields or at least two mass-storage samples are unavailable.")
            return
        fig, (ax,) = frame(title, note=note)
        for (key, label), style, marker, shade in zip(series, ("-", "--", ":"), ("o", "s", "^"), ("#151515", "#737373", "#a0a0a0")):
            ax.plot(times, values(key), linestyle=style, marker=marker, color=shade,
                    label=label, linewidth=1.4, markersize=4)
        if band is not None:
            ax.fill_between(times, values(band[0]), values(band[1]), color="#777777", alpha=.15,
                            label="Throat local minimum–maximum")
        if line is not None:
            ax.axhline(line, color="#999999", linestyle=":", label=f"Reference: {line:g}")
        ax.set(xlabel="Saved simulation time (s)", ylabel=ylabel)
        ax.legend(frameon=False, fontsize=9)
        if len(times) == 1:
            ax.set_xlim(max(0, times[0] - .001), times[0] + .001)
            ax.text(.01, .97, "One saved time; no time trend established", transform=ax.transAxes, va="top", fontsize=9)
        save(fig, filename)

    history("07_mach_history.png", "Throat and near-exit Mach number", "Mach number (-)",
            [("throat_mach_area_mean", "Throat"), ("near_exit_mach_area_mean", "Near exit")],
            "Lines: area means; shading: throat local range. Mach 1 is a reference, not an automatic choking verdict.",
            line=1, band=("throat_mach_min", "throat_mach_max"))
    history("08_exit_pressure_ratio.png", "Near-exit pressure relative to ambient", "Area-mean static pressure / ambient (-)",
            [("near_exit_pressure_over_ambient", "Near exit / ambient")],
            "Below one indicates mean pressure below ambient; this alone does not demonstrate separation.", line=1)
    history("09_storage_mass_balance.png", "Mass flow with transient gas storage", "Mass-flow rate (kg/s)",
            [("inlet_net_mdot_kg_s", "Inlet"), ("near_lip_net_mdot_kg_s", "Near exit"),
             ("near_exit_plus_storage_kg_s", "Near exit + storage rate")],
            "Storage volume ends at the same near-lip plane as the flow cut. Endpoints use one-sided derivatives.")
    history("10_sampled_mass_balance_defect.png", "Sampled control-volume mass balance", "100 (dM/dt + outlet - inlet) / |inlet| (%)",
            [("sampled_mass_balance_defect_pct", "Sampled mass-balance defect")],
            "Includes saved-time derivative and reconstructed-flux errors; not the solver's discrete continuity residual.", line=0)

    if collector.profile:
        z = values("z_m", collector.profile)
        for filename, title, specs in [
            ("11_centerline_mach_speed.png", "Final saved centerline: Mach and speed",
             [("Mach", "Mach number (-)", 1), ("speed_m_s", "Speed (m/s)", 1)]),
            ("12_centerline_pressure_temperature.png", "Final saved centerline: pressure and temperature",
             [("p_Pa", "Static pressure (MPa)", 1e-6), ("T_K", "Static temperature (K)", 1)])]:
            fig, axes = frame(title, 2, note="Centerline cell probes; gaps mark failed probes. This is not a cross-section average.",
                              footer=f"Final saved time: {collector.last_time:g} s")
            for ax, (key, label, factor) in zip(axes, specs):
                ax.plot(z, values(key, collector.profile) * factor, color="#151515")
                ax.axvline(collector.geometry["throat_z_m"], linestyle="--", color="#888888", label="Throat")
                if key == "Mach":
                    ax.axhline(1, linestyle=":", color="#888888")
                ax.set(xlabel="Axial coordinate z (m)", ylabel=label)
                ax.legend(frameon=False, fontsize=8)
            save(fig, filename)
    else:
        skipped.append("11/12 centerline profiles: final saved probes unavailable.")

    if collector.slice is not None:
        xyz, triangles, fields = collector.slice
        # XZ plane displayed with exhaust along the horizontal +Z direction.
        polygons = xyz[triangles][:, :, [2, 0]]
        speed = np.linalg.norm(fields["U"], axis=1)
        mach = mach_number(fields["U"], fields["T"], collector.gamma, collector.mol_weight)
        maps = [
            ("13_slice_speed.png", "Speed", speed, "Speed (m/s)"),
            ("14_slice_mach.png", "Mach number", mach, "Mach number (-)"),
            ("15_slice_pressure.png", "Static pressure", fields["p"] * 1e-6, "Static pressure (MPa)"),
            ("16_slice_temperature.png", "Static temperature", fields["T"], "Static temperature (K)"),
            ("20_slice_axial_velocity.png", "Signed axial velocity", fields["U"][:, 2], "Axial velocity Uz (m/s); negative = reverse flow"),
        ]
        for filename, title, data, units in maps:
            if not np.isfinite(data).any():
                skipped.append(f"{filename}: no finite field values.")
                continue
            fig, (ax,) = frame(f"Final axial slice: {title}",
                               note="Full domain at y = 0; cell values shown without smoothing. Zero speed does not prove reverse flow.",
                               footer=f"Final saved time: {collector.last_time:g} s | Constant-property gas model")
            signed = filename == "20_slice_axial_velocity.png"
            limit = max(float(np.nanmax(np.abs(data))), 1e-12)
            colors = PolyCollection(polygons, array=np.ma.masked_invalid(data),
                                    cmap="RdGy" if signed else "copper",
                                    norm=plt.Normalize(-limit, limit) if signed else None,
                                    edgecolors="none", rasterized=True)
            ax.add_collection(colors)
            ax.autoscale_view()
            ax.set_aspect("equal", adjustable="box")
            ax.set(xlabel="Axial coordinate z (m)", ylabel="Radial-plane coordinate x (m)")
            ax.grid(False)
            fig.colorbar(colors, ax=ax, fraction=.045, pad=.025, label=units)
            save(fig, filename)
    else:
        skipped.append("13–16/20 final axial slices: final saved slice unavailable.")

    if collector.log:
        log_t = values("time_s", collector.log)
        fig, axes = frame("Courant number and numerical timestep", 2,
                          note="Numerical timesteps are separate from saved-output spacing. A stable Courant number is not validation.",
                          footer="Saved rhoCentralFoam log")
        axes[0].plot(log_t, values("max_Co", collector.log), color="#151515", label="Maximum Courant")
        axes[0].plot(log_t, values("mean_Co", collector.log), color="#777777", label="Mean Courant")
        axes[0].axhline(collector.max_co, linestyle=":", color="#777777", label=f"Configured maxCo: {collector.max_co:g}")
        axes[0].set(ylabel="Courant number (-)")
        axes[0].legend(frameon=False, fontsize=9)
        axes[1].semilogy(log_t, values("deltaT_s", collector.log), color="#151515")
        axes[1].set(xlabel="Simulation time (s)", ylabel="Numerical timestep (s)")
        save(fig, "17_courant_timestep.png")
        residuals = [(name, values(f"{name}_initial_residual", collector.log)) for name in ("Ux", "Uy", "Uz", "e")]
        if any(np.any(np.isfinite(data) & (data > 0)) for _, data in residuals):
            fig, (ax,) = frame("Iterative correction residuals", note="Initial algebraic residuals for U/e only. Diagonal rho/rhoU/rhoE zeros are deliberately excluded.",
                               footer="Saved rhoCentralFoam log | Residuals do not establish physical accuracy")
            for (name, data), style, shade in zip(residuals, ("-", "--", ":", "-."), ("#151515", "#555555", "#888888", "#aaaaaa")):
                ax.semilogy(log_t, np.where(data > 0, data, np.nan), linestyle=style, color=shade, label=name)
            ax.set(xlabel="Simulation time (s)", ylabel="Initial normalized algebraic residual (-)")
            ax.legend(frameon=False)
            save(fig, "18_iterative_residuals.png")
        else:
            skipped.append("18_iterative_residuals.png: no positive iterative U/e residuals in the log.")
    else:
        skipped.append("17/18 log diagnostics: solver log unavailable.")

    if any(np.isfinite(values(f"{key}_min")).any() for key in ("p", "T", "rho")):
        fig, axes = frame("Full-domain field extrema", 3,
                          note="Saved-time extrema can miss between-output events. Nonpositive/nonfinite cells are listed in the CSV and summary.")
        for ax, (key, label, scale) in zip(axes, (("p", "Pressure (MPa)", 1e-6), ("T", "Temperature (K)", 1), ("rho", "Density (kg/m³)", 1))):
            ax.plot(times, values(f"{key}_min") * scale, "k-o", markersize=3, label="Minimum")
            ax.plot(times, values(f"{key}_max") * scale, "--s", color="#777777", markersize=3, label="Maximum")
            ax.set(xlabel="Saved simulation time (s)", ylabel=label)
            ax.legend(frameon=False, fontsize=8)
        save(fig, "19_field_extrema.png")
    else:
        skipped.append("19_field_extrema.png: full-domain fields unavailable.")
    invalid = [(row["time_s"], key, row.get(f"{key}_invalid_cells", 0))
               for row in rows for key in ("rho", "p", "T") if row.get(f"{key}_invalid_cells", 0)]
    skipped.extend(f"WARNING t={t:g}: {count} cells have nonpositive/nonfinite {key}." for t, key, count in invalid)
    notes = [
        "Mach = |U| / sqrt(gamma * (8314.46261815324 / molWeight) * T).",
        f"gamma={collector.gamma:.12g}; molWeight={collector.mol_weight:.12g} kg/kmol.",
        "Throat Mach min/max, supersonic area fraction, and section averages are in flow_diagnostics.csv.",
        "No choking, separation, convergence, or performance pass/fail threshold is assumed.",
        "Mass storage uses the nozzle passage clipped at the near-lip flux plane; rho is piecewise constant in each cell.",
        "The sampled balance uses finite differences between saved times, not an exact discrete solver residual.",
        "Final slice maps use the full internal domain; centerline profiles are restricted to the nozzle passage.",
        "No wall heating prediction, mesh-convergence claim, or time-averaged performance claim is made.",
    ]
    return written, skipped, notes
