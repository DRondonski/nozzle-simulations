"""NOZZLES | Extract gross axial nozzle performance from a solved serial case."""
import argparse
import csv
import math
from pathlib import Path
import re
import sys

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonDataModel import vtkPlane
from vtkmodules.vtkFiltersCore import vtkCutter
from vtkmodules.vtkIOGeometry import vtkOpenFOAMReader

G0 = 9.80665


def read_scalar(path, key):
    match = re.search(rf"^\s*{re.escape(key)}\s+([^;]+);", path.read_text(), re.M)
    if not match:
        raise ValueError(f"Cannot find {key} in {path}")
    return float(match[1])


def find_mesh(block, name):
    for index in range(block.GetNumberOfBlocks()):
        child = block.GetBlock(index)
        if block.GetMetaData(index).Get(block.NAME()) == name:
            return child
        if child and child.IsA("vtkMultiBlockDataSet"):
            found = find_mesh(child, name)
            if found is not None:
                return found
    return None


def inlet_history(run):
    dat_files = sorted((run / "postProcessing/inletMassFlux").glob("*/surfaceFieldValue.dat"))
    samples = {}
    for path in dat_files:
        for line in path.read_text().splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                time, outward_flux = map(float, line.split())
                samples[time] = -outward_flux
    return samples


def integrate_section(volume, z, ambient):
    plane = vtkPlane()
    plane.SetOrigin(0, 0, z)
    plane.SetNormal(0, 0, 1)
    cutter = vtkCutter()
    cutter.SetInputData(volume)
    cutter.SetCutFunction(plane)
    cutter.GenerateTrianglesOn()
    cutter.Update()
    section = cutter.GetOutput()
    if section.GetNumberOfPolys() == 0 or section.GetNumberOfCells() != section.GetNumberOfPolys():
        raise ValueError(f"Invalid nozzle section at z={z} m")
    cells = section.GetPolys()
    if not np.all(np.diff(vtk_to_numpy(cells.GetOffsetsArray())) == 3):
        raise ValueError("Nozzle section did not triangulate")
    triangles = vtk_to_numpy(cells.GetConnectivityArray()).reshape((-1, 3))
    xyz = vtk_to_numpy(section.GetPoints().GetData())[triangles].astype(float)
    da = np.abs(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])[:, 2]) * 0.5
    cell_data = section.GetCellData()
    fields = {}
    for name in ("rho", "p", "U"):
        array = cell_data.GetArray(name)
        if array is None:
            raise ValueError(f"Missing solved field {name}")
        fields[name] = vtk_to_numpy(array).astype(float)
        if not np.isfinite(fields[name]).all():
            raise ValueError(f"Nonfinite values in {name}")
    rho, p, uz = fields["rho"], fields["p"], fields["U"][:, 2]
    if np.any(rho <= 0) or np.any(p <= 0):
        raise ValueError("Nonpositive density or absolute pressure on the section")
    mdot = float(np.sum(rho * uz * da))
    momentum = float(np.sum(rho * uz**2 * da))
    pressure = float(np.sum((p - ambient) * da))
    return {
        "section_area_m2": float(da.sum()), "near_lip_net_mdot_kg_s": mdot,
        "backflow_area_fraction": float(da[uz < 0].sum() / da.sum()),
        "axial_momentum_N": momentum, "ambient_referenced_pressure_N": pressure,
        "gross_axial_thrust_N": momentum + pressure,
    }


def report(run, diagnostics=None):
    case_name, _, point = (run / ".nozzles-work").read_text().strip().partition(":")
    if not case_name or not point:
        raise ValueError("Pass a case's work/<operating-point> folder")
    system = run / "system"
    settings = system / "operatingPoint"
    ambient = read_scalar(settings, "pAmbient")
    dict_text = (system / "controlDict").read_text()
    near_lip = re.search(r"\bnearLip\s*\{[^}]*?\bpoint\s*\(\s*0\s+0\s+([^\s)]+)\s*\)", dict_text, re.S)
    if not near_lip:
        raise ValueError("Cannot find the nearLip section in controlDict")
    z = float(near_lip[1])
    inlet = inlet_history(run)

    reader = vtkOpenFOAMReader()
    reader.SetFileName(str(run / f"{case_name}.foam"))
    zoned = (run / "constant/polyMesh/cellZones").is_file()
    if zoned:
        reader.ReadZonesOn()
        reader.CopyDataToCellZonesOn()
    reader.UpdateInformation()
    reader.DisableAllCellArrays()
    extra_fields = diagnostics.required_fields if diagnostics is not None else ()
    for field in dict.fromkeys(("rho", "p", "U", *extra_fields)):
        reader.SetCellArrayStatus(field, 1)
    reader.DisableAllPatchArrays()
    reader.SetPatchArrayStatus("internalMesh", 1)
    times = reader.GetTimeValues()
    rows = []
    saved_times = sorted(float(time) for time in (vtk_to_numpy(times) if times is not None else []) if time > 0)
    for index, time in enumerate(saved_times):
        reader.UpdateTimeStep(float(time))
        mesh_name = "nozzlePassage" if zoned else "internalMesh"
        mesh = find_mesh(reader.GetOutput(), mesh_name)
        if mesh is None:
            raise ValueError(f"Cannot load {mesh_name} at t={time:g} s")
        result = integrate_section(mesh, z, ambient)
        if diagnostics is not None:
            internal = find_mesh(reader.GetOutput(), "internalMesh")
            if internal is None:
                raise ValueError(f"Cannot load internalMesh at t={time:g} s")
            diagnostics.observe(float(time), mesh, internal, last=index == len(saved_times) - 1)
        mdot_in = next((value for stamp, value in inlet.items()
                        if math.isclose(time, stamp, rel_tol=1e-7, abs_tol=1e-10)), None)
        if mdot_in is None or mdot_in <= 0:
            imbalance = isp = None
        else:
            imbalance = (result["near_lip_net_mdot_kg_s"] - mdot_in) / mdot_in
            isp = result["gross_axial_thrust_N"] / (mdot_in * G0)
        rows.append({"time_s": float(time), "point": point, "ambient_Pa": ambient, "section_z_m": z,
                     **result, "inlet_net_mdot_kg_s": mdot_in, "relative_mass_imbalance": imbalance,
                     "gross_Isp_using_inlet_mdot_s": isp})
    if not rows:
        raise ValueError("No solved time directories were found. Run the case yourself before reporting thrust.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Case work/<operating-point> folder")
    args = parser.parse_args()
    try:
        rows = report(args.run.resolve())
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
