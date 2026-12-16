"""NOZZLES | Reproduce the preliminary LOX/RP-1 NASA CEA study."""
import argparse
import json
from pathlib import Path

import cea
import numpy as np

THROAT_M2 = 0.04635219
G0 = 9.80665
OF = 2.72
NOMINAL_PA = 26_693_828.0
GEOMETRIES = {"bell": 13.72454, "ellipse": 24.39957}
POINTS = {
    "sea-level": (1.0, 101325, 288.15),
    "sea-level-70": (0.7, 101325, 288.15),
    "mid-ascent": (0.9, 26000, 225),
    "upper-ascent": (1.0, 1000, 230),
}
FEED_K = [90.17, 298.15]
SPECIES = ["O2(L)", "RP-1"]


def solve(solver, reactants, ratio, pressure_pa, ambient_pa):
    weights = np.array([ratio, 1.0]) / (1.0 + ratio)
    hc = reactants.calc_property(cea.ENTHALPY, weights, np.array(FEED_K)) / cea.R
    result = cea.RocketSolution(solver)
    solver.solve(result, weights, pressure_pa / 1e5, supar=list(GEOMETRIES.values()), hc=hc)
    if not result.converged or result.num_pts != 4 or not np.all(np.isfinite(result.Isp_vacuum)):
        raise RuntimeError(f"CEA failed for O/F {ratio} and {pressure_pa} Pa")
    stations = {}
    for index, name in enumerate(("chamber", "throat", *GEOMETRIES)):
        stations[name] = {
            "p_Pa": float(result.P[index] * 1e5),
            "T_K": float(result.T[index]),
            "molecular_weight_kg_kmol": float(result.M[index]),
            "frozen_Cp_J_kg_K": float(result.cp_fr[index] * 1000),
            "frozen_Cv_J_kg_K": float(result.cv_fr[index] * 1000),
            "equilibrium_isentropic_exponent": float(result.gamma_s[index]),
            "viscosity_Pa_s": float(result.viscosity[index] * 1e-4),
            "frozen_Pr": float(result.Pr_fr[index]),
            "Mach": float(result.Mach[index]),
        }
    cstar = float(result.c_star[1])
    mdot = pressure_pa * THROAT_M2 / cstar
    for index, (name, area_ratio) in enumerate(GEOMETRIES.items(), start=2):
        area = area_ratio * THROAT_M2
        isp_vac_m_s = float(result.Isp_vacuum[index])
        isp_ambient_m_s = isp_vac_m_s - ambient_pa * area / mdot
        stations[name].update(
            exit_area_m2=area, ideal_Isp_vac_s=isp_vac_m_s / G0,
            ideal_Isp_at_ambient_s=isp_ambient_m_s / G0,
            ideal_axial_thrust_at_ambient_N=mdot * isp_ambient_m_s,
        )
    return {"inlet_total_Pa": pressure_pa, "ambient_Pa": ambient_pa,
            "cstar_m_s": cstar, "ideal_mdot_kg_s": mdot, "stations": stations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reactants = cea.Mixture(SPECIES)
    products = cea.Mixture(SPECIES, products_from_reactants=True)
    solver = cea.RocketSolver(products, reactants=reactants, transport=True)
    points = {}
    for name, (fraction, p_ambient, t_ambient) in POINTS.items():
        data = solve(solver, reactants, OF, NOMINAL_PA * fraction, p_ambient)
        throat = data["stations"]["throat"]
        molecular_weight = throat["molecular_weight_kg_kmol"]
        cp = throat["frozen_Cp_J_kg_K"]
        r_specific = 8314.46261815324 / molecular_weight
        data["surrogate"] = {
            "T0_K": data["stations"]["chamber"]["T_K"],
            "molWeight": molecular_weight, "Cp": cp,
            "gamma": cp / (cp - r_specific), "mu": throat["viscosity_Pa_s"],
            "Pr": throat["frozen_Pr"], "R_J_kg_K": r_specific,
        }
        data["ambient_K"] = t_ambient
        points[name] = data
    sweep = {}
    for ratio in (2.2, 2.4, 2.5, 2.6, 2.65, 2.7, OF, 2.75, 2.8, 2.9, 3.0, 3.2):
        data = solve(solver, reactants, ratio, NOMINAL_PA, 101325)
        sweep[str(ratio)] = {name: data["stations"][name]["ideal_Isp_at_ambient_s"]
                             for name in GEOMETRIES}
    output = {"CEA_version": cea.lib_version(), "model": "infinite area chamber, equilibrium expansion",
              "reactants": dict(zip(SPECIES, FEED_K)), "O_F_mass": OF,
              "throat_m2": THROAT_M2, "expansion_ratios": GEOMETRIES,
              "points": points, "mixture_sweep_sea_level_Isp_s": sweep}
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
