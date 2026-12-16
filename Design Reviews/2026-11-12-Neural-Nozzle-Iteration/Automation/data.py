"""NOZZLES | Dataset generation, evidence ingestion and group partitioning."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite, pi
import csv

import numpy as np

from network import sample
from study import coefficient, evaluate

FIELDS = ("campaign", "geometry_id", "source", "throat_mm", "expansion_ratio",
          "length_fraction", "exit_angle_deg", "pc_pa", "ambient_pa", "gamma",
          "thrust_n", "mass_flow_kg_s", "thrust_sigma_n")


@dataclass(frozen=True)
class Observation:
    campaign: str
    geometry: str
    design: tuple
    condition: tuple
    cf: float
    isp: float
    sigma_cf: float


def point_features(design, pc, ambient, gamma, phase):
    return (*design, pc / phase.nominal_pc, ambient / pc, gamma)


def read_evidence(path, phase, source):
    observations, signatures = [], {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError("CSV must contain the columns in the NOZZLES evidence template")
        for line, row in enumerate(reader, 2):
            try:
                if row["source"] != source or not row["campaign"] or not row["geometry_id"]:
                    raise ValueError("source must match the selected fidelity and campaign/geometry ID is required")
                throat, area, length, angle, pc, ambient, gamma, thrust, flow, error = (
                    float(row[field]) for field in FIELDS[3:])
                if not all(map(isfinite, (throat, area, length, angle, pc, ambient, gamma, thrust, flow, error))):
                    raise ValueError("all numeric inputs must be finite")
                design = (area, length, angle)
                if (abs(throat - 2*phase.radius_mm) > .05 or pc <= 0 or ambient < 0 or
                        not 1 < gamma < 2 or min(thrust, flow, error) <= 0 or
                        not all(lo <= value <= hi for value, (lo, hi) in zip(design, phase.bounds))):
                    raise ValueError("geometry or operating values are outside this study's input basis")
                geom = row["geometry_id"].strip()
                if not geom or not row["campaign"].strip():
                    raise ValueError("blank identifier")
                key = tuple(round(v, 7) for v in design)
                if signatures.setdefault(geom, key) != key:
                    raise ValueError("geometry ID is associated with multiple shapes")
                scale = pc * pi * (throat/2000)**2
                observations.append(Observation(row["campaign"].strip(), geom, design,
                                                (pc, ambient, gamma), thrust/scale,
                                                thrust/(9.80665*flow), error/scale))
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path.name}, line {line}: {error}") from error
    if not observations:
        raise ValueError("Provide evaluated rows in the NOZZLES evidence CSV")
    return observations


def evidence_split(rows, campaign, seed):
    # Equivalent contours stay together even if the file used different geometry IDs.
    groups = np.array([":".join(f"{v:.7f}" for v in row.design) for row in rows])
    test = np.unique(groups[np.array([row.campaign == campaign for row in rows])])
    available = np.setdiff1d(np.unique(groups), test)
    if len(test) < 2 or len(available) < 6:
        raise ValueError("Provide at least two geometries in the holdout campaign and six distinct others")
    rng = np.random.default_rng(seed)
    rng.shuffle(available)
    cut = max(2, len(available)//5)
    return groups, (available[cut:], available[:cut], test)


def analytical(phase, out, seed, count=768):
    rng = np.random.default_rng(seed)
    designs = sample(rng, phase.bounds, count)
    x, y, groups = [], [], []
    for i, design in enumerate(designs):
        metrics = evaluate(phase, design)
        x.append(design)
        y.append([metrics["mean_cf"], metrics["min_cf"]])
        groups.append(i)
    order = rng.permutation(count)
    splits = (order[:int(.70*count)], order[int(.70*count):int(.85*count)], order[int(.85*count):])
    path = out / "analytical_dataset.npz"
    np.savez_compressed(path, designs=np.asarray(x), labels=np.asarray(y), groups=np.asarray(groups),
                        train=splits[0], validation=splits[1], test=splits[2])
    return np.asarray(x), np.asarray(y), np.asarray(groups), splits, digest(path)


def digest(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def observations_to_arrays(rows, phase):
    x = np.array([point_features(row.design, *row.condition, phase) for row in rows])
    baseline = np.array([coefficient(row.design, *row.condition) for row in rows])
    cf = np.array([row.cf for row in rows])
    sigma = np.array([[row.sigma_cf] for row in rows])
    return x, (cf-baseline).reshape(-1, 1), sigma
