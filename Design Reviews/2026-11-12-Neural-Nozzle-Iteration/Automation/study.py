"""NOZZLES | Reproducible concept screening inputs and equations."""
from dataclasses import dataclass
from math import atan, degrees, radians, sqrt, tan
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Phase:
    title: str
    radius_mm: float
    nominal_pc: float
    operating_points: tuple
    bounds: tuple
    baseline: tuple
    max_wall_angle: float
    min_pressure_ratio: float
    weights: tuple


PHASES = {
    "Earth Departure": Phase(
        "Earth Departure", 121.4675266, 26.6938e6,
        ((1, 101325, .45), (.70, 101325, .15), (.90, 26000, .25), (1, 1000, .15)),
        ((8, 38), (.59, .93), (5, 17)), (14, .82, 11), 47, .55, (.62, .18, .20),
    ),
    "Ganymede Arrival": Phase(
        "Ganymede Arrival", 85, 9.0e6,
        ((1, 0, .40), (.55, 0, .35), (.30, 0, .25)),
        ((14, 65), (.56, .93), (5, 17)), (30, .80, 10), 47, 0, (.53, .24, .23),
    ),
    "Ganymede Departure": Phase(
        "Ganymede Departure", 90, 9.0e6,
        ((1, 0, .78), (.65, 0, .22)),
        ((24, 100), (.63, 1), (5, 17)), (45, .84, 10), 47, 0, (.78, .13, .09),
    ),
    "Earth Landing": Phase(
        "Earth Landing", 100, 7.5e6,
        ((1, 25000, .25), (.60, 70000, .25), (.35, 101325, .50)),
        ((3, 16), (.55, .86), (6, 20)), (6, .73, 11), 46, .55, (.46, .27, .27),
    ),
}


def dimensions(design, radius):
    area, length_fraction, exit_angle = design
    exit_radius = radius * sqrt(area)
    length = length_fraction * (exit_radius - radius) / tan(radians(15))
    return exit_radius, length, tan(radians(exit_angle))


def controls(design, radius):
    exit_radius, length, slope = dimensions(design, radius)
    return ((0, radius), (.14 * length, radius),
            (.68 * length, exit_radius - .32 * length * slope),
            (length, exit_radius))


def area_mach(mach, gamma):
    term = (2 / (gamma + 1)) * (1 + (gamma - 1) / 2 * mach**2)
    return term ** ((gamma + 1) / (2 * (gamma - 1))) / mach


def expansion(area, gamma):
    lo, hi = 1., 12.
    for _ in range(45):
        mid = (lo + hi) / 2
        if area_mach(mid, gamma) < area:
            lo = mid
        else:
            hi = mid
    mach = (lo + hi) / 2
    pe_pc = (1 + (gamma - 1) / 2 * mach**2) ** (-gamma / (gamma - 1))
    momentum = sqrt((2 * gamma**2 / (gamma - 1)) *
                    (2 / (gamma + 1)) ** ((gamma + 1) / (gamma - 1)) *
                    (1 - pe_pc ** ((gamma - 1) / gamma)))
    return momentum, pe_pc


def coefficient(design, pc, ambient, gamma=1.22):
    area = design[0]
    momentum, pe_pc = expansion(area, gamma)
    return momentum + area * (pe_pc - ambient / pc)


def evaluate(phase, design, gamma=1.22):
    area = design[0]
    momentum, pe_pc = expansion(area, gamma)
    cf = [momentum + area * (pe_pc - ambient / (phase.nominal_pc * throttle))
          for throttle, ambient, _ in phase.operating_points]
    mean_cf = sum(value * point[2] for value, point in zip(cf, phase.operating_points))
    pressure_ratios = [pe_pc * phase.nominal_pc * throttle / ambient
                       for throttle, ambient, _ in phase.operating_points if ambient]
    pressure_ratio = min(pressure_ratios) if pressure_ratios else None

    points = controls(design, 1)
    delta = [(points[i+1][0]-p[0], points[i+1][1]-p[1]) for i, p in enumerate(points[:-1])]
    slopes = []
    surface = 0.
    last_x, last_r = points[0]
    for i in range(1, 41):
        t = i / 40
        weights = ((1-t)**2, 2*t*(1-t), t*t)
        slopes.append(sum(w*y for w, (_, y) in zip(weights, delta)) /
                      sum(w*x for w, (x, _) in zip(weights, delta)))
        x, r = (sum(weight * p[j] for weight, p in zip(
            ((1-t)**3, 3*t*(1-t)**2, 3*t*t*(1-t), t**3), points)) for j in (0, 1))
        surface += (last_r + r) * sqrt((x-last_x)**2+(r-last_r)**2) / 2
        last_x, last_r = x, r
    angle = degrees(atan(max(slopes)))
    # The external film area is a geometric proxy, with no wall-density assumption.
    compactness = .65 * sqrt(area) / sqrt(phase.bounds[0][1]) + .35 * sqrt(surface) / 15
    wt, ww, wc = phase.weights
    score = wt * mean_cf + ww * min(cf) - wc * compactness
    return {
        "score": score, "mean_cf": mean_cf, "min_cf": min(cf),
        "compactness": compactness, "max_wall_angle_deg": angle,
        "min_exit_to_ambient": pressure_ratio,
        "feasible": (all(y >= 0 for _, y in delta) and angle <= phase.max_wall_angle and
                     (pressure_ratio is None or pressure_ratio >= phase.min_pressure_ratio)),
    }


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf8")
