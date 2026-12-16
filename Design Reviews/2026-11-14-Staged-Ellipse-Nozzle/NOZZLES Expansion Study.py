"""NOZZLES | Quasi-1D comparison of an equal-width circular exit and a taller elliptical exit."""
from math import pi, sqrt

THROAT_RADIUS_MM = 12.14675266
WIDTH_MM, HEIGHT_MM = 90., 160.
GAMMA = 1.22
PC_PA = 26.6938e6
POINTS = ((1., 101325., .45), (.70, 101325., .15), (.90, 26000., .25), (1., 1000., .15))


def area_ratio(mach, g):
    return (2/(g+1)*(1+(g-1)*mach**2/2))**((g+1)/(2*(g-1)))/mach


def thrust_coefficient(expansion, ambient_to_chamber, g):
    lo, hi = 1., 15.
    for _ in range(55):
        mach = (lo+hi)/2
        if area_ratio(mach, g) < expansion:
            lo = mach
        else:
            hi = mach
    mach = (lo+hi)/2
    pe = (1+(g-1)*mach*mach/2)**(-g/(g-1))
    momentum = sqrt(2*g*g/(g-1)*(2/(g+1))**((g+1)/(g-1))*(1-pe**((g-1)/g)))
    return momentum + expansion*(pe-ambient_to_chamber), pe


def comparison(gamma=GAMMA):
    throat = pi*THROAT_RADIUS_MM**2
    circle = pi*WIDTH_MM**2/(4*throat)
    ellipse = pi*WIDTH_MM*HEIGHT_MM/(4*throat)
    rows = []
    for throttle, ambient, weight in POINTS:
        pa_pc = ambient/(throttle*PC_PA)
        left, left_pressure = thrust_coefficient(circle, pa_pc, gamma)
        right, right_pressure = thrust_coefficient(ellipse, pa_pc, gamma)
        rows.append((throttle, ambient, weight, left, right, left_pressure/pa_pc, right_pressure/pa_pc))
    base = sum(row[2]*row[3] for row in rows)
    trial = sum(row[2]*row[4] for row in rows)
    return circle, ellipse, rows, base, trial


if __name__ == "__main__":
    round_ratio, ellipse_ratio, rows, base, trial = comparison()
    print(f"Ae/At: circle {round_ratio:.5f}; ellipse {ellipse_ratio:.5f}")
    for row in rows:
        print(" ".join(f"{value:.6g}" for value in row))
    print(f"Weighted ideal Cf: {base:.6f} -> {trial:.6f}; difference {(trial/base-1)*100:+.3f}%")
    print(f"Loss that erases this ideal gain: {100*(1-base/trial):.3f}% of candidate Cf")
    for gamma in (1.17, 1.22, 1.27):
        _, _, rows, base, trial = comparison(gamma)
        print(f"gamma {gamma:.2f}: gain {(trial/base-1)*100:+.3f}%; min ellipse Pe/Pa {min(row[-1] for row in rows):.3f}")
