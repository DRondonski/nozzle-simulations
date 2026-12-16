"""NOZZLES | Ideal one-dimensional expansion comparison for Earth departure."""
from math import sqrt

GAMMA = 1.22
PC_NOMINAL_PA = 26.6938e6
REFERENCE_EXPANSION = 13.72454013
DUTY_POINTS = (
    (1., 101325, .45),
    (.7, 101325, .15),
    (.9, 26000, .25),
    (1., 1000, .15),
)


def area_ratio(mach):
    g = GAMMA
    return (2/(g+1)*(1+(g-1)/2*mach**2))**((g+1)/(2*(g-1)))/mach


def cf_for_area(area, pressure_ratio):
    g = GAMMA
    lo, hi = 1., 12.
    for _ in range(50):
        m = (lo + hi)/2
        if area_ratio(m) < area:
            lo = m
        else:
            hi = m
    m = (lo + hi)/2
    pe_pc = (1+(g-1)/2*m*m)**(-g/(g-1))
    momentum = sqrt(2*g*g/(g-1)*(2/(g+1))**((g+1)/(g-1))*(1-pe_pc**((g-1)/g)))
    return momentum + area*(pe_pc-pressure_ratio)


def main():
    nominal = matched = capped = 0.
    print("Throttle | Ambient kPa | Weight | Matched A/A* | Fixed Cf | Matched Cf | Cap-38 Cf")
    for throttle, ambient, weight in DUTY_POINTS:
        pc = PC_NOMINAL_PA * throttle
        pa_pc = ambient / pc
        m = sqrt(2/(GAMMA-1)*((pc/ambient)**((GAMMA-1)/GAMMA)-1))
        area = area_ratio(m)
        fixed = cf_for_area(REFERENCE_EXPANSION, pa_pc)
        ideal = cf_for_area(area, pa_pc)
        limited = cf_for_area(min(area, 38), pa_pc)
        nominal += fixed*weight
        matched += ideal*weight
        capped += limited*weight
        print(f"{throttle:8.2f} | {ambient/1000:11.3f} | {weight:6.2f} | {area:12.2f} | "
              f"{fixed:8.5f} | {ideal:10.5f} | {limited:9.5f}")
    print(f"Weighted Cf: fixed {nominal:.5f}, perfectly expanded {matched:.5f}, cap-38 {capped:.5f}")
    print(f"Relative ideal expansion differences: uncapped {(matched/nominal-1)*100:.2f}%, "
          f"cap-38 {(capped/nominal-1)*100:.2f}%")
    print("This calculation does not resolve plug flow, wake losses, or pocket effects.")


if __name__ == "__main__":
    main()
