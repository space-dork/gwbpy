"""
gwbpy.workers.dynamics_worker

Runs inside the pyseobnr environment. Generates the SEOBNRv5HM effective-
one-body DYNAMICS (separation and orbital phase vs time) and saves it as
an .npz file.

The raw integrator output is unevenly spaced, so it is resampled to one
point per 0.1 rad of orbital phase. Otherwise Blender draws each orbit as
a coarse polygon.

Note: r is the EOB radial coordinate, not a literal horizon position.
"""

import argparse
import numpy as np
from scipy.interpolate import CubicSpline
from pyseobnr.generate_waveform import generate_modes_opt

G = 6.67430e-11
C = 2.99792458e8
M_SUN = 1.98892e30

PHASE_STEP = 0.1  # radians of orbital phase between output samples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--m1", type=float, required=True)
    p.add_argument("--m2", type=float, required=True)
    p.add_argument("--chi1", type=float, default=0.0)
    p.add_argument("--chi2", type=float, default=0.0)
    p.add_argument("--f-lower", type=float, default=20.0)
    p.add_argument("--out", type=str, required=True)
    a = p.parse_args()

    # pyseobnr wants q >= 1 with the heavier body first.
    m1, m2, chi1, chi2 = a.m1, a.m2, a.chi1, a.chi2
    if m2 > m1:
        m1, m2, chi1, chi2 = m2, m1, chi2, chi1
    q = m1 / m2
    total = m1 + m2

    t_unit = G * total * M_SUN / C ** 3   # seconds per unit of M
    r_unit = G * total * M_SUN / C ** 2   # meters per unit of M

    # f_lower is the requested starting GW frequency; omega0 is the
    # orbital frequency in geometric units (GW freq = 2 x orbital freq).
    omega0 = np.pi * a.f_lower * t_unit

    print(f"[worker] q={q:.3f}, M={total} Msun, omega0={omega0:.5f}")
    _, _, model = generate_modes_opt(q, chi1, chi2, omega0, debug=True)
    t, r, phi, pr, pphi, H, Omega, _ = model.dynamics.T

    # Starting GW frequency actually used, from the phase's rate of
    # change over the first few samples (f_gw = 2 * f_orb).
    n0 = min(5, len(t) - 1)
    f_start_hz = float((phi[n0] - phi[0]) / (t[n0] - t[0]) / (np.pi * t_unit))
    print(f"[worker] requested start: {a.f_lower:.1f} Hz, "
          f"model started at about {f_start_hz:.1f} Hz")

    dphi_raw = np.diff(phi)
    print(f"[worker] raw samples: {len(t)}, phase step per sample: "
          f"max {dphi_raw.max():.2f} rad, median {np.median(dphi_raw):.2f} rad")

    # Keep only strictly increasing phase so it can be inverted.
    keep = np.concatenate(([True], np.diff(phi) > 0))
    t, r, phi = t[keep], r[keep], phi[keep]

    # Resample at uniform steps in orbital phase.
    phi_grid = np.arange(phi[0], phi[-1], PHASE_STEP)
    phi_grid = np.append(phi_grid, phi[-1])
    t_grid = np.interp(phi_grid, phi, t)
    r_grid = CubicSpline(t, r)(t_grid)

    times = t_grid * t_unit
    radius_m = r_grid * r_unit
    merger_idx = len(times) - 1

    np.savez(
        a.out,
        times=times,
        radius_m=radius_m,
        orbital_angle=phi_grid,
        merger_time=times[merger_idx],
        merger_idx=merger_idx,
        f_start_hz=f_start_hz,
        m1=a.m1,
        m2=a.m2,
    )

    print(f"[worker] resampled to {len(times)} samples, "
          f"{(phi[-1] - phi[0]) / (2 * np.pi):.1f} orbits")
    print(f"[worker] separation start/end: {radius_m[0]/1000:.0f} km / {radius_m[-1]/1000:.0f} km")
    print(f"[worker] horizons touch at: {2*r_unit/1000:.0f} km")
    print(f"[worker] Saved to {a.out}")


if __name__ == "__main__":
    main()
