"""
gwbpy.workers.dynamics_worker

Runs inside the pyseobnr environment. Generates the SEOBNRv5HM effective-
one-body DYNAMICS (separation and orbital phase vs time) and the (2,2) mode
of the STRAIN, and saves both as an .npz file.

The raw integrator output is unevenly spaced, so the orbit is resampled to
one point per 0.1 rad of orbital phase. Otherwise Blender draws each orbit
as a coarse polygon.

The strain is saved as an amplitude (normalized to its peak) and an
orbital-equivalent phase (half the (2,2) phase, offset by a constant so it
matches the orbital phase early in the inspiral), against time on the same
clock as the orbit. The two clocks are aligned by a fit (see _fit_clock) and
the result is printed. Samples are spaced uniformly in GW phase, and the
strain is cut where it has decayed below STRAIN_CUTOFF of its peak.

Note: r is the EOB radial coordinate, not a literal horizon position.
"""

import argparse

import numpy as np
from scipy.interpolate import CubicSpline
from pyseobnr.generate_waveform import generate_modes_opt

G = 6.67430e-11
C = 2.99792458e8
M_SUN = 1.98892e30

PHASE_STEP = 0.1           # radians of orbital phase between saved orbit samples
STRAIN_PHASE_STEP = 0.25   # radians of GW phase between saved strain samples
STRAIN_CUTOFF = 1e-3       # strain is cut below this fraction of its peak


def _fit_clock(t_dyn, phi_dyn, t_h, psi_h, d0):
    """
    Find d such that strain time = dynamics time + d, and the constant c such
    that orbital phase ~ psi/2 + ... Method: for a candidate d, the difference
    phi_dyn(t) - psi_h(t + d)/2 should be nearly constant; a wrong d adds a
    term proportional to the orbital frequency, which grows during the
    inspiral, so the variance of the difference is smallest at the right d.
    The window avoids the first 5% and the last 20 M of the dynamics.
    Returns (d, c, spread_early, deviation_late), phases in radians.
    """
    span = t_dyn[-1] - t_dyn[0]
    sel = np.where((t_dyn >= t_dyn[0] + 0.05 * span) & (t_dyn <= t_dyn[-1] - 20.0))[0]
    if len(sel) < 20:
        sel = np.arange(len(t_dyn))
    idx = sel[np.linspace(0, len(sel) - 1, min(600, len(sel))).astype(int)]
    tk, pk = t_dyn[idx], phi_dyn[idx]
    best_d, best_s = d0, np.inf
    for d in d0 + np.arange(-30.0, 30.0001, 0.05):
        s = float(np.var(pk - 0.5 * np.interp(tk + d, t_h, psi_h)))
        if s < best_s:
            best_d, best_s = float(d), s
    diff = pk - 0.5 * np.interp(tk + best_d, t_h, psi_h)
    n5 = max(len(diff) // 5, 1)
    c = float(np.median(diff[:n5]))
    early = float(np.std(diff[:n5]))
    late = float(np.max(np.abs(diff[-n5:] - c)))
    return best_d, c, early, late


def _strain_track(t_h, h22, t_dyn, phi_dyn):
    """Amplitude and phase samples of the (2,2) strain on the dynamics clock."""
    t_h = np.asarray(t_h, dtype=float)
    amp = np.abs(h22)
    raw = np.unwrap(np.angle(h22))
    n = min(2000, len(raw) - 1)
    sign = -1.0 if raw[n] < raw[0] else 1.0     # -1: h22 ~ exp(-2 i phi), as usual
    psi = sign * raw                            # increasing GW phase
    ipk = int(np.argmax(amp))
    i_end = ipk + int(np.where(amp[ipk:] >= STRAIN_CUTOFF * amp[ipk])[0][-1])

    d0 = float(t_h[0] - t_dyn[0])
    d, c, early, late = _fit_clock(t_dyn, phi_dyn, t_h, psi, d0)

    psi_run = np.maximum.accumulate(psi[:i_end + 1])
    n_bad = int(np.sum(psi[:i_end + 1] < psi_run - 1e-6))
    grid = np.append(np.arange(psi_run[0], psi_run[-1], STRAIN_PHASE_STEP), psi_run[-1])
    t_k = np.maximum.accumulate(np.interp(grid, psi_run, t_h[:i_end + 1]))
    keep = np.concatenate(([True], np.diff(t_k) > 0))
    t_k, grid = t_k[keep], grid[keep]
    peak = float(amp[ipk])
    track = {
        "t": t_k - d,                       # dynamics clock, in M
        "amp": np.interp(t_k, t_h, amp) / peak,
        "phase": 0.5 * grid + c,            # orbital-equivalent phase
        "peak_time": float(t_h[ipk] - d),
        "peak_amp": peak,
    }
    diag = {"sign": sign, "d": d, "d0": d0, "early": early, "late": late,
            "n_bad": n_bad, "tail": float(t_h[i_end] - t_h[ipk]),
            "peak_minus_end": float(t_h[ipk] - d - t_dyn[-1])}
    return track, diag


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
    t_h, hlm, model = generate_modes_opt(q, chi1, chi2, omega0, debug=True)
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

    # The (2,2) strain, aligned with this orbit.
    track, diag = _strain_track(t_h, np.asarray(hlm["2,2"]), t, phi)
    print(f"[worker] strain (2,2): {len(track['t'])} samples (one per {STRAIN_PHASE_STEP} rad "
          f"of GW phase), cut {diag['tail']:.0f} M after the peak.")
    print(f"[worker] strain phase {'decreases' if diag['sign'] < 0 else 'increases'} as the "
          f"orbit advances ({'h22 ~ exp(-2i phi), the usual convention' if diag['sign'] < 0 else 'OPPOSITE to the usual convention'}).")
    print(f"[worker] clock: strain time = dynamics time + {diag['d']:.3f} M "
          f"(start-matched guess {diag['d0']:.3f}; difference {diag['d'] - diag['d0']:+.3f} M).")
    print(f"[worker] phase check, orbital phase minus half the strain phase: spread "
          f"{diag['early']:.3f} rad early, up to {diag['late']:.3f} rad late.")
    print(f"[worker] merger: the strain peaks {diag['peak_minus_end']:+.2f} M from the end of "
          f"the dynamics; samples where the phase is not monotonic: {diag['n_bad']}.")

    # Resample the orbit at uniform steps in orbital phase.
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
        h_times=track["t"] * t_unit,
        h_amp=track["amp"],
        h_phase=track["phase"],
        h_peak_time=track["peak_time"] * t_unit,
        h_amp_peak=track["peak_amp"],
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
