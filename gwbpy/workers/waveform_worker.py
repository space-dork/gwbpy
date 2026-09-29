"""
gwbpy.workers.waveform_worker

Standalone script -- runs ONLY inside gwbpyvenv (has lalsuite/pycbc).
Never imported by Blender's Python directly. Called via subprocess.

Generates a real gravitational-wave strain waveform for a binary system,
then derives orbital separation and phase over time from it, suitable
for driving an animation.

Usage:
    python waveform_worker.py --m1 30 --m2 25 --out result.npz
"""

import argparse
import numpy as np
from pycbc.waveform import get_td_waveform

# Physical constants (SI units)
G = 6.67430e-11
C = 2.99792458e8
M_SUN = 1.98892e30  # kg


def compute_orbit_from_waveform(m1: float, m2: float,
                                 f_lower: float = 20.0,
                                 delta_t: float = 1.0 / 4096,
                                 approximant: str = "SEOBNRv4"):
    """
    Generate a real TD waveform and derive (times, radius_m, orbital_angle)
    from its phase evolution, using the leading-order Newtonian relation
    between orbital frequency and separation (Kepler's third law).

    This is an approximation -- exact near merger requires full
    relativistic dynamics -- but it's a real physics-derived curve,
    not an arbitrary shape, and is standard practice for this kind
    of visualization.
    """
    hp, hc = get_td_waveform(
        approximant=approximant,
        mass1=m1,
        mass2=m2,
        delta_t=delta_t,
        f_lower=f_lower,
    )

    times = hp.sample_times.numpy()
    h_complex = hp.numpy() + 1j * hc.numpy()

    amplitude = np.abs(h_complex)
    phase = np.unwrap(np.angle(h_complex))

    # GW phase evolves at ~2x the orbital phase for the dominant mode.
    orbital_angle = phase / 2.0

    # Instantaneous GW frequency -> orbital frequency
    f_gw = np.abs(np.gradient(phase, times)) / (2 * np.pi)
    f_orb = f_gw / 2.0
    # Waveform starts at f_lower (GW frequency), so orbital frequency
    # should never legitimately read below f_lower/2. Clipping here
    # eliminates a numerical edge artifact in np.gradient at the very
    # first sample, where phase isn't yet well-defined and frequency
    # briefly reads as near-zero (causing a spurious huge radius).
    f_orb = np.clip(f_orb, f_lower / 2.0, None)

    total_mass_kg = (m1 + m2) * M_SUN
    omega_orb = 2 * np.pi * f_orb
    radius_m = (G * total_mass_kg / omega_orb ** 2) ** (1.0 / 3.0)

    merger_idx = int(np.argmax(amplitude))
    merger_time = times[merger_idx]

    return times, radius_m, orbital_angle, merger_time, merger_idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m1", type=float, required=True)
    parser.add_argument("--m2", type=float, required=True)
    parser.add_argument("--f-lower", type=float, default=20.0)
    parser.add_argument("--approximant", type=str, default="SEOBNRv4")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    print(f"[worker] Generating waveform: m1={args.m1}, m2={args.m2}, "
          f"approximant={args.approximant}")

    times, radius_m, orbital_angle, merger_time, merger_idx = compute_orbit_from_waveform(
        m1=args.m1, m2=args.m2, f_lower=args.f_lower,
        approximant=args.approximant,
    )

    np.savez(
        args.out,
        times=times,
        radius_m=radius_m,
        orbital_angle=orbital_angle,
        merger_time=merger_time,
	merger_idx=merger_idx,
	m1=args.m1,
        m2=args.m2,
    )

    print(f"[worker] Done. {len(times)} samples, merger at t={merger_time:.4f}s")
    print(f"[worker] Saved to {args.out}")


if __name__ == "__main__":
    main()
