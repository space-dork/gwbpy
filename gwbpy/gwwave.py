"""
gwbpy.gwwave

Gravitational-wave geometry shared by the pulsar timing array scene (and,
later, the spacetime fabric). Pure numpy: it can be imported and tested
outside Blender.

Conventions (the same as animate_gw_polarization):
- The source is a circular binary centered on the origin with its orbital
  axis along +z. Its orbital phase is Phi(t) = 2 pi (t - t0) / P, with P
  the orbital period in frames.
- omega_hat is the unit vector along which the wave travels, from the
  source toward the observer. The inclination iota is its angle from +z.
- Polarization basis at the observer: theta_hat (toward increasing polar
  angle) and phi_hat, so that theta x phi = omega_hat, with
      e_plus  = theta theta - phi phi
      e_cross = theta phi + phi theta
- Strain at the observer (leading-order quadrupole, amplitude A):
      h_plus  = -A (1 + cos^2 iota)/2 cos(2 (Phi - phi_N))
      h_cross = -A  cos iota          sin(2 (Phi - phi_N))
  where phi_N is the azimuth of omega_hat. The overall sign is a
  convention that has not been checked against a reference. Light travel
  time from the source to the observer is ignored (a constant phase offset).

Pulse timing (derived from the null condition in TT gauge, to first order
in h). For a pulsar in the direction p_hat from the observer, with
mu = omega_hat . p_hat and light travel time L (in frames), a pulse that
arrives at frame t_a is delayed by

    delay(t_a) = [G(t_a) - G(t_a - tau)] / (2 (1 + mu)),   tau = L (1 + mu)

where G is the time integral of (p p : h). The first term is the wave at
the observer (the "Earth term"), the second the wave at the pulsar when
the pulse left (the "pulsar term"). A positive delay means the path was
stretched. Time is in frames throughout.
"""

import numpy as np


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("Zero-length direction vector.")
    return v / n


def wave_basis(omega_hat):
    """Return (omega_hat, theta_hat, phi_hat, cos_iota, phi_N)."""
    w = _unit(omega_hat)
    cos_i = float(np.clip(w[2], -1.0, 1.0))
    sin_i = float(np.sqrt(max(0.0, 1.0 - cos_i ** 2)))
    phi_n = float(np.arctan2(w[1], w[0])) if sin_i > 1e-12 else 0.0
    theta = np.array([cos_i * np.cos(phi_n), cos_i * np.sin(phi_n), -sin_i])
    phi_hat = np.array([-np.sin(phi_n), np.cos(phi_n), 0.0])
    return w, theta, phi_hat, cos_i, phi_n


def inclination_deg(omega_hat):
    """Angle between the orbital axis (+z) and the direction of travel."""
    return float(np.degrees(np.arccos(np.clip(_unit(omega_hat)[2], -1.0, 1.0))))


def strain(t, omega_hat, period_orb_frames, amplitude=1.0, t0=1.0):
    """h_plus and h_cross at the observer, at frame(s) t."""
    _, _, _, cos_i, phi_n = wave_basis(omega_hat)
    psi = 4.0 * np.pi * (np.asarray(t, dtype=float) - t0) / period_orb_frames - 2.0 * phi_n
    h_plus = -amplitude * (1.0 + cos_i ** 2) / 2.0 * np.cos(psi)
    h_cross = -amplitude * cos_i * np.sin(psi)
    return h_plus, h_cross


def antenna_factors(p_hats, omega_hat):
    """
    For each pulsar direction: (F_plus, F_cross, mu), where p p : e_plus =
    F_plus and p p : e_cross = F_cross (no 1/(2(1+mu)) factor).
    """
    w, theta, phi_hat, _, _ = wave_basis(omega_hat)
    p = np.atleast_2d(np.asarray(p_hats, dtype=float))
    p = p / np.linalg.norm(p, axis=1, keepdims=True)
    a = p @ theta
    b = p @ phi_hat
    return a * a - b * b, 2.0 * a * b, p @ w


def timing_delay(t, p_hats, travel_frames, omega_hat, period_orb_frames,
                 amplitude=1.0, t0=1.0):
    """
    Arrival-time delay in frames, for pulses arriving at frame(s) t.
    Returns an array of shape (n_pulsars, len(t)). Pulsars exactly in the
    direction the wave comes from (1 + mu = 0) get zero.
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    p = np.atleast_2d(np.asarray(p_hats, dtype=float))
    n = len(p)
    travel = np.array(np.broadcast_to(np.asarray(travel_frames, dtype=float), (n,)))
    f_plus, f_cross, mu = antenna_factors(p, omega_hat)
    _, _, _, cos_i, phi_n = wave_basis(omega_hat)
    big_omega = 4.0 * np.pi / period_orb_frames          # GW angular frequency
    a_plus = amplitude * (1.0 + cos_i ** 2) / 2.0
    a_cross = amplitude * cos_i

    def g(tt):
        psi = big_omega * (tt - t0) - 2.0 * phi_n
        h_plus_int = -a_plus * np.sin(psi) / big_omega     # integral of h_plus
        h_cross_int = a_cross * np.cos(psi) / big_omega    # integral of h_cross
        return f_plus[:, None] * h_plus_int + f_cross[:, None] * h_cross_int

    tau = travel * (1.0 + mu)
    out = np.zeros((n, len(t)))
    ok = (1.0 + mu) > 1e-6
    if np.any(ok):
        tt = t[None, :]
        diff = g(tt) - g(tt - tau[:, None])
        out[ok] = diff[ok] / (2.0 * (1.0 + mu[ok]))[:, None]
    return out


def delay_scale(p_hats, travel_frames, omega_hat, period_orb_frames,
                target_shift_frames, max_rate=0.6):
    """
    Strain amplitude that makes the largest arrival-time shift equal
    target_shift_frames, lowered if the delay would change faster than
    max_rate frames per frame (above 1, pulses would overtake each other).
    Returns (amplitude, peak_shift_per_pulsar, was_reduced).
    """
    t = np.linspace(0.0, period_orb_frames / 2.0, 721)    # one GW cycle
    d = timing_delay(t, p_hats, travel_frames, omega_hat, period_orb_frames, 1.0)
    peak_i = np.abs(d).max(axis=1)
    peak = float(peak_i.max())
    if peak < 1e-12:
        return 0.0, peak_i * 0.0, False
    rate = float(np.abs(np.gradient(d, t, axis=1)).max())
    amp = float(target_shift_frames) / peak
    reduced = False
    if amp * rate > max_rate:
        amp = max_rate / rate
        reduced = True
    return amp, amp * peak_i, reduced


def arrival_frames(emit_frames, p_hat, travel_frames, omega_hat,
                   period_orb_frames, amplitude, t0=1.0, n_iter=120):
    """
    Arrival frames of pulses emitted at emit_frames: solves
    t_a = t_e + travel + delay(t_a) by fixed-point iteration (this
    converges because the delay changes more slowly than 1 frame per frame).
    """
    fe = np.atleast_1d(np.asarray(emit_frames, dtype=float))
    if fe.size == 0:
        return fe
    fa = fe + float(travel_frames)
    p = np.asarray(p_hat, dtype=float)[None, :]
    for _ in range(n_iter):
        d = timing_delay(fa, p, float(travel_frames), omega_hat,
                         period_orb_frames, amplitude, t0)[0]
        fa = fe + float(travel_frames) + d
    return fa


def self_test(verbose=True):
    """
    Checks the module against its own derivation and against the
    Hellings-Downs curve. Returns True if everything passes.
    """
    rng = np.random.default_rng(12345)
    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        if verbose:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    # 1. The polarization basis is orthonormal and right-handed.
    ok = True
    dirs = [_unit(rng.normal(size=3)) for _ in range(50)]
    dirs += [np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])]
    for w in dirs:
        w_, th, ph, _, _ = wave_basis(w)
        ok = ok and np.allclose(np.cross(th, ph), w_, atol=1e-9)
        ok = ok and abs(th @ ph) < 1e-9 and abs(th @ w_) < 1e-9 and abs(ph @ w_) < 1e-9
    check("polarization basis is orthonormal and right-handed (theta x phi = direction of travel)", ok)

    # 2. The closed form matches a direct integration along the light path.
    maxerr, trials = 0.0, 0
    for _ in range(12):
        w = _unit(rng.normal(size=3))
        p = _unit(rng.normal(size=3))
        if p @ w < -0.95:
            continue
        period = rng.uniform(150.0, 600.0)
        travel = rng.uniform(10.0, 100.0)
        f_plus, f_cross, mu = antenna_factors(p, w)
        for ta in rng.uniform(100.0, 700.0, 3):
            te = ta - travel
            ell = np.linspace(0.0, travel, 40001)
            s = te + ell - mu[0] * (travel - ell)
            hp, hx = strain(s, w, period)
            y = f_plus[0] * hp + f_cross[0] * hx
            trap = 0.5 * np.sum((y[1:] + y[:-1]) * np.diff(ell))   # trapezoid rule
            direct = 0.5 * trap                               # the 1/2 in dt = (1 + h_nn/2) dl
            closed = timing_delay(ta, p, travel, w, period)[0, 0]
            maxerr = max(maxerr, abs(direct - closed))
            trials += 1
    check("closed-form delay matches direct integration of the light travel time",
          trials > 0 and maxerr < 1e-4, f"{trials} cases, largest difference {maxerr:.2e} frames")

    # 3. Pulsars along the direction the wave comes from are unaffected.
    w = _unit([0.3, -0.5, 0.8])
    tt = np.linspace(0.0, 300.0, 300)
    d0 = timing_delay(tt, -w, 40.0, w, 300.0)
    perp = _unit(np.cross(w, [0.0, 0.0, 1.0]))
    d_near = np.abs(timing_delay(tt, _unit(-w + 0.05 * perp), 40.0, w, 300.0)).max()
    d_gen = np.abs(timing_delay(tt, perp, 40.0, w, 300.0)).max()
    check("a pulsar toward the source has no timing shift, and one nearly toward it a tiny one",
          np.allclose(d0, 0.0) and d_near < 0.05 * d_gen,
          f"nearly-toward {d_near:.2e} vs generic {d_gen:.2e} frames")

    # 4. Hellings-Downs: the Earth-term correlation of two pulsars,
    # averaged over directions and polarizations, against angle.
    n = 400000
    dd = rng.normal(size=(n, 3))
    dd /= np.linalg.norm(dd, axis=1, keepdims=True)
    cos_i = np.clip(dd[:, 2], -1.0, 1.0)
    sin_i = np.sqrt(1.0 - cos_i ** 2)
    phi_n = np.arctan2(dd[:, 1], dd[:, 0])
    theta = np.stack([cos_i * np.cos(phi_n), cos_i * np.sin(phi_n), -sin_i], axis=1)
    phi_hat = np.stack([-np.sin(phi_n), np.cos(phi_n), np.zeros(n)], axis=1)

    def resp(p):
        a = theta @ p
        b = phi_hat @ p
        mu = dd @ p
        return 0.5 * (a * a - b * b) / (1.0 + mu), (a * b) / (1.0 + mu)

    worst = 0.0
    p1 = np.array([0.0, 0.0, 1.0])
    fp1, fx1 = resp(p1)
    for zeta_deg in (20, 45, 82, 120, 180):
        z = np.radians(zeta_deg)
        fp2, fx2 = resp(np.array([np.sin(z), 0.0, np.cos(z)]))
        gamma = 1.5 * np.mean(fp1 * fp2 + fx1 * fx2)
        x = (1.0 - np.cos(z)) / 2.0
        hd = 1.5 * x * np.log(x) - x / 4.0 + 0.5
        worst = max(worst, abs(gamma - hd))
    check("Earth-term correlation reproduces the Hellings-Downs curve",
          worst < 0.015, f"largest deviation {worst:.4f}")

    # 5. The amplitude scaling hits the requested peak shift.
    pts = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.3, 0.4, 0.8]])
    trav = np.array([30.0, 45.0, 60.0])
    amp, peaks, reduced = delay_scale(pts, trav, w, 400.0, 3.0)
    dd2 = timing_delay(np.linspace(0.0, 200.0, 2001), pts, trav, w, 400.0, amp)
    peak = float(np.abs(dd2).max())
    check("amplitude scaling gives the requested peak shift",
          (not reduced) and abs(peak - 3.0) < 0.02, f"peak {peak:.3f} frames")


    # 6. Tracks: interpolation, the continuation before the start, the end.
    fr = np.array([10.0, 20.0, 30.0])
    am = np.array([1.0, 2.0, 3.0])
    ph = np.array([0.0, 1.0, 3.0])
    trk_zero = make_track(fr, am, ph, "zero")
    trk_hold = make_track(fr, am, ph, "hold")
    a_mid, p_mid = track_at(trk_zero, [15.0, 25.0])
    a_bef, p_bef = track_at(trk_zero, [0.0])
    a_aft_zero, _ = track_at(trk_zero, [40.0])
    a_aft_hold, p_aft = track_at(trk_hold, [40.0])
    ok = (np.allclose(a_mid, [1.5, 2.5]) and np.allclose(p_mid, [0.5, 2.0])
          and np.allclose(a_bef, [1.0]) and np.allclose(p_bef, [-1.0])
          and np.allclose(a_aft_zero, [0.0]) and np.allclose(a_aft_hold, [3.0])
          and np.allclose(p_aft, [5.0]))
    check("a strain track interpolates, continues at its first rate before the start, and ends or holds", ok)

    # 7. A steady track reproduces the circular-binary strain formulas.
    period = 160.0
    t_grid = np.linspace(1.0, 400.0, 801)
    steady = make_track([1.0, 400.0], [1.0, 1.0], [0.0, 2.0 * np.pi * 399.0 / period], "hold")
    maxdiff = 0.0
    for _ in range(10):
        w = _unit(rng.normal(size=3))
        hp_a, hx_a = strain_track(t_grid, w, steady, 0.7)
        hp_b, hx_b = strain(t_grid, w, period, 0.7, 1.0)
        maxdiff = max(maxdiff, float(np.max(np.abs(hp_a - hp_b))),
                      float(np.max(np.abs(hx_a - hx_b))))
    check("a steady track reproduces the circular-binary strain formulas",
          maxdiff < 1e-9, f"largest difference {maxdiff:.1e}")

    # 8. Face-on: equal plus and cross amplitudes. Edge-on: only plus, at half.
    t_fine = np.linspace(1.0, 200.0, 4000)
    hp_f, hx_f = strain_track(t_fine, [0.0, 0.0, 1.0], steady, 1.0)
    hp_e, hx_e = strain_track(t_fine, [1.0, 0.0, 0.0], steady, 1.0)
    ok = (abs(np.abs(hp_f).max() - 1.0) < 1e-3 and abs(np.abs(hx_f).max() - 1.0) < 1e-3
          and np.abs(hx_e).max() < 1e-12 and abs(np.abs(hp_e).max() - 0.5) < 1e-3)
    check("face-on strain has equal plus and cross amplitudes; edge-on is plus only, at half", ok)

    if verbose:
        print(f"{sum(results)} of {len(results)} checks passed.")
    return all(results)



def make_track(frames, amp, phase, end="zero"):
    """
    A strain track: amplitude and orbital-equivalent phase of a source against
    the frame number. The phase is half the GW phase, so a steady circular
    binary has phase 2 pi (t - t0) / P. `end` says what happens after the
    last sample: "zero" (the wave stops, as after a ringdown) or "hold"
    (the amplitude stays at its last value, as for a steady source).
    """
    f = np.asarray(frames, dtype=float)
    a = np.asarray(amp, dtype=float)
    p = np.asarray(phase, dtype=float)
    if f.ndim != 1 or len(f) < 2 or a.shape != f.shape or p.shape != f.shape:
        raise ValueError("frames, amp and phase must be 1-D arrays of the same "
                         "length, at least 2.")
    if np.any(np.diff(f) <= 0):
        raise ValueError("frames must be strictly increasing.")
    if end not in ("zero", "hold"):
        raise ValueError("end must be 'zero' or 'hold'.")
    return {"frame": f, "amp": a, "phase": p, "end": end}


def track_at(track, t):
    """
    Amplitude and phase of a track at frame(s) t. Before the first sample the
    amplitude stays at its first value and the phase continues at its first
    rate (the wave was already there); after the last sample the phase
    continues at its last rate and the amplitude follows the track's `end`.
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    f, a, p = track["frame"], track["amp"], track["phase"]
    amp = np.interp(t, f, a)
    phase = np.interp(t, f, p)
    w0 = (p[1] - p[0]) / (f[1] - f[0])
    w1 = (p[-1] - p[-2]) / (f[-1] - f[-2])
    before = t < f[0]
    after = t > f[-1]
    phase[before] = p[0] + w0 * (t[before] - f[0])
    phase[after] = p[-1] + w1 * (t[after] - f[-1])
    amp[before] = a[0]
    amp[after] = a[-1] if track["end"] == "hold" else 0.0
    return amp, phase


def strain_track(t, omega_hat, track, amplitude=1.0):
    """
    h_plus and h_cross at the observer for a source described by a track,
    with the same polarization geometry and sign convention as strain():
        h_plus  = -A (1 + cos^2 iota)/2 cos(2 (Phi - phi_N))
        h_cross = -A  cos iota          sin(2 (Phi - phi_N))
    where A and Phi come from the track. This is exact for the (2,2) and
    (2,-2) modes of a non-precessing source; other modes are not included.
    """
    _, _, _, cos_i, phi_n = wave_basis(omega_hat)
    a, ph = track_at(track, t)
    psi = 2.0 * (ph - phi_n)
    return (-amplitude * a * (1.0 + cos_i ** 2) / 2.0 * np.cos(psi),
            -amplitude * a * cos_i * np.sin(psi))
