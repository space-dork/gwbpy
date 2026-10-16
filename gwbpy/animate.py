"""
gwbpy.animate

Physics-driven animation of a compact binary in Blender.

- inspiral=True (default): orbital separation and phase come from the
  SEOBNRv5HM effective-one-body dynamics (via pyseobnr, run in a separate
  environment; see gwbpy.physics), through the plunge and merger.
- inspiral=False: a constant circular Newtonian orbit (Kepler's law), for
  steady sources such as continuous-wave binaries. No physics environment
  is needed.

Units convention: all masses (m1, m2) are in solar masses (M_sun).
"""

import numpy as np

try:
    import bpy
    import bmesh
except ImportError:
    bpy = None
    bmesh = None

# Physical constants (SI units)
G = 6.67430e-11
C = 2.99792458e8
M_SUN = 1.98892e30  # kg


def _schwarzschild_radius_m(mass_solar: float) -> float:
    """r_sch = 2GM / c^2, in meters, for a mass given in solar masses."""
    return 2 * G * mass_solar * M_SUN / C ** 2


def _f_lower_for_initial_separation(m1: float, m2: float, separation_km: float) -> float:
    """Convert initial separation (km) to starting GW frequency (Hz)
    via Newtonian Kepler's third law (f_gw = 2 * f_orb)."""
    total_mass_kg = (m1 + m2) * M_SUN
    r_m = separation_km * 1000.0
    omega_orb = np.sqrt(G * total_mass_kg / r_m ** 3)
    return omega_orb / np.pi


def _separation_for_f_gw(m1: float, m2: float, f_gw: float) -> float:
    """Newtonian circular-orbit separation (meters) for a GW frequency
    f_gw (Hz), i.e. orbital angular frequency omega = pi * f_gw."""
    total_mass_kg = (m1 + m2) * M_SUN
    omega = np.pi * f_gw
    return (G * total_mass_kg / omega ** 2) ** (1.0 / 3.0)


def _make_sphere(name: str, radius: float):
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=radius)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def _show_motion_path(obj, frame_start: int, frame_end: int):
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.paths_calculate(display_type='RANGE', range='SCENE')


def _set_linear_interpolation(obj):
    """Force LINEAR interpolation on location F-curves. Handles both the
    old action.fcurves API and Blender 4.4+/5.0 layered actions."""
    if not (obj.animation_data and obj.animation_data.action):
        return
    action = obj.animation_data.action
    if hasattr(action, "fcurves"):
        fcurves = list(action.fcurves)
    else:
        fcurves = []
        for layer in action.layers:
            for strip in layer.strips:
                for channelbag in strip.channelbags:
                    fcurves.extend(channelbag.fcurves)
    for fcurve in fcurves:
        for kp in fcurve.keyframe_points:
            kp.interpolation = 'LINEAR'


def _slowdown_text(slowdown: float) -> str:
    if slowdown >= 1:
        return f"{slowdown:.0f}x slower than real time"
    return f"{1 / slowdown:.0f}x faster than real time"


def _animate_circular(m1, m2, frames, separation_m, period_frames,
                      meters_per_unit, body_scale, show_paths):
    """Constant circular orbit (Newtonian, Kepler's third law)."""
    if frames < 2:
        raise ValueError("frames must be at least 2.")
    if period_frames <= 0:
        raise ValueError("period_frames must be positive.")

    total_mass_kg = (m1 + m2) * M_SUN
    r_sch1_m = _schwarzschild_radius_m(m1)
    r_sch2_m = _schwarzschild_radius_m(m2)
    if separation_m <= r_sch1_m + r_sch2_m:
        raise ValueError(
            f"Separation ({separation_m / 1000:.1f} km) is not larger than the "
            f"sum of the Schwarzschild radii ({(r_sch1_m + r_sch2_m) / 1000:.1f} km)."
        )

    gm_over_c2 = G * total_mass_kg / C ** 2   # "M" in meters
    if separation_m < 10 * gm_over_c2:
        print(f"[gwbpy] WARNING: separation is {separation_m / gm_over_c2:.1f} M. "
              f"A constant circular Newtonian orbit is a poor approximation "
              f"below about 10 M, and below about 6 M there are no stable "
              f"circular orbits. Use inspiral=True for close binaries.")

    omega = np.sqrt(G * total_mass_kg / separation_m ** 3)
    real_period = 2 * np.pi / omega
    fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base
    screen_period = period_frames / fps
    slowdown = screen_period / real_period
    print(f"[gwbpy] Circular orbit: separation {separation_m / 1000:.0f} km, "
          f"GW frequency {omega / np.pi:.2f} Hz, "
          f"real orbital period {real_period:.4g} s.")
    print(f"[gwbpy] On screen: {screen_period:.2f} s per orbit at {fps:.0f} fps "
          f"({_slowdown_text(slowdown)}).")
    if period_frames < 4:
        print(f"[gwbpy] WARNING: only {period_frames:g} frames per orbit; "
              f"the motion will look jerky or aliased. Use period_frames >= 4.")

    r_units = separation_m / meters_per_unit
    size1 = r_sch1_m / meters_per_unit * body_scale
    size2 = r_sch2_m / meters_per_unit * body_scale
    print(f"[gwbpy] Separation = {r_units:.3g} Blender units; "
          f"sphere radii {size1:.3g} / {size2:.3g} units "
          f"(body_scale = {body_scale:g}).")

    body1 = _make_sphere("gwbpy_body1", size1)
    body2 = _make_sphere("gwbpy_body2", size2)

    # Record the orbit on the objects so gwbpy.animate_gw_polarization()
    # can link to this binary (circular mode only).
    for obj in (body1, body2):
        obj["gwbpy_mode"] = "circular"
        obj["gwbpy_period_frames"] = float(period_frames)
        obj["gwbpy_separation_m"] = float(separation_m)
        obj["gwbpy_meters_per_unit"] = float(meters_per_unit)
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = frames

    frac1 = m2 / (m1 + m2)
    frac2 = m1 / (m1 + m2)

    # At least 72 keyframes per orbit, so the straight-line interpolation
    # between keyframes still looks like a circle.
    step = min(1.0, period_frames / 72.0)
    frame_vals = list(np.arange(1.0, frames + 1e-9, step))
    if frame_vals[-1] < frames:
        frame_vals.append(float(frames))

    for fv in frame_vals:
        a = 2 * np.pi * (fv - 1.0) / period_frames
        body1.location = (frac1 * r_units * np.cos(a), frac1 * r_units * np.sin(a), 0)
        body1.keyframe_insert(data_path="location", frame=float(fv))
        body2.location = (-frac2 * r_units * np.cos(a), -frac2 * r_units * np.sin(a), 0)
        body2.keyframe_insert(data_path="location", frame=float(fv))

    _set_linear_interpolation(body1)
    _set_linear_interpolation(body2)
    bpy.context.scene.frame_set(1)

    if show_paths:
        _show_motion_path(body1, 1, frames)
        _show_motion_path(body2, 1, frames)

    print(f"[gwbpy] animate_binary_physical (circular) complete: "
          f"{len(frame_vals)} keyframes, {frames / period_frames:.1f} orbits "
          f"over {frames} frames.")


def animate_binary_physical(m1: float = 30.0, m2: float = 25.0,
                             merge_frame: int = 200,
                             frames: int = None,
                             f_lower: float = 40.0,
                             initial_separation_km: float = None,
                             meters_per_unit: float = 15000.0,
                             inspiral: bool = True,
                             period_frames: float = 60.0,
                             body_scale: float = 1.0,
                             close_merger: bool = True,
                             max_close_frames: float = 30.0,
                             show_paths: bool = True):
    """
    Animate a compact binary as two spheres at their Schwarzschild radii.

    Two modes:

    inspiral=True (default): physics-driven inspiral and merger from
    SEOBNRv5HM effective-one-body dynamics (pyseobnr). Requires the
    physics environment (run gwbpy.setup() once).

    inspiral=False: a steady circular orbit from Newtonian Kepler's law,
    with no orbital decay, for sources such as continuous-wave binaries.
    No physics environment is needed. This is the Newtonian
    approximation, adequate at wide separations (a warning is printed
    below about 10 M). merge_frame, close_merger and max_close_frames
    are ignored in this mode.

    Physics inputs: m1, m2 (solar masses), and the orbit size from
    initial_separation_km OR f_lower. With inspiral=True these set the
    starting point of the inspiral; the model may start later in time
    than requested (it never starts closer than a separation of 10 M and
    prints a note). With inspiral=False they set the constant orbit:
    f_lower is then the (constant) GW frequency, twice the orbital
    frequency.

    Timing inputs (inspiral=True): merge_frame is the Blender frame where
    the dynamics end. frames is the total clip length (default
    merge_frame + 50). Real time is stretched; the slowdown factor is
    printed. If frames < merge_frame, the clip ends before the merger.
    Real data is used until the sum of the Schwarzschild radii is reached
    or the data ends. If close_merger is True, any remaining gap is
    closed by continuing the measured rotation rate and inward speed
    (minimum 1 frame, at most max_close_frames). That closing step is a
    visual stand-in, not physics. The merged state is then held.

    Timing inputs (inspiral=False): period_frames is the number of frames
    per orbit, and frames is the total clip length (default 240). The
    console prints the real orbital period and the slowdown factor.

    Separation in inspiral mode is the EOB radial coordinate, not a
    literal horizon position. Each body sits at its Newtonian
    center-of-mass fraction of the separation. Spheres are drawn at the
    Schwarzschild radius, which is not the physical size of a neutron
    star.

    Parameters
    ----------
    m1, m2 : float
        Masses, in solar masses (M_sun).
    merge_frame : int
        (inspiral) Frame at which the dynamics end (merger).
    frames : int, optional
        Total clip length. Default merge_frame + 50 (inspiral) or 240.
    f_lower : float
        Starting GW frequency in Hz (inspiral), or the constant GW
        frequency (circular). Ignored if initial_separation_km is given.
        In inspiral mode it is capped at about 2044 / (m1 + m2) Hz.
    initial_separation_km : float, optional
        Separation in km. Overrides f_lower.
    meters_per_unit : float
        Real meters per Blender unit (scales orbit and spheres together).
    inspiral : bool
        True for inspiral and merger, False for a constant circular orbit.
    period_frames : float
        (circular) Frames per orbit.
    body_scale : float
        Multiplies the sphere radii only, for visibility. Contact
        detection in inspiral mode still uses the true radii.
    close_merger : bool
        (inspiral) Schematically close any remaining gap into one object.
    max_close_frames : float
        (inspiral) Longest the schematic closing step may take, in frames.
    show_paths : bool
        Show motion path trails.
    """
    if bpy is None:
        raise RuntimeError("animate_binary_physical() must be called from inside Blender.")

    if not inspiral:
        if frames is None:
            frames = 240
        if initial_separation_km is not None:
            separation_m = initial_separation_km * 1000.0
        else:
            separation_m = _separation_for_f_gw(m1, m2, f_lower)
        _animate_circular(m1, m2, int(frames), separation_m, period_frames,
                          meters_per_unit, body_scale, show_paths)
        return

    from . import physics

    if frames is None:
        frames = merge_frame + 50
    merge_frame = max(int(merge_frame), 2)

    if initial_separation_km is not None:
        f_lower = _f_lower_for_initial_separation(m1, m2, initial_separation_km)
        print(f"[gwbpy] initial_separation_km={initial_separation_km} -> "
              f"f_lower={f_lower:.3f} Hz (Kepler approximation)")

    # pyseobnr never starts closer than a Newtonian separation of 10 M
    # (orbital omega = 10**-1.5 in units of 1/M). Clamp here so the user
    # sees the limit explicitly instead of the model changing it silently.
    t_unit = G * (m1 + m2) * M_SUN / C ** 3
    f_max_start = 10 ** -1.5 / (np.pi * t_unit)
    if f_lower > f_max_start:
        print(f"[gwbpy] NOTE: the SEOBNRv5HM model cannot start closer than "
              f"a separation of 10 M ({10 * t_unit * C / 1000:.0f} km for "
              f"M = {m1 + m2:g} Msun), which is a GW start frequency of "
              f"about {f_max_start:.1f} Hz. You asked for {f_lower:.1f} Hz, "
              f"so the inspiral starts at {f_max_start:.1f} Hz instead "
              f"(about 5 orbits before merger). The model cannot show fewer "
              f"orbits; a larger merge_frame only slows the rotation on screen.")
        f_lower = f_max_start * (1 - 1e-9)

    print("[gwbpy] Requesting EOB dynamics from physics worker...")
    data = physics.generate_dynamics(m1=m1, m2=m2, f_lower=f_lower)
    print(f"[gwbpy] Requested start {f_lower:.1f} Hz; model actually started at "
          f"about {float(data['f_start_hz']):.1f} Hz.")

    merger_idx = int(data["merger_idx"])
    times = data["times"][:merger_idx + 1]
    radius_units = data["radius_m"][:merger_idx + 1] / meters_per_unit
    orbital_angle = data["orbital_angle"][:merger_idx + 1]

    size1 = _schwarzschild_radius_m(m1) / meters_per_unit
    size2 = _schwarzschild_radius_m(m2) / meters_per_unit
    touch_distance = size1 + size2   # true radii, regardless of body_scale
    if body_scale != 1.0:
        print(f"[gwbpy] NOTE: body_scale={body_scale:g} enlarges the drawn "
              f"spheres only; contact is still detected with true radii, so "
              f"the spheres will overlap before the data reach contact.")

    # Fixed time mapping: real start -> frame 1, real end -> merge_frame.
    t0, t1 = times[0], times[-1]
    real_duration = float(t1 - t0)
    fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base
    slowdown = (merge_frame / fps) / real_duration
    print(f"[gwbpy] Real inspiral duration: {real_duration:.4f} s. "
          f"On screen: {merge_frame / fps:.2f} s at {fps:.0f} fps "
          f"({slowdown:.0f}x slower than real time).")
    frame_floats = 1 + (times - t0) / (t1 - t0) * (merge_frame - 1)
    k = min(5, len(times) - 1)
    if k > 0 and frame_floats[k] > frame_floats[0]:
        rate = (orbital_angle[k] - orbital_angle[0]) / (frame_floats[k] - frame_floats[0])
        if rate > 0:
            print(f"[gwbpy] At the start, one orbit takes about "
                  f"{2 * np.pi / rate:.0f} frames.")

    # Stop real data at the first sample where the horizons touch.
    below = np.where(radius_units <= touch_distance)[0]
    touched = len(below) > 0
    if touched:
        end_i = int(below[0])
        frame_floats = frame_floats[:end_i + 1]
        radius_units = radius_units[:end_i + 1]
        orbital_angle = orbital_angle[:end_i + 1]
        times = times[:end_i + 1]
        print(f"[gwbpy] Horizons touch at frame {frame_floats[-1]:.1f}.")
    n_real = len(times)

    # Aliasing check: how far do the bodies turn between whole frames?
    last_whole = max(int(frame_floats[-1]), 2)
    int_frames = np.arange(1, last_whole + 1)
    angle_at_frames = np.interp(int_frames, frame_floats, orbital_angle)
    turn_per_frame = np.abs(np.diff(angle_at_frames))
    n_bad = int(np.sum(turn_per_frame > np.pi))
    if n_bad > 0:
        print(f"[gwbpy] WARNING: in {n_bad} frames the bodies rotate more than "
              f"half a turn per frame "
              f"(max {turn_per_frame.max() / (2 * np.pi):.2f} turns/frame), "
              f"so motion will look aliased/chaotic. Try a higher f_lower, "
              f"a smaller initial_separation_km, or a larger merge_frame.")

    # Keep samples inside the clip, thinning the dense ones.
    inside = np.where(frame_floats <= frames)[0]
    if len(inside) == 0:
        raise RuntimeError("No samples fall inside the requested frame range.")
    if frames < merge_frame:
        print(f"[gwbpy] NOTE: frames ({frames}) < merge_frame ({merge_frame}); "
              f"the clip may end before the merger.")

    keep = [inside[0]]
    last_f = frame_floats[inside[0]]
    for i in inside[1:]:
        if frame_floats[i] - last_f >= 0.1 or i == inside[-1]:
            keep.append(i)
            last_f = frame_floats[i]

    body1 = _make_sphere("gwbpy_body1", size1 * body_scale)
    body2 = _make_sphere("gwbpy_body2", size2 * body_scale)
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = frames

    frac1 = m2 / (m1 + m2)
    frac2 = m1 / (m1 + m2)

    def key(frame_val, r, a):
        body1.location = (frac1 * r * np.cos(a), frac1 * r * np.sin(a), 0)
        body1.keyframe_insert(data_path="location", frame=float(frame_val))
        body2.location = (-frac2 * r * np.cos(a), -frac2 * r * np.sin(a), 0)
        body2.keyframe_insert(data_path="location", frame=float(frame_val))

    for i in keep:
        key(frame_floats[i], radius_units[i], orbital_angle[i])

    closing_frames = 0.0
    reached_end = keep[-1] == n_real - 1

    if reached_end and frames > frame_floats[-1]:
        f_end = float(frame_floats[-1])
        r_last = float(radius_units[-1])
        a_last = float(orbital_angle[-1])

        if close_merger and r_last > 0:
            # Measure rates over (at least) the last whole frame of data.
            j = int(np.searchsorted(frame_floats, f_end - 1.0))
            j = min(j, n_real - 2) if n_real >= 2 else 0
            df = f_end - float(frame_floats[j])
            if n_real >= 2 and df > 0:
                omega = (a_last - float(orbital_angle[j])) / df
                rdot = (r_last - float(radius_units[j])) / df
            else:
                omega, rdot = 0.0, -r_last
            if rdot > -1e-12:
                rdot = -r_last  # not closing; fall back to 1 frame

            duration = min(max(r_last / abs(rdot), 1.0), max_close_frames)
            n_steps = max(int(round(duration / 0.1)), 1)
            last_key_frame = f_end
            for s_i in range(1, n_steps + 1):
                s = duration * s_i / n_steps
                if f_end + s > frames:
                    break
                key(f_end + s, r_last * (1 - s / duration), a_last + omega * s)
                last_key_frame = f_end + s
            closing_frames = last_key_frame - f_end
            reached_zero = closing_frames >= duration - 1e-9
            hold_r = 0.0 if reached_zero else None
            hold_a = a_last + omega * duration
        else:
            hold_r, hold_a = r_last, a_last
            last_key_frame = f_end

        # Hold the final state until the end of the clip.
        if hold_r is not None and frames > last_key_frame:
            key(frames, hold_r, hold_a)

    _set_linear_interpolation(body1)
    _set_linear_interpolation(body2)
    bpy.context.scene.frame_set(1)

    if show_paths:
        _show_motion_path(body1, 1, frames)
        _show_motion_path(body2, 1, frames)

    print(f"[gwbpy] animate_binary_physical complete: {len(keep)} real keyframes, "
          f"merger mapped to frame {merge_frame}, clip length {frames}, "
          f"schematic closing step: {closing_frames:.1f} frames, "
          f"r_sch = {size1:.3e}/{size2:.3e} units")
