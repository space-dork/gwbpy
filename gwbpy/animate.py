"""
gwbpy.animate

Physics-driven animation of a compact binary inspiral in Blender.
Orbital separation and phase come from the SEOBNRv5HM effective-one-body
dynamics (via pyseobnr, run in a separate environment; see gwbpy.physics).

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


def animate_binary_physical(m1: float = 30.0, m2: float = 25.0,
                             merge_frame: int = 200,
                             frames: int = None,
                             f_lower: float = 40.0,
                             initial_separation_km: float = None,
                             meters_per_unit: float = 15000.0,
                             close_merger: bool = True,
                             max_close_frames: float = 30.0,
                             show_paths: bool = True):
    """
    Physics-driven binary inspiral from SEOBNRv5HM effective-one-body
    dynamics (pyseobnr).

    Physics inputs: m1, m2 (solar masses) and f_lower (Hz) OR
    initial_separation_km. These set how many orbits happen before merger.
    The model may start the inspiral earlier than requested for short
    waveforms (it prints a warning); quote the printed start separation.

    Timing inputs: merge_frame is the Blender frame where the dynamics
    reach their end. frames is the total clip length (default
    merge_frame + 50). Real time is stretched; the slowdown factor is
    printed. If frames < merge_frame, the clip ends before the merger.

    Separation is the EOB radial coordinate, not a literal horizon
    position. Real data is used until the sum of the Schwarzschild radii
    is reached, or until the data ends. If close_merger is True, any
    remaining gap is closed by continuing the measured rotation rate and
    inward speed (minimum 1 frame, at most max_close_frames, sampled at
    0.1-frame steps). That closing step is a visual stand-in, not
    physics. The merged state is then held until the end of the clip.
    If close_merger is False, the bodies hold at their last real position.

    Sphere sizes are real Schwarzschild radii, converted with the same
    meters_per_unit as the orbit, so relative proportions stay physical.

    Parameters
    ----------
    m1, m2 : float
        Masses, in solar masses (M_sun).
    merge_frame : int
        Frame at which the dynamics end (merger).
    frames : int, optional
        Total animation length. Defaults to merge_frame + 50.
    f_lower : float
        Starting GW frequency (Hz). Higher = fewer orbits, easier to read.
        Ignored if initial_separation_km is given.
    initial_separation_km : float, optional
        Starting separation (km), converted to f_lower via Kepler's law.
    meters_per_unit : float
        Real meters per Blender unit (applies to orbit and body size).
    close_merger : bool
        Schematically close any remaining gap into one merged object.
    max_close_frames : float
        Longest the schematic closing step may take, in frames.
    show_paths : bool
        Show motion path trails.
    """
    if bpy is None:
        raise RuntimeError("animate_binary_physical() must be called from inside Blender.")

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
              f"(about 5 orbits before merger). The model cannot show fewer orbits, "
              f"a larger merge_frame only slows the rotation on screen. ")
              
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
    touch_distance = size1 + size2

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

    body1 = _make_sphere("gwbpy_body1", size1)
    body2 = _make_sphere("gwbpy_body2", size2)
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
