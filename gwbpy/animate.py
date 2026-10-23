"""
gwbpy.animate

Physics-driven animation of a compact binary in Blender.

- inspiral=True (default): orbital separation and phase come from the
  SEOBNRv5HM effective-one-body dynamics (via pyseobnr, run in a separate
  environment; see gwbpy.physics), through the plunge and merger.
- inspiral=False: a constant circular Newtonian orbit (Kepler's law), for
  steady sources such as continuous-wave binaries. No physics environment
  is needed.

Each body is a black hole (BH) or a neutron star (NS), chosen with the
`system` parameter.

Units convention: all masses (m1, m2) are in solar masses (M_sun).
"""

import re

import numpy as np

try:
    import bpy
    import bmesh
except ImportError:
    bpy = None
    bmesh = None

from .materials import make_material, rgba

# Physical constants (SI units)
G = 6.67430e-11
C = 2.99792458e8
M_SUN = 1.98892e30  # kg

_SYSTEM_KINDS = {
    "BHBH": ("BH", "BH"),
    "NSNS": ("NS", "NS"),
    "BHNS": ("BH", "NS"),
    "NSBH": ("NS", "BH"),
}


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


def _estimated_orbits(m1: float, m2: float, f_gw: float) -> float:
    """Leading-order Newtonian estimate of the number of orbits from GW
    frequency f_gw to merger. Usually a little high."""
    chirp_mass = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
    tc = chirp_mass * G * M_SUN / C ** 3
    n_gw_cycles = (1.0 / 32.0) * np.pi ** (-8.0 / 3.0) * tc ** (-5.0 / 3.0) * f_gw ** (-5.0 / 3.0)
    return n_gw_cycles / 2.0


def _parse_system(system):
    """Parse 'BHBH', 'NS-NS', 'bh ns', ... into a canonical key and kinds."""
    key = re.sub(r"[^A-Za-z]", "", str(system)).upper()
    key = {"BH": "BHBH", "NS": "NSNS"}.get(key, key)
    if key not in _SYSTEM_KINDS:
        raise ValueError(
            f"Unknown system {system!r}. Use 'BHBH', 'NSNS', 'BHNS' (m1 is the "
            f"black hole, m2 the neutron star) or 'NSBH' (m1 neutron star, m2 "
            f"black hole). Case, hyphens and spaces are ignored."
        )
    return key, _SYSTEM_KINDS[key]


def _body_radius_m(kind: str, mass_solar: float, ns_radius_km: float) -> float:
    if kind == "NS":
        return ns_radius_km * 1000.0
    return _schwarzschild_radius_m(mass_solar)


def _prepare_bodies(system, m1, m2, ns_radius_km, inspiral):
    """Parse the system, compute true body radii (meters), print what was
    chosen, and warn about questionable inputs."""
    key, kinds = _parse_system(system)
    names = {"BH": "black hole", "NS": "neutron star"}
    radii = []
    parts = []
    for n, (kind, mass) in enumerate(zip(kinds, (m1, m2)), start=1):
        radius_m = _body_radius_m(kind, mass, ns_radius_km)
        if kind == "NS":
            if mass > 3.0:
                print(f"[gwbpy] NOTE: m{n} = {mass:g} Msun is above the usual "
                      f"upper limit for a neutron star (taken as 3 Msun here; the true limit depends on the equation of state); "
                      f"such an object may be a black hole.")
            if radius_m <= _schwarzschild_radius_m(mass):
                print(f"[gwbpy] WARNING: ns_radius_km={ns_radius_km:g} is smaller "
                      f"than the Schwarzschild radius of m{n} "
                      f"({_schwarzschild_radius_m(mass) / 1000:.1f} km); an object "
                      f"that compact would be a black hole.")
        parts.append(f"m{n} = {mass:g} Msun {names[kind]} (radius {radius_m / 1000:.3g} km)")
        radii.append(radius_m)
    print(f"[gwbpy] System {key}: " + "; ".join(parts) + ".")
    if "NS" in kinds:
        if inspiral:
            print("[gwbpy] NOTE: the orbit comes from a binary-BLACK-HOLE model "
                  "(SEOBNRv5HM) and stops at stellar contact. Tides, disruption "
                  "and matter effects are not modeled.")
        else:
            print("[gwbpy] NOTE: tides and matter effects are not modeled.")
    return kinds, radii[0], radii[1]


def _style_body(obj, kind, style):
    """Give a body its material: black matte for BH, optionally glowing for NS."""
    if kind == "NS":
        strength = style["glow_strength"] if style["glow"] else 0.0
        mat = make_material("gwbpy_ns", style["ns_color"], emission=strength, roughness=0.4)
    else:
        mat = make_material("gwbpy_bh", style["bh_color"], roughness=1.0, specular=0.0)
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def _is_old_binary_name(name):
    """True for the names a binary's bodies get: gwbpy_body1 and gwbpy_body2, with or
    without Blender's duplicate suffix (.001, .002, ...)."""
    return re.sub(r"\.\d{3}$", "", str(name)) in ("gwbpy_body1", "gwbpy_body2")


def _prepare_binary_names(replace):
    """
    Called just before a new binary's bodies are created. The ring, PTA and sheet
    functions find the binary by the names gwbpy_body1 and gwbpy_body2, so a second
    binary (named gwbpy_body1.001 by Blender) would be ignored in favor of the old
    one. With replace=True the previous binary is removed; with replace=False a
    warning explains the consequence.
    """
    old = [o for o in bpy.data.objects if _is_old_binary_name(o.name)]
    if not old:
        return
    if not replace:
        print("[gwbpy] WARNING: replace=False and a binary already exists, so the new bodies "
              "get Blender's duplicate names (gwbpy_body1.001, ...). The ring, PTA and sheet "
              "functions look for the names gwbpy_body1 and gwbpy_body2, so they keep using "
              "the OLD binary. Use replace=True, or gwbpy.clear_scene().")
        return
    for o in old:
        bpy.data.objects.remove(o, do_unlink=True)
    for m in [m for m in bpy.data.meshes if m.users == 0 and m.name.startswith("gwbpy_body")]:
        bpy.data.meshes.remove(m)
    try:
        for a in [a for a in bpy.data.actions if a.users == 0 and a.name.startswith("gwbpy_body")]:
            bpy.data.actions.remove(a)
    except Exception:
        pass
    print(f"[gwbpy] Replaced the previous binary ({len(old)} objects removed).")
    if any(c.name.startswith(("gwbpy_pta", "gwbpy_ring", "gwbpy_spacetime", "gwbpy_geometry"))
           for c in bpy.data.collections):
        print("[gwbpy] NOTE: a polarization ring, PTA scene, geometry arrows or spacetime "
              "sheet made from the old binary is not updated; rebuild it so that it "
              "matches the new binary.")


def _make_sphere(name: str, radius: float):
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=radius)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    target = bpy.context.collection
    if target is None:
        target = bpy.context.scene.collection
    target.objects.link(obj)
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
                      meters_per_unit, body_scale, show_paths,
                      radius1_m, radius2_m, style, center, replace=True):
    """Constant circular orbit (Newtonian, Kepler's third law)."""
    if frames < 2:
        raise ValueError("frames must be at least 2.")
    if period_frames <= 0:
        raise ValueError("period_frames must be positive.")

    total_mass_kg = (m1 + m2) * M_SUN
    if separation_m <= radius1_m + radius2_m:
        raise ValueError(
            f"Separation ({separation_m / 1000:.1f} km) is not larger than the "
            f"sum of the body radii ({(radius1_m + radius2_m) / 1000:.1f} km)."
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
    size1 = radius1_m / meters_per_unit * body_scale
    size2 = radius2_m / meters_per_unit * body_scale
    print(f"[gwbpy] Separation = {r_units:.3g} Blender units; "
          f"sphere radii {size1:.3g} / {size2:.3g} units "
          f"(body_scale = {body_scale:g}).")

    _prepare_binary_names(replace)
    body1 = _make_sphere("gwbpy_body1", size1)
    body2 = _make_sphere("gwbpy_body2", size2)
    _style_body(body1, style["kinds"][0], style)
    _style_body(body2, style["kinds"][1], style)

    # Record the orbit on the objects so gwbpy.animate_gw_polarization()
    # can link to this binary (circular mode only).
    for obj in (body1, body2):
        obj["gwbpy_mode"] = "circular"
        obj["gwbpy_period_frames"] = float(period_frames)
        obj["gwbpy_separation_m"] = float(separation_m)
        obj["gwbpy_meters_per_unit"] = float(meters_per_unit)
        obj["gwbpy_center"] = [float(center[0]), float(center[1]), float(center[2])]
    cx, cy, cz = (float(c) for c in center)
    body1["gwbpy_mass"] = float(m1)
    body2["gwbpy_mass"] = float(m2)
    body1["gwbpy_kind"] = style["kinds"][0]
    body2["gwbpy_kind"] = style["kinds"][1]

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
        body1.location = (cx + frac1 * r_units * np.cos(a), cy + frac1 * r_units * np.sin(a), cz)
        body1.keyframe_insert(data_path="location", frame=float(fv))
        body2.location = (cx - frac2 * r_units * np.cos(a), cy - frac2 * r_units * np.sin(a), cz)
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
                             system: str = "BHBH",
                             merge_frame: int = 200,
                             frames: int = None,
                             f_lower: float = 40.0,
                             initial_separation_km: float = None,
                             meters_per_unit: float = 15000.0,
                             inspiral: bool = True,
                             period_frames: float = 60.0,
                             body_scale: float = 1.0,
                             ns_radius_km: float = 12.0,
                             bh_color=(0.0, 0.0, 0.0),
                             ns_color=(0.4, 0.8, 1.0),
                             glow: bool = True,
                             glow_strength: float = 4.0,
                             max_orbits: float = 300.0,
                             close_merger: bool = True,
                             max_close_frames: float = 30.0,
                             show_paths: bool = True,
                             center=(0.0, 0.0, 0.0),
                             replace: bool = True):
    """
    Animate a compact binary as two spheres.

    system chooses what the bodies are:
        "BHBH"  two black holes (default)
        "NSNS"  two neutron stars
        "BHNS"  m1 is a black hole, m2 a neutron star
        "NSBH"  m1 is a neutron star, m2 a black hole
    Case, hyphens and spaces are ignored, and "BH" / "NS" alone mean BHBH
    / NSNS. Black holes are drawn at their Schwarzschild radius. Neutron
    stars are drawn at the fixed radius ns_radius_km (a parameter, not a prediction; the radius of a neutron star depends on the
    equation of state).
    Neutron stars glow by default. The glow is a styling choice, not
    physics, and shows in Material Preview or renders (the Solid viewport
    shows the plain color).

    Two modes:

    inspiral=True (default): physics-driven inspiral and merger from
    SEOBNRv5HM effective-one-body dynamics (pyseobnr). Requires the
    physics environment (run gwbpy.setup() once). This is a binary BLACK
    HOLE model: for systems with neutron stars it is used until the
    bodies touch, and tides, disruption and matter effects are NOT
    modeled.

    inspiral=False: a steady circular orbit from Newtonian Kepler's law,
    with no orbital decay, for sources such as continuous-wave binaries.
    No physics environment is needed. This is the Newtonian
    approximation, adequate at wide separations (a warning is printed
    below about 10 M). merge_frame, close_merger, max_close_frames and
    max_orbits are ignored in this mode.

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
    Real data is used until the bodies touch or the data ends. If
    close_merger is True, any remaining gap is closed by continuing the
    measured rotation rate and inward speed (minimum 1 frame, at most
    max_close_frames). That closing step is a visual stand-in, not
    physics. The merged state is then held.

    Timing inputs (inspiral=False): period_frames is the number of frames
    per orbit, and frames is the total clip length (default 240). The
    console prints the real orbital period and the slowdown factor.

    Separation in inspiral mode is the EOB radial coordinate, not a
    literal horizon position. Each body sits at its Newtonian
    center-of-mass fraction of the separation.

    Parameters
    ----------
    m1, m2 : float
        Masses, in solar masses (M_sun). Their order follows `system`.
    system : str
        "BHBH", "NSNS", "BHNS" or "NSBH" (see above).
    merge_frame : int
        (inspiral) Frame at which the dynamics end (merger).
    frames : int, optional
        Total clip length. Default merge_frame + 50 (inspiral) or 240.
    f_lower : float
        Starting GW frequency in Hz (inspiral), or the constant GW
        frequency (circular). Ignored if initial_separation_km is given.
        In inspiral mode it is capped at about 2044 / (m1 + m2) Hz.
        Neutron-star systems have long inspirals, so use a few hundred Hz.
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
    ns_radius_km : float
        Radius of neutron stars, in km.
    bh_color, ns_color : tuple or str
        Colors: (r, g, b) numbers from 0 to 1 (as in Blender's color
        picker) or a hex string such as "#66ccff".
    glow : bool
        Neutron stars emit light (styling only).
    glow_strength : float
        Emission strength of the glow.
    max_orbits : float
        (inspiral) Refuse to run if the estimated number of orbits
        exceeds this (long runs alias and make huge numbers of keyframes).
    close_merger : bool
        (inspiral) Schematically close any remaining gap into one object.
    max_close_frames : float
        (inspiral) Longest the schematic closing step may take, in frames.
    show_paths : bool
        Show motion path trails.
    center : tuple
        Location of the binary's center of mass, in Blender units (default:
        the origin). A polarization ring or a PTA scene linked to a circular
        binary follows it.
    replace : bool
        Remove the previous binary (the objects named gwbpy_body1 and gwbpy_body2)
        first (default True). A ring, PTA scene or sheet made from the old binary is
        not updated. With False, the new bodies get Blender's duplicate names, and
        the functions that read the binary keep using the old one.
    """
    if bpy is None:
        raise RuntimeError("animate_binary_physical() must be called from inside Blender.")

    rgba(bh_color)   # validate colors early
    center = np.array(center, dtype=float)
    if center.shape != (3,):
        raise ValueError("center must be three numbers (x, y, z).")
    rgba(ns_color)
    kinds, radius1_m, radius2_m = _prepare_bodies(system, m1, m2, ns_radius_km, inspiral)
    style = dict(kinds=kinds, bh_color=bh_color, ns_color=ns_color,
                 glow=glow, glow_strength=glow_strength)

    if not inspiral:
        if frames is None:
            frames = 240
        if initial_separation_km is not None:
            separation_m = initial_separation_km * 1000.0
        else:
            separation_m = _separation_for_f_gw(m1, m2, f_lower)
        _animate_circular(m1, m2, int(frames), separation_m, period_frames,
                          meters_per_unit, body_scale, show_paths,
                          radius1_m, radius2_m, style, center, replace)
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

    n_est = _estimated_orbits(m1, m2, f_lower)
    print(f"[gwbpy] Estimated orbits from {f_lower:.1f} Hz to merger: about "
          f"{n_est:.0f} (leading-order Newtonian estimate; it was higher than the model's count in the two cases compared).")
    if n_est > max_orbits:
        raise ValueError(
            f"About {n_est:.0f} orbits is more than max_orbits={max_orbits:g}; it "
            f"would alias and create a huge number of keyframes. Raise f_lower "
            f"(for this system, a start near "
            f"{f_lower * (n_est / max(max_orbits / 3, 1.0)) ** 0.6:.0f} Hz gives roughly "
            f"{max_orbits / 3:.0f} orbits), or raise max_orbits to override."
        )

    print("[gwbpy] Requesting EOB dynamics from physics worker...")
    data = physics.generate_dynamics(m1=m1, m2=m2, f_lower=f_lower)
    print(f"[gwbpy] Requested start {f_lower:.1f} Hz; model actually started at "
          f"about {float(data['f_start_hz']):.1f} Hz.")

    merger_idx = int(data["merger_idx"])
    times = data["times"][:merger_idx + 1]
    radius_units = data["radius_m"][:merger_idx + 1] / meters_per_unit
    orbital_angle = data["orbital_angle"][:merger_idx + 1]

    size1 = radius1_m / meters_per_unit
    size2 = radius2_m / meters_per_unit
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

    # Stop real data at the first sample where the bodies touch.
    below = np.where(radius_units <= touch_distance)[0]
    touched = len(below) > 0
    if touched:
        end_i = int(below[0])
        frame_floats = frame_floats[:end_i + 1]
        radius_units = radius_units[:end_i + 1]
        orbital_angle = orbital_angle[:end_i + 1]
        times = times[:end_i + 1]
        print(f"[gwbpy] Bodies touch at frame {frame_floats[-1]:.1f}.")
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

    _prepare_binary_names(replace)
    body1 = _make_sphere("gwbpy_body1", size1 * body_scale)
    body2 = _make_sphere("gwbpy_body2", size2 * body_scale)

    # Record the binary on the objects, so that the polarization ring and the
    # spacetime sheet can follow it: masses, kinds, and the (2,2) strain
    # (amplitude and orbital-equivalent phase) against the frame number.
    for obj, mass, kind in ((body1, m1, kinds[0]), (body2, m2, kinds[1])):
        obj["gwbpy_mode"] = "inspiral"
        obj["gwbpy_mass"] = float(mass)
        obj["gwbpy_kind"] = kind
        obj["gwbpy_meters_per_unit"] = float(meters_per_unit)
        obj["gwbpy_center"] = [float(center[0]), float(center[1]), float(center[2])]
        obj["gwbpy_merge_frame"] = float(merge_frame)
    if "h_times" in data:
        _scale = (merge_frame - 1) / (t1 - t0)
        hf = 1.0 + (np.asarray(data["h_times"], dtype=float) - t0) * _scale
        peak_frame = 1.0 + (float(data["h_peak_time"]) - t0) * _scale
        for obj in (body1, body2):
            obj["gwbpy_h_frame"] = [float(v) for v in hf]
            obj["gwbpy_h_amp"] = [float(v) for v in np.asarray(data["h_amp"], dtype=float)]
            obj["gwbpy_h_phase"] = [float(v) for v in np.asarray(data["h_phase"], dtype=float)]
            obj["gwbpy_peak_frame"] = float(peak_frame)
        print(f"[gwbpy] Stored the (2,2) strain on the binary: {len(hf)} samples, "
              f"frames {hf[0]:.1f} to {hf[-1]:.1f}, peak at frame {peak_frame:.1f}.")
    _style_body(body1, kinds[0], style)
    _style_body(body2, kinds[1], style)
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = frames

    frac1 = m2 / (m1 + m2)
    frac2 = m1 / (m1 + m2)

    def key(frame_val, r, a):
        body1.location = (center[0] + frac1 * r * np.cos(a), center[1] + frac1 * r * np.sin(a), center[2])
        body1.keyframe_insert(data_path="location", frame=float(frame_val))
        body2.location = (center[0] - frac2 * r * np.cos(a), center[1] - frac2 * r * np.sin(a), center[2])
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
          f"radii = {size1:.3e}/{size2:.3e} units")
