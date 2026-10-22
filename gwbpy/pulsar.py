"""
gwbpy.pulsar

A spinning neutron star with two opposite beams (a "lighthouse"), and an
optional observer marker that flashes whenever a beam sweeps past it. The
pulsar can be aimed at any observer position, which animate_pta() uses to
build a pulsar timing array scene.

This is a cartoon of the lighthouse geometry: the beams are opaque
emissive cones, and nothing here models the emission physics.
"""

import re

import numpy as np

try:
    import bpy
    import bmesh
    from mathutils import Matrix
except ImportError:
    bpy = None
    bmesh = None
    Matrix = None

from .animate import _set_linear_interpolation, _slowdown_text
from .materials import make_material, rgba


def _uv_sphere_mesh(name: str, radius: float, u: int = 32, v: int = 16):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=radius)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def _cone_mesh(name: str, length: float, half_angle_rad: float, segments: int = 24):
    """A cone with its apex at the origin, opening along +z."""
    base_r = length * np.tan(half_angle_rad)
    verts = [(0.0, 0.0, 0.0)]
    for i in range(segments):
        a = 2.0 * np.pi * i / segments
        verts.append((base_r * np.cos(a), base_r * np.sin(a), length))
    faces = [(0, 1 + (i + 1) % segments, 1 + i) for i in range(segments)]
    faces.append(tuple(range(1, segments + 1)))   # base cap
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    return mesh


def _axis_mesh(name: str, half_length: float, radius: float, segments: int = 8):
    """A thin open tube along z from -half_length to +half_length."""
    verts = []
    for z in (-half_length, half_length):
        for i in range(segments):
            a = 2.0 * np.pi * i / segments
            verts.append((radius * np.cos(a), radius * np.sin(a), z))
    faces = [(i, (i + 1) % segments, segments + (i + 1) % segments, segments + i)
             for i in range(segments)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    return mesh


def _remove_old_pulsar(name: str):
    """Remove the collection called `name` and everything in it, plus the
    meshes and materials that become unused. Other objects are left alone."""
    coll = bpy.data.collections.get(name)
    if coll is not None:
        for obj in list(coll.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(coll)
    pat = re.escape(name) + r"_(star|beam|observer|axis)(_mesh)?(\.\d{3})?"
    for mesh in [m for m in bpy.data.meshes if m.users == 0 and re.fullmatch(pat, m.name)]:
        bpy.data.meshes.remove(mesh)
    for mat in [m for m in bpy.data.materials if m.users == 0 and re.fullmatch(pat, m.name)]:
        bpy.data.materials.remove(mat)


def _pulse_geometry(beta, zeta, half_width):
    """
    When is the observer inside a beam? The north beam points along
    (sin b cos p, sin b sin p, cos b) at rotation phase p, the south beam
    opposite, and the observer along (sin z, 0, cos z). Returns
    (mode, centers, widths): mode is "always", "never" or "pulses", and
    centers/widths are the phase (radians) of each pulse and its width.
    """
    n_s = 7200
    phis = np.linspace(0.0, 2.0 * np.pi, n_s, endpoint=False)
    a = np.sin(beta) * np.sin(zeta)
    b = np.cos(beta) * np.cos(zeta)
    cos_n = a * np.cos(phis) + b
    vis = (cos_n >= np.cos(half_width)) | (-cos_n >= np.cos(half_width))
    if vis.all():
        return "always", [], []
    if not vis.any():
        return "never", [], []
    i0 = int(np.argmin(vis))                  # first sample outside any beam
    r = np.roll(vis, -i0)
    d = np.diff(np.concatenate(([0], r.astype(int), [0])))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    centers, widths = [], []
    for s_, e_ in zip(starts, ends):
        mid = 0.5 * (s_ + e_ - 1)
        centers.append(((mid + i0) % n_s) * 2.0 * np.pi / n_s)
        widths.append((e_ - s_) * 2.0 * np.pi / n_s)
    return "pulses", centers, widths


def _aim_frame(d, zeta, gamma):
    """
    Local axes (ex, ey, ez) of a pulsar whose spin axis ez makes the angle
    zeta with the unit direction d toward the observer, with d lying in the
    local x-z plane at azimuth 0 (so d = sin(zeta) ex + cos(zeta) ez).
    gamma rotates the spin axis around d.
    """
    d = np.asarray(d, dtype=float)
    d = d / np.linalg.norm(d)
    h = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u1 = np.cross(h, d)
    u1 /= np.linalg.norm(u1)
    u = np.cos(gamma) * u1 + np.sin(gamma) * np.cross(d, u1)
    s = np.cos(zeta) * d + np.sin(zeta) * u
    s /= np.linalg.norm(s)
    d_perp = d - np.dot(d, s) * s
    n = np.linalg.norm(d_perp)
    ex = d_perp / n if n > 1e-9 else u1
    ey = np.cross(s, ex)
    return ex, ey, s


def animate_pulsar(radius: float = 1.0,
                   period_frames: float = 30.0,
                   period_s: float = None,
                   frames: int = None,
                   beam_tilt_deg: float = 40.0,
                   beam_width_deg: float = 6.0,
                   beam_length: float = None,
                   spin_tilt_deg: float = 0.0,
                   center=(0.0, 0.0, 0.0),
                   show_observer: bool = True,
                   observer=None,
                   observer_angle_deg: float = None,
                   observer_distance: float = None,
                   observer_size: float = None,
                   spin_azimuth_deg: float = 0.0,
                   phase_deg: float = 0.0,
                   flash_frames: float = 3.0,
                   flash_gain: float = 3.0,
                   flash_mode: str = "glow",
                   flash_glow: float = 15.0,
                   idle_glow: float = 0.3,
                   star_color=(0.4, 0.8, 1.0),
                   beam_color=(0.6, 0.9, 1.0),
                   observer_color="#ffdd55",
                   glow_strength: float = 4.0,
                   show_axis: bool = False,
                   axis_length: float = None,
                   axis_color="#ffffff",
                   verbose: bool = True,
                   replace: bool = True,
                   name: str = "gwbpy_pulsar",
                   _parent=None,
                   _lead_frames: float = 0.0,
                   _info: dict = None):
    """
    A spinning neutron star with two opposite beams, like a lighthouse.

    The star spins about its spin axis (+z, or tilted by spin_tilt_deg).
    The beams point along the magnetic axis, which is tilted from the spin
    axis by beam_tilt_deg, so they sweep out a cone as the star turns. A
    tilt of 0 gives a glowing ball with no visible sweep.

    Observer marker: a small sphere that lights up (or, with flash_mode="grow",
    grows) whenever a beam points at it (the pulse a radio telescope would
    record). By default it sits at
    the angle observer_angle_deg from the spin axis (default: equal to
    beam_tilt_deg, so one beam sweeps right across it once per rotation).
    The flash lasts at least flash_frames frames so that it is visible
    even when the real pulse is much shorter; the console prints the real
    pulse width.

    Aiming at a point: give observer=(x, y, z), a location in Blender
    units. The pulsar is then oriented so that its beams sweep across that
    point (spin_tilt_deg is ignored), and the marker, if shown, sits
    there. spin_azimuth_deg chooses which way the spin axis leans around
    the line of sight, and phase_deg is the rotation at frame 1.

    This is a cartoon: the star is drawn at `radius` Blender units (a real
    neutron star is about 12 km), the beams are opaque emissive cones, and
    the spin rate is set on screen by period_frames. If period_s (the real
    spin period, e.g. 0.00157 for a millisecond pulsar) is given, the
    console prints the slowdown factor.

    Everything is created inside one collection named after `name`.

    Parameters
    ----------
    radius : float
        Star radius, in Blender units.
    period_frames : float
        Frames per rotation (on screen).
    period_s : float, optional
        Real spin period in seconds, only used for the printed slowdown.
    frames : int, optional
        Clip length. If given, it sets the scene's end frame; otherwise
        the scene's current end frame is used.
    beam_tilt_deg : float
        Angle between the beam axis and the spin axis, degrees.
    beam_width_deg : float
        Half-opening angle of each beam cone, degrees.
    beam_length : float, optional
        Beam length in Blender units (default 8 star radii, or 90% of
        the observer distance if that is shorter). A cone's width grows
        with its length, so very long beams look fat; lower
        beam_width_deg to slim them.
    spin_tilt_deg : float
        Tilts the whole pulsar (spin axis) about the y axis. Ignored when
        observer is given.
    center : tuple
        Location of the pulsar.
    show_observer : bool
        Draw the observer marker that flashes with each pulse.
    observer : tuple, optional
        Aim the pulsar at this location (see above).
    observer_angle_deg : float, optional
        Angle between the spin axis and the line of sight (default:
        beam_tilt_deg).
    observer_distance : float, optional
        Distance of the marker from the star when observer is not given
        (default 10 radii).
    observer_size : float, optional
        Marker radius (default 30% of the star radius).
    spin_azimuth_deg, phase_deg : float
        See above (used when aiming, and for the starting rotation).
    flash_frames : float
        Minimum half-width of the flash, in frames.
    flash_gain : float
        Marker size multiplier at the peak of a flash (flash_mode="grow").
    flash_mode : str
        How the marker shows a pulse: "glow" (default) keeps its size and raises
        its emission from idle_glow to flash_glow, "grow" makes it larger.
    flash_glow : float
        Emission strength of the marker at the peak of a flash (flash_mode="glow").
    idle_glow : float
        Emission strength of the marker between flashes (flash_mode="glow").
    star_color, beam_color, observer_color : tuple or str
        Colors, as (r, g, b) numbers from 0 to 1 or a hex string such as
        "#66ccff". All glow (visible in Material Preview or renders).
    glow_strength : float
        Emission strength of the star.
    show_axis : bool
        Draw a thin line through the star along its spin axis. It stays fixed
        while the star spins.
    axis_length : float, optional
        Distance of each end of the axis line from the star's center (default
        2.2 star radii).
    axis_color : tuple or str
        Color of the axis line, as (r, g, b) numbers from 0 to 1 or a hex string.
    verbose : bool
        Print the details (warnings are always printed).
    replace : bool
        Remove the previous collection with this name first.
    name : str
        Collection name and object/material prefix. Give each pulsar a
        different name (and center) to keep several at once. With
        replace=False, reusing an existing name is an error.
    _parent, _lead_frames, _info
        Internal, used by animate_pta().
    """
    if bpy is None:
        raise RuntimeError("animate_pulsar() must be called from inside Blender.")
    if radius <= 0:
        raise ValueError("radius must be positive.")
    if period_frames <= 0:
        raise ValueError("period_frames must be positive.")
    if not 0 < beam_width_deg < 90:
        raise ValueError("beam_width_deg must be between 0 and 90.")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string.")
    if not replace and name in bpy.data.collections:
        raise ValueError(
            f"A pulsar called {name!r} already exists. Give this one a different "
            f"name, or use replace=True to replace it.")
    for col in (star_color, beam_color, observer_color):
        rgba(col)   # validate early
    flash_mode = str(flash_mode).strip().lower()
    if flash_mode not in ("grow", "glow"):
        raise ValueError("flash_mode must be 'grow' or 'glow'.")
    if flash_glow < 0 or idle_glow < 0:
        raise ValueError("flash_glow and idle_glow must not be negative.")
    rgba(axis_color)
    if axis_length is not None and axis_length <= 0:
        raise ValueError("axis_length must be positive.")

    scene = bpy.context.scene
    if frames is not None:
        frames = int(frames)
        if frames < 2:
            raise ValueError("frames must be at least 2.")
        scene.frame_start = 1
        scene.frame_end = frames
    else:
        frames = int(scene.frame_end)

    center = np.array(center, dtype=float)
    if center.shape != (3,):
        raise ValueError("center must be three numbers.")

    beta = np.radians(beam_tilt_deg)
    w = np.radians(beam_width_deg)
    zeta = beta if observer_angle_deg is None else np.radians(observer_angle_deg)
    phi0 = np.radians(phase_deg)

    aimed = observer is not None
    if aimed:
        target = np.array(observer, dtype=float)
        if target.shape != (3,):
            raise ValueError("observer must be three numbers (x, y, z).")
        d_vec = target - center
        observer_distance = float(np.linalg.norm(d_vec))
        if observer_distance <= radius:
            raise ValueError("The observer is inside the star; move it farther away "
                             "or reduce radius.")
        if spin_tilt_deg != 0.0:
            print("[gwbpy] NOTE: spin_tilt_deg is ignored when observer is given.")
    elif observer_distance is None:
        observer_distance = 10.0 * radius
    if beam_length is None:
        beam_length = (min(0.9 * observer_distance, 8.0 * radius)
                       if (show_observer or aimed) else 8.0 * radius)
    if observer_size is None:
        observer_size = 0.3 * radius
    if beam_length <= radius:
        print(f"[gwbpy] NOTE: beam_length ({beam_length:g}) is not longer than the "
              f"star radius ({radius:g}), so the beams will be hidden inside the star.")

    fps = scene.render.fps / scene.render.fps_base
    if verbose:
        print(f"[gwbpy] Pulsar '{name}': one rotation every {period_frames:g} frames "
              f"({period_frames / fps:.2f} s at {fps:.0f} fps), beam tilt "
              f"{beam_tilt_deg:g} deg, beam half-width {beam_width_deg:g} deg.")
        if period_s is not None:
            slowdown = (period_frames / fps) / period_s
            print(f"[gwbpy] Real spin period {period_s:g} s: {_slowdown_text(slowdown)}.")
    if period_frames < 4:
        print(f"[gwbpy] WARNING: the beams sweep {360.0 / period_frames:.0f} deg per "
              f"frame; the motion will look aliased. Use period_frames >= 4.")

    mode, centers, widths = "never", [], []
    if show_observer or aimed:
        mode, centers, widths = _pulse_geometry(beta, zeta, w)
        if mode == "never":
            print(f"[gwbpy] WARNING: the beams never sweep across the observer "
                  f"(angle {np.degrees(zeta):g} deg from the spin axis, beam tilt "
                  f"{beam_tilt_deg:g} deg, half-width {beam_width_deg:g} deg); the "
                  f"marker will not flash. Set observer_angle_deg near the beam tilt.")
        elif mode == "always":
            if verbose:
                print("[gwbpy] NOTE: the observer is always inside a beam (no sweep), "
                      "so there are no discrete pulses.")
        elif verbose:
            width_frames = max(widths) / (2.0 * np.pi) * period_frames
            msg = (f"[gwbpy] {len(centers)} pulse(s) per rotation; each lasts about "
                   f"{max(widths) / (2.0 * np.pi) * 100:.1f}% of the period "
                   f"({width_frames:.2f} frames")
            if period_s is not None:
                msg += f", {max(widths) / (2.0 * np.pi) * period_s * 1000:.3g} ms real"
            print(msg + ").")
            if show_observer and width_frames / 2.0 < flash_frames:
                print(f"[gwbpy] NOTE: the flash is shown with a half-width of "
                      f"{flash_frames:g} frames so it is visible; the real pulse "
                      f"is shorter.")

    def pulse_frames(lo, hi):
        """Frames at which a beam points straight at the observer, within [lo, hi]."""
        out = []
        if mode != "pulses":
            return out
        n0 = int(np.floor((lo - 1.0) / period_frames)) - 2
        n1 = int(np.ceil((hi - 1.0) / period_frames)) + 2
        for c in centers:
            for n in range(n0, n1 + 1):
                f = 1.0 + ((c - phi0) / (2.0 * np.pi) + n) * period_frames
                if lo <= f <= hi:
                    out.append(f)
        return sorted(out)

    if replace:
        _remove_old_pulsar(name)

    coll = bpy.data.collections.new(name)
    (_parent if _parent is not None else scene.collection).children.link(coll)

    def new_object(obj_name, data, parent=None):
        obj = bpy.data.objects.new(obj_name, data)
        coll.objects.link(obj)
        if parent is not None:
            obj.parent = parent
        return obj

    def new_empty(obj_name, parent=None):
        obj = new_object(obj_name, None, parent)
        obj.empty_display_type = 'PLAIN_AXES'
        obj.empty_display_size = 0.5 * radius
        return obj

    pivot = new_empty(f"{name}_pivot")
    pivot.location = tuple(float(c) for c in center)
    if aimed:
        ex, ey, ez = _aim_frame(d_vec, zeta, np.radians(spin_azimuth_deg))
        rot = Matrix([[float(v) for v in ex],
                      [float(v) for v in ey],
                      [float(v) for v in ez]]).transposed()
        pivot.rotation_euler = rot.to_euler()
    else:
        pivot.rotation_euler = (0.0, float(np.radians(spin_tilt_deg)), 0.0)
    rotor = new_empty(f"{name}_rotor", pivot)
    tilt = new_empty(f"{name}_tilt", rotor)
    tilt.rotation_euler = (0.0, float(beta), 0.0)

    star_mat = make_material(f"{name}_star", star_color, emission=glow_strength, roughness=0.4)
    beam_mat = make_material(f"{name}_beam", beam_color, emission=3.0, roughness=1.0)

    star_mesh = _uv_sphere_mesh(f"{name}_star_mesh", radius)
    star_mesh.materials.append(star_mat)
    new_object(f"{name}_star", star_mesh, rotor)

    beam_mesh = _cone_mesh(f"{name}_beam_mesh", beam_length, w)
    beam_mesh.materials.append(beam_mat)
    new_object(f"{name}_beam_n", beam_mesh, tilt)
    south = new_object(f"{name}_beam_s", beam_mesh, tilt)
    south.rotation_euler = (float(np.pi), 0.0, 0.0)

    if show_axis:
        axis_half = float(axis_length) if axis_length is not None else 2.2 * radius
        if axis_half <= radius:
            print(f"[gwbpy] NOTE: axis_length ({axis_half:g}) is not longer than the star "
                  f"radius ({radius:g}), so the axis line is hidden inside the star.")
        axis_mat = make_material(f"{name}_axis", axis_color, emission=2.0,
                                 roughness=1.0, specular=0.0)
        axis_mesh = _axis_mesh(f"{name}_axis_mesh", axis_half, 0.03 * radius)
        axis_mesh.materials.append(axis_mat)
        new_object(f"{name}_axis", axis_mesh, pivot)    # fixed: it does not spin

    # Spin: two keyframes, linear interpolation, constant rate.
    total_angle = 2.0 * np.pi * (frames - 1) / period_frames
    rotor.rotation_euler = (0.0, 0.0, float(phi0))
    rotor.keyframe_insert(data_path="rotation_euler", frame=1.0)
    rotor.rotation_euler = (0.0, 0.0, float(phi0 + total_angle))
    rotor.keyframe_insert(data_path="rotation_euler", frame=float(frames))
    _set_linear_interpolation(rotor)

    # Observer marker.
    n_flash_keys = 0
    if show_observer:
        obs_mat = make_material(f"{name}_observer", observer_color, emission=3.0, roughness=0.5)
        obs_mesh = _uv_sphere_mesh(f"{name}_observer_mesh", observer_size)
        obs_mesh.materials.append(obs_mat)
        obs = new_object(f"{name}_observer", obs_mesh, pivot)
        obs.location = (float(observer_distance * np.sin(zeta)), 0.0,
                        float(observer_distance * np.cos(zeta)))

        use_glow = False
        if flash_mode == "glow":
            try:
                _bsdf = next(n for n in obs_mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
                glow_sock = _bsdf.inputs["Emission Strength"]
                glow_sock.default_value = float(idle_glow)
                glow_sock.keyframe_insert("default_value", frame=1.0)
                use_glow = True
            except Exception as e:
                print(f"[gwbpy] WARNING: could not animate the marker's glow ({e}); "
                      f"it grows instead.")

        if mode == "always":
            if use_glow:
                glow_sock.default_value = float(flash_glow)
            else:
                s = float(flash_gain)
                obs.scale = (s, s, s)
        elif mode == "pulses":
            fw = max(float(flash_frames), 0.5 * max(widths) / (2.0 * np.pi) * period_frames)
            crossings = pulse_frames(1.0 - fw, frames + fw)

            def envelope(f):
                return max([max(0.0, 1.0 - abs(f - cf) / fw) for cf in crossings] + [0.0])

            pts = {1.0, float(frames)}
            for cf in crossings:
                pts.update((cf - fw, cf, cf + fw))
            for a_, b_ in zip(crossings[:-1], crossings[1:]):
                pts.add(0.5 * (a_ + b_))
            for f in sorted(p for p in pts if 1.0 <= p <= frames):
                env = envelope(f)
                if use_glow:
                    glow_sock.default_value = (float(idle_glow)
                                               + (float(flash_glow) - float(idle_glow)) * env)
                    glow_sock.keyframe_insert("default_value", frame=float(f))
                else:
                    s = 1.0 + (float(flash_gain) - 1.0) * env
                    obs.scale = (s, s, s)
                    obs.keyframe_insert(data_path="scale", frame=float(f))
                n_flash_keys += 1
            if use_glow:
                _set_linear_interpolation(obs_mat.node_tree)
            else:
                _set_linear_interpolation(obs)

    if _info is not None:
        _info["mode"] = mode
        _info["collection"] = coll
        _info["pulse_frames"] = pulse_frames(1.0 - float(_lead_frames), float(frames))

    scene.frame_set(1)
    if verbose:
        print(f"[gwbpy] animate_pulsar complete: collection '{coll.name}', {frames} frames, "
              f"{frames / period_frames:.1f} rotations"
              + (f", {n_flash_keys} flash keyframes." if n_flash_keys else "."))
