"""
gwbpy.pta

A pulsar timing array scene: several pulsars around one observer. Each
pulsar is aimed at the observer and emits a signal whenever a beam points
at it. The signal travels along the line to the observer, drawn either as
spikes standing on a thin baseline (like the pulse trains in PTA
graphics) or as glowing packets.

If a circular binary (animate_binary_physical with inspiral=False) is in
the scene, its gravitational wave delays and advances the arrival of each
pulse (see gwbpy.gwwave); the pulsars themselves do not move.

This is a cartoon. Spin periods, light travel times and distances are
not to scale (here signals cross in tens of frames), and the timing
shifts are greatly exaggerated.
"""

import os
import re

import numpy as np

try:
    import bpy
    from mathutils import Vector
except ImportError:
    bpy = None
    Vector = None

from . import gwwave
from .animate import _set_linear_interpolation
from .materials import make_material, make_texture_material, rgba
from .polarization import _find_circular_binary
from .camera import _view_direction
from .pulsar import animate_pulsar, _aim_frame, _uv_sphere_mesh, _cone_mesh

_PALETTE = ["#66ccff", "#ff8866", "#aaff66", "#cc88ff",
            "#ffdd55", "#66ffcc", "#ff66aa", "#99aaff"]


def _color_list(colors, n):
    if colors is None:
        return [_PALETTE[i % len(_PALETTE)] for i in range(n)]
    if isinstance(colors, str):
        return [colors] * n
    seq = list(colors)
    if len(seq) in (3, 4) and all(isinstance(c, (int, float)) for c in seq):
        return [tuple(seq)] * n
    if not seq:
        raise ValueError("pulsar_colors is empty.")
    return [seq[i % len(seq)] for i in range(n)]


def _tube_mesh(name: str, length: float, radius: float, segments: int = 6):
    """A thin open tube along local +z, from z = 0 to z = length."""
    verts = []
    for z in (0.0, length):
        for i in range(segments):
            a = 2.0 * np.pi * i / segments
            verts.append((radius * np.cos(a), radius * np.sin(a), z))
    faces = [(i, (i + 1) % segments, segments + (i + 1) % segments, segments + i)
             for i in range(segments)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    return mesh


def _euler_pointing(direction):
    """Euler rotation that turns an object's local +z axis toward `direction`."""
    v = Vector((float(direction[0]), float(direction[1]), float(direction[2])))
    return v.to_track_quat('Z', 'Y').to_euler()


def _earth_sphere_data(radius, n_u=64, n_v=32):
    """
    Vertices, faces and per-corner UVs of a sphere for an equirectangular
    (longitude/latitude) map. The north pole is +z, longitude 0 (the center of
    the image) faces +x, and east is counterclockwise seen from +z. The UVs are
    listed in the order of the faces' corners. Pure Python, no Blender needed.
    """
    if n_u < 3 or n_v < 3:
        raise ValueError("n_u and n_v must be at least 3.")
    verts = [(0.0, 0.0, -radius)]                        # the south pole is vertex 0
    for j in range(1, n_v):
        lat = np.pi * (j / n_v - 0.5)
        for i in range(n_u):
            lon = 2.0 * np.pi * (i / n_u - 0.5)
            verts.append((radius * np.cos(lat) * np.cos(lon),
                          radius * np.cos(lat) * np.sin(lon),
                          radius * np.sin(lat)))
    north = len(verts)
    verts.append((0.0, 0.0, radius))

    def ring(j, i):
        return 1 + (j - 1) * n_u + (i % n_u)

    faces, uvs = [], []
    for i in range(n_u):
        u0, u1, um = i / n_u, (i + 1) / n_u, (i + 0.5) / n_u
        faces.append((0, ring(1, i + 1), ring(1, i)))
        uvs += [(um, 0.0), (u1, 1.0 / n_v), (u0, 1.0 / n_v)]
    for j in range(1, n_v - 1):
        v0, v1 = j / n_v, (j + 1) / n_v
        for i in range(n_u):
            u0, u1 = i / n_u, (i + 1) / n_u
            faces.append((ring(j, i), ring(j, i + 1), ring(j + 1, i + 1), ring(j + 1, i)))
            uvs += [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    vt = (n_v - 1) / n_v
    for i in range(n_u):
        u0, u1, um = i / n_u, (i + 1) / n_u, (i + 0.5) / n_u
        faces.append((ring(n_v - 1, i), ring(n_v - 1, i + 1), north))
        uvs += [(u0, vt), (u1, vt), (um, 1.0)]
    return verts, faces, uvs


def _earth_sphere_mesh(name, radius, n_u=64, n_v=32):
    verts, faces, uvs = _earth_sphere_data(radius, n_u, n_v)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    layer = mesh.uv_layers.new(name="UVMap")
    for k, uv in enumerate(uvs):
        layer.data[k].uv = uv
    try:
        mesh.shade_smooth()
    except Exception:
        try:
            for poly in mesh.polygons:
                poly.use_smooth = True
        except Exception:
            pass
    return mesh


def _texture_path(spec):
    """Resolve observer_texture: "earth" (or True) is the bundled image."""
    if spec is True or (isinstance(spec, str) and spec.strip().lower() == "earth"):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "textures", "earth.jpg")
        if not os.path.isfile(path):
            raise ValueError("The bundled Earth texture is missing from this "
                             "installation (gwbpy/textures/earth.jpg). Pass "
                             "observer_texture=<path to an equirectangular image> "
                             "instead.")
        return path
    path = os.path.abspath(os.path.expanduser(str(spec)))
    if not os.path.isfile(path):
        raise ValueError(f"Texture file not found: {path}")
    return path


def _remove_old_pta(name):
    """Remove the PTA collections called `name`, and everything in them."""
    pat = re.compile(re.escape(name) + r"(_psr\d+|_packets|_plot|_plotimg)?")
    colls = [c for c in bpy.data.collections if pat.fullmatch(c.name)]
    for coll in colls:
        for obj in list(coll.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
    for coll in colls:
        bpy.data.collections.remove(coll)
    prefix = name + "_"
    for mesh in [m for m in bpy.data.meshes if m.users == 0 and m.name.startswith(prefix)]:
        bpy.data.meshes.remove(mesh)
    for mat in [m for m in bpy.data.materials if m.users == 0 and m.name.startswith(prefix)]:
        bpy.data.materials.remove(mat)
    for img in [i for i in bpy.data.images if i.users == 0 and i.name.startswith(prefix)]:
        bpy.data.images.remove(img)


def _draw_residual_plot(coll, name, pts, ymax_frames, frames, center, right, up,
                        width, color, curve=None, dot_scale=1.0):
    """
    A small timing-residual plot made of geometry: a dark panel, axes, an
    optional faint curve and one dot per pulse. The horizontal axis is the
    arrival frame (1 to frames), the vertical axis is the timing delay in
    frames (+-ymax_frames across the height; up means later). Each dot
    appears at its arrival frame and stays.
    """
    right = np.asarray(right, dtype=float)
    up = np.asarray(up, dtype=float)
    if np.linalg.norm(right) < 1e-9 or np.linalg.norm(up) < 1e-9:
        raise ValueError("plot_right and plot_up must be non-zero directions.")
    right = right / np.linalg.norm(right)
    up = up - np.dot(up, right) * right
    if np.linalg.norm(up) < 1e-9:
        raise ValueError("plot_right and plot_up must not be parallel.")
    up = up / np.linalg.norm(up)
    toward = np.cross(right, up)          # the side that faces the viewer
    center = np.asarray(center, dtype=float)

    height = 0.35 * width
    axis_r = 0.006 * width
    dot_r = 0.022 * width * float(dot_scale)
    span = max(float(frames) - 1.0, 1.0)

    def point(fr, delay):
        x = ((fr - 1.0) / span - 0.5) * width
        y = float(np.clip(delay / ymax_frames, -1.0, 1.0)) * height / 2.0
        return center + right * x + up * y

    # Dark backing panel, so the plot reads against any background.
    pad = 0.06 * width
    corners = [center + right * sx * (width / 2.0 + pad)
               + up * sy * (height / 2.0 + pad) - toward * 0.02 * width
               for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    pm = bpy.data.meshes.new(f"{name}_plot_panel_mesh")
    pm.from_pydata([tuple(float(c) for c in v) for v in corners], [], [(0, 1, 2, 3)])
    pm.update()
    pm.materials.append(make_material(f"{name}_plot_panel", "#0b0d14",
                                      emission=0.0, roughness=1.0))
    panel = bpy.data.objects.new(f"{name}_plot_panel", pm)
    coll.objects.link(panel)

    # Axes: the zero line, the vertical axis, and ticks at the top and bottom.
    axis_mat = make_material(f"{name}_plot_axis", "#e0e0e0", emission=1.0, roughness=1.0)
    left = center - right * width / 2.0
    tick_len = 0.03 * width
    parts = [("zero", left, right, width),
             ("axis", left - up * height / 2.0, up, height),
             ("tick_lo", left - right * tick_len / 2.0 - up * height / 2.0, right, tick_len),
             ("tick_hi", left - right * tick_len / 2.0 + up * height / 2.0, right, tick_len)]
    for label, start, direction, length in parts:
        mesh = _tube_mesh(f"{name}_plot_{label}_mesh", length, axis_r)
        mesh.materials.append(axis_mat)
        obj = bpy.data.objects.new(f"{name}_plot_{label}", mesh)
        coll.objects.link(obj)
        obj.location = tuple(float(c) for c in start)
        obj.rotation_euler = _euler_pointing(direction)

    # The faint continuous curve (a thin ribbon).
    if curve is not None and len(curve[0]) > 1:
        cf, cd = curve
        rw = 0.003 * width
        verts = []
        for fr, dl in zip(cf, cd):
            pnt = point(float(fr), float(dl)) - toward * 0.005 * width
            verts.append(tuple(float(c) for c in pnt + up * rw))
            verts.append(tuple(float(c) for c in pnt - up * rw))
        faces = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(cf) - 1)]
        cm = bpy.data.meshes.new(f"{name}_plot_curve_mesh")
        cm.from_pydata(verts, [], faces)
        cm.update()
        cm.materials.append(make_material(f"{name}_plot_curve", color,
                                          emission=0.5, roughness=1.0))
        cobj = bpy.data.objects.new(f"{name}_plot_curve", cm)
        coll.objects.link(cobj)

    # One dot per pulse, appearing at its arrival frame.
    dot_mesh = _uv_sphere_mesh(f"{name}_plot_dot_mesh", dot_r, u=12, v=6)
    dot_mesh.materials.append(make_material(f"{name}_plot_dot", color,
                                            emission=5.0, roughness=0.5))
    n_dots = 0
    for k, (fa, delay) in enumerate(pts):
        if fa < 1.0 or fa > frames:
            continue
        pos = point(float(fa), float(delay)) + toward * 0.005 * width
        obj = bpy.data.objects.new(f"{name}_plot_dot_{k}", dot_mesh)
        coll.objects.link(obj)
        obj.location = tuple(float(c) for c in pos)
        obj.scale = (0.0, 0.0, 0.0)
        obj.keyframe_insert(data_path="scale", frame=float(fa) - 0.5)
        obj.scale = (1.0, 1.0, 1.0)
        obj.keyframe_insert(data_path="scale", frame=float(fa))
        _set_linear_interpolation(obj)
        n_dots += 1
    return n_dots


def animate_pta(n_pulsars: int = 5,
                positions=None,
                distance: float = 20.0,
                seed: int = None,
                observer_position=(0.0, 0.0, 0.0),
                observer_size: float = None,
                observer_color="#3377ff",
                observer_texture=None,
                pulsar_radius: float = None,
                period_frames=30.0,
                vary_periods: bool = True,
                beam_tilt_deg: float = 40.0,
                beam_width_deg: float = 6.0,
                beam_length: float = None,
                travel_frames: float = 60.0,
                signal_style: str = "spikes",
                show_lines: bool = None,
                spike_height: float = None,
                line_radius: float = None,
                packet_size: float = None,
                flash_frames: float = 3.0,
                flash_gain: float = 1.0,
                pulsar_colors=None,
                link_binary: bool = True,
                face_view="iso",
                gw_shift_frames: float = None,
                plot_pulsar=None,
                plot_position=None,
                plot_width: float = None,
                plot_right=(1.0, 0.0, 0.0),
                plot_up=(0.0, 0.0, 1.0),
                plot_color=None,
                plot_curve: bool = True,
                plot_dot_scale: float = 1.0,
                save_residuals=None,
                shift_mode: str = "at_pulsar",
                frames: int = None,
                max_packets: int = 1500,
                replace: bool = True,
                name: str = "gwbpy_pta"):
    """
    Pulsar timing array scene: pulsars around one observer.

    Each pulsar spins, with its beams aimed so that one sweeps across the
    observer every rotation. When a beam points at the observer, a signal
    leaves the pulsar, travels to the observer in a straight line, and
    disappears into it. Distant pulsars take longer: the speed is set so
    that the farthest pulsar's signals take travel_frames frames.

    Gravitational wave: if a circular binary (animate_binary_physical with
    inspiral=False) is in the scene, its wave shifts when each signal
    arrives, so the spacing between successive signals oscillates. The
    pulsars do not move: the standard formulas (TT gauge) put the effect in
    the light travel time, which is what a timing array measures. The
    binary sits at its center (the origin unless center was set) with its orbit axis along +z; the wave
    travels from there toward the observer, so the observer's position
    sets the inclination (the observer must not be at the binary's
    center). The shifts follow the real geometry (each pulsar's response
    depends on its direction relative to the wave) but are greatly
    EXAGGERATED: the largest is gw_shift_frames frames, where real timing
    residuals are far smaller than those shown. The formulas assume the
    binary is far from the array (a note is printed if it is not), and the
    light travel time from the binary to the observer is ignored. For the
    effect to be visible, the GW period (half the binary's orbital period)
    should span several pulses; the console says how many.

    signal_style chooses how a signal looks: "spikes" (default) draws a
    thin line from each pulsar to the observer with spikes traveling along
    it, like the pulse trains in PTA graphics; "packets" draws glowing
    spheres (no line unless show_lines=True). The spikes are uniform and
    stylized, not real pulse profiles.

    Random choices (positions, spin periods, starting phases, which way
    each spin axis leans) come from `seed`, so a scene can be reproduced.

    NOT TO SCALE: spin periods, light travel times and distances are
    cartoons. Everything is created in a collection named after
    `name`, with one child collection per pulsar and one for the signals.

    Parameters
    ----------
    n_pulsars : int
        Number of pulsars (ignored if positions is given).
    positions : sequence of (x, y, z), optional
        Pulsar locations in Blender units. Otherwise random directions at
        distances between 0.6 and 1.2 times `distance`.
    distance : float
        Typical pulsar distance from the observer.
    seed : int, optional
        Seed for the random choices. By default a new seed is drawn on every
        call and printed, so the layout differs each time; pass that number
        to reproduce a scene.
    observer_position : tuple
        Observer location (the "Earth" of the scene).
    observer_size, pulsar_radius : float, optional
        Sphere radii in Blender units (defaults: pulsar 4% of the median
        distance, observer twice that).
    observer_color : tuple or str
        Observer color (used when no texture is given).
    observer_texture : str, optional
        An equirectangular image wrapped around the observer, such as an
        Earth map: "earth" for the bundled NASA image (credits in the
        README), or the path to your own image file. The north pole is +z
        and the prime meridian faces +x. The image is packed into the .blend
        file. The observer does not rotate. Shows in Material Preview or
        renders.
    period_frames : float or sequence
        Frames per rotation. A single number is a base value that is
        randomized per pulsar by a factor of 0.75 to 1.35 if vary_periods
        is True; a sequence gives one value per pulsar.
    vary_periods : bool
        Randomize the spin periods (see above).
    beam_tilt_deg, beam_width_deg : float
        Beam geometry, as in animate_pulsar(). With a tilt of 0 the beams
        never sweep and no signals are made.
    beam_length : float, optional
        Beam length (default 6 pulsar radii).
    travel_frames : float
        Frames the farthest pulsar's signals take to reach the observer.
    signal_style : str
        "spikes" or "packets" (see above).
    show_lines : bool, optional
        Draw the baseline from each pulsar to the observer (default: True
        for spikes, False for packets).
    spike_height : float, optional
        Spike height (default 1.5 pulsar radii).
    line_radius : float, optional
        Baseline thickness (default 5% of the pulsar radius).
    packet_size : float, optional
        Packet radius (default 40% of the pulsar radius).
    flash_frames : float
        Half-width of the observer flash, in frames.
    flash_gain : float
        Observer size multiplier at the peak of a flash. The default 1.0
        means no flashing, because a PTA has pulses almost constantly; try
        1.3 to 1.6 to turn it on.
    pulsar_colors : tuple, str or sequence, optional
        One color for all, or a list cycled over the pulsars. Default: a
        palette. Star, beams and signals share a pulsar's color.
    link_binary : bool
        Apply the gravitational wave of a circular binary in the scene, if
        there is one. With False, or with no binary, the pulses are steady.
    face_view : str, tuple or None
        Direction toward the viewer, used to orient the spin axes. A beam can
        only sweep across the observer if the spin axis stays at the beam tilt
        from the line to the observer, but the axis may turn around that line;
        with face_view set, each pulsar takes the turn that points its spin
        axis closest to the viewer, so the beams sweep face-on. A view name as
        in frame_scene() ("iso", the default, "front", "top", ...), a direction
        (x, y, z) from the scene toward the camera, or None for random turns.
    gw_shift_frames : float, optional
        The largest arrival-time shift shown, in frames (default: a quarter
        of the median spin period). It is limited to half the shortest
        travel time, and lowered if pulses would overtake each other.
    plot_pulsar : int, optional
        Index (0-based) of a pulsar whose timing residuals are drawn as a
        plot: one dot per pulse, appearing at its arrival frame, at a
        height equal to that pulse's delay (up means later). Needs a
        linked gravitational wave. The vertical scale is in frames and
        EXAGGERATED; the console prints it.
    plot_position : tuple, optional
        Plot center (default: below the observer, 1.4 times the farthest
        pulsar distance along -z).
    plot_width : float, optional
        Plot width (default 0.8 times the farthest pulsar distance); the
        height is 35% of the width.
    plot_right, plot_up : tuple
        Directions of the plot's time axis and vertical axis (default +x
        and +z, which faces the front view, numpad 1).
    plot_color : tuple or str, optional
        Color of the plot's dots and curve (default: the plotted pulsar's
        color).
    plot_curve : bool
        Draw a faint continuous curve of the delay behind the dots (the
        dots are samples of it).
    plot_dot_scale : float
        Multiplies the size of the plot's dots.
    save_residuals : str, optional
        Path of a CSV file to write: one row per pulse with the pulsar
        index, emit frame, arrival frame and delay (in frames, exaggerated;
        zero is the steady schedule). The same arrays are returned as a
        dict whether or not a file is written.
    shift_mode : str
        "in_flight": pulses leave on the steady spin schedule,
        in step with the beams, and each takes a slightly different time
        to arrive, so the spacing changes along the path. "at_pulsar" (default):
        pulses leave already unevenly spaced and travel at constant speed,
        so the spacing pattern slides along the line unchanged. Arrival
        times at the observer are identical in both. Positions in flight
        are a cartoon either way, and "at_pulsar" lets each pulse leave up
        to the shift away from the moment its beam points at the observer.
    frames : int, optional
        Clip length. Default: the scene's end frame when linked to a
        binary, otherwise 300. Sets the scene's end frame.
    max_packets : int
        Refuse to run if the scene would need more signals than this.
    replace : bool
        Remove the previous scene with this name first.
    name : str
        Collection name and prefix.
    """
    if bpy is None:
        raise RuntimeError("animate_pta() must be called from inside Blender.")
    if travel_frames <= 0:
        raise ValueError("travel_frames must be positive.")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string.")
    style = str(signal_style).strip().lower()
    if style not in ("spikes", "packets"):
        raise ValueError("signal_style must be 'spikes' or 'packets'.")
    mode_s = str(shift_mode).strip().lower().replace("-", "_")
    if mode_s not in ("in_flight", "at_pulsar"):
        raise ValueError("shift_mode must be 'in_flight' or 'at_pulsar'.")
    shift_mode = mode_s
    if show_lines is None:
        show_lines = (style == "spikes")
    if not replace and name in bpy.data.collections:
        raise ValueError(
            f"A PTA scene called {name!r} already exists. Give this one a "
            f"different name, or use replace=True to replace it.")

    obs_pos = np.array(observer_position, dtype=float)
    if obs_pos.shape != (3,):
        raise ValueError("observer_position must be three numbers.")

    seed_was_none = seed is None
    if seed_was_none:
        seed = int(np.random.SeedSequence().entropy % (2 ** 31))
    seed = int(seed)
    seed_note = f" (random; pass seed={seed} to reproduce)" if seed_was_none else ""
    rng = np.random.default_rng(seed)
    if positions is None:
        n = int(n_pulsars)
        if n < 1:
            raise ValueError("n_pulsars must be at least 1.")
        z = rng.uniform(-1.0, 1.0, n)
        az = rng.uniform(0.0, 2.0 * np.pi, n)
        rr = distance * rng.uniform(0.6, 1.2, n)
        s_xy = np.sqrt(1.0 - z ** 2)
        pos = obs_pos + np.stack([rr * s_xy * np.cos(az), rr * s_xy * np.sin(az), rr * z], axis=1)
    else:
        pos = np.array(positions, dtype=float).reshape(-1, 3)
        n = len(pos)
        if n < 1:
            raise ValueError("positions is empty.")
    dists = np.linalg.norm(pos - obs_pos, axis=1)

    if np.ndim(period_frames) == 0:
        base = np.full(n, float(period_frames))
        factors = rng.uniform(0.75, 1.35, n)
        periods = base * factors if vary_periods else base
    else:
        periods = np.array(period_frames, dtype=float)
        if len(periods) != n:
            raise ValueError(f"period_frames has {len(periods)} values for {n} pulsars.")
    if np.any(periods <= 0):
        raise ValueError("period_frames must be positive.")
    phases = rng.uniform(0.0, 360.0, n)
    gammas = rng.uniform(0.0, 360.0, n)
    if face_view is not None:
        v_view = _view_direction(face_view)
        zeta_f = np.radians(beam_tilt_deg)
        grid_g = np.linspace(0.0, 2.0 * np.pi, 361)[:-1]
        for i in range(n):
            d_i = obs_pos - pos[i]
            best = max(range(len(grid_g)),
                       key=lambda k: float(_aim_frame(d_i, zeta_f, grid_g[k])[2] @ v_view))
            gammas[i] = np.degrees(grid_g[best])

    med = float(np.median(dists))
    if pulsar_radius is None:
        pulsar_radius = 0.04 * med
    if observer_size is None:
        observer_size = 2.0 * pulsar_radius
    if packet_size is None:
        packet_size = 0.4 * pulsar_radius
    if spike_height is None:
        spike_height = 1.5 * pulsar_radius
    if line_radius is None:
        line_radius = 0.05 * pulsar_radius
    if beam_length is None:
        beam_length = 6.0 * pulsar_radius
    if np.any(dists <= pulsar_radius + observer_size):
        raise ValueError("A pulsar is too close to the observer for these sizes; "
                         "move it away or reduce pulsar_radius and observer_size.")

    speed = float(dists.max()) / float(travel_frames)
    travel = dists / speed

    scene = bpy.context.scene

    # The gravitational wave of a circular binary in the scene, if any.
    gw_on = False
    gw_amp = 0.0
    shift_peak = 0.0
    binary = None
    if link_binary:
        binary, why = _find_circular_binary()
        if binary is None:
            print(f"[gwbpy] NOTE: no gravitational wave acts on the pulses ({why}).")
    if binary is not None:
        P_orb = float(binary["gwbpy_period_frames"])
        bc = np.array([float(c) for c in binary.get("gwbpy_center", (0.0, 0.0, 0.0))])
        w_vec = obs_pos - bc             # the wave travels from the binary to the observer
        src_dist = float(np.linalg.norm(w_vec))
        if src_dist < 1e-6:
            raise ValueError(
                "A circular binary is in the scene, but the observer "
                "is at the same place, so the direction of the wave is undefined. "
                "Move the binary with center=(x, y, z) in animate_binary_physical, for example "
                "center=(0, 0, -100) for a face-on view from the observer, or use link_binary=False "
                "for a scene without a gravitational wave.")
        omega_hat = w_vec / src_dist
        p_hats = (pos - obs_pos) / dists[:, None]
        requested = (0.25 * float(np.median(periods)) if gw_shift_frames is None
                     else float(gw_shift_frames))
        if requested <= 0:
            raise ValueError("gw_shift_frames must be positive.")
        target = min(requested, 0.5 * float(travel.min()))
        gw_amp, peaks, reduced = gwwave.delay_scale(p_hats, travel, omega_hat, P_orb, target)
        if gw_amp <= 0.0:
            print("[gwbpy] WARNING: every pulsar is in a direction the wave does not "
                  "affect, so there is no timing shift.")
        else:
            gw_on = True
            shift_peak = float(peaks.max())

    if frames is None:
        frames = int(scene.frame_end) if binary is not None else 300
    frames = int(frames)
    if frames < 2:
        raise ValueError("frames must be at least 2.")
    scene.frame_start = 1
    scene.frame_end = frames

    est = float(np.sum((frames + travel) / periods))
    if est > max_packets:
        raise ValueError(
            f"This scene needs about {est:.0f} signals, more than max_packets="
            f"{max_packets}. Use fewer pulsars, a larger period_frames or fewer "
            f"frames, or raise max_packets.")

    cols = _color_list(pulsar_colors, n)
    for c in cols:
        rgba(c)
    rgba(observer_color)
    tex_path = None if observer_texture is None else _texture_path(observer_texture)

    print(f"[gwbpy] PTA '{name}': {n} pulsars, distances "
          f"{dists.min():.3g} to {dists.max():.3g} units, spin periods "
          f"{periods.min():.1f} to {periods.max():.1f} frames, seed {seed}{seed_note}, "
          f"signals drawn as {style}.")
    print(f"[gwbpy] Signals travel at {speed:.3g} units per frame "
          f"({travel.min():.0f} to {travel.max():.0f} frames to arrive). "
          f"NOT TO SCALE: spin periods, travel times and distances are cartoons.")
    if beam_tilt_deg == 0:
        print("[gwbpy] WARNING: beam_tilt_deg = 0 means the beams never sweep, "
              "so no signals will be made.")

    if gw_on:
        gw_period = P_orb / 2.0
        ppc = gw_period / periods
        print(f"[gwbpy] Linked to the circular binary at ({bc[0]:g}, {bc[1]:g}, {bc[2]:g}): the wave travels "
              f"toward the observer along ({omega_hat[0]:.2f}, {omega_hat[1]:.2f}, "
              f"{omega_hat[2]:.2f}), inclination {gwwave.inclination_deg(omega_hat):.0f} deg, "
              f"one GW cycle every {gw_period:g} frames.")
        print(f"[gwbpy] Pulses per GW cycle: {ppc.min():.1f} to {ppc.max():.1f}. "
              f"Peak arrival shift per pulsar (frames): "
              + ", ".join(f"{v:.2f}" for v in peaks) + ".")
        _tt = np.linspace(0.0, P_orb / 2.0, 721)
        _dd = gwwave.timing_delay(_tt, p_hats, travel, omega_hat, P_orb, gw_amp)
        _mod = np.abs(np.gradient(_dd, _tt, axis=1)).max(axis=1)
        print("[gwbpy] Spacing between successive pulses varies by up to "
              + ", ".join(f"{100 * v:.0f}%" for v in _mod)
              + " of the spin period, per pulsar (hard to see below about 20%).")
        print("[gwbpy] The shifts are greatly EXAGGERATED (real timing residuals are "
              "far smaller than those shown); their relative sizes follow the "
              "real geometry. The pulsars themselves do not move.")
        if float(np.median(ppc)) < 3.0:
            print(f"[gwbpy] WARNING: fewer than 3 pulses per GW cycle, so the "
                  f"oscillation will be hard to see. Give the binary a longer "
                  f"period_frames (for example {int(round(6 * float(np.median(periods)) * 2))}) "
                  f"or use faster pulsars (smaller period_frames).")
        if gw_shift_frames is not None and target < float(gw_shift_frames) - 1e-9:
            print(f"[gwbpy] NOTE: gw_shift_frames was limited to {target:.2f} frames "
                  f"(half the shortest travel time).")
        if reduced:
            print("[gwbpy] NOTE: the shift was lowered so that pulses never overtake "
                  "each other; use a longer binary period_frames for larger shifts.")
        if src_dist < 3.0 * float(dists.max()):
            print(f"[gwbpy] NOTE: the binary is only {src_dist / float(dists.max()):.1f} "
                  f"array radii away; the formulas assume a distant source (a plane "
                  f"wave), so move the observer farther from the origin.")
        if frames < 2.0 * gw_period:
            print(f"[gwbpy] NOTE: the clip ({frames} frames) is shorter than two GW "
                  f"cycles ({2 * gw_period:g} frames).")

    if replace:
        _remove_old_pta(name)

    coll = bpy.data.collections.new(name)
    scene.collection.children.link(coll)

    # The observer.
    if tex_path is None:
        obs_mat = make_material(f"{name}_observer", observer_color, emission=1.0, roughness=0.5)
        obs_mesh = _uv_sphere_mesh(f"{name}_observer_mesh", observer_size)
    else:
        obs_mat = make_texture_material(f"{name}_observer", tex_path, emission=0.5)
        obs_mesh = _earth_sphere_mesh(f"{name}_observer_mesh", observer_size)
    obs_mesh.materials.append(obs_mat)
    obs = bpy.data.objects.new(f"{name}_observer", obs_mesh)
    coll.objects.link(obs)
    obs.location = tuple(float(c) for c in obs_pos)

    # The pulsars, each aimed at the observer.
    infos = []
    for i in range(n):
        info = {}
        animate_pulsar(radius=pulsar_radius, period_frames=float(periods[i]),
                       frames=frames, beam_tilt_deg=beam_tilt_deg,
                       beam_width_deg=beam_width_deg, beam_length=beam_length,
                       center=tuple(float(c) for c in pos[i]), show_observer=False,
                       observer=tuple(float(c) for c in obs_pos),
                       spin_azimuth_deg=float(gammas[i]), phase_deg=float(phases[i]),
                       star_color=cols[i], beam_color=cols[i], glow_strength=3.0,
                       verbose=False, replace=False, name=f"{name}_psr{i}",
                       _parent=coll,
                       _lead_frames=float(travel[i]) + 1.0 + shift_peak, _info=info)
        infos.append(info)

    total = sum(len(info["pulse_frames"]) for info in infos)
    if total > max_packets:
        _remove_old_pta(name)
        raise ValueError(f"This scene needs {total} signals, more than max_packets="
                         f"{max_packets}. Nothing was created.")

    # The signals (and their baselines).
    pcoll = bpy.data.collections.new(f"{name}_packets")
    coll.children.link(pcoll)
    arrivals = []
    plot_pts = []
    residual_rows = []
    for i in range(n):
        u = (obs_pos - pos[i]) / dists[i]
        up = np.array([0.0, 0.0, 1.0]) - u[2] * u      # spikes point "up" in the scene
        if np.linalg.norm(up) < 0.2:
            up = np.array([1.0, 0.0, 0.0]) - u[0] * u
        up = up / np.linalg.norm(up)
        # Drawn from the star's surface to the observer's surface. The
        # timing still uses the center-to-center travel time.
        p0 = pos[i] + u * pulsar_radius
        p1 = obs_pos - u * observer_size

        if show_lines:
            seg = float(np.linalg.norm(p1 - p0))
            line_mesh = _tube_mesh(f"{name}_line_mesh_{i}", seg, line_radius)
            line_mesh.materials.append(
                make_material(f"{name}_line_{i}", cols[i], emission=0.8, roughness=1.0))
            line = bpy.data.objects.new(f"{name}_line_{i}", line_mesh)
            pcoll.objects.link(line)
            line.location = tuple(float(c) for c in p0)
            line.rotation_euler = _euler_pointing(u)

        pf = infos[i]["pulse_frames"]
        if not pf:
            continue

        if style == "spikes":
            mesh_i = _cone_mesh(f"{name}_spike_mesh_{i}", spike_height,
                                float(np.arctan(0.12)), segments=6)
            mesh_i.materials.append(
                make_material(f"{name}_spike_{i}", cols[i], emission=4.0, roughness=0.5))
            start = p0 + up * spike_height
            end = p1 + up * spike_height
            rot = _euler_pointing(-up)    # the cone opens toward the baseline
            tag = "spike"
        else:
            mesh_i = _uv_sphere_mesh(f"{name}_packet_mesh_{i}", packet_size, u=12, v=6)
            mesh_i.materials.append(
                make_material(f"{name}_packet_{i}", cols[i], emission=4.0, roughness=0.5))
            start, end, rot, tag = pos[i], obs_pos, None, "packet"
        start = tuple(float(c) for c in start)
        end = tuple(float(c) for c in end)

        # Arrival frames: steady, or shifted by the gravitational wave.
        fe_arr = np.array(pf, dtype=float)
        if gw_on:
            fa_arr = gwwave.arrival_frames(fe_arr, p_hats[i], float(travel[i]),
                                           omega_hat, P_orb, gw_amp)
        else:
            fa_arr = fe_arr + float(travel[i])

        for k, fe in enumerate(pf):
            fa = float(fa_arr[k])
            residual_rows.append((i, float(pf[k]), fa, fa - (float(pf[k]) + float(travel[i]))))
            if plot_pulsar is not None and i == int(plot_pulsar):
                plot_pts.append((fa, fa - (float(pf[k]) + float(travel[i]))))
            if shift_mode == "at_pulsar":
                fe = fa - float(travel[i])
            obj = bpy.data.objects.new(f"{name}_{tag}_{i}_{k}", mesh_i)
            pcoll.objects.link(obj)
            if rot is not None:
                obj.rotation_euler = rot
            obj.location = start
            obj.scale = (0.0, 0.0, 0.0)
            obj.keyframe_insert(data_path="scale", frame=fe - 0.5)
            obj.scale = (1.0, 1.0, 1.0)
            obj.keyframe_insert(data_path="scale", frame=fe)
            obj.keyframe_insert(data_path="location", frame=fe)
            obj.location = end
            obj.keyframe_insert(data_path="location", frame=fa)
            obj.keyframe_insert(data_path="scale", frame=fa)
            obj.scale = (0.0, 0.0, 0.0)
            obj.keyframe_insert(data_path="scale", frame=fa + 0.5)
            _set_linear_interpolation(obj)
            arrivals.append(fa)

    # Optional residual plot for one pulsar.
    if plot_pulsar is not None:
        pidx = int(plot_pulsar)
        if not 0 <= pidx < n:
            raise ValueError(f"plot_pulsar must be between 0 and {n - 1}.")
        if not gw_on:
            print("[gwbpy] NOTE: no residual plot, because no gravitational wave "
                  "acts on the pulses.")
        elif not plot_pts:
            print(f"[gwbpy] NOTE: pulsar {pidx} emits no pulses, so there is "
                  f"nothing to plot.")
        else:
            wdt = float(plot_width) if plot_width is not None else 0.8 * float(dists.max())
            if plot_position is None:
                ppos = obs_pos + np.array([0.0, 0.0, -1.4 * float(dists.max())])
            else:
                ppos = np.array(plot_position, dtype=float)
            ymax = 1.25 * max(float(peaks[pidx]), 1e-9)
            plcoll = bpy.data.collections.new(f"{name}_plot")
            coll.children.link(plcoll)
            curve = None
            if plot_curve:
                cf = np.linspace(1.0, float(frames), 600)
                cd = gwwave.timing_delay(cf, p_hats[pidx:pidx + 1], float(travel[pidx]),
                                         omega_hat, P_orb, gw_amp)[0]
                curve = (cf, cd)
            pcol = plot_color if plot_color is not None else cols[pidx]
            rgba(pcol)
            n_dots = _draw_residual_plot(plcoll, name, plot_pts, ymax, frames, ppos,
                                         plot_right, plot_up, wdt, pcol, curve=curve,
                                         dot_scale=plot_dot_scale)
            print(f"[gwbpy] Residual plot for pulsar {pidx}: {n_dots} dots, time "
                  f"axis frames 1 to {frames}, vertical axis +-{ymax:.1f} frames "
                  f"(this pulsar's peak delay is {float(peaks[pidx]):.2f} frames; "
                  f"up means later). EXAGGERATED: real residuals are far smaller than those shown.")
            if float(peaks[pidx]) < 1e-6:
                print(f"[gwbpy] NOTE: pulsar {pidx} barely responds to this wave "
                      f"(its direction is almost along the line to the source), so "
                      f"its plot is flat. Try another plot_pulsar.")

    # Optionally, the observer flashes on each arrival.
    if arrivals and flash_gain != 1.0:
        arr = np.array(arrivals)
        fw = float(flash_frames)
        pts = {1.0, float(frames)}
        for a in arr:
            for p in (a - fw, a, a + fw):
                if 1.0 <= p <= frames:
                    pts.add(float(p))
        for f in sorted(pts):
            env = float(np.max(np.clip(1.0 - np.abs(f - arr) / fw, 0.0, None)))
            s = 1.0 + (float(flash_gain) - 1.0) * env
            obs.scale = (s, s, s)
            obs.keyframe_insert(data_path="scale", frame=f)
        _set_linear_interpolation(obs)
    elif not arrivals:
        print("[gwbpy] NOTE: no pulses were emitted, so nothing travels to the observer.")

    scene.frame_set(1)
    per = ", ".join(f"{len(info['pulse_frames'])}" for info in infos)
    print(f"[gwbpy] animate_pta complete: {total} {style} (per pulsar: {per}), "
          f"{frames} frames, collection '{coll.name}'"
          + (", gravitational wave applied." if gw_on else "."))
    _cf = np.linspace(1.0, float(frames), 600)
    if gw_on:
        _cd = gwwave.timing_delay(_cf, p_hats, travel, omega_hat, P_orb, gw_amp)
    else:
        _cd = np.zeros((n, len(_cf)))
    results = {
        "pulsar": np.array([r[0] for r in residual_rows], dtype=int),
        "emit_frame": np.array([r[1] for r in residual_rows]),
        "arrival_frame": np.array([r[2] for r in residual_rows]),
        "delay_frames": np.array([r[3] for r in residual_rows]),
        "curve_frame": _cf,
        "curve_delay": _cd,
        "colors": list(cols),
        "frames": int(frames),
        "gw": bool(gw_on),
        "name": name,
    }
    if save_residuals is not None:
        import csv
        with open(save_residuals, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["pulsar", "emit_frame", "arrival_frame", "delay_frames"])
            for r in residual_rows:
                writer.writerow([r[0], f"{r[1]:.6f}", f"{r[2]:.6f}", f"{r[3]:.6f}"])
        print(f"[gwbpy] Saved {len(residual_rows)} pulse timings to {save_residuals} "
              f"(delays in frames, exaggerated; zero is the steady schedule).")
    return results
