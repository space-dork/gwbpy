"""
gwbpy.spacetime

A rubber-sheet picture of a circular or inspiralling binary: a flat grid
sheet in the orbital plane with a dent under each body (and optionally
under other masses) and ripples spreading out from the binary.

What is physics and what is picture:

- The ripple pattern comes from the same strain as the polarization ring
  and the pulsar timing array (see gwbpy.gwwave). For a point at distance
  rho and azimuth phi from the binary in the orbital plane, the field is
      -amp(t - rho/c) cos(2 (Phi(t - rho/c) - phi)) / sqrt(1 + (rho/core)^2)
  which is twice the plus polarization seen by an observer in the orbital
  plane (for an in-plane direction cos(iota) = 0, so there is no cross
  polarization). It gives a two-armed spiral, the chirp, and a 1/rho
  falloff. Its height is NOT a physical displacement, and it is greatly
  exaggerated. The wave speed c is a visual choice. The pattern is faded
  out inside the orbit, because the formula describes radiation, which
  has no meaning there.
- The dents are the rubber-sheet analogy and are not spacetime curvature.

The pure-numpy functions at the top can be tested outside Blender
(self_test()).
"""

import numpy as np

try:
    import bpy
except ImportError:
    bpy = None

from . import gwwave
from .animate import _set_linear_interpolation
from .camera import _is_number, _is_point
from .materials import make_material, rgba

CELLS_PER_WAVELENGTH = 7.0   # the automatic wave speed gives the shortest ripples this many cells
TAPER_K0 = 1.0               # radians per cell below which ripples are fully shown
TAPER_K1 = 1.8               # radians per cell above which they have faded out (Nyquist is pi)
EDGE_FADE = 0.25             # fraction of the half-width over which ripples fade at the edge
MIN_CELLS_PER_DENT = 2.5     # a dent is never narrower than this many cells
INNER_FADE_CELLS = 2.0       # the inner fade is at least this many cells wide


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def dent_field(x, y, centers_xy, depths, widths):
    """
    Height (negative is down) of a sum of softened wells, one per center:
    -depth / sqrt(1 + (distance / width)^2). The well is finite at its
    center and has a 1/distance tail, like a ball on a stretched sheet.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.zeros_like(x)
    for (cx, cy), d, a in zip(centers_xy, depths, widths):
        z -= d / np.sqrt(1.0 + ((x - cx) ** 2 + (y - cy) ** 2) / (a * a))
    return z


def ripple_field(rho, phi, t, track, speed, core_radius):
    """
    The dimensionless ripple pattern at distance rho and azimuth phi from the
    binary, at frame t, for a strain track (see gwwave.make_track), before
    the height scale, the taper and the fades are applied. Also returns
    the local wavenumber (radians per unit length). The wave travels outward
    at `speed` (units per frame), so the field is the source's strain at the
    retarded time t - rho / speed.
    """
    rho = np.asarray(rho, dtype=float)
    phi = np.asarray(phi, dtype=float)
    t_ret = (t - rho / speed).ravel()
    amp, ph = gwwave.track_at(track, t_ret)
    _, ph_p = gwwave.track_at(track, t_ret + 0.5)
    _, ph_m = gwwave.track_at(track, t_ret - 0.5)
    amp = amp.reshape(rho.shape)
    ph = ph.reshape(rho.shape)
    k = (2.0 * (ph_p - ph_m)).reshape(rho.shape) / speed
    field = -amp * np.cos(2.0 * (ph - phi)) / np.sqrt(1.0 + (rho / core_radius) ** 2)
    return field, np.abs(k)


def taper(k, cell):
    """1 where ripples are resolved by the grid, fading smoothly to 0 where
    their wavelength approaches the cell size."""
    return 1.0 - _smoothstep((np.asarray(k, dtype=float) * cell - TAPER_K0) / (TAPER_K1 - TAPER_K0))


def edge_fade(x, y, cx, cy, half):
    """1 inside, fading to 0 at the edge of a rectangular sheet centered at
    (cx, cy). `half` is the half-width, or (half_x, half_y)."""
    if np.isscalar(half):
        hx = hy = float(half)
    else:
        hx, hy = float(half[0]), float(half[1])
    u = np.maximum(np.abs(np.asarray(x, dtype=float) - cx) / hx,
                   np.abs(np.asarray(y, dtype=float) - cy) / hy)
    return 1.0 - _smoothstep((u - (1.0 - EDGE_FADE)) / EDGE_FADE)


def inner_fade(rho, r_in, width):
    """0 for rho <= r_in, rising smoothly to 1 at r_in + width."""
    return _smoothstep((np.asarray(rho, dtype=float) - r_in) / width)


def track_rates(track, amp_floor=0.05):
    """(fastest, first) GW angular frequency of a track, in radians per frame.
    The fastest is taken only where the amplitude is above amp_floor of its peak."""
    f, a, p = track["frame"], track["amp"], track["phase"]
    w = 2.0 * np.abs(np.gradient(p, f))
    use = a >= amp_floor * float(np.max(a))
    if not np.any(use):
        use = np.ones(len(a), dtype=bool)
    w_start = 2.0 * abs(p[1] - p[0]) / (f[1] - f[0])
    return float(np.max(w[use])), float(w_start)


def auto_wave_speed(track, cell, cells_per_wavelength=CELLS_PER_WAVELENGTH):
    """Visual wave speed (units per frame) at which the shortest GW wavelength
    carrying real amplitude spans cells_per_wavelength cells."""
    w_max, _ = track_rates(track)
    if w_max <= 0.0:
        raise ValueError("The strain track does not oscillate.")
    return cells_per_wavelength * cell * w_max / (2.0 * np.pi)


def dent_params(radii, masses, cell, dent_depth=None, dent_width=2.0, dent_scale=1.0):
    """
    Depths and widths of the dents. Depth is proportional to mass: the
    heaviest body's depth is dent_depth (default: its drawn radius) times
    dent_scale, and the others follow in proportion to their masses. (For
    black holes, whose drawn radii are proportional to mass, the default
    depths equal the radii.) Width is dent_width times the drawn radius, but
    never below MIN_CELLS_PER_DENT cells. Returns (depths, widths, base_shift,
    widened). base_shift is the height of the flat sheet above the bodies'
    plane: the highest value that keeps every sphere at or above the bottom
    of its own dent. The tightest sphere then rests on its dent bottom and
    the others hover above theirs (a flat sheet cannot seat spheres of
    different sizes in dents proportional to mass).
    """
    radii = np.asarray(radii, dtype=float)
    masses = np.asarray(masses, dtype=float)
    i_max = int(np.argmax(masses))
    d_max = (float(radii[i_max]) if dent_depth is None else float(dent_depth)) * float(dent_scale)
    depths = d_max * masses / masses[i_max]
    widths = np.maximum(dent_width * radii, MIN_CELLS_PER_DENT * cell)
    widened = bool(np.any(widths > dent_width * radii + 1e-12))
    return depths, widths, float(np.min(depths - radii)), widened


def extra_dent_params(radii, masses, overrides, ref_mass, ref_depth, cell, dent_width=2.0):
    """
    Depths and widths for extra dents. Depth is ref_depth * mass / ref_mass
    (the same proportionality as the binary's), unless an explicit depth is
    given for that entry. Width is dent_width times the radius, but never
    below MIN_CELLS_PER_DENT cells.
    """
    radii = np.asarray(radii, dtype=float)
    masses = np.asarray(masses, dtype=float)
    depths = np.array([ov if ov is not None else ref_depth * m / ref_mass
                       for m, ov in zip(masses, overrides)], dtype=float)
    widths = np.maximum(dent_width * radii, MIN_CELLS_PER_DENT * cell)
    return depths, widths


def _is_entry(x):
    """(target, mass) or (target, mass, depth), target an object name, an
    object, or a point (x, y, z)."""
    if not isinstance(x, (tuple, list)) or len(x) not in (2, 3):
        return False
    if not _is_number(x[1]):
        return False
    return isinstance(x[0], str) or _is_point(x[0]) or hasattr(x[0], "matrix_world")


def parse_extra(extra_masses):
    """Validate extra_masses and return a list of (target, mass, depth_or_None)."""
    if extra_masses is None:
        return []
    items = [extra_masses] if _is_entry(extra_masses) else list(extra_masses)
    out = []
    for it in items:
        if not _is_entry(it):
            raise ValueError("Each entry of extra_masses must be (target, mass) or "
                             "(target, mass, depth), where target is an object name, "
                             "an object, or a point (x, y, z).")
        mass = float(it[1])
        if mass <= 0:
            raise ValueError("The mass of an extra dent must be positive (solar masses).")
        depth = None
        if len(it) == 3 and it[2] is not None:
            if not _is_number(it[2]) or it[2] <= 0:
                raise ValueError("The depth of an extra dent must be a positive number.")
            depth = float(it[2])
        out.append((it[0], mass, depth))
    return out


def sheet_cost(nx, ny, n_keys):
    """(vertices, vertex-keys, megabytes of shape-key data) of a sheet."""
    nv = (int(nx) + 1) * (int(ny) + 1)
    return nv, nv * int(n_keys), nv * int(n_keys) * 12 / 1e6


def grid_cells(size, resolution):
    """
    Half-widths (hx, hy), cell counts (nx, ny) and the cell size of a sheet
    with square cells. `size` is one number (a square sheet's half-width) or
    (half_x, half_y); `resolution` is the number of cells along the longer
    side. The half-widths are adjusted slightly so that the cells are
    exactly square.
    """
    if np.isscalar(size):
        hx = hy = float(size)
    else:
        vals = [float(v) for v in size]
        if len(vals) != 2:
            raise ValueError("size must be one number (the half-width of a square "
                             "sheet) or (half_x, half_y).")
        hx, hy = vals
    if hx <= 0 or hy <= 0:
        raise ValueError("size must be positive.")
    cell = 2.0 * max(hx, hy) / float(resolution)
    nx = max(int(round(2.0 * hx / cell)), 4)
    ny = max(int(round(2.0 * hy / cell)), 4)
    return nx * cell / 2.0, ny * cell / 2.0, nx, ny, cell


def grid_vertices(nx, ny, hx, hy, sx, sy):
    """Vertex x and y (flat arrays) and quad faces of an nx by ny sheet
    centered at (sx, sy), faces counterclockwise seen from +z."""
    xs = np.linspace(sx - hx, sx + hx, nx + 1)
    ys = np.linspace(sy - hy, sy + hy, ny + 1)
    gx, gy = np.meshgrid(xs, ys)
    faces = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            faces.append((a, a + 1, a + nx + 2, a + nx + 1))
    return gx.ravel(), gy.ravel(), faces


# --- Blender side -----------------------------------------------------------

def _find_binary():
    b1 = bpy.data.objects.get("gwbpy_body1")
    b2 = bpy.data.objects.get("gwbpy_body2")
    if b1 is None or b2 is None:
        raise ValueError("No binary found. Make one first with animate_binary_physical().")
    mode = b1.get("gwbpy_mode")
    if mode not in ("circular", "inspiral"):
        raise ValueError("The binary in the scene was made with an older version of gwbpy; "
                         "run animate_binary_physical() again.")
    for b in (b1, b2):
        if b.get("gwbpy_mass") is None:
            raise ValueError("The binary does not record its masses; run "
                             "animate_binary_physical() again.")
    return b1, b2, mode


def _binary_track(b1, mode, frames):
    if mode == "circular":
        period = float(b1["gwbpy_period_frames"])
        return gwwave.make_track([1.0, float(frames)], [1.0, 1.0],
                                 [0.0, 2.0 * np.pi * (frames - 1.0) / period], "hold")
    if b1.get("gwbpy_h_frame") is None:
        raise ValueError("This inspiral binary does not carry its strain (it was made with "
                         "an older version); run animate_binary_physical() again.")
    return gwwave.make_track(np.array(list(b1["gwbpy_h_frame"]), dtype=float),
                             np.array(list(b1["gwbpy_h_amp"]), dtype=float),
                             np.array(list(b1["gwbpy_h_phase"]), dtype=float), "zero")


def _sample_positions(scene, objs, frame_list):
    """World positions of the objects at each frame, read from their animation."""
    cur = scene.frame_current
    pos = np.zeros((len(frame_list), len(objs), 3))
    try:
        for i, f in enumerate(frame_list):
            scene.frame_set(int(f))
            bpy.context.view_layer.update()
            for j, o in enumerate(objs):
                pos[i, j] = tuple(o.matrix_world.translation)
    finally:
        scene.frame_set(cur)
    return pos


def _resolve_extra(entries):
    out = []
    for target, mass, depth in entries:
        if _is_point(target):
            out.append({"kind": "point", "point": np.array(target, dtype=float),
                        "mass": mass, "depth": depth,
                        "label": "(%g, %g, %g)" % tuple(float(v) for v in target)})
        else:
            obj = target if hasattr(target, "matrix_world") else bpy.data.objects.get(str(target))
            if obj is None:
                raise ValueError(f"No object called {target!r} was found for extra_masses. "
                                 f"Use an object name, an object, or a point (x, y, z).")
            out.append({"kind": "object", "obj": obj, "mass": mass, "depth": depth,
                        "label": obj.name})
    return out


def _make_sheet_mesh(name, gx, gy, faces, z0):
    verts = np.stack([gx, gy, np.full(gx.shape, z0)], axis=1)
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    mesh.from_pydata(verts.tolist(), [], faces)
    mesh.update()
    try:
        mesh.shade_smooth()
    except Exception:
        pass
    return mesh


def _remove_old_sheet(name):
    coll = bpy.data.collections.get(name)
    if coll is not None:
        for obj in list(coll.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(coll)
    prefix = name + "_"
    for mesh in [m for m in bpy.data.meshes if m.users == 0 and m.name.startswith(prefix)]:
        bpy.data.meshes.remove(mesh)
    for mat in [m for m in bpy.data.materials if m.users == 0 and m.name.startswith(prefix)]:
        bpy.data.materials.remove(mat)


def animate_spacetime(size=None, resolution=80, dents=True, ripples=True,
                      dent_depth=None, dent_width=2.0, dent_scale=1.0, ripple_height=None,
                      ripple_scale=1.0, ripple_inner_radius=None,
                      wave_speed=None, core_radius=None, extra_masses=None,
                      sheet_center=None, sheet_offset=0.0,
                      frames=None, frame_step=1,
                      surface_color="#0b3a66", line_color="#4de3a0",
                      line_thickness=None, max_cost=4000000,
                      replace=True, name="gwbpy_spacetime"):
    """
    A rubber-sheet picture of the binary in the scene: a grid sheet in the
    orbital plane, with a dent under each body (following its motion) and
    ripples spreading out from the binary. It reads the binary made by
    animate_binary_physical(), circular or inspiral; make that first.

    The ripples are the same wave as the polarization ring and the pulsar
    timing array: a two-armed spiral whose amplitude and frequency follow the
    source (the chirp, the merger, the ringdown), fading as 1/distance. The
    wave arrives at each point after the delay distance / wave_speed. The
    HEIGHT of the ripples is a picture of that pattern, not a physical
    displacement, and is exaggerated; the wave speed is a visual choice. The
    pattern is faded out inside the orbit (see ripple_inner_radius). The
    dents are the rubber-sheet analogy, not spacetime curvature: depth is
    proportional to mass, with the heavier body's dent as deep as its drawn
    radius, so a sphere sits in its dent. All sizes are Blender units.

    The sheet lies in the binary's orbital plane. A PTA scene shown on it
    has to be in that plane too (observer at the binary's height); the
    observer then sees the binary edge-on.

    The sheet is animated with one shape key per frame, which is heavy: the
    console prints the cost first, and refuses above max_cost vertex-keys.
    View it in Material Preview.

    A fixed wave speed cannot show both a slow early inspiral and a fast
    merger well, because their wavelengths differ by about ten times. The
    default speed resolves the merger (the shortest ripples span about
    seven grid cells); ripples shorter than the grid can show fade out
    smoothly. The console prints how long a ripple takes to cross the sheet.
    Everything is created in a collection named after `name`.

    Parameters
    ----------
    size : float or (float, float), optional
        Half-width of a square sheet, or (half_x, half_y) of a rectangle
        (default: a square, three times the largest separation of the
        bodies).
    resolution : int
        Cells along the longer side (8 to 300); the cells are square. More
        cells show finer ripples and narrower dents, at a higher cost.
    dents, ripples : bool
        Draw the dents / the ripples (at least one).
    dent_depth : float, optional
        Depth of the heaviest body's dent (default: its drawn radius, which for
        black holes makes every depth equal its sphere's radius). Other dents
        are shallower in proportion to their masses. The flat sheet is placed as
        high as possible with every sphere still at or above the bottom of its
        dent, so a sphere can hover above the bottom of a deeper dent; the
        console says by how much.
    dent_width : float
        Dent softening width, in drawn radii (widened to 2.5 cells if
        narrower).
    dent_scale : float
        Multiplies all dent depths (default 1; the dents stay proportional to
        the masses). Use it to deepen or flatten the whole sheet.
    ripple_height : float, optional
        Height of the ripples where the strain is at its peak, next to the
        binary (default: half the deepest dent).
    ripple_scale : float
        Multiplies the ripple height (default 1; 0 flattens the ripples).
    ripple_inner_radius : float, optional
        Ripples fade to zero inside this distance from the binary's center.
        Default: the bodies' current distance from their center, so the
        hole shrinks as they merge. 0 turns the fade off.
    wave_speed : float, optional
        Visual speed of the ripples, in units per frame (default: chosen as
        described above). Raise it to make ripples cross the sheet sooner;
        the wavelengths grow with it.
    core_radius : float, optional
        The ripple amplitude is flat inside this distance and falls as
        1/distance outside it (default: the largest separation).
    extra_masses : list, optional
        Further dents: (object name or object or point (x, y, z), mass in
        solar masses) or (..., mass, depth). The dent follows the object
        (its x and y, projected onto the sheet). Depth is proportional to
        mass relative to the binary's heaviest body unless you give a depth
        in Blender units (then the mass is only printed). A planet or a
        light star is invisible at its real mass, so give a depth.
    sheet_center : tuple, optional
        (x, y) center of the sheet (default: the binary's center). Use it,
        with a rectangular size, to put the binary near one end.
    sheet_offset : float
        Moves the sheet up (positive) or down.
    frames : int, optional
        Last frame to build (default: the scene's end frame).
    frame_step : int
        Frames between keyframes (default 1). A larger step is cheaper, but
        fast ripples then alias.
    surface_color, line_color : tuple or str
        Colors of the squares and of the grid lines, as (r, g, b) numbers
        from 0 to 1 or a hex string. Both glow.
    line_thickness : float, optional
        Width of the grid lines (default 12% of a cell).
    max_cost : int
        Refuse to run above this many vertex-keys (vertices times keys).
    replace : bool
        Remove the previous sheet with this name first.
    name : str
        Collection name and prefix.

    Returns the sheet object.
    """
    if bpy is None:
        raise RuntimeError("animate_spacetime() must be called from inside Blender.")
    resolution = int(resolution)
    if not 8 <= resolution <= 300:
        raise ValueError("resolution must be between 8 and 300.")
    frame_step = int(frame_step)
    if frame_step < 1:
        raise ValueError("frame_step must be at least 1.")
    if not (dents or ripples):
        raise ValueError("Nothing to draw: set dents or ripples to True.")
    if dent_width <= 0:
        raise ValueError("dent_width must be positive.")
    for label, v in (("ripple_height", ripple_height), ("wave_speed", wave_speed),
                     ("core_radius", core_radius), ("dent_depth", dent_depth),
                     ("line_thickness", line_thickness)):
        if v is not None and v <= 0:
            raise ValueError(f"{label} must be positive.")
    if dent_scale <= 0:
        raise ValueError("dent_scale must be positive.")
    if ripple_scale < 0:
        raise ValueError("ripple_scale must not be negative.")
    if ripple_inner_radius is not None and ripple_inner_radius < 0:
        raise ValueError("ripple_inner_radius must not be negative.")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string.")
    rgba(surface_color)
    rgba(line_color)
    extras = parse_extra(extra_masses)
    scene = bpy.context.scene
    if not replace and name in bpy.data.collections:
        raise ValueError(f"A sheet called {name!r} already exists. Give this one a different "
                         f"name, or use replace=True to replace it.")

    b1, b2, mode = _find_binary()
    frames = int(scene.frame_end) if frames is None else int(frames)
    if frames < 2:
        raise ValueError("frames must be at least 2.")
    frame_list = list(range(1, frames + 1, frame_step))
    if frame_list[-1] != frames:
        frame_list.append(frames)
    n_keys = len(frame_list)

    if extras and not dents:
        print("[gwbpy] NOTE: extra_masses is ignored because dents=False.")
    extras_res = _resolve_extra(extras) if dents else []
    objs = [b1, b2] + [e["obj"] for e in extras_res if e["kind"] == "object"]
    pos_all = _sample_positions(scene, objs, frame_list)
    pos = pos_all[:, :2, :]
    ex_pos = np.zeros((n_keys, len(extras_res), 3))
    k_obj = 2
    for j, e in enumerate(extras_res):
        if e["kind"] == "object":
            ex_pos[:, j, :] = pos_all[:, k_obj, :]
            k_obj += 1
        else:
            ex_pos[:, j, :] = e["point"][None, :]

    masses = np.array([float(b1["gwbpy_mass"]), float(b2["gwbpy_mass"])])
    radii = np.array([max(b1.dimensions) / 2.0, max(b2.dimensions) / 2.0], dtype=float)
    center = np.array([float(c) for c in b1.get("gwbpy_center", (0.0, 0.0, 0.0))])
    cx, cy, cz = (float(c) for c in center)
    sep = np.hypot(pos[:, 0, 0] - pos[:, 1, 0], pos[:, 0, 1] - pos[:, 1, 1])
    sep_max = float(sep.max())
    r_max = float(radii.max())
    r_orb = np.max(np.hypot(pos[:, :, 0] - cx, pos[:, :, 1] - cy), axis=1)

    size_in = size if size is not None else max(3.0 * sep_max, 6.0 * r_max)
    hx, hy, nx, ny, cell = grid_cells(size_in, resolution)
    if sheet_center is None:
        sx, sy = cx, cy
    else:
        sc = np.array(sheet_center, dtype=float).ravel()
        if sc.size not in (2, 3) or not np.all(np.isfinite(sc)):
            raise ValueError("sheet_center must be (x, y).")
        sx, sy = float(sc[0]), float(sc[1])
    u_bin = max(abs(cx - sx) / hx, abs(cy - sy) / hy)
    if u_bin >= 1.0:
        raise ValueError(f"The binary at ({cx:.3g}, {cy:.3g}) is outside the sheet, which spans "
                         f"x from {sx - hx:.3g} to {sx + hx:.3g} and y from {sy - hy:.3g} to "
                         f"{sy + hy:.3g}. Change size or sheet_center.")
    nv, cost, mb = sheet_cost(nx, ny, n_keys)
    if cost > max_cost:
        raise ValueError(
            f"This sheet would need {cost:,} vertex-keys ({nv:,} vertices x {n_keys} keys, "
            f"about {mb:.0f} MB), above max_cost={max_cost:,}. Use a lower resolution, a "
            f"larger frame_step, or a shorter clip, or raise max_cost.")

    track = _binary_track(b1, mode, frames)
    if replace:
        _remove_old_sheet(name)

    core = float(core_radius) if core_radius is not None else max(sep_max, r_max)
    depths, widths, base_shift, widened = dent_params(radii, masses, cell, dent_depth,
                                                      dent_width, dent_scale)
    ex_radii = np.array([max(e["obj"].dimensions) / 2.0 if e["kind"] == "object" else 0.0
                         for e in extras_res], dtype=float)
    ex_depths, ex_widths = extra_dent_params(
        ex_radii, [e["mass"] for e in extras_res], [e["depth"] for e in extras_res],
        float(masses.max()), float(depths.max()), cell, dent_width)
    height = ((float(ripple_height) if ripple_height is not None else 0.5 * float(depths.max()))
              * float(ripple_scale))
    speed = float(wave_speed) if wave_speed is not None else auto_wave_speed(track, cell)
    thick = float(line_thickness) if line_thickness is not None else 0.12 * cell
    z_base = cz + float(sheet_offset) + base_shift

    w_max, w_start = track_rates(track)
    lam_min = speed * 2.0 * np.pi / w_max
    lam_start = speed * 2.0 * np.pi / w_start
    far = max(float(np.hypot(sx + dx - cx, sy + dy - cy))
              for dx in (-hx, hx) for dy in (-hy, hy))
    t_cross = far / speed

    print(f"[gwbpy] Spacetime sheet '{name}' for the {mode} binary "
          f"({masses[0]:g} + {masses[1]:g} Msun): {2 * hx:.3g} x {2 * hy:.3g} units "
          f"({nx} x {ny} cells of {cell:.3g}), centered at ({sx:.3g}, {sy:.3g}), "
          f"{n_keys} keyframes ({nv:,} vertices, about {mb:.0f} MB of shape keys).")
    if dents:
        print(f"[gwbpy] Dents: depths {depths[0]:.3g} / {depths[1]:.3g}, widths "
              f"{widths[0]:.3g} / {widths[1]:.3g} units (rubber-sheet analogy, not "
              f"spacetime curvature).")
        clear = depths - base_shift - radii
        if float(clear.max()) > 0.02 * float(depths.max()):
            hov = " / ".join(f"{c:.3g}" for c in clear)
            print(f"[gwbpy] NOTE: the spheres sit {hov} units above the bottoms of their "
                  f"dents. A flat sheet cannot seat spheres of different sizes in dents "
                  f"proportional to mass: the tightest one rests exactly on its bottom.")
        if widened:
            print(f"[gwbpy] NOTE: a dent was widened to {MIN_CELLS_PER_DENT:g} cells so the grid "
                  f"can show it. A higher resolution, a smaller size or a larger body_scale "
                  f"gives sharper dents.")
        for j, e in enumerate(extras_res):
            share = 100.0 * float(ex_depths[j]) / float(depths.max())
            print(f"[gwbpy] Extra dent under '{e['label']}': mass {e['mass']:g} Msun, depth "
                  f"{ex_depths[j]:.3g} units ({share:.2g}% of the deepest), width "
                  f"{ex_widths[j]:.3g} units"
                  + (" (depth set by you)." if e["depth"] is not None else "."))
            if e["depth"] is None and share < 1.0:
                print(f"[gwbpy] NOTE: at this mass the dent under '{e['label']}' is far too shallow "
                      f"to see. Give an explicit depth as a third item, for example "
                      f"('{e['label']}', {e['mass']:g}, {float(radii.max()):.2g}).")
            xj, yj, zj = ex_pos[:, j, 0], ex_pos[:, j, 1], ex_pos[:, j, 2]
            if ex_radii[j] > 0:
                _above = z_base - float(np.mean(zj))
                print(f"[gwbpy] To rest '{e['label']}' at the bottom of its dent, use a "
                      f"depth of about {_above + float(ex_radii[j]):.3g} (the flat sheet is "
                      f"{_above:.3g} units above its center, plus its radius "
                      f"{float(ex_radii[j]):.3g}).")
            if not np.any((np.abs(xj - sx) <= hx) & (np.abs(yj - sy) <= hy)):
                print(f"[gwbpy] NOTE: '{e['label']}' is never over the sheet, so its dent does "
                      f"not show.")
            dz = float(np.mean(zj)) - z_base
            if abs(dz) > max(4.0 * cell, 2.0 * float(ex_radii[j])):
                print(f"[gwbpy] NOTE: '{e['label']}' is {dz:+.3g} units from the sheet vertically; "
                      f"its dent is placed under its (x, y) on the sheet.")
    if ripples:
        if ripple_inner_radius is None:
            inner_txt = (f"faded out inside the orbit (radius up to {float(r_orb.max()):.3g} units, "
                         f"shrinking as the bodies approach; ripple_inner_radius=0 turns this off)")
        elif ripple_inner_radius == 0:
            inner_txt = "not faded inside the orbit (ripple_inner_radius=0)"
        else:
            inner_txt = f"faded out inside a radius of {float(ripple_inner_radius):.3g} units"
        print(f"[gwbpy] Ripples: height {height:.3g} units next to the binary, flat out to "
              f"{core:.3g} units and falling as 1/distance outside; {inner_txt}; visual wave "
              f"speed {speed:.3g} units per frame "
              f"({'chosen automatically' if wave_speed is None else 'yours'}); wavelength "
              f"{lam_start:.3g} units ({lam_start / cell:.1f} cells) at the start, "
              f"{lam_min:.3g} units ({lam_min / cell:.1f} cells) at the fastest. "
              f"EXAGGERATED and not a physical displacement.")
        print(f"[gwbpy] A ripple takes about {t_cross:.0f} frames to reach the farthest corner "
              f"of the sheet (the clip is {frames} frames).")
        if t_cross > frames:
            print("[gwbpy] NOTE: ripples will not reach the far end of the sheet within the "
                  "clip. Raise wave_speed, or shorten the sheet.")
        if u_bin > 1.0 - EDGE_FADE:
            print("[gwbpy] NOTE: the binary sits in the faded edge zone of the sheet, so "
                  "ripples near it are partly faded. Enlarge size or move sheet_center.")
        if (w_max / speed) * cell > TAPER_K0:
            print(f"[gwbpy] NOTE: at this wave speed the shortest ripples are shorter than the "
                  f"grid can show, so they fade out smoothly. Lower wave_speed to see them.")
        if w_max * frame_step > 0.95 * np.pi:
            print(f"[gwbpy] WARNING: near the fastest part of the signal the ripples change by "
                  f"more than half a cycle between keyframes ({w_max * frame_step / (2 * np.pi):.2f} "
                  f"cycles), so that stretch will alias; motion blur or a smaller frame_step helps.")
    if sep_max < 1e-9:
        print("[gwbpy] NOTE: the bodies are at the same place, so the sheet has one dent.")

    surf = make_material(f"{name}_surface", surface_color, emission=0.35, roughness=0.9, specular=0.0)
    lines = make_material(f"{name}_lines", line_color, emission=2.0, roughness=1.0, specular=0.0)
    gx, gy, faces = grid_vertices(nx, ny, hx, hy, sx, sy)
    mesh = _make_sheet_mesh(name, gx, gy, faces, z_base)
    mesh.materials.append(surf)
    mesh.materials.append(lines)

    coll = bpy.data.collections.new(name)
    scene.collection.children.link(coll)
    obj = bpy.data.objects.new(f"{name}_sheet", mesh)
    coll.objects.link(obj)
    obj.shape_key_add(name="Basis")

    rho = np.hypot(gx - cx, gy - cy)
    phi = np.arctan2(gy - cy, gx - cx)
    fade = edge_fade(gx, gy, sx, sy, (hx, hy))
    cent = np.concatenate([pos[:, :, :2], ex_pos[:, :, :2]], axis=1)
    all_depths = np.concatenate([depths, ex_depths])
    all_widths = np.concatenate([widths, ex_widths])
    for i, fv in enumerate(frame_list):
        z = np.full(gx.shape, z_base)
        if dents:
            centers = [(float(c[0]), float(c[1])) for c in cent[i]]
            z += dent_field(gx, gy, centers, all_depths, all_widths)
        if ripples and height > 0.0:
            fld, k = ripple_field(rho, phi, float(fv), track, speed, core)
            r_in = float(r_orb[i]) if ripple_inner_radius is None else float(ripple_inner_radius)
            if ripple_inner_radius is None or r_in > 0.0:
                fld = fld * inner_fade(rho, r_in, max(INNER_FADE_CELLS * cell, 0.5 * r_in))
            z += height * fld * taper(k, cell) * fade
        co = np.stack([gx, gy, z], axis=1).astype(np.float32).ravel()
        kb = obj.shape_key_add(name=f"f{i:04d}", from_mix=False)
        kb.data.foreach_set("co", co)
        if i > 0:
            kb.value = 0.0
            kb.keyframe_insert("value", frame=float(frame_list[i - 1]))
        kb.value = 1.0
        kb.keyframe_insert("value", frame=float(fv))
        if i < n_keys - 1:
            kb.value = 0.0
            kb.keyframe_insert("value", frame=float(frame_list[i + 1]))
        kb.value = 0.0
    _set_linear_interpolation(obj.data.shape_keys)

    try:
        mod = obj.modifiers.new("gwbpy_wire", 'WIREFRAME')
        mod.thickness = thick
        mod.use_replace = False
        mod.use_boundary = True
        mod.material_offset = 1
    except Exception as e:
        print(f"[gwbpy] WARNING: could not set up the grid lines ({e}); the sheet is "
              f"drawn as a plain surface.")

    scene.frame_set(1)
    print(f"[gwbpy] animate_spacetime complete: collection '{coll.name}'. Look at it in "
          f"Material Preview; gwbpy.frame_scene('spacetime') frames it.")
    return obj


def self_test(verbose=True):
    """
    Checks the sheet mathematics outside Blender, including that the ripples
    agree with the strain used by the ring and the PTA. Returns True if
    everything passes.
    """
    results = []
    rng = np.random.default_rng(3)

    def check(name, ok, detail=""):
        results.append(bool(ok))
        if verbose:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    # 1. Dents: depth at the center, monotone, a sphere fits in its dent, wells add.
    rho = np.linspace(0.0, 10.0, 2001)
    z = dent_field(rho, np.zeros_like(rho), [(0.0, 0.0)], [1.0], [2.0])
    inside = rho < 1.0
    ok = (abs(z[0] + 1.0) < 1e-12 and np.all(np.diff(z) >= -1e-12)
          and np.all(z[inside] <= -np.sqrt(1.0 - rho[inside] ** 2) + 1e-12))
    two = dent_field([0.0], [0.0], [(0.0, 0.0), (0.0, 0.0)], [1.0, 2.0], [1.0, 1.0])
    ok = ok and abs(float(two[0]) + 3.0) < 1e-12
    check("a dent is as deep as its depth at the center, rises monotonically, "
          "holds a sphere of that radius without poking through, and wells add", ok)

    # 2. Dent sizes: depth proportional to mass, width never below 2.5 cells, and the
    # sheet height keeps every sphere at or above its dent bottom.
    d, w, shift, widened = dent_params([4.43, 2.215], [30.0, 15.0], 2.4)
    d2, w2, s2, wd2 = dent_params([4.43, 2.215], [30.0, 15.0], 0.5, dent_depth=6.0)
    d3, _w3, s3, _wd3 = dent_params([4.43, 2.215], [30.0, 15.0], 0.5, dent_depth=6.0,
                                    dent_scale=2.0)
    ok = (np.allclose(d, [4.43, 2.215]) and np.allclose(w, [8.86, 6.0]) and abs(shift) < 1e-9
          and widened and np.allclose(d2, [6.0, 3.0]) and abs(s2 - (3.0 - 2.215)) < 1e-9
          and not wd2 and np.allclose(d3, [12.0, 6.0]) and abs(s3 - (6.0 - 2.215)) < 1e-9)
    check("dent depths are proportional to the masses, scale with dent_scale, narrow dents "
          "are widened to 2.5 cells, and the sheet height is set by the tightest sphere", ok)

    # Two tracks: a steady source and a chirp.
    steady = gwwave.make_track([1.0, 400.0], [1.0, 1.0], [0.0, 2.0 * np.pi * 399.0 / 80.0], "hold")
    frs = np.linspace(1.0, 120.0, 300)
    chirp = gwwave.make_track(frs, 0.3 + 0.7 * (frs - 1.0) / 119.0,
                              12.0 * (1.0 - ((121.0 - frs) / 120.0) ** 0.625), "zero")

    # 3. Ripples travel outward at the wave speed.
    c = 2.0
    rr = np.linspace(0.0, 200.0, 20001)

    def crossings(t):
        f, _ = ripple_field(rr, np.zeros_like(rr), t, steady, c, 1e9)
        s = np.where(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]
        return rr[s] - f[s] * (rr[s + 1] - rr[s]) / (f[s + 1] - f[s])

    c1, c2 = crossings(100.0), crossings(105.0)
    moved = c1 + c * 5.0
    moved = moved[(moved > 1.0) & (moved < 199.0)]
    diffs = [float(np.min(np.abs(c2 - m))) for m in moved]
    check("the zero crossings of the ripples move outward at the wave speed",
          len(moved) >= 3 and max(diffs) < 0.02,
          f"{len(moved)} crossings followed, largest error {max(diffs) if diffs else float('nan'):.1e}")

    # 4. Two-armed spiral: the field repeats every half turn and flips every quarter turn.
    r_ = rng.uniform(0.0, 50.0, 30)
    p_ = rng.uniform(-np.pi, np.pi, 30)
    f0, _ = ripple_field(r_, p_, 80.0, chirp, 1.5, 12.0)
    f1, _ = ripple_field(r_, p_ + np.pi, 80.0, chirp, 1.5, 12.0)
    f2, _ = ripple_field(r_, p_ + np.pi / 2.0, 80.0, chirp, 1.5, 12.0)
    check("the pattern has two arms: it repeats every half turn and flips every quarter turn",
          np.allclose(f0, f1, atol=1e-9) and np.allclose(f2, -f0, atol=1e-9))

    # 5. The ripples agree with the strain used by the ring and the PTA.
    maxd = 0.0
    for _ in range(40):
        r_ = rng.uniform(0.0, 50.0)
        p_ = rng.uniform(-np.pi, np.pi)
        t_ = rng.uniform(20.0, 120.0)
        fld, _k = ripple_field(np.array([r_]), np.array([p_]), t_, chirp, 1.5, 12.0)
        w_ = np.array([np.cos(p_), np.sin(p_), 0.0])
        hp, hx = gwwave.strain_track(t_ - r_ / 1.5, w_, chirp, 1.0)
        want = 2.0 * float(hp[0]) / np.sqrt(1.0 + (r_ / 12.0) ** 2)
        maxd = max(maxd, abs(float(fld[0]) - want), abs(float(hx[0])))
    check("ripples equal twice the in-plane plus strain of gwwave.strain_track, with no cross term",
          maxd < 1e-9, f"largest difference {maxd:.1e}")

    # 6. The automatic wave speed.
    cell = 1.5
    spd_steady = auto_wave_speed(steady, 2.0)
    spd = auto_wave_speed(chirp, cell)
    kmax = 0.0
    for t_ in np.linspace(1.0, 120.0, 200):
        _f, k_ = ripple_field(np.array([0.0]), np.array([0.0]), t_, chirp, spd, 12.0)
        kmax = max(kmax, float(k_[0]))
    want_k = 2.0 * np.pi / CELLS_PER_WAVELENGTH
    ok = (abs(spd_steady - CELLS_PER_WAVELENGTH * 2.0 / 40.0) < 1e-12
          and 0.85 * want_k < kmax * cell < 1.15 * want_k)
    check("the automatic speed gives the shortest ripples about seven cells",
          ok, f"{kmax * cell / want_k:.3f} of the target")

    # 7. Taper and edge fade, for a square and for a rectangular sheet.
    ks = np.array([0.0, 0.4, 1.0, 1.4, 1.8, 3.0]) / 2.0
    tp = taper(ks, 2.0)
    xs = np.linspace(0.0, 10.0, 101)
    ef = edge_fade(xs, np.zeros_like(xs), 0.0, 0.0, 10.0)
    ok = (abs(tp[0] - 1) < 1e-12 and abs(tp[1] - 1) < 1e-12 and abs(tp[2] - 1) < 1e-12
          and 0.0 < tp[3] < 1.0 and abs(tp[4]) < 1e-12 and abs(tp[5]) < 1e-12
          and np.all(np.diff(tp) <= 1e-12)
          and abs(ef[0] - 1) < 1e-12 and abs(ef[70] - 1) < 1e-12 and abs(ef[-1]) < 1e-12
          and np.all(np.diff(ef) <= 1e-12))
    er = edge_fade(np.array([0.0, 9.0, 10.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0, 2.0]),
                   0.0, 0.0, (10.0, 2.0))
    ok = (ok and abs(er[0] - 1) < 1e-12 and 0.0 < er[1] < 1.0 and abs(er[2]) < 1e-12
          and abs(er[3] - 1) < 1e-12 and abs(er[4]) < 1e-12)
    check("the resolution taper and the edge fade (square and rectangular) run smoothly from 1 to 0", ok)

    # 8. Cost.
    nv, cost, mb = sheet_cost(80, 80, 260)
    check("the cost estimate counts vertices and keys",
          nv == 6561 and cost == 6561 * 260 and abs(mb - 20.47) < 0.01, f"{cost:,} vertex-keys")

    # 9. The inner fade: zero inside, one outside, smooth between.
    rr9 = np.linspace(0.0, 10.0, 1001)
    f9 = inner_fade(rr9, 3.0, 2.0)
    ok = (np.allclose(f9[rr9 <= 3.0], 0.0) and np.allclose(f9[rr9 >= 5.0], 1.0)
          and np.all(np.diff(f9) >= -1e-12) and abs(f9[400] - 0.5) < 1e-9)
    check("the inner fade is zero inside the orbit, one beyond it, and smooth between", ok)

    # 10. Rectangular grids: square cells, the right counts and orientation.
    hx, hy, nx, ny, cl = grid_cells((40.0, 12.0), 100)
    hs, hs2, ns, ns2, cs = grid_cells(10.0, 50)
    gxs, gys, fcs = grid_vertices(nx, ny, hx, hy, 15.0, 1.0)
    f0_ = fcs[0]
    ok = (nx == 100 and ny == 30 and abs(cl - 0.8) < 1e-12
          and abs(hx - 40.0) < 1e-9 and abs(hy - 12.0) < 1e-9
          and ns == ns2 == 50 and abs(cs - 0.4) < 1e-12
          and len(gxs) == 101 * 31 and len(fcs) == nx * ny
          and max(max(f) for f in fcs) == len(gxs) - 1
          and abs(gxs.min() - (15.0 - 40.0)) < 1e-9 and abs(gxs.max() - 55.0) < 1e-9
          and abs(gys.min() - (1.0 - 12.0)) < 1e-9 and abs(gys.max() - 13.0) < 1e-9
          and abs((gxs[1] - gxs[0]) - cl) < 1e-9 and abs((gys[nx + 1] - gys[0]) - cl) < 1e-9
          and gxs[f0_[1]] - gxs[f0_[0]] > 0 and gys[f0_[3]] - gys[f0_[0]] > 0)
    try:
        grid_cells((1.0, 2.0, 3.0), 50)
        ok = False
    except ValueError:
        pass
    check("a rectangular sheet has square cells, the right vertex and face counts, and "
          "counterclockwise faces", ok)

    # 11. Extra dents: parsing and sizes.
    got = parse_extra([("A", 1.4), ((1.0, 2.0, 3.0), 2.0, 0.5)])
    one = parse_extra(("B", 3.0))
    ok = (got[0] == ("A", 1.4, None) and got[1] == ((1.0, 2.0, 3.0), 2.0, 0.5)
          and one == [("B", 3.0, None)] and parse_extra(None) == [])
    for bad in ([("A", -1.0)], ["A"], [("A", 1.0, 0.0)], [(1.0, 2.0)]):
        try:
            parse_extra(bad)
            ok = False
        except ValueError:
            pass
    d_ex, w_ex = extra_dent_params([0.0, 1.0, 3.0], [1.5, 3.0, 15.0], [None, 0.7, None],
                                   30.0, 4.0, 0.5, 2.0)
    ok = ok and np.allclose(d_ex, [0.2, 0.7, 2.0]) and np.allclose(w_ex, [1.25, 2.0, 6.0])
    check("extra dents parse, scale with mass unless a depth is given, and are never narrower "
          "than 2.5 cells", ok)

    # 12. For any depth and scale: depths stay proportional to mass, no sphere sinks below
    # its dent bottom, and the tightest one rests exactly on it.
    ok = True
    for _ in range(30):
        radii12 = rng.uniform(0.5, 6.0, 3)
        masses12 = rng.uniform(1.0, 40.0, 3)
        dd12 = rng.uniform(1.0, 20.0)
        sc12 = rng.uniform(0.3, 3.0)
        deps12, _w12, shift12, _wd12 = dent_params(radii12, masses12, 0.5, dent_depth=dd12,
                                                   dent_scale=sc12)
        clear12 = deps12 - shift12 - radii12
        ok = (ok and bool(np.all(clear12 >= -1e-9)) and abs(float(clear12.min())) < 1e-9
              and np.allclose(deps12 / masses12, deps12[0] / masses12[0])
              and abs(float(deps12.max()) - dd12 * sc12) < 1e-9)
    check("for any depth and scale, dents stay proportional to mass, no sphere sinks below its "
          "dent, and the tightest one rests exactly on its bottom", ok)

    if verbose:
        print(f"{sum(results)} of {len(results)} checks passed.")
    return all(results)
