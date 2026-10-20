"""
gwbpy.spacetime

A rubber-sheet picture of a circular or inspiralling binary: a flat grid
sheet in the orbital plane with a dent under each body and ripples
spreading out from the binary.

What is physics and what is picture:

- The ripple pattern comes from the same strain as the polarization ring
  and the pulsar timing array (see gwbpy.gwwave). For a point at distance
  rho and azimuth phi from the binary in the orbital plane, the field is
      -amp(t - rho/c) cos(2 (Phi(t - rho/c) - phi)) / sqrt(1 + (rho/core)^2)
  which is twice the plus polarization seen by an observer in the orbital
  plane (for an in-plane direction cos(iota) = 0, so there is no cross
  polarization). It gives a two-armed spiral, the chirp, and a 1/rho
  falloff. Its height is NOT a physical displacement, and it is hugely
  exaggerated. The wave speed c is a visual choice.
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
from .materials import make_material, rgba

CELLS_PER_WAVELENGTH = 7.0   # the automatic wave speed gives the shortest ripples this many cells
TAPER_K0 = 1.0               # radians per cell below which ripples are fully shown
TAPER_K1 = 1.8               # radians per cell above which they have faded out (Nyquist is pi)
EDGE_FADE = 0.25             # fraction of the half-width over which ripples fade at the edge
MIN_CELLS_PER_DENT = 2.5     # a dent is never narrower than this many cells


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
    the height scale, the taper and the edge fade are applied. Also returns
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
    """1 inside, fading to 0 at the edge of a square sheet of half-width `half`."""
    u = np.maximum(np.abs(np.asarray(x, dtype=float) - cx),
                   np.abs(np.asarray(y, dtype=float) - cy)) / half
    return 1.0 - _smoothstep((u - (1.0 - EDGE_FADE)) / EDGE_FADE)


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


def dent_params(radii, masses, cell, dent_depth=None, dent_width=2.0):
    """
    Depths and widths of the dents. Depth is proportional to mass; the heavier
    body's depth is dent_depth (default: its drawn radius, so that a sphere
    sits in its dent). Width is dent_width times the drawn radius, but never
    below MIN_CELLS_PER_DENT cells. Returns (depths, widths, base_shift,
    widened), where base_shift raises the sheet so that the heavier body
    sits in its dent when dent_depth is not the default.
    """
    radii = np.asarray(radii, dtype=float)
    masses = np.asarray(masses, dtype=float)
    i_max = int(np.argmax(masses))
    d_max = float(radii[i_max]) if dent_depth is None else float(dent_depth)
    depths = d_max * masses / masses[i_max]
    widths = np.maximum(dent_width * radii, MIN_CELLS_PER_DENT * cell)
    widened = bool(np.any(widths > dent_width * radii + 1e-12))
    return depths, widths, d_max - float(radii[i_max]), widened


def sheet_cost(resolution, n_keys):
    """(vertices, vertex-keys, megabytes of shape-key data) of a sheet."""
    nv = (int(resolution) + 1) ** 2
    return nv, nv * int(n_keys), nv * int(n_keys) * 12 / 1e6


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


def _sample_positions(scene, b1, b2, frame_list):
    """World positions of both bodies at each frame, read from their animation."""
    cur = scene.frame_current
    pos = np.zeros((len(frame_list), 2, 3))
    try:
        for i, f in enumerate(frame_list):
            scene.frame_set(int(f))
            bpy.context.view_layer.update()
            pos[i, 0] = tuple(b1.matrix_world.translation)
            pos[i, 1] = tuple(b2.matrix_world.translation)
    finally:
        scene.frame_set(cur)
    return pos


def _grid_mesh(name, n, half, cx, cy, z0):
    xs = np.linspace(cx - half, cx + half, n + 1)
    ys = np.linspace(cy - half, cy + half, n + 1)
    gx, gy = np.meshgrid(xs, ys)
    gx, gy = gx.ravel(), gy.ravel()
    verts = np.stack([gx, gy, np.full(gx.shape, z0)], axis=1)
    faces = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            faces.append((a, a + 1, a + n + 2, a + n + 1))
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    mesh.from_pydata(verts.tolist(), [], faces)
    mesh.update()
    try:
        mesh.shade_smooth()
    except Exception:
        pass
    return gx, gy, mesh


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
                      dent_depth=None, dent_width=2.0, ripple_height=None,
                      wave_speed=None, core_radius=None, sheet_offset=0.0,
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
    dents are the rubber-sheet analogy, not spacetime curvature: depth is
    proportional to mass, with the heavier body's dent as deep as its drawn
    radius, so a sphere sits in its dent. All sizes are Blender units.

    The sheet is animated with one shape key per frame, which is heavy: the
    console prints the cost first, and refuses above max_cost vertex-keys.
    View it in Material Preview.

    A fixed wave speed cannot show both a slow early inspiral and a fast
    merger well, because their wavelengths differ by about ten times. The
    default speed resolves the merger (the shortest ripples span about
    seven grid cells); ripples shorter than the grid can show fade out
    smoothly. Everything is created in a collection named after `name`.

    Parameters
    ----------
    size : float, optional
        Half-width of the square sheet (default: three times the largest
        separation of the bodies).
    resolution : int
        Cells along each side (8 to 300). More cells show finer ripples and
        narrower dents, at a higher cost.
    dents, ripples : bool
        Draw the dents / the ripples (at least one).
    dent_depth : float, optional
        Depth of the heavier body's dent (default: its drawn radius).
    dent_width : float
        Dent softening width, in drawn radii (widened to 2.5 cells if
        narrower).
    ripple_height : float, optional
        Height of the ripples where the strain is at its peak, next to the
        binary (default: half the deepest dent).
    wave_speed : float, optional
        Visual speed of the ripples, in units per frame (default: chosen as
        described above).
    core_radius : float, optional
        The ripple amplitude is flat inside this distance and falls as
        1/distance outside it (default: the largest separation).
    sheet_offset : float
        Moves the sheet up (positive) or down.
    frames : int, optional
        Last frame to build (default: the scene's end frame).
    frame_step : int
        Frames between keyframes (default 1). A larger step is cheaper, but
        fast ripples then alias.
    surface_color, line_color : tuple or str
        Colors as (r, g, b) numbers from 0 to 1 or a hex string. Both glow.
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
    for label, v in (("size", size), ("ripple_height", ripple_height),
                     ("wave_speed", wave_speed), ("core_radius", core_radius),
                     ("dent_depth", dent_depth), ("line_thickness", line_thickness)):
        if v is not None and v <= 0:
            raise ValueError(f"{label} must be positive.")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string.")
    rgba(surface_color)
    rgba(line_color)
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
    nv, cost, mb = sheet_cost(resolution, n_keys)
    if cost > max_cost:
        raise ValueError(
            f"This sheet would need {cost:,} vertex-keys ({nv:,} vertices x {n_keys} keys, "
            f"about {mb:.0f} MB), above max_cost={max_cost:,}. Use a lower resolution, a "
            f"larger frame_step, or a shorter clip, or raise max_cost.")

    track = _binary_track(b1, mode, frames)
    if replace:
        _remove_old_sheet(name)
    pos = _sample_positions(scene, b1, b2, frame_list)

    masses = np.array([float(b1["gwbpy_mass"]), float(b2["gwbpy_mass"])])
    radii = np.array([max(b1.dimensions) / 2.0, max(b2.dimensions) / 2.0], dtype=float)
    center = np.array([float(c) for c in b1.get("gwbpy_center", (0.0, 0.0, 0.0))])
    cx, cy, cz = (float(c) for c in center)
    sep = np.hypot(pos[:, 0, 0] - pos[:, 1, 0], pos[:, 0, 1] - pos[:, 1, 1])
    sep_max = float(sep.max())
    r_max = float(radii.max())

    half = float(size) if size is not None else max(3.0 * sep_max, 6.0 * r_max)
    core = float(core_radius) if core_radius is not None else max(sep_max, r_max)
    cell = 2.0 * half / resolution
    depths, widths, base_shift, widened = dent_params(radii, masses, cell, dent_depth, dent_width)
    height = float(ripple_height) if ripple_height is not None else 0.5 * float(depths.max())
    speed = float(wave_speed) if wave_speed is not None else auto_wave_speed(track, cell)
    thick = float(line_thickness) if line_thickness is not None else 0.12 * cell
    z_base = cz + float(sheet_offset) + base_shift

    w_max, w_start = track_rates(track)
    lam_min = speed * 2.0 * np.pi / w_max
    lam_start = speed * 2.0 * np.pi / w_start
    print(f"[gwbpy] Spacetime sheet '{name}' for the {mode} binary "
          f"({masses[0]:g} + {masses[1]:g} Msun): half-width {half:.3g} units, "
          f"{resolution} x {resolution} cells of {cell:.3g}, {n_keys} keyframes "
          f"({nv:,} vertices, about {mb:.0f} MB of shape keys).")
    if dents:
        print(f"[gwbpy] Dents: depths {depths[0]:.3g} / {depths[1]:.3g}, widths "
              f"{widths[0]:.3g} / {widths[1]:.3g} units (rubber-sheet analogy, not "
              f"spacetime curvature).")
        if widened:
            print(f"[gwbpy] NOTE: a dent was widened to {MIN_CELLS_PER_DENT:g} cells so the grid "
                  f"can show it. A higher resolution, a smaller size or a larger body_scale "
                  f"gives sharper dents.")
    if ripples:
        print(f"[gwbpy] Ripples: height {height:.3g} units next to the binary, flat inside "
              f"{core:.3g} units and falling as 1/distance outside; visual wave speed "
              f"{speed:.3g} units per frame ({'chosen automatically' if wave_speed is None else 'yours'}); "
              f"wavelength {lam_start:.3g} units ({lam_start / cell:.1f} cells) at the start, "
              f"{lam_min:.3g} units ({lam_min / cell:.1f} cells) at the fastest. "
              f"EXAGGERATED and not a physical displacement.")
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
    gx, gy, mesh = _grid_mesh(name, resolution, half, cx, cy, z_base)
    mesh.materials.append(surf)
    mesh.materials.append(lines)

    coll = bpy.data.collections.new(name)
    scene.collection.children.link(coll)
    obj = bpy.data.objects.new(f"{name}_sheet", mesh)
    coll.objects.link(obj)
    obj.shape_key_add(name="Basis")

    rho = np.hypot(gx - cx, gy - cy)
    phi = np.arctan2(gy - cy, gx - cx)
    fade = edge_fade(gx, gy, cx, cy, half)
    for i, fv in enumerate(frame_list):
        z = np.full(gx.shape, z_base)
        if dents:
            z += dent_field(gx, gy, [(pos[i, 0, 0], pos[i, 0, 1]), (pos[i, 1, 0], pos[i, 1, 1])],
                            depths, widths)
        if ripples:
            fld, k = ripple_field(rho, phi, float(fv), track, speed, core)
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

    # 2. Dent sizes: depth by mass, width never below 2.5 cells.
    d, w, shift, widened = dent_params([4.43, 2.216], [30.0, 15.0], 2.4)
    d2, w2, s2, wd2 = dent_params([4.43, 2.216], [30.0, 15.0], 0.5, dent_depth=6.0)
    ok = (np.allclose(d, [4.43, 2.215]) and np.allclose(w, [8.86, 6.0]) and abs(shift) < 1e-12
          and widened and np.allclose(d2, [6.0, 3.0]) and abs(s2 - (6.0 - 4.43)) < 1e-12
          and not wd2)
    check("dent depths follow the masses, narrow dents are widened to 2.5 cells, and the "
          "sheet is raised when the depth is changed", ok)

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

    # 7. Taper and edge fade.
    ks = np.array([0.0, 0.4, 1.0, 1.4, 1.8, 3.0]) / 2.0
    tp = taper(ks, 2.0)
    xs = np.linspace(0.0, 10.0, 101)
    ef = edge_fade(xs, np.zeros_like(xs), 0.0, 0.0, 10.0)
    ok = (abs(tp[0] - 1) < 1e-12 and abs(tp[1] - 1) < 1e-12 and abs(tp[2] - 1) < 1e-12
          and 0.0 < tp[3] < 1.0 and abs(tp[4]) < 1e-12 and abs(tp[5]) < 1e-12
          and np.all(np.diff(tp) <= 1e-12)
          and abs(ef[0] - 1) < 1e-12 and abs(ef[70] - 1) < 1e-12 and abs(ef[-1]) < 1e-12
          and np.all(np.diff(ef) <= 1e-12))
    check("the resolution taper and the edge fade run smoothly from 1 to 0", ok)

    # 8. Cost.
    nv, cost, mb = sheet_cost(80, 260)
    check("the cost estimate counts vertices and keys",
          nv == 6561 and cost == 6561 * 260 and abs(mb - 20.47) < 0.01, f"{cost:,} vertex-keys")

    if verbose:
        print(f"{sum(results)} of {len(results)} checks passed.")
    return all(results)
