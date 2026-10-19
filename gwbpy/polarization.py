"""
gwbpy.polarization

A ring (or tube of rings) of freely falling test particles showing how a
gravitational wave deforms space for a given polarization state.

Standalone, or linked to a circular binary made with
animate_binary_physical(..., inspiral=False). Linking to an inspiral
binary is not supported yet; the ring then runs standalone.

Physics: leading-order quadrupole radiation from a circular binary, in
the transverse-traceless gauge, to first order in the strain h. For an
inclination iota between the orbital axis and the line of sight:

    h_plus  = -h (1 + cos^2 iota) / 2 * cos(2 Phi)
    h_cross = -h  cos iota            * sin(2 Phi)

where Phi is the orbital phase and h is the displayed strain amplitude
(face-on). A particle at (u, v) in the transverse plane moves by

    du = (h_plus * u + h_cross * v) / 2
    dv = (h_cross * u - h_plus * v) / 2

The overall sign (the phase offset between ring and orbit) is a
convention. This one was derived by hand from the quadrupole formula,
ignoring light travel time: face-on, the ring is stretched perpendicular
to the line joining the two bodies. Check conventions before quoting it.
"""

import re

import numpy as np

try:
    import bpy
    import bmesh
except ImportError:
    bpy = None
    bmesh = None

from .animate import _set_linear_interpolation
from .materials import make_material


def _sphere_mesh(name: str, radius: float):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=6, radius=radius)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def _remove_old_rings(name="gwbpy_ring"):
    """Remove the collection called `name` and everything in it, plus the
    meshes and materials that become unused. Other rings are left alone."""

    def mine(n, base):
        return n == base or re.fullmatch(re.escape(base) + r"\.\d{3}", n) is not None

    coll = bpy.data.collections.get(name)
    if coll is not None:
        for obj in list(coll.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(coll)
    if name == "gwbpy_ring":
        # Loose objects from older versions, before collections existed.
        for obj in [o for o in bpy.data.objects
                    if re.fullmatch(r"gwbpy_ring_\d+_\d+", o.name)]:
            bpy.data.objects.remove(obj, do_unlink=True)
    for mesh in [m for m in bpy.data.meshes
                 if m.users == 0 and (mine(m.name, name + "_mesh")
                                      or mine(m.name, name + "_grid_mesh"))]:
        bpy.data.meshes.remove(mesh)
    for mat in [m for m in bpy.data.materials
                if m.users == 0 and (mine(m.name, name + "_particle")
                                     or mine(m.name, name + "_grid"))]:
        bpy.data.materials.remove(mat)


def _find_circular_binary():
    obj = bpy.data.objects.get("gwbpy_body1")
    if obj is None:
        return None, "no gwbpy_body1 found in the scene"
    if obj.get("gwbpy_mode") != "circular":
        return None, ("the binary in the scene is an inspiral; only circular "
                      "binaries (inspiral=False) can be linked so far")
    return obj, ""


def _make_grid_object(coll, positions0, n_rings, n_particles, thickness,
                      name="gwbpy_ring"):
    """
    Surface of quads between neighboring rings (a single ring becomes one
    n-gon), thickened into lines by a Wireframe modifier. Loose edges would
    not render, which is why real faces are used.
    """
    def idx(k, j):
        return k * n_particles + (j % n_particles)

    faces = []
    if n_rings > 1:
        for k in range(n_rings - 1):
            for j in range(n_particles):
                faces.append((idx(k, j), idx(k, j + 1), idx(k + 1, j + 1), idx(k + 1, j)))
    else:
        faces.append(tuple(range(n_particles)))

    mesh = bpy.data.meshes.new(f"{name}_grid_mesh")
    mesh.from_pydata([tuple(float(c) for c in p) for p in positions0], [], faces)
    mesh.update()
    obj = bpy.data.objects.new(f"{name}_grid", mesh)
    coll.objects.link(obj)
    obj.shape_key_add(name="Basis")

    mod = obj.modifiers.new("gwbpy_wire", 'WIREFRAME')
    mod.thickness = thickness
    mod.use_replace = True
    mod.use_boundary = True
    return obj


def animate_gw_polarization(h: float = 0.2,
                            inclination_deg: float = 0.0,
                            gw_period_frames: float = None,
                            frames: int = None,
                            n_particles: int = 24,
                            ring_radius: float = None,
                            n_rings: int = 1,
                            ring_spacing: float = None,
                            tube_length: float = None,
                            wavelengths: float = 2.0,
                            ring_distance: float = None,
                            center=(0.0, 0.0, 0.0),
                            particle_size: float = None,
                            show_particles: bool = True,
                            show_grid: bool = False,
                            line_thickness: float = None,
                            particle_color=(0.4, 0.8, 1.0),
                            grid_color=(0.2, 0.5, 0.9),
                            link_binary: bool = True,
                            replace: bool = True,
                            name: str = "gwbpy_ring"):
    """
    Ring of test particles deformed by a gravitational wave.

    Standalone: you choose the inclination and the number of frames per
    GW cycle. Linked: if a circular binary (animate_binary_physical with
    inspiral=False) is in the scene, the ring uses its orbital phase, so
    the deformation stays in step with the bodies (the GW cycles at twice
    the orbital rate). Ring size and distance default to fractions of the
    binary's separation.

    The ring lies in the plane perpendicular to the line of sight, which
    points from the center toward (sin i, 0, cos i), with i the
    inclination from the orbital axis (+z). Looking along the line of
    sight from the source side, i = 0 is face-on: circular polarization,
    and the ring's stretch direction rotates. i = 90 is edge-on: linear
    polarization at half the face-on amplitude.

    The strain is EXAGGERATED: real strains are of order 1e-21, which
    would be invisible. The console prints the exaggeration factor. The
    first-order formulas are only valid for small h; above about 0.5 the
    picture is a cartoon.

    With n_rings > 1 the ring becomes a tube of rings along the line of
    sight, with the wave delayed along the tube so the pattern visibly
    travels. The tube length is a cartoon: a real 10 Hz wave is about
    30,000 km long.

    Everything is created inside one collection named after `name`
    (default "gwbpy_ring").

    Parameters
    ----------
    h : float
        Displayed strain amplitude at i = 0 (e.g. 0.2).
    inclination_deg : float
        Angle between the orbital axis and the line of sight, degrees.
    gw_period_frames : float
        Frames per GW cycle (the orbital period is twice this). Default:
        locked to the binary if one is linked, else 30. When linked, a
        different value is ignored (with a note), since the GW frequency
        is exactly twice the orbital frequency.
    frames : int, optional
        Clip length. Default 240 (standalone) or the scene's end frame
        (linked).
    n_particles : int
        Particles per ring.
    ring_radius : float, optional
        Ring radius in Blender units (default 1.0, or half the binary's
        separation when linked).
    n_rings : int
        Number of rings along the line of sight (1 = a single ring).
    ring_spacing : float, optional
        Distance between neighboring rings, in Blender units. Overrides
        tube_length.
    tube_length : float, optional
        Total tube length in Blender units (default 6 ring radii).
    wavelengths : float
        Number of GW wavelengths along the tube (default 2).
    ring_distance : float, optional
        Linked only: distance of the ring from the binary's center along the line
        of sight (default 3 binary separations).
    center : tuple
        Standalone only: ring center (the first ring's center for a tube).
    particle_size : float, optional
        Sphere radius (default 6% of the ring radius).
    show_particles : bool
        Draw the particle spheres.
    show_grid : bool
        Draw a grid connecting the particles (rings, plus lines along the
        tube). One shape key is stored per keyframe, so long clips are
        heavy.
    line_thickness : float, optional
        Grid line width in Blender units (default 30% of particle_size).
    particle_color, grid_color : tuple or str
        Colors, as (r, g, b) numbers from 0 to 1 (as in Blender's color
        picker) or a hex string such as "#66ccff". Both glow slightly
        (visible in Material Preview or renders).
    link_binary : bool
        Link to a circular binary in the scene if there is one.
    replace : bool
        Remove the previous gwbpy_ring collection first (the binary is
        untouched).
    name : str
        Name of this ring's collection (default "gwbpy_ring"), also the
        prefix of its objects and materials. To keep several rings at
        once, for example at different inclinations, give each a
        different name (and, standalone, a different center).
        replace=True removes only the collection with this name; with
        replace=False, reusing an existing name is an error.
    """
    if bpy is None:
        raise RuntimeError("animate_gw_polarization() must be called from inside Blender.")
    if n_particles < 8:
        raise ValueError("n_particles must be at least 8.")
    if gw_period_frames is not None and gw_period_frames <= 0:
        raise ValueError("gw_period_frames must be positive.")
    if n_rings < 1:
        raise ValueError("n_rings must be at least 1.")
    if ring_spacing is not None and ring_spacing <= 0:
        raise ValueError("ring_spacing must be positive.")
    if not (show_particles or show_grid):
        raise ValueError("Nothing to draw: set show_particles or show_grid.")

    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string.")
    if not replace and name in bpy.data.collections:
        raise ValueError(
            f"A ring called {name!r} already exists. Give this one a different "
            f"name, or use replace=True to replace it.")

    iota = np.radians(inclination_deg)
    n_vec = np.array([np.sin(iota), 0.0, np.cos(iota)])
    e_theta = np.array([np.cos(iota), 0.0, -np.sin(iota)])
    e_phi = np.array([0.0, 1.0, 0.0])

    binary = None
    if link_binary:
        binary, why = _find_circular_binary()
        if binary is None:
            print(f"[gwbpy] NOTE: running the ring standalone ({why}).")

    scene = bpy.context.scene
    if binary is not None:
        period_frames = float(binary["gwbpy_period_frames"])
        sep_units = float(binary["gwbpy_separation_m"]) / float(binary["gwbpy_meters_per_unit"])
        synced = period_frames / 2.0
        if gw_period_frames is not None and abs(gw_period_frames - synced) > 1e-9:
            print(f"[gwbpy] NOTE: gw_period_frames={gw_period_frames:g} ignored; "
                  f"the ring is locked to the binary ({synced:g} frames per GW "
                  f"cycle, half of its {period_frames:g}-frame orbit). Use "
                  f"link_binary=False for an independent ring.")
        gw_period_frames = synced
        if ring_radius is None:
            ring_radius = 0.5 * sep_units
        if ring_distance is None:
            ring_distance = 3.0 * sep_units
        bc = np.array([float(c) for c in binary.get("gwbpy_center", (0.0, 0.0, 0.0))])
        center_vec = bc + ring_distance * n_vec
        if frames is None:
            frames = scene.frame_end
        phase_rate = 2.0 * np.pi / period_frames      # orbital phase per frame
        print(f"[gwbpy] Linked to the circular binary: orbital period "
              f"{period_frames:g} frames, GW period {gw_period_frames:g} frames.")
    else:
        if ring_radius is None:
            ring_radius = 1.0
        if frames is None:
            frames = 240
        if gw_period_frames is None:
            gw_period_frames = 30.0
            print("[gwbpy] NOTE: no binary linked and no gw_period_frames "
                  "given; using 30 frames per GW cycle.")
        center_vec = np.array(center, dtype=float)
        phase_rate = np.pi / gw_period_frames          # orbital-equivalent phase

    frames = int(frames)
    if particle_size is None:
        particle_size = 0.06 * ring_radius
    if line_thickness is None:
        line_thickness = 0.3 * particle_size
    if gw_period_frames < 4:
        print(f"[gwbpy] WARNING: only {gw_period_frames:g} frames per GW cycle; "
              f"the motion will look jerky.")

    if n_rings > 1:
        if ring_spacing is not None:
            tube_length = ring_spacing * (n_rings - 1)
        elif tube_length is None:
            tube_length = 6.0 * ring_radius
        z_list = np.linspace(0.0, tube_length, n_rings)
        delays = 2.0 * np.pi * wavelengths * z_list / tube_length
    else:
        tube_length = 0.0
        z_list = np.array([0.0])
        delays = np.array([0.0])

    a_plus = h * (1 + np.cos(iota) ** 2) / 2.0
    a_cross = h * np.cos(iota)
    if abs(np.cos(iota)) > 0.999:
        state = "circular"
    elif abs(np.cos(iota)) < 1e-3:
        state = "linear (plus)"
    else:
        state = "elliptical"
    print(f"[gwbpy] Inclination {inclination_deg:g} deg: {state} polarization "
          f"(h_plus amplitude {a_plus:.3g}, h_cross amplitude {a_cross:.3g}).")
    print(f"[gwbpy] Displayed strain h = {h:g}: EXAGGERATED by roughly "
          f"{h / 1e-21:.0e} compared with a typical detected strain of order 1e-21.")
    if h > 0.5:
        print("[gwbpy] WARNING: h > 0.5 is outside the small-strain "
              "approximation; treat the result as a cartoon.")
    print(f"[gwbpy] Ring radius {ring_radius:.3g} units, particle radius "
          f"{particle_size:.3g} units, center {np.linalg.norm(center_vec):.3g} "
          f"units from the origin"
          + (f", ring spacing {tube_length / (n_rings - 1):.3g} units." if n_rings > 1 else "."))

    angles = 2.0 * np.pi * np.arange(n_particles) / n_particles
    u0 = ring_radius * np.cos(angles)
    v0 = ring_radius * np.sin(angles)

    def ring_positions(fv):
        """Particle positions at frame fv: array (n_rings, n_particles, 3)."""
        phi = phase_rate * (fv - 1.0)
        out = np.empty((len(z_list), n_particles, 3))
        for k, z in enumerate(z_list):
            psi = 2.0 * phi - delays[k]
            h_plus = -a_plus * np.cos(psi)
            h_cross = -a_cross * np.sin(psi)
            du = 0.5 * (h_plus * u0 + h_cross * v0)
            dv = 0.5 * (h_cross * u0 - h_plus * v0)
            base = center_vec + z * n_vec
            out[k] = (base[None, :]
                      + (u0 + du)[:, None] * e_theta[None, :]
                      + (v0 + dv)[:, None] * e_phi[None, :])
        return out

    step = min(1.0, gw_period_frames / 24.0)
    frame_vals = list(np.arange(1.0, frames + 1e-9, step))
    if frame_vals[-1] < frames:
        frame_vals.append(float(frames))

    n_objects = len(z_list) * n_particles
    if show_particles and n_objects > 300:
        print(f"[gwbpy] NOTE: creating {n_objects} particles; this may take a minute.")
    if show_grid and len(frame_vals) > 400:
        print(f"[gwbpy] NOTE: the grid stores {len(frame_vals)} shape keys; "
              f"the viewport may be slow.")

    if replace:
        _remove_old_rings(name)

    coll = bpy.data.collections.new(name)
    scene.collection.children.link(coll)

    objs = []
    if show_particles:
        mesh = _sphere_mesh(f"{name}_mesh", particle_size)
        mesh.materials.append(make_material(f"{name}_particle", particle_color, emission=2.0))
        for k in range(len(z_list)):
            row = []
            for j in range(n_particles):
                obj = bpy.data.objects.new(f"{name}_{k}_{j}", mesh)
                coll.objects.link(obj)
                row.append(obj)
            objs.append(row)

    grid_obj = None
    if show_grid:
        grid_obj = _make_grid_object(coll, ring_positions(1.0).reshape(-1, 3),
                                     len(z_list), n_particles, line_thickness, name=name)
        grid_obj.data.materials.append(make_material(f"{name}_grid", grid_color, emission=1.0))

    scene.frame_start = 1
    if binary is None:
        scene.frame_end = frames

    for i, fv in enumerate(frame_vals):
        pos = ring_positions(fv)

        if show_particles:
            for k in range(len(z_list)):
                for j, obj in enumerate(objs[k]):
                    obj.location = (float(pos[k, j, 0]), float(pos[k, j, 1]), float(pos[k, j, 2]))
                    obj.keyframe_insert(data_path="location", frame=float(fv))

        if grid_obj is not None:
            kb = grid_obj.shape_key_add(name=f"f{i:04d}", from_mix=False)
            kb.data.foreach_set("co", pos.reshape(-1, 3).astype(np.float32).ravel())
            if i > 0:
                kb.value = 0.0
                kb.keyframe_insert("value", frame=float(frame_vals[i - 1]))
            kb.value = 1.0
            kb.keyframe_insert("value", frame=float(fv))
            if i < len(frame_vals) - 1:
                kb.value = 0.0
                kb.keyframe_insert("value", frame=float(frame_vals[i + 1]))
            kb.value = 0.0

    for row in objs:
        for obj in row:
            _set_linear_interpolation(obj)
    if grid_obj is not None:
        _set_linear_interpolation(grid_obj.data.shape_keys)
    scene.frame_set(1)

    parts = []
    if show_particles:
        parts.append(f"{n_objects} particles")
    if show_grid:
        parts.append("grid")
    print(f"[gwbpy] animate_gw_polarization complete: {' + '.join(parts)}, "
          f"{len(frame_vals)} keyframes, {frames / gw_period_frames:.1f} GW cycles, "
          f"in collection '{coll.name}'.")
