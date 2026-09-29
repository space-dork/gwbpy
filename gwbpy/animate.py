"""
gwbpy.animate

Core animation primitives. Contains both a synthetic (numpy-only)
inspiral for quick prototyping, and a real physics-driven inspiral
that pulls waveform data from lalsuite/pycbc via the gwbpyvenv
subprocess bridge (see gwbpy.physics).

Units convention: unless otherwise noted, all mass parameters (m1, m2)
throughout gwbpy are in solar masses (M_sun), matching standard
gravitational-wave astrophysics convention (as used by lalsuite/pycbc).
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
    """
    Schwarzschild radius (event horizon radius for a non-rotating black
    hole) in meters, for a given mass in solar masses.

        r_sch = 2GM / c^2

    Used to size black hole spheres physically, so that "touching" in
    the animation always corresponds to real horizons touching --
    regardless of what meters_per_unit scale the user chooses.
    """
    mass_kg = mass_solar * M_SUN
    return 2 * G * mass_kg / C ** 2


def _synthetic_inspiral(frames: int, merge_frame: int,
                         start_radius: float = 5.0, num_orbits: float = 6.0):
    t = np.linspace(0, 1, frames)
    merge_t = merge_frame / frames

    radius = start_radius * np.clip(1 - (t / merge_t), 0.0, 1.0) ** 0.5

    radius_for_angle = np.clip(radius, 0.05, start_radius)
    angular_speed = 1.0 / (radius_for_angle ** 1.5)
    raw_angle = np.cumsum(angular_speed)

    merge_idx = min(merge_frame, frames) - 1
    angle = raw_angle / raw_angle[merge_idx] * num_orbits * 2 * np.pi

    return radius, angle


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


def animate_binary(m1: float = 30.0, m2: float = 25.0,
                    frames: int = 250, merge_frame: int = 200,
                    num_orbits: float = 6.0, show_paths: bool = True):
    """
    Create two spheres in Blender and keyframe a synthetic (non-physical)
    inspiral animation, for quick prototyping without needing the
    physics subprocess. Sphere sizes here are a simple visual mass
    ratio, NOT real Schwarzschild radii -- for physically accurate
    sizing and real waveform data, use animate_binary_physical().

    Parameters
    ----------
    m1, m2 : float
        Masses, in solar masses (M_sun). Used only for a relative size
        ratio in this function.
    frames : int
        Total animation length.
    merge_frame : int
        Frame at which the two bodies reach minimum separation.
    num_orbits : float
        Number of full rotations visible during the inspiral phase.
    show_paths : bool
        Whether to display motion path trails.
    """
    if bpy is None:
        raise RuntimeError("animate_binary() must be called from inside Blender.")

    total_mass = m1 + m2
    size1 = 0.3 * (m1 / total_mass) * 2
    size2 = 0.3 * (m2 / total_mass) * 2

    radius, angle = _synthetic_inspiral(frames, merge_frame, num_orbits=num_orbits)

    body1 = _make_sphere("gwbpy_body1", size1)
    body2 = _make_sphere("gwbpy_body2", size2)

    bpy.context.scene.frame_end = frames

    frac1 = m2 / total_mass
    frac2 = m1 / total_mass

    for f in range(frames):
        bpy.context.scene.frame_set(f + 1)

        if f < merge_frame:
            r = radius[f]
            a = angle[f]
            x1 = frac1 * r * np.cos(a)
            y1 = frac1 * r * np.sin(a)
            x2 = -frac2 * r * np.cos(a)
            y2 = -frac2 * r * np.sin(a)
        else:
            x1 = y1 = x2 = y2 = 0.0

        body1.location = (x1, y1, 0)
        body2.location = (x2, y2, 0)
        body1.keyframe_insert(data_path="location", frame=f + 1)
        body2.keyframe_insert(data_path="location", frame=f + 1)

    bpy.context.scene.frame_set(1)

    if show_paths:
        _show_motion_path(body1, 1, frames)
        _show_motion_path(body2, 1, frames)

    print(f"[gwbpy] animate_binary complete: {frames} frames, merge at frame {merge_frame}, {num_orbits} orbits")


def animate_binary_physical(m1: float = 30.0, m2: float = 25.0,
                             frames: int = 250,
                             f_lower: float = 40.0,
                             approximant: str = "SEOBNRv4",
                             meters_per_unit: float = 15000.0,
                             show_paths: bool = True):
    """
    Create two spheres and keyframe a REAL physics-driven inspiral,
    using lalsuite/pycbc waveform data via the gwbpyvenv subprocess
    bridge (see gwbpy.physics).

    Sphere sizes are set to each body's real Schwarzschild radius
    (r_sch = 2GM/c^2), converted through the same meters_per_unit scale
    as the orbital motion. This guarantees that regardless of what
    scale the user picks, "touching" in the animation always
    corresponds to the real event horizons physically touching --
    changing meters_per_unit changes how big EVERYTHING appears
    together, never just the orbit or just the bodies alone.

    The orbit uses real waveform data only up to the point where the
    bodies' (physically-sized) horizons would touch, or true merger,
    whichever comes first. After that point, position is HELD at its
    last real value -- never forced to (0,0,0) -- so no visual jump
    is possible.

    Parameters
    ----------
    m1, m2 : float
        Masses, in solar masses (M_sun) -- standard GW astrophysics
        convention, matching lalsuite/pycbc.
    frames : int
        Total animation length.
    f_lower : float
        Starting GW frequency (Hz) for waveform generation. Lower
        values = longer inspiral before merger.
    approximant : str
        Waveform model name (passed to pycbc/lalsuite).
    meters_per_unit : float
        Real-world meters represented by 1 Blender unit. Applies
        uniformly to both orbital separation AND body size, so
        physical touching is preserved at any scale. Lower this for
        a more "zoomed in" view (bigger, closer bodies); raise it
        for more realistic (but tinier, more distant-looking) scale.
    show_paths : bool
        Whether to display motion path trails.
    """
    if bpy is None:
        raise RuntimeError("animate_binary_physical() must be called from inside Blender.")

    from . import physics

    print("[gwbpy] Requesting real waveform data from physics worker...")
    data = physics.generate_waveform(m1=m1, m2=m2, f_lower=f_lower, approximant=approximant)

    times = data["times"]
    radius_m = data["radius_m"]
    orbital_angle = data["orbital_angle"]
    merger_idx = int(data["merger_idx"])

    # Only ever consider data up to true merger -- ringdown data is not
    # meaningful for this two-body orbit model.
    times = times[:merger_idx + 1]
    radius_m = radius_m[:merger_idx + 1]
    orbital_angle = orbital_angle[:merger_idx + 1]
    radius_units = radius_m / meters_per_unit

    # Physically-sized bodies: real Schwarzschild radius, same scale
    # conversion as everything else. This is what guarantees "touching"
    # stays physically meaningful no matter what meters_per_unit is.
    size1 = _schwarzschild_radius_m(m1) / meters_per_unit
    size2 = _schwarzschild_radius_m(m2) / meters_per_unit
    touch_distance_units = size1 + size2

    # Find the first index where real separation has shrunk to the
    # bodies' physical touching distance. If the data never gets that
    # small, fall back to the last available sample -- either way we
    # NEVER extrapolate past real data.
    below_touch = np.where(radius_units <= touch_distance_units)[0]
    if len(below_touch) > 0:
        visual_merge_idx = int(below_touch[0])
    else:
        visual_merge_idx = len(radius_units) - 1
        print(f"[gwbpy] WARNING: real data never reaches physical touching "
              f"distance ({touch_distance_units:.3e} units) at this "
              f"meters_per_unit. Consider lowering meters_per_unit further. "
              f"Using last available sample instead "
              f"({radius_units[-1]:.3e} units apart).")

    radius_units = radius_units[:visual_merge_idx + 1]
    orbital_angle = orbital_angle[:visual_merge_idx + 1]
    n_samples = len(radius_units)

    frame_indices = np.linspace(0, frames - 1, num=n_samples)
    inspiral_end_frame = int(frame_indices[-1])

    body1 = _make_sphere("gwbpy_body1", size1)
    body2 = _make_sphere("gwbpy_body2", size2)

    bpy.context.scene.frame_end = frames

    frac1 = m2 / (m1 + m2)
    frac2 = m1 / (m1 + m2)

    last_x1 = last_y1 = last_x2 = last_y2 = 0.0

    for f in range(frames):
        bpy.context.scene.frame_set(f + 1)

        if f <= inspiral_end_frame:
            idx = np.searchsorted(frame_indices, f)
            idx = min(idx, n_samples - 1)

            r = radius_units[idx]
            a = orbital_angle[idx]

            x1 = frac1 * r * np.cos(a)
            y1 = frac1 * r * np.sin(a)
            x2 = -frac2 * r * np.cos(a)
            y2 = -frac2 * r * np.sin(a)

            last_x1, last_y1, last_x2, last_y2 = x1, y1, x2, y2
        else:
            # Hold at the last real position -- identical to the
            # previous frame's value, so no jump is possible here.
            x1, y1, x2, y2 = last_x1, last_y1, last_x2, last_y2

        body1.location = (x1, y1, 0)
        body2.location = (x2, y2, 0)
        body1.keyframe_insert(data_path="location", frame=f + 1)
        body2.keyframe_insert(data_path="location", frame=f + 1)

    bpy.context.scene.frame_set(1)

    if show_paths:
        _show_motion_path(body1, 1, frames)
        _show_motion_path(body2, 1, frames)

    print(f"[gwbpy] animate_binary_physical complete: {frames} frames, "
          f"real inspiral data used through frame {inspiral_end_frame}, "
          f"held merged for remaining {frames - inspiral_end_frame} frames, "
          f"r_sch = {size1:.3e}/{size2:.3e} units")
