"""
gwbpy.pta

A pulsar timing array scene: several pulsars around one observer. Each
pulsar is aimed at the observer, emits a glowing packet whenever a beam
points at it, and the packet travels along the line and makes the
observer flash on arrival.

This is a cartoon. Spin periods, light travel times and distances are
not to scale (real pulsars spin in milliseconds and sit thousands of
light-years away; here packets cross in tens of frames). The packets
leave and arrive at perfectly steady rates: no gravitational wave acts
on them yet.
"""

import re

import numpy as np

try:
    import bpy
except ImportError:
    bpy = None

from .animate import _set_linear_interpolation
from .materials import make_material, rgba
from .pulsar import animate_pulsar, _uv_sphere_mesh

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


def _remove_old_pta(name):
    """Remove the PTA collections called `name`, and everything in them."""
    pat = re.compile(re.escape(name) + r"(_psr\d+|_packets)?")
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


def animate_pta(n_pulsars: int = 5,
                positions=None,
                distance: float = 20.0,
                seed: int = 1,
                observer_position=(0.0, 0.0, 0.0),
                observer_size: float = None,
                observer_color="#3377ff",
                pulsar_radius: float = None,
                period_frames=30.0,
                vary_periods: bool = True,
                beam_tilt_deg: float = 40.0,
                beam_width_deg: float = 6.0,
                beam_length: float = None,
                travel_frames: float = 60.0,
                packet_size: float = None,
                flash_frames: float = 3.0,
                flash_gain: float = 1.6,
                pulsar_colors=None,
                frames: int = None,
                max_packets: int = 1500,
                replace: bool = True,
                name: str = "gwbpy_pta"):
    """
    Pulsar timing array scene: pulsars around one observer.

    Each pulsar spins, with its beams aimed so that one sweeps across the
    observer every rotation. When a beam points at the observer, a
    glowing packet leaves the pulsar, travels to the observer in a
    straight line, and the observer flashes when it arrives. Distant
    pulsars take longer: the packet speed is set so that the farthest
    pulsar's packets take travel_frames frames.

    Random choices (positions, spin periods, starting phases, which way
    each spin axis leans) come from `seed`, so a scene can be reproduced.

    NOT TO SCALE: spin periods, light travel times and distances are
    cartoons (real pulsars spin in milliseconds and sit thousands of
    light-years away). The pulses arrive at perfectly steady rates; no
    gravitational wave acts on them yet. Everything is created in a
    collection named after `name`, with one child collection per pulsar
    and one for the packets.

    Parameters
    ----------
    n_pulsars : int
        Number of pulsars (ignored if positions is given).
    positions : sequence of (x, y, z), optional
        Pulsar locations in Blender units. Otherwise random directions at
        distances between 0.6 and 1.2 times `distance`.
    distance : float
        Typical pulsar distance from the observer.
    seed : int
        Seed for the random choices.
    observer_position : tuple
        Observer location (the "Earth" of the scene).
    observer_size, pulsar_radius, packet_size : float, optional
        Sphere radii in Blender units (defaults: pulsar 4% of the median
        distance, observer twice that, packet 40% of the pulsar).
    observer_color : tuple or str
        Observer color.
    period_frames : float or sequence
        Frames per rotation. A single number is a base value that is
        randomized per pulsar by a factor of 0.75 to 1.35 if vary_periods
        is True; a sequence gives one value per pulsar.
    vary_periods : bool
        Randomize the spin periods (see above).
    beam_tilt_deg, beam_width_deg : float
        Beam geometry, as in animate_pulsar(). With a tilt of 0 the beams
        never sweep and no packets are made.
    beam_length : float, optional
        Beam length (default 6 pulsar radii).
    travel_frames : float
        Frames the farthest pulsar's packets take to reach the observer.
    flash_frames : float
        Half-width of the observer flash, in frames.
    flash_gain : float
        Observer size multiplier at the peak of a flash.
    pulsar_colors : tuple, str or sequence, optional
        One color for all, or a list cycled over the pulsars. Default: a
        palette. Star, beams and packets share a pulsar's color.
    frames : int, optional
        Clip length (default 300). Sets the scene's end frame.
    max_packets : int
        Refuse to run if the scene would need more packets than this.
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
    if not replace and name in bpy.data.collections:
        raise ValueError(
            f"A PTA scene called {name!r} already exists. Give this one a "
            f"different name, or use replace=True to replace it.")

    obs_pos = np.array(observer_position, dtype=float)
    if obs_pos.shape != (3,):
        raise ValueError("observer_position must be three numbers.")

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

    med = float(np.median(dists))
    if pulsar_radius is None:
        pulsar_radius = 0.04 * med
    if observer_size is None:
        observer_size = 2.0 * pulsar_radius
    if packet_size is None:
        packet_size = 0.4 * pulsar_radius
    if beam_length is None:
        beam_length = 6.0 * pulsar_radius
    if np.any(dists <= pulsar_radius + observer_size):
        raise ValueError("A pulsar is too close to the observer for these sizes; "
                         "move it away or reduce pulsar_radius and observer_size.")

    speed = float(dists.max()) / float(travel_frames)
    travel = dists / speed

    scene = bpy.context.scene
    frames = 300 if frames is None else int(frames)
    if frames < 2:
        raise ValueError("frames must be at least 2.")
    scene.frame_start = 1
    scene.frame_end = frames

    est = float(np.sum((frames + travel) / periods))
    if est > max_packets:
        raise ValueError(
            f"This scene needs about {est:.0f} packets, more than max_packets="
            f"{max_packets}. Use fewer pulsars, a larger period_frames or fewer "
            f"frames, or raise max_packets.")

    cols = _color_list(pulsar_colors, n)
    for c in cols:
        rgba(c)
    rgba(observer_color)

    print(f"[gwbpy] PTA '{name}': {n} pulsars, distances "
          f"{dists.min():.3g} to {dists.max():.3g} units, spin periods "
          f"{periods.min():.1f} to {periods.max():.1f} frames, seed {seed}.")
    print(f"[gwbpy] Packets travel at {speed:.3g} units per frame "
          f"({travel.min():.0f} to {travel.max():.0f} frames to arrive). "
          f"NOT TO SCALE: spin periods, travel times and distances are cartoons, "
          f"and no gravitational wave acts on the pulses.")
    if beam_tilt_deg == 0:
        print("[gwbpy] WARNING: beam_tilt_deg = 0 means the beams never sweep, "
              "so no packets will be made.")

    if replace:
        _remove_old_pta(name)

    coll = bpy.data.collections.new(name)
    scene.collection.children.link(coll)

    # The observer.
    obs_mat = make_material(f"{name}_observer", observer_color, emission=1.0, roughness=0.5)
    obs_mesh = _uv_sphere_mesh(f"{name}_observer_mesh", observer_size)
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
                       _parent=coll, _lead_frames=float(travel[i]) + 1.0, _info=info)
        infos.append(info)

    total = sum(len(info["pulse_frames"]) for info in infos)
    if total > max_packets:
        _remove_old_pta(name)
        raise ValueError(f"This scene needs {total} packets, more than max_packets="
                         f"{max_packets}. Nothing was created.")

    # The packets.
    pcoll = bpy.data.collections.new(f"{name}_packets")
    coll.children.link(pcoll)
    arrivals = []
    for i in range(n):
        pf = infos[i]["pulse_frames"]
        if not pf:
            continue
        mesh_i = _uv_sphere_mesh(f"{name}_packet_mesh_{i}", packet_size, u=12, v=6)
        mesh_i.materials.append(
            make_material(f"{name}_packet_{i}", cols[i], emission=4.0, roughness=0.5))
        start = tuple(float(c) for c in pos[i])
        end = tuple(float(c) for c in obs_pos)
        for k, fe in enumerate(pf):
            fa = fe + float(travel[i])
            obj = bpy.data.objects.new(f"{name}_packet_{i}_{k}", mesh_i)
            pcoll.objects.link(obj)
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

    # The observer flashes on each arrival.
    if arrivals:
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
    else:
        print("[gwbpy] NOTE: no pulses were emitted, so the observer never flashes.")

    scene.frame_set(1)
    per = ", ".join(f"{len(info['pulse_frames'])}" for info in infos)
    print(f"[gwbpy] animate_pta complete: {total} packets (per pulsar: {per}), "
          f"{frames} frames, collection '{coll.name}'.")
