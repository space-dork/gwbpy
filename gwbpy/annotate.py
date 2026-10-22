"""
gwbpy.annotate

Arrows that recreate the geometry diagram of a pulsar timing array problem:
from the observer (Earth), one arrow toward each pulsar and one arrow along
the direction the gravitational wave travels.

The wave travels from the binary toward the observer and on past it, so the
GW arrow starts at the observer and points away from the binary (the binary
sits "behind" the observer on that line). The pulsar arrows lie on the same
lines as the PTA scene's baselines.
"""

import math

import numpy as np

try:
    import bpy
except ImportError:
    bpy = None

from .materials import make_material, rgba
from .pta import _tube_mesh, _euler_pointing
from .pulsar import _cone_mesh

HEAD_HALF_ANGLE = math.atan(0.35)   # the head is about 0.7 as wide as it is long
MAX_HEAD_FRACTION = 0.4             # a head never takes more than this share of an arrow


def arrow_geometry(start, end, thickness, head_scale=12.0):
    """Pure geometry of one arrow: unit direction, lengths, and where the head begins.
    The head is head_scale shaft radii long, but at most MAX_HEAD_FRACTION of the arrow."""
    a = np.asarray(start, dtype=float)
    b = np.asarray(end, dtype=float)
    if a.shape != (3,) or b.shape != (3,):
        raise ValueError("start and end must each be three numbers (x, y, z).")
    if thickness <= 0 or head_scale <= 0:
        raise ValueError("thickness and head_scale must be positive.")
    v = b - a
    length = float(np.linalg.norm(v))
    if length < 1e-9:
        raise ValueError("An arrow has zero length: its start and end are the same point.")
    u = v / length
    head = min(head_scale * thickness, MAX_HEAD_FRACTION * length)
    return {"u": u, "length": length, "head_length": head,
            "shaft_length": length - head, "head_base": b - u * head}


def plan_arrows(observer, pulsars, star_radii, source=None, pulsar_fraction=1.0,
                gw_length=None):
    """
    Where the arrows go. Each pulsar arrow starts at the observer and points at its
    pulsar, ending pulsar_fraction of the way to the pulsar's surface. If `source`
    (the binary's center) is given, one more arrow starts at the observer and points
    along the direction the wave travels, (observer - source) normalized, with length
    gw_length (default: the median pulsar arrow length, or 10 with no pulsars).
    Returns a list of dicts with "kind" ("pulsar" or "gw"), "index", "start", "end".
    """
    o = np.asarray(observer, dtype=float)
    if not 0.0 < pulsar_fraction <= 1.0:
        raise ValueError("pulsar_fraction must be greater than 0 and at most 1.")
    if gw_length is not None and gw_length <= 0:
        raise ValueError("gw_length must be positive.")
    arrows, lengths = [], []
    for i, (p, r) in enumerate(zip(pulsars, star_radii)):
        d = np.asarray(p, dtype=float) - o
        dist = float(np.linalg.norm(d))
        if dist <= float(r) + 1e-9:
            raise ValueError(f"Pulsar {i} is not outside the observer's position by more "
                             f"than its own radius, so there is no room for an arrow.")
        length = pulsar_fraction * (dist - float(r))
        arrows.append({"kind": "pulsar", "index": i, "start": o,
                       "end": o + d / dist * length})
        lengths.append(length)
    if source is not None:
        w = o - np.asarray(source, dtype=float)
        n = float(np.linalg.norm(w))
        if n < 1e-9:
            raise ValueError("The binary and the observer are at the same place, so the "
                             "direction the wave travels is undefined.")
        glen = float(gw_length) if gw_length is not None else (
            float(np.median(lengths)) if lengths else 10.0)
        arrows.append({"kind": "gw", "index": None, "start": o, "end": o + w / n * glen})
    return arrows


def _remove_old(name):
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


def _read_scene(pta_name, which):
    """The observer's position, and the positions and radii of the chosen pulsars."""
    bpy.context.view_layer.update()
    obs = bpy.data.objects.get(f"{pta_name}_observer")
    if obs is None:
        raise ValueError(f"No PTA scene called {pta_name!r} was found. Make one first with "
                         f"animate_pta(), or pass pta_name=... if you gave it another name.")
    observer = np.array(tuple(obs.matrix_world.translation), dtype=float)
    pos, radii = [], []
    i = 0
    while True:
        piv = bpy.data.objects.get(f"{pta_name}_psr{i}_pivot")
        if piv is None:
            break
        star = bpy.data.objects.get(f"{pta_name}_psr{i}_star")
        radii.append(max(star.dimensions) / 2.0 if star is not None else 0.0)
        pos.append(np.array(tuple(piv.matrix_world.translation), dtype=float))
        i += 1
    n = len(pos)
    if which is True:
        chosen = list(range(n))
    elif which is False or which is None:
        chosen = []
    else:
        if isinstance(which, (int, np.integer)):
            which = [which]
        chosen = [int(k) for k in which]
        for k in chosen:
            if not 0 <= k < n:
                raise ValueError(f"pulsars must be True, False or indices between 0 and "
                                 f"{n - 1}; got {k}.")
    return observer, [pos[k] for k in chosen], [radii[k] for k in chosen], chosen


def _add_arrow(coll, base, mat, p0, p1, thickness, head_scale):
    geo = arrow_geometry(p0, p1, thickness, head_scale)
    shaft_mesh = _tube_mesh(f"{base}_shaft_mesh", geo["shaft_length"], thickness, segments=12)
    shaft_mesh.materials.append(mat)
    shaft = bpy.data.objects.new(f"{base}_shaft", shaft_mesh)
    coll.objects.link(shaft)
    shaft.location = tuple(float(c) for c in p0)
    shaft.rotation_euler = _euler_pointing(geo["u"])
    # The cone has its apex at its origin and opens along +z, so the head sits at the
    # tip and opens backward along the shaft.
    head_mesh = _cone_mesh(f"{base}_head_mesh", geo["head_length"], HEAD_HALF_ANGLE, segments=16)
    head_mesh.materials.append(mat)
    head = bpy.data.objects.new(f"{base}_head", head_mesh)
    coll.objects.link(head)
    head.location = tuple(float(c) for c in p1)
    head.rotation_euler = _euler_pointing(-geo["u"])


def draw_pta_geometry(pulsars=True, gw=True, pulsar_fraction=1.0, gw_length=None,
                      pulsar_color="#e8e8e8", gw_color="#ff6644", thickness=None,
                      head_scale=12.0, glow=2.0, axes=False, axes_length=None,
                      axes_color="#9a9a9a", pta_name="gwbpy_pta",
                      replace=True, name="gwbpy_geometry"):
    """
    Draw the geometry of a pulsar timing array problem as arrows from the observer:
    one toward each pulsar, and one along the direction the gravitational wave
    travels. It reads the PTA made by animate_pta() and, for the wave, the binary
    made by animate_binary_physical(); make both first.

    The wave travels from the binary to the observer and on past it, so the GW
    arrow starts at the observer and points away from the binary. The console
    prints its direction as theta (from +z) and phi (from +x), and the angle
    between the first two pulsar arrows, so the scene can be checked against a
    diagram. The pulsar arrows lie on the PTA's baselines; they are thin so the
    spikes stay visible. There are no text labels; add them over a render.

    Parameters
    ----------
    pulsars : bool or list of int
        Which pulsars get an arrow: True (all), False (none), or indices
        (0-based).
    gw : bool
        Draw the GW arrow (needs a binary in the scene).
    pulsar_fraction : float
        Pulsar arrows reach this fraction (0 to 1) of the way to the pulsar's
        surface.
    gw_length : float, optional
        Length of the GW arrow (default: the median pulsar arrow length).
    pulsar_color, gw_color : tuple or str
        Colors as (r, g, b) numbers from 0 to 1, or a hex string.
    thickness : float, optional
        Shaft radius (default 0.4% of the longest arrow).
    head_scale : float
        Head length in shaft radii (the head is at most 40% of an arrow).
    glow : float
        Emission strength (shows in Material Preview or renders).
    axes : bool
        Also draw the x, y and z axes as arrows from the observer along the world
        axes (+x, +y, +z), as in a coordinate diagram. There are no text labels.
    axes_length : float, optional
        Length of each axis arrow (default 1.15 times the longest pulsar or GW arrow).
    axes_color : tuple or str
        Color of the axis arrows, as (r, g, b) numbers from 0 to 1 or a hex string.
    pta_name : str
        Name of the PTA scene (default "gwbpy_pta").
    replace : bool
        Remove the previous arrows with this name first.
    name : str
        Collection name and prefix for the arrows.

    Returns the collection.
    """
    if bpy is None:
        raise RuntimeError("draw_pta_geometry() must be called from inside Blender.")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string.")
    if glow < 0:
        raise ValueError("glow must not be negative.")
    if thickness is not None and thickness <= 0:
        raise ValueError("thickness must be positive.")
    rgba(pulsar_color)
    rgba(gw_color)
    rgba(axes_color)
    if axes_length is not None and axes_length <= 0:
        raise ValueError("axes_length must be positive.")
    scene = bpy.context.scene
    if not replace and name in bpy.data.collections:
        raise ValueError(f"Arrows called {name!r} already exist. Give these a different "
                         f"name, or use replace=True.")

    observer, ppos, prad, chosen = _read_scene(pta_name, pulsars)
    source = None
    if gw:
        b1 = bpy.data.objects.get("gwbpy_body1")
        if b1 is None:
            print("[gwbpy] NOTE: no binary found, so there is no GW arrow. Make one first "
                  "with animate_binary_physical().")
        else:
            source = np.array([float(c) for c in b1.get("gwbpy_center", (0.0, 0.0, 0.0))])
    if not ppos and source is None:
        raise ValueError("Nothing to draw: there is no pulsar arrow and no GW arrow.")

    arrows = plan_arrows(observer, ppos, prad, source, pulsar_fraction, gw_length)
    ref = max(float(np.linalg.norm(a["end"] - a["start"])) for a in arrows)
    thick = float(thickness) if thickness is not None else 0.004 * ref
    if replace:
        _remove_old(name)

    coll = bpy.data.collections.new(name)
    scene.collection.children.link(coll)
    pmat = make_material(f"{name}_pulsar_mat", pulsar_color, emission=glow,
                         roughness=1.0, specular=0.0)
    gmat = make_material(f"{name}_gw_mat", gw_color, emission=glow,
                         roughness=1.0, specular=0.0)
    for a in arrows:
        if a["kind"] == "pulsar":
            _add_arrow(coll, f"{name}_psr{chosen[a['index']]}", pmat, a["start"], a["end"],
                       thick, head_scale)
        else:
            _add_arrow(coll, f"{name}_gw", gmat, a["start"], a["end"], thick, head_scale)

    if axes:
        alen = float(axes_length) if axes_length is not None else 1.15 * ref
        amat = make_material(f"{name}_axes_mat", axes_color, emission=glow,
                             roughness=1.0, specular=0.0)
        for label, vec in (("x", (1.0, 0.0, 0.0)), ("y", (0.0, 1.0, 0.0)),
                           ("z", (0.0, 0.0, 1.0))):
            _add_arrow(coll, f"{name}_axis_{label}", amat, observer,
                       observer + np.array(vec) * alen, thick, head_scale)
        print(f"[gwbpy] Axis arrows x, y, z of length {alen:.3g} from the observer.")

    o = observer
    print(f"[gwbpy] Geometry arrows '{name}' from the observer at ({o[0]:.3g}, {o[1]:.3g}, "
          f"{o[2]:.3g}): {len(ppos)} pulsar arrow(s)" + (" and the GW arrow." if source is not None else "."))
    pul = [a for a in arrows if a["kind"] == "pulsar"]
    if len(pul) >= 2:
        u0 = (pul[0]["end"] - o) / np.linalg.norm(pul[0]["end"] - o)
        u1 = (pul[1]["end"] - o) / np.linalg.norm(pul[1]["end"] - o)
        ang = math.degrees(math.acos(float(np.clip(u0 @ u1, -1.0, 1.0))))
        print(f"[gwbpy] Angle between the arrows to pulsars {chosen[0]} and {chosen[1]}: "
              f"{ang:.1f} deg.")
    for a in arrows:
        if a["kind"] == "gw":
            v = a["end"] - a["start"]
            u = v / np.linalg.norm(v)
            theta = math.degrees(math.acos(float(np.clip(u[2], -1.0, 1.0))))
            phi = math.degrees(math.atan2(u[1], u[0])) % 360.0
            print(f"[gwbpy] GW arrow: direction ({u[0]:.2f}, {u[1]:.2f}, {u[2]:.2f}), "
                  f"theta = {theta:.1f} deg from +z, phi = {phi:.1f} deg from +x. It starts "
                  f"at the observer and points away from the binary, the direction the "
                  f"wave travels.")
    return coll


def self_test(verbose=True):
    """Checks the arrow geometry outside Blender. Returns True if everything passes."""
    results = []
    rng = np.random.default_rng(5)

    def check(name, ok, detail=""):
        results.append(bool(ok))
        if verbose:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    # 1. One arrow's pieces add up, and bad input raises.
    ok = True
    for _ in range(50):
        a, b = rng.normal(size=3) * 10.0, rng.normal(size=3) * 10.0
        g = arrow_geometry(a, b, rng.uniform(0.01, 0.5), rng.uniform(4.0, 20.0))
        ok = (ok and abs(np.linalg.norm(g["u"]) - 1.0) < 1e-12
              and abs(g["shaft_length"] + g["head_length"] - g["length"]) < 1e-9
              and np.allclose(a + g["u"] * g["length"], b)
              and g["head_length"] <= MAX_HEAD_FRACTION * g["length"] + 1e-12)
    short = arrow_geometry((0, 0, 0), (1, 0, 0), 0.05, 12.0)
    ok = ok and abs(short["head_length"] - MAX_HEAD_FRACTION) < 1e-12
    errs = 0
    for args in [((0, 0, 0), (0, 0, 0), 0.1), ((0, 0), (1, 2, 3), 0.1),
                 ((0, 0, 0), (1, 0, 0), 0.0), ((0, 0, 0), (1, 0, 0), 0.1, 0.0)]:
        try:
            arrow_geometry(*args)
        except ValueError:
            errs += 1
    check("an arrow's shaft and head add up to its length, a short arrow's head is capped, "
          "and bad input raises", ok and errs == 4)

    # 2. The geometry diagram: pulsar a on z, pulsar b in the x-z plane at angle zeta,
    #    and the binary behind the observer on the line at (theta, phi).
    th, ph, ze = (math.radians(v) for v in (60.0, 40.0, 50.0))
    n = np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
    pa = np.array([0.0, 0.0, 20.0])
    pb = np.array([20.0 * math.sin(ze), 0.0, 20.0 * math.cos(ze)])
    arr = plan_arrows((0.0, 0.0, 0.0), [pa, pb], [0.3, 0.3], source=-65.0 * n)
    ua = arr[0]["end"] / np.linalg.norm(arr[0]["end"])
    ub = arr[1]["end"] / np.linalg.norm(arr[1]["end"])
    ug = arr[2]["end"] / np.linalg.norm(arr[2]["end"])
    ok = (len(arr) == 3 and [a["kind"] for a in arr] == ["pulsar", "pulsar", "gw"]
          and all(np.allclose(a["start"], 0.0) for a in arr)
          and np.allclose(arr[0]["end"], pa / 20.0 * 19.7)
          and np.allclose(arr[1]["end"], pb / 20.0 * 19.7)
          and abs(math.degrees(math.acos(ua @ ub)) - 50.0) < 1e-9
          and np.allclose(ug, n)
          and abs(math.degrees(math.acos(ug[2])) - 60.0) < 1e-9
          and abs(math.degrees(math.atan2(ug[1], ug[0])) - 40.0) < 1e-9)
    flipped = plan_arrows((0, 0, 0), [pa], [0.3], source=65.0 * n)[-1]
    uf = flipped["end"] / np.linalg.norm(flipped["end"])
    ok = ok and abs(math.degrees(math.acos(uf[2])) - 120.0) < 1e-9
    shift = np.array([3.0, -2.0, 1.0])
    moved = plan_arrows(shift, [pa + shift, pb + shift], [0.3, 0.3], source=-65.0 * n + shift)
    ok = (ok and all(np.allclose(a["start"], shift) for a in moved)
          and np.allclose(moved[2]["end"] - shift, arr[2]["end"])
          and np.allclose(moved[0]["end"] - shift, arr[0]["end"]))
    check("the arrows recreate the diagram: they start at the observer, point at the pulsars "
          "(angle zeta between them), and the GW arrow has the right theta and phi (a binary "
          "on the wrong side gives 120 degrees)", ok)

    # 3. Options and errors.
    half = plan_arrows((0, 0, 0), [pa], [0.3], None, pulsar_fraction=0.5)
    gw7 = plan_arrows((0, 0, 0), [pa], [0.3], -65.0 * n, gw_length=7.0)[-1]
    gw0 = plan_arrows((0, 0, 0), [], [], -65.0 * n)[-1]
    gwd = plan_arrows((0, 0, 0), [pa, pb], [0.3, 0.3], -65.0 * n)[-1]
    ok = (len(half) == 1 and abs(np.linalg.norm(half[0]["end"]) - 0.5 * 19.7) < 1e-9
          and abs(np.linalg.norm(gw7["end"]) - 7.0) < 1e-9
          and abs(np.linalg.norm(gw0["end"]) - 10.0) < 1e-9
          and abs(np.linalg.norm(gwd["end"]) - 19.7) < 1e-9)
    errs = 0
    for kwargs in (dict(pulsar_fraction=0.0), dict(pulsar_fraction=1.5), dict(gw_length=-1.0)):
        try:
            plan_arrows((0, 0, 0), [pa], [0.3], -65.0 * n, **kwargs)
        except ValueError:
            errs += 1
    for args in (((0, 0, 0), [pa], [25.0], None), ((0, 0, 0), [pa], [0.3], (0, 0, 0))):
        try:
            plan_arrows(*args)
        except ValueError:
            errs += 1
    check("pulsar_fraction and gw_length work, and a pulsar inside its own radius or a binary "
          "on top of the observer raise", ok and errs == 5)

    if verbose:
        print(f"{sum(results)} of {len(results)} checks passed.")
    return all(results)
