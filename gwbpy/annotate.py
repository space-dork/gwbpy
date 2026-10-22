"""
gwbpy.annotate

Arrows that recreate the geometry diagram of a pulsar timing array problem:
from the observer (Earth), one arrow toward each pulsar and one arrow along
the direction the gravitational wave travels. Optionally also the x, y and z
axes, arcs for the angles theta, phi and zeta, and text labels.

The wave travels from the binary toward the observer and on past it, so the
GW arrow starts at the observer and points away from the binary (the binary
sits "behind" the observer on that line). The pulsar arrows lie on the same
lines as the PTA scene's baselines.
"""

import math
import os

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
ARC_FRACTIONS = {"theta": 0.40, "phi": 0.35, "zeta": 0.30}   # arc radius / arc_radius
GREEK = {"theta": "\u03b8", "phi": "\u03c6", "zeta": "\u03b6"}
PLAIN = {"theta": "theta", "phi": "phi", "zeta": "zeta"}
GREEK_OMEGA = "\u03a9"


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


def arc_points(center, u, v, radius, n=48):
    """
    Points of the arc of radius `radius` around `center`, from direction u to
    direction v along the shorter way (the angle between them, below 180 degrees).
    Returns (points, angle in radians, unit direction of the arc's midpoint).
    """
    c = np.asarray(center, dtype=float)
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    if np.linalg.norm(u) < 1e-12 or np.linalg.norm(v) < 1e-12:
        raise ValueError("An arc needs two non-zero directions.")
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    ang = float(np.arccos(np.clip(u @ v, -1.0, 1.0)))
    if ang < 1e-6 or ang > math.pi - 1e-3:
        raise ValueError("The two directions are parallel or opposite, so the angle "
                         "between them has no arc.")
    t = np.linspace(0.0, 1.0, int(n))
    pts = c + radius * (np.sin((1.0 - t) * ang)[:, None] * u
                        + np.sin(t * ang)[:, None] * v) / math.sin(ang)
    mid = u + v
    return pts, ang, mid / np.linalg.norm(mid)


def planar_arc_points(center, radius, phi, n=48):
    """Points of an arc in the plane through `center` parallel to the xy-plane, from
    the +x direction counterclockwise (seen from +z) through the angle phi, which can
    exceed 180 degrees."""
    c = np.asarray(center, dtype=float)
    t = np.linspace(0.0, float(phi), int(n))
    return c + radius * np.stack([np.cos(t), np.sin(t), np.zeros_like(t)], axis=1)


def dash_polylines(a, b, n_dashes=12, fill=0.55):
    """A dashed line from a to b as a list of two-point polylines; each dash covers
    `fill` of its slot."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    step = (b - a) / n_dashes
    pad = step * (1.0 - fill) / 2.0
    return [np.array([a + step * i + pad, a + step * (i + 1) - pad]) for i in range(n_dashes)]


def projection_polylines(observer, tip, n_dashes=12):
    """The two dashed lines of the angle diagram: from the observer to the foot of the
    GW arrow's tip on the horizontal plane through the observer, and from the tip down
    to that foot. Empty if the tip is straight above the observer or in the plane."""
    o = np.asarray(observer, dtype=float)
    t = np.asarray(tip, dtype=float)
    if math.hypot(t[0] - o[0], t[1] - o[1]) < 1e-9 or abs(t[2] - o[2]) < 1e-9:
        return []
    foot = np.array([t[0], t[1], o[2]])
    return dash_polylines(o, foot, n_dashes) + dash_polylines(t, foot, n_dashes)


def tubes_data(polylines, radius, segments=6):
    """Vertices and quad faces of thin open tubes of radius `radius` along each
    polyline (in world coordinates). Rings are carried along the line without twisting."""
    verts, faces = [], []
    for pl in polylines:
        pl = np.asarray(pl, dtype=float)
        m = len(pl)
        if m < 2:
            continue
        tang = np.gradient(pl, axis=0)
        norms = np.linalg.norm(tang, axis=1)
        if np.any(norms < 1e-12):
            raise ValueError("A polyline has repeated points.")
        tang = tang / norms[:, None]
        h = np.array([0.0, 0.0, 1.0]) if abs(tang[0][2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        nrm = np.cross(tang[0], h)
        nrm /= np.linalg.norm(nrm)
        base = len(verts)
        for i in range(m):
            if i > 0:
                nrm = nrm - (nrm @ tang[i]) * tang[i]
                nrm /= np.linalg.norm(nrm)
            bn = np.cross(tang[i], nrm)
            for k in range(segments):
                a_ = 2.0 * math.pi * k / segments
                verts.append(tuple(float(c) for c in
                                   pl[i] + radius * (math.cos(a_) * nrm + math.sin(a_) * bn)))
        for i in range(m - 1):
            for k in range(segments):
                k2 = (k + 1) % segments
                faces.append((base + i * segments + k, base + i * segments + k2,
                              base + (i + 1) * segments + k2, base + (i + 1) * segments + k))
    return verts, faces


def plan_angle_arcs(observer, gw_vector=None, pulsar_vectors=(), base=1.0, n=48):
    """
    The arcs of the geometry diagram, centered on the observer. theta: from +z to the
    direction the wave travels (gw_vector). phi: in the horizontal plane, from +x
    counterclockwise to the horizontal part of that direction. zeta: between the first
    two pulsar vectors. Radii are ARC_FRACTIONS times `base`. Returns (arcs, notes);
    each arc is a dict with "kind", "points", "angle_deg", "mid" (unit direction of its
    midpoint) and "radius", and notes explains any arc that was left out.
    """
    o = np.asarray(observer, dtype=float)
    arcs, notes = [], []
    if gw_vector is not None:
        nv = np.asarray(gw_vector, dtype=float)
        nv = nv / np.linalg.norm(nv)
        r = ARC_FRACTIONS["theta"] * base
        try:
            pts, ang, mid = arc_points(o, [0.0, 0.0, 1.0], nv, r, n)
            arcs.append({"kind": "theta", "points": pts, "angle_deg": math.degrees(ang),
                         "mid": mid, "radius": r})
        except ValueError:
            notes.append("the wave travels along the z axis, so there is no theta arc")
        sin_t = float(math.hypot(nv[0], nv[1]))
        phi = math.atan2(nv[1], nv[0]) % (2.0 * math.pi)
        if sin_t < 0.05:
            notes.append("the wave travels along the z axis, so phi is undefined and there "
                         "is no phi arc")
        elif phi < 0.03 or phi > 2.0 * math.pi - 0.03:
            notes.append("phi is about zero (the wave lies in the x-z plane), so there is "
                         "no phi arc")
        else:
            r = ARC_FRACTIONS["phi"] * base
            arcs.append({"kind": "phi", "points": planar_arc_points(o, r, phi, n),
                         "angle_deg": math.degrees(phi),
                         "mid": np.array([math.cos(phi / 2.0), math.sin(phi / 2.0), 0.0]),
                         "radius": r})
    if len(pulsar_vectors) >= 2:
        r = ARC_FRACTIONS["zeta"] * base
        try:
            pts, ang, mid = arc_points(o, pulsar_vectors[0], pulsar_vectors[1], r, n)
            arcs.append({"kind": "zeta", "points": pts, "angle_deg": math.degrees(ang),
                         "mid": mid, "radius": r})
        except ValueError:
            notes.append("the first two pulsars are in the same (or opposite) direction, so "
                         "there is no zeta arc")
    return arcs, notes


def _remove_old(name):
    coll = bpy.data.collections.get(name)
    if coll is not None:
        for obj in list(coll.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(coll)
    prefix = name + "_"
    for mesh in [m for m in bpy.data.meshes if m.users == 0 and m.name.startswith(prefix)]:
        bpy.data.meshes.remove(mesh)
    for cur in [c for c in bpy.data.curves if c.users == 0 and c.name.startswith(prefix)]:
        bpy.data.curves.remove(cur)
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


def _add_tubes(coll, name, polylines, radius, mat):
    verts, faces = tubes_data(polylines, radius)
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    return obj


def _load_font(path):
    """Load a font file for the text labels; returns the font, or None after a warning."""
    try:
        return bpy.data.fonts.load(path, check_existing=True)
    except Exception as e:
        print(f"[gwbpy] WARNING: could not load the font {path} ({e}); using Blender's "
              f"default font.")
        return None


def _add_hat(coll, name, parent, size, mat, font):
    """A circumflex (hat) above a text label, as a child of the label so that it
    follows the label as it turns to face the camera."""
    curve = bpy.data.curves.new(f"{name}_curve", 'FONT')
    curve.body = "^"
    curve.size = float(size)
    try:
        curve.align_x = 'CENTER'
        curve.align_y = 'CENTER'
    except Exception:
        pass
    if font is not None:
        curve.font = font
    curve.materials.append(mat)
    obj = bpy.data.objects.new(name, curve)
    coll.objects.link(obj)
    obj.parent = parent
    obj.location = (0.0, 0.55 * float(size), 0.0)
    return obj


def _add_label(coll, name, text, position, size, mat, cam, font=None):
    """A text object that faces the camera (the camera helpers re-aim it)."""
    curve = bpy.data.curves.new(f"{name}_curve", 'FONT')
    curve.body = text
    curve.size = float(size)
    if font is not None:
        curve.font = font
    try:
        curve.align_x = 'CENTER'
        curve.align_y = 'CENTER'
    except Exception:
        pass
    curve.materials.append(mat)
    obj = bpy.data.objects.new(name, curve)
    coll.objects.link(obj)
    obj.location = tuple(float(c) for c in position)
    obj["gwbpy_faces_camera"] = 1
    if cam is not None:
        con = obj.constraints.new('COPY_ROTATION')
        con.name = "gwbpy_face"
        con.target = cam
    else:
        obj.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    return obj


def draw_pta_geometry(pulsars=True, gw=True, pulsar_fraction=1.0, gw_length=None,
                      pulsar_color="#e8e8e8", gw_color="#ff6644", thickness=None,
                      head_scale=12.0, glow=2.0, axes=False, axes_length=None,
                      axes_color="#9a9a9a", arcs=False, labels=False, arc_radius=None,
                      arc_color=None, label_color=None, label_size=None, greek=True,
                      label_font=None, gw_label=None, gw_hat=True,
                      pta_name="gwbpy_pta", replace=True, name="gwbpy_geometry"):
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
    spikes stay visible.

    Optional extras, to get closer to a textbook diagram: axes draws the x, y and z
    axes; arcs draws the angle theta (from +z to the wave direction), the angle phi
    (in the horizontal plane, from +x to the horizontal part of the wave direction)
    and the angle zeta (between the first two pulsar arrows), plus two dashed lines
    that drop from the GW arrow's tip to the horizontal plane and back to the
    observer; labels adds text for the axes, the angles and the GW arrow. Text
    objects face the camera: call frame_scene() afterwards, which re-aims them.
    Labels use Blender's default font unless label_font names a font file (for
    example C:/Windows/Fonts/arial.ttf on Windows). If a Greek letter looks wrong or
    shows up as a box, try another font, or greek=False for the words theta, phi and
    zeta. The GW arrow is labeled with Omega and a hat (a separate caret drawn above
    it). Other symbols (L_a and L_b, psi, the unit vectors m and n) are easier to add
    on top of a render in a drawing program.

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
        axes (+x, +y, +z).
    axes_length : float, optional
        Length of each axis arrow (default 1.15 times the longest pulsar or GW arrow).
    axes_color : tuple or str
        Color of the axis arrows, as (r, g, b) numbers from 0 to 1 or a hex string.
    arcs : bool
        Draw the angle arcs and the dashed lines (see above). Arcs that are not
        defined for this scene (for example theta and phi when no binary is present,
        or zeta with fewer than two pulsar arrows) are left out, with a note.
    labels : bool
        Add text labels: x, y and z on the axes (if axes is True), theta, phi and zeta
        on the arcs (if arcs is True), and GW at the tip of the GW arrow.
    arc_radius : float, optional
        Base length of the arcs (default: the longest arrow). The arcs use 40% of it
        for theta, 35% for phi and 30% for zeta.
    arc_color : tuple or str, optional
        Color of the arcs and dashed lines (default: axes_color).
    label_color : tuple or str, optional
        Color of the text (default: axes_color; the GW label uses gw_color).
    label_size : float, optional
        Text height in Blender units (default 7% of the longest arrow).
    greek : bool
        Write the angles as Greek letters (True) or as the words theta, phi, zeta.
    label_font : str, optional
        Path of a font file (.ttf or .otf) for the text labels (default: Blender's
        own font). Windows keeps its fonts in C:/Windows/Fonts.
    gw_label : str, optional
        Text for the GW arrow (default: a capital Omega, or the word Omega when
        greek is False). Use "GW" for plain text.
    gw_hat : bool
        Draw a hat above the Omega label (a separate caret, which follows the label
        as it turns to face the camera). Ignored for other texts.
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
    for label, val in (("axes_length", axes_length), ("arc_radius", arc_radius),
                       ("label_size", label_size)):
        if val is not None and val <= 0:
            raise ValueError(f"{label} must be positive.")
    rgba(pulsar_color)
    rgba(gw_color)
    rgba(axes_color)
    for col in (arc_color, label_color):
        if col is not None:
            rgba(col)
    font_path = None
    if label_font is not None:
        font_path = os.path.abspath(os.path.expanduser(str(label_font)))
        if not os.path.isfile(font_path):
            raise ValueError(f"Font file not found: {font_path}")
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
    size = float(label_size) if label_size is not None else 0.07 * ref
    if replace:
        _remove_old(name)

    coll = bpy.data.collections.new(name)
    scene.collection.children.link(coll)
    pmat = make_material(f"{name}_pulsar_mat", pulsar_color, emission=glow,
                         roughness=1.0, specular=0.0)
    gmat = make_material(f"{name}_gw_mat", gw_color, emission=glow,
                         roughness=1.0, specular=0.0)
    label_jobs = []     # (object name, text, position, material)
    gw_hat_on = False
    gw_arrow = None
    for a in arrows:
        if a["kind"] == "pulsar":
            _add_arrow(coll, f"{name}_psr{chosen[a['index']]}", pmat, a["start"], a["end"],
                       thick, head_scale)
        else:
            _add_arrow(coll, f"{name}_gw", gmat, a["start"], a["end"], thick, head_scale)
            gw_arrow = a

    lmat = None
    if labels:
        lmat = make_material(f"{name}_label_mat", label_color or axes_color, emission=glow,
                             roughness=1.0, specular=0.0)
        if gw_arrow is not None:
            ug = gw_arrow["end"] - gw_arrow["start"]
            ug = ug / np.linalg.norm(ug)
            gw_text = gw_label if gw_label is not None else (GREEK_OMEGA if greek else "Omega")
            gw_hat_on = bool(gw_hat) and gw_text in (GREEK_OMEGA, "Omega")
            label_jobs.append((f"{name}_label_gw", gw_text, gw_arrow["end"] + ug * 1.5 * size, gmat))

    if axes:
        alen = float(axes_length) if axes_length is not None else 1.15 * ref
        amat = make_material(f"{name}_axes_mat", axes_color, emission=glow,
                             roughness=1.0, specular=0.0)
        for label, vec in (("x", (1.0, 0.0, 0.0)), ("y", (0.0, 1.0, 0.0)),
                           ("z", (0.0, 0.0, 1.0))):
            _add_arrow(coll, f"{name}_axis_{label}", amat, observer,
                       observer + np.array(vec) * alen, thick, head_scale)
            if labels:
                label_jobs.append((f"{name}_label_{label}", label,
                                   observer + np.array(vec) * (alen + 1.1 * size), lmat))
        print(f"[gwbpy] Axis arrows x, y, z of length {alen:.3g} from the observer.")
    elif labels:
        print("[gwbpy] NOTE: labels for x, y and z need axes=True.")

    if arcs:
        base = float(arc_radius) if arc_radius is not None else ref
        gwv = None if gw_arrow is None else gw_arrow["end"] - gw_arrow["start"]
        pvs = [a["end"] - observer for a in arrows if a["kind"] == "pulsar"]
        planned, notes = plan_angle_arcs(observer, gwv, pvs, base)
        for note in notes:
            print(f"[gwbpy] NOTE: {note}.")
        if gwv is None:
            print("[gwbpy] NOTE: without a GW arrow there are no theta and phi arcs.")
        if len(pvs) < 2:
            print("[gwbpy] NOTE: the zeta arc needs two pulsar arrows.")
        if planned:
            cmat = make_material(f"{name}_arcs_mat", arc_color or axes_color, emission=glow,
                                 roughness=1.0, specular=0.0)
            words = GREEK if greek else PLAIN
            for arc in planned:
                _add_tubes(coll, f"{name}_arc_{arc['kind']}", [arc["points"]], 0.8 * thick, cmat)
                if labels:
                    label_jobs.append((f"{name}_label_{arc['kind']}", words[arc["kind"]],
                                       observer + arc["mid"] * arc["radius"] * 1.22, lmat))
            if gw_arrow is not None and any(a["kind"] == "phi" for a in planned):
                dashes = projection_polylines(observer, gw_arrow["end"])
                if dashes:
                    _add_tubes(coll, f"{name}_projection", dashes, 0.6 * thick, cmat)
            print("[gwbpy] Angle arcs: " + ", ".join(f"{a['kind']} = {a['angle_deg']:.1f} deg"
                                                     for a in planned) + ".")

    if label_jobs:
        try:
            cam = scene.camera
            font = _load_font(font_path) if font_path else None
            made = {}
            for oname, text, pos, mat in label_jobs:
                made[oname] = _add_label(coll, oname, text, pos, size, mat, cam, font)
            hat_parent = made.get(f"{name}_label_gw")
            if hat_parent is not None and gw_hat_on:
                _add_hat(coll, f"{name}_label_gw_hat", hat_parent, size, gmat, font)
            print(f"[gwbpy] Added {len(label_jobs)} text label(s) of height {size:.3g}; they "
                  f"face the camera (call frame_scene() to re-aim them).")
        except Exception as e:
            print(f"[gwbpy] WARNING: could not create the text labels ({e}); the rest of the "
                  f"figure is drawn.")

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
    """Checks the arrow and angle geometry outside Blender. Returns True if everything passes."""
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

    # 4. Arcs: constant radius, right endpoints, equal steps, in one plane; planar arcs
    #    that can pass 180 degrees; degenerate cases raise.
    ok, tested = True, 0
    for _ in range(30):
        u, v = rng.normal(size=3), rng.normal(size=3)
        c = rng.normal(size=3) * 5.0
        r = rng.uniform(0.5, 5.0)
        un, vn = u / np.linalg.norm(u), v / np.linalg.norm(v)
        want = math.acos(float(np.clip(un @ vn, -1.0, 1.0)))
        if want < 0.05 or want > math.pi - 1e-2:
            continue
        pts, ang, mid = arc_points(c, u, v, r, 40)
        nrm = np.cross(un, vn)
        nrm /= np.linalg.norm(nrm)
        steps = [math.acos(float(np.clip(((pts[i] - c) @ (pts[i + 1] - c)) / r ** 2, -1.0, 1.0)))
                 for i in range(len(pts) - 1)]
        ok = (ok and np.allclose(np.linalg.norm(pts - c, axis=1), r)
              and np.allclose(pts[0], c + r * un) and np.allclose(pts[-1], c + r * vn)
              and abs(ang - want) < 1e-9 and abs(np.linalg.norm(mid) - 1.0) < 1e-9
              and np.allclose((pts - c) @ nrm, 0.0, atol=1e-9)
              and np.allclose(steps, want / (len(pts) - 1), atol=1e-6))
        tested += 1
    pp = planar_arc_points((1.0, 2.0, 3.0), 2.0, math.radians(220.0), 60)
    angs = np.unwrap(np.arctan2(pp[:, 1] - 2.0, pp[:, 0] - 1.0))
    ok = (ok and tested >= 15 and np.allclose(np.linalg.norm(pp[:, :2] - [1.0, 2.0], axis=1), 2.0)
          and np.allclose(pp[:, 2], 3.0) and np.allclose(pp[0], [3.0, 2.0, 3.0])
          and abs(angs[-1] - angs[0] - math.radians(220.0)) < 1e-9 and np.all(np.diff(angs) > 0))
    errs = 0
    for args in (((0, 0, 0), (0, 0, 1), (0, 0, 2), 1.0), ((0, 0, 0), (0, 0, 1), (0, 0, -1), 1.0),
                 ((0, 0, 0), (0, 0, 0), (1, 0, 0), 1.0)):
        try:
            arc_points(*args)
        except ValueError:
            errs += 1
    check("angle arcs have constant radius, start and end in the right directions, step "
          "evenly, lie in one plane, can pass 180 degrees (phi), and degenerate cases raise",
          ok and errs == 3, f"{tested} random arcs")

    # 5. The arcs of the diagram: theta, phi and zeta have the right sizes and ends.
    o = np.array([3.0, -2.0, 1.0])
    arcs5, notes5 = plan_angle_arcs(o, n * 10.0, [pa, pb], base=20.0)
    by = {a["kind"]: a for a in arcs5}
    unit = lambda p: (p - o) / np.linalg.norm(p - o)
    ok = (set(by) == {"theta", "phi", "zeta"} and not notes5
          and abs(by["theta"]["angle_deg"] - 60.0) < 1e-9
          and abs(by["phi"]["angle_deg"] - 40.0) < 1e-9
          and abs(by["zeta"]["angle_deg"] - 50.0) < 1e-9
          and abs(by["theta"]["radius"] - 8.0) < 1e-12 and abs(by["phi"]["radius"] - 7.0) < 1e-12
          and abs(by["zeta"]["radius"] - 6.0) < 1e-12
          and np.allclose(unit(by["theta"]["points"][0]), [0, 0, 1])
          and np.allclose(unit(by["theta"]["points"][-1]), n)
          and np.allclose(unit(by["phi"]["points"][0]), [1, 0, 0])
          and np.allclose(unit(by["phi"]["points"][-1]), [math.cos(ph), math.sin(ph), 0])
          and np.allclose(unit(by["zeta"]["points"][0]), pa / np.linalg.norm(pa))
          and np.allclose(unit(by["zeta"]["points"][-1]), pb / np.linalg.norm(pb)))
    n220 = np.array([math.sin(th) * math.cos(math.radians(220)),
                     math.sin(th) * math.sin(math.radians(220)), math.cos(th)])
    arcs_b, _ = plan_angle_arcs(o, n220, [], base=20.0)
    by_b = {a["kind"]: a for a in arcs_b}
    ok = ok and abs(by_b["phi"]["angle_deg"] - 220.0) < 1e-9 and "zeta" not in by_b
    arcs_z, notes_z = plan_angle_arcs(o, [0, 0, 1.0], [pa, pb], base=20.0)
    ok = ok and [a["kind"] for a in arcs_z] == ["zeta"] and len(notes_z) == 2
    arcs_x, notes_x = plan_angle_arcs(o, [1.0, 0, 1.0], [pa, 2 * pa], base=20.0)
    ok = ok and [a["kind"] for a in arcs_x] == ["theta"] and len(notes_x) == 2
    check("the diagram's arcs measure theta = 60, phi = 40 and zeta = 50 degrees with the "
          "right end directions; phi can exceed 180, and an axis-aligned wave or collinear "
          "pulsars leave an arc out with a note", ok)

    # 6. The dashed lines and the tubes.
    tip = o + np.array([3.0, 4.0, 5.0])
    dashes = projection_polylines(o, tip)
    total = sum(float(np.linalg.norm(d[1] - d[0])) for d in dashes)
    foot = np.array([tip[0], tip[1], o[2]])
    on_line = all(np.allclose(np.cross(d[1] - d[0], foot - o), 0.0, atol=1e-9)
                  for d in dashes[:12]) and all(np.allclose(d[:, :2], tip[:2]) for d in dashes[12:])
    ok = (len(dashes) == 24 and abs(total - 0.55 * 10.0) < 1e-9 and on_line
          and projection_polylines(o, o + [0.0, 0.0, 5.0]) == []
          and projection_polylines(o, o + [3.0, 4.0, 0.0]) == [])
    for pl in (arc_points((0, 0, 0), (1, 0, 0), (0, 1, 0), 3.0, 20)[0],
               np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])):
        verts, faces = tubes_data([pl], 0.1, 6)
        vv = np.array(verts).reshape(len(pl), 6, 3)
        tg = np.gradient(pl, axis=0)
        tg /= np.linalg.norm(tg, axis=1, keepdims=True)
        for i in range(len(pl)):
            d = vv[i] - pl[i]
            ok = ok and np.allclose(np.linalg.norm(d, axis=1), 0.1) and np.allclose(d @ tg[i], 0.0, atol=1e-9)
        ok = ok and len(faces) == (len(pl) - 1) * 6 and max(max(f) for f in faces) == len(verts) - 1
    check("the dashed drop lines cover 55% of their length on the right lines, and the tubes "
          "have the right radius around, and perpendicular to, their center lines", ok)

    if verbose:
        print(f"{sum(results)} of {len(results)} checks passed.")
    return all(results)
