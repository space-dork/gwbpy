"""
gwbpy.camera

Camera helpers: frame the whole scene (or part of it) from a preset view,
fly between objects, or orbit around them.

The camera is a normal Blender camera named "gwbpy_camera", kept in a
collection called "gwbpy_camera" together with an empty
("gwbpy_camera_target") that it looks at through a Track To constraint.
Moves are made by keyframing the camera's location and the target's
location, so the camera always keeps looking at the target and never
flips. If you pass your own camera with camera="Name", gwbpy adds the same
Track To constraint to it (named "gwbpy_track") and moves it the same way;
give it no parent.

Framing uses a bounding sphere around the target, measured from the
objects' rest-shape bounding boxes at up to `samples` frames across the
animation. Objects that are hidden in the viewport are ignored, and objects
deformed by shape keys (such as the polarization grid) are measured in
their rest shape.
"""

import math
from numbers import Number

import numpy as np

try:
    import bpy
    from mathutils import Vector
except ImportError:
    bpy = None
    Vector = None

CAMERA_NAME = "gwbpy_camera"
TARGET_NAME = "gwbpy_camera_target"
RIG_COLLECTION = "gwbpy_camera"
CONSTRAINT_NAME = "gwbpy_track"

VIEWS = ("front", "back", "left", "right", "top", "bottom", "iso")

# Direction from the target toward the camera. "top" and "bottom" are nudged
# by a hair so the camera's up direction stays defined.
_VIEW_DIRS = {
    "front": (0.0, -1.0, 0.0),
    "back": (0.0, 1.0, 0.0),
    "right": (1.0, 0.0, 0.0),
    "left": (-1.0, 0.0, 0.0),
    "top": (0.0, -1e-3, 1.0),
    "bottom": (0.0, -1e-3, -1.0),
    "iso": (1.0, -1.2, 0.9),
}
_VIEW_ALIASES = {"side": "right", "persp": "iso", "perspective": "iso",
                 "isometric": "iso", "default": "iso"}
_TARGET_PREFIXES = {"pta": "gwbpy_pta", "ring": "gwbpy_ring", "rings": "gwbpy_ring",
                    "pulsar": "gwbpy_pulsar", "pulsars": "gwbpy_pulsar",
                    "spacetime": "gwbpy_spacetime", "sheet": "gwbpy_spacetime"}


# --- Pure helpers (no Blender needed) ---------------------------------------

def _is_number(v):
    return isinstance(v, Number) and not isinstance(v, bool)


def _is_point(t):
    if isinstance(t, (str, bytes)):
        return False
    try:
        return len(t) == 3 and all(_is_number(v) for v in t)
    except TypeError:
        return False


def _label(target):
    if target is None:
        return "all"
    if isinstance(target, str):
        return repr(target)
    if _is_point(target):
        return "point (%g, %g, %g)" % tuple(float(v) for v in target)
    if isinstance(target, (list, tuple)):
        return "[" + ", ".join(_label(t) for t in target) + "]"
    return repr(getattr(target, "name", target))


def _view_direction(view):
    """Unit vector from the target toward the camera."""
    if isinstance(view, str):
        low = view.strip().lower()
        key = _VIEW_ALIASES.get(low, low)
        if key not in _VIEW_DIRS:
            names = ", ".join(VIEWS)
            raise ValueError(f"Unknown view {view!r}. Use one of: {names}, or a "
                             f"direction (x, y, z) pointing from the target toward "
                             f"the camera.")
        d = np.array(_VIEW_DIRS[key], dtype=float)
    else:
        d = np.array(view, dtype=float)
        if d.shape != (3,):
            raise ValueError("A view direction must be three numbers (x, y, z).")
        n = float(np.linalg.norm(d))
        if n < 1e-12:
            raise ValueError("The view direction must not be zero.")
        if math.hypot(d[0], d[1]) < 1e-6 * n:
            d = d + np.array([0.0, -1e-3 * abs(d[2]), 0.0])
    return d / np.linalg.norm(d)


def _distance_for(radius_eff, half_angle):
    """Distance at which a sphere of radius_eff just fits a half angle."""
    return radius_eff / math.sin(half_angle)


def _fit_axis(cam_data, scene):
    rx = max(int(scene.render.resolution_x), 1)
    ry = max(int(scene.render.resolution_y), 1)
    fit = cam_data.sensor_fit
    auto = (fit == 'AUTO')
    if auto:
        fit = 'HORIZONTAL' if rx >= ry else 'VERTICAL'
    return rx, ry, fit, auto


def _half_angles(cam_data, scene):
    """(horizontal, vertical) half field of view, in radians."""
    rx, ry, fit, auto = _fit_axis(cam_data, scene)
    if fit == 'HORIZONTAL':
        half_x = math.atan(cam_data.sensor_width / (2.0 * cam_data.lens))
        half_y = math.atan(math.tan(half_x) * ry / rx)
    else:
        size = cam_data.sensor_width if auto else cam_data.sensor_height
        half_y = math.atan(size / (2.0 * cam_data.lens))
        half_x = math.atan(math.tan(half_y) * rx / ry)
    return half_x, half_y


def _ortho_scale(diameter, cam_data, scene):
    """Orthographic scale that fits `diameter` in the smaller image dimension."""
    rx, ry, fit, _ = _fit_axis(cam_data, scene)
    if fit == 'HORIZONTAL':
        return diameter * max(1.0, rx / ry)
    return diameter * max(1.0, ry / rx)


def _orbit_positions(center, dist, elevation_deg, turns, start_azimuth_deg, n):
    """Camera positions on a circle around `center` (n points, closed if turns=1)."""
    phi = math.radians(elevation_deg)
    th = math.radians(start_azimuth_deg) + 2.0 * math.pi * turns * np.linspace(0.0, 1.0, n)
    c = np.asarray(center, dtype=float)
    return c + dist * np.stack([math.cos(phi) * np.cos(th),
                                math.cos(phi) * np.sin(th),
                                np.full(n, math.sin(phi))], axis=1)


def _is_timed(item):
    """A stop with a frame: (target, frame) or (target, frame, view)."""
    if isinstance(item, (tuple, list)):
        if len(item) == 2 and _is_number(item[1]):
            return True
        if len(item) == 3 and _is_number(item[1]) and isinstance(item[2], str):
            return True
    return False


def _parse_stops(stops, default_view, hold, transition, start):
    """Return a list of (target, arrival_frame, view)."""
    if isinstance(stops, (str, bytes)) or _is_point(stops):
        items = [stops]
    else:
        items = list(stops)
    if not items:
        raise ValueError("stops is empty.")
    timed = [_is_timed(it) for it in items]
    if any(timed) and not all(timed):
        raise ValueError("Give either a frame for every stop, like ('pta', 120), "
                         "or for none of them.")
    out = []
    if all(timed):
        for it in items:
            view = it[2] if len(it) == 3 else default_view
            out.append((it[0], float(it[1]), view))
        for a, b in zip(out[:-1], out[1:]):
            if b[1] <= a[1]:
                raise ValueError("The stop frames must be increasing.")
    else:
        step = float(hold) + float(transition)
        if step <= 0 and len(items) > 1:
            raise ValueError("hold + transition must be positive for several stops.")
        for i, it in enumerate(items):
            out.append((it, float(start) + i * step, default_view))
    return out


def _check_margin(margin):
    if not _is_number(margin) or margin <= 0:
        raise ValueError("margin must be a positive number (1.0 = touching the edge).")


# --- Blender side -----------------------------------------------------------

def _need_bpy(fn_name):
    if bpy is None:
        raise RuntimeError(f"{fn_name}() must be called from inside Blender.")


def _is_frameable(obj):
    if obj.type != 'MESH' or obj.data is None or len(obj.data.vertices) == 0:
        return False
    try:
        return bool(obj.visible_get())
    except Exception:
        return not obj.hide_viewport


def _objects_of_name(name):
    key = str(name).strip()
    low = key.lower()
    found = {}
    if low in ("all", "scene"):
        for o in bpy.context.scene.objects:
            found[o.name] = o
        return found
    if low == "binary":
        for n in ("gwbpy_body1", "gwbpy_body2"):
            o = bpy.data.objects.get(n)
            if o is not None:
                found[o.name] = o
        if found:
            return found
    coll = bpy.data.collections.get(key)
    if coll is not None:
        for o in coll.all_objects:
            found[o.name] = o
        return found
    obj = bpy.data.objects.get(key)
    if obj is not None:
        found[obj.name] = obj
        for c in obj.children_recursive:
            found[c.name] = c
        return found
    prefix = _TARGET_PREFIXES.get(low, low)
    for c in bpy.data.collections:
        if c.name.lower().startswith(prefix):
            for o in c.all_objects:
                found[o.name] = o
    if not found:
        for o in bpy.data.objects:
            if o.name.lower().startswith(prefix):
                found[o.name] = o
    if not found:
        options = ", ".join(camera_targets(verbose=False))
        raise ValueError(f"Nothing called {name!r} was found in this file. "
                         f"Try one of: {options}.")
    return found


def _resolve(target):
    """Return ("point", array) or ("objects", [objects])."""
    if target is None:
        target = "all"
    if _is_point(target):
        return "point", np.array(target, dtype=float)
    items = list(target) if isinstance(target, (list, tuple)) else [target]
    found = {}
    for it in items:
        if isinstance(it, str):
            found.update(_objects_of_name(it))
        elif hasattr(it, "children_recursive") and hasattr(it, "type"):
            found[it.name] = it
            for c in it.children_recursive:
                found[c.name] = c
        else:
            raise ValueError(f"Cannot use {it!r} as a camera target; use a name, an "
                             f"object, a list of names, or a point (x, y, z).")
    objs = [o for o in found.values() if _is_frameable(o)]
    if not objs:
        raise ValueError("There is nothing visible to frame. Create the scene first, "
                         "or check that the objects are not hidden.")
    return "objects", objs


def _world_points(objs, scene, samples):
    f0, f1 = int(scene.frame_start), int(scene.frame_end)
    n = max(int(samples), 1)
    if f1 > f0 and n > 1:
        frames = sorted({int(round(f)) for f in np.linspace(f0, f1, n)})
    else:
        frames = [int(scene.frame_current)]
    cur = scene.frame_current
    pts = []
    try:
        for f in frames:
            scene.frame_set(f)
            for obj in objs:
                mw = obj.matrix_world
                for corner in obj.bound_box:
                    v = mw @ Vector(corner)
                    pts.append((v.x, v.y, v.z))
    finally:
        scene.frame_set(cur)
    return np.array(pts, dtype=float)


def _bounds(objs, scene, samples, cache):
    """(center, radius) of a bounding sphere around the objects."""
    key = tuple(sorted(o.name for o in objs))
    if key not in cache:
        cache[key] = _world_points(objs, scene, samples)
    pts = cache[key]
    center = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
    return center, float(np.max(np.linalg.norm(pts - center, axis=1)))


def _compute_pose(target, view, margin, cam_data, scene, samples, radius, cache, sheet=None):
    pose = _compute_pose_base(target, view, margin, cam_data, scene, samples, radius, cache)
    if sheet is not None:
        direction = _view_direction(view)
        _sheet_limit(pose, [direction], cam_data, scene, sheet, _label(target))
        pose["position"] = pose["center"] + direction * pose["dist"]
    return pose


def _compute_pose_base(target, view, margin, cam_data, scene, samples, radius, cache):
    kind, data = _resolve(target)
    if kind == "point":
        center = np.asarray(data, dtype=float)
        if radius is not None:
            r = float(radius)
        else:
            r = 0.1 * _bounds(_resolve("all")[1], scene, samples, cache)[1]
        n_obj = 0
    else:
        center, r = _bounds(data, scene, samples, cache)
        n_obj = len(data)
    r = max(r, 1e-6)
    r_eff = r * float(margin)
    direction = _view_direction(view)
    if cam_data.type == 'ORTHO':
        dist = 3.0 * r_eff
        scale = _ortho_scale(2.0 * r_eff, cam_data, scene)
    else:
        dist = _distance_for(r_eff, min(_half_angles(cam_data, scene)))
        scale = None
    return {"center": center, "position": center + direction * dist, "dist": dist,
            "radius": r, "ortho_scale": scale, "n_objects": n_obj}


def _rig_collection(scene):
    coll = bpy.data.collections.get(RIG_COLLECTION)
    if coll is None:
        coll = bpy.data.collections.new(RIG_COLLECTION)
    if coll.name not in {c.name for c in scene.collection.children_recursive}:
        scene.collection.children.link(coll)
    return coll


def _get_rig(scene, camera, ortho, lens, keep_keyframes):
    """Find or create the camera and its look-at target; make it the scene camera."""
    coll = _rig_collection(scene)
    if camera is None:
        cam_obj = bpy.data.objects.get(CAMERA_NAME)
        if cam_obj is not None and cam_obj.type != 'CAMERA':
            raise ValueError(f"An object called {CAMERA_NAME!r} exists but is not a camera.")
        if cam_obj is None:
            cam_obj = bpy.data.objects.new(CAMERA_NAME, bpy.data.cameras.new(CAMERA_NAME))
    else:
        cam_obj = bpy.data.objects.get(camera) if isinstance(camera, str) else camera
        if cam_obj is None or getattr(cam_obj, "type", None) != 'CAMERA':
            raise ValueError(f"No camera object called {camera!r} was found.")
    if scene.objects.get(cam_obj.name) is None:
        coll.objects.link(cam_obj)

    tgt = bpy.data.objects.get(TARGET_NAME)
    if tgt is None:
        tgt = bpy.data.objects.new(TARGET_NAME, None)
        tgt.empty_display_type = 'PLAIN_AXES'
    if scene.objects.get(tgt.name) is None:
        coll.objects.link(tgt)

    for con in list(cam_obj.constraints):
        if con.name == CONSTRAINT_NAME:
            cam_obj.constraints.remove(con)
    con = cam_obj.constraints.new('TRACK_TO')
    con.name = CONSTRAINT_NAME
    con.target = tgt
    con.track_axis = 'TRACK_NEGATIVE_Z'
    con.up_axis = 'UP_Y'

    if not keep_keyframes:
        had = False
        for idb in (cam_obj, tgt, cam_obj.data):
            ad = idb.animation_data
            if ad is not None:
                if ad.action is not None:
                    had = True
                idb.animation_data_clear()
        if had:
            print(f"[gwbpy] NOTE: removed the existing keyframes on the camera "
                  f"'{cam_obj.name}' and its look-at target.")

    cam_data = cam_obj.data
    cam_data.type = 'ORTHO' if ortho else 'PERSP'
    if lens is not None:
        cam_data.lens = float(lens)
    scene.camera = cam_obj
    # Plots made by plot_residuals() always face the camera in use.
    for _o in bpy.data.objects:
        if _o.get("gwbpy_faces_camera"):
            _c = next((c for c in _o.constraints if c.name == "gwbpy_face"), None)
            if _c is None:
                _c = _o.constraints.new('COPY_ROTATION')
                _c.name = "gwbpy_face"
            _c.target = cam_obj
    return cam_obj, tgt


def _set_clip(cam_data, poses):
    near = max(1e-3, 0.01 * min(p["dist"] for p in poses))
    far = max(near * 10.0, 1.5 * max(p["dist"] + 2.0 * p["radius"] for p in poses))
    cam_data.clip_start = float(near)
    cam_data.clip_end = float(far)


def _apply(cam_obj, tgt, pose, frame=None):
    cam_obj.location = tuple(float(v) for v in pose["position"])
    tgt.location = tuple(float(v) for v in pose["center"])
    tgt.empty_display_size = float(max(0.03 * pose["radius"], 1e-3))
    if pose["ortho_scale"] is not None:
        cam_obj.data.ortho_scale = float(pose["ortho_scale"])
    if frame is not None:
        f = float(frame)
        cam_obj.keyframe_insert(data_path="location", frame=f)
        tgt.keyframe_insert(data_path="location", frame=f)
        if pose["ortho_scale"] is not None:
            cam_obj.data.keyframe_insert(data_path="ortho_scale", frame=f)


def _set_interp(idblock, mode):
    """Set the interpolation of every keyframe on an object or camera. Handles
    both the old action.fcurves API and Blender 4.4+/5.0 layered actions."""
    ad = getattr(idblock, "animation_data", None)
    if ad is None or ad.action is None:
        return
    action = ad.action
    if hasattr(action, "fcurves"):
        fcurves = list(action.fcurves)
    else:
        fcurves = []
        for layer in action.layers:
            for strip in layer.strips:
                for channelbag in strip.channelbags:
                    fcurves.extend(channelbag.fcurves)
    for fc in fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = mode


# --- Public functions ---------------------------------------------------------

SHEET_INSET = 0.96        # the camera frame may use this fraction of a sheet's half-size
SHEET_MIN_SCALE = 0.3     # never zoom in more than 1 / 0.3 = 3.3 times to hide a sheet's edge


def _cam_basis(direction):
    """(forward, right, up) of a camera placed `direction` away from its target and
    looking at it, with its up direction as close to +z as possible (as Track To does)."""
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    f = -d
    right = np.cross(f, np.array([0.0, 0.0, 1.0]))
    n = np.linalg.norm(right)
    right = np.array([1.0, 0.0, 0.0]) if n < 1e-9 else right / n
    return f, right, np.cross(right, f)


def sheet_footprint(center, direction, dist, extent, ortho, z_plane):
    """
    Where the four corners of the camera frame meet the plane z = z_plane, for a
    camera at center + dist * direction looking at `center`. `extent` is (tan of
    the half field of view in x, in y) for a perspective camera, or (half-width,
    half-height) for an orthographic one. Returns an array (4, 3); a corner whose
    ray never meets the plane (it looks past the horizon) is NaN.
    """
    c = np.asarray(center, dtype=float)
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    f, right, up = _cam_basis(d)
    cam = c + d * float(dist)
    pts = np.full((4, 3), np.nan)
    k = 0
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            if ortho:
                o = cam + sx * extent[0] * right + sy * extent[1] * up
                r = f
            else:
                o = cam
                r = f + sx * extent[0] * right + sy * extent[1] * up
            if abs(r[2]) > 1e-12:
                t = (float(z_plane) - o[2]) / r[2]
                if t > 0.0:
                    pts[k] = o + t * r
            k += 1
    return pts


def _footprint_fill(pts, rect_center, rect_half):
    """How much of a rectangular sheet's half-size the footprint uses (1 = reaches
    the edge); None if a corner misses the plane."""
    if np.any(np.isnan(pts)):
        return None
    u = np.maximum(np.abs(pts[:, 0] - rect_center[0]) / rect_half[0],
                   np.abs(pts[:, 1] - rect_center[1]) / rect_half[1])
    return float(np.max(u))


def largest_scale_inside(center, direction, dist, extent, ortho, z_plane,
                         rect_center, rect_half, inset=SHEET_INSET, s_min=SHEET_MIN_SCALE):
    """
    The largest scale s in [s_min, 1] that keeps the camera frame's footprint inside
    a rectangular sheet (using `inset` of its half-size). s multiplies the camera
    distance (perspective) or the frame size (orthographic). Returns (s, status):
    "ok" (already inside, s = 1), "zoomed" (0 < s < 1), "limit" (even s_min is not
    enough, s = s_min) or "horizon" (a corner looks past the plane's horizon, which
    no zoom can fix, s = 1).
    """
    def fill(sc):
        if ortho:
            p = sheet_footprint(center, direction, dist, (extent[0] * sc, extent[1] * sc), True, z_plane)
        else:
            p = sheet_footprint(center, direction, dist * sc, extent, False, z_plane)
        return _footprint_fill(p, rect_center, rect_half)

    f1 = fill(1.0)
    if f1 is None:
        return 1.0, "horizon"
    if f1 <= inset:
        return 1.0, "ok"
    f0 = fill(s_min)
    if f0 is None or f0 > inset:
        return s_min, "limit"
    lo, hi = s_min, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        fm = fill(mid)
        if fm is not None and fm <= inset:
            lo = mid
        else:
            hi = mid
    return lo, "zoomed"


def _ortho_half_extent(scale, cam_data, scene):
    rx, ry, fit, _ = _fit_axis(cam_data, scene)
    if fit == 'HORIZONTAL':
        w, h = scale, scale * ry / rx
    else:
        w, h = scale * rx / ry, scale
    return (w / 2.0, h / 2.0)


def _sheet_info(hide_edges):
    """The outline of a spacetime sheet in the scene: a dict with its center (x, y),
    half-sizes and height, or None (after a note) if there is none."""
    if not hide_edges:
        return None
    obj = None
    if hide_edges is True:
        obj = bpy.data.objects.get("gwbpy_spacetime_sheet")
        if obj is None:
            found = [o for o in bpy.data.objects
                     if o.type == 'MESH' and o.name.startswith("gwbpy") and o.name.endswith("_sheet")]
            if len(found) == 1:
                obj = found[0]
            elif found:
                print("[gwbpy] NOTE: hide_edges=True found several sheets (" +
                      ", ".join(o.name for o in found) + "); pass the name of one, for "
                      "example hide_edges=\"" + found[0].name[:-6] + "\".")
                return None
    else:
        key = str(hide_edges)
        obj = bpy.data.objects.get(key + "_sheet") or bpy.data.objects.get(key)
    if obj is None or obj.type != 'MESH' or len(obj.data.vertices) == 0:
        print("[gwbpy] NOTE: hide_edges found no spacetime sheet in this file, so the camera "
              "is framed as usual. Make one with animate_spacetime() first.")
        return None
    n = len(obj.data.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(float)
    mw = obj.matrix_world
    lo = mw @ Vector(tuple(float(v) for v in co.min(axis=0)))
    hi = mw @ Vector(tuple(float(v) for v in co.max(axis=0)))
    half = (abs(hi.x - lo.x) / 2.0, abs(hi.y - lo.y) / 2.0)
    if half[0] <= 0.0 or half[1] <= 0.0:
        print(f"[gwbpy] NOTE: the sheet '{obj.name}' has no size, so hide_edges is ignored.")
        return None
    return {"center": ((hi.x + lo.x) / 2.0, (hi.y + lo.y) / 2.0), "half": half,
            "z": float((hi.z + lo.z) / 2.0), "name": obj.name}


def _sheet_limit(pose, directions, cam_data, scene, sheet, label=""):
    """Zoom in (never out) just enough that the camera frame stays inside the sheet,
    for every view direction given. Changes the pose in place and says what it did."""
    ortho = cam_data.type == 'ORTHO'
    if ortho:
        extent = _ortho_half_extent(pose["ortho_scale"], cam_data, scene)
    else:
        ha, hb = _half_angles(cam_data, scene)
        extent = (math.tan(ha), math.tan(hb))
    results = [largest_scale_inside(pose["center"], d, pose["dist"], extent, ortho,
                                    sheet["z"], sheet["center"], sheet["half"])
               for d in directions]
    s = min(r[0] for r in results)
    states = {r[1] for r in results}
    if s < 1.0:
        if ortho:
            pose["ortho_scale"] = float(pose["ortho_scale"]) * s
        else:
            pose["dist"] = float(pose["dist"]) * s
    tag = f"[gwbpy] hide_edges ({label}): " if label else "[gwbpy] hide_edges: "
    if "horizon" in states:
        print(tag + "from this view the top of the frame looks past the horizon of the sheet's "
              "plane, so zooming in cannot hide the far edge. Use a steeper view (view='iso' "
              "or 'top', or a higher elevation_deg for camera_orbit), a longer lens "
              "(lens=85), or a bigger sheet.")
    if "limit" in states:
        print(tag + f"the target is too close to the sheet's edge to hide it without zooming "
              f"in more than {1.0 / SHEET_MIN_SCALE:.1f}x; zoomed in {1.0 / s:.1f}x (the limit) "
              f"and the edge may still show. Enlarge the sheet (size=...) or move sheet_center.")
    elif s < 1.0:
        print(tag + f"zoomed in {1.0 / s:.2f}x so that the frame stays inside the sheet "
              f"'{sheet['name']}'. A target that fills the frame is cropped by this.")
    elif "ok" in states and "horizon" not in states:
        print(tag + f"the frame already stays inside the sheet '{sheet['name']}'.")
    return s


def camera_targets(verbose=True):
    """
    List the names that can be used as camera targets in this file: "all",
    "binary" (if one exists), and the top-level gwbpy collections. A target
    can also be any object or collection name, a name prefix, a list of
    these, or a point (x, y, z). Returns the list of names.

    Parameters
    ----------
    verbose : bool
        Print the list of targets and the available views (default True);
        False only returns the list.
    """
    _need_bpy("camera_targets")
    names = ["all"]
    if any(bpy.data.objects.get(n) is not None for n in ("gwbpy_body1", "gwbpy_body2")):
        names.append("binary")
    colls = [c for c in bpy.data.collections
             if c.name.startswith("gwbpy") and c.name != RIG_COLLECTION]
    child_names = {ch.name for c in colls for ch in c.children}
    names.extend(sorted(c.name for c in colls if c.name not in child_names))
    if verbose:
        print("[gwbpy] Camera targets in this file: " + ", ".join(names) + ".")
        print("[gwbpy] Views: " + ", ".join(VIEWS) + " (or a direction (x, y, z)). "
              "A target can also be a point (x, y, z), an object, or a list of names.")
    return names


def frame_scene(target="all", view="iso", margin=1.15, ortho=False, lens=None,
                camera=None, radius=None, samples=24, keep_keyframes=False,
                hide_edges=False):
    """
    Place the camera so that a target fills the view, from a preset angle.

    With no arguments, the whole scene is framed from a three-quarter view.
    Animated objects are sampled across the clip, so something that moves
    (an orbiting binary, a traveling pulse) is not cut off. Calling it again
    moves the same camera. In the 3D view, press numpad 0 to look through it.

    Parameters
    ----------
    target : str, object, list or tuple
        What to frame: "all" (default), "binary" (the two bodies), a
        collection or object name, a name prefix (for example "gwbpy_pta",
        or the shorthands "pta", "ring", "pulsar"), a list of these, or a
        point (x, y, z). camera_targets() lists what is in the file.
    view : str or tuple
        "front" (looking along +y, as numpad 1), "back", "left", "right",
        "top", "bottom" or "iso" (default, a three-quarter view from +x, -y,
        +z), or a direction (x, y, z) from the target toward the camera.
    margin : float
        Room around the target (1.0 = touching the edge of the frame).
    ortho : bool
        Use an orthographic camera (no perspective), good for judging
        spacing and distances.
    lens : float, optional
        Focal length in mm (perspective only). Default: the camera's
        current lens (50 mm for a new camera).
    camera : str, optional
        Name of one of your own cameras to use instead of "gwbpy_camera".
        gwbpy adds a Track To constraint to it and moves it. Give it no parent.
    radius : float, optional
        Size of the framed region when the target is a point (default: a
        tenth of the whole scene).
    samples : int
        Number of frames sampled to find where animated objects go.
    keep_keyframes : bool
        Keep existing keyframes on the camera. They will override the new
        position, so the default is to remove them.
    hide_edges : bool or str
        Zoom in, if needed, so that the camera frame stays inside a spacetime
        sheet (made with animate_spacetime), which gives the impression that the
        sheet goes on forever. True uses the sheet named "gwbpy_spacetime" (or the
        only sheet in the file); a string is the name you gave the sheet. It never
        zooms out, stops at 3.3 times closer than the normal framing, and keeps 4%
        in from the sheet's edge. It works from the flat outline of the sheet
        (ripples and dents are ignored). If the view looks toward or past the
        sheet's horizon, or the target is near its edge, it says so instead of
        failing, and the edge may still show.

    Returns the camera object.
    """
    _need_bpy("frame_scene")
    _check_margin(margin)
    scene = bpy.context.scene
    cam_obj, tgt = _get_rig(scene, camera, ortho, lens, keep_keyframes)
    sheet = _sheet_info(hide_edges)
    pose = _compute_pose(target, view, margin, cam_obj.data, scene, samples, radius, {}, sheet)
    _set_clip(cam_obj.data, [pose])
    _apply(cam_obj, tgt, pose)
    bpy.context.view_layer.update()

    c = pose["center"]
    view_name = view if isinstance(view, str) else "custom"
    kind = "orthographic" if ortho else f"perspective, {cam_obj.data.lens:g} mm lens"
    print(f"[gwbpy] Camera '{cam_obj.name}': {_label(target)} from the {view_name} view; "
          f"center ({c[0]:.3g}, {c[1]:.3g}, {c[2]:.3g}), radius {pose['radius']:.3g}, "
          f"distance {pose['dist']:.3g} units ({kind}). In the 3D view, press numpad 0 "
          f"to look through it.")
    return cam_obj


def camera_tour(stops, view="iso", hold=60.0, transition=40.0, start=None,
                margin=1.2, ortho=False, lens=None, camera=None, radius=None,
                samples=24, ease=True, hide_edges=False):
    """
    Keyframe the camera to fly between targets, holding on each one.

    stops can be a list of targets, which are spaced automatically:

        gwbpy.camera_tour(["all", "binary", "pta"], hold=80, transition=40)

    or a list with a frame for each stop (the frame where the camera
    arrives), optionally with its own view:

        gwbpy.camera_tour([("all", 1), ("binary", 150, "top"), ("pta", 300)])

    The camera holds on a stop, then moves so that it arrives at the next
    stop's frame; a move takes up to `transition` frames. The camera looks
    at an empty that moves too, so it never flips. This rebuilds the
    camera's animation, and does not change the scene's frame range.

    Parameters
    ----------
    stops : list
        Targets (see frame_scene), or (target, frame) or (target, frame,
        view) tuples. Do not mix the two forms. Frames must increase.
    view : str or tuple
        Default view for stops that do not give their own.
    hold : float
        Frames to stay on each stop (targets-only form).
    transition : float
        Length of each move, in frames (shortened if stops are closer).
    start : float, optional
        Arrival frame of the first stop (targets-only form). Default: the
        scene's start frame.
    margin, ortho, lens, camera, radius, samples :
        As in frame_scene().
    ease : bool
        Smooth starts and stops (default). False gives constant speed.
    hide_edges : bool or str
        Zoom in, if needed, so that the camera frame stays inside a spacetime
        sheet (made with animate_spacetime), which gives the impression that the
        sheet goes on forever. True uses the sheet named "gwbpy_spacetime" (or the
        only sheet in the file); a string is the name you gave the sheet. It never
        zooms out, stops at 3.3 times closer than the normal framing, and keeps 4%
        in from the sheet's edge. It works from the flat outline of the sheet
        (ripples and dents are ignored). If the view looks toward or past the
        sheet's horizon, or the target is near its edge, it says so instead of
        failing, and the edge may still show.

    Returns the camera object.
    """
    _need_bpy("camera_tour")
    _check_margin(margin)
    if hold < 0 or transition < 0:
        raise ValueError("hold and transition must not be negative.")
    scene = bpy.context.scene
    cur = scene.frame_current
    parsed = _parse_stops(stops, view, float(hold), float(transition),
                          scene.frame_start if start is None else start)
    cam_obj, tgt = _get_rig(scene, camera, ortho, lens, keep_keyframes=False)
    cache = {}
    sheet = _sheet_info(hide_edges)
    poses = [_compute_pose(t, v, margin, cam_obj.data, scene, samples, radius, cache, sheet)
             for t, _, v in parsed]
    _set_clip(cam_obj.data, poses)

    keys = []
    for i, pose in enumerate(poses):
        frame = parsed[i][1]
        keys.append((frame, pose))
        if i + 1 < len(parsed):
            nxt = parsed[i + 1][1]
            depart = nxt - min(float(transition), nxt - frame)
            if depart > frame + 1e-9:
                keys.append((depart, pose))
    for frame, pose in keys:
        _apply(cam_obj, tgt, pose, frame)

    mode = 'BEZIER' if ease else 'LINEAR'
    for idb in (cam_obj, tgt, cam_obj.data):
        _set_interp(idb, mode)
    scene.frame_set(cur)
    bpy.context.view_layer.update()

    print(f"[gwbpy] Camera tour on '{cam_obj.name}' with {len(parsed)} stop(s); "
          f"moves take up to {transition:g} frames:")
    for t, frame, v in parsed:
        view_name = v if isinstance(v, str) else "custom"
        print(f"    frame {frame:g}: {_label(t)} ({view_name} view)")
    if any(b[1] - a[1] < transition for a, b in zip(parsed[:-1], parsed[1:])):
        print("[gwbpy] NOTE: some stops are closer together than `transition`, so "
              "those moves are shorter.")
    if parsed[-1][1] > scene.frame_end:
        print(f"[gwbpy] NOTE: the last stop is at frame {parsed[-1][1]:g}, after the "
              f"scene's end frame ({scene.frame_end}).")
    print("[gwbpy] In the 3D view, press numpad 0 to look through the camera, then play.")
    return cam_obj


def camera_orbit(target="all", turns=1.0, elevation_deg=25.0, start=None, end=None,
                 start_azimuth_deg=-90.0, margin=1.2, ortho=False, lens=None,
                 camera=None, radius=None, samples=24, hide_edges=False):
    """
    Keyframe a slow turntable move: the camera circles the target at a
    constant distance and height, always looking at its center.

    Parameters
    ----------
    target : str, object, list or tuple
        What to circle (see frame_scene).
    turns : float
        Number of full circles (negative reverses the direction). Seen from
        above, positive turns go counterclockwise.
    elevation_deg : float
        Camera height angle above the horizontal (between -89 and 89).
    start, end : float, optional
        First and last frame of the move (default: the scene's frame range).
    start_azimuth_deg : float
        Where the circle starts, measured from +x seen from above (default
        -90: in front of the target, like the front view).
    hide_edges : bool or str
        Zoom in, if needed, so that the camera frame stays inside a spacetime
        sheet (made with animate_spacetime), which gives the impression that the
        sheet goes on forever. True uses the sheet named "gwbpy_spacetime" (or the
        only sheet in the file); a string is the name you gave the sheet. It never
        zooms out, stops at 3.3 times closer than the normal framing, and keeps 4%
        in from the sheet's edge. It works from the flat outline of the sheet
        (ripples and dents are ignored). If the view looks toward or past the
        sheet's horizon, or the target is near its edge, it says so instead of
        failing, and the edge may still show.
    margin, ortho, lens, camera, radius, samples :
        As in frame_scene().

    Returns the camera object.
    """
    _need_bpy("camera_orbit")
    _check_margin(margin)
    scene = bpy.context.scene
    f0 = float(scene.frame_start if start is None else start)
    f1 = float(scene.frame_end if end is None else end)
    if f1 <= f0:
        raise ValueError("end must be after start.")
    if abs(elevation_deg) >= 89.0:
        raise ValueError("elevation_deg must be between -89 and 89.")
    if turns == 0:
        raise ValueError("turns must not be zero.")
    cur = scene.frame_current
    cam_obj, tgt = _get_rig(scene, camera, ortho, lens, keep_keyframes=False)
    pose = _compute_pose(target, (1.0, 0.0, 0.0), margin, cam_obj.data, scene,
                         samples, radius, {})
    sheet = _sheet_info(hide_edges)
    if sheet is not None:
        _el = math.radians(elevation_deg)
        _dirs = [(math.cos(_el) * math.cos(a), math.cos(_el) * math.sin(a), math.sin(_el))
                 for a in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)]
        _sheet_limit(pose, _dirs, cam_obj.data, scene, sheet, _label(target))
    _set_clip(cam_obj.data, [pose])

    n = int(max(72 * abs(turns), 8)) + 1
    frames = np.linspace(f0, f1, n)
    pos = _orbit_positions(pose["center"], pose["dist"], elevation_deg, turns,
                           start_azimuth_deg, n)
    tgt.location = tuple(float(v) for v in pose["center"])
    tgt.empty_display_size = float(max(0.03 * pose["radius"], 1e-3))
    tgt.keyframe_insert(data_path="location", frame=f0)
    if pose["ortho_scale"] is not None:
        cam_obj.data.ortho_scale = float(pose["ortho_scale"])
    for fr, p in zip(frames, pos):
        cam_obj.location = tuple(float(v) for v in p)
        cam_obj.keyframe_insert(data_path="location", frame=float(fr))
    for idb in (cam_obj, tgt):
        _set_interp(idb, 'LINEAR')
    scene.frame_set(cur)
    bpy.context.view_layer.update()

    print(f"[gwbpy] Camera orbit on '{cam_obj.name}': {_label(target)}, {turns:g} turn(s) "
          f"from frame {f0:g} to {f1:g}, elevation {elevation_deg:g} deg, distance "
          f"{pose['dist']:.3g} units. In the 3D view, press numpad 0 to look through "
          f"the camera, then play.")
    return cam_obj


def self_test(verbose=True):
    """
    Checks the geometry and parsing helpers outside Blender. Returns True if
    everything passes.
    """
    from types import SimpleNamespace as NS
    results = []
    rng = np.random.default_rng(7)

    def check(name, ok, detail=""):
        results.append(bool(ok))
        if verbose:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    cam = NS(lens=50.0, sensor_width=36.0, sensor_height=24.0, sensor_fit='AUTO', type='PERSP')
    land = NS(render=NS(resolution_x=1920, resolution_y=1080))
    port = NS(render=NS(resolution_x=1080, resolution_y=1920))

    # 1. Field of view, landscape and portrait.
    hx, hy = _half_angles(cam, land)
    px, py = _half_angles(cam, port)
    t = 18.0 / 50.0
    ok = (abs(math.tan(hx) - t) < 1e-9 and abs(math.tan(hy) - t * 9 / 16) < 1e-9
          and abs(math.tan(py) - t) < 1e-9 and abs(math.tan(px) - t * 9 / 16) < 1e-9)
    check("field of view: 50 mm lens on a 36 mm sensor width, landscape and portrait", ok)

    # 2. A sphere at the computed distance fits the frame, and touches it at margin 1.
    worst, touch, cases = 0.0, 1.0, 0
    half = _half_angles(cam, land)
    for margin in (1.0, 1.3):
        for _ in range(8):
            c = rng.normal(size=3) * 20.0
            r = rng.uniform(0.5, 50.0)
            d = _view_direction(rng.normal(size=3))
            dist = _distance_for(r * margin, min(half))
            pos = c + d * dist
            fwd = -d
            right = np.cross(fwd, [0.0, 0.0, 1.0])
            if np.linalg.norm(right) < 1e-6:
                continue
            right /= np.linalg.norm(right)
            up = np.cross(right, fwd)
            p = rng.normal(size=(4000, 3))
            p /= np.linalg.norm(p, axis=1, keepdims=True)
            v = (c + p * r) - pos
            z = v @ fwd
            xn = (v @ right) / z / math.tan(half[0])
            yn = (v @ up) / z / math.tan(half[1])
            m = float(np.max(np.maximum(np.abs(xn), np.abs(yn))))
            worst = max(worst, m * margin)
            if margin == 1.0:
                touch = min(touch, m)
            cases += 1
    check("a sphere framed at the computed distance fits, and touches the edge at margin 1",
          cases > 0 and worst < 1.0 + 1e-9 and touch > 0.95,
          f"{cases} cases, largest fill {worst:.4f}, smallest touch {touch:.3f}")

    # 3. View directions.
    ok = True
    for name in VIEWS:
        ok = ok and abs(np.linalg.norm(_view_direction(name)) - 1.0) < 1e-12
    dtop, dbot = _view_direction("top"), _view_direction("bottom")
    ok = ok and math.hypot(dtop[0], dtop[1]) > 1e-4 and dtop[2] > 0.999 and dbot[2] < -0.999
    dz = _view_direction((0.0, 0.0, 5.0))
    ok = ok and math.hypot(dz[0], dz[1]) > 1e-4 and abs(np.linalg.norm(dz) - 1.0) < 1e-12
    try:
        _view_direction("sideways")
        ok = False
    except ValueError:
        pass
    check("view presets are unit vectors, straight-up views are nudged, bad names raise", ok)

    # 4. Tour stops.
    ok = True
    a = _parse_stops(["all", "binary", "pta"], "iso", 60.0, 40.0, 1)
    ok = ok and [x[1] for x in a] == [1.0, 101.0, 201.0] and all(x[2] == "iso" for x in a)
    b = _parse_stops([("all", 1), ("binary", 150, "top"), ((1, 2, 3), 300)], "iso", 60.0, 40.0, 1)
    ok = ok and [x[1] for x in b] == [1.0, 150.0, 300.0] and b[1][2] == "top" and b[0][2] == "iso"
    pts = _parse_stops([(0.0, 0.0, 0.0), (1.0, 2.0, 3.0)], "iso", 10.0, 10.0, 5)
    ok = ok and [x[1] for x in pts] == [5.0, 25.0]
    for bad in ([("all", 1), "binary"], [("all", 50), ("binary", 20)], []):
        try:
            _parse_stops(bad, "iso", 60.0, 40.0, 1)
            ok = False
        except ValueError:
            pass
    ok = ok and (not _is_timed(["a", "b"])) and _is_timed(("pta", 50)) and not _is_timed((1.0, 2.0, 3.0))
    check("tour stops parse: names are spaced automatically, (target, frame[, view]) works, mistakes raise", ok)

    # 5. Orbit path.
    c = np.array([1.0, 2.0, 3.0])
    pos = _orbit_positions(c, 50.0, 30.0, 1.0, -90.0, 73)
    ok = (np.allclose(np.linalg.norm(pos - c, axis=1), 50.0)
          and np.allclose(pos[:, 2] - 3.0, 50.0 * math.sin(math.radians(30.0)))
          and np.allclose(pos[0], pos[-1], atol=1e-9)
          and pos[0][1] < c[1] - 40.0 and abs(pos[0][0] - c[0]) < 1e-9)
    check("orbit path: constant distance and height, closed loop, starts in front of the target", ok)

    # 6. Orthographic scale.
    s1 = _ortho_scale(10.0, cam, land)
    s2 = _ortho_scale(10.0, cam, port)
    ok = abs(s1 * 1080 / 1920 - 10.0) < 1e-9 and abs(s2 * 1080 / 1920 - 10.0) < 1e-9
    check("orthographic scale fits the smaller image dimension", ok)

    # 7. Where the corners of the camera frame meet a sheet's plane.
    hxa, hya = _half_angles(cam, land)
    ext = (math.tan(hxa), math.tan(hya))
    c0 = np.array([1.0, 2.0, 0.0])
    pts_p = sheet_footprint(c0, (0.0, 0.0, 1.0), 10.0, ext, False, 0.0)
    pts_o = sheet_footprint(c0, (0.0, 0.0, 1.0), 10.0, (3.0, 2.0), True, 0.0)
    ok = (np.allclose(np.abs(pts_p[:, 0] - 1.0), 10.0 * ext[0])
          and np.allclose(np.abs(pts_p[:, 1] - 2.0), 10.0 * ext[1])
          and np.allclose(np.abs(pts_o[:, 0] - 1.0), 3.0)
          and np.allclose(np.abs(pts_o[:, 1] - 2.0), 2.0)
          and np.allclose(pts_p[:, 2], 0.0) and np.allclose(pts_o[:, 2], 0.0))
    low = sheet_footprint(c0, (math.cos(math.radians(5.0)), 0.0, math.sin(math.radians(5.0))),
                          50.0, ext, False, 0.0)
    ok = ok and bool(np.any(np.isnan(low)))
    check("the frame's corners meet a sheet's plane where the geometry says (straight down, "
          "perspective and orthographic), and a low view that looks past the horizon is detected", ok)

    # 8. For a target on the plane, the footprint scales with the distance (or the frame size).
    ok = True
    for _ in range(12):
        el = math.radians(rng.uniform(40.0, 85.0))
        az = rng.uniform(-math.pi, math.pi)
        dr = (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
        base_p = sheet_footprint(c0, dr, 40.0, ext, False, 0.0)
        base_o = sheet_footprint(c0, dr, 40.0, (6.0, 4.0), True, 0.0)
        for sc in (0.3, 0.55, 0.8):
            sp = sheet_footprint(c0, dr, 40.0 * sc, ext, False, 0.0)
            so = sheet_footprint(c0, dr, 40.0, (6.0 * sc, 4.0 * sc), True, 0.0)
            ok = (ok and np.allclose(sp - c0, sc * (base_p - c0), atol=1e-9)
                  and np.allclose(so - c0, sc * (base_o - c0), atol=1e-9))
    check("the footprint scales exactly with the camera distance (perspective) or the frame "
          "size (orthographic) about a target on the sheet", ok)

    # 9. The zoom that keeps the frame inside the sheet.
    rc, rh = (0.0, 0.0), (30.0, 12.0)
    counts = {"ok": 0, "zoomed": 0, "limit": 0, "horizon": 0}
    ok = True
    for _ in range(40):
        el = math.radians(rng.uniform(35.0, 80.0))
        az = rng.uniform(-math.pi, math.pi)
        dr = (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
        cen = np.array([rng.uniform(-6.0, 6.0), rng.uniform(-3.0, 3.0), 0.0])
        dist = rng.uniform(20.0, 80.0)
        for ortho, extent in ((False, ext), (True, (dist * ext[0], dist * ext[1]))):
            s_, st = largest_scale_inside(cen, dr, dist, extent, ortho, 0.0, rc, rh)
            counts[st] += 1

            def fill_at(sc):
                if ortho:
                    p = sheet_footprint(cen, dr, dist, (extent[0] * sc, extent[1] * sc), True, 0.0)
                else:
                    p = sheet_footprint(cen, dr, dist * sc, extent, False, 0.0)
                return _footprint_fill(p, rc, rh)

            fs = fill_at(s_)
            if st == "ok":
                ok = ok and s_ == 1.0 and fs <= SHEET_INSET + 1e-12
            elif st == "zoomed":
                ok = (ok and SHEET_MIN_SCALE <= s_ < 1.0 and abs(fs - SHEET_INSET) < 1e-6
                      and fill_at(min(1.0, s_ * 1.02)) > SHEET_INSET)
            elif st == "limit":
                ok = ok and s_ == SHEET_MIN_SCALE and fs > SHEET_INSET
            else:
                ok = False
    base_dir = (1.0, -1.2, 0.9)
    s1_, st1 = largest_scale_inside(np.zeros(3), base_dir, 5.0, ext, False, 0.0, rc, rh)
    s2_, st2 = largest_scale_inside(np.array([29.5, 0.0, 0.0]), base_dir, 200.0, ext, False,
                                    0.0, rc, rh)
    low_dir = (math.cos(math.radians(5.0)), 0.0, math.sin(math.radians(5.0)))
    s3_, st3 = largest_scale_inside(np.zeros(3), low_dir, 50.0, ext, False, 0.0, rc, rh)
    ok = (ok and counts["zoomed"] >= 5 and st1 == "ok" and s1_ == 1.0
          and st2 == "limit" and abs(s2_ - SHEET_MIN_SCALE) < 1e-12
          and st3 == "horizon" and s3_ == 1.0)
    check("the zoom that hides the edge puts the footprint exactly at the sheet's limit, and the "
          "four outcomes (ok, zoomed, limit, horizon) occur when they should", ok,
          f"{counts['zoomed']} zoomed, {counts['ok']} ok, {counts['limit']} limit out of "
          f"{sum(counts.values())} random cases")

    if verbose:
        print(f"{sum(results)} of {len(results)} checks passed.")
    return all(results)
