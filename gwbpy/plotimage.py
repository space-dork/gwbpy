"""
gwbpy.plotimage

A timing-residual plot drawn with matplotlib and shown in Blender as an
image on a plane that faces the camera, placed next to a PTA scene.

The matplotlib part runs in the physics environment (see
gwbpy/workers/plot_worker.py). Two images are shown on the plane: an opaque
background (axes, labels, faint curve) and a transparent overlay (bright
curve and dots). A hard-edged wipe sweeps across the overlay from left to
right as the animation plays, so that each dot appears at its arrival frame.
The images are packed into the .blend file.
"""

import os
import shutil
import struct
import tempfile

import numpy as np

try:
    import bpy
    from mathutils import Vector
except ImportError:
    bpy = None
    Vector = None

from . import physics
from .camera import _resolve, _bounds, _set_interp
from .materials import rgba

FIG_W, FIG_H = 8.0, 3.0
# (left, bottom, width, height) of the plot axes, as fractions of the image.
AXES_RECT = (0.11, 0.20, 0.86, 0.62)


def _to_hex(color):
    """sRGB hex string for a color given as hex or as linear (r, g, b)."""
    if isinstance(color, str):
        return "#" + color.strip().lstrip("#")[:6]
    out = []
    for c in [float(v) for v in color][:3]:
        c = min(max(c, 0.0), 1.0)
        s = 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1.0 / 2.4) - 0.055
        out.append(int(round(min(max(s, 0.0), 1.0) * 255)))
    return "#%02x%02x%02x" % tuple(out)


def _wipe_threshold(frame, frames):
    """Image x position (0 to 1) of the wipe edge at a frame. It is where the
    plot's time axis has reached that frame."""
    left = AXES_RECT[0]
    right = AXES_RECT[0] + AXES_RECT[2]
    f = min(max(float(frame), 1.0), float(frames))
    return left + (right - left) * (f - 1.0) / max(float(frames) - 1.0, 1.0)


def _prepare(res, pulsar):
    """Pick the data for one pulsar out of the dict that animate_pta returns.
    Returns None when there is nothing to plot."""
    need = ("pulsar", "arrival_frame", "delay_frames", "curve_frame",
            "curve_delay", "frames")
    if not isinstance(res, dict) or any(k not in res for k in need):
        raise ValueError(
            "res must be the dictionary returned by animate_pta(), for example "
            "res = gwbpy.animate_pta(...). If the scene was made with an older "
            "version, run animate_pta() again.")
    curve_d = np.asarray(res["curve_delay"], dtype=float)
    n = curve_d.shape[0]
    pulsar = int(pulsar)
    if not 0 <= pulsar < n:
        raise ValueError(f"pulsar must be between 0 and {n - 1}.")
    if not res.get("gw", False):
        return None
    frames = int(res["frames"])
    pidx = np.asarray(res["pulsar"], dtype=int)
    fa = np.asarray(res["arrival_frame"], dtype=float)
    dl = np.asarray(res["delay_frames"], dtype=float)
    keep = (pidx == pulsar) & (fa >= 1.0) & (fa <= frames)
    dot_f, dot_d = fa[keep], dl[keep]
    row = curve_d[pulsar]
    peak = max(float(np.max(np.abs(row))),
               float(np.max(np.abs(dot_d))) if len(dot_d) else 0.0)
    colors = res.get("colors")
    return {
        "dot_f": dot_f, "dot_d": dot_d,
        "curve_f": np.asarray(res["curve_frame"], dtype=float), "curve_d": row,
        "frames": frames, "ymax": 1.25 * max(peak, 1e-9),
        "color": colors[pulsar] if colors else "#66ccff",
        "peak": peak,
    }


def _png_size(path):
    with open(path, "rb") as fh:
        head = fh.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file")
    return struct.unpack(">II", head[16:24])


def _render(folder, data, hexcolor, pulsar, frames, ymax, dpi, dot_size, curve):
    """Run the matplotlib worker; returns the paths of the two images."""
    data_path = os.path.join(folder, "data.npz")
    bg_path = os.path.join(folder, "bg.png")
    ov_path = os.path.join(folder, "ov.png")
    np.savez(data_path, dot_f=data["dot_f"], dot_d=data["dot_d"],
             curve_f=data["curve_f"], curve_d=data["curve_d"])
    args = ["--data", data_path, "--out-bg", bg_path, "--out-ov", ov_path,
            "--color", hexcolor, "--pulsar", str(int(pulsar)),
            "--frames", str(int(frames)), "--ymax", repr(float(ymax)),
            "--dpi", str(int(dpi)), "--dot-size", repr(float(dot_size)),
            "--curve", "1" if curve else "0",
            "--rect"] + [repr(float(v)) for v in AXES_RECT]
    physics._run_worker("plot_worker.py", args)
    for p in (bg_path, ov_path):
        if not os.path.exists(p):
            raise RuntimeError(f"The plot worker finished but did not write {p}.")
    return bg_path, ov_path


def _camera_axes(cam):
    """World-space (right, up) directions of a camera (x and z with no camera)."""
    if cam is None:
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    m = cam.matrix_world.to_3x3()
    r = np.array(tuple(m @ Vector((1.0, 0.0, 0.0))), dtype=float)
    u = np.array(tuple(m @ Vector((0.0, 1.0, 0.0))), dtype=float)
    return r / np.linalg.norm(r), u / np.linalg.norm(u)


def _camera_object(camera, scene):
    if camera is None:
        return scene.camera
    cam = bpy.data.objects.get(camera) if isinstance(camera, str) else camera
    if cam is None or getattr(cam, "type", None) != 'CAMERA':
        raise ValueError(f"No camera object called {camera!r} was found.")
    return cam


def _remove_old_plot(cname):
    """Remove the plot collection and the meshes, materials and images that
    become unused. Other objects are left alone."""
    coll = bpy.data.collections.get(cname)
    if coll is not None:
        for obj in list(coll.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(coll)
    prefix = cname + "_"
    for mesh in [m for m in bpy.data.meshes if m.users == 0 and m.name.startswith(prefix)]:
        bpy.data.meshes.remove(mesh)
    for mat in [m for m in bpy.data.materials if m.users == 0 and m.name.startswith(prefix)]:
        bpy.data.materials.remove(mat)
    for img in [i for i in bpy.data.images if i.users == 0 and i.name.startswith(prefix)]:
        bpy.data.images.remove(img)


def _make_plane(name, w, h):
    """A w by h plane in the XY plane with UVs from (0, 0) to (1, 1)."""
    verts = [(-w / 2, -h / 2, 0.0), (w / 2, -h / 2, 0.0),
             (w / 2, h / 2, 0.0), (-w / 2, h / 2, 0.0)]
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
    mesh.update()
    uv = mesh.uv_layers.new(name="UVMap")
    for i, c in enumerate(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
        uv.data[i].uv = c
    return mesh


def _make_material(name, bg_img, ov_img, frames, brightness):
    """
    Emission material: the background image, with the overlay mixed in
    wherever the overlay is opaque AND the image x position is left of the
    wipe edge. The edge is an animated Value node. Returns (material,
    animated), where animated says whether the wipe could be keyframed.
    """
    mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
    except Exception:
        pass
    nt = mat.node_tree
    if nt is None:
        raise RuntimeError("Could not create a shader node tree for the plot.")
    nt.nodes.clear()
    new = nt.nodes.new
    link = nt.links.new

    coord = new('ShaderNodeTexCoord')
    sep = new('ShaderNodeSeparateXYZ')
    link(coord.outputs['UV'], sep.inputs['Vector'])

    def image_node(img):
        n = new('ShaderNodeTexImage')
        n.image = img
        n.interpolation = 'Linear'
        n.extension = 'EXTEND'
        link(coord.outputs['UV'], n.inputs['Vector'])
        return n

    bg = image_node(bg_img)
    ov = image_node(ov_img)

    thr = new('ShaderNodeValue')
    less = new('ShaderNodeMath')
    less.operation = 'LESS_THAN'
    link(sep.outputs['X'], less.inputs[0])
    link(thr.outputs[0], less.inputs[1])
    mul = new('ShaderNodeMath')
    mul.operation = 'MULTIPLY'
    link(ov.outputs['Alpha'], mul.inputs[0])
    link(less.outputs['Value'], mul.inputs[1])

    emi_bg = new('ShaderNodeEmission')
    emi_bg.inputs['Strength'].default_value = float(brightness)
    link(bg.outputs['Color'], emi_bg.inputs['Color'])
    emi_ov = new('ShaderNodeEmission')
    emi_ov.inputs['Strength'].default_value = float(brightness)
    link(ov.outputs['Color'], emi_ov.inputs['Color'])

    mixsh = new('ShaderNodeMixShader')
    link(mul.outputs['Value'], mixsh.inputs['Fac'])
    link(emi_bg.outputs['Emission'], mixsh.inputs[1])
    link(emi_ov.outputs['Emission'], mixsh.inputs[2])
    out = new('ShaderNodeOutputMaterial')
    link(mixsh.outputs['Shader'], out.inputs['Surface'])

    sock = thr.outputs[0]
    u0 = _wipe_threshold(1, frames)
    u1 = _wipe_threshold(frames, frames)
    animated = True
    try:
        sock.default_value = float(u0)
        sock.keyframe_insert("default_value", frame=1.0)
        sock.default_value = float(u1)
        sock.keyframe_insert("default_value", frame=float(frames))
        _set_interp(nt, 'LINEAR')
        ad = nt.animation_data
        animated = ad is not None and ad.action is not None
    except Exception:
        animated = False
    if not animated:
        sock.default_value = float(u1)    # show the whole plot, not an empty one
    return mat, animated


def _strongest_pulsar(res):
    """Index of the pulsar with the largest peak delay (0 if there is no wave)."""
    if not isinstance(res, dict) or not res.get("gw", False):
        return 0
    p = np.asarray(res.get("pulsar", []), dtype=int)
    d = np.abs(np.asarray(res.get("delay_frames", []), dtype=float))
    if p.size == 0 or p.shape != d.shape:
        return 0
    peaks = np.zeros(int(p.max()) + 1)
    for i in range(len(peaks)):
        m = p == i
        peaks[i] = d[m].max() if np.any(m) else 0.0
    return int(np.argmax(peaks))


def plot_residuals(res, pulsar=None, side="right", gap=0.15, width=None, position=None,
                   camera=None, brightness=1.5, curve=True, dpi=150, dot_size=18.0,
                   plot_dir=None, replace=True):
    """
    Show one pulsar's timing residuals as a matplotlib image next to the PTA.

    Use the dictionary that animate_pta() returns:

        res = gwbpy.animate_pta(...)
        gwbpy.plot_residuals(res)

    The plot is a flat plane that copies the camera's rotation, so it is
    parallel to the image plane and upright in frame (it follows the camera
    through frame_scene(), camera_tour() and camera_orbit(), which re-aim
    existing plots at the camera they use). It sits beside the PTA scene,
    on the given side as seen from the camera at the moment of the call; its
    position then stays fixed in the scene.

    As the animation plays, a sweeping edge reveals the bright curve and
    one dot per pulse, each dot at the frame its pulse arrives. The axes,
    labels and a faint copy of the curve are always visible. Up means a
    later arrival. The vertical scale is in frames and EXAGGERATED (real
    residuals are far smaller than those shown); the plot says so.

    The image is drawn with matplotlib in the physics environment (run
    gwbpy.setup() once). The first run can be slow while matplotlib builds
    its font cache. Both images are packed into the .blend file, and the
    temporary files are deleted.

    Parameters
    ----------
    res : dict
        The dictionary returned by animate_pta().
    pulsar : int, optional
        Index (0-based) of the pulsar to plot. Default: the pulsar with the
        largest peak delay, which is the most informative one.
    side : str
        "right" (default), "left", "above" or "below" of the PTA, as seen
        from the camera.
    gap : float
        Space between the PTA and the plot, as a fraction of the PTA's
        radius.
    width : float, optional
        Plot width in Blender units (default 1.1 times the PTA's radius).
        The height is 3/8 of the width.
    position : tuple, optional
        Center of the plot, overriding side and gap.
    camera : str or object, optional
        Camera the plot faces (default: the scene camera, or none yet, in
        which case it faces the front view until frame_scene() is called).
    brightness : float
        Emission strength of the image. Raise it if the plot looks dim
        (it depends on the view transform).
    curve : bool
        Draw the expected delay curve (faint everywhere, bright once
        revealed). The dots are samples of it.
    dpi : int
        Image resolution (50 to 400); the image is 8 by 3 inches.
    dot_size : float
        Dot size in matplotlib points squared.
    plot_dir : str, optional
        Folder to keep the PNG files in (for slides). By default they are
        temporary.
    replace : bool
        Remove the previous plot for this PTA scene first.

    Returns the plane object, or None if there is nothing to plot.
    """
    if bpy is None:
        raise RuntimeError("plot_residuals() must be called from inside Blender.")
    side = str(side).strip().lower()
    if side not in ("right", "left", "above", "below"):
        raise ValueError("side must be 'right', 'left', 'above' or 'below'.")
    if gap < 0:
        raise ValueError("gap must not be negative.")
    if width is not None and width <= 0:
        raise ValueError("width must be positive.")
    if brightness <= 0 or dot_size <= 0:
        raise ValueError("brightness and dot_size must be positive.")
    dpi = int(dpi)
    if not 50 <= dpi <= 400:
        raise ValueError("dpi must be between 50 and 400.")

    if pulsar is None:
        pulsar = _strongest_pulsar(res)
    data = _prepare(res, pulsar)
    if data is None:
        print("[gwbpy] NOTE: no residual plot, because no gravitational wave acts "
              "on the pulses in this scene.")
        return None
    if len(data["dot_f"]) == 0:
        print(f"[gwbpy] NOTE: pulsar {pulsar} has no pulses inside the clip, so there "
              f"is nothing to plot.")
        return None

    pta_name = str(res.get("name", "gwbpy_pta"))
    cname = pta_name + "_plotimg"
    scene = bpy.context.scene
    if replace:
        _remove_old_plot(cname)
    elif cname in bpy.data.collections:
        raise ValueError(f"A plot called {cname!r} already exists. Use replace=True.")
    bpy.context.view_layer.update()
    cam = _camera_object(camera, scene)

    # Where the PTA is, for size and placement.
    try:
        _, objs = _resolve(pta_name)
        center, radius = _bounds(objs, scene, 12, {})
        have_bounds = True
    except ValueError:
        have_bounds = False
    if position is None and not have_bounds:
        raise ValueError(f"Could not find a PTA scene called {pta_name!r}. Pass "
                         f"position=(x, y, z) and width=... to place the plot yourself.")
    w = float(width) if width is not None else (1.1 * radius if have_bounds else 10.0)
    h = w * FIG_H / FIG_W
    if position is None:
        right, up = _camera_axes(cam)
        axis = {"right": right, "left": -right, "above": up, "below": -up}[side]
        half = (w if side in ("right", "left") else h) / 2.0
        pos = np.asarray(center, dtype=float) + axis * (radius * (1.0 + gap) + half)
    else:
        pos = np.array(position, dtype=float)
        if pos.shape != (3,):
            raise ValueError("position must be three numbers (x, y, z).")

    # Render, load and (if possible) pack the images.
    own_tmp = plot_dir is None
    if own_tmp:
        folder = tempfile.mkdtemp(prefix="gwbpy_plot_")
    else:
        folder = str(plot_dir)
        os.makedirs(folder, exist_ok=True)
    try:
        rgba(data["color"])
        bg_path, ov_path = _render(folder, data, _to_hex(data["color"]), pulsar,
                                   data["frames"], data["ymax"], dpi, dot_size, curve)
        bg_img = bpy.data.images.load(bg_path, check_existing=False)
        ov_img = bpy.data.images.load(ov_path, check_existing=False)
        bg_img.name = f"{cname}_bg"
        ov_img.name = f"{cname}_ov"
        try:
            bg_img.colorspace_settings.name = 'sRGB'
            ov_img.colorspace_settings.name = 'sRGB'
            ov_img.alpha_mode = 'STRAIGHT'
        except Exception:
            pass
        try:
            bg_img.pack()
            ov_img.pack()
            packed = bg_img.packed_file is not None and ov_img.packed_file is not None
        except Exception:
            packed = False

        mat, animated = _make_material(f"{cname}_img", bg_img, ov_img,
                                       data["frames"], brightness)
        mesh = _make_plane(cname, w, h)
        mesh.materials.append(mat)

        pcoll = bpy.data.collections.new(cname)
        parent = bpy.data.collections.get(pta_name)
        (parent if parent is not None else scene.collection).children.link(pcoll)
        plane = bpy.data.objects.new(f"{cname}_plane", mesh)
        pcoll.objects.link(plane)
        plane.location = tuple(float(c) for c in pos)
        plane["gwbpy_faces_camera"] = 1
        if cam is not None:
            con = plane.constraints.new('COPY_ROTATION')
            con.name = "gwbpy_face"
            con.target = cam
        else:
            plane.rotation_euler = (float(np.pi / 2.0), 0.0, 0.0)
    except Exception:
        if own_tmp:
            shutil.rmtree(folder, ignore_errors=True)
        raise

    if own_tmp and packed:
        shutil.rmtree(folder, ignore_errors=True)
    elif own_tmp:
        print(f"[gwbpy] WARNING: could not pack the images into the .blend, so the "
              f"plot depends on the files in {folder}; do not delete that folder.")

    print(f"[gwbpy] Residual plot for pulsar {pulsar}: {len(data['dot_f'])} dots, "
          f"{w:.3g} x {h:.3g} units, {side} of '{pta_name}', vertical axis "
          f"+-{data['ymax']:.1f} frames (this pulsar's peak delay is "
          f"{data['peak']:.2f} frames; up means later). EXAGGERATED: real residuals "
          f"are far smaller than those shown.")
    print("[gwbpy] " + (f"The plot faces camera '{cam.name}'." if cam is not None else
          "There is no camera yet: the plot faces the front view until you call "
          "frame_scene(), which re-aims it.")
          + " Look at it in Material Preview (the Solid view shows no image).")
    if not animated:
        print("[gwbpy] WARNING: could not animate the reveal, so the whole plot is "
              "shown at once.")
    return plane


def self_test(verbose=True):
    """
    Checks the helpers outside Blender, and (if the physics environment
    exists) that the matplotlib worker renders two matching images.
    Returns True if everything that ran passes.
    """
    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        if verbose:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    # 1. Colors survive the trip hex -> Blender (linear) -> hex.
    bad = [h for h in ("#66ccff", "#ff8866", "#0b0d14", "#ffffff", "#000000")
           if _to_hex(rgba(h)).lower() != h]
    check("hex colors survive the round trip through Blender's linear colors", not bad,
          f"mismatches: {bad}" if bad else "")

    # 2. The wipe edge reaches each frame's x position, and is monotonic.
    left = AXES_RECT[0]
    right = AXES_RECT[0] + AXES_RECT[2]
    xs = [_wipe_threshold(f, 300) for f in range(1, 301)]
    ok = (abs(xs[0] - left) < 1e-12 and abs(xs[-1] - right) < 1e-12
          and all(b > a for a, b in zip(xs[:-1], xs[1:]))
          and abs(_wipe_threshold(151, 301) - (left + right) / 2.0) < 1e-12
          and _wipe_threshold(-5, 300) == left and _wipe_threshold(999, 300) == right)
    check("the wipe edge runs from the left to the right of the axes, one step per frame", ok)

    # 3. Picking one pulsar's data out of a result dictionary.
    cfr = np.linspace(1.0, 300.0, 600)
    fake = {"pulsar": np.array([0, 0, 1, 1, 0]),
            "arrival_frame": np.array([10.0, 20.0, 15.0, 25.0, 400.0]),
            "delay_frames": np.array([1.0, -2.0, 0.5, 0.2, 9.0]),
            "curve_frame": cfr,
            "curve_delay": np.vstack([3.0 * np.sin(cfr / 20.0), np.zeros_like(cfr)]),
            "frames": 300, "gw": True, "colors": ["#66ccff", (0.2, 0.5, 0.9)]}
    d0 = _prepare(fake, 0)
    d1 = _prepare(fake, 1)
    none_case = _prepare(dict(fake, gw=False), 0)
    try:
        _prepare(fake, 5)
        raised = False
    except ValueError:
        raised = True
    ok = (len(d0["dot_f"]) == 2 and abs(d0["ymax"] - 1.25 * 3.0) < 0.01
          and len(d1["dot_f"]) == 2 and d1["color"] == (0.2, 0.5, 0.9)
          and none_case is None and raised)
    check("one pulsar's dots and scale are picked out correctly (late arrivals dropped)", ok)

    # 4. The matplotlib worker renders two images of the same size.
    try:
        physics._find_env_python()
        env_ok = True
    except Exception:
        env_ok = False
    if not env_ok:
        if verbose:
            print("[SKIP] the matplotlib worker (no physics environment found here)")
    else:
        tmp = tempfile.mkdtemp(prefix="gwbpy_plottest_")
        try:
            data = {"dot_f": np.array([20.0, 60.0, 100.0]),
                    "dot_d": np.array([1.0, -1.0, 0.5]),
                    "curve_f": cfr, "curve_d": np.sin(cfr / 20.0)}
            bg, ov = _render(tmp, data, "#66ccff", 0, 300, 1.5, 100, 18.0, True)
            sizes = (_png_size(bg), _png_size(ov))
            check("the worker renders a background and an overlay of the same size",
                  sizes[0] == sizes[1] == (800, 300), f"sizes {sizes[0]} and {sizes[1]}")
        except Exception as e:
            check("the worker renders a background and an overlay of the same size",
                  False, str(e))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    if verbose:
        print(f"{sum(results)} of {len(results)} checks passed.")
    return all(results)
