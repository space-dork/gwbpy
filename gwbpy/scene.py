"""
gwbpy.scene

clear_scene(): remove what gwbpy made, or everything, so a scene can be rebuilt
from scratch. The name-matching logic is pure Python and can be tested outside
Blender (self_test()).
"""

import re

try:
    import bpy
except ImportError:
    bpy = None

PREFIXES = ("gwbpy",)


def _base(name):
    """A name without Blender's duplicate suffix (.001, .002, ...)."""
    return re.sub(r"\.\d{3}$", "", str(name))


def build_prefixes(names=()):
    """The gwbpy prefix plus the user's own names (each at least 3 characters)."""
    if isinstance(names, str):
        names = (names,)
    out = list(PREFIXES)
    for n in names:
        if not isinstance(n, str) or len(n.strip()) < 3:
            raise ValueError("Each entry of names must be a string of at least 3 "
                             "characters; it is used as a prefix, so 'tube_' removes "
                             "'tube_face_on' and 'tube_edge_on'.")
        out.append(n.strip())
    return tuple(out)


def matches(name, prefixes):
    """True if the name (ignoring a .001-style suffix) starts with a prefix."""
    base = _base(name)
    return any(base.startswith(p) for p in prefixes)


def clear_scene(names=(), everything=False, dry_run=False):
    """
    Remove what gwbpy made, so that a scene can be rebuilt from scratch.

    By default this deletes the objects and collections whose names start with
    "gwbpy" (the defaults of every gwbpy function, including the camera rig and
    the binary), and then the data that nothing uses any more (meshes,
    materials, images, cameras, animation). Scenes you gave your own name
    (animate_pta(name="pta_off"), animate_gw_polarization(name="tube_face_on"))
    are removed by listing the name, which works as a prefix: names=["pta_off"].
    Your own objects, such as a default Cube, are left alone. It does not reset
    the scene's frame range.

    Parameters
    ----------
    names : str or list of str
        Extra prefixes to remove, each at least 3 characters.
    everything : bool
        Remove every object and collection in the file, including the default
        camera and light (for scratch files). Cannot be undone from Python;
        use dry_run=True first, or Edit > Undo.
    dry_run : bool
        Print what would be removed, and remove nothing.

    Returns a dictionary with the number of items removed (or that would be
    removed) of each kind.
    """
    if bpy is None:
        raise RuntimeError("clear_scene() must be called from inside Blender.")
    prefixes = build_prefixes(names)
    if everything:
        objs = list(bpy.data.objects)
        colls = list(bpy.data.collections)
    else:
        objs = [o for o in bpy.data.objects if matches(o.name, prefixes)]
        colls = [c for c in bpy.data.collections if matches(c.name, prefixes)]
    counts = {"objects": len(objs), "collections": len(colls)}

    if dry_run:
        print(f"[gwbpy] clear_scene (dry run): would remove {len(objs)} objects and "
              f"{len(colls)} collections, then any unused meshes, materials, images, "
              f"cameras and animation.")
        if colls:
            print("[gwbpy]   collections: " + ", ".join(sorted(c.name for c in colls)[:12])
                  + (" ..." if len(colls) > 12 else ""))
        if objs and len(objs) <= 12:
            print("[gwbpy]   objects: " + ", ".join(sorted(o.name for o in objs)))
        return counts

    for o in objs:
        bpy.data.objects.remove(o, do_unlink=True)
    for c in colls:
        if c.name in bpy.data.collections:
            bpy.data.collections.remove(c)
    # Point the view layer back at the scene's own collection, in case the active
    # collection was one of those just removed.
    try:
        for sc in bpy.data.scenes:
            for vl in sc.view_layers:
                vl.active_layer_collection = vl.layer_collection
    except Exception:
        pass
    for kind in ("meshes", "cameras", "materials", "images", "actions"):
        n = 0
        for d in list(getattr(bpy.data, kind)):
            if d.users == 0 and not getattr(d, "use_fake_user", False) \
                    and (everything or matches(d.name, prefixes)):
                getattr(bpy.data, kind).remove(d)
                n += 1
        counts[kind] = n
    print("[gwbpy] clear_scene removed " +
          ", ".join(f"{v} {k}" for k, v in counts.items() if v) + ".")
    return counts


def self_test(verbose=True):
    """Checks the name matching outside Blender. Returns True if everything passes."""
    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        if verbose:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    ok = (_base("gwbpy_body1.001") == "gwbpy_body1" and _base("gwbpy_body1") == "gwbpy_body1"
          and _base("x.0012") == "x.0012" and _base("a.1") == "a.1")
    check("Blender's .001 duplicate suffix is ignored, and only that", ok)

    pre = build_prefixes(["pta_off", "  tube_ "])
    ok = (pre == ("gwbpy", "pta_off", "tube_") and build_prefixes("abc_") == ("gwbpy", "abc_")
          and build_prefixes(()) == ("gwbpy",))
    bad = 0
    for arg in (["ab"], [""], [5], ["  x "]):
        try:
            build_prefixes(arg)
        except ValueError:
            bad += 1
    check("prefixes accept strings or lists, strip spaces, and reject short or non-string names",
          ok and bad == 4)

    pre = build_prefixes(["pta_off", "tube_"])
    yes = ["gwbpy_body1", "gwbpy_body2.001", "gwbpy_pta_psr0_pivot", "pta_off_psr0_pivot",
           "pta_offset", "tube_face_on_0_3", "gwbpy_camera"]
    no = ["Cube", "Camera", "Light", "my_gwbpy", "pta_of", "tube", "mygwbpy_x"]
    check("gwbpy names and the extra prefixes match; the default Cube, Camera and Light, "
          "and look-alikes, do not",
          all(matches(n, pre) for n in yes) and not any(matches(n, pre) for n in no))

    if verbose:
        print(f"{sum(results)} of {len(results)} checks passed.")
    return all(results)
