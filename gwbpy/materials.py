"""
gwbpy.materials

Small helpers for colors and materials.

Colors can be an (r, g, b) or (r, g, b, a) tuple of numbers from 0 to 1
(the same numbers as the RGB sliders in Blender's color picker), or a hex
string like "#66ccff" (the same as the hex field in the picker).
"""

import os

try:
    import bpy
except ImportError:
    bpy = None


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def rgba(color):
    """Convert a color given as a tuple or hex string to (r, g, b, a)."""
    if isinstance(color, str):
        s = color.strip().lstrip("#")
        if len(s) not in (6, 8):
            raise ValueError(f"Bad hex color {color!r}; use '#rrggbb'.")
        try:
            vals = [int(s[i:i + 2], 16) / 255.0 for i in range(0, len(s), 2)]
        except ValueError:
            raise ValueError(f"Bad hex color {color!r}; use '#rrggbb'.")
        lin = [_srgb_to_linear(v) for v in vals[:3]]
        alpha = vals[3] if len(vals) == 4 else 1.0
        return (lin[0], lin[1], lin[2], alpha)
    vals = [float(v) for v in color]
    if len(vals) == 3:
        vals.append(1.0)
    if len(vals) != 4:
        raise ValueError(f"Bad color {color!r}; use (r, g, b) or '#rrggbb'.")
    return tuple(vals)


def _set_input(bsdf, names, value) -> bool:
    for name in names:
        sock = bsdf.inputs.get(name)
        if sock is not None:
            try:
                sock.default_value = value
                return True
            except Exception:
                pass
    return False


def make_material(name: str, color, emission: float = 0.0, roughness: float = 0.5,
                  specular: float = None):
    """
    Create (or update) a material. Sets the Solid-viewport color, and a
    Principled BSDF with the base color and, if emission > 0, a glow of
    that strength in the same color. Glow is only visible in Material
    Preview or renders.
    """
    if bpy is None:
        raise RuntimeError("make_material() must be called from inside Blender.")

    col = rgba(color)
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.diffuse_color = col        # what the Solid viewport shows

    try:
        mat.use_nodes = True       # may be deprecated in newer Blender
    except Exception:
        pass

    tree = getattr(mat, "node_tree", None)
    if tree is None:
        print(f"[gwbpy] WARNING: could not set up shader nodes for material "
              f"'{name}'; only the viewport color is set.")
        return mat

    bsdf = next((n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        try:
            bsdf = tree.nodes.new('ShaderNodeBsdfPrincipled')
            out = next((n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL'), None)
            if out is None:
                out = tree.nodes.new('ShaderNodeOutputMaterial')
            tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        except Exception as e:
            print(f"[gwbpy] WARNING: could not build shader nodes for "
                  f"'{name}' ({e}); only the viewport color is set.")
            return mat

    _set_input(bsdf, ("Base Color",), col)
    _set_input(bsdf, ("Roughness",), roughness)
    if specular is not None and not _set_input(
            bsdf, ("Specular IOR Level", "Specular"), float(specular)):
        print(f"[gwbpy] WARNING: could not set the specular level of '{name}'; "
              f"set it to 0 manually in the material if it looks reflective.")
    _set_input(bsdf, ("Metallic",), 0.0)
    if emission > 0:
        _set_input(bsdf, ("Emission Color", "Emission"), col)
        _set_input(bsdf, ("Emission Strength",), float(emission))
    else:
        _set_input(bsdf, ("Emission Strength",), 0.0)
    return mat


def make_texture_material(name: str, image_path, emission: float = 0.5,
                          roughness: float = 0.8, specular: float = 0.1):
    """
    A material whose color comes from an image (mapped through the mesh's UV
    coordinates), with a gentle glow so it shows even without lights. The
    image is packed into the .blend file when possible. Returns the material.
    """
    if bpy is None:
        raise RuntimeError("make_texture_material() must be called from inside Blender.")
    path = os.path.abspath(os.path.expanduser(str(image_path)))
    if not os.path.isfile(path):
        raise ValueError(f"Texture file not found: {path}")
    mat = make_material(name, (1.0, 1.0, 1.0), emission=0.0, roughness=roughness,
                        specular=specular)
    tree = getattr(mat, "node_tree", None)
    bsdf = None
    if tree is not None:
        bsdf = next((n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        raise RuntimeError("Could not build shader nodes for the texture material "
                           "(see the warning above).")
    img = bpy.data.images.load(path, check_existing=False)
    img.name = f"{name}_img"
    try:
        img.colorspace_settings.name = 'sRGB'
    except Exception:
        pass
    try:
        img.pack()
        packed = img.packed_file is not None
    except Exception:
        packed = False
    if not packed:
        print(f"[gwbpy] WARNING: could not pack the texture into the .blend, so it "
              f"depends on the file {path}.")
    coord = tree.nodes.new('ShaderNodeTexCoord')
    tex = tree.nodes.new('ShaderNodeTexImage')
    tex.image = img
    tex.interpolation = 'Linear'
    tex.extension = 'EXTEND'
    tree.links.new(coord.outputs['UV'], tex.inputs['Vector'])
    tree.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
    if emission > 0:
        sock = bsdf.inputs.get("Emission Color") or bsdf.inputs.get("Emission")
        if sock is not None:
            tree.links.new(tex.outputs['Color'], sock)
        _set_input(bsdf, ("Emission Strength",), float(emission))
    return mat
