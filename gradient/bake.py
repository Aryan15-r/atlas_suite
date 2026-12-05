"""Gradient storage, atlas baking, the shared material and live update."""

import bmesh
import bpy
import numpy as np
from bpy.app.handlers import persistent

from . import core

IMAGE_NAME = "GradientAtlas"
MATERIAL_NAME = "Gradient Atlas"
VERTEX_MATERIAL_NAME = "Gradient Atlas Vertex Colors"
# Samples taken along a ramp when its colors are written to vertices.
LUT_SIZE = 1024
# The leading dot hides the node group from Blender's menus.
TREE_NAME = ".GradientAtlasRamps"
TEXTURE_NODE_NAME = "GradientAtlasTexture"
EMPTY_COLOR = (0.5, 0.5, 0.5, 1.0)
TICK_SECONDS = 0.1

# Linear-space start and end colors for new gradients.
DEFAULT_COLORS = (
    ((0.022, 0.006, 0.100), (1.000, 0.380, 0.100)),
    ((0.004, 0.050, 0.030), (0.450, 0.850, 0.120)),
    ((0.005, 0.015, 0.120), (0.150, 0.750, 0.900)),
    ((0.090, 0.004, 0.015), (1.000, 0.200, 0.150)),
    ((0.030, 0.015, 0.008), (0.650, 0.420, 0.200)),
    ((0.015, 0.017, 0.025), (0.700, 0.730, 0.780)),
    ((0.060, 0.005, 0.090), (0.950, 0.250, 0.650)),
    ((0.200, 0.050, 0.002), (1.000, 0.800, 0.080)),
)


# --- Gradients ---------------------------------------------------------------

def ensure_tree(settings):
    if settings.ramp_tree is None:
        tree = bpy.data.node_groups.new(TREE_NAME, "ShaderNodeTree")
        tree.use_fake_user = True
        settings.ramp_tree = tree
    return settings.ramp_tree


def ramp_node(settings, item):
    if settings.ramp_tree is None or item is None:
        return None
    return settings.ramp_tree.nodes.get(item.node_name)


def active_gradient(settings):
    if 0 <= settings.active_index < len(settings.gradients):
        return settings.gradients[settings.active_index]
    return None


def free_slot(settings):
    used = {item.slot for item in settings.gradients}
    slot = 0
    while slot in used:
        slot += 1
    return slot


def copy_ramp(source, target):
    target.color_mode = source.color_mode
    target.interpolation = source.interpolation
    target.hue_interpolation = source.hue_interpolation
    while len(target.elements) > 1:
        target.elements.remove(target.elements[-1])
    first = source.elements[0]
    target.elements[0].position = first.position
    target.elements[0].color = first.color
    for element in list(source.elements)[1:]:
        target.elements.new(element.position).color = element.color


def add_gradient(settings, name="Gradient", source=None):
    """Create a gradient in a free slot. Returns None if the atlas is full."""
    slot = free_slot(settings)
    counts = [int(i.identifier) for i in
              settings.bl_rna.properties["slot_count"].enum_items]
    if slot >= max(counts):
        return None
    if slot >= int(settings.slot_count):
        settings.slot_count = str(min(c for c in counts if c > slot))

    tree = ensure_tree(settings)
    node = tree.nodes.new("ShaderNodeValToRGB")
    ramp = node.color_ramp
    if source is not None:
        copy_ramp(source, ramp)
    else:
        start, end = DEFAULT_COLORS[slot % len(DEFAULT_COLORS)]
        ramp.elements[0].color = (*start, 1.0)
        ramp.elements[1].color = (*end, 1.0)

    item = settings.gradients.add()
    item.node_name = node.name
    item.slot = slot
    item.name = name
    settings.active_index = len(settings.gradients) - 1
    bake(settings)
    ensure_material(settings)
    return item


def remove_gradient(settings, index):
    node = ramp_node(settings, settings.gradients[index])
    if node is not None:
        settings.ramp_tree.nodes.remove(node)
    settings.gradients.remove(index)
    settings.active_index = max(0, min(index, len(settings.gradients) - 1))
    bake(settings)


# --- Atlas image -------------------------------------------------------------

def atlas_size(settings):
    width = int(settings.slot_count) * int(settings.strip_width)
    return width, int(settings.height)


def render_pixels(settings):
    """The atlas as a (height, width, 4) array of sRGB-encoded floats."""
    width, height = atlas_size(settings)
    strip = int(settings.strip_width)
    pixels = np.empty((height, width, 4), dtype=np.float32)
    pixels[:] = EMPTY_COLOR

    for item in settings.gradients:
        node = ramp_node(settings, item)
        left = item.slot * strip
        if node is None or left + strip > width:
            continue
        ramp = node.color_ramp
        column = np.array(
            [ramp.evaluate(row / (height - 1))[:] for row in range(height)],
            dtype=np.float32,
        )
        column[:, :3] = core.linear_to_srgb(column[:, :3])
        pixels[:, left:left + strip] = np.clip(column, 0.0, 1.0)[:, None, :]

    return pixels


def ensure_image(settings):
    width, height = atlas_size(settings)
    image = settings.image
    if image is None:
        image = bpy.data.images.new(IMAGE_NAME, width, height, alpha=True)
        image.use_fake_user = True
        _name_file(image)
        settings.image = image
    elif tuple(image.size) != (width, height):
        image.scale(width, height)
    return image


def _name_file(image):
    image.filepath_raw = f"//textures/{bpy.path.clean_name(image.name)}.png"


def store(settings):
    """Pack the atlas into the .blend, under a file name ending in .png.

    Exporters embed the packed copy, not the live pixels, so it has to be kept
    up to date. They also take the texture's name from the image's file path,
    and without one they point at an extensionless file that doesn't exist.
    """
    image = settings.image
    if image is None:
        return
    if not image.filepath_raw:
        # An atlas made by 1.0.0. Rewriting a pixel loads the packed data and
        # marks it for repacking, without re-baking anything.
        image.pixels[0] = image.pixels[0]
        _name_file(image)
    if image.is_dirty or not image.packed_file:
        image.pack()


def link_file(settings, path):
    """Point the atlas at an exported PNG, so model exports can refer to it."""
    if bpy.data.filepath:
        try:
            path = bpy.path.relpath(path)
        except ValueError:
            pass  # Another drive: keep the absolute path.
    settings.image.filepath_raw = path
    settings.image.pack()


def bake(settings):
    """Sample every ramp into the atlas image."""
    image = ensure_image(settings)
    pixels = render_pixels(settings)
    image.pixels.foreach_set(pixels.ravel())
    image.update()
    _sync_alpha(settings, bool((pixels[:, :, 3] < 0.999).any()))
    _signatures[_key(settings)] = signature(settings)
    _redraw()
    return image


# --- Material ----------------------------------------------------------------

def ensure_material(settings):
    image = settings.image or bake(settings)
    if settings.material is not None:
        return settings.material

    material = bpy.data.materials.new(MATERIAL_NAME)
    material.use_fake_user = True
    if material.node_tree is None:
        material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()

    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (300, 0)
    shader = nodes.new("ShaderNodeBsdfPrincipled")
    shader.location = (0, 0)
    shader.inputs["Roughness"].default_value = 0.8
    texture = nodes.new("ShaderNodeTexImage")
    texture.name = TEXTURE_NODE_NAME
    texture.location = (-320, 0)
    texture.image = image
    texture.extension = "EXTEND"
    # Solid view in "Texture" color mode shows the active node's image.
    nodes.active = texture

    links = material.node_tree.links
    links.new(texture.outputs["Color"], shader.inputs["Base Color"])
    links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    settings.material = material

    _sync_alpha(settings, bool((render_pixels(settings)[:, :, 3] < 0.999).any()))
    return material


def ramp_lut(node):
    """A ramp's colors at evenly spaced positions, and whether it is stepped.

    Colors are linear, as the ramp gives them, with no 8 bit rounding.
    """
    ramp = node.color_ramp
    lut = np.array([ramp.evaluate(i / (LUT_SIZE - 1))[:]
                    for i in range(LUT_SIZE)], dtype=np.float64)
    return lut, ramp.interpolation == "CONSTANT"


def ensure_vertex_material(settings):
    """The shared material that shows the vertex colors, with no texture."""
    if settings.vertex_material is not None:
        return settings.vertex_material

    material = bpy.data.materials.new(VERTEX_MATERIAL_NAME)
    material.use_fake_user = True
    if material.node_tree is None:
        material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()

    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (300, 0)
    shader = nodes.new("ShaderNodeBsdfPrincipled")
    shader.location = (0, 0)
    shader.inputs["Roughness"].default_value = 0.8
    colors = nodes.new("ShaderNodeVertexColor")
    colors.location = (-320, 0)
    colors.layer_name = core.COLOR_ATTRIBUTE

    links = material.node_tree.links
    links.new(colors.outputs["Color"], shader.inputs["Base Color"])
    links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    settings.vertex_material = material
    return material


def _sync_alpha(settings, needed):
    """Connect the texture alpha only while some gradient is see-through.

    A permanently connected alpha would make exporters treat the material as
    transparent.
    """
    material = settings.material
    if material is None or material.node_tree is None:
        return
    texture = material.node_tree.nodes.get(TEXTURE_NODE_NAME)
    if texture is None:
        return
    shader = next((n for n in material.node_tree.nodes
                   if n.type == "BSDF_PRINCIPLED"), None)
    if shader is None:
        return
    socket = shader.inputs["Alpha"]
    if needed and not socket.is_linked:
        material.node_tree.links.new(texture.outputs["Alpha"], socket)
    elif not needed and socket.is_linked:
        for link in list(socket.links):
            if link.from_node == texture:
                material.node_tree.links.remove(link)
                socket.default_value = 1.0


# --- Layout changes ----------------------------------------------------------

def atlas_materials(settings):
    """Every material that reads the atlas."""
    found = set()
    if settings.material is not None:
        found.add(settings.material)
    if settings.image is None:
        return found
    for material in bpy.data.materials:
        tree = material.node_tree
        if tree and any(n.type == "TEX_IMAGE" and n.image == settings.image
                        for n in tree.nodes):
            found.add(material)
    return found


def _remap_meshes(settings, old, new):
    """Keep faces that use the atlas on their gradient after a resize."""
    materials = atlas_materials(settings)
    if not materials:
        return
    targets = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data.library is not None:
            continue
        indices = {i for i, slot in enumerate(obj.material_slots)
                   if slot.material in materials}
        if indices:
            targets.setdefault(obj.data, set()).update(indices)

    for mesh, indices in targets.items():
        layer = next((l for l in mesh.uv_layers if l.active_render), None)
        if layer is None:
            continue
        if mesh.is_editmode:
            bm = bmesh.from_edit_mesh(mesh)
            uv_layer = bm.loops.layers.uv.get(layer.name)
            if uv_layer is None:
                continue
            loops = [loop for face in bm.faces
                     if face.material_index in indices for loop in face.loops]
            if not loops:
                continue
            uvs = core.remap_uvs([loop[uv_layer].uv[:] for loop in loops],
                                 *old, *new)
            for loop, uv in zip(loops, uvs):
                loop[uv_layer].uv = uv
            bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        else:
            loops = [i for poly in mesh.polygons
                     if poly.material_index in indices for i in poly.loop_indices]
            if not loops:
                continue
            data = np.empty(len(mesh.loops) * 2, dtype=np.float32)
            layer.uv.foreach_get("vector", data)
            data = data.reshape(-1, 2)
            data[loops] = core.remap_uvs(data[loops], *old, *new)
            layer.uv.foreach_set("vector", data.ravel())
            mesh.update()


def update_layout(settings, context):
    """Property callback for the slot count, strip width and height."""
    highest = max((item.slot for item in settings.gradients), default=-1)
    if int(settings.slot_count) <= highest:
        settings.slot_count = str(settings.layout_slots)
        message = f"Slot {highest} is in use. Remove gradients before shrinking."
        if context.window_manager is not None and not bpy.app.background:
            context.window_manager.popup_menu(
                lambda menu, _: menu.layout.label(text=message),
                title="Gradient Atlas", icon="ERROR")
        else:
            print("Gradient Atlas:", message)
        return

    new = (int(settings.slot_count), int(settings.height))
    old = (settings.layout_slots or new[0], settings.layout_height or new[1])
    if settings.image is not None:
        if old != new:
            _remap_meshes(settings, old, new)
        bake(settings)
    settings.layout_slots, settings.layout_height = new


# --- Live update -------------------------------------------------------------

_signatures = {}


def _key(settings):
    return settings.id_data.session_uid


def signature(settings):
    """Everything that affects the atlas pixels."""
    parts = [atlas_size(settings), int(settings.strip_width)]
    for item in settings.gradients:
        node = ramp_node(settings, item)
        if node is None:
            continue
        ramp = node.color_ramp
        parts.append((
            item.slot, ramp.color_mode, ramp.interpolation,
            ramp.hue_interpolation,
            tuple((e.position, *e.color) for e in ramp.elements),
        ))
    image = settings.image
    parts.append(image.session_uid if image else None)
    return tuple(parts)


def refresh():
    """Re-bake changed gradients, then pack once the changes have settled."""
    for scene in bpy.data.scenes:
        settings = scene.gradient_atlas
        if settings.ramp_tree is None:
            continue
        if (settings.live_update
                and signature(settings) != _signatures.get(_key(settings))):
            bake(settings)
        else:
            store(settings)


def _tick():
    # Writing image pixels while a render reads them is not safe.
    if not bpy.app.is_job_running("RENDER"):
        try:
            refresh()
        except Exception:
            # An exception would unregister the timer for the whole session.
            import traceback
            traceback.print_exc()
    return TICK_SECONDS


def _redraw():
    manager = bpy.context.window_manager
    if manager is None:
        return
    for window in manager.windows:
        for area in window.screen.areas:
            if area.type in {"VIEW_3D", "IMAGE_EDITOR", "PROPERTIES"}:
                area.tag_redraw()


@persistent
def _on_load(*_):
    # A loaded file already holds a matching atlas, so don't mark it modified.
    _signatures.clear()
    for scene in bpy.data.scenes:
        settings = scene.gradient_atlas
        image = settings.image
        if image and image.packed_file and tuple(image.size) == atlas_size(settings):
            _signatures[_key(settings)] = signature(settings)


@persistent
def _on_undo(*_):
    # Undo restores the ramps but not necessarily the image pixels.
    _signatures.clear()


@persistent
def _on_save(*_):
    # Pixels written from Python are only stored in the .blend once packed.
    for scene in bpy.data.scenes:
        settings = scene.gradient_atlas
        if settings.ramp_tree is None:
            continue
        if settings.live_update and signature(settings) != _signatures.get(_key(settings)):
            bake(settings)
        store(settings)


_HANDLERS = (
    ("load_post", _on_load),
    ("undo_post", _on_undo),
    ("redo_post", _on_undo),
    ("save_pre", _on_save),
)


def register():
    for name, handler in _HANDLERS:
        getattr(bpy.app.handlers, name).append(handler)
    bpy.app.timers.register(_tick, first_interval=TICK_SECONDS, persistent=True)


def unregister():
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    for name, handler in _HANDLERS:
        handlers = getattr(bpy.app.handlers, name)
        if handler in handlers:
            handlers.remove(handler)
    _signatures.clear()
