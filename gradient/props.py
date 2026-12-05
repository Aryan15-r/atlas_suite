"""Scene settings and the projection options shared with the operators."""

import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty,
                       FloatProperty, IntProperty, PointerProperty,
                       StringProperty)

from . import bake


def projection_properties(options):
    """The projection options, used by both the panel and the operators."""
    return {
        "output_mode": EnumProperty(
            name="Output",
            description="Where the gradient's color is stored",
            items=(
                ("TEXTURE", "Texture",
                 "Point the UVs at the atlas image. Editing a gradient updates "
                 "the model"),
                ("COLOR", "Vertex Colors",
                 "Write the exact color into the mesh. No texture is needed, so "
                 "game engines cannot band it by compressing the image. Apply "
                 "again after editing a gradient"),
            ),
            default="TEXTURE", options=options),
        "direction": EnumProperty(
            name="Direction",
            description="Which way the gradient runs, from its start to its end",
            items=(
                ("X", "X", "Along the X axis"),
                ("Y", "Y", "Along the Y axis"),
                ("Z", "Z", "Along the Z axis, bottom to top"),
                ("VIEW", "View", "Bottom to top as seen in the current view"),
                ("LINE", "Line", "Along a line you drag across the model"),
            ),
            default="Z", options=options),
        "axis_space": EnumProperty(
            name="Axes",
            description="Which axes X, Y and Z refer to",
            items=(
                ("WORLD", "World", "Scene axes"),
                ("LOCAL", "Local", "Object axes. With Whole Selection, the "
                                   "active object's axes"),
            ),
            default="WORLD", options=options),
        "space": EnumProperty(
            name="Fit To",
            description="What one full gradient stretches across",
            items=(
                ("OBJECT", "Each Object", "Every object gets the full gradient"),
                ("ISLAND", "Each Mesh Piece",
                 "Every separate connected piece gets the full gradient"),
                ("SELECTION", "Whole Selection",
                 "One gradient spans everything selected"),
            ),
            default="OBJECT", options=options),
        "range_start": FloatProperty(
            name="Range Start", description="Where in the gradient to begin",
            default=0.0, min=0.0, max=1.0, subtype="FACTOR", options=options),
        "range_end": FloatProperty(
            name="Range End", description="Where in the gradient to stop",
            default=1.0, min=0.0, max=1.0, subtype="FACTOR", options=options),
        "offset": FloatProperty(
            name="Offset",
            description="Slide the used range along the gradient",
            default=0.0, min=-1.0, max=1.0, subtype="FACTOR", options=options),
        "flip": BoolProperty(
            name="Flip", description="Run the gradient the other way",
            default=False, options=options),
        "use_line_ends": BoolProperty(
            name="Use Line Ends",
            description="Put the gradient's ends where the drag began and ended, "
                        "instead of fitting it to the geometry",
            default=False, options=options),
        "assign_material": BoolProperty(
            name="Assign Material",
            description="Give the faces the shared gradient material",
            default=True, options=options),
    }


SHARED_NAMES = tuple(projection_properties(set()))


def _unique_name(item, context):
    settings = item.id_data.gradient_atlas
    others = {g.name for g in settings.gradients if g != item}
    base = item.name.strip() or "Gradient"
    name, number = base, 1
    while name in others:
        name = f"{base}.{number:03d}"
        number += 1
    if name != item.name:
        item.name = name


class GradientAtlasItem(bpy.types.PropertyGroup):
    name: StringProperty(name="Name", update=_unique_name)
    node_name: StringProperty()
    slot: IntProperty()


def _int_items(values, unit):
    return tuple((str(v), str(v), f"{v} {unit}") for v in values)


class GradientAtlasSettings(bpy.types.PropertyGroup):
    __annotations__ = {
        "gradients": CollectionProperty(type=GradientAtlasItem),
        "active_index": IntProperty(),
        "ramp_tree": PointerProperty(type=bpy.types.NodeTree),
        "image": PointerProperty(name="Atlas Image", type=bpy.types.Image),
        "material": PointerProperty(name="Material", type=bpy.types.Material),
        "vertex_material": PointerProperty(name="Vertex Color Material",
                                           type=bpy.types.Material),
        "slot_count": EnumProperty(
            name="Slots", description="How many gradient strips the atlas holds",
            items=_int_items((4, 8, 16, 32, 64), "strips"),
            default="16", update=bake.update_layout, options=set()),
        "strip_width": EnumProperty(
            name="Strip Width", description="Width of each strip in pixels",
            items=_int_items((4, 8, 16, 32, 64), "pixels"),
            default="16", update=bake.update_layout, options=set()),
        "height": EnumProperty(
            name="Height", description="Samples along each gradient, in pixels",
            items=_int_items((32, 64, 128, 256, 512, 1024), "pixels"),
            default="256", update=bake.update_layout, options=set()),
        # The layout existing UVs were made for.
        "layout_slots": IntProperty(default=16),
        "layout_height": IntProperty(default=256),
        "live_update": BoolProperty(
            name="Live Update",
            description="Re-bake the atlas as soon as a color stop changes",
            default=True, options=set()),
        **projection_properties(set()),
    }


CLASSES = (GradientAtlasItem, GradientAtlasSettings)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.gradient_atlas = PointerProperty(type=GradientAtlasSettings)


def unregister():
    del bpy.types.Scene.gradient_atlas
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
