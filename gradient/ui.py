"""The sidebar panel in the 3D Viewport."""

import bpy

from . import bake, ops


class GRADIENTATLAS_UL_gradients(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_property, index=0, flt_flag=0):
        row = layout.row(align=True)
        row.prop(item, "name", text="", emboss=False, icon="COLOR")
        slot = row.row()
        slot.alignment = "RIGHT"
        slot.label(text=f"Slot {item.slot + 1}")


class SidebarPanel:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Atlas"


class GRADIENTATLAS_PT_gradients(SidebarPanel, bpy.types.Panel):
    bl_idname = "GRADIENTATLAS_PT_gradients"
    bl_label = "Gradient Atlas"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.gradient_atlas

        if not settings.gradients:
            layout.operator("gradient_atlas.add", icon="ADD",
                            text="New Gradient")
            return

        row = layout.row()
        row.template_list("GRADIENTATLAS_UL_gradients", "", settings,
                          "gradients", settings, "active_index", rows=4)
        buttons = row.column(align=True)
        buttons.operator("gradient_atlas.add", icon="ADD", text="")
        buttons.operator("gradient_atlas.remove", icon="REMOVE", text="")
        buttons.separator()
        buttons.operator("gradient_atlas.add", icon="DUPLICATE",
                         text="").duplicate = True

        node = bake.ramp_node(settings, bake.active_gradient(settings))
        if node is not None:
            layout.template_color_ramp(node, "color_ramp", expand=True)


class GRADIENTATLAS_PT_project(SidebarPanel, bpy.types.Panel):
    bl_idname = "GRADIENTATLAS_PT_project"
    bl_label = "Apply"
    bl_parent_id = "GRADIENTATLAS_PT_gradients"

    @classmethod
    def poll(cls, context):
        return len(context.scene.gradient_atlas.gradients) > 0

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        settings = context.scene.gradient_atlas
        ops.draw_options(layout, settings)

        row = layout.row()
        row.scale_y = 1.4
        if settings.direction == "LINE":
            row.operator("gradient_atlas.drag_line", icon="IPO_LINEAR",
                         text="Drag Line and Apply")
        else:
            row.operator("gradient_atlas.apply", icon="UV")
        if context.mode not in {"OBJECT", "EDIT_MESH"}:
            layout.label(text="Use Object or Edit Mode", icon="INFO")


class GRADIENTATLAS_PT_export(SidebarPanel, bpy.types.Panel):
    bl_idname = "GRADIENTATLAS_PT_export"
    bl_label = "Export"
    bl_parent_id = "GRADIENTATLAS_PT_gradients"

    @classmethod
    def poll(cls, context):
        return len(context.scene.gradient_atlas.gradients) > 0

    def draw(self, context):
        layout = self.layout
        layout.operator("gradient_atlas.export_fbx", icon="EXPORT")
        layout.operator("gradient_atlas.export", icon="IMAGE_DATA")


class GRADIENTATLAS_PT_atlas(SidebarPanel, bpy.types.Panel):
    bl_idname = "GRADIENTATLAS_PT_atlas"
    bl_label = "Atlas Texture"
    bl_parent_id = "GRADIENTATLAS_PT_gradients"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return len(context.scene.gradient_atlas.gradients) > 0

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        settings = context.scene.gradient_atlas

        column = layout.column()
        column.prop(settings, "slot_count")
        column.prop(settings, "strip_width")
        column.prop(settings, "height")
        width, height = bake.atlas_size(settings)
        layout.label(text=f"Image size: {width} x {height}", icon="IMAGE_DATA")

        layout.prop(settings, "live_update")
        layout.operator("gradient_atlas.bake", icon="FILE_REFRESH")


CLASSES = (
    GRADIENTATLAS_UL_gradients,
    GRADIENTATLAS_PT_gradients,
    GRADIENTATLAS_PT_project,
    GRADIENTATLAS_PT_export,
    GRADIENTATLAS_PT_atlas,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
