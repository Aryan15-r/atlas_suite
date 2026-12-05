"""Operators."""

import bpy
from bpy.props import BoolProperty, FloatVectorProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ExportHelper
from bpy_extras.view3d_utils import region_2d_to_location_3d
from mathutils import Vector

from . import bake, core, draw, project
from .props import SHARED_NAMES, projection_properties

HIDDEN = {"HIDDEN", "SKIP_SAVE"}
MIN_DRAG_PIXELS = 5


class GRADIENTATLAS_OT_add(bpy.types.Operator):
    bl_idname = "gradient_atlas.add"
    bl_label = "Add Gradient"
    bl_description = "Add a gradient to the atlas"
    bl_options = {"REGISTER", "UNDO"}

    duplicate: BoolProperty(name="Duplicate Active", default=False,
                            options={"SKIP_SAVE"})

    def execute(self, context):
        settings = context.scene.gradient_atlas
        name, source = "Gradient", None
        if self.duplicate:
            item = bake.active_gradient(settings)
            node = bake.ramp_node(settings, item)
            if node is None:
                self.report({"ERROR"}, "There is no gradient to duplicate")
                return {"CANCELLED"}
            name, source = item.name, node.color_ramp
        if bake.add_gradient(settings, name, source) is None:
            self.report({"ERROR"}, "The atlas is full")
            return {"CANCELLED"}
        return {"FINISHED"}


class GRADIENTATLAS_OT_remove(bpy.types.Operator):
    bl_idname = "gradient_atlas.remove"
    bl_label = "Remove Gradient"
    bl_description = ("Remove the active gradient. Faces that used it turn gray "
                      "until a new gradient takes the slot")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bake.active_gradient(context.scene.gradient_atlas) is not None

    def execute(self, context):
        settings = context.scene.gradient_atlas
        bake.remove_gradient(settings, settings.active_index)
        return {"FINISHED"}


class GRADIENTATLAS_OT_bake(bpy.types.Operator):
    bl_idname = "gradient_atlas.bake"
    bl_label = "Bake Atlas"
    bl_description = "Sample the color ramps into the atlas image"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return len(context.scene.gradient_atlas.gradients) > 0

    def execute(self, context):
        settings = context.scene.gradient_atlas
        image = bake.bake(settings)
        bake.ensure_material(settings)
        self.report({"INFO"}, f"Baked {image.size[0]} x {image.size[1]} atlas")
        return {"FINISHED"}


class GRADIENTATLAS_OT_export(bpy.types.Operator, ExportHelper):
    bl_idname = "gradient_atlas.export"
    bl_label = "Export Atlas PNG"
    bl_description = "Save the atlas as a PNG file for a game engine"

    filename_ext = ".png"
    filter_glob: StringProperty(default="*.png", options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return len(context.scene.gradient_atlas.gradients) > 0

    def invoke(self, context, event):
        if not self.filepath:
            self.filepath = "gradient_atlas.png"
        return ExportHelper.invoke(self, context, event)

    def execute(self, context):
        settings = context.scene.gradient_atlas
        image = bake.bake(settings)
        path = bpy.path.ensure_ext(bpy.path.abspath(self.filepath), ".png")
        try:
            image.save(filepath=path, save_copy=True)
        except (RuntimeError, OSError) as error:
            self.report({"ERROR"}, f"Could not save the atlas: {error}")
            return {"CANCELLED"}
        bake.link_file(settings, path)
        self.report({"INFO"}, f"Saved {path}")
        return {"FINISHED"}


class GRADIENTATLAS_OT_export_fbx(bpy.types.Operator, ExportHelper):
    bl_idname = "gradient_atlas.export_fbx"
    bl_label = "Export FBX for Roblox"
    bl_description = ("Export the models as one FBX file with their textures "
                      "embedded, ready for Roblox Studio's 3D Importer")

    filename_ext = ".fbx"
    filter_glob: StringProperty(default="*.fbx", options={"HIDDEN"})
    selected_only: BoolProperty(
        name="Selected Only",
        description="Export only the selected objects",
        default=False)

    @classmethod
    def poll(cls, context):
        return len(context.scene.gradient_atlas.gradients) > 0

    def execute(self, context):
        settings = context.scene.gradient_atlas
        objects = (context.selected_objects if self.selected_only
                   else context.scene.objects)
        meshes = [o for o in objects if o.type == "MESH"]
        if not meshes:
            self.report({"ERROR"}, "There is no mesh to export")
            return {"CANCELLED"}

        # The exporter embeds the packed copy, so bring it up to date first.
        # Models that only use vertex colors need no atlas at all.
        if settings.image is not None:
            bake.bake(settings)
            bake.store(settings)
        materials = bake.atlas_materials(settings)
        if settings.vertex_material is not None:
            materials.add(settings.vertex_material)
        uses_atlas = any(slot.material in materials
                         for obj in meshes for slot in obj.material_slots)

        path = bpy.path.ensure_ext(bpy.path.abspath(self.filepath), ".fbx")
        try:
            result = bpy.ops.export_scene.fbx(
                filepath=path,
                use_selection=self.selected_only,
                # Cameras and lights are of no use to Roblox.
                object_types={"EMPTY", "ARMATURE", "MESH", "OTHER"},
                path_mode="COPY",
                embed_textures=True,
            )
        except AttributeError:
            self.report({"ERROR"}, "Enable Blender's FBX add-on first")
            return {"CANCELLED"}
        except (RuntimeError, OSError) as error:
            self.report({"ERROR"}, f"Could not export: {error}")
            return {"CANCELLED"}
        if "FINISHED" not in result:
            self.report({"ERROR"}, "Blender's FBX export did not finish")
            return {"CANCELLED"}

        if uses_atlas:
            self.report({"INFO"}, f"Exported {path}")
        else:
            self.report({"WARNING"}, f"Exported {path}, but none of its meshes "
                                     "use the gradient material")
        return {"FINISHED"}


class ProjectionOperator:
    """Projection shared by the Apply button and the line drag."""

    __annotations__ = {
        "gradient": StringProperty(name="Gradient", options={"SKIP_SAVE"}),
        "view_vector": FloatVectorProperty(size=3, options=HIDDEN),
        "line_start": FloatVectorProperty(size=3, options=HIDDEN),
        "line_end": FloatVectorProperty(size=3, options=HIDDEN),
        **projection_properties({"SKIP_SAVE"}),
    }

    @classmethod
    def poll(cls, context):
        return (context.mode in {"OBJECT", "EDIT_MESH"}
                and len(context.scene.gradient_atlas.gradients) > 0)

    def fill_from_settings(self, context):
        """Take every option the caller did not set from the panel."""
        settings = context.scene.gradient_atlas
        for name in SHARED_NAMES:
            if not self.properties.is_property_set(name):
                setattr(self, name, getattr(settings, name))
        if not self.properties.is_property_set("gradient"):
            item = bake.active_gradient(settings)
            if item is not None:
                self.gradient = item.name

    def _direction(self, context):
        """The gradient direction and, for line ends, its fixed bounds."""
        if self.direction in project.AXES:
            return project.AXES[self.direction], None
        if self.direction == "VIEW":
            if not self.properties.is_property_set("view_vector"):
                view = getattr(context.space_data, "region_3d", None)
                if view is None:
                    raise project.ProjectionError("Use View from a 3D Viewport")
                self.view_vector = view.view_rotation @ Vector((0.0, 1.0, 0.0))
            return tuple(self.view_vector), None
        if not self.properties.is_property_set("line_end"):
            raise project.ProjectionError("Use Drag Line to draw the line first")
        start, end = Vector(self.line_start), Vector(self.line_end)
        direction = end - start
        bounds = None
        if self.use_line_ends:
            bounds = (direction.dot(start), direction.dot(end))
        return tuple(direction), bounds

    def execute(self, context):
        self.fill_from_settings(context)
        settings = context.scene.gradient_atlas
        item = settings.gradients.get(self.gradient)
        if item is None:
            self.report({"ERROR"}, "Choose a gradient")
            return {"CANCELLED"}

        vertex = self.output_mode == "COLOR"
        node = bake.ramp_node(settings, item)
        if vertex and node is None:
            self.report({"ERROR"}, "The gradient has no color ramp")
            return {"CANCELLED"}

        try:
            # Everything that can fail runs before any mesh is changed.
            direction, bounds = self._direction(context)
            targets = project.gather(context)
            positions, flat = project.compute_t(
                context, targets, direction=direction, space=self.space,
                use_local=(self.direction in project.AXES
                           and self.axis_space == "LOCAL"),
                bounds=bounds)
        except project.ProjectionError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        material = None
        if vertex:
            # The colors come straight from the ramp, so the atlas isn't needed.
            lut, stepped = bake.ramp_lut(node)
            if self.assign_material:
                material = bake.ensure_vertex_material(settings)
        else:
            bake.bake(settings)
            if self.assign_material:
                material = bake.ensure_material(settings)

        u = core.strip_u(item.slot, int(settings.slot_count))
        for target, t in zip(targets, positions):
            t = core.apply_range(t, self.flip, self.range_start,
                                 self.range_end, self.offset)
            if vertex:
                project.write_colors(target, core.sample_ramp(lut, t, stepped),
                                     material)
            else:
                project.write(target, u, core.t_to_v(t, int(settings.height)),
                              material)

        faces = sum(len(t.faces) for t in targets)
        message = f"{item.name}: {faces} faces on {len(targets)} mesh(es)"
        if vertex:
            message += " as vertex colors"
        if flat:
            self.report({"WARNING"},
                        f"{message}. {flat} part(s) are flat along this "
                        "direction and got the middle color")
        else:
            self.report({"INFO"}, message)
        return {"FINISHED"}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop_search(self, "gradient", context.scene.gradient_atlas,
                           "gradients", icon="COLOR")
        draw_options(layout, self)


def draw_options(layout, data):
    """The projection options, for the panel and the redo popup."""
    # Full width, or the five buttons get cut off in a narrow sidebar.
    row = layout.row()
    row.use_property_split = False
    row.prop(data, "output_mode", expand=True)
    row = layout.row()
    row.use_property_split = False
    row.prop(data, "direction", expand=True)
    if data.direction in project.AXES:
        layout.row().prop(data, "axis_space", expand=True)
    if data.direction == "LINE":
        layout.prop(data, "use_line_ends")
    column = layout.column()
    column.active = not (data.direction == "LINE" and data.use_line_ends)
    column.prop(data, "space")

    column = layout.column(align=True)
    column.prop(data, "range_start", slider=True)
    column.prop(data, "range_end", slider=True)
    layout.prop(data, "offset", slider=True)
    layout.prop(data, "flip")
    layout.prop(data, "assign_material")


class GRADIENTATLAS_OT_apply(ProjectionOperator, bpy.types.Operator):
    bl_idname = "gradient_atlas.apply"
    bl_label = "Apply Gradient"
    bl_description = ("Project the UVs of the selected faces onto the active "
                      "gradient")
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, context, event):
        return self.execute(context)


class GRADIENTATLAS_OT_drag_line(ProjectionOperator, bpy.types.Operator):
    bl_idname = "gradient_atlas.drag_line"
    bl_label = "Drag Gradient Line"
    bl_description = ("Drag across the model: the gradient runs from where you "
                      "press to where you release")
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, context, event):
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"ERROR"}, "Start this from a 3D Viewport")
            return {"CANCELLED"}
        self.fill_from_settings(context)
        self.direction = "LINE"
        try:
            targets = project.gather(context)
        except project.ProjectionError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        # The line lies in the view plane through the middle of the selection.
        self._depth = project.selection_center(targets)
        self._region = None
        self._handle = None
        self._start = self._end = None

        context.window_manager.modal_handler_add(self)
        context.window.cursor_modal_set("CROSSHAIR")
        context.workspace.status_text_set(
            "Drag across the model to draw the gradient    Esc / right-click: cancel")
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"}:
            self._finish(context)
            return {"CANCELLED"}

        if self._region is None:
            if event.type == "LEFTMOUSE" and event.value == "PRESS":
                region = _viewport_under_mouse(context, event)
                if region is None:
                    self._finish(context)
                    return {"CANCELLED"}
                self._begin(context, region, event)
                return {"RUNNING_MODAL"}
            # Orbiting and zooming still work before the drag starts.
            return {"PASS_THROUGH"}

        if event.type == "MOUSEMOVE":
            self._end = self._local(event)
            self._region.tag_redraw()
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE":
            self._end = self._local(event)
            region, view = self._region, self._region.data
            start, end = self._start, self._end
            self._finish(context)
            if (end - start).length < MIN_DRAG_PIXELS:
                self.report({"INFO"}, "Drag further to set a direction")
                return {"CANCELLED"}
            self.line_start = region_2d_to_location_3d(region, view, start,
                                                       self._depth)
            self.line_end = region_2d_to_location_3d(region, view, end,
                                                     self._depth)
            return self.execute(context)
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        self._finish(context)

    def _local(self, event):
        return Vector((event.mouse_x - self._region.x,
                       event.mouse_y - self._region.y))

    def _begin(self, context, region, event):
        self._region = region
        self._start = self._end = self._local(event)
        settings = context.scene.gradient_atlas
        item = settings.gradients.get(self.gradient)
        node = bake.ramp_node(settings, item)
        colors = draw.preview_colors(
            node.color_ramp if node else None,
            self.flip, self.range_start, self.range_end, self.offset)
        self._handle = bpy.types.SpaceView3D.draw_handler_add(
            draw.draw_line, (self, colors), "WINDOW", "POST_PIXEL")
        region.tag_redraw()

    def line_in(self, region):
        """The dragged line if it belongs to ``region``, else None."""
        if self._region is None or region != self._region:
            return None
        return self._start, self._end

    def _finish(self, context):
        if self._handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._handle, "WINDOW")
            self._handle = None
        if self._region is not None:
            self._region.tag_redraw()
            self._region = None
        context.window.cursor_modal_restore()
        context.workspace.status_text_set(None)


def _viewport_under_mouse(context, event):
    """The 3D view drawing region under the cursor, ignoring panels on top."""
    x, y = event.mouse_x, event.mouse_y

    def contains(region):
        return (region.width > 1 and region.height > 1
                and region.x <= x < region.x + region.width
                and region.y <= y < region.y + region.height)

    for area in context.screen.areas:
        if area.type != "VIEW_3D":
            continue
        if any(contains(r) for r in area.regions if r.type != "WINDOW"):
            return None
        for region in area.regions:
            if region.type == "WINDOW" and contains(region):
                return region
    return None


CLASSES = (
    GRADIENTATLAS_OT_add,
    GRADIENTATLAS_OT_remove,
    GRADIENTATLAS_OT_bake,
    GRADIENTATLAS_OT_export,
    GRADIENTATLAS_OT_export_fbx,
    GRADIENTATLAS_OT_apply,
    GRADIENTATLAS_OT_drag_line,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
