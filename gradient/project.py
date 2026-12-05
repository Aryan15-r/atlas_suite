"""Reading the selected faces and writing their atlas UVs."""

import bmesh
import numpy as np
from mathutils import Vector

from . import core

AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}


class ProjectionError(Exception):
    pass


class Target:
    """The faces of one mesh that are about to receive a gradient."""

    def __init__(self, obj):
        self.obj = obj
        self.mesh = obj.data
        self.bm = None
        self.faces = []          # BMFace objects, or polygon indices
        self.loops = []          # BMLoop objects, or loop indices
        self.face_verts = []     # vertex indices of each face
        self.loop_verts = None   # vertex index of each loop
        self.coords = None       # (vertex_count, 3) local positions
        self.covers_all = False

    def used_vertices(self):
        return np.unique(self.loop_verts)

    def transformed(self, matrix):
        m = np.array(matrix, dtype=np.float64)
        return self.coords @ m[:3, :3].T + m[:3, 3]


def _read_edit(obj):
    target = Target(obj)
    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.index_update()
    target.bm = bm
    target.coords = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    loop_verts = []
    for face in bm.faces:
        if not face.select or face.hide:
            continue
        target.faces.append(face)
        indices = [loop.vert.index for loop in face.loops]
        target.face_verts.append(indices)
        target.loops.extend(face.loops)
        loop_verts.extend(indices)
    target.loop_verts = np.array(loop_verts, dtype=np.int64)
    target.covers_all = len(target.faces) == len(bm.faces)
    return target


def _read_object(obj):
    target = Target(obj)
    mesh = obj.data
    coords = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    target.coords = coords.reshape(-1, 3).astype(np.float64)
    loop_verts = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_verts)
    for poly in mesh.polygons:
        target.faces.append(poly.index)
        indices = list(poly.loop_indices)
        target.loops.extend(indices)
        target.face_verts.append(loop_verts[indices].tolist())
    target.loop_verts = loop_verts[target.loops].astype(np.int64)
    target.covers_all = True
    return target


def candidate_objects(context):
    if context.mode == "EDIT_MESH":
        return list(context.objects_in_mode_unique_data)
    return [o for o in context.selected_objects if o.type == "MESH"]


def gather(context):
    """Selected faces in Edit Mode, or whole selected meshes in Object Mode."""
    if context.mode not in {"OBJECT", "EDIT_MESH"}:
        raise ProjectionError("Switch to Object Mode or Edit Mode")
    context.view_layer.update()

    reader = _read_edit if context.mode == "EDIT_MESH" else _read_object
    targets, seen = [], set()
    active = context.active_object
    # Active object first, so it wins when several objects share one mesh.
    objects = sorted(candidate_objects(context), key=lambda o: o != active)
    for obj in objects:
        if obj.data in seen or obj.data.library is not None:
            continue
        seen.add(obj.data)
        target = reader(obj)
        if target.faces:
            targets.append(target)

    if not targets:
        if context.mode == "EDIT_MESH":
            raise ProjectionError("Select at least one face")
        raise ProjectionError("Select a mesh object that has faces")
    return targets


def selection_center(targets):
    """World-space centre of the bounding box of all targeted vertices."""
    points = np.concatenate([
        t.transformed(t.obj.matrix_world)[t.used_vertices()] for t in targets
    ])
    return Vector((points.min(axis=0) + points.max(axis=0)) / 2.0)


def _positions(context, target, targets, space, use_local):
    """Vertex positions in the frame the gradient direction is expressed in."""
    if not use_local:
        return target.transformed(target.obj.matrix_world)
    if space != "SELECTION":
        return target.coords
    # One gradient across several objects needs one frame: the active object's.
    active = context.active_object
    reference = next((t.obj for t in targets if t.obj == active), targets[0].obj)
    return target.transformed(
        reference.matrix_world.inverted_safe() @ target.obj.matrix_world)


def compute_t(context, targets, *, direction, space, use_local=False,
              bounds=None):
    """Gradient position (0..1 before range settings) for every targeted loop.

    ``bounds`` fixes where the gradient starts and ends along ``direction``;
    otherwise it is fitted according to ``space``. Returns the per-target
    arrays and the number of groups that were flat along the direction.
    """
    direction = np.array(direction, dtype=np.float64)
    length = np.linalg.norm(direction)
    if length < 1e-12:
        raise ProjectionError("The gradient direction has no length")

    positions = [_positions(context, t, targets, space, use_local)
                 for t in targets]
    projected = [p @ direction for p in positions]
    results = [np.empty(len(t.loop_verts)) for t in targets]
    flat = 0

    if bounds is not None:
        low, high = bounds
        for result, values, target in zip(results, projected, targets):
            result[:] = core.normalize(values[target.loop_verts], low, high, 0.0)
        return results, flat

    if space == "SELECTION":
        values = np.concatenate(
            [v[t.loop_verts] for v, t in zip(projected, targets)])
        points = np.concatenate(
            [p[t.used_vertices()] for p, t in zip(positions, targets)])
        tolerance = core.flat_tolerance(points) * length
        low, high = values.min(), values.max()
        flat = int(high - low <= tolerance)
        for result, v, target in zip(results, projected, targets):
            result[:] = core.normalize(v[target.loop_verts], low, high, tolerance)
        return results, flat

    for result, points, values, target in zip(results, positions, projected,
                                              targets):
        if space == "ISLAND":
            labels = core.connected_groups(target.face_verts, len(points))
            loop_labels = labels[target.loop_verts]
        else:
            loop_labels = np.zeros(len(target.loop_verts), dtype=np.int64)

        order = np.argsort(loop_labels, kind="stable")
        breaks = np.flatnonzero(np.diff(loop_labels[order])) + 1
        for group in np.split(order, breaks):
            verts = target.loop_verts[group]
            v = values[verts]
            tolerance = core.flat_tolerance(points[verts]) * length
            low, high = v.min(), v.max()
            flat += int(high - low <= tolerance)
            result[group] = core.normalize(v, low, high, tolerance)

    return results, flat


def _material_slot(obj, material, covers_all):
    for index, slot in enumerate(obj.material_slots):
        if slot.material == material:
            return index
    if covers_all and len(obj.material_slots) == 1:
        obj.material_slots[0].material = material
        return 0
    if not covers_all and len(obj.material_slots) == 0:
        # Keep the untouched faces off the gradient material.
        obj.data.materials.append(None)
    obj.data.materials.append(material)
    return len(obj.material_slots) - 1


def _assign_slot(target, slot):
    """Give the target's faces a material slot. The caller updates the mesh."""
    if target.bm is not None:
        for face in target.faces:
            face.material_index = slot
        return
    mesh = target.mesh
    indices = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", indices)
    indices[target.faces] = slot
    mesh.polygons.foreach_set("material_index", indices)


def write(target, u, v, material=None):
    """Write the UVs (u is one number, v one per loop) and assign the material."""
    mesh, obj = target.mesh, target.obj
    slot = None
    if material is not None:
        slot = _material_slot(obj, material, target.covers_all)

    if target.bm is not None:
        bm = target.bm
        # Gathered BMesh references go stale if a layer is added, so re-read.
        if bm.loops.layers.uv.active is None:
            bm.loops.layers.uv.new("UVMap")
            fresh = _read_edit(obj)
            target.faces, target.loops = fresh.faces, fresh.loops
        uv_layer = bm.loops.layers.uv.active
        for loop, value in zip(target.loops, v):
            loop[uv_layer].uv = (u, value)
        if slot is not None:
            _assign_slot(target, slot)
        bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
    else:
        if not mesh.uv_layers:
            mesh.uv_layers.new(name="UVMap")
        layer = mesh.uv_layers.active
        # The material samples the render UV map, so make it the one we write.
        layer.active_render = True
        data = np.empty(len(mesh.loops) * 2, dtype=np.float32)
        layer.uv.foreach_get("vector", data)
        data = data.reshape(-1, 2)
        data[target.loops, 0] = u
        data[target.loops, 1] = v
        layer.uv.foreach_set("vector", data.ravel())
        if slot is not None:
            _assign_slot(target, slot)
        mesh.update()


WHITE = (1.0, 1.0, 1.0, 1.0)


def _edit_color_layer(bm):
    """The gradient color layer of an edit mesh and whether it was just made."""
    layer = bm.loops.layers.float_color.get(core.COLOR_ATTRIBUTE)
    if layer is not None:
        return layer, False
    # A leftover with this name but another type or domain is replaced: the name
    # belongs to this add-on.
    for layers in (bm.loops.layers.color, bm.verts.layers.float_color,
                   bm.verts.layers.color):
        stale = layers.get(core.COLOR_ATTRIBUTE)
        if stale is not None:
            layers.remove(stale)
    return bm.loops.layers.float_color.new(core.COLOR_ATTRIBUTE), True


def _activate_color(mesh):
    """Make the gradient colors the active and render color attribute.

    Exporters read the active one, and Blender shows the render one.
    """
    attributes = mesh.color_attributes
    attribute = attributes.get(core.COLOR_ATTRIBUTE)
    attributes.active_color = attribute
    attributes.render_color_index = list(attributes).index(attribute)


def write_colors(target, colors, material=None):
    """Write one RGBA color per loop into the gradient color attribute.

    The attribute is per face corner and floating point, so nothing is rounded.
    Faces outside the target keep what they had, or white in a new attribute.
    UVs are left alone.
    """
    mesh, obj = target.mesh, target.obj
    slot = None
    if material is not None:
        slot = _material_slot(obj, material, target.covers_all)

    if target.bm is not None:
        bm = target.bm
        layer, created = _edit_color_layer(bm)
        if created:
            # Gathered BMesh references go stale if a layer is added, so re-read.
            fresh = _read_edit(obj)
            target.faces, target.loops = fresh.faces, fresh.loops
            for face in bm.faces:
                for loop in face.loops:
                    loop[layer] = WHITE
        for loop, color in zip(target.loops, np.asarray(colors).tolist()):
            loop[layer] = color
        if slot is not None:
            _assign_slot(target, slot)
        bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        # The attribute is visible to Python only once the edit mesh is flushed.
        _activate_color(mesh)
        return

    attributes = mesh.color_attributes
    attribute = attributes.get(core.COLOR_ATTRIBUTE)
    if attribute is not None and (attribute.domain != "CORNER"
                                  or attribute.data_type != "FLOAT_COLOR"):
        attributes.remove(attribute)
        attribute = None
    if attribute is None:
        attribute = attributes.new(core.COLOR_ATTRIBUTE, "FLOAT_COLOR", "CORNER")
        data = np.ones(len(mesh.loops) * 4, dtype=np.float32)
    else:
        data = np.empty(len(mesh.loops) * 4, dtype=np.float32)
        attribute.data.foreach_get("color", data)
    data = data.reshape(-1, 4)
    data[target.loops] = colors
    attribute.data.foreach_set("color", data.ravel())
    if slot is not None:
        _assign_slot(target, slot)
    mesh.update()
    _activate_color(mesh)
