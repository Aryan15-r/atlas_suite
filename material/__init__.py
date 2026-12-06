# SPDX-License-Identifier: GPL-3.0-or-later
import json
import math
import os
import bpy
import bmesh
import blf
import gpu
import numpy as np
from mathutils import Matrix, Vector
from bpy.props import (
    IntProperty,
    FloatProperty,
    BoolProperty,
    StringProperty,
    EnumProperty,
)
from bpy.types import Panel, Operator, PropertyGroup


# ---------------------------------------------------------------------------
# Color & PBR Extraction Helpers
# ---------------------------------------------------------------------------

def linear_to_srgb(c: float) -> float:
    """Convert a single linear color channel to sRGB space."""
    if c <= 0.0031308:
        return 12.92 * c
    return 1.055 * (c ** (1.0 / 2.4)) - 0.055


def find_linked_image(socket: bpy.types.NodeSocket | None) -> bpy.types.Image | None:
    """Trace upstream shader links from a socket to find a connected Image Texture."""
    if socket is None or not socket.is_linked:
        return None

    visited = set()
    stack = [link.from_node for link in socket.links]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)

        if node.type == 'TEX_IMAGE' and node.image is not None:
            if not node.image.has_data:
                try:
                    _ = node.image.pixels[0]
                except Exception:
                    pass
            w, h = node.image.size
            if w > 0 and h > 0:
                return node.image

        for inp in node.inputs:
            if inp.is_linked:
                for link in inp.links:
                    if link.from_node not in visited:
                        stack.append(link.from_node)
    return None


def get_material_pbr_values(mat: bpy.types.Material) -> dict:
    """
    Extract sRGB Base Color, linear Roughness, linear Metallic values, and any
    linked Image Textures from a Blender material's Principled BSDF.
    """
    rgba_linear = None
    roughness = 0.7
    metallic = 0.0
    base_image = None
    roughness_image = None
    metallic_image = None

    if mat is not None:
        if mat.use_nodes and mat.node_tree:
            for node in mat.node_tree.nodes:
                if node.type == 'BSDF_PRINCIPLED':
                    base_in = node.inputs.get("Base Color")
                    if base_in is not None:
                        rgba_linear = tuple(base_in.default_value)
                        base_image = find_linked_image(base_in)
                    rough_in = node.inputs.get("Roughness")
                    if rough_in is not None:
                        roughness = float(rough_in.default_value)
                        roughness_image = find_linked_image(rough_in)
                    metal_in = node.inputs.get("Metallic")
                    if metal_in is not None:
                        metallic = float(metal_in.default_value)
                        metallic_image = find_linked_image(metal_in)
                    break
                elif node.type == 'BSDF_DIFFUSE':
                    col_in = node.inputs.get("Color")
                    if col_in is not None:
                        rgba_linear = tuple(col_in.default_value)
                        base_image = find_linked_image(col_in)
                    break

        if rgba_linear is None:
            rgba_linear = tuple(mat.diffuse_color)
    else:
        rgba_linear = (0.8, 0.8, 0.8, 1.0)

    srgb_color = (
        max(0.0, min(1.0, linear_to_srgb(rgba_linear[0]))),
        max(0.0, min(1.0, linear_to_srgb(rgba_linear[1]))),
        max(0.0, min(1.0, linear_to_srgb(rgba_linear[2]))),
        1.0,
    )

    return {
        "color": srgb_color,
        "roughness": max(0.0, min(1.0, roughness)),
        "metallic": max(0.0, min(1.0, metallic)),
        "image": base_image,
        "roughness_image": roughness_image,
        "metallic_image": metallic_image,
    }


def get_contrasting_text_color(bg_rgba: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Return dark or light RGBA depending on background luminance."""
    luminance = 0.2126 * bg_rgba[0] + 0.7152 * bg_rgba[1] + 0.0722 * bg_rgba[2]
    return (0.05, 0.05, 0.05, 1.0) if luminance > 0.5 else (0.95, 0.95, 0.95, 1.0)


def _ortho_matrix(left: float, right: float, bottom: float, top: float) -> Matrix:
    """Build a 4x4 orthographic projection matrix for GPU offscreen rendering."""
    mat = Matrix.Identity(4)
    mat[0][0] = 2.0 / (right - left)
    mat[1][1] = 2.0 / (top - bottom)
    mat[2][2] = -1.0
    mat[0][3] = -(right + left) / (right - left)
    mat[1][3] = -(top + bottom) / (top - bottom)
    return mat


def render_text_bitmap(text: str, width: int, height: int, text_color: tuple[float, float, float, float]) -> list[float]:
    """
    Use Blender's built-in `blf` and `gpu.types.GPUOffScreen` to rasterize
    text centered inside a transparent buffer of size (width x height).
    """
    offscreen = gpu.types.GPUOffScreen(width, height)
    with offscreen.bind():
        fb = gpu.state.active_framebuffer_get()
        fb.clear(color=(0.0, 0.0, 0.0, 0.0))

        with gpu.matrix.push_pop():
            gpu.matrix.load_identity()
            gpu.matrix.load_projection_matrix(_ortho_matrix(0, width, 0, height))

            font_id = 0
            target_w = width * 0.85
            font_size = max(10, int(height * 0.16))
            blf.size(font_id, font_size)
            text_w, text_h = blf.dimensions(font_id, text)

            while text_w > target_w and font_size > 8:
                font_size -= 1
                blf.size(font_id, font_size)
                text_w, text_h = blf.dimensions(font_id, text)

            pos_x = (width - text_w) * 0.5
            pos_y = (height - text_h) * 0.5

            blf.position(font_id, pos_x, pos_y, 0.0)
            blf.color(font_id, *text_color)
            blf.draw(font_id, text)

        buffer = fb.read_color(0, 0, width, height, 4, 0, 'FLOAT')

    offscreen.free()
    buffer.dimensions = width * height * 4
    return list(buffer)


def create_fresh_image(name: str, resolution: int, is_data: bool = False) -> bpy.types.Image:
    """
    Safely replace any existing packed image datablock with a fresh unpacked
    image so Blender never corrupts or blanks out the pixel buffer on re-runs.
    """
    old_img = bpy.data.images.get(name)
    if old_img is not None:
        if old_img.packed_file is not None:
            old_img.unpack(method='REMOVE')
        bpy.data.images.remove(old_img, do_unlink=True)

    img = bpy.data.images.new(
        name=name,
        width=resolution,
        height=resolution,
        alpha=False,
        float_buffer=False,
    )
    img.colorspace_settings.name = 'Non-Color' if is_data else 'sRGB'
    return img


def blit_image_to_tile(
    dst_arr: np.ndarray,
    src_img: bpy.types.Image,
    px_rect: tuple[int, int, int, int],
    padding_ratio: float,
    fallback_rgba: tuple[float, float, float, float] = (0.15, 0.15, 0.15, 1.0),
) -> None:
    """
    Resample `src_img` into the padded inner area of `px_rect` and clamp-extend
    edge pixels into the padding border so mipmaps never bleed across tiles.
    """
    x0, y0, x1, y1 = px_rect
    tile_w = x1 - x0
    tile_h = y1 - y0
    if tile_w <= 0 or tile_h <= 0:
        return

    src_w, src_h = src_img.size
    if src_w <= 0 or src_h <= 0:
        return

    if not src_img.has_data:
        src_img.pixels[0]
    src_buf = np.empty(src_w * src_h * 4, dtype=np.float32)
    src_img.pixels.foreach_get(src_buf)
    src_arr = src_buf.reshape((src_h, src_w, 4))

    pad_px_x = round(tile_w * padding_ratio)
    pad_px_y = round(tile_h * padding_ratio)
    inner_w = max(1, tile_w - 2 * pad_px_x)
    inner_h = max(1, tile_h - 2 * pad_px_y)

    # Map every pixel in [0, tile_w) to [0, 1] over the inner padded rect,
    # clamping outside [0, inner_w) so padding pixels extend the border color.
    tx = np.arange(tile_w, dtype=np.float32) - pad_px_x + 0.5
    ty = np.arange(tile_h, dtype=np.float32) - pad_px_y + 0.5
    u = np.clip(tx / inner_w, 0.0, 1.0 - 1e-6)
    v = np.clip(ty / inner_h, 0.0, 1.0 - 1e-6)

    sx = np.clip((u * src_w).astype(np.int32), 0, src_w - 1)
    sy = np.clip((v * src_h).astype(np.int32), 0, src_h - 1)

    sampled = src_arr[np.ix_(sy, sx)].copy()
    alpha = sampled[:, :, 3:4]
    if np.any(alpha < 0.999):
        bg = np.array(fallback_rgba[:3], dtype=np.float32)
        sampled[:, :, :3] = sampled[:, :, :3] * alpha + bg * (1.0 - alpha)
    sampled[:, :, 3] = 1.0

    dst_arr[y0:y1, x0:x1] = sampled


def generate_atlas_textures(
    base_name: str,
    resolution: int,
    regions: list[dict],
    write_labels: bool,
    generate_pbr: bool,
    padding_ratio: float = 0.04,
) -> dict[str, bpy.types.Image]:
    """
    Generate the Albedo (Color) atlas and optional Roughness & Metallic atlases
    for Roblox Studio SurfaceAppearance workflows.
    """
    color_arr = np.empty((resolution, resolution, 4), dtype=np.float32)
    color_arr[:, :] = (0.15, 0.15, 0.15, 1.0)

    rough_arr = None
    metal_arr = None
    if generate_pbr:
        rough_arr = np.empty((resolution, resolution, 4), dtype=np.float32)
        rough_arr[:, :] = (0.7, 0.7, 0.7, 1.0)
        metal_arr = np.empty((resolution, resolution, 4), dtype=np.float32)
        metal_arr[:, :] = (0.0, 0.0, 0.0, 1.0)

    for reg in regions:
        x0, y0, x1, y1 = reg["px_rect"]
        r, g, b, a = reg["color"]
        rough = reg["roughness"]
        metal = reg["metallic"]
        src_image = reg.get("image")
        tile_w = x1 - x0
        tile_h = y1 - y0

        if src_image is not None:
            blit_image_to_tile(color_arr, src_image, reg["px_rect"], padding_ratio, (r, g, b, a))
        else:
            color_arr[y0:y1, x0:x1] = (r, g, b, a)

        if generate_pbr:
            rough_img = reg.get("roughness_image")
            if rough_img is not None:
                blit_image_to_tile(rough_arr, rough_img, reg["px_rect"], padding_ratio, (rough, rough, rough, 1.0))
            else:
                rough_arr[y0:y1, x0:x1] = (rough, rough, rough, 1.0)

            metal_img = reg.get("metallic_image")
            if metal_img is not None:
                blit_image_to_tile(metal_arr, metal_img, reg["px_rect"], padding_ratio, (metal, metal, metal, 1.0))
            else:
                metal_arr[y0:y1, x0:x1] = (metal, metal, metal, 1.0)

        if write_labels and src_image is None and tile_w >= 16 and tile_h >= 16:
            text_color = get_contrasting_text_color((r, g, b, a))
            text_buf = render_text_bitmap(reg["name"], tile_w, tile_h, text_color)
            text_arr = np.asarray(text_buf, dtype=np.float32).reshape((tile_h, tile_w, 4))
            alpha = text_arr[:, :, 3:4]
            mask = alpha > 0.01
            if np.any(mask):
                tile_slice = color_arr[y0:y1, x0:x1]
                tile_slice[:, :, :3] = np.where(
                    mask,
                    text_arr[:, :, :3] * alpha + tile_slice[:, :, :3] * (1.0 - alpha),
                    tile_slice[:, :, :3],
                )

    result = {}

    albedo_img = create_fresh_image(f"{base_name}_Albedo", resolution, is_data=False)
    albedo_img.pixels.foreach_set(color_arr.ravel())
    albedo_img.update()
    result["albedo"] = albedo_img

    if generate_pbr:
        rough_img = create_fresh_image(f"{base_name}_Roughness", resolution, is_data=True)
        rough_img.pixels.foreach_set(rough_arr.ravel())
        rough_img.update()
        result["roughness"] = rough_img

        metal_img = create_fresh_image(f"{base_name}_Metallic", resolution, is_data=True)
        metal_img.pixels.foreach_set(metal_arr.ravel())
        metal_img.update()
        result["metallic"] = metal_img

    return result


def bake_ambient_occlusion_into_albedo(
    context: bpy.types.Context,
    target_objs: list[bpy.types.Object],
    albedo_img: bpy.types.Image,
    resolution: int,
    ao_strength: float,
    ao_distance: float,
    ao_samples: int,
) -> None:
    """
    Bake Ambient Occlusion for `target_objs` using Cycles and multiply it into
    `albedo_img` so low-poly edges and crevices stand out in Roblox.
    """
    if not target_objs or ao_strength <= 0.0:
        return

    ao_img = create_fresh_image("__RobloxAtlas_AO_Temp", resolution, is_data=True)
    ao_mat = bpy.data.materials.new(name="__RobloxAtlas_AO_BakeMat")
    ao_mat.use_nodes = True
    nodes = ao_mat.node_tree.nodes
    links = ao_mat.node_tree.links
    nodes.clear()

    out_node = nodes.new(type="ShaderNodeOutputMaterial")
    out_node.location = (300, 0)

    emit_node = nodes.new(type="ShaderNodeEmission")
    emit_node.location = (100, 0)
    links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])

    ao_node = nodes.new(type="ShaderNodeAmbientOcclusion")
    ao_node.location = (-150, 0)
    ao_node.samples = ao_samples
    ao_node.inputs["Distance"].default_value = ao_distance
    links.new(ao_node.outputs["AO"], emit_node.inputs["Color"])

    target_tex = nodes.new(type="ShaderNodeTexImage")
    target_tex.location = (-150, -220)
    target_tex.image = ao_img
    nodes.active = target_tex
    target_tex.select = True

    scene = context.scene
    prev_engine = scene.render.engine
    prev_samples = scene.cycles.samples if hasattr(scene, "cycles") else None
    prev_selected = list(context.selected_objects)
    prev_active = context.view_layer.objects.active

    try:
        for obj in target_objs:
            obj.data.materials.clear()
            obj.data.materials.append(ao_mat)
            for poly in obj.data.polygons:
                poly.material_index = 0

        bpy.ops.object.select_all(action='DESELECT')
        for obj in target_objs:
            obj.select_set(True)
        context.view_layer.objects.active = target_objs[0]

        scene.render.engine = 'CYCLES'
        scene.cycles.samples = 1
        bpy.ops.object.bake(
            type='EMIT',
            use_clear=True,
            margin=2,
            use_selected_to_active=False,
        )

        total_floats = resolution * resolution * 4
        ao_buf = np.empty(total_floats, dtype=np.float32)
        ao_img.pixels.foreach_get(ao_buf)
        ao_arr = ao_buf.reshape((resolution, resolution, 4))

        albedo_buf = np.empty(total_floats, dtype=np.float32)
        albedo_img.pixels.foreach_get(albedo_buf)
        albedo_arr = albedo_buf.reshape((resolution, resolution, 4))

        # Multiply albedo by AO tinted by strength: albedo * lerp(1.0, ao, strength)
        ao_factor = 1.0 - ao_strength + ao_strength * ao_arr[:, :, :3]
        albedo_arr[:, :, :3] = np.clip(albedo_arr[:, :, :3] * ao_factor, 0.0, 1.0)

        albedo_img.pixels.foreach_set(albedo_arr.ravel())
        albedo_img.update()
        albedo_img.pack()
    finally:
        scene.render.engine = prev_engine
        if prev_samples is not None and hasattr(scene, "cycles"):
            scene.cycles.samples = prev_samples

        bpy.ops.object.select_all(action='DESELECT')
        for obj in prev_selected:
            if obj.name in bpy.data.objects:
                obj.select_set(True)
        if prev_active and prev_active.name in bpy.data.objects:
            context.view_layer.objects.active = prev_active

        bpy.data.materials.remove(ao_mat, do_unlink=True)
        bpy.data.images.remove(ao_img, do_unlink=True)


def bake_angle_shading_into_albedo(
    target_objs: list[bpy.types.Object],
    albedo_img: bpy.types.Image,
    resolution: int,
    slope_strength: float,
    dir_strength: float,
) -> None:
    """
    Apply clean, noise-free per-face shading to `albedo_img` based on each
    face's world-space elevation angle from 0 deg (flat) and 90 deg (vertical),
    plus optional top-vs-side directional contrast for low-poly readability.
    """
    if not target_objs or (slope_strength <= 0.0 and dir_strength <= 0.0):
        return

    shade_mask = np.ones((resolution, resolution), dtype=np.float32)
    painted = np.zeros((resolution, resolution), dtype=bool)

    for obj in target_objs:
        mesh = obj.data
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()

        uv_layer = bm.loops.layers.uv.active
        if uv_layer is None:
            bm.free()
            continue

        normal_mat = obj.matrix_world.to_3x3().inverted_safe().transposed()

        for face in bm.faces:
            if len(face.loops) < 3:
                continue

            wn = (normal_mat @ face.normal).normalized()
            nz = max(-1.0, min(1.0, float(wn.z)))
            abs_nz = abs(nz)

            # Peaks at 1.0 for 45-degree slopes; 0.0 for flat (0 deg) and vertical (90 deg)
            slope_factor = 2.0 * abs_nz * math.sqrt(max(0.0, 1.0 - abs_nz * abs_nz))
            # Directional factor: 0.0 for top (+Z), 0.5 for vertical walls, 1.0 for underside (-Z)
            dir_factor = 0.5 * (1.0 - nz)

            face_shade = 1.0 - (slope_strength * slope_factor) - (dir_strength * dir_factor)
            face_shade = max(0.15, min(1.25, face_shade))

            l0 = face.loops[0]
            for i in range(1, len(face.loops) - 1):
                l1 = face.loops[i]
                l2 = face.loops[i + 1]

                p0x = l0[uv_layer].uv.x * resolution
                p0y = l0[uv_layer].uv.y * resolution
                p1x = l1[uv_layer].uv.x * resolution
                p1y = l1[uv_layer].uv.y * resolution
                p2x = l2[uv_layer].uv.x * resolution
                p2y = l2[uv_layer].uv.y * resolution

                denom = (p1y - p2y) * (p0x - p2x) + (p2x - p1x) * (p0y - p2y)
                if abs(denom) < 1e-8:
                    continue

                x_min = max(0, int(math.floor(min(p0x, p1x, p2x))))
                x_max = min(resolution - 1, int(math.ceil(max(p0x, p1x, p2x))))
                y_min = max(0, int(math.floor(min(p0y, p1y, p2y))))
                y_max = min(resolution - 1, int(math.ceil(max(p0y, p1y, p2y))))
                if x_min > x_max or y_min > y_max:
                    continue

                xs = np.arange(x_min, x_max + 1, dtype=np.float32) + 0.5
                ys = np.arange(y_min, y_max + 1, dtype=np.float32) + 0.5
                gx, gy = np.meshgrid(xs, ys)

                b0 = ((p1y - p2y) * (gx - p2x) + (p2x - p1x) * (gy - p2y)) / denom
                b1 = ((p2y - p0y) * (gx - p2x) + (p0x - p2x) * (gy - p2y)) / denom
                b2 = 1.0 - b0 - b1

                inside = (b0 >= -1e-4) & (b1 >= -1e-4) & (b2 >= -1e-4)
                if np.any(inside):
                    sub = shade_mask[y_min:y_max + 1, x_min:x_max + 1]
                    sub_p = painted[y_min:y_max + 1, x_min:x_max + 1]
                    shade_mask[y_min:y_max + 1, x_min:x_max + 1] = np.where(inside, face_shade, sub)
                    painted[y_min:y_max + 1, x_min:x_max + 1] = sub_p | inside

        bm.free()

    # Dilate painted face shades 2px into unpainted margin pixels to prevent
    # linear-filtering seams/waves along angled UV island edges.
    for _ in range(2):
        unpainted = ~painted
        if not np.any(unpainted):
            break
        new_mask = shade_mask.copy()
        new_painted = painted.copy()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            src_y0 = max(0, -dy)
            src_y1 = resolution - max(0, dy)
            src_x0 = max(0, -dx)
            src_x1 = resolution - max(0, dx)
            dst_y0 = max(0, dy)
            dst_y1 = resolution - max(0, -dy)
            dst_x0 = max(0, dx)
            dst_x1 = resolution - max(0, -dx)

            take = (~new_painted[dst_y0:dst_y1, dst_x0:dst_x1]) & painted[src_y0:src_y1, src_x0:src_x1]
            new_mask[dst_y0:dst_y1, dst_x0:dst_x1] = np.where(
                take, shade_mask[src_y0:src_y1, src_x0:src_x1], new_mask[dst_y0:dst_y1, dst_x0:dst_x1]
            )
            new_painted[dst_y0:dst_y1, dst_x0:dst_x1] |= take
        shade_mask = new_mask
        painted = new_painted

    total_floats = resolution * resolution * 4
    albedo_buf = np.empty(total_floats, dtype=np.float32)
    albedo_img.pixels.foreach_get(albedo_buf)
    albedo_arr = albedo_buf.reshape((resolution, resolution, 4))
    albedo_arr[:, :, :3] = np.clip(albedo_arr[:, :, :3] * shade_mask[:, :, None], 0.0, 1.0)

    albedo_img.pixels.foreach_set(albedo_arr.ravel())
    albedo_img.update()


def bake_normal_shadow_into_albedo(
    target_objs: list[bpy.types.Object],
    albedo_img: bpy.types.Image,
    resolution: int,
    shadow_strength: float,
    dir_strength: float,
) -> None:
    """
    Use each mesh's face/vertex normals against a clean directional light
    (plus optional top-vs-side contrast) to draw noise-free shadows directly
    into `albedo_img`—keeping a single Albedo texture and single material.
    """
    if not target_objs or (shadow_strength <= 0.0 and dir_strength <= 0.0):
        return

    shade_mask = np.ones((resolution, resolution), dtype=np.float32)
    painted = np.zeros((resolution, resolution), dtype=bool)
    light_dir = np.array([0.45, -0.55, 0.70], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)

    for obj in target_objs:
        mesh = obj.data
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        bm.verts.ensure_lookup_table()

        uv_layer = bm.loops.layers.uv.active
        if uv_layer is None:
            bm.free()
            continue

        normal_mat = obj.matrix_world.to_3x3().inverted_safe().transposed()

        for face in bm.faces:
            if len(face.loops) < 3:
                continue

            fn_world = np.array((normal_mat @ face.normal).normalized(), dtype=np.float32)

            l0 = face.loops[0]
            for i in range(1, len(face.loops) - 1):
                l1 = face.loops[i]
                l2 = face.loops[i + 1]

                p0x = l0[uv_layer].uv.x * resolution
                p0y = l0[uv_layer].uv.y * resolution
                p1x = l1[uv_layer].uv.x * resolution
                p1y = l1[uv_layer].uv.y * resolution
                p2x = l2[uv_layer].uv.x * resolution
                p2y = l2[uv_layer].uv.y * resolution

                denom = (p1y - p2y) * (p0x - p2x) + (p2x - p1x) * (p0y - p2y)
                if abs(denom) < 1e-8:
                    continue

                x_min = max(0, int(math.floor(min(p0x, p1x, p2x))))
                x_max = min(resolution - 1, int(math.ceil(max(p0x, p1x, p2x))))
                y_min = max(0, int(math.floor(min(p0y, p1y, p2y))))
                y_max = min(resolution - 1, int(math.ceil(max(p0y, p1y, p2y))))
                if x_min > x_max or y_min > y_max:
                    continue

                xs = np.arange(x_min, x_max + 1, dtype=np.float32) + 0.5
                ys = np.arange(y_min, y_max + 1, dtype=np.float32) + 0.5
                gx, gy = np.meshgrid(xs, ys)

                b0 = ((p1y - p2y) * (gx - p2x) + (p2x - p1x) * (gy - p2y)) / denom
                b1 = ((p2y - p0y) * (gx - p2x) + (p0x - p2x) * (gy - p2y)) / denom
                b2 = 1.0 - b0 - b1

                inside = (b0 >= -1e-4) & (b1 >= -1e-4) & (b2 >= -1e-4)
                if not np.any(inside):
                    continue

                if face.smooth:
                    vn0 = np.array((normal_mat @ l0.vert.normal).normalized(), dtype=np.float32)
                    vn1 = np.array((normal_mat @ l1.vert.normal).normalized(), dtype=np.float32)
                    vn2 = np.array((normal_mat @ l2.vert.normal).normalized(), dtype=np.float32)
                    cb0 = np.clip(b0, 0.0, 1.0)
                    cb1 = np.clip(b1, 0.0, 1.0)
                    cb2 = np.clip(b2, 0.0, 1.0)
                    n_px = cb0[..., None] * vn0 + cb1[..., None] * vn1 + cb2[..., None] * vn2
                    n_len = np.maximum(np.linalg.norm(n_px, axis=-1, keepdims=True), 1e-6)
                    n_px = n_px / n_len
                    ndotl = np.sum(n_px * light_dir, axis=-1)
                    nz = np.clip(n_px[..., 2], -1.0, 1.0)
                else:
                    ndotl = float(np.dot(fn_world, light_dir))
                    nz = float(np.clip(fn_world[2], -1.0, 1.0))

                lit = 0.5 * (ndotl + 1.0)
                dir_factor = 0.5 * (1.0 - nz)
                tri_shade = np.clip(
                    1.0 - shadow_strength * (1.0 - lit) - dir_strength * dir_factor,
                    0.15,
                    1.2,
                )

                sub = shade_mask[y_min:y_max + 1, x_min:x_max + 1]
                sub_p = painted[y_min:y_max + 1, x_min:x_max + 1]
                shade_mask[y_min:y_max + 1, x_min:x_max + 1] = np.where(inside, tri_shade, sub)
                painted[y_min:y_max + 1, x_min:x_max + 1] = sub_p | inside

        bm.free()

    # 2px dilation into unpainted pixels to prevent linear-filtering seams
    for _ in range(2):
        if not np.any(~painted):
            break
        new_mask = shade_mask.copy()
        new_painted = painted.copy()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            src_y0, src_y1 = max(0, -dy), resolution - max(0, dy)
            src_x0, src_x1 = max(0, -dx), resolution - max(0, dx)
            dst_y0, dst_y1 = max(0, dy), resolution - max(0, -dy)
            dst_x0, dst_x1 = max(0, dx), resolution - max(0, -dx)

            take = (~new_painted[dst_y0:dst_y1, dst_x0:dst_x1]) & painted[src_y0:src_y1, src_x0:src_x1]
            new_mask[dst_y0:dst_y1, dst_x0:dst_x1] = np.where(
                take, shade_mask[src_y0:src_y1, src_x0:src_x1], new_mask[dst_y0:dst_y1, dst_x0:dst_x1]
            )
            new_painted[dst_y0:dst_y1, dst_x0:dst_x1] |= take
        shade_mask = new_mask
        painted = new_painted

    total_floats = resolution * resolution * 4
    albedo_buf = np.empty(total_floats, dtype=np.float32)
    albedo_img.pixels.foreach_get(albedo_buf)
    albedo_arr = albedo_buf.reshape((resolution, resolution, 4))
    albedo_arr[:, :, :3] = np.clip(albedo_arr[:, :, :3] * shade_mask[:, :, None], 0.0, 1.0)

    albedo_img.pixels.foreach_set(albedo_arr.ravel())
    albedo_img.update()


def bake_scifi_surface_detail(
    context: bpy.types.Context,
    target_objs: list[bpy.types.Object],
    textures: dict[str, bpy.types.Image],
    resolution: int,
    strength: float,
    speck_amount: float,
    scale: float,
    metalness_floor: float,
) -> None:
    """
    Bake seamless 3D procedural sci-fi painted-metal detail (soft mottling,
    fine grain, and sparse light-gray/white micro-specks) into Albedo and
    optional PBR Roughness/Metallic maps for clean GAR-style sci-fi assets.
    """
    if not target_objs or (strength <= 0.0 and speck_amount <= 0.0):
        return

    scifi_img = create_fresh_image("__RobloxAtlas_SciFi_Temp", resolution, is_data=True)
    scifi_mat = bpy.data.materials.new(name="__RobloxAtlas_SciFi_BakeMat")
    scifi_mat.use_nodes = True
    nodes = scifi_mat.node_tree.nodes
    links = scifi_mat.node_tree.links
    nodes.clear()

    out_node = nodes.new(type="ShaderNodeOutputMaterial")
    out_node.location = (620, 0)

    emit_node = nodes.new(type="ShaderNodeEmission")
    emit_node.location = (440, 0)
    links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])

    comb_node = nodes.new(type="ShaderNodeCombineColor")
    comb_node.location = (240, 0)
    links.new(comb_node.outputs["Color"], emit_node.inputs["Color"])

    tex_coord = nodes.new(type="ShaderNodeTexCoord")
    tex_coord.location = (-450, 0)

    # R: soft low-frequency tonal mottling
    noise_mottle = nodes.new(type="ShaderNodeTexNoise")
    noise_mottle.location = (-200, 180)
    noise_mottle.inputs["Scale"].default_value = 2.5 * scale
    noise_mottle.inputs["Detail"].default_value = 6.0
    noise_mottle.inputs["Roughness"].default_value = 0.65
    links.new(tex_coord.outputs["Object"], noise_mottle.inputs["Vector"])
    links.new(noise_mottle.outputs["Fac"], comb_node.inputs["Red"])

    # G: fine brushed/metallic micro-grain
    noise_grain = nodes.new(type="ShaderNodeTexNoise")
    noise_grain.location = (-200, 0)
    noise_grain.inputs["Scale"].default_value = 28.0 * scale
    noise_grain.inputs["Detail"].default_value = 8.0
    noise_grain.inputs["Roughness"].default_value = 0.7
    links.new(tex_coord.outputs["Object"], noise_grain.inputs["Vector"])
    links.new(noise_grain.outputs["Fac"], comb_node.inputs["Green"])

    # B: sparse small white/grayish micro-specks
    noise_speck = nodes.new(type="ShaderNodeTexNoise")
    noise_speck.location = (-200, -180)
    noise_speck.inputs["Scale"].default_value = 75.0 * scale
    noise_speck.inputs["Detail"].default_value = 2.0
    noise_speck.inputs["Roughness"].default_value = 0.5
    links.new(tex_coord.outputs["Object"], noise_speck.inputs["Vector"])

    sub_node = nodes.new(type="ShaderNodeMath")
    sub_node.operation = 'SUBTRACT'
    sub_node.location = (0, -180)
    sub_node.inputs[1].default_value = 0.72
    links.new(noise_speck.outputs["Fac"], sub_node.inputs[0])

    mul_node = nodes.new(type="ShaderNodeMath")
    mul_node.operation = 'MULTIPLY'
    mul_node.use_clamp = True
    mul_node.location = (120, -180)
    mul_node.inputs[1].default_value = 8.0
    links.new(sub_node.outputs["Value"], mul_node.inputs[0])
    links.new(mul_node.outputs["Value"], comb_node.inputs["Blue"])

    target_tex = nodes.new(type="ShaderNodeTexImage")
    target_tex.location = (240, -240)
    target_tex.image = scifi_img
    nodes.active = target_tex
    target_tex.select = True

    scene = context.scene
    prev_engine = scene.render.engine
    prev_samples = scene.cycles.samples if hasattr(scene, "cycles") else None
    prev_selected = list(context.selected_objects)
    prev_active = context.view_layer.objects.active

    try:
        for obj in target_objs:
            obj.data.materials.clear()
            obj.data.materials.append(scifi_mat)
            for poly in obj.data.polygons:
                poly.material_index = 0

        bpy.ops.object.select_all(action='DESELECT')
        for obj in target_objs:
            obj.select_set(True)
        context.view_layer.objects.active = target_objs[0]

        scene.render.engine = 'CYCLES'
        scene.cycles.samples = 1
        bpy.ops.object.bake(
            type='EMIT',
            use_clear=True,
            margin=2,
            use_selected_to_active=False,
        )

        total_floats = resolution * resolution * 4
        scifi_buf = np.empty(total_floats, dtype=np.float32)
        scifi_img.pixels.foreach_get(scifi_buf)
        scifi_arr = scifi_buf.reshape((resolution, resolution, 4))

        mottle = (scifi_arr[:, :, 0:1] - 0.5) * 2.0
        grain = (scifi_arr[:, :, 1:2] - 0.5) * 2.0
        specks = scifi_arr[:, :, 2:3]

        albedo_img = textures["albedo"]
        albedo_buf = np.empty(total_floats, dtype=np.float32)
        albedo_img.pixels.foreach_get(albedo_buf)
        albedo_arr = albedo_buf.reshape((resolution, resolution, 4))

        tone = 1.0 + strength * (0.14 * mottle + 0.08 * grain)
        speck_mix = np.clip(specks * speck_amount * 0.55, 0.0, 0.65)
        speck_color = np.array([0.82, 0.85, 0.88], dtype=np.float32)

        albedo_arr[:, :, :3] = np.clip(
            albedo_arr[:, :, :3] * tone * (1.0 - speck_mix) + speck_color * speck_mix,
            0.0,
            1.0,
        )
        albedo_img.pixels.foreach_set(albedo_arr.ravel())
        albedo_img.update()
        albedo_img.pack()

        rough_img = textures.get("roughness")
        if rough_img is not None:
            rough_buf = np.empty(total_floats, dtype=np.float32)
            rough_img.pixels.foreach_get(rough_buf)
            rough_arr = rough_buf.reshape((resolution, resolution, 4))
            rough_delta = strength * (0.18 * mottle + 0.10 * grain) - 0.15 * specks * speck_amount
            rough_arr[:, :, :3] = np.clip(rough_arr[:, :, :3] + rough_delta, 0.08, 0.95)
            rough_img.pixels.foreach_set(rough_arr.ravel())
            rough_img.update()
            rough_img.pack()

        metal_img = textures.get("metallic")
        if metal_img is not None and metalness_floor > 0.0:
            metal_buf = np.empty(total_floats, dtype=np.float32)
            metal_img.pixels.foreach_get(metal_buf)
            metal_arr = metal_buf.reshape((resolution, resolution, 4))
            metal_arr[:, :, :3] = np.clip(
                np.maximum(metal_arr[:, :, :3], metalness_floor),
                0.0,
                1.0,
            )
            metal_img.pixels.foreach_set(metal_arr.ravel())
            metal_img.update()
            metal_img.pack()
    finally:
        scene.render.engine = prev_engine
        if prev_samples is not None and hasattr(scene, "cycles"):
            scene.cycles.samples = prev_samples

        bpy.ops.object.select_all(action='DESELECT')
        for obj in prev_selected:
            if obj.name in bpy.data.objects:
                obj.select_set(True)
        if prev_active and prev_active.name in bpy.data.objects:
            context.view_layer.objects.active = prev_active

        bpy.data.materials.remove(scifi_mat, do_unlink=True)
        bpy.data.images.remove(scifi_img, do_unlink=True)


def smart_uv_unwrap_solid_faces(
    context: bpy.types.Context,
    target_objs: list[bpy.types.Object],
    region_lookup: dict[str, dict],
) -> None:
    """
    Run Blender's default Smart UV Project on solid-color faces so they have
    clean, non-overlapping UVs before packing/AO baking, while leaving
    gradient/image-textured UVs untouched.
    """
    prev_selected = list(context.selected_objects)
    prev_active = context.view_layer.objects.active
    prev_select_mode = tuple(context.tool_settings.mesh_select_mode)

    try:
        for obj in target_objs:
            if not obj.data.uv_layers:
                obj.data.uv_layers.new(name="UVMap")

            bpy.ops.object.select_all(action='DESELECT')
            obj.select_set(True)
            context.view_layer.objects.active = obj

            bpy.ops.object.mode_set(mode='EDIT')
            context.tool_settings.mesh_select_mode = (False, False, True)
            bm = bmesh.from_edit_mesh(obj.data)
            bm.faces.ensure_lookup_table()

            has_solid = False
            for face in bm.faces:
                s_idx = face.material_index
                slot = obj.material_slots[s_idx] if s_idx < len(obj.material_slots) else None
                mat = slot.material if slot else None
                mat_key = mat.name if mat else f"__EmptySlot_{s_idx}"
                reg = region_lookup.get(mat_key)
                is_solid = reg is not None and reg.get("image") is None
                face.select_set(is_solid)
                if is_solid:
                    has_solid = True

            bmesh.update_edit_mesh(obj.data)
            if has_solid:
                bpy.ops.uv.smart_project(
                    angle_limit=math.radians(66.0),
                    island_margin=0.0,
                    correct_aspect=True,
                    scale_to_bounds=False,
                )
            bpy.ops.object.mode_set(mode='OBJECT')
    finally:
        if context.active_object and context.active_object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        context.tool_settings.mesh_select_mode = prev_select_mode
        bpy.ops.object.select_all(action='DESELECT')
        for obj in prev_selected:
            if obj.name in bpy.data.objects:
                obj.select_set(True)
        if prev_active and prev_active.name in bpy.data.objects:
            context.view_layer.objects.active = prev_active


# ---------------------------------------------------------------------------
# Non-Destructive Backup & Restore System
# ---------------------------------------------------------------------------

BACKUP_PROP_KEY = "roblox_atlas_backup_v2"


def save_mesh_backup(obj: bpy.types.Object) -> bool:
    """
    Snapshot original material slot names, per-polygon material indices,
    and per-loop UV coordinates into a custom JSON property on the mesh
    so the user can undo/restore at any time.
    """
    mesh = obj.data
    if BACKUP_PROP_KEY in mesh:
        return False

    uv_layer = mesh.uv_layers.active
    uv_data = []
    if uv_layer is not None:
        uv_data = [round(coord, 6) for item in uv_layer.data for coord in item.uv]

    backup_payload = {
        "materials": [slot.material.name if slot.material else "" for slot in obj.material_slots],
        "poly_mat_indices": [poly.material_index for poly in mesh.polygons],
        "uv_layer_name": uv_layer.name if uv_layer else "UVMap",
        "uvs": uv_data,
    }

    mesh[BACKUP_PROP_KEY] = json.dumps(backup_payload)
    return True


def restore_mesh_backup(obj: bpy.types.Object) -> tuple[bool, str]:
    """
    Restore the mesh's original material slots, face material assignments,
    and UV coordinates from the stored backup snapshot.
    """
    mesh = obj.data
    raw_json = mesh.get(BACKUP_PROP_KEY)
    if not raw_json:
        return False, f"No atlas backup found on '{obj.name}'."

    try:
        data = json.loads(raw_json)
    except Exception as exc:
        return False, f"Corrupted backup data on '{obj.name}': {exc}"

    mat_names = data.get("materials", [])
    poly_indices = data.get("poly_mat_indices", [])
    uvs = data.get("uvs", [])
    uv_layer_name = data.get("uv_layer_name", "UVMap")

    if len(poly_indices) != len(mesh.polygons):
        return False, f"Topology changed on '{obj.name}' (polygon count mismatch); cannot restore UVs."

    mesh.materials.clear()
    suffix = ""
    if bpy.context and hasattr(bpy.context, "scene") and hasattr(bpy.context.scene, "roblox_atlas_settings"):
        suffix = bpy.context.scene.roblox_atlas_settings.disabled_suffix.strip()
    candidate_suffixes = tuple(dict.fromkeys([s for s in (suffix, "_disabled", "dissabled") if s]))

    for m_name in mat_names:
        mat = bpy.data.materials.get(m_name) if m_name else None
        if mat is None and m_name:
            for sfx in candidate_suffixes:
                mat = bpy.data.materials.get(f"{m_name}{sfx}")
                if mat is not None:
                    mat.name = m_name
                    break
        mesh.materials.append(mat)

    for poly, m_idx in zip(mesh.polygons, poly_indices):
        poly.material_index = m_idx

    if uvs:
        uv_layer = mesh.uv_layers.get(uv_layer_name) or mesh.uv_layers.active
        if uv_layer is None:
            uv_layer = mesh.uv_layers.new(name=uv_layer_name)

        expected_floats = len(uv_layer.data) * 2
        if len(uvs) == expected_floats:
            uv_layer.data.foreach_set("uv", uvs)

    mesh.update()
    del mesh[BACKUP_PROP_KEY]
    return True, f"Restored original materials and UVs on '{obj.name}'."


# ---------------------------------------------------------------------------
# UV Island Extraction & Scale-Preserving Remapping
# ---------------------------------------------------------------------------

def collect_uv_islands_by_material(
    bm: bmesh.types.BMesh,
    uv_layer: bmesh.types.BMLayerItem,
    used_mat_keys: list[str],
    face_key_fn,
) -> dict[str, list[list[bmesh.types.BMFace]]]:
    """
    Group connected UV faces into distinct UV islands per material key
    so individual island topology is kept intact.
    """
    faces_by_key: dict[str, set[bmesh.types.BMFace]] = {k: set() for k in used_mat_keys}
    for face in bm.faces:
        key = face_key_fn(face)
        if key in faces_by_key:
            faces_by_key[key].add(face)

    islands_by_key: dict[str, list[list[bmesh.types.BMFace]]] = {}

    for mat_key, mat_faces in faces_by_key.items():
        unvisited = set(mat_faces)
        islands = []

        uv_to_loops: dict[tuple[float, float], list[bmesh.types.BMLoop]] = {}
        for face in mat_faces:
            for loop in face.loops:
                uv = loop[uv_layer].uv
                coord_key = (round(uv.x, 5), round(uv.y, 5))
                uv_to_loops.setdefault(coord_key, []).append(loop)

        while unvisited:
            seed_face = unvisited.pop()
            island = [seed_face]
            stack = [seed_face]

            while stack:
                curr_face = stack.pop()
                for loop in curr_face.loops:
                    uv = loop[uv_layer].uv
                    coord_key = (round(uv.x, 5), round(uv.y, 5))
                    for linked_loop in uv_to_loops.get(coord_key, ()):
                        neighbor = linked_loop.face
                        if neighbor in unvisited:
                            unvisited.remove(neighbor)
                            island.append(neighbor)
                            stack.append(neighbor)

            islands.append(island)

        islands_by_key[mat_key] = islands

    return islands_by_key


def axis_align_uv_islands(
    uv_layer: bmesh.types.BMLayerItem,
    islands_by_key: dict[str, list[list[bmesh.types.BMFace]]],
    region_lookup: dict[str, dict],
) -> None:
    """
    Rotate each solid-color UV island around its center so its longest edge is
    strictly horizontal or vertical, reducing diagonal pixel stair-stepping.
    """
    for mat_key, islands in islands_by_key.items():
        reg = region_lookup.get(mat_key)
        if not reg or reg.get("image") is not None:
            continue

        for island in islands:
            best_len_sq = 0.0
            best_du = 1.0
            best_dv = 0.0
            sum_u = 0.0
            sum_v = 0.0
            count = 0

            for face in island:
                loops = face.loops
                n_loops = len(loops)
                for i in range(n_loops):
                    uv_a = loops[i][uv_layer].uv
                    uv_b = loops[(i + 1) % n_loops][uv_layer].uv
                    sum_u += uv_a.x
                    sum_v += uv_a.y
                    count += 1

                    du = uv_b.x - uv_a.x
                    dv = uv_b.y - uv_a.y
                    len_sq = du * du + dv * dv
                    if len_sq > best_len_sq:
                        best_len_sq = len_sq
                        best_du = du
                        best_dv = dv

            if count == 0 or best_len_sq < 1e-12:
                continue

            theta = math.atan2(best_dv, best_du)
            target = round(theta / (math.pi * 0.5)) * (math.pi * 0.5)
            rot = target - theta
            if abs(rot) < 1e-5:
                continue

            cos_r = math.cos(rot)
            sin_r = math.sin(rot)
            cu = sum_u / count
            cv = sum_v / count

            for face in island:
                for loop in face.loops:
                    uv = loop[uv_layer].uv
                    du = uv.x - cu
                    dv = uv.y - cv
                    uv.x = cu + du * cos_r - dv * sin_r
                    uv.y = cv + du * sin_r + dv * cos_r


def remap_uvs_to_regions(
    uv_layer: bmesh.types.BMLayerItem,
    islands_by_key: dict[str, list[list[bmesh.types.BMFace]]],
    region_lookup: dict[str, dict],
    padding_ratio: float,
) -> None:
    """
    Reposition all UV islands assigned to Material Key N into Region N
    while preserving relative UV island scale within each material group.
    """
    for mat_key, islands in islands_by_key.items():
        reg = region_lookup.get(mat_key)
        if not reg or not islands:
            continue

        u_min_reg, v_min_reg, u_max_reg, v_max_reg = reg["uv_rect"]
        reg_w = u_max_reg - u_min_reg
        reg_h = v_max_reg - v_min_reg

        pad_u = reg_w * padding_ratio
        pad_v = reg_h * padding_ratio
        target_u0 = u_min_reg + pad_u
        target_v0 = v_min_reg + pad_v
        target_w = max(1e-5, reg_w - 2.0 * pad_u)
        target_h = max(1e-5, reg_h - 2.0 * pad_v)

        if reg.get("image") is not None:
            # Preserve exact [0, 1] texture/gradient coordinates inside the tile.
            for island in islands:
                for face in island:
                    for loop in face.loops:
                        uv = loop[uv_layer].uv
                        u_clamped = max(0.0, min(1.0, uv.x))
                        v_clamped = max(0.0, min(1.0, uv.y))
                        uv.x = target_u0 + u_clamped * target_w
                        uv.y = target_v0 + v_clamped * target_h
            continue

        grp_min_u = float("inf")
        grp_min_v = float("inf")
        grp_max_u = float("-inf")
        grp_max_v = float("-inf")

        for island in islands:
            for face in island:
                for loop in face.loops:
                    uv = loop[uv_layer].uv
                    if uv.x < grp_min_u:
                        grp_min_u = uv.x
                    if uv.y < grp_min_v:
                        grp_min_v = uv.y
                    if uv.x > grp_max_u:
                        grp_max_u = uv.x
                    if uv.y > grp_max_v:
                        grp_max_v = uv.y

        src_w = grp_max_u - grp_min_u
        src_h = grp_max_v - grp_min_v

        if src_w < 1e-6 and src_h < 1e-6:
            scale = 0.0
        elif src_w < 1e-6:
            scale = target_h / src_h
        elif src_h < 1e-6:
            scale = target_w / src_w
        else:
            scale = min(target_w / src_w, target_h / src_h)

        scaled_w = src_w * scale
        scaled_h = src_h * scale
        offset_u = target_u0 + (target_w - scaled_w) * 0.5
        offset_v = target_v0 + (target_h - scaled_h) * 0.5

        for island in islands:
            for face in island:
                for loop in face.loops:
                    uv = loop[uv_layer].uv
                    if scale == 0.0:
                        uv.x = target_u0 + target_w * 0.5
                        uv.y = target_v0 + target_h * 0.5
                    else:
                        uv.x = offset_u + (uv.x - grp_min_u) * scale
                        uv.y = offset_v + (uv.y - grp_min_v) * scale


# ---------------------------------------------------------------------------
# Material Assignment & Scene Properties
# ---------------------------------------------------------------------------

def assign_atlas_material(
    obj: bpy.types.Object,
    atlas_mat_name: str,
    textures: dict[str, bpy.types.Image],
) -> None:
    """
    Create or update a single Principled BSDF material connected to the
    generated Albedo (and optional Roughness/Metallic) atlas textures.
    """
    mat = bpy.data.materials.get(atlas_mat_name)
    if mat is None:
        mat = bpy.data.materials.new(name=atlas_mat_name)

    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out_node = nodes.new(type="ShaderNodeOutputMaterial")
    out_node.location = (350, 0)

    bsdf_node = nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf_node.location = (50, 0)
    links.new(bsdf_node.outputs["BSDF"], out_node.inputs["Surface"])

    albedo_node = nodes.new(type="ShaderNodeTexImage")
    albedo_node.location = (-300, 150)
    albedo_node.image = textures["albedo"]
    albedo_node.extension = 'CLIP'
    links.new(albedo_node.outputs["Color"], bsdf_node.inputs["Base Color"])

    if "roughness" in textures and "Roughness" in bsdf_node.inputs:
        rough_node = nodes.new(type="ShaderNodeTexImage")
        rough_node.location = (-300, -120)
        rough_node.image = textures["roughness"]
        rough_node.extension = 'CLIP'
        links.new(rough_node.outputs["Color"], bsdf_node.inputs["Roughness"])
    elif "Roughness" in bsdf_node.inputs:
        bsdf_node.inputs["Roughness"].default_value = 0.7

    if "metallic" in textures and "Metallic" in bsdf_node.inputs:
        metal_node = nodes.new(type="ShaderNodeTexImage")
        metal_node.location = (-300, -390)
        metal_node.image = textures["metallic"]
        metal_node.extension = 'CLIP'
        links.new(metal_node.outputs["Color"], bsdf_node.inputs["Metallic"])

    obj.data.materials.clear()
    obj.data.materials.append(mat)
    for poly in obj.data.polygons:
        poly.material_index = 0


class RobloxAtlasSettings(PropertyGroup):
    """Scene-level configuration properties for the Roblox Material Atlas Generator."""

    atlas_resolution: EnumProperty(
        name="Resolution",
        description="Square pixel dimensions of the generated atlas texture",
        items=[
            ("256", "256 x 256", "Low resolution palette atlas"),
            ("512", "512 x 512", "Standard Roblox prop atlas"),
            ("1024", "1024 x 1024", "High detail Roblox asset atlas"),
            ("2048", "2048 x 2048", "Ultra resolution atlas"),
        ],
        default="1024",
    )

    write_material_names: BoolProperty(
        name="Write Material Names",
        description="Render each material's name centered inside its colored atlas region",
        default=False,
    )

    generate_pbr_maps: BoolProperty(
        name="Generate PBR Maps (SurfaceAppearance)",
        description="Also generate Roughness and Metallic atlas textures for Roblox SurfaceAppearance",
        default=False,
    )

    combine_selected_meshes: BoolProperty(
        name="Combine Selected Meshes in 1 Atlas",
        description="Pack materials from all selected mesh objects into a single shared atlas",
        default=True,
    )

    uv_padding: FloatProperty(
        name="Region Padding",
        description="Inset padding ratio inside each region to prevent mipmap color bleeding",
        default=0.04,
        min=0.0,
        max=0.25,
        subtype='FACTOR',
    )

    save_external_copy: BoolProperty(
        name="Save PNG(s) Alongside .blend",
        description="Write the atlas PNG file(s) to disk next to the saved .blend file",
        default=True,
    )

    preserve_original_materials: BoolProperty(
        name="Keep Original Materials",
        description="Preserve original materials with Fake User and a disabled suffix so you can edit and repack them later",
        default=True,
    )

    disabled_suffix: StringProperty(
        name="Disabled Suffix",
        description="Suffix added to preserved original materials after packing",
        default="_disabled",
    )

    auto_fix_transforms: BoolProperty(
        name="Apply Scale & Fix Normals on Export",
        description="Automatically apply object scale and recalculate inverted normals before FBX export",
        default=True,
    )

    export_path: StringProperty(
        name="FBX Export Path",
        description="Destination file path for Roblox FBX export",
        default="//roblox_mesh.fbx",
        subtype='FILE_PATH',
    )

    apply_ao: BoolProperty(
        name="Apply Ambient Occlusion",
        description="Bake Ambient Occlusion and multiply it into the final atlas image to accentuate low-poly edges",
        default=False,
    )

    ao_strength: FloatProperty(
        name="AO Strength",
        description="How strongly Ambient Occlusion darkens crevices and edges",
        default=0.8,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
    )

    ao_distance: FloatProperty(
        name="AO Distance",
        description="Maximum ray distance for Ambient Occlusion (smaller = tighter edge crevices)",
        default=0.5,
        min=0.01,
        max=10.0,
    )

    ao_samples: IntProperty(
        name="AO Samples",
        description="Cycles samples for Ambient Occlusion baking",
        default=16,
        min=4,
        max=256,
    )

    smart_uv_solid: BoolProperty(
        name="Smart UV Unwrap Solid Materials",
        description="Run Blender's default Smart UV Project on solid-color faces before packing (gradient/image UVs are kept intact)",
        default=True,
    )

    align_uv_islands: BoolProperty(
        name="Axis-Align UV Islands (H/V)",
        description="Rotate each solid-color UV island so its longest edge is horizontal or vertical, reducing diagonal pixel stair-stepping",
        default=False,
    )

    apply_angle_shade: BoolProperty(
        name="Angle / Slope Shading",
        description="Differentiate faces elevated at angles between 0 and 90 degrees via Manual Albedo shading or a Normal Map",
        default=False,
    )

    angle_shade_mode: EnumProperty(
        name="Mode",
        description="Choose how shadows are drawn into the single Albedo atlas",
        items=[
            ("MANUAL", "Manual (Slope)", "Shade faces angled between 0 and 90 degrees directly in Albedo"),
            ("NORMAL", "Normal (Directional)", "Use mesh normals against a directional light to draw shadows into Albedo"),
        ],
        default="MANUAL",
    )

    angle_shade_strength: FloatProperty(
        name="Slope Contrast",
        description="How much faces angled away from 0 and 90 degrees (peaking at 45 degrees) are shaded differently",
        default=0.25,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
    )

    direction_shade_strength: FloatProperty(
        name="Top / Side Contrast",
        description="Subtle shadow difference between top-facing surfaces, vertical walls, and undersides",
        default=0.15,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
    )

    auto_smooth_angle: FloatProperty(
        name="Smooth Angle",
        description="Angle threshold for Clean & Auto-Smooth normals",
        default=math.radians(35.0),
        min=0.0,
        max=math.radians(180.0),
        subtype='ANGLE',
    )

    apply_scifi: BoolProperty(
        name="Sci-Fi Surface (GAR)",
        description="Add seamless 3D painted-metal mottling, fine grain, and subtle white/grayish micro-specks for clean sci-fi builds",
        default=False,
    )

    scifi_strength: FloatProperty(
        name="Surface Detail",
        description="Intensity of the subtle painted-metal mottling and grain",
        default=0.6,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
    )

    scifi_specks: FloatProperty(
        name="Micro-Specks",
        description="Amount of small spread white/grayish specks across the surface",
        default=0.45,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
    )

    scifi_scale: FloatProperty(
        name="Pattern Scale",
        description="Scale of the 3D sci-fi surface mottling and specks",
        default=1.0,
        min=0.1,
        max=5.0,
    )

    scifi_metalness: FloatProperty(
        name="Min Metalness",
        description="Minimum metalness applied to the Metallic PBR map when PBR Maps are enabled",
        default=0.35,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
    )


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

class ROBLOX_OT_generate_material_atlas(Operator):
    """Scan materials, snapshot backup for Undo/Restore, generate atlas, and remap UVs"""

    bl_idname = "roblox_atlas.generate"
    bl_label = "Generate Material Atlas"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return any(
            obj.type == 'MESH' and len(obj.data.polygons) > 0
            for obj in context.selected_objects
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.roblox_atlas_settings

        if context.active_object and context.active_object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        if settings.combine_selected_meshes:
            target_objs = [
                o for o in context.selected_objects
                if o.type == 'MESH' and len(o.data.polygons) > 0
            ]
        else:
            obj = context.active_object
            target_objs = [obj] if (obj and obj.type == 'MESH' and len(obj.data.polygons) > 0) else []

        if not target_objs:
            self.report({'WARNING'}, "Select at least one mesh object with faces.")
            return {'CANCELLED'}

        # Restore existing backup only if the object still carries a generated atlas material
        for obj in target_objs:
            if BACKUP_PROP_KEY in obj.data:
                has_atlas_mat = any(
                    slot.material and "_RobloxAtlas_Mat" in slot.material.name
                    for slot in obj.material_slots
                )
                if has_atlas_mat:
                    restore_mesh_backup(obj)
                else:
                    del obj.data[BACKUP_PROP_KEY]

        for obj in target_objs:
            save_mesh_backup(obj)

        unique_materials: dict[str, dict] = {}
        for obj in target_objs:
            used_indices = sorted({p.material_index for p in obj.data.polygons})
            for slot_idx in used_indices:
                slot = obj.material_slots[slot_idx] if slot_idx < len(obj.material_slots) else None
                mat = slot.material if slot else None
                mat_key = mat.name if mat else f"__EmptySlot_{slot_idx}"
                display_name = mat.name if mat else f"Slot_{slot_idx}"
                if mat_key not in unique_materials:
                    pbr = get_material_pbr_values(mat)
                    unique_materials[mat_key] = {
                        "key": mat_key,
                        "name": display_name,
                        **pbr,
                    }

        mat_list = list(unique_materials.values())
        num_materials = len(mat_list)
        if num_materials == 0:
            self.report({'WARNING'}, "No materials found on selected mesh(es).")
            return {'CANCELLED'}

        grid_dim = max(1, math.ceil(math.sqrt(num_materials)))
        resolution = int(settings.atlas_resolution)
        tile_px = resolution // grid_dim

        regions = []
        region_lookup = {}
        for idx_pos, mat_info in enumerate(mat_list):
            col = idx_pos % grid_dim
            row_from_top = idx_pos // grid_dim
            row_from_bottom = (grid_dim - 1) - row_from_top

            px_x0 = col * tile_px
            px_y0 = row_from_bottom * tile_px
            px_x1 = resolution if col == grid_dim - 1 else (col + 1) * tile_px
            px_y1 = resolution if row_from_bottom == grid_dim - 1 else (row_from_bottom + 1) * tile_px

            reg = {
                "key": mat_info["key"],
                "name": mat_info["name"],
                "color": mat_info["color"],
                "roughness": mat_info["roughness"],
                "metallic": mat_info["metallic"],
                "image": mat_info["image"],
                "roughness_image": mat_info["roughness_image"],
                "metallic_image": mat_info["metallic_image"],
                "px_rect": (px_x0, px_y0, px_x1, px_y1),
                "uv_rect": (
                    px_x0 / resolution,
                    px_y0 / resolution,
                    px_x1 / resolution,
                    px_y1 / resolution,
                ),
            }
            regions.append(reg)
            region_lookup[mat_info["key"]] = reg

        base_atlas_name = (
            target_objs[0].name if len(target_objs) == 1 else f"{target_objs[0].name}_Batch"
        ) + "_RobloxAtlas"

        textures = generate_atlas_textures(
            base_name=base_atlas_name,
            resolution=resolution,
            regions=regions,
            write_labels=settings.write_material_names,
            generate_pbr=settings.generate_pbr_maps,
            padding_ratio=settings.uv_padding,
        )

        if settings.smart_uv_solid:
            smart_uv_unwrap_solid_faces(context, target_objs, region_lookup)

        atlas_mat_name = f"{base_atlas_name}_Mat"
        original_mats = []
        seen_mats = set()
        for obj in target_objs:
            for slot in obj.material_slots:
                m = slot.material
                if m is not None and m.name != atlas_mat_name and m not in seen_mats:
                    seen_mats.add(m)
                    original_mats.append(m)
        for obj in target_objs:
            mesh = obj.data
            bm = bmesh.new()
            bm.from_mesh(mesh)
            bm.faces.ensure_lookup_table()

            uv_layer = bm.loops.layers.uv.active
            if uv_layer is None:
                uv_layer = bm.loops.layers.uv.new("UVMap")

            def face_to_mat_key(face: bmesh.types.BMFace) -> str:
                s_idx = face.material_index
                slot = obj.material_slots[s_idx] if s_idx < len(obj.material_slots) else None
                mat = slot.material if slot else None
                return mat.name if mat else f"__EmptySlot_{s_idx}"

            used_keys = list({face_to_mat_key(f) for f in bm.faces})
            islands_by_key = collect_uv_islands_by_material(bm, uv_layer, used_keys, face_to_mat_key)
            if settings.align_uv_islands:
                axis_align_uv_islands(uv_layer, islands_by_key, region_lookup)
            remap_uvs_to_regions(
                uv_layer=uv_layer,
                islands_by_key=islands_by_key,
                region_lookup=region_lookup,
                padding_ratio=settings.uv_padding,
            )

            bm.to_mesh(mesh)
            bm.free()
            mesh.update()

        if settings.apply_scifi:
            bake_scifi_surface_detail(
                context=context,
                target_objs=target_objs,
                textures=textures,
                resolution=resolution,
                strength=settings.scifi_strength,
                speck_amount=settings.scifi_specks,
                scale=settings.scifi_scale,
                metalness_floor=settings.scifi_metalness,
            )

        if settings.apply_ao:
            bake_ambient_occlusion_into_albedo(
                context=context,
                target_objs=target_objs,
                albedo_img=textures["albedo"],
                resolution=resolution,
                ao_strength=settings.ao_strength,
                ao_distance=settings.ao_distance,
                ao_samples=settings.ao_samples,
            )

        if settings.apply_angle_shade:
            if settings.angle_shade_mode == "NORMAL":
                bake_normal_shadow_into_albedo(
                    target_objs=target_objs,
                    albedo_img=textures["albedo"],
                    resolution=resolution,
                    shadow_strength=settings.angle_shade_strength,
                    dir_strength=settings.direction_shade_strength,
                )
            else:
                bake_angle_shading_into_albedo(
                    target_objs=target_objs,
                    albedo_img=textures["albedo"],
                    resolution=resolution,
                    slope_strength=settings.angle_shade_strength,
                    dir_strength=settings.direction_shade_strength,
                )

        for img in textures.values():
            img.pack()

        for obj in target_objs:
            assign_atlas_material(obj, atlas_mat_name, textures)

        if settings.preserve_original_materials:
            suffix = settings.disabled_suffix.strip() or "_disabled"
            for mat in original_mats:
                mat.use_fake_user = True
                if not mat.name.endswith(suffix):
                    mat.name = f"{mat.name}{suffix}"

        if settings.save_external_copy and bpy.data.filepath:
            blend_dir = os.path.dirname(bpy.data.filepath)
            for img in textures.values():
                png_path = os.path.join(blend_dir, f"{img.name}.png")
                img.filepath_raw = png_path
                img.file_format = 'PNG'
                img.save()

        self.report(
            {'INFO'},
            f"Generated {resolution}x{resolution} atlas for {num_materials} material(s) across {len(target_objs)} mesh(es).",
        )
        return {'FINISHED'}


class ROBLOX_OT_restore_original(Operator):
    """Restore original material slots, face assignments, and UVs from backup"""

    bl_idname = "roblox_atlas.restore"
    bl_label = "Undo Atlas / Restore Originals"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return any(
            obj.type == 'MESH' and BACKUP_PROP_KEY in obj.data
            for obj in context.selected_objects
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        if context.active_object and context.active_object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        restored_count = 0
        for obj in context.selected_objects:
            if obj.type == 'MESH' and BACKUP_PROP_KEY in obj.data:
                ok, msg = restore_mesh_backup(obj)
                if ok:
                    restored_count += 1
                else:
                    self.report({'WARNING'}, msg)

        if restored_count > 0:
            self.report({'INFO'}, f"Restored original materials and UVs on {restored_count} mesh(es).")
            return {'FINISHED'}
        return {'CANCELLED'}


class ROBLOX_OT_export_fbx(Operator):
    """Validate Roblox limits and export selected mesh(es) as FBX"""

    bl_idname = "roblox_atlas.export_fbx"
    bl_label = "Export FBX for Roblox"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return any(obj.type == 'MESH' for obj in context.selected_objects)

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.roblox_atlas_settings
        selected_meshes = [o for o in context.selected_objects if o.type == 'MESH']

        for obj in selected_meshes:
            tri_count = sum(len(p.vertices) - 2 for p in obj.data.polygons)
            if tri_count > 20000:
                self.report(
                    {'WARNING'},
                    f"'{obj.name}' has {tri_count:,} triangles (Roblox limit is 20,000 per MeshPart).",
                )

        if settings.auto_fix_transforms:
            if context.active_object and context.active_object.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            for obj in selected_meshes:
                bm = bmesh.new()
                bm.from_mesh(obj.data)
                bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
                bm.to_mesh(obj.data)
                bm.free()
                obj.data.update()

        filepath = bpy.path.abspath(settings.export_path)
        if not filepath.lower().endswith(".fbx"):
            filepath += ".fbx"

        export_dir = os.path.dirname(filepath)
        if export_dir and not os.path.exists(export_dir):
            os.makedirs(export_dir, exist_ok=True)

        bpy.ops.export_scene.fbx(
            filepath=filepath,
            use_selection=True,
            object_types={'MESH'},
            global_scale=0.01,
            apply_unit_scale=True,
            apply_scale_options='FBX_SCALE_ALL',
            axis_forward='-Z',
            axis_up='Y',
            mesh_smooth_type='FACE',
            use_mesh_modifiers=True,
            add_leaf_bones=False,
            path_mode='COPY',
            embed_textures=True,
        )

        self.report({'INFO'}, f"Exported Roblox FBX to: {filepath}")
        return {'FINISHED'}


class ROBLOX_OT_prep_mesh(Operator):
    """Merge doubles, remove loose geometry, recalculate outside normals, and shade auto-smooth"""

    bl_idname = "roblox_atlas.prep_mesh"
    bl_label = "Clean & Auto-Smooth"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return any(obj.type == 'MESH' for obj in context.selected_objects)

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.roblox_atlas_settings
        if context.active_object and context.active_object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        selected_meshes = [o for o in context.selected_objects if o.type == 'MESH']
        angle = settings.auto_smooth_angle
        merged_total = 0

        for obj in selected_meshes:
            mesh = obj.data
            bm = bmesh.new()
            bm.from_mesh(mesh)

            before_verts = len(bm.verts)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001)
            merged_total += max(0, before_verts - len(bm.verts))

            # Remove loose vertices and wire edges
            loose_verts = [v for v in bm.verts if not v.link_faces]
            if loose_verts:
                bmesh.ops.delete(bm, geom=loose_verts, context='VERTS')

            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

            for poly in bm.faces:
                poly.smooth = True
            for edge in bm.edges:
                if len(edge.link_faces) == 2:
                    f0, f1 = edge.link_faces
                    edge.smooth = f0.normal.angle(f1.normal, 0.0) <= angle
                else:
                    edge.smooth = False

            bm.to_mesh(mesh)
            bm.free()
            mesh.update()

        self.report(
            {'INFO'},
            f"Cleaned {len(selected_meshes)} mesh(es), merged {merged_total} duplicate vertex/vertices.",
        )
        return {'FINISHED'}


class ROBLOX_OT_origin_bottom(Operator):
    """Set each selected mesh's origin to its world-space bounding-box bottom center"""

    bl_idname = "roblox_atlas.origin_bottom"
    bl_label = "Origin to Bottom Center"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return any(obj.type == 'MESH' for obj in context.selected_objects)

    def execute(self, context: bpy.types.Context) -> set[str]:
        if context.active_object and context.active_object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        selected_meshes = [o for o in context.selected_objects if o.type == 'MESH']
        prev_cursor = context.scene.cursor.location.copy()
        prev_selected = list(context.selected_objects)
        prev_active = context.view_layer.objects.active

        try:
            for obj in selected_meshes:
                if not obj.data.vertices:
                    continue
                world_pts = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
                min_x = min(p.x for p in world_pts)
                max_x = max(p.x for p in world_pts)
                min_y = min(p.y for p in world_pts)
                max_y = max(p.y for p in world_pts)
                min_z = min(p.z for p in world_pts)

                context.scene.cursor.location = Vector((
                    (min_x + max_x) * 0.5,
                    (min_y + max_y) * 0.5,
                    min_z,
                ))
                bpy.ops.object.select_all(action='DESELECT')
                obj.select_set(True)
                context.view_layer.objects.active = obj
                bpy.ops.object.origin_set(type='ORIGIN_CURSOR')
        finally:
            context.scene.cursor.location = prev_cursor
            bpy.ops.object.select_all(action='DESELECT')
            for obj in prev_selected:
                if obj.name in bpy.data.objects:
                    obj.select_set(True)
            if prev_active and prev_active.name in bpy.data.objects:
                context.view_layer.objects.active = prev_active

        self.report({'INFO'}, f"Set bottom-center origin on {len(selected_meshes)} mesh(es).")
        return {'FINISHED'}


class ROBLOX_OT_split_loose(Operator):
    """Separate disconnected mesh parts into individual objects with centered origins"""

    bl_idname = "roblox_atlas.split_loose"
    bl_label = "Split Loose Parts"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return any(obj.type == 'MESH' and len(obj.data.polygons) > 0 for obj in context.selected_objects)

    def execute(self, context: bpy.types.Context) -> set[str]:
        if context.active_object and context.active_object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        bpy.ops.mesh.separate(type='LOOSE')
        bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
        parts = [o for o in context.selected_objects if o.type == 'MESH']
        self.report({'INFO'}, f"Separated into {len(parts)} loose MeshPart object(s).")
        return {'FINISHED'}


class ROBLOX_OT_decimate_20k(Operator):
    """Decimate selected meshes over 20,000 triangles down to ~19,500 tris for Roblox"""

    bl_idname = "roblox_atlas.decimate_20k"
    bl_label = "Fit Under 20k Tris"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return any(
            obj.type == 'MESH' and sum(len(p.vertices) - 2 for p in obj.data.polygons) > 20000
            for obj in context.selected_objects
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        if context.active_object and context.active_object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        target_tris = 19500
        decimated = 0
        prev_selected = list(context.selected_objects)
        prev_active = context.view_layer.objects.active

        try:
            for obj in prev_selected:
                if obj.type != 'MESH':
                    continue
                tri_count = sum(len(p.vertices) - 2 for p in obj.data.polygons)
                if tri_count <= 20000:
                    continue

                ratio = max(0.01, min(1.0, target_tris / tri_count))
                mod = obj.modifiers.new(name="__RobloxDecimate20k", type='DECIMATE')
                mod.decimate_type = 'COLLAPSE'
                mod.ratio = ratio

                bpy.ops.object.select_all(action='DESELECT')
                obj.select_set(True)
                context.view_layer.objects.active = obj
                bpy.ops.object.modifier_apply(modifier=mod.name)
                decimated += 1
        finally:
            bpy.ops.object.select_all(action='DESELECT')
            for obj in prev_selected:
                if obj.name in bpy.data.objects:
                    obj.select_set(True)
            if prev_active and prev_active.name in bpy.data.objects:
                context.view_layer.objects.active = prev_active

        self.report({'INFO'}, f"Decimated {decimated} mesh(es) to fit under 20,000 triangles.")
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# UI Panel
# ---------------------------------------------------------------------------

class ROBLOX_PT_material_atlas_panel(Panel):
    """N-Sidebar panel under the 'Atlas' category"""

    bl_label = "Roblox Material Atlas"
    bl_idname = "ROBLOX_PT_material_atlas_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Atlas"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        settings = context.scene.roblox_atlas_settings
        selected_meshes = [o for o in context.selected_objects if o.type == 'MESH']

        box = layout.box()
        if selected_meshes:
            total_tris = sum(
                sum(len(p.vertices) - 2 for p in o.data.polygons)
                for o in selected_meshes
            )
            unique_mats = set()
            has_backup = False
            for o in selected_meshes:
                if BACKUP_PROP_KEY in o.data:
                    has_backup = True
                for p in o.data.polygons:
                    s_idx = p.material_index
                    slot = o.material_slots[s_idx] if s_idx < len(o.material_slots) else None
                    unique_mats.add(slot.material.name if (slot and slot.material) else f"Slot_{s_idx}")

            box.label(text=f"Selected Meshes: {len(selected_meshes)}", icon='MESH_DATA')
            box.label(text=f"Materials Detected: {len(unique_mats)}", icon='MATERIAL')

            tri_icon = 'ERROR' if total_tris > 20000 else 'CHECKMARK'
            box.label(text=f"Triangles: {total_tris:,} / 20,000", icon=tri_icon)

            if has_backup:
                box.label(text="Backup Saved (Safe to Regenerate)", icon='FILE_BACKUP')
        else:
            box.label(text="Select one or more Mesh objects", icon='INFO')

        col = layout.column(align=True)
        col.prop(settings, "atlas_resolution")
        col.prop(settings, "uv_padding")
        col.prop(settings, "write_material_names")
        col.prop(settings, "generate_pbr_maps")
        col.prop(settings, "combine_selected_meshes")
        col.prop(settings, "save_external_copy")
        col.prop(settings, "preserve_original_materials")
        if settings.preserve_original_materials:
            col.prop(settings, "disabled_suffix")
        col.prop(settings, "smart_uv_solid")
        col.prop(settings, "align_uv_islands")

        angle_box = layout.box()
        angle_box.prop(settings, "apply_angle_shade")
        if settings.apply_angle_shade:
            angle_col = angle_box.column(align=True)
            angle_col.prop(settings, "angle_shade_mode")
            angle_col.prop(settings, "angle_shade_strength")
            angle_col.prop(settings, "direction_shade_strength")

        ao_box = layout.box()
        ao_box.prop(settings, "apply_ao")
        if settings.apply_ao:
            ao_col = ao_box.column(align=True)
            ao_col.prop(settings, "ao_strength")
            ao_col.prop(settings, "ao_distance")
            ao_col.prop(settings, "ao_samples")

        scifi_box = layout.box()
        scifi_box.prop(settings, "apply_scifi")
        if settings.apply_scifi:
            scifi_col = scifi_box.column(align=True)
            scifi_col.prop(settings, "scifi_strength")
            scifi_col.prop(settings, "scifi_specks")
            scifi_col.prop(settings, "scifi_scale")
            if settings.generate_pbr_maps:
                scifi_col.prop(settings, "scifi_metalness")

        layout.separator()

        row = layout.row(align=True)
        row.scale_y = 1.4
        row.operator("roblox_atlas.generate", icon='TEXTURE')

        restore_row = layout.row(align=True)
        restore_row.scale_y = 1.2
        restore_row.operator("roblox_atlas.restore", icon='LOOP_BACK')

        layout.separator()

        export_box = layout.box()
        export_box.label(text="Roblox FBX Export", icon='EXPORT')
        export_box.prop(settings, "auto_fix_transforms")
        export_box.prop(settings, "export_path", text="")
        export_row = export_box.row(align=True)
        export_row.scale_y = 1.3
        export_row.operator("roblox_atlas.export_fbx", icon='FILE_3D')


class ROBLOX_PT_hardsurface_tools_panel(Panel):
    """Collapsible subpanel for Roblox & Hard-Surface mesh preparation tools"""

    bl_label = "Roblox & Hard-Surface Tools"
    bl_idname = "ROBLOX_PT_hardsurface_tools_panel"
    bl_parent_id = "ROBLOX_PT_material_atlas_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Atlas"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        settings = context.scene.roblox_atlas_settings

        col = layout.column(align=True)
        col.prop(settings, "auto_smooth_angle")
        col.operator("roblox_atlas.prep_mesh", icon='MOD_SMOOTH')

        layout.separator()

        col2 = layout.column(align=True)
        col2.operator("roblox_atlas.origin_bottom", icon='OBJECT_ORIGIN')
        col2.operator("roblox_atlas.split_loose", icon='MOD_EXPLODE')
        col2.operator("roblox_atlas.decimate_20k", icon='MOD_DECIM')


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

CLASSES = (
    RobloxAtlasSettings,
    ROBLOX_OT_generate_material_atlas,
    ROBLOX_OT_restore_original,
    ROBLOX_OT_export_fbx,
    ROBLOX_OT_prep_mesh,
    ROBLOX_OT_origin_bottom,
    ROBLOX_OT_split_loose,
    ROBLOX_OT_decimate_20k,
    ROBLOX_PT_material_atlas_panel,
    ROBLOX_PT_hardsurface_tools_panel,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.roblox_atlas_settings = bpy.props.PointerProperty(
        type=RobloxAtlasSettings
    )


def unregister() -> None:
    del bpy.types.Scene.roblox_atlas_settings
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)