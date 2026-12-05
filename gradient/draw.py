"""Viewport overlay for the dragged gradient line."""

import math

import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

from . import core

SEGMENTS = 32


def preview_colors(ramp, flip, range_start, range_end, offset):
    """Colors along the line, matching the range options that will be applied."""
    t = np.linspace(0.0, 1.0, SEGMENTS + 1)
    t = core.apply_range(t, flip, range_start, range_end, offset)
    if ramp is None:
        return [(1.0, 1.0, 1.0, 1.0)] * len(t)
    colors = np.array([ramp.evaluate(value)[:] for value in t])
    colors[:, :3] = core.linear_to_srgb(colors[:, :3])
    colors[:, 3] = 1.0
    return [tuple(c) for c in colors]


def _lines(points, colors, width):
    shader = gpu.shader.from_builtin("POLYLINE_SMOOTH_COLOR")
    shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    shader.uniform_float("lineWidth", width)
    batch_for_shader(shader, "LINES", {"pos": points, "color": colors}).draw(shader)


def _disc(center, radius, color):
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    shader.uniform_float("color", color)
    rim = [(center[0] + radius * math.cos(a), center[1] + radius * math.sin(a))
           for a in np.linspace(0.0, math.tau, 25)]
    triangles = []
    for first, second in zip(rim, rim[1:]):
        triangles.extend(((center[0], center[1]), first, second))
    batch_for_shader(shader, "TRIS", {"pos": triangles}).draw(shader)


def draw_line(operator, colors):
    line = operator.line_in(bpy.context.region)
    if line is None:
        return
    start, end = line
    scale = bpy.context.preferences.system.ui_scale
    points, point_colors = [], []
    for i in range(SEGMENTS):
        for j in (i, i + 1):
            p = start.lerp(end, j / SEGMENTS)
            points.append((p.x, p.y, 0.0))
            point_colors.append(colors[j])

    black = (0.0, 0.0, 0.0, 1.0)
    gpu.state.blend_set("ALPHA")
    _lines([(start.x, start.y, 0.0), (end.x, end.y, 0.0)], [black] * 2,
           8.0 * scale)
    _lines(points, point_colors, 5.0 * scale)
    for center, color in ((start, colors[0]), (end, colors[-1])):
        _disc(center, 8.0 * scale, black)
        _disc(center, 6.0 * scale, color)
    gpu.state.blend_set("NONE")
