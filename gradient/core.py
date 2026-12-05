"""Atlas layout and projection math. Uses only numpy, no Blender data."""

import numpy as np


def linear_to_srgb(values):
    values = np.clip(values, 0.0, 1.0)
    return np.where(
        values <= 0.0031308,
        values * 12.92,
        1.055 * np.power(values, 1.0 / 2.4) - 0.055,
    )


# The color attribute that Vertex Colors output writes to. It has its own name so
# a "Color" attribute the user painted is never overwritten.
COLOR_ATTRIBUTE = "GradientColor"


def sample_ramp(lut, t, stepped=False):
    """Colors (N, 4) at gradient positions ``t`` (N,), from a ramp lookup table.

    ``lut`` is the ramp evaluated at evenly spaced positions from 0 to 1. A
    ramp with Constant interpolation is read without blending, so its steps stay
    sharp.
    """
    lut = np.asarray(lut, dtype=np.float64)
    position = np.clip(t, 0.0, 1.0) * (len(lut) - 1)
    if stepped:
        return lut[np.rint(position).astype(np.int64)]
    grid = np.arange(len(lut))
    return np.stack([np.interp(position, grid, lut[:, c]) for c in range(4)],
                    axis=1)


# --- Atlas layout ------------------------------------------------------------
#
# Strips stand side by side. U picks the strip, V runs along the gradient with
# t = 0 at the bottom. UVs sit on pixel centres, so both ends of a gradient are
# exact and nothing bleeds in from the far edge if an engine wraps the texture.

def strip_u(slot, slot_count):
    return (slot + 0.5) / slot_count


def t_to_v(t, height):
    return (0.5 + t * (height - 1)) / height


def v_to_t(v, height):
    return (v * height - 0.5) / (height - 1)


def remap_uvs(uvs, old_slots, old_height, new_slots, new_height):
    """Move (N, 2) atlas UVs from one atlas layout to another."""
    out = np.array(uvs, dtype=np.float64)
    u = out[:, 0] * old_slots
    slot = np.floor(u)
    out[:, 0] = (slot + (u - slot)) / new_slots
    out[:, 1] = t_to_v(v_to_t(out[:, 1], old_height), new_height)
    return out


# --- Projection --------------------------------------------------------------

def flat_tolerance(coords):
    """Extent below which a group counts as flat along the gradient direction."""
    if len(coords) == 0:
        return 1e-9
    diagonal = float(np.linalg.norm(coords.max(axis=0) - coords.min(axis=0)))
    return max(1e-9, diagonal * 1e-5)


def normalize(values, low, high, tolerance):
    """Map values so that low -> 0 and high -> 1. A flat range maps to 0.5."""
    if high - low <= tolerance:
        return np.full(len(values), 0.5)
    return (values - low) / (high - low)


def apply_range(t, flip, range_start, range_end, offset):
    """Clamp, flip, squeeze into the used part of the gradient, then offset."""
    t = np.clip(t, 0.0, 1.0)
    if flip:
        t = 1.0 - t
    t = range_start + t * (range_end - range_start)
    return np.clip(t + offset, 0.0, 1.0)


def connected_groups(faces, vertex_count):
    """Label vertices by connected piece.

    ``faces`` is an iterable of vertex index sequences. Faces sharing a vertex
    belong to the same piece. Returns one label per vertex.
    """
    parent = list(range(vertex_count))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for face in faces:
        root = find(face[0])
        for vertex in face[1:]:
            other = find(vertex)
            if other != root:
                parent[other] = root

    return np.array([find(i) for i in range(vertex_count)], dtype=np.int64)
