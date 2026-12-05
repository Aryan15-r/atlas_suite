# SPDX-License-Identifier: GPL-3.0-or-later
"""Atlas Suite: combined Roblox Material Atlas Generator and Gradient Atlas."""

from . import gradient, material

_MODULES = (material, gradient)


def register() -> None:
    for module in _MODULES:
        module.register()


def unregister() -> None:
    for module in reversed(_MODULES):
        module.unregister()
