"""Gradient Atlas: color ramps baked to a shared atlas, with UV projection."""

from . import bake, ops, props, ui

_MODULES = (props, ops, ui, bake)


def register():
    for module in _MODULES:
        module.register()


def unregister():
    for module in reversed(_MODULES):
        module.unregister()
