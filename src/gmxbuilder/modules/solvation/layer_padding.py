"""Explicit per-face padding for wet bilayer systems (lower, upper in nm)."""

from math import isfinite

from gmxbuilder.core.exceptions import ModuleConfigError

LAYER_KEYS = ("padding_lower_nm", "padding_upper_nm")


def layer_padding(config, *, maximum):
    if not any(k in config for k in LAYER_KEYS):
        return None
    if any(k in config for k in ("box_size", "box_padding", "padding_nm")):
        raise ModuleConfigError("Choose either equal padding or separate water layers.")
    layers = tuple(config.get(k) for k in LAYER_KEYS)
    if any(type(v) not in (int, float) or not 1 <= v <= maximum or not isfinite(v) for v in layers):
        raise ModuleConfigError(
            f"Specify both lower and upper water layers in the range 1–{maximum} nm."
        )
    return layers
