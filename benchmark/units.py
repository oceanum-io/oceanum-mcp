"""Unit conversion for scoring (#46).

Every reported number carries units; a number is compared only after its
units are converted to the expected ones. Units that are missing, unknown or
of another dimension fail the check, so a value 1000x off (km for m, say)
can never pass on the number alone.

Only the units the benchmark's tasks need are here. A Datamesh variable whose
metadata units are not in this table is not used for a task (task generation
skips it and says so), rather than guessed.
"""

from __future__ import annotations

import re

# name -> (dimension, factor to the dimension's base unit, offset)
_UNITS: dict[str, tuple[str, float, float]] = {
    "m": ("length", 1.0, 0.0),
    "cm": ("length", 0.01, 0.0),
    "mm": ("length", 0.001, 0.0),
    "km": ("length", 1000.0, 0.0),
    "ft": ("length", 0.3048, 0.0),
    "m/s": ("speed", 1.0, 0.0),
    "km/h": ("speed", 1 / 3.6, 0.0),
    "kn": ("speed", 1852 / 3600, 0.0),
    "s": ("time", 1.0, 0.0),
    "min": ("time", 60.0, 0.0),
    "h": ("time", 3600.0, 0.0),
    "degree": ("angle", 1.0, 0.0),
    "K": ("temperature", 1.0, 0.0),
    "degC": ("temperature", 1.0, 273.15),
}

_ALIASES = {
    "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "feet": "ft", "foot": "ft",
    "m s-1": "m/s", "m s^-1": "m/s", "ms-1": "m/s", "m.s-1": "m/s", "mps": "m/s",
    "knot": "kn", "knots": "kn", "kt": "kn", "kts": "kn",
    "kph": "km/h", "km h-1": "km/h", "kmh": "km/h",
    "sec": "s", "second": "s", "seconds": "s",
    "minute": "min", "minutes": "min",
    "hr": "h", "hour": "h", "hours": "h",
    "degrees": "degree", "deg": "degree", "°": "degree",
    "degree_true": "degree", "degrees_true": "degree", "degree true": "degree",
    "degrees true": "degree", "degrees_north": None, "degrees_east": None,
    "kelvin": "K", "celsius": "degC", "degree_celsius": "degC", "°c": "degC",
    "deg c": "degC", "c": "degC",
}


def normalise(units: object) -> str | None:
    """The canonical name of a unit string, or None if it is not known."""
    if not isinstance(units, str):
        return None
    text = re.sub(r"\s+", " ", units.strip())
    if text in _UNITS:
        return text
    low = text.lower()
    if low in _ALIASES:
        return _ALIASES[low]
    for name in _UNITS:
        if name.lower() == low:
            return name
    return None


def dimension(units: object) -> str | None:
    name = normalise(units)
    return _UNITS[name][0] if name else None


def convert(value: float, from_units: object, to_units: object) -> float:
    """`value` in `from_units` expressed in `to_units`.

    Raises ValueError for unknown units or a dimension mismatch.
    """
    src, dst = normalise(from_units), normalise(to_units)
    if src is None:
        raise ValueError(f"unknown units {from_units!r}")
    if dst is None:
        raise ValueError(f"unknown units {to_units!r}")
    sdim, sfac, soff = _UNITS[src]
    ddim, dfac, doff = _UNITS[dst]
    if sdim != ddim:
        raise ValueError(f"{from_units!r} is {sdim}, expected {ddim} ({to_units!r})")
    return (value * sfac + soff - doff) / dfac
