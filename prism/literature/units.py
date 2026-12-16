"""Convert extracted property values to one standard unit per property.

Papers report the same quantity in different units (K vs °C, kg/m³ vs g/cm³), so values
are converted before they are compared or combined. Unknown units are kept as written.
"""

from __future__ import annotations

import re

# Standard unit for each property (matches the output format, e.g. "C" for temperatures).
CANONICAL_UNITS: dict[str, str] = {
    "molecular_mass": "g/mol",
    "boiling_point": "C",
    "melting_point": "C",
    "flash_point": "C",
    "critical_temperature": "C",
    "critical_pressure": "MPa",
    "density": "g/cm3",
    "vapor_pressure": "kPa",
    "enthalpy_of_vaporization": "kJ/mol",
    "heat_capacity": "J/(mol*K)",
    "dipole_moment": "D",
    "dielectric_constant": "",
    "refractive_index": "",
    "logp": "",
    "viscosity": "mPa*s",
    "surface_tension": "mN/m",
    "diffusion_coefficient": "cm2/s",
    "water_solubility": "g/L",
}

# Everything except temperatures in °C and logP must be positive.
POSITIVE_PROPERTIES = {
    "molecular_mass", "critical_pressure", "density", "vapor_pressure", "enthalpy_of_vaporization",
    "heat_capacity", "dielectric_constant", "refractive_index", "viscosity", "surface_tension",
    "diffusion_coefficient", "water_solubility",
}

# For each standard unit: accepted spellings (after _clean) -> function converting to it.
_CONVERSIONS: dict[str, dict[str, callable]] = {
    "C": {"c": lambda v: v, "degc": lambda v: v, "k": lambda v: v - 273.15,
          "f": lambda v: (v - 32) * 5 / 9, "degf": lambda v: (v - 32) * 5 / 9},
    "g/mol": {"g/mol": lambda v: v, "gmol-1": lambda v: v, "da": lambda v: v, "amu": lambda v: v,
              "u": lambda v: v, "kg/mol": lambda v: v * 1000, "kda": lambda v: v * 1000},
    "g/cm3": {"g/cm3": lambda v: v, "gcm-3": lambda v: v, "g/ml": lambda v: v, "gml-1": lambda v: v,
              "g/cucm": lambda v: v, "g/cc": lambda v: v,
              "kg/m3": lambda v: v / 1000, "kgm-3": lambda v: v / 1000, "kg/l": lambda v: v,
              "g/l": lambda v: v / 1000},
    "kPa": {"kpa": lambda v: v, "pa": lambda v: v / 1000, "mpa": lambda v: v * 1000,
            "bar": lambda v: v * 100, "mbar": lambda v: v / 10, "atm": lambda v: v * 101.325,
            "mmhg": lambda v: v * 0.133322, "torr": lambda v: v * 0.133322},
    "MPa": {"mpa": lambda v: v, "kpa": lambda v: v / 1000, "pa": lambda v: v / 1e6,
            "bar": lambda v: v / 10, "atm": lambda v: v * 0.101325},
    "kJ/mol": {"kj/mol": lambda v: v, "kjmol-1": lambda v: v, "j/mol": lambda v: v / 1000,
               "jmol-1": lambda v: v / 1000, "kcal/mol": lambda v: v * 4.184, "kcalmol-1": lambda v: v * 4.184},
    "J/(mol*K)": {"j/(mol*k)": lambda v: v, "j/molk": lambda v: v, "j/(molk)": lambda v: v,
                  "jmol-1k-1": lambda v: v, "j/(k*mol)": lambda v: v, "cal/(mol*k)": lambda v: v * 4.184,
                  "cal/molk": lambda v: v * 4.184},
    "D": {"d": lambda v: v, "debye": lambda v: v},
    "mPa*s": {"mpa*s": lambda v: v, "mpas": lambda v: v, "mpa.s": lambda v: v, "cp": lambda v: v,
              "centipoise": lambda v: v, "pa*s": lambda v: v * 1000, "pa.s": lambda v: v * 1000,
              "pas": lambda v: v * 1000},
    "mN/m": {"mn/m": lambda v: v, "mnm-1": lambda v: v, "dyn/cm": lambda v: v, "n/m": lambda v: v * 1000},
    "cm2/s": {"cm2/s": lambda v: v, "cm2s-1": lambda v: v, "m2/s": lambda v: v * 1e4, "m2s-1": lambda v: v * 1e4},
    "g/L": {"g/l": lambda v: v, "gl-1": lambda v: v, "mg/ml": lambda v: v, "mg/l": lambda v: v / 1000,
            "g/100ml": lambda v: v * 10},
    "": {"": lambda v: v},
}


def _clean(unit: str) -> str:
    u = unit.strip().lower()
    u = u.replace("°", "deg").replace("º", "deg").replace("³", "3").replace("²", "2").replace("⁻¹", "-1")
    u = u.replace("·", "*").replace("⋅", "*").replace("−", "-").replace("μ", "u").replace("µ", "u")
    u = re.sub(r"\s+", "", u)
    return {"celsius": "c", "kelvin": "k", "fahrenheit": "f"}.get(u, u)


def to_canonical(prop: str, value: float, unit: str) -> tuple[float, str]:
    """Return (value, unit) in the property's standard unit, or unchanged if the unit is unknown."""
    target = CANONICAL_UNITS.get(prop)
    if target is None:
        return value, unit
    u = _clean(unit)
    table = _CONVERSIONS.get(target, {})
    convert = table.get(u) or table.get(u.replace("*", ""))
    if convert is None:
        return value, unit
    return significant(convert(value)), target


def significant(value: float, digits: int = 6) -> float:
    """Round to significant figures, so tiny values (e.g. 3.4e-6 kPa) aren't rounded to 0."""
    return float(f"{value:.{digits}g}")
