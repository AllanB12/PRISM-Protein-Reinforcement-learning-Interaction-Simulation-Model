import pytest

from prism.literature.units import to_canonical


@pytest.mark.parametrize("prop, value, unit, expected", [
    ("boiling_point", 351.52, "K", (78.37, "C")),
    ("boiling_point", 78.37, "°C", (78.37, "C")),
    ("melting_point", 32, "°F", (0.0, "C")),
    ("density", 789, "kg/m3", (0.789, "g/cm3")),
    ("density", 789, "kg m−3", (0.789, "g/cm3")),
    ("density", 0.789, "g/mL", (0.789, "g/cm3")),
    ("molecular_mass", 46.07, "Da", (46.07, "g/mol")),
    ("vapor_pressure", 1, "atm", (101.325, "kPa")),
    ("enthalpy_of_vaporization", 10, "kcal/mol", (41.84, "kJ/mol")),
    ("viscosity", 1.2, "cP", (1.2, "mPa*s")),
    ("dielectric_constant", 24.5, "", (24.5, "")),
])
def test_conversions(prop, value, unit, expected):
    got_value, got_unit = to_canonical(prop, value, unit)
    assert got_unit == expected[1]
    assert got_value == pytest.approx(expected[0], abs=1e-6)


def test_unknown_unit_is_kept_as_written():
    assert to_canonical("density", 5, "furlongs") == (5, "furlongs")
