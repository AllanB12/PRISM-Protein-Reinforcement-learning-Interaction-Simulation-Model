import pytest

from prism.literature import pubchem
from prism.literature import report as report_module
from prism.literature.pubchem import PubChemRecord, PubChemValue, choose, parse_value
from prism.literature.schema import PaperExtraction, PropertyClaim
from prism.literature.search import SearchResult

# Real strings from PubChem's ethanol record (CID 702).
@pytest.mark.parametrize("prop, text, expected", [
    ("boiling_point", "173.3 °F at 760 mmHg (NTP, 1992)", (78.5, "C", None)),
    ("melting_point", "-114.1 °C", (-114.1, "C", None)),
    ("flash_point", "55 °F (NTP, 1992)", (12.7778, "C", None)),
    ("density", "0.7893 g/cu cm at 20 °C", (0.7893, "g/cm3", 20.0)),
    ("density", "0.79 at 68 °F (USCG, 1999) - Less dense than water; will float", (0.79, "g/cm3", 20.0)),
    ("density", "Relative density (water = 1): 0.79", (0.79, "g/cm3", None)),  # not the "1" in the note
    ("vapor_pressure", "59.3 [mmHg]", (7.906, "kPa", None)),
    ("viscosity", "1.074 mPa.s at 25 °C", (1.074, "mPa*s", 25.0)),
    ("refractive_index", "Index of refraction: 1.3611 at 20 °C/D", (1.3611, "", 20.0)),
    ("logp", "log Kow = -0.31", (-0.31, "", None)),
    ("water_solubility", "1000000 mg/L (at 25 °C)", (1000.0, "g/L", 25.0)),
    ("critical_temperature", "Critical temperature: 243.1 °C; critical pressure: 6383.48 kPa", (243.1, "C", None)),
    ("critical_pressure", "Critical temperature: 243.1 °C; critical pressure: 6383.48 kPa", (6.38348, "MPa", None)),
    ("boiling_point", "78-79 °C", (78.5, "C", None)),
])
def test_parse_real_pubchem_strings(prop, text, expected):
    v = parse_value(prop, text)
    assert v is not None
    assert v.value == pytest.approx(expected[0], abs=1e-3)
    assert (v.unit, v.temperature_c) == expected[1:] or v.temperature_c == pytest.approx(expected[2])


@pytest.mark.parametrize("prop, text", [
    ("water_solubility", "greater than or equal to 100 mg/mL at 73 °F (NTP, 1992)"),  # a bound, not a value
    ("water_solubility", "Miscible with water"),
    ("boiling_point", "78"),  # no unit: ambiguous
    ("density", "0.79 furlongs"),  # unknown unit: don't guess
])
def test_unusable_strings_are_skipped(prop, text):
    assert parse_value(prop, text) is None


def value(v, t=None, unit="g/cm3"):
    return PubChemValue(v, unit, t, f"{v}", "TEST")


def test_choose_prefers_room_temperature_for_temperature_dependent_properties():
    chosen, agreeing, others = choose("density", [value(0.82, 0), value(0.7893, 20), value(0.789, 25), value(0.75, 60)])
    assert chosen.value in (0.7893, 0.789)
    assert len(agreeing) == 2 and {o.value for o in others} == {0.82, 0.75}


def test_choose_uses_median_for_fixed_points():
    chosen, agreeing, _ = choose("boiling_point", [value(78.2, unit="C"), value(78.5, unit="C"), value(90, unit="C")])
    assert chosen.value == 78.5 and len(agreeing) == 2


ETHANOL = PubChemRecord(
    cid=702, smiles="CCO", molecular_mass=46.07, xlogp=-0.1,
    values={"density": [value(0.7893, 20), value(0.789, 25)], "boiling_point": [value(78.2, unit="C")]},
)


def test_pubchem_properties_build_details_with_sources():
    props = report_module.pubchem_properties(ETHANOL)
    assert props["density"].confidence == "high" and props["density"].sources[0].source == "pubchem"
    assert props["boiling_point"].confidence == "medium"  # single entry
    assert props["molecular_mass"].value == 46.07
    assert props["logp"].value == -0.1 and props["logp"].confidence == "medium"  # computed fallback


class FakeLLM:
    def __init__(self, extraction):
        self.extraction, self.prompts = extraction, []

    def with_structured_output(self, schema, method=None):
        return self

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.extraction


def test_literature_only_fills_properties_pubchem_lacks(monkeypatch):
    monkeypatch.setattr(pubchem, "lookup", lambda name: ETHANOL)
    searched = []

    def fake_search(molecule, focus, n):
        searched.append(focus)
        from prism.literature.paper import Paper
        return SearchResult([Paper("Ethanol dielectric study", ["A", "B"], "Journal of Chemical Physics", 2015, 100,
                                   abstract="Ethanol has a dielectric constant of 24.5 and a density of 0.5 g/cm3.",
                                   doi="10.1/x")])

    monkeypatch.setattr(report_module, "search_literature", fake_search)
    monkeypatch.setattr(report_module, "MAX_TARGETED_FOCI", 20)  # search each missing property directly
    llm = FakeLLM(PaperExtraction(about_molecule=True, claims=[
        PropertyClaim(property="dielectric_constant", value=24.5, unit="", evidence="Ethanol has a dielectric constant of 24.5"),
        PropertyClaim(property="density", value=0.5, unit="g/cm3", evidence="a density of 0.5 g/cm3"),
    ]))
    report = report_module.build_molecule_report("Ethanol", llm=llm, model="fake")

    assert report.molecule.smiles == "CCO" and report.pubchem_cid == 702
    assert report.properties["density"].value == 0.7893  # PubChem wins; the literature value is ignored
    assert report.properties["dielectric_constant"].sources[0].source == "literature"
    assert "density" not in searched and "dielectric constant OR permittivity" in searched
    assert "dielectric_constant" not in report.gaps


def test_pubchem_only_skips_literature(monkeypatch):
    monkeypatch.setattr(pubchem, "lookup", lambda name: ETHANOL)
    monkeypatch.setattr(report_module, "search_literature", lambda *a: pytest.fail("literature searched"))
    report = report_module.build_molecule_report("Ethanol", model="fake", use_literature=False)
    assert set(report.summary().properties) == {"molecular_mass", "boiling_point", "density", "logp"}


def test_molecule_not_in_pubchem_falls_back_to_literature(monkeypatch):
    def not_found(name):
        raise pubchem.PubChemNotFound(f"'{name}' was not found in PubChem")

    monkeypatch.setattr(pubchem, "lookup", not_found)
    monkeypatch.setattr(report_module, "search_literature", lambda *a: SearchResult([]))
    report = report_module.build_molecule_report("unobtainium", llm=FakeLLM(PaperExtraction(about_molecule=False)), model="fake")
    assert report.properties == {} and any("not found in PubChem" in w for w in report.warnings)


@pytest.mark.parametrize("prop, text, expected", [
    ("vapor_pressure", "2.52X10-5 mm Hg at 25 °C (calc)", 3.35971e-6),  # scientific notation and "mm Hg"
    ("vapor_pressure", "40 mm Hg at 19 °C", 5.33288),
])
def test_scientific_notation_and_spaced_units(prop, text, expected):
    assert parse_value(prop, text).value == pytest.approx(expected, rel=1e-4)


def test_zero_for_positive_property_is_skipped():
    assert parse_value("vapor_pressure", "0 mmHg (approx) (NIOSH, 2024)") is None


def test_decomposing_compound_gets_no_boiling_point(monkeypatch):
    texts = {"Boiling Point": ["284 °F (decomposes)", "140 °C"], "Melting Point": ["135 °C"]}
    monkeypatch.setattr(pubchem, "_experimental",
                        lambda cid, heading: [{"text": t, "source": "TEST"} for t in texts.get(heading, [])])
    from prism.literature.cache import get_cache
    get_cache().set("pubchem:computed", "aspirin", {"CID": 2244, "MolecularWeight": "180.16", "SMILES": "x"})
    record = pubchem.lookup("aspirin")
    assert "boiling_point" not in record.values and record.values["melting_point"][0].value == 135
