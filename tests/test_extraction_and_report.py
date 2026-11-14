import datetime as dt
import json

from prism.literature import report as report_module
from prism.literature.extraction import aggregate_values, extract_from_paper, is_supported
from prism.literature.paper import Paper
from prism.literature.quality import assess_paper
from prism.literature.schema import MoleculeProperties, PaperExtraction, PropertyClaim
from prism.literature.search import SearchResult

TODAY = dt.date(2026, 10, 25)
ABSTRACT = (
    "We measured the density of pure ethanol as 0.789 g/cm3 at 20 °C. "
    "Its normal boiling point was found to be 351.4 K, and the SMILES CCO was used for the force field."
)
GOOD = Paper("Thermophysical properties of ethanol", ["A", "B"], "Journal of Chemical Thermodynamics", 2019, 300,
             abstract=ABSTRACT, doi="10.1/a", source_domain="sciencedirect.com")
ALSO_GOOD = Paper("Ethanol density revisited", ["A", "B"], "Journal of Physical Chemistry B", 2020, 200,
                  abstract="Pure ethanol has a density of 789 kg/m3 at 293 K.", doi="10.1/b")
PREPRINT = Paper("Ethanol preprint", ["A", "B"], "ChemRxiv", 2025, 0,
                 abstract="We report a density of 0.95 g/cm3 for ethanol.", is_preprint=True, doi="10.1/c")


def claim(prop, value, unit, evidence, conditions=None):
    return PropertyClaim(property=prop, value=value, unit=unit, evidence=evidence, conditions=conditions)


class FakeLLM:
    """Stands in for ChatOllama: returns canned extractions and counts calls."""

    def __init__(self, extraction: PaperExtraction):
        self.extraction = extraction
        self.calls = 0

    def with_structured_output(self, schema, method=None):
        assert schema is PaperExtraction and method == "json_schema"
        return self

    def invoke(self, prompt):
        self.calls += 1
        return self.extraction


def test_value_in_verbatim_evidence_is_supported():
    assert is_supported(claim("density", 0.789, "g/cm3", "density of pure ethanol as 0.789 g/cm3"), ABSTRACT)


def test_wrong_number_is_rejected():
    assert not is_supported(claim("density", 0.80, "g/cm3", "density of pure ethanol as 0.789 g/cm3"), ABSTRACT)


def test_hallucinated_evidence_is_rejected():
    assert not is_supported(claim("viscosity", 1.2, "mPa s", "ethanol has a viscosity of 1.2 mPa s"), ABSTRACT)


def test_extract_verifies_claims_and_smiles_and_uses_cache():
    llm = FakeLLM(PaperExtraction(about_molecule=True, smiles="CCO", claims=[
        claim("density", 0.789, "g/cm3", "density of pure ethanol as 0.789 g/cm3", "at 20 °C"),
        claim("melting_point", -114.1, "°C", "ethanol melts at -114.1 °C"),  # not in the text
    ]))
    first = extract_from_paper(llm, "fake", "ethanol", GOOD)
    second = extract_from_paper(llm, "fake", "ethanol", GOOD)
    assert [c.property for c in first.claims] == ["density"]
    assert first.smiles == "CCO"
    assert second == first and llm.calls == 1


def test_smiles_not_in_text_is_dropped():
    llm = FakeLLM(PaperExtraction(about_molecule=True, smiles="C(C)O", claims=[]))
    assert extract_from_paper(llm, "fake", "ethanol", GOOD).smiles is None


def test_values_in_different_units_are_combined():
    extracted = [
        (GOOD, assess_paper(GOOD, TODAY), PaperExtraction(about_molecule=True, claims=[
            claim("density", 0.789, "g/cm3", "0.789 g/cm3"),
            claim("boiling_point", 351.4, "K", "351.4 K"),
        ])),
        (ALSO_GOOD, assess_paper(ALSO_GOOD, TODAY), PaperExtraction(about_molecule=True, claims=[
            claim("density", 789, "kg/m3", "789 kg/m3"),
        ])),
    ]
    props = aggregate_values(extracted)
    assert props["density"].value == 0.789 and props["density"].unit == "g/cm3"
    assert props["density"].confidence == "high" and len(props["density"].sources) == 2
    assert props["boiling_point"].value == 78.25 and props["boiling_point"].unit == "C"
    assert props["boiling_point"].confidence == "medium"


def test_disagreeing_value_is_kept_aside_and_lowers_confidence():
    extracted = [
        (GOOD, assess_paper(GOOD, TODAY), PaperExtraction(about_molecule=True, claims=[claim("density", 0.789, "g/cm3", "0.789")])),
        (ALSO_GOOD, assess_paper(ALSO_GOOD, TODAY), PaperExtraction(about_molecule=True, claims=[claim("density", 789, "kg/m3", "789")])),
        (PREPRINT, assess_paper(PREPRINT, TODAY), PaperExtraction(about_molecule=True, claims=[claim("density", 0.95, "g/cm3", "0.95")])),
    ]
    density = aggregate_values(extracted)["density"]
    assert density.value == 0.789  # backed by two papers, not the preprint outlier
    assert density.conflict and density.confidence == "low"
    assert [s.value for s in density.other_values] == [0.95]


def test_build_report_produces_requested_format(monkeypatch):
    monkeypatch.setattr(report_module, "search_literature",
                        lambda molecule, focus, n: SearchResult([GOOD, ALSO_GOOD], ["Google Scholar timed out"]))
    llm = FakeLLM(PaperExtraction(about_molecule=True, smiles="CCO", claims=[
        claim("density", 0.789, "g/cm3", "density of pure ethanol as 0.789 g/cm3"),
    ]))
    report = report_module.build_molecule_report("Ethanol", llm=llm, model="fake", use_pubchem=False)
    compact = json.loads(report.summary().model_dump_json())

    assert compact == {
        "molecule": {"name": "Ethanol", "smiles": "CCO"},
        "properties": {"density": {"value": 0.789, "unit": "g/cm3"}},
    }
    assert MoleculeProperties.model_validate(compact)
    assert "Google Scholar timed out" in report.warnings
    assert "boiling_point" in report.gaps
    assert report.properties["density"].sources[0].evidence


def test_value_for_another_compound_is_rejected():
    paper = Paper("Adsorption of small organic molecules on graphene", ["A", "B"], "JACS", 2013, 300, doi="10.1/g",
                  abstract="Ethanol, toluene and dichloromethane were studied. Adsorption enthalpies ranged "
                           "from -5.9 kcal/mol for dichloromethane to -13.5 kcal/mol for toluene.")
    llm = FakeLLM(PaperExtraction(about_molecule=True, claims=[
        claim("enthalpy_of_vaporization", -13.5, "kcal/mol",
              "Adsorption enthalpies ranged from -5.9 kcal/mol for dichloromethane to -13.5 kcal/mol for toluene"),
    ]))
    assert extract_from_paper(llm, "fake", "ethanol", paper).claims == []


def test_negative_density_is_rejected():
    paper = Paper("Ethanol study", ["A", "B"], "JACS", 2013, 300, doi="10.1/h",
                  abstract="The ethanol density change was -0.05 g/cm3.")
    llm = FakeLLM(PaperExtraction(about_molecule=True, claims=[
        claim("density", -0.05, "g/cm3", "The ethanol density change was -0.05 g/cm3"),
    ]))
    assert extract_from_paper(llm, "fake", "ethanol", paper).claims == []
