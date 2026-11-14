"""PubChem lookup (free, no key): SMILES and experimental physical properties.

PubChem collects measured values from curated sources (CRC Handbook, HSDB, NTP...) as
text, often several per property in different units and conditions, e.g.
"0.7893 g/cu cm at 20 °C" and "0.79 at 68 °F". Each value is parsed, converted to the
standard unit, and the one measured closest to room temperature is chosen.

API docs: https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest
"""

from __future__ import annotations

import re
import statistics
import time
from dataclasses import dataclass

import requests

from .cache import get_cache
from .units import CANONICAL_UNITS, POSITIVE_PROPERTIES, to_canonical

REST = "https://pubchem.ncbi.nlm.nih.gov/rest"
REQUEST_PAUSE = 0.25  # PubChem allows at most 5 requests per second

# Our property name -> PubChem "Experimental Properties" heading.
HEADINGS = {
    "boiling_point": "Boiling Point",
    "melting_point": "Melting Point",
    "flash_point": "Flash Point",
    "density": "Density",
    "vapor_pressure": "Vapor Pressure",
    "viscosity": "Viscosity",
    "surface_tension": "Surface Tension",
    "refractive_index": "Refractive Index",
    "logp": "LogP",
    "enthalpy_of_vaporization": "Heat of Vaporization",
    "water_solubility": "Solubility",
    "dielectric_constant": "Dielectric Constant",
    "heat_capacity": "Heat Capacity",
    "dipole_moment": "Dipole Moment",
    "critical_temperature": "Critical Temperature & Pressure",
    "critical_pressure": "Critical Temperature & Pressure",
}
# Values that change with temperature: prefer measurements near room temperature.
TEMPERATURE_DEPENDENT = {
    "density", "vapor_pressure", "viscosity", "surface_tension", "refractive_index",
    "water_solubility", "enthalpy_of_vaporization", "heat_capacity", "dielectric_constant",
}
ROOM_TEMPERATURE_C = (15.0, 30.0)
# Used when PubChem gives a bare number (e.g. "0.79 at 68 °F" is a specific gravity).
DEFAULT_UNITS = {"density": "g/cm3", "refractive_index": "", "logp": "", "dielectric_constant": ""}

_NUMBER = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_TEMPERATURE = re.compile(rf"\bat\s+({_NUMBER})\s*(°\s*[CF]|deg\s*[CF]|K)\b", re.I)


@dataclass
class PubChemValue:
    value: float  # in the property's standard unit
    unit: str
    temperature_c: float | None  # measurement temperature, if stated
    text: str  # the original PubChem string
    source: str  # where PubChem got it, e.g. "HSDB"


@dataclass
class PubChemRecord:
    cid: int
    smiles: str | None
    molecular_mass: float | None
    xlogp: float | None  # computed estimate, used only if no measured logP exists
    values: dict[str, list[PubChemValue]]

    @property
    def url(self) -> str:
        return f"https://pubchem.ncbi.nlm.nih.gov/compound/{self.cid}"


class PubChemNotFound(LookupError):
    pass


def lookup(name: str) -> PubChemRecord:
    """Look up a molecule by name. Raises PubChemNotFound if PubChem doesn't know it."""
    cache = get_cache()
    computed = cache.get("pubchem:computed", name.lower())
    if computed is None:
        resp = requests.get(
            f"{REST}/pug/compound/name/{requests.utils.quote(name)}/property/"
            "MolecularWeight,SMILES,IsomericSMILES,XLogP/JSON",
            timeout=30,
        )
        if resp.status_code == 404:
            raise PubChemNotFound(f"'{name}' was not found in PubChem")
        resp.raise_for_status()
        computed = resp.json()["PropertyTable"]["Properties"][0]
        cache.set("pubchem:computed", name.lower(), computed)

    cid = int(computed["CID"])
    values: dict[str, list[PubChemValue]] = {}
    decomposes = False
    for heading in sorted(set(HEADINGS.values())):
        try:
            entries = _experimental(cid, heading)
        except requests.RequestException:
            continue  # one failed heading shouldn't lose the others; it isn't cached, so it's retried next run
        for info in entries:
            if heading == "Boiling Point" and "decompos" in info["text"].lower():
                decomposes = True
            for prop in [p for p, h in HEADINGS.items() if h == heading]:
                parsed = parse_value(prop, info["text"], info["source"])
                if parsed:
                    values.setdefault(prop, []).append(parsed)
    if decomposes:
        # It breaks down before boiling, so a bare "boiling point" is really a decomposition temperature.
        values.pop("boiling_point", None)

    mass = computed.get("MolecularWeight")
    return PubChemRecord(
        cid=cid,
        smiles=computed.get("SMILES") or computed.get("IsomericSMILES"),
        molecular_mass=float(mass) if mass else None,
        xlogp=computed.get("XLogP"),
        values=values,
    )


def _experimental(cid: int, heading: str) -> list[dict]:
    """All text entries under one experimental-property heading, with their source names."""
    cache = get_cache()
    key = f"{cid}|{heading}"
    cached = cache.get("pubchem:heading", key)
    if cached is not None:
        return cached
    time.sleep(REQUEST_PAUSE)
    resp = requests.get(f"{REST}/pug_view/data/compound/{cid}/JSON", params={"heading": heading}, timeout=30)
    entries: list[dict] = []
    if resp.status_code not in (400, 404):  # PubChem has no section with this heading
        resp.raise_for_status()
        record = resp.json()["Record"]
        sources = {r["ReferenceNumber"]: r.get("SourceName", "PubChem") for r in record.get("Reference", [])}
        for info in _information(record):
            for text in _texts(info.get("Value", {})):
                entries.append({"text": text, "source": sources.get(info.get("ReferenceNumber"), "PubChem")})
    cache.set("pubchem:heading", key, entries)
    return entries


def _information(section: dict):
    yield from section.get("Information", [])
    for child in section.get("Section", []):
        yield from _information(child)


def _texts(value: dict) -> list[str]:
    texts = [s["String"] for s in value.get("StringWithMarkup", []) if s.get("String")]
    if value.get("Number"):
        texts.append(f"{value['Number'][0]} {value.get('Unit', '')}".strip())
    return texts


def parse_value(prop: str, text: str, source: str = "PubChem") -> PubChemValue | None:
    """Parse one PubChem string into a value in the standard unit, or None if it can't be."""
    lowered = text.lower()
    if any(s in lowered for s in (">", "<", "≥", "≤", "greater than", "less than", "miscible", "decomposes")):
        return None  # bounds and qualitative statements aren't values
    temperature = _temperature_c(text)

    body = text
    if prop in ("critical_temperature", "critical_pressure"):
        # "Critical temperature: 243.1 °C; critical pressure: 6383.48 kPa"
        label = "critical temperature" if prop == "critical_temperature" else "critical pressure"
        part = next((p for p in text.split(";") if label in p.lower()), None)
        if part is None:
            return None
        body = part
        temperature = None
    body = re.sub(r"\([^)]*\)|\[|\]", " ", body)  # drop notes like "(water = 1)", keep "[mmHg]" units
    if ":" in body:
        body = body.split(":", 1)[1]  # "Index of refraction: 1.3611" -> "1.3611"

    # number, optional "X10-5" exponent, optional range end, then the unit ("g/cu cm" and "mm Hg" have spaces)
    m = re.search(
        rf"({_NUMBER})(?:\s*[xX×]\s*10\s*\^?\s*([-−+]?\d+))?(?:\s*-\s*({_NUMBER}))?"
        r"\s*([^\s;,]*(?:\s(?:cu\s)?cm\b|\sHg\b)?)",
        body,
    )
    if not m:
        return None
    low, exponent, high, unit = m.group(1), m.group(2), m.group(3), m.group(4).strip()
    value = float(low.replace(",", ""))
    if exponent:  # "2.52X10-5" -> 2.52e-5
        value *= 10 ** int(exponent.replace("−", "-"))
    elif high:  # a range like "78-79 °C" -> its midpoint
        value = (value + float(high.replace(",", ""))) / 2
    if prop in POSITIVE_PROPERTIES and value <= 0:
        return None  # e.g. "0 mmHg (approx)" means "too small to measure", not zero
    if unit.lower() == "at":  # "0.79 at 68 °F": no unit after the number
        unit = ""
    if unit == "":
        if prop not in DEFAULT_UNITS:
            return None  # a bare number for a property that needs a unit is ambiguous
        unit = DEFAULT_UNITS[prop]

    converted, canonical = to_canonical(prop, value, unit)
    if canonical != CANONICAL_UNITS.get(prop):
        return None  # unrecognized unit: don't guess
    return PubChemValue(converted, canonical, temperature, text, source)


def _temperature_c(text: str) -> float | None:
    m = _TEMPERATURE.search(text)
    if not m:
        return None
    value, unit = float(m.group(1).replace(",", "")), m.group(2).replace(" ", "").lower()
    c, _ = to_canonical("boiling_point", value, unit)
    return c


def choose(prop: str, candidates: list[PubChemValue]) -> tuple[PubChemValue, list[PubChemValue], list[PubChemValue]]:
    """Pick the representative value; return (chosen, agreeing values, other values).

    For temperature-dependent properties, values measured near room temperature are
    preferred, then values with no stated temperature. The value closest to the median of
    that group is chosen, so the result always matches a real PubChem entry.
    """
    group = candidates
    if prop in TEMPERATURE_DEPENDENT:
        near_room = [c for c in candidates if c.temperature_c is not None
                     and ROOM_TEMPERATURE_C[0] <= c.temperature_c <= ROOM_TEMPERATURE_C[1]]
        unstated = [c for c in candidates if c.temperature_c is None]
        group = near_room or unstated or candidates
    median = statistics.median(c.value for c in group)
    chosen = min(group, key=lambda c: abs(c.value - median))
    tolerance = 1.0 if chosen.unit == "C" else 0.02 * max(abs(chosen.value), 1e-9)
    agreeing = [c for c in candidates if abs(c.value - chosen.value) <= tolerance]
    others = [c for c in candidates if c not in agreeing]
    return chosen, agreeing, others
