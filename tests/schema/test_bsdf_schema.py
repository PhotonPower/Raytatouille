"""Checks that schema/raytatouille-bsdf.schema.json agrees with the BSDF catalogues.

The C++ parser in rtt-coating (BsdfLibrary::add_catalog) is the authority (ADR 0060, point 6).
The schema accepts every catalogue under tests/catalogs/bsdf and rejects the structural
mistakes that the parser rejects.
"""

import copy
import json
from pathlib import Path

import jsonschema
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((ROOT / "schema" / "raytatouille-bsdf.schema.json").read_text(encoding="utf-8"))
CATALOGS = sorted((ROOT / "tests" / "catalogs" / "bsdf").glob("*.json"))
VALIDATOR = jsonschema.Draft202012Validator(SCHEMA)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_schema_is_valid():
    jsonschema.Draft202012Validator.check_schema(SCHEMA)


def test_catalogs_exist():
    assert len(CATALOGS) >= 1


@pytest.mark.parametrize("path", CATALOGS, ids=lambda p: p.name)
def test_catalog_matches_schema(path: Path):
    VALIDATOR.validate(load(path))


def _broken(mutate):
    doc = copy.deepcopy(load(ROOT / "tests" / "catalogs" / "bsdf" / "demo.json"))
    mutate(doc)
    return doc


def _table(doc):
    return doc["bsdfs"][0]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(colour="red"),
        lambda d: d.update(format="raytatouille-coatings"),
        lambda d: d.update(schema_version="0.2.0"),
        lambda d: d.update(catalog="A:B"),
        lambda d: _table(d).pop("bsdf"),
        lambda d: _table(d).update(cells=0),
        lambda d: _table(d).update(theta_s_max_deg=95.0),
        lambda d: _table(d).update(theta_i_deg=[90.0]),
        lambda d: _table(d).update(wavelengths_um=[]),
        lambda d: _table(d)["bsdf"].update(dtype="float32"),
        lambda d: _table(d)["bsdf"]["values"].__setitem__(0, -1.0),
        lambda d: _table(d)["specular"]["values"].__setitem__(0, 1.5),
        lambda d: _table(d)["provenance"].update(colour="red"),
        lambda d: _table(d).update(extra=1),
    ],
    ids=["extra_key", "format", "version", "catalog_name", "no_bsdf", "zero_cells",
         "theta_s_max", "theta_i_90", "no_wavelength", "dtype", "negative_value",
         "specular_above_1", "provenance_key", "table_key"],
)
def test_structural_errors_are_rejected(mutate):
    with pytest.raises(jsonschema.ValidationError):
        VALIDATOR.validate(_broken(mutate))
