"""Read access to the whole model tree (#82, ADR 0024 point 1): immutable typed copies.

Oracle: the JSON text of every reference system. Each key of the file must appear with its
value in the typed tree. A key that is missing in the file has the value the C++ parser
(rtt-io, json_io.cpp) gives a missing key. The test does not repeat these defaults: it reads
them from DEFAULTS_TEXT, a system in which every optional key is missing, through the same
parser. The mapping of the file's type strings to classes and enum members is the file format
(schema/raytatouille.schema.json) and is written out below.
"""

from __future__ import annotations

import gc
import inspect
import json
import sys
from enum import Enum
from pathlib import Path
from typing import Any

import pytest
from conftest import REFERENCE_DIR, reference_files

import raytatouille as rt
from raytatouille import model

#: Every optional key is missing, so each first instance of a class in this system carries the
#: parser's defaults. Required keys have arbitrary values; the stop-size aperture has no value.
DEFAULTS_TEXT = """{
  "schema_version": "0.18.0",
  "units": {"length": "mm", "wavelength": "um"},
  "wavelengths": [{"um": 0.5}],
  "aperture": {"type": "stop_size"},
  "fields": {"points": [{}]},
  "root": {
    "type": "assembly",
    "name": "root",
    "children": [
      {
        "type": "lens",
        "name": "L",
        "surfaces": [
          {"id": "S0"},
          {"id": "S1", "shape": {"base": {"type": "conic", "radius": 1.0}}},
          {"id": "S2", "shape": {"base": {"type": "even_asphere", "radius": 1.0},
                                 "terms": [{"type": "zernike_sag",
                                            "normalization_radius": 1.0}]}},
          {"id": "S3", "aperture": {"type": "circular", "radius": 1.0},
           "phases": [{"type": "linear_grating", "lines_per_mm": 1.0},
                      {"type": "radial_phase", "normalization_radius": 1.0}]},
          {"id": "S4", "interaction": {"type": "ideal_beam_splitter"}},
          {"id": "S5", "interaction": {"type": "ideal_polarizer"}},
          {"id": "S6", "interaction": {"type": "ideal_retarder"}},
          {"id": "S7", "interaction": {"type": "ideal_lens", "focal_length": 1.0}},
          {"id": "S8", "interaction": {"type": "ideal_cylinder_lens", "focal_length": 1.0}}
        ]
      }
    ]
  },
  "paths": [{"name": "p", "events": [{"surface": "S0"}]}]
}
"""

#: Type strings of the file format and the enum members they stand for.
ENUM_NAMES: dict[type, dict[str, str]] = {
    model.ElementKind: {"lens": "LENS", "mirror": "MIRROR", "plate": "PLATE",
                        "thin_element": "THIN_ELEMENT", "stop": "STOP", "detector": "DETECTOR"},
    model.EventKind: {"refract": "REFRACT", "reflect": "REFLECT", "transmit": "TRANSMIT",
                      "ordinary": "ORDINARY", "extraordinary": "EXTRAORDINARY"},
    model.FieldType: {"angle_deg": "ANGLE_DEG", "object_height": "OBJECT_HEIGHT",
                      "paraxial_image_height": "PARAXIAL_IMAGE_HEIGHT"},
    model.SystemApertureType: {"epd": "ENTRANCE_PUPIL_DIAMETER",
                               "image_fnumber": "IMAGE_SPACE_F_NUMBER",
                               "object_na": "OBJECT_SPACE_NA", "stop_size": "STOP_SIZE"},
    model.ApertureReading: {"paraxial": "PARAXIAL", "real": "REAL"},  # ADR 0040
    model.PoseReference: {"absolute": "ABSOLUTE", "relative_to_preceding": "RELATIVE_TO_PRECEDING",
                          "relative_to_sibling": "RELATIVE_TO_SIBLING"},
    model.PoseOrder: {"translate_first": "TRANSLATE_FIRST", "rotate_first": "ROTATE_FIRST"},
    model.SpotReference: {"centroid": "CENTROID", "chief": "CHIEF"},
    model.ConstraintKind: {"equal": "EQUAL"},  # exact constraints (ADR 0056, #196)
    # The tolerance set (ADR 0035, #253).
    model.ToleranceKind: {k: k.upper() for k in (
        "radius", "curvature_relative", "conic", "thickness", "param", "parameter", "decenter_x",
        "decenter_y", "shift_z", "tilt_x_deg", "tilt_y_deg", "tilt_z_deg", "index", "abbe",
        "zernike")},
    model.ToleranceDistribution: {"normal": "NORMAL", "uniform": "UNIFORM",
                                  "endpoint": "ENDPOINT"},
    model.ToleranceClass: {"none": "NONE", "coarse": "COARSE", "normal": "NORMAL",
                           "precise": "PRECISE"},
    # The section nonsequential (ADR 0057, point 9, #450).
    model.NonseqSplitting: {"monte_carlo": "MONTE_CARLO", "full": "FULL"},
    model.SourceKind: {"point": "POINT", "collimated": "COLLIMATED", "lambert": "LAMBERT"},
    model.SourceSampling: {"random": "RANDOM", "grid": "GRID"},
    model.RimInteraction: {"fresnel": "FRESNEL", "absorber": "ABSORBER"},
    model.DetectorKind: {"irradiance": "IRRADIANCE", "intensity": "INTENSITY"},
}

#: Type strings of the variants (and of an assembly) and their classes.
VARIANT_CLASSES: dict[str, type] = {
    "assembly": model.Assembly,
    "plane": model.Plane, "conic": model.Conic, "even_asphere": model.EvenAsphere,
    "zernike_sag": model.ZernikeSag, "zernike_fringe_sag": model.ZernikeFringeSag,
    "xy_polynomial": model.XyPolynomial, "grid_sag": model.GridSag,
    "circular": model.CircularAperture, "rectangular": model.RectangularAperture,
    "elliptical": model.EllipticalAperture, "regular_polygon": model.RegularPolygonAperture,
    "polygon": model.PolygonAperture,
    "linear_grating": model.LinearGrating, "radial_phase": model.RadialPhase,
    "chirped_grating": model.ChirpedGrating,
    "fresnel": model.Fresnel, "ideal_mirror": model.IdealMirror,
    "ideal_anti_reflection": model.IdealAntiReflection, "absorber": model.Absorber,
    "ideal_beam_splitter": model.IdealBeamSplitter, "coating": model.CoatingRef,
    "ideal_polarizer": model.IdealPolarizer, "ideal_retarder": model.IdealRetarder,
    "ideal_lens": model.IdealLens, "ideal_cylinder_lens": model.IdealCylinderLens,
    # The merit function (ADR 0030, #162 B); the type of a first-order or ray operand also
    # names its quantity or coordinate (OPERAND_ENUMS).
    "efl": model.FirstOrderOperand, "bfl": model.FirstOrderOperand,
    "image_fnumber": model.FirstOrderOperand, "magnification": model.FirstOrderOperand,
    "ray_x": model.RayOperand, "ray_y": model.RayOperand, "spot_rms": model.SpotRmsOperand,
    "opd_rms": model.OpdRmsOperand, "param_value": model.ParamValueOperand,
    "rms_spot": model.SpotGenerator, "rms_wavefront": model.WavefrontGenerator,
}

#: Obscurations share the type strings circular, rectangular and elliptical with the apertures
#: (ADR 0050, point 3); below ".../obscurations/i" these classes apply.
OBSCURATION_CLASSES: dict[str, type] = {
    "circular": model.CircularObscuration, "rectangular": model.RectangularObscuration,
    "elliptical": model.EllipticalObscuration,
}

#: The shape of a source is written like an aperture (decision 13 on #450); below
#: "/nonsequential/sources/i/shape" these classes apply.
SOURCE_SHAPE_CLASSES: dict[str, type] = {
    "circular": model.SourceCircle, "rectangular": model.SourceRectangle,
}

#: The scattering models of a surface (schema 0.16, ADR 0060, point 1); below ".../scatter/" these
#: classes apply. No reference system has a table before its catalog (#459 PR 5); test_surface_scatter
#: reads one on a changed copy of the defaults system.
SCATTER_CLASSES: dict[str, type] = {
    "lambert": model.LambertScatter, "gauss": model.GaussScatter, "abg": model.AbgScatter,
    "table": model.TableScatter,
}

#: The phase function of a volume scattering (schema 0.18, ADR 0062, point 1); below
#: ".../volume_scatter/phase" these classes apply.
PHASE_CLASSES: dict[str, type] = {"henyey_greenstein": model.HenyeyGreenstein}

#: Operand types that also set an enum attribute: (attribute, value).
OPERAND_ENUMS: dict[str, tuple[str, Any]] = {
    "efl": ("quantity", model.FirstOrderQuantity.EFL),
    "bfl": ("quantity", model.FirstOrderQuantity.BFL),
    "image_fnumber": ("quantity", model.FirstOrderQuantity.IMAGE_F_NUMBER),
    "magnification": ("quantity", model.FirstOrderQuantity.MAGNIFICATION),
    "ray_x": ("coordinate", model.RayCoordinate.X),
    "ray_y": ("coordinate", model.RayCoordinate.Y),
}

#: The new read-only classes of raytatouille.model (ADR 0024 point 1).
READ_ONLY_CLASSES: list[type] = [
    model.Param, model.Pose, model.ShapeStack, model.Surface, model.Element, model.Assembly,
    model.Event, model.Path, model.FieldSet, model.SystemAperture, model.ObjectSpace,
    model.Optimization,
    model.ToleranceSet, model.ToleranceItem, model.ToleranceClassOverride,
    model.ToleranceValueOverride, model.TolerancePivotOverride, model.Compensator,
    model.Criterion, model.MonteCarloDefaults,
    model.Nonsequential, model.NonseqSource, model.IrradianceDetectorSpec,
    model.IntensityDetectorSpec, model.NonseqBody, model.NonseqStop,
    model.SurfaceScatter, model.ScatterTargetElement, model.ScatterTargetSphere,
    model.LambertScatter, model.GaussScatter, model.AbgScatter,
    model.VolumeScatter, model.HenyeyGreenstein,
    *(c for c in VARIANT_CLASSES.values() if c is not model.Assembly),
    *OBSCURATION_CLASSES.values(),
    *SOURCE_SHAPE_CLASSES.values(),
]

#: File keys whose attribute has another name (the JSON key "object" would shadow the builtin
#: in the stubs, ADR 0024 addendum).
ATTRIBUTE_OF_KEY = {"object": "object_space", "class": "tolerance_class"}

#: Classes of the tolerance set with a target: exactly one anchor key, the other anchor
#: attributes are None (ADR 0035, point 2), so no single default instance fits all.
TARGET_CLASSES = (model.ToleranceItem, model.ToleranceValueOverride,
                  model.TolerancePivotOverride, model.Compensator)
TARGET_KEYS = {"surface", "node", "parameter"}


def attributes(obj: Any) -> list[str]:
    """Names of the data attributes (properties) of a bound object."""
    return sorted(name for name, value in inspect.getmembers(type(obj))
                  if not name.startswith("_") and inspect.isdatadescriptor(value))


def is_bound(obj: Any) -> bool:
    return type(obj).__module__.startswith("raytatouille")


def walk(obj: Any) -> list[Any]:
    """All bound objects in the tree below obj (obj included), depth first in attribute order."""
    found: list[Any] = []
    stack = [obj]
    while stack:
        o = stack.pop()
        if isinstance(o, (list, tuple)):
            stack.extend(reversed(o))
        elif is_bound(o) and not isinstance(o, Enum):
            found.append(o)
            stack.extend(reversed([getattr(o, a) for a in attributes(o)]))
    return found


def first_instances(system: Any) -> dict[type, Any]:
    out: dict[type, Any] = {}
    for o in walk(system):
        out.setdefault(type(o), o)
    return out


DEFAULTS = first_instances(rt.System.from_json(DEFAULTS_TEXT))

#: One entry of every merit-function class with only its required keys (#162 B). They come from
#: a copy of the defaults system with this section; only their classes are added to DEFAULTS, so
#: that System and Optimization keep the defaults without a merit function.
MERIT_DEFAULTS: dict[str, Any] = {
    "operands": [{"type": "efl", "path": "p", "target": 0.0},
                 {"type": "ray_x", "path": "p", "surface": "S0", "target": 0.0},
                 {"type": "spot_rms", "path": "p", "target": 0.0},
                 {"type": "opd_rms", "path": "p", "target": 0.0},
                 {"type": "param_value", "parameter": "X", "target": 0.0}],
    "generators": [{"type": "rms_spot", "path": "p"}, {"type": "rms_wavefront", "path": "p"}],
}
for _cls, _obj in first_instances(rt.System.from_json(json.dumps(
        {**json.loads(DEFAULTS_TEXT), "optimization": MERIT_DEFAULTS}))).items():
    DEFAULTS.setdefault(_cls, _obj)

#: One obscuration of every class with only its required keys (ADR 0050, point 3), added to
#: DEFAULTS in the same way; the defaults system stays readable in older schema versions.
_with_obscurations = json.loads(DEFAULTS_TEXT)
_with_obscurations["root"]["children"][0]["surfaces"][3]["obscurations"] = [
    {"type": "circular", "radius": 0.1},
    {"type": "rectangular", "half_width_x": 0.1, "half_width_y": 0.1},
    {"type": "elliptical", "semi_axis_x": 0.1, "semi_axis_y": 0.1}]
for _cls, _obj in first_instances(rt.System.from_json(json.dumps(_with_obscurations))).items():
    DEFAULTS.setdefault(_cls, _obj)

#: A grid sag with only its required keys (ADR 0051, point 5: decenter and derivatives are
#: optional), added to DEFAULTS in the same way.
_with_grid = json.loads(DEFAULTS_TEXT)
_with_grid["root"]["children"][0]["surfaces"][3].setdefault("shape", {})["terms"] = [
    {"type": "grid_sag", "nx": 3, "ny": 3, "spacing_x": 1.0, "spacing_y": 1.0,
     "sag": [0.0] * 9}]
for _cls, _obj in first_instances(rt.System.from_json(json.dumps(_with_grid))).items():
    DEFAULTS.setdefault(_cls, _obj)

#: A chirped grating with only its required keys (schema 0.15, ADR 0058: orientation_deg is
#: optional), added to DEFAULTS in the same way.
_with_chirp = json.loads(DEFAULTS_TEXT)
_with_chirp["root"]["children"][0]["surfaces"][3]["phases"].append(
    {"type": "chirped_grating", "lines_per_mm": [1.0], "normalization_radius": 1.0})
for _cls, _obj in first_instances(rt.System.from_json(json.dumps(_with_chirp))).items():
    DEFAULTS.setdefault(_cls, _obj)

#: One entry of every class of the tolerance set with only its required keys (#253), added to
#: DEFAULTS in the same way; System and ToleranceSet keep the defaults without tolerances.
TOLERANCE_DEFAULTS: dict[str, Any] = {
    "overrides": [{"node": "E", "class": "none"},
                  {"node": "E", "kind": "thickness", "limit": 1.0},
                  {"node": "E", "pivot": [0.0, 0.0, 0.0]}],
    "items": [{"id": "i", "node": "E", "kind": "thickness", "limit": 1.0}],
    "compensators": [{"parameter": "X", "travel_min": -1.0, "travel_max": 1.0}],
    "criteria": [{"id": "c", "operand": {"type": "efl", "path": "p"}}],
    "monte_carlo": {},
}
for _cls, _obj in first_instances(rt.System.from_json(json.dumps(
        {**json.loads(DEFAULTS_TEXT), "tolerances": TOLERANCE_DEFAULTS}))).items():
    DEFAULTS.setdefault(_cls, _obj)

#: One entry of every class of the section nonsequential with only its required keys (ADR 0057,
#: point 9), added to DEFAULTS in the same way; System keeps None without the section.
NONSEQ_DEFAULTS: dict[str, Any] = {
    "sources": [{"name": "P", "kind": "point", "power": 1.0, "rays": 1},
                {"name": "C", "kind": "collimated", "shape": {"type": "circular", "radius": 1.0},
                 "power": 1.0, "rays": 1},
                {"name": "R", "kind": "collimated",
                 "shape": {"type": "rectangular", "half_width_x": 1.0, "half_width_y": 1.0},
                 "power": 1.0, "rays": 1}],
    "detectors": [{"name": "D", "kind": "irradiance", "surface": "S0"},
                  {"name": "F", "kind": "intensity"}],
    "bodies": [{"element": "L"}],
    "stops": [{"element": "L"}],
    "meshes": [{"name": "M", "nodes": [], "triangles": []}],  # schema 0.17 (ADR 0061)
}
for _section in ({}, NONSEQ_DEFAULTS):  # first the empty section: Nonsequential's defaults
    for _cls, _obj in first_instances(rt.System.from_json(json.dumps(
            {**json.loads(DEFAULTS_TEXT), "nonsequential": _section}))).items():
        DEFAULTS.setdefault(_cls, _obj)

#: A surface with an empty field scatter (schema 0.16, ADR 0060: every key is optional), added to
#: DEFAULTS in the same way; the models have only required keys.
_with_scatter = json.loads(DEFAULTS_TEXT)
_with_scatter["root"]["children"][0]["surfaces"][1]["scatter"] = {}
for _cls, _obj in first_instances(rt.System.from_json(json.dumps(_with_scatter))).items():
    DEFAULTS.setdefault(_cls, _obj)


def check(expected: Any, actual: Any, where: str) -> None:
    """Compares a value of the file (JSON) with the typed copy; see the module docstring."""
    if isinstance(actual, Enum):
        assert actual.name == ENUM_NAMES[type(actual)][expected], where
        return
    if isinstance(actual, list):
        assert isinstance(expected, list) and len(expected) == len(actual), where
        for i, (e, a) in enumerate(zip(expected, actual)):
            check(e, a, f"{where}/{i}")
        return
    if not is_bound(actual):
        assert type(actual) is type(expected) or isinstance(actual, float), where
        assert actual == expected, where
        return
    if isinstance(actual, model.Param) and not isinstance(expected, dict):
        expected = {"value": expected}  # a plain number is a Param with the defaults
    assert isinstance(expected, dict), where
    if isinstance(actual, model.Param) and "param" in expected:
        # A bound Param (ADR 0029, point 3; the feature tour since #165): only the reference,
        # no value of its own (None in Python), never variable, no bounds.
        assert (actual.param, actual.value, actual.variable, actual.min, actual.max) == (
            expected["param"], None, False, None, None), where
        return
    if isinstance(actual, model.ParameterRow):
        # Exactly one of three forms (ADR 0029, point 1), so no single default row fits all:
        # compared field by field, the other forms are None.
        assert (actual.name, actual.value, actual.values, actual.expression) == (
            expected["name"], expected.get("value"), expected.get("values"),
            expected.get("expression")), where
        assert (actual.variable, actual.min, actual.max) == (
            expected.get("variable", False), expected.get("min"), expected.get("max")), where
        assert set(expected) <= {"name", "value", "values", "expression", "variable", "min",
                                 "max"}, where
        return
    covered: set[str] = set()
    for key, value in expected.items():
        at = f"{where}/{key}"
        if key == "type":
            if hasattr(actual, "kind"):  # Element
                check(value, actual.kind, at)
                covered.add("kind")
            elif hasattr(actual, "type"):  # FieldSet, SystemAperture
                check(value, actual.type, at)
                covered.add("type")
            else:  # a variant or an assembly
                classes = (OBSCURATION_CLASSES if "/obscurations/" in at
                           else PHASE_CLASSES if "/volume_scatter/phase/" in at
                           else SCATTER_CLASSES if "/scatter/" in at
                           else SOURCE_SHAPE_CLASSES if at.startswith("/nonsequential/sources/")
                           else VARIANT_CLASSES)
                assert type(actual) is classes[value], at
                if value in OPERAND_ENUMS:  # the type also names the quantity or coordinate
                    attr, member = OPERAND_ENUMS[value]
                    assert getattr(actual, attr) == member, at
                    covered.add(attr)
        elif key == "units" and isinstance(actual, rt.System):
            assert value == {"length": "mm", "wavelength": "um"}, at
        elif key == "material" and isinstance(actual, model.Element) and isinstance(value, dict):
            # A uniaxial crystal (ADR 0026): {"ordinary": ..., "extraordinary": ...}.
            crystal = actual.crystal
            assert crystal is not None, at
            assert (crystal.ordinary, crystal.extraordinary) == (value["ordinary"],
                                                                 value["extraordinary"]), at
            assert (actual.material, actual.segment_materials) == (None, []), at
            covered |= {"material", "segment_materials", "crystal"}
        elif key == "material" and isinstance(actual, model.Element):
            if isinstance(value, str):
                assert (actual.material, actual.segment_materials) == (value, []), at
            else:
                assert (actual.material, actual.segment_materials) == (None, value), at
            covered |= {"material", "segment_materials"}
        elif key == "target" and isinstance(actual, model.SurfaceScatter):
            # {"element": name} or {"sphere": {...}} (ADR 0060, point 1): one class each.
            target = actual.target
            if "element" in value:
                assert isinstance(target, model.ScatterTargetElement), at
                assert target.element == value["element"] and len(value) == 1, at
            else:
                assert isinstance(target, model.ScatterTargetSphere), at
                check(value["sphere"], target, f"{at}/sphere")
                assert len(value) == 1, at
            covered.add("target")
        elif key == "material" and isinstance(actual, model.NonseqMesh) and isinstance(value, dict):
            # the crystal object of an element (ADR 0026), rejected by validate (ADR 0061)
            assert actual.crystal is not None and actual.material is None, at
            assert (actual.crystal.ordinary, actual.crystal.extraordinary) == (
                value["ordinary"], value["extraordinary"]), at
            covered |= {"material", "crystal"}
        elif key in ("nodes", "triangles") and isinstance(actual, model.NonseqMesh):
            # flat in the file, (N, 3) and (M, 3) arrays in Python (ADR 0061, point 8)
            array = getattr(actual, key)
            assert array.ndim == 2 and array.shape[1] == 3, at
            assert array.reshape(-1).tolist() == value, at
            covered.add(key)
        elif key == "roulette" and isinstance(actual, model.Nonsequential):
            assert set(value) == {"threshold"}, at
            check(value["threshold"], actual.roulette_threshold, f"{at}/threshold")
            covered.add("roulette_threshold")
        elif key == "events" and isinstance(actual, model.Path):
            assert actual.automatic == (value == "auto"), at
            check([] if value == "auto" else value, actual.events, at)
            covered |= {"automatic", "events"}
        else:
            name = ATTRIBUTE_OF_KEY.get(key, key)
            assert name in attributes(actual), f"{at}: no attribute {name}"
            check(value, getattr(actual, name), at)
            covered.add(name)
    missing = [name for name in attributes(actual) if name not in covered]
    if isinstance(actual, TARGET_CLASSES):
        for name in [m for m in missing if m in TARGET_KEYS]:
            assert getattr(actual, name) is None, f"{where}/{name} (other anchor)"
        missing = [m for m in missing if m not in TARGET_KEYS]
    if missing:  # classes without optional keys need no entry in DEFAULTS
        default = DEFAULTS[type(actual)]
        for name in missing:
            assert getattr(actual, name) == getattr(default, name), f"{where}/{name} (default)"


@pytest.mark.parametrize("file", reference_files(), ids=lambda f: f.name)
def test_typed_tree_matches_the_file(file: Path) -> None:
    check(json.loads(file.read_text(encoding="utf-8")), rt.load(file), "")


def test_the_comparison_detects_differences() -> None:
    # Counter-check of check(): a changed value, a removed key with a non-default value, an
    # extra key, another variant, another enum value and a shorter list must each fail.
    file = REFERENCE_DIR / "m2" / "cooke_triplet.rtt.json"
    system = rt.load(file)
    text = file.read_text(encoding="utf-8")
    check(json.loads(text), system, "")
    changes = ("wavelength", "name", "pose", "radius", "extra key", "variant", "interaction",
               "element type", "event kind", "fewer events")
    for change in changes:
        data = json.loads(text)
        lens = data["root"]["children"][1]  # L2, placed by a pose
        surface = lens["surfaces"][0]
        events = data["paths"][0]["events"]
        if change == "wavelength":
            data["wavelengths"][0]["um"] = 0.5
        elif change == "name":
            lens["name"] = "L9"
        elif change == "pose":
            del lens["pose"]
        elif change == "radius":
            surface["shape"]["base"]["radius"] = 50.0
        elif change == "extra key":
            surface["extra"] = 1
        elif change == "variant":
            surface["shape"]["base"]["type"] = "even_asphere"
        elif change == "interaction":
            surface["interaction"] = {"type": "absorber"}
        elif change == "element type":
            lens["type"] = "plate"
        elif change == "event kind":
            events[0]["kind"] = "reflect"
        else:
            del events[-1]
        with pytest.raises(AssertionError):
            check(data, system, change)


def test_keys_missing_in_the_reference_files() -> None:
    # No reference file sets fast_axis or retardance_waves, the event kinds ordinary and
    # extraordinary, the field type paraxial_image_height or the aperture type image_fnumber;
    # check them on a changed copy of the defaults system.
    data = json.loads(DEFAULTS_TEXT)
    retarder = data["root"]["children"][0]["surfaces"][6]["interaction"]
    retarder.update(fast_axis=[0.0, 1.0, 0.0], retardance_waves=0.5)
    data["paths"][0]["events"] = [{"surface": "S0", "kind": "ordinary"},
                                  {"surface": "S1", "kind": "extraordinary"}]
    data["fields"]["type"] = "paraxial_image_height"
    data["aperture"] = {"type": "image_fnumber", "value": 4.0}
    system = rt.System.from_json(json.dumps(data))
    check(data, system, "")
    lens = system.root.children[0]
    assert isinstance(lens, model.Element)
    interaction = lens.surfaces[6].interaction
    assert isinstance(interaction, model.IdealRetarder)
    assert interaction.fast_axis == [0.0, 1.0, 0.0] and interaction.retardance_waves == 0.5
    kinds = [e.kind for e in system.paths[0].events]
    assert kinds == [model.EventKind.ORDINARY, model.EventKind.EXTRAORDINARY]
    assert system.fields.type == model.FieldType.PARAXIAL_IMAGE_HEIGHT
    assert system.aperture.type == model.SystemApertureType.IMAGE_SPACE_F_NUMBER
    assert system.aperture.value.value == 4.0


def json_objects(value: Any, pointer: str = "") -> list[tuple[str, dict[str, Any]]]:
    """All JSON objects below value with their JSON pointers."""
    out: list[tuple[str, dict[str, Any]]] = []
    if isinstance(value, dict):
        out.append((pointer, value))
        for k, v in value.items():
            out += json_objects(v, f"{pointer}/{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            out += json_objects(v, f"{pointer}/{i}")
    return out


def test_defaults_system_has_no_optional_values() -> None:
    # The source of the defaults is only valid if every key the parser does not require is a
    # carrier of a later instance, never a value of a first instance. A key is optional if the
    # system still parses without it; the parser decides, not a list in this test.
    data = json.loads(DEFAULTS_TEXT)
    optional = []
    for pointer, obj in json_objects(data):
        for key in list(obj):
            value = obj.pop(key)
            try:
                rt.System.from_json(json.dumps(data))
                optional.append(f"{pointer}/{key}")
            except rt.ParseError:
                pass
            obj[key] = value
    s = "/root/children/0/surfaces"
    assert sorted(optional) == sorted([
        f"{s}/1/shape", f"{s}/1/shape/base", f"{s}/2/shape", f"{s}/2/shape/base",
        f"{s}/2/shape/terms", f"{s}/3/aperture", f"{s}/3/phases", f"{s}/4/interaction",
        f"{s}/5/interaction", f"{s}/6/interaction", f"{s}/7/interaction", f"{s}/8/interaction",
    ])
    # The carriers come after the first instances of their classes.
    assert DEFAULTS[model.Surface].id == "S0"
    assert DEFAULTS[model.ShapeStack].base == DEFAULTS[model.Plane]
    assert isinstance(DEFAULTS[model.Surface].interaction, model.Fresnel)
    assert DEFAULTS[model.Surface].aperture is None and DEFAULTS[model.Surface].phases == []


def test_merit_defaults_have_no_optional_values() -> None:
    # As above for MERIT_DEFAULTS (#162 B): removing any key of an entry makes the system
    # unreadable, so each entry carries only required keys and its class the parser's defaults.
    base = json.loads(DEFAULTS_TEXT)
    for section in ("operands", "generators"):
        for i, entry in enumerate(MERIT_DEFAULTS[section]):
            for key in entry:
                merit = json.loads(json.dumps(MERIT_DEFAULTS))
                merit[section][i].pop(key)
                with pytest.raises(rt.ParseError):
                    rt.System.from_json(json.dumps({**base, "optimization": merit}))


def test_every_variant_class_appears_in_the_reference_systems() -> None:
    seen = {type(o) for f in reference_files() for o in walk(rt.load(f))}
    assert set(VARIANT_CLASSES.values()) | set(OBSCURATION_CLASSES.values()) <= seen
    tour = {type(o) for o in walk(rt.load(REFERENCE_DIR / "m0" / "feature_tour.rtt.json"))}
    # feature_tour without an ideal lens (ADR 0031, #178); the line above covers r2/ideal_lens,
    # m8/hexagon_mirror the polygon apertures and m8/spider_telescope the obscurations
    # (ADR 0050), m8/zernike_mirror the Fringe term, m8/xy_mirror the XY polynomial and
    # m8/grid_sag_mirror the grid sag (ADR 0051), m4/chirped_grating the chirped grating
    # (ADR 0058).
    assert set(VARIANT_CLASSES.values()) - {model.IdealMirror, model.IdealLens,
                                             model.IdealCylinderLens,
                                             model.RegularPolygonAperture,
                                             model.PolygonAperture,
                                             model.ZernikeFringeSag,
                                             model.XyPolynomial,
                                             model.GridSag,
                                             model.ChirpedGrating} <= tour


def test_copies_are_read_only_and_not_constructible() -> None:
    instances = {type(o): o for f in reference_files() for o in walk(rt.load(f))}
    for cls in READ_ONLY_CLASSES:
        obj = instances[cls]
        for name in attributes(obj):
            with pytest.raises(AttributeError):
                setattr(obj, name, getattr(obj, name))
        with pytest.raises(TypeError):
            cls()
        with pytest.raises(TypeError):
            hash(obj)


def test_copies_hold_no_reference_to_the_system() -> None:
    system = rt.load(REFERENCE_DIR / "m2" / "cooke_triplet.rtt.json")
    count = sys.getrefcount(system)
    kept = [system.root, system.paths, system.fields, system.aperture, system.object_space,
            system.wavelengths]
    assert sys.getrefcount(system) == count  # copies, not views kept alive by the system
    assert len(kept) == 6


def test_copies_outlive_the_system() -> None:
    system = rt.load(REFERENCE_DIR / "m2" / "cooke_triplet.rtt.json")
    root, paths = system.root, system.paths
    pose = system.root.children[1].pose  # nested: its parents are temporaries
    expected = [c.name for c in root.children]
    del system
    gc.collect()
    assert [c.name for c in root.children] == expected
    assert paths[0].name == "main"
    assert pose.position[2].value == 10.691


def test_field_points_are_copies() -> None:
    # Field is mutable (since before ADR 0024); FieldSet.points must hand out copies so that
    # the FieldSet and the System stay unchanged.
    system = rt.load(REFERENCE_DIR / "m2" / "cooke_triplet.rtt.json")
    fields = system.fields
    point = fields.points[0]
    point.x = 99.0
    fields.points.append(rt.Field(1.0, 2.0))
    assert fields.points[0].x == 0.0 and len(fields.points) == 3
    assert system.fields == fields


def test_each_access_is_an_independent_equal_copy() -> None:
    system = rt.load(REFERENCE_DIR / "m0" / "feature_tour.rtt.json")
    a, b = system.root, system.root
    assert a is not b
    assert a == b
    assert a.children[0] != a.children[1]
    system.name = "renamed"  # changing the system does not touch a copy taken before
    assert a == b
    assert system.fields == rt.load(REFERENCE_DIR / "m0" / "feature_tour.rtt.json").fields


def element(file: str, name: str) -> model.Element:
    found = [n for n in rt.load(REFERENCE_DIR / file).root.children if n.name == name]
    assert len(found) == 1 and isinstance(found[0], model.Element)
    return found[0]


def test_element_segment_material() -> None:
    achromat = element("m2/achromat.rtt.json", "L1")
    assert achromat.segment_materials == ["SCHOTT:N-BK7", "SCHOTT:F2"]
    assert achromat.segment_material(0) == "SCHOTT:N-BK7"
    assert achromat.segment_material(1) == "SCHOTT:F2"
    assert achromat.segment_material(2) is None  # no third segment
    singlet = element("m0/singlet.rtt.json", "L1")
    assert singlet.segment_material(0) == singlet.material == "SCHOTT:N-BK7"
    assert singlet.segment_material(1) is None


def test_crystal_optic_axis_and_diffraction_efficiency() -> None:
    # Schema 0.3 (ADR 0025, ADR 0026); no reference system has them yet (crystals compile from
    # #131 on), so they are checked on a changed copy of the defaults system.
    data = json.loads(DEFAULTS_TEXT)
    lens = data["root"]["children"][0]
    # The ideal lenses are schema 0.5 (ADR 0031): a 0.3 file must not have them.
    ideal = {"ideal_lens", "ideal_cylinder_lens"}
    kept = [s for s in lens["surfaces"] if s.get("interaction", {}).get("type") not in ideal]
    assert len(lens["surfaces"]) - len(kept) == 2
    lens["surfaces"] = kept
    data["schema_version"] = "0.3.0"
    lens["material"] = {"ordinary": "BIREFRINGENT:CALCITE",
                        "extraordinary": "BIREFRINGENT:CALCITE-E"}
    lens["optic_axis"] = [0.0, 1.0, 1.0]
    lens["surfaces"][3]["diffraction_efficiency"] = [{"order": 1, "efficiency": 0.8},
                                                     {"order": -1, "efficiency": 0.1}]
    system = rt.System.from_json(json.dumps(data))
    element = system.root.children[0]
    assert isinstance(element, model.Element)
    assert element.material is None and element.segment_materials == []
    crystal = element.crystal
    assert isinstance(crystal, model.CrystalMaterial)
    assert (crystal.ordinary, crystal.extraordinary) == ("BIREFRINGENT:CALCITE",
                                                         "BIREFRINGENT:CALCITE-E")
    assert element.optic_axis == [0.0, 1.0, 1.0]
    assert element.segment_material(0) is None  # no isotropic material
    efficiency = element.surfaces[3].diffraction_efficiency
    assert efficiency is not None
    assert [(e.order, e.efficiency) for e in efficiency] == [(1, 0.8), (-1, 0.1)]
    # Defaults: no crystal, no axis, no efficiency list.
    assert DEFAULTS[model.Element].crystal is None
    assert DEFAULTS[model.Element].optic_axis is None
    assert DEFAULTS[model.Surface].diffraction_efficiency is None
    for obj in (crystal, efficiency[0]):
        for name in attributes(obj):
            with pytest.raises(AttributeError):
                setattr(obj, name, getattr(obj, name))
        with pytest.raises(TypeError):
            type(obj)()
        with pytest.raises(TypeError):
            hash(obj)


def test_surface_scatter() -> None:
    # Schema 0.16 (ADR 0060, point 1): the reference system m9/plate_scatter has Lambert, Gauss
    # and ABg with both targets; a table and the defaults on a changed copy of the defaults system.
    plate = element("m9/plate_scatter.rtt.json", "P")
    first, second = (s.scatter for s in plate.surfaces)
    assert first is not None and second is not None
    assert isinstance(first.reflect, model.LambertScatter) and first.reflect.rho == 0.01
    assert isinstance(first.transmit, model.GaussScatter)
    assert (first.transmit.tis, first.transmit.sigma) == (0.02, 0.05)
    assert isinstance(first.target, model.ScatterTargetSphere)
    assert (first.target.centre, first.target.radius) == ([0.0, 0.0, 106.363], 20.0)
    assert first.q == 0.5
    assert second.reflect is None and isinstance(second.transmit, model.AbgScatter)
    assert (second.transmit.a, second.transmit.b, second.transmit.g) == (0.001, 0.0001, 2.0)
    assert isinstance(second.target, model.ScatterTargetElement)
    assert (second.target.element, second.q) == ("image", 0.3)
    section = rt.load(REFERENCE_DIR / "m9" / "plate_scatter.rtt.json").nonsequential
    assert section is not None
    assert (section.scatter_rays, section.roulette_threshold) == (4, 1e-3)
    # defaults: no scattering, one sample per branch, no roulette
    assert DEFAULTS[model.Surface].scatter is None
    assert (DEFAULTS[model.Nonsequential].scatter_rays,
            DEFAULTS[model.Nonsequential].roulette_threshold) == (1, None)
    empty = DEFAULTS[model.SurfaceScatter]
    assert (empty.reflect, empty.transmit, empty.target, empty.q) == (None, None, None, None)
    data = json.loads(DEFAULTS_TEXT)
    data["root"]["children"][0]["surfaces"][1]["scatter"] = {
        "reflect": {"type": "table", "name": "BSDF:ground_glass"}}
    lens = rt.System.from_json(json.dumps(data)).root.children[0]
    assert isinstance(lens, model.Element)
    surface = lens.surfaces[1]
    assert surface.scatter is not None
    table = surface.scatter.reflect
    assert isinstance(table, model.TableScatter) and table.name == "BSDF:ground_glass"
    for obj in (table, first, first.reflect, first.target, second.target):
        for name in attributes(obj):
            with pytest.raises(AttributeError):
                setattr(obj, name, getattr(obj, name))
        with pytest.raises(TypeError):
            type(obj)()
        with pytest.raises(TypeError):
            hash(obj)


def test_volume_scatter() -> None:
    # Schema 0.18 (ADR 0062, point 1): the reference system m9/volume_diffuser has volume
    # scattering at its plate body and at its mesh; the typed tree matches the file in
    # test_typed_tree_matches_the_file, here the values and the content guard.
    section = rt.load(REFERENCE_DIR / "m9" / "volume_diffuser.rtt.json").nonsequential
    assert section is not None
    body = section.bodies[0].volume_scatter
    assert body is not None and body.mu_s == 0.5
    assert isinstance(body.phase, model.HenyeyGreenstein) and body.phase.g == 0.8
    mesh = section.meshes[0].volume_scatter
    assert mesh is not None and mesh.mu_s == 0.2
    assert isinstance(mesh.phase, model.HenyeyGreenstein) and mesh.phase.g == -0.3
    assert body != mesh
    # defaults: no volume scattering
    assert DEFAULTS[model.NonseqBody].volume_scatter is None
    assert DEFAULTS[model.NonseqMesh].volume_scatter is None
    for obj in (body, body.phase):
        for name in attributes(obj):
            with pytest.raises(AttributeError):
                setattr(obj, name, getattr(obj, name))
        with pytest.raises(TypeError):
            type(obj)()
        with pytest.raises(TypeError):
            hash(obj)


def test_wavelength_equality_and_hash() -> None:
    first = rt.load(REFERENCE_DIR / "m0" / "singlet.rtt.json").wavelengths
    second = rt.load(REFERENCE_DIR / "m0" / "singlet.rtt.json").wavelengths
    assert first == second and first[0] is not second[0]
    assert first[0] != first[1]
    assert {hash(w) for w in first} == {hash(w) for w in second}
    assert len(set(first) | set(second)) == len(first)


def test_object_space_attribute() -> None:
    # ADR 0024 addendum: "object" would shadow the builtin in the stubs (mypy valid-type).
    tour = rt.load(REFERENCE_DIR / "m0" / "feature_tour.rtt.json")
    assert not tour.object_space.at_infinity
    assert tour.object_space.distance.value == 250.0
    assert tour.object_space.distance.variable
    assert not hasattr(tour, "object")
