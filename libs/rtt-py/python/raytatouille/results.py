"""Result format raytatouille-result (ADR 0023): results as data and as JSON.

Every result object has ``to_dict()`` and ``to_json()``; ``load_json`` reads the JSON back.
The round trip gives the data, not the objects: ``load_json(r.to_json()).data`` equals
``r.to_dict()`` bit for bit (arrays with dtype and shape, floats including NaN and -0.0).

JSON text::

    {"format": "raytatouille-result", "schema_version": "0.1.0", "type": "SpotDiagram",
     "data": {...}}

Values in ``data``:

- numbers, strings, booleans and null as in JSON; floats in the shortest representation that
  reads back to the same double; enums as their names (e.g. "MISSED");
- a NumPy array as {"dtype": "float64", "shape": [n, ...], "values": [...]} with the values
  in C order; NaN and +-infinity in float arrays as the strings "NaN", "Infinity",
  "-Infinity"; complex values as [re, im];
- a float scalar NaN or +-infinity as {"float": "NaN"} (a plain string stays a string);
- a complex scalar as {"complex": [re, im]};
- nested results (e.g. the chief ray Point2) as objects with their attributes.

The JSON schema is schema/raytatouille-result.schema.json; this module is the reference.

Example::

    import raytatouille as rt

    spot = rt.analysis.spot(system, field=1)
    text = spot.to_json()
    data = rt.results.load_json(text).data   # dict with NumPy arrays
"""

from __future__ import annotations

import dataclasses
import enum
import json
import math
import re
from typing import Any, NamedTuple

import numpy as np

__all__ = [
    "FORMAT",
    "SCHEMA_VERSION",
    "TYPES",
    "Result",
    "encode_json",
    "load_json",
    "to_dict",
    "to_json",
]

FORMAT = "raytatouille-result"
SCHEMA_VERSION = "0.1.32"  # 0.1.1: LoadWarning (#71); 0.1.2: Prescription (#84);
# 0.1.3: status Evanescent, status arrays one entry longer (#127); 0.1.4: PathTransmission,
# PathOplDifference, GhostRanking (#133); 0.1.5: RayBatch wave_x/y/z, mode_index (#134);
# 0.1.6: RaytraceReport, SystemReport, DimensionReport (#177);
# 0.1.7: OptimResult, MeritEvaluation (#169)
# 0.1.8: OpdPupilPoints, PupilCells, PupilFunction, ZernikeFit (#209)
# 0.1.9: RayBatch q, RayPaths polarization, prt, q (#207)
# 0.1.10: Interferogram (#210)
# 0.1.11: JonesPupil (#208)
# 0.1.12: Psf, ThroughFocus, Mtf, EncircledEnergy; PupilCells obscuration, inner_rim,
# PupilFunction obscuration (#209 P1b, #229 C)
# 0.1.13: StokesPupil (#211)
# 0.1.14: PupilFunction mapping_limit (#286)
# 0.1.15: ToleranceItems, ToleranceSensitivity (#261)
# 0.1.16: MonteCarloResult (#261)
# 0.1.17: SurfaceLayout curvature_x, conic_constant_x; shapes biconic, toroid, cylinder (#315)
# 0.1.18: SurfaceLayout normalization_radius, axicon_angle_deg; shapes odd_asphere, axicon (#314)
# 0.1.19: IrradianceMap (#379)
# 0.1.20: SurfaceLayout, CompiledElement, DimensionSegments active (#380)
# 0.1.21: SurfaceLayout aperture_vertices; apertures regular_polygon, polygon (#320)
# 0.1.22: SurfaceLayout obscurations (#320)
# 0.1.23: SurfaceLayout terms; ToleranceItem term (#316)
# 0.1.24: FirstOrder folds, image_space (UnfoldedFrame) (#357)
# 0.1.25: OperandValue constraint (#196)
# 0.1.26: NonseqResult (#450)
# 0.1.27: DebyePsf, FieldReference (#469)
# 0.1.28: FieldPlan (#471)
# 0.1.29: SystemField with GridlessField and LogEntry (#473); 0.1.30: NonseqBalance roulette,
# target, scattered, NonseqRayPath scattered, PathEnd ROULETTE (#459)
# 0.1.31: NonseqFaces mesh, FaceKind MESH (#460)
# 0.1.32: NonseqResult volume_bodies, NonseqBalance volume_scattered, path step VOLUME_SCATTER
# (#494)
_VERSION = re.compile(r"0\.1\.[0-9]+")

# Attributes per bound class (raytatouille._core), in output order. "name=method()" calls a
# method, "name=attribute" writes another attribute under name (yield_ as "yield", #261).
# Top-level types are listed in TYPES; the others only appear nested.
_RAY_BATCH = ("pos_x", "pos_y", "pos_z", "dir_x", "dir_y", "dir_z", "wl", "opl", "weight",
              "field", "pupil_x", "pupil_y", "last_surface", "status", "prt=prt_matrices()",
              "q=q_matrices()", "wave_x", "wave_y", "wave_z", "mode_index")
# Keys that an existing type gained in a later schema version (ADR 0023, addenda #134, #207):
# files of an older version may lack them; load_json fills them as the type's reading rule says.
# Per type: (minor version that added them, keys), oldest first.
_ADDED: dict[str, tuple[tuple[int, tuple[str, ...]], ...]] = {
    "RayBatch": ((5, ("wave_x", "wave_y", "wave_z", "mode_index")),  # 0.1.5 (#134)
                 (9, ("q",))),  # 0.1.9 (#207)
    "RayPaths": ((9, ("polarization", "prt", "q")),),  # 0.1.9 (#207)
    "PupilCells": ((12, ("obscuration", "inner_rim")),),  # 0.1.12 (#229 C, Python #209 P1b)
    "PupilFunction": ((12, ("obscuration",)),  # 0.1.12 (#229 C, Python #209 P1b)
                      (14, ("mapping_limit",))),  # 0.1.14 (#286)
    "SurfaceLayout": ((17, ("curvature_x", "conic_constant_x")),  # 0.1.17 (#315)
                      (18, ("normalization_radius", "axicon_angle_deg")),  # 0.1.18 (#314)
                      (20, ("active",)),  # 0.1.20 (#380)
                      (21, ("aperture_vertices",)),  # 0.1.21 (#320)
                      (22, ("obscurations",)),  # 0.1.22 (#320)
                      (23, ("terms",))),  # 0.1.23 (#316)
    "CompiledElement": ((20, ("active",)),),  # 0.1.20 (#380)
    "FirstOrder": ((24, ("folds", "image_space")),),  # 0.1.24 (#357)
    "NonseqResult": ((32, ("volume_bodies",)),),  # 0.1.32 (#494); the rule is in load_json
}
_FIELDS: dict[str, tuple[str, ...]] = {
    # analysis
    "Point2": ("x", "y"),
    "Points2": ("x", "y"),
    "RayLosses": ("launched", "by_status", "worst_surface", "worst_surface_count"),
    "SpotStatistics": ("centroid", "rms_centroid", "rms_chief", "geo_centroid", "geo_chief"),
    "SpotDiagram": ("field", "wavelength", "image_surface", "chief", "stats", "rays_launched",
                    "rays_arrived", "vignetted_fraction", "losses", "warnings", "x", "y",
                    "wavelengths", "weight"),
    "FanPoints": ("p", "ex", "ey", "status"),
    "RayFan": ("field", "wavelength", "image_surface", "chief", "tangential", "sagittal",
               "losses", "warnings"),
    "ReferenceSphere": ("centre", "radius"),
    "OpdPoints": ("px", "py", "w", "status"),
    "OpdMap": ("field", "wavelength", "sphere", "points", "rms", "pv", "arrived", "vignetted",
               "losses", "warnings"),
    "OpdFan": ("field", "wavelength", "sphere", "tangential", "sagittal", "losses", "warnings"),
    # pupil function and Zernike fit (ADR 0032; #202, #203, Python #209). PupilFunction without
    # its end states (internal, for refocus).
    "OpdPupilPoints": ("field", "wavelength", "sphere", "points", "losses", "warnings"),
    "PupilCells": ("grid", "fraction", "px", "py", "obscuration", "inner_rim"),
    "PupilMapping": ("m", "s0", "centre", "e_x", "e_y", "d_c", "delta_max", "delta_rms"),
    "PupilFunction": ("path", "field", "wavelength", "wavelength_um", "reference_wavelength_um",
                      "grid", "focus_shift", "apodization", "lost_warning_fraction",
                      "mapping_warning", "sphere", "fraction", "px", "py", "amplitude", "w",
                      "status", "prt", "mapping", "arrived_fraction", "losses", "warnings",
                      "obscuration", "mapping_limit"),
    "ZernikeFit": ("path", "field", "wavelength", "wavelength_um", "reference_wavelength_um",
                   "coefficients", "residual_rms", "sigma", "sigma_bf", "strehl", "cells",
                   "arrived_fraction", "warnings"),
    # Jones pupil (ADR 0034, points 5, 6 and 8; #208)
    "JonesPupil": ("path", "field", "wavelength", "wavelength_um", "reference_wavelength_um",
                   "basis", "remove_global_phase", "field_amplitude", "global_phase", "x_in",
                   "y_in", "k_in", "x_out", "y_out", "k_out", "sphere", "px", "py", "status",
                   "w", "j", "transmission", "diattenuation", "diattenuation_orientation",
                   "diattenuation_ellipticity", "retardance", "retardance_orientation",
                   "retardance_ellipticity", "losses", "warnings"),
    # diffraction (ADR 0033; #205, #206, Python #209 P1b)
    "PsfPeak": ("value", "k1", "k2", "x", "y"),
    "PsfWavelengths": ("wavelength", "weight", "energy", "length", "outside_field"),
    "DebyePsf": ("field", "strehl", "z_image", "exit_z", "sin_max", "fresnel_number",
                 "warnings"),
    "FieldPlan": ("method", "reason", "situation", "budget", "predicted_error=predicted_error()",
                  "parameters", "warnings"),
    "Situation": ("fresnel_min", "fresnel_max", "edge_ratio", "target_fresnel", "fresnel_number",
                  "fft_samples", "sft_samples", "interface", "curvature_radius_mm",
                  "wavelength_mm"),
    "GriddedField": ("step", "n", "values", "curvature", "lattice", "wavelength_um",
                     "refractive_index", "domain"),
    # hybrid field tracing (#473): SystemField without front and back (RayField, intermediate
    # results; decision on #473)
    "GridlessField": ("points", "phase", "gradient", "hessian", "amplitude", "status",
                      "wavelength_um", "refractive_index", "domain"),
    "LogEntry": ("op", "metrics", "warnings"),
    "SystemField": ("field", "rays", "edge_ratio", "plan", "log", "warnings"),
    "Psf": ("field", "grid", "length", "centre", "e_x", "e_y", "lattice", "intensity", "strehl",
            "peak", "edge_energy_deficit", "polychromatic_scale_error", "wavelengths", "losses",
            "warnings"),
    "ThroughFocus": ("field", "wavelength", "shifts", "strehl", "arrived_fraction", "losses",
                     "warnings"),
    "MtfCurve": ("direction", "frequency", "modulation", "otf"),
    "Mtf": ("field", "grid", "centre", "e_x", "e_y", "tangential", "sagittal", "frequency_matrix",
            "map", "otf_map", "edge_energy_deficit", "wavelengths", "losses", "warnings"),
    "EncircledEnergy": ("field", "grid", "centre", "e_x", "e_y", "offset", "radii", "energy",
                        "radius_max", "edge_energy_deficit", "wavelengths", "losses", "warnings"),
    "StokesPupil": ("path", "field", "wavelength", "wavelength_um", "e1", "e2", "x_in", "y_in",
                    "x_out", "y_out", "px", "py", "status", "s0", "s1", "s2", "s3",
                    "orientation", "ellipticity", "warnings"),
    "Foci": ("wavelength", "paraxial_z", "real_z"),
    "LongitudinalColour": ("pair", "foci", "paraxial", "real"),
    "LateralColour": ("field", "chief", "offset"),
    "DistortionPoint": ("fraction", "field", "real_height", "paraxial_height", "percent"),
    "DistortionSweep": ("fraction", "field_x", "field_y", "real_height", "paraxial_height",
                        "percent"),
    "FieldCurvaturePoint": ("fraction", "field", "tangential", "sagittal", "astigmatism"),
    "FieldCurvatureSweep": ("fraction", "field_x", "field_y", "tangential", "sagittal",
                            "astigmatism"),
    # path evaluation and ghosts (#122 to #124, Python #133)
    "PathRays": ("px", "py", "weight", "status"),
    "PathTransmission": ("path", "image_surface", "rays", "rays_launched", "rays_arrived", "mean",
                         "min", "max", "losses", "warnings"),
    "OplDifferencePoints": ("px", "py", "delta", "status"),
    "PathOplDifference": ("path_a", "path_b", "image_surface", "points", "chief", "losses_a",
                          "losses_b", "warnings"),
    # interferogram (#210)
    "InterferogramPoints": ("px", "py", "x", "y", "delta", "waves", "phase", "fringe",
                            "intensity", "shear", "arrival", "status_a", "status_b"),
    "Interferogram": ("path_a", "path_b", "image_surface", "points", "max_shear", "losses_a",
                      "losses_b", "warnings"),
    # irradiance map (#379)
    "IrradianceLosses": ("count", "weight"),
    "IrradianceMap": ("nx", "ny", "values", "x_edges", "y_edges", "surface", "surface_id",
                      "pointer", "to_global", "events", "rays_counted", "weight_counted",
                      "outside_grid", "vignetted", "not_reached"),
    # non-sequential trace (ADR 0057, point 10; Nachtrag PR 6, #450)
    "NonseqFaces": ("kind", "surface", "surface_id", "element", "segment", "mesh"),
    "NonseqDetectorField": ("name", "kind", "value", "hits", "weights", "cell_size", "row_edges",
                            "col_edges"),
    "NonseqBalance": ("source", "detected", "absorbed", "volume", "escaped", "cut",
                      "not_modelled", "roulette", "target", "passed", "scattered",
                      "volume_scattered"),
    "NonseqRayPath": ("faces", "kinds", "orders", "scattered", "rays", "power", "share"),
    "NonseqPathEndpoint": ("end", "face", "power", "rays", "paths"),
    "NonseqPathReport": ("source", "endpoints"),
    "NonseqResult": ("sources", "wavelengths_um", "faces", "volume_bodies", "detectors", "balance",
                     "paths", "rays", "events", "cancelled"),
    "GhostEntries": ("path", "surface_j", "surface_i", "power", "relative_power", "rms_radius",
                     "rays_arrived", "relative_irradiance", "focus_offset",
                     "paraxial_blur_radius", "losses"),
    "GhostRanking": ("base", "field", "wavelength", "base_power", "base_rms_radius",
                     "resolution_radius", "entries", "warnings"),
    # reports (#177)
    "RaytraceRows": ("ray", "slot", "surface", "x", "y", "z", "dx", "dy", "dz", "local_x",
                     "local_y", "local_z", "local_dx", "local_dy", "local_dz", "opl", "weight",
                     "status"),
    "RaytraceReport": ("path", "rows", "rays", "slots"),
    "SystemReport": ("path", "wavelength", "wavelengths_um", "reference_wavelength",
                     "field_count", "surface_count", "event_count", "stop", "prescription",
                     "warnings"),
    "DimensionSegments": ("element", "first_surface", "coaxial", "centre_thickness",
                          "semi_diameter_first", "semi_diameter_second", "aperture_first",
                          "aperture_second", "edge_thickness", "diameter", "active"),
    "DimensionReport": ("segments",),
    # optimization (#169); OptimResult.system is not data (ADR 0023, addendum #169)
    "OptimIterations": ("k", "phi", "mu", "rho", "step_norm", "accepted", "evaluations"),
    "OperandValue": ("pointer", "value", "target", "weight", "contribution", "constraint"),
    "GeneratorValue": ("pointer", "rms", "weight", "contribution", "rays_launched",
                       "rays_lost"),
    "VariableValue": ("pointer", "row", "configuration", "start", "end", "changed", "at_bound"),
    "OptimResult": ("status", "patch", "history", "operands", "generators", "variables",
                    "diagnostics", "iterations", "evaluations", "failed_evaluations"),
    "GeneratorStats": ("rays_launched", "rays_lost", "mean_square", "undefined"),
    "MeritEvaluation": ("values", "residuals", "undefined", "warnings", "generators"),
    # paraxial
    "ChromaticPair": ("first", "second"),
    "Pupil": ("z", "diameter"),
    "FirstOrder": ("object_index", "image_index", "image_direction", "power", "efl",
                   "front_focal_length", "rear_focal_length", "ffl", "bfl", "front_focal_z",
                   "rear_focal_z", "front_principal_z", "rear_principal_z", "image_z",
                   "lateral_magnification", "angular_magnification", "entrance_pupil",
                   "exit_pupil", "folds", "image_space"),
    "UnfoldedFrame": ("linear", "offset"),
    "SeidelTerms": ("s1", "s2", "s3", "s4", "s5", "c_l", "c_t"),
    "RayStart": ("z", "y", "u"),
    "SeidelSurfaces": ("surface", "y", "y_bar", "a", "a_bar", "lagrange", "s1", "s2", "s3",
                       "s4", "s5", "c_l", "c_t"),
    "Seidel": ("surfaces", "sum", "lagrange", "marginal", "chief", "chromatic"),
    "PrescriptionSurfaces": ("surface", "z", "n", "y", "u", "i", "y_bar", "u_bar", "i_bar",
                             "lagrange"),
    "Prescription": ("surfaces", "total_track", "object_distance", "paraxial_working_f_number",
                     "paraxial_image_na", "lagrange_invariant", "marginal_start", "chief_start",
                     "first_order"),
    # trace
    "TraceStats": ("rays",),
    "RayBatch": _RAY_BATCH,
    "RayPaths": ("slots", "n_events", "ray_count", "ray_indices", "event_surfaces", "position",
                 "direction", "opl", "weight", "status", "count", "lost_at", "polarization",
                 "prt", "q"),
    # layout (#81)
    "CompiledElement": ("name", "first_surface", "surface_count", "media", "segmented", "active"),
    # model
    "Field": ("x", "y", "weight"),
    "Diagnostic": ("severity", "code", "location", "message"),
    # material (#71)
    "LoadWarning": ("code", "file", "line", "message"),
    # tolerancing (#261): one anchor of surface, node, parameter is set, the others are None
    "ToleranceItem": ("id", "surface", "node", "parameter", "param", "segment", "term", "kind",
                      "limit", "distribution"),
    "ItemOrigin": ("source", "index"),
    "ClassTolerance": ("id", "surface", "node", "segment", "kind", "level", "tolerance_class",
                       "value_override", "replaced_by", "skip"),
    "OverrideStatus": ("index", "effect", "skip"),
    "ClassTolerances": ("items", "value_overrides"),
    "ToleranceItems": ("items", "origins", "classes"),
    # sensitivity (#261, T4 #258); names and order as in rtt/tolerance/sensitivity.hpp
    "CriterionValue": ("value", "reason", "satisfied"),
    "CompensatorValue": ("start", "end", "at_bound", "infeasible"),
    "TrialResult": ("status", "reason", "criteria", "compensators", "lm_status", "mu",
                    "lm_iterations", "warnings"),
    "ItemContribution": ("plus", "minus", "excluded", "worst", "delta", "shift", "q"),
    "InverseSensitivity": ("allowance", "note", "share", "limits", "unlimited"),
    "CriterionSensitivity": ("id", "kind", "nominal", "nominal_reason", "items", "excluded",
                             "complete", "rss", "predicted_sigma", "predicted_mean_square",
                             "inverse"),
    "Confirmation": ("limits", "plus", "minus", "criteria"),
    "ItemTrials": ("item", "sigma_ratio", "plus", "minus"),
    "ToleranceSensitivity": ("nominal", "items", "criteria", "limits", "confirmation", "warnings",
                             "expansion", "status"),
    # Monte Carlo (#261, T5 #259); names as in rtt/tolerance/monte_carlo.hpp, yield_ as "yield"
    "Yield": ("good", "total", "fraction", "lower", "upper"),
    "Percentile": ("p", "rank", "value"),
    "CriterionStatistics": ("id", "with_value", "without_value", "count", "mean",
                            "standard_deviation", "min", "max", "percentiles", "yield=yield_",
                            "note"),
    "TrialTable": ("trial", "values", "status", "good", "criteria", "satisfied",
                   "compensator_start", "compensator_end", "at_bound", "infeasible", "lm_status",
                   "mu", "lm_iterations", "reason"),
    "MonteCarloResult": ("seed", "requested", "nominal", "items", "criteria", "yield=yield_",
                         "trials", "warnings", "expansion", "status"),
}

#: Types that to_json writes and load_json accepts as "type".
TYPES: tuple[str, ...] = (
    "SpotDiagram", "RayFan", "OpdMap", "OpdFan", "OpdPupilPoints", "PupilCells", "PupilFunction",
    "ZernikeFit", "JonesPupil", "StokesPupil", "Psf", "ThroughFocus", "Mtf", "EncircledEnergy",
    "LongitudinalColour", "LateralColour",
    "DistortionSweep", "DistortionPoint", "FieldCurvatureSweep", "FieldCurvaturePoint",
    "PathTransmission", "PathOplDifference", "Interferogram", "GhostRanking", "IrradianceMap",
    "NonseqResult", "DebyePsf", "FieldReference", "FieldPlan", "SystemField",
    "RaytraceReport", "SystemReport", "DimensionReport",
    "OptimResult", "MeritEvaluation", "ToleranceItems", "ToleranceSensitivity",
    "MonteCarloResult",
    "FirstOrder", "Seidel", "Prescription", "TraceStats", "RayBatch", "RayPaths",
    "Diattenuation", "Diattenuations", "Retardance", "Retardances",
    "GlassInfo", "GlassMap", "SurfaceLayout", "CompiledElement", "Diagnostic", "LoadWarning",
)

_DTYPES = frozenset({"bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32",
                     "uint64", "float32", "float64", "complex64", "complex128"})
_SPECIAL = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}


class Result(NamedTuple):
    """A result read by load_json."""

    type: str
    schema_version: str
    data: dict[str, Any]


# ------------------------------------------------------------------------------ to_dict ---

def _value(v: Any) -> Any:
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, enum.Enum):  # before int: nanobind enums may be int subclasses
        return v.name
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    if isinstance(v, (complex, np.complexfloating)):
        return complex(v)
    if isinstance(v, np.ndarray):
        return np.array(v, copy=True, order="C")
    if isinstance(v, tuple) and hasattr(v, "_fields"):  # NamedTuple
        return {f: _value(getattr(v, f)) for f in v._fields}
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return {f.name: _value(getattr(v, f.name)) for f in dataclasses.fields(v)}
    fields = _FIELDS.get(type(v).__name__)
    if fields is not None:
        out: dict[str, Any] = {}
        for spec in fields:
            key, _, method = spec.partition("=")
            if method.endswith("()"):  # "name=method()" calls a method
                raw = getattr(v, method[:-2])()
            else:  # "name=attribute" reads another attribute (e.g. yield_, a Python keyword)
                raw = getattr(v, method or key)
            out[key] = _value(raw)
        return out
    if isinstance(v, (list, tuple)):
        return [_value(x) for x in v]
    if isinstance(v, dict) and all(isinstance(k, str) for k in v):  # e.g. aperture parameters
        return {k: _value(x) for k, x in v.items()}
    raise TypeError(f"results: cannot convert {type(v).__name__}")


def to_dict(result: Any) -> dict[str, Any]:
    """The data of `result` (one of TYPES) as plain Python values; see the module docstring.

    Raises TypeError for an object that is not a result.
    """
    name = type(result).__name__
    if name not in TYPES:
        raise TypeError(f"results: {name} is not a result type ({', '.join(TYPES)})")
    data = _value(result)
    assert isinstance(data, dict)
    return data


# -------------------------------------------------------------------------------- JSON ---

def _float_item(x: float) -> float | str:
    if math.isfinite(x):
        return x
    return "NaN" if math.isnan(x) else ("Infinity" if x > 0 else "-Infinity")


def _encode(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _encode(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_encode(x) for x in v]
    if isinstance(v, np.ndarray):
        dtype = str(v.dtype)
        if dtype not in _DTYPES:
            raise ValueError(f"results: arrays of dtype {dtype} cannot be written "
                             f"({', '.join(sorted(_DTYPES))})")
        flat = v.ravel(order="C").tolist()
        if v.dtype.kind == "f":
            values: list[Any] = [_float_item(x) for x in flat]
        elif v.dtype.kind == "c":
            values = [[_float_item(z.real), _float_item(z.imag)] for z in flat]
        else:
            values = flat
        return {"dtype": dtype, "shape": list(v.shape), "values": values}
    if isinstance(v, float):
        return v if math.isfinite(v) else {"float": _float_item(v)}
    if isinstance(v, complex):
        return {"complex": [_float_item(v.real), _float_item(v.imag)]}
    return v


def encode_json(type_name: str, data: dict[str, Any], indent: int | None = None) -> str:
    """JSON text of `data` (as to_dict gives it) under the result type `type_name`.

    Raises ValueError for an unknown type or an array of a dtype outside the format.
    """
    if type_name not in TYPES:
        raise ValueError(f"results: unknown result type '{type_name}'")
    envelope = {"format": FORMAT, "schema_version": SCHEMA_VERSION, "type": type_name,
                "data": _encode(data)}
    return json.dumps(envelope, allow_nan=False, indent=indent, ensure_ascii=False)


def to_json(result: Any, indent: int | None = None) -> str:
    """`result` (one of TYPES) as JSON text in the format raytatouille-result."""
    return encode_json(type(result).__name__, to_dict(result), indent)


def _required(type_name: str) -> list[str]:
    """Keys that `data` of `type_name` must have (as written by to_dict)."""
    fields = _FIELDS.get(type_name)
    if fields is not None:
        return [spec.partition("=")[0] for spec in fields]
    from . import field, layout, materials, polar  # here: they import this module

    cls: Any = {"FieldReference": field.FieldReference,
                "Diattenuation": polar.Diattenuation, "Diattenuations": polar.Diattenuations,
                "Retardance": polar.Retardance, "Retardances": polar.Retardances,
                "GlassMap": materials.GlassMap, "GlassInfo": materials.GlassInfo,
                "SurfaceLayout": layout.SurfaceLayout}[type_name]
    if dataclasses.is_dataclass(cls):
        return [f.name for f in dataclasses.fields(cls)]
    return list(cls._fields)


def _number(x: Any, where: str) -> float:
    if isinstance(x, str):
        if x not in _SPECIAL:
            raise ValueError(f"results: {where}: '{x}' is not a number, NaN or (-)Infinity")
        return _SPECIAL[x]
    if type(x) not in (int, float):  # bool is no number here
        raise ValueError(f"results: {where}: {x!r} is not a number")
    try:
        value = float(x)
    except OverflowError:  # an integer beyond the double range
        raise ValueError(f"results: {where}: {x} is not a finite double") from None
    if not math.isfinite(value):  # e.g. 1e400, which JSON reads as infinity
        raise ValueError(f"results: {where}: {x!r} is not finite; write \"Infinity\" (ADR 0023)")
    return value


def _integer(x: Any, dtype: str, where: str) -> int:
    info = np.iinfo(dtype)
    if type(x) is not int or not info.min <= x <= info.max:
        raise ValueError(f"results: {where}: {x!r} is not a {dtype} value")
    return x


def _array(v: dict[str, Any], where: str) -> np.ndarray[Any, Any]:
    dtype, shape, values = v["dtype"], v["shape"], v["values"]
    if not isinstance(dtype, str) or dtype not in _DTYPES:
        raise ValueError(f"results: {where}: unsupported dtype {dtype!r}")
    if (not isinstance(shape, list) or not all(type(n) is int and n >= 0 for n in shape)
            or not isinstance(values, list)):
        raise ValueError(f"results: {where}: shape must be a list of sizes, values a list")
    if len(values) != math.prod(shape):
        raise ValueError(f"results: {where}: {len(values)} values for shape {shape}")
    kind = np.dtype(dtype).kind
    if kind == "f":
        items: list[Any] = [_number(x, where) for x in values]
    elif kind == "c":
        if not all(isinstance(z, list) and len(z) == 2 for z in values):
            raise ValueError(f"results: {where}: complex values must be [re, im]")
        items = [complex(_number(z[0], where), _number(z[1], where)) for z in values]
    elif kind == "b":
        if not all(type(x) is bool for x in values):
            raise ValueError(f"results: {where}: bool values must be true or false")
        items = values
    else:
        items = [_integer(x, dtype, where) for x in values]
    return np.array(items, dtype=dtype).reshape(shape)


def _decode(v: Any, where: str) -> Any:
    if isinstance(v, dict):
        keys = set(v)
        if keys & {"dtype", "float", "complex"}:  # reserved keys: only the exact encodings
            if keys == {"dtype", "shape", "values"}:
                return _array(v, where)
            if keys == {"float"}:
                if not isinstance(v["float"], str) or v["float"] not in _SPECIAL:
                    raise ValueError(f"results: {where}: float must be NaN, Infinity or "
                                     "-Infinity")
                return _SPECIAL[v["float"]]
            if keys == {"complex"}:
                z = v["complex"]
                if not (isinstance(z, list) and len(z) == 2):
                    raise ValueError(f"results: {where}: complex must be [re, im]")
                return complex(_number(z[0], where), _number(z[1], where))
            raise ValueError(f"results: {where}: the keys dtype, float and complex are reserved "
                             "for arrays {dtype, shape, values}, {float} and {complex}")
        return {k: _decode(x, f"{where}/{k}") for k, x in v.items()}
    if isinstance(v, list):
        return [_decode(x, f"{where}/{i}") for i, x in enumerate(v)]
    if isinstance(v, float) and not math.isfinite(v):  # e.g. 1e400; JSON reads it as infinity
        raise ValueError(f"results: {where}: {v!r} is not finite; write "
                         '{"float": "Infinity"} (ADR 0023)')
    return v


def _no_constant(name: str) -> Any:
    raise ValueError(f"results: {name} is not standard JSON; write it as a string (ADR 0023)")


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("results: duplicate key in a JSON object (ADR 0020)")
    return dict(pairs)


def load_json(text: str) -> Result:
    """Reads JSON text written by to_json. The data come back as to_dict gave them; NaN is
    canonical (sign and payload are not kept).

    Raises ValueError for text that is not a raytatouille-result of schema version 0.1.x, an
    unknown type, missing keys of the type, or malformed values (a NaN literal, a duplicate
    key, an array whose values do not match its dtype or shape, a misused reserved key).

    A file of an older 0.1.x version may lack keys that its type gained later (RayBatch:
    wave_x, wave_y, wave_z and mode_index from 0.1.5, q from 0.1.9; RayPaths: polarization, prt
    and q from 0.1.9; SurfaceLayout: curvature_x and conic_constant_x from 0.1.17,
    normalization_radius and axicon_angle_deg from 0.1.18, active from 0.1.20,
    aperture_vertices from 0.1.21, obscurations from 0.1.22, terms from 0.1.23; CompiledElement
    and the segments of DimensionReport: active from 0.1.20; FirstOrder: folds and image_space
    from 0.1.24; the operands of OptimResult: constraint from 0.1.25); the data then contain
    them as the type's reading rule says (RayBatch: wave = dir, mode_index 0, ADR 0026, point
    3; no Q and no P per slot: q and prt None, polarization False, since Q cannot be recomputed without the
    normals, ADR 0034; SurfaceLayout: the x section equals the y section, ADR 0042, point 5, and
    no normalization radius and no axicon angle, ADR 0043, point 4; active is true, since an
    older file knows no inactive element, ADR 0049, point 7; no aperture vertices, since an
    older file has no polygon aperture, and empty lists of obscurations and terms, ADR 0050,
    ADR 0051; no fold and image space as the global frame, ADR 0054; no exact constraint,
    ADR 0056).
    """
    envelope = json.loads(text, parse_constant=_no_constant, object_pairs_hook=_unique_keys)
    if not isinstance(envelope, dict):
        raise ValueError("results: the JSON text must be an object")
    if set(envelope) != {"format", "schema_version", "type", "data"}:
        raise ValueError("results: expected exactly format, schema_version, type and data")
    if envelope["format"] != FORMAT:
        raise ValueError(f"results: format must be '{FORMAT}', not {envelope['format']!r}")
    version = envelope["schema_version"]
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise ValueError(f"results: schema_version {version!r} is not supported (0.1.x)")
    type_name = envelope["type"]
    if not isinstance(type_name, str) or type_name not in TYPES:
        raise ValueError(f"results: unknown result type {type_name!r}")
    if not isinstance(envelope["data"], dict):
        raise ValueError("results: data must be an object")
    required = _required(type_name)
    minor = int(version.rpartition(".")[2])
    absent = [k for since, keys in _ADDED.get(type_name, ()) if minor < since for k in keys]
    older = bool(absent)
    if older:
        required = [k for k in required if k not in absent]
    missing = [k for k in required if k not in envelope["data"]]
    if missing:
        raise ValueError(f"results: data of {type_name} misses {', '.join(missing)}")
    data = _decode(envelope["data"], "/data")
    if older:
        data = _upgrade(type_name, data, absent)
    if type_name == "DimensionReport" and minor < 20:
        # Nested in DimensionReport (ADR 0023, addendum #380): before 0.1.20 every element was
        # active.
        segments = data.get("segments")
        if isinstance(segments, dict) and "active" not in segments:
            n = len(np.atleast_1d(segments.get("element", [])))
            data = {**data, "segments": {**segments, "active": np.ones(n, dtype=np.bool_)}}
    if type_name == "OptimResult" and minor < 25:
        # Nested in OptimResult (#196): before 0.1.25 no operand was an exact constraint
        # (ADR 0056).
        operands = data.get("operands")
        if isinstance(operands, list):
            data = {**data, "operands": [
                {**o, "constraint": False} if isinstance(o, dict) and "constraint" not in o else o
                for o in operands]}
    if type_name == "NonseqResult" and minor < 30:
        # Nested in NonseqResult (#459, ADR 0060, point 7): before 0.1.30 nothing scattered, so
        # the tracks roulette, target and scattered are 0 and no path step is scattered; the
        # keys go in the order of to_dict.
        data = _nonseq_without_scattering(data)
    if type_name == "NonseqResult" and minor < 31:
        # Nested in NonseqResult (#460, ADR 0061, point 7): before 0.1.31 no face was a mesh,
        # so the column mesh is None for every face, after segment.
        faces = data.get("faces")
        if isinstance(faces, dict) and "mesh" not in faces:
            n = len(faces.get("kind", []))
            data = {**data, "faces": {**faces, "mesh": [None] * n}}
    if type_name == "NonseqResult" and minor < 32:
        # Nested in NonseqResult (#494, ADR 0062, point 3): before 0.1.32 no body scattered in
        # its volume, so volume_bodies is [] (after faces) and the track volume_scattered has the
        # shape (sources, wavelengths, 0) (after scattered).
        data = _nonseq_without_volume_scattering(data)
    return Result(type_name, version, data)


def _nonseq_without_volume_scattering(data: dict[str, Any]) -> dict[str, Any]:
    """The balance of a NonseqResult before 0.1.32 with volume_scattered (reading rule, see
    load_json); volume_bodies is added by _upgrade."""
    balance = data.get("balance")
    if isinstance(balance, dict) and "volume_scattered" not in balance:
        shape = (*np.shape(balance["source"]), 0)
        data = {**data, "balance": {**balance,
                                    "volume_scattered": np.zeros(shape, dtype=np.float64)}}
    return data


def _nonseq_without_scattering(data: dict[str, Any]) -> dict[str, Any]:
    """A NonseqResult before 0.1.30 with the keys of 0.1.30 (reading rule, see load_json)."""
    balance = data.get("balance")
    if isinstance(balance, dict) and "roulette" not in balance:
        upgraded: dict[str, Any] = {}
        for key, value in balance.items():
            upgraded[key] = value
            if key == "not_modelled":
                shape = np.shape(balance["source"])
                upgraded["roulette"] = np.zeros(shape, dtype=np.float64)
                upgraded["target"] = np.zeros(shape, dtype=np.float64)
            elif key == "passed":
                upgraded["scattered"] = np.zeros(np.shape(value), dtype=np.float64)
        data = {**data, "balance": upgraded}

    def path(p: Any) -> Any:
        if not isinstance(p, dict) or "scattered" in p:
            return p
        out: dict[str, Any] = {}
        for key, value in p.items():
            out[key] = value
            if key == "orders":
                out["scattered"] = np.zeros(np.shape(value), dtype=np.bool_)
        return out

    reports = data.get("paths")
    if isinstance(reports, list):
        data = {**data, "paths": [
            {**r, "endpoints": [{**e, "paths": [path(p) for p in e.get("paths", [])]}
                                for e in r.get("endpoints", [])]} if isinstance(r, dict) else r
            for r in reports]}
    return data


def _upgrade(type_name: str, data: dict[str, Any], absent: list[str]) -> dict[str, Any]:
    """Adds the keys of _ADDED that an older file lacks (`absent`), in the order of to_dict."""
    added: dict[str, Any] = {}
    if type_name == "RayBatch":
        # Reading rule (ADR 0026, point 3): without a crystal mode wave = dir, mode_index 0.
        added = {"wave_x": np.array(data["dir_x"], dtype=np.float64),
                 "wave_y": np.array(data["dir_y"], dtype=np.float64),
                 "wave_z": np.array(data["dir_z"], dtype=np.float64),
                 "mode_index": np.zeros(np.shape(data["dir_x"]), dtype=np.float64),
                 "q": None}  # no Q requested (ADR 0034, addendum #207)
    elif type_name == "RayPaths":
        added = {"polarization": False, "prt": None, "q": None}  # nothing per slot (ADR 0034)
    elif type_name == "PupilCells":
        # Without an obscuration the cells cover the unit circle (ADR 0032, addendum #229).
        added = {"obscuration": 0.0,
                 "inner_rim": np.zeros(np.shape(data["fraction"]), dtype=np.uint8)}
    elif type_name == "PupilFunction":
        # Files before 0.1.14 were computed without the limit: 1 = off (ADR 0032, addendum #286).
        added = {"obscuration": 0.0, "mapping_limit": 1.0}
    elif type_name == "SurfaceLayout":
        # Files before 0.1.17 only have rotationally symmetric shapes (plane, conic,
        # even_asphere): the x section is the y section (ADR 0023, addendum #315).
        # Files before 0.1.18 have no odd asphere, Q type or axicon (ADR 0023, addendum #314).
        # Files before 0.1.20 know no inactive element: active is true (ADR 0049, point 7).
        # Files before 0.1.21 have no polygon aperture: no vertices (ADR 0050, point 2).
        # Files before 0.1.22 have no obscurations (ADR 0050, point 3).
        # Files before 0.1.23 have no shape terms (ADR 0051, point 6).
        added = {"curvature_x": data["curvature"], "conic_constant_x": data["conic_constant"],
                 "normalization_radius": None, "axicon_angle_deg": None, "active": True,
                 "aperture_vertices": None, "obscurations": [], "terms": []}
    elif type_name == "CompiledElement":
        added = {"active": True}  # before 0.1.20 every element was active (ADR 0049, point 7)
    elif type_name == "NonseqResult":
        # Files before 0.1.32 know no body that scatters in its volume (ADR 0062, point 3); the
        # track volume_scattered of the balance is added in load_json.
        added = {"volume_bodies": []}
    elif type_name == "FirstOrder":
        # Files before 0.1.24 know no folded path: no fold, image space is global (ADR 0054).
        added = {"folds": 0, "image_space": {"linear": np.eye(3, dtype=np.float64),
                                             "offset": np.zeros(3, dtype=np.float64)}}
    data = {**data, **{k: v for k, v in added.items() if k in absent and k not in data}}
    return {k: data[k] for k in _required(type_name)}
