"""Field tracing (rtt-field, ADR 0059): the field from traced rays and the vector Debye PSF.

A field is held in the hybrid form U exp(i psi): a smooth residual field U (three complex
components, E_x, E_y, E_z) and an analytic phase psi. Units as everywhere: lengths in mm,
wavelengths in um, phases in rad; global coordinates with the optical axis +z; time dependence
exp(-i omega t).

- ``trace_field``: rays of a plane input wave (field at infinity) traced through the system give
  the field on a plane in image space, one sample per ray (GridlessField), with the amplitude
  from the polarization ray-tracing matrix and the mesh Jacobian of the ray tube (#467).
- ``debye_psf``: the vector PSF of the axial field by the Debye integral of that field on an exit
  plane, with the Strehl ratio against the same rays without aberration (#468). Unlike
  rt.analysis.psf it needs no affine pupil mapping, so it holds at high NA and carries the
  longitudinal component E_z.
- ``field_operator``: the field amplitude operator of one ray (Fieldtracing ADR 0004).
- ``plan_propagation``: the planner of the selection rules (paper section 7; #471): for a field
  on a plane, an optional stop and a distance, the building block (geometric propagation, SFT,
  FFT, Debye, Rayleigh-Sommerfeld), the reason, the figures of merit, the predicted error budget
  and the grid parameters, as the result type FieldPlan.
- ``chain``: the operators with a protocol (rt.field.chain: geometric_propagation,
  lpia_surface, aperture, pft, angular_spectrum, sft, fft, resample, debye,
  rayleigh_sommerfeld, run_chain; #473).
- ``trace_field_from`` and ``trace_system_field``: hybrid field tracing through a system with an
  intermediate stop (I3, #473): a field on a plane traced as rays along a second path of the
  model, and the switch between rays and the planner's operators at the stop, as the result type
  SystemField.
- ``gridless_field``: a GridlessField from arrays, e.g. as the input of the operators.
- ``FieldReference``: a reference case of Fieldtracing (tests/reference/field/), result type of
  raytatouille.results.

Example::

    import raytatouille as rt

    system = rt.compile(rt.load("planoconvex_f10.rtt.json"))
    psf = rt.field.debye_psf(system, exit_z=10.0)
    print(psf.strehl)
    intensity = (abs(psf.field.values) ** 2).sum(axis=-1)   # (n, n) on psf.field.x

Warnings (field.maslov_mirrors for a path with a reflection, field.debye_small_fresnel for a
small Fresnel number) are issued as RaytatouilleWarning and stay in ``warnings``.
"""

from __future__ import annotations

import dataclasses
import os
import warnings
from collections.abc import Sequence
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

from . import _core, results
from ._core import (
    Aperture,
    CloudJacobian,
    DebyePsf,
    Domain,
    FieldPlan,
    GriddedField,
    GridlessField,
    MaterialLibrary,
    LogEntry,
    RayField,
    SampleStatus,
    Situation,
    Step,
    SystemField,
)
from ._util import SystemLike, compiled
from .analysis import sampling
from .errors import RaytatouilleWarning
from .field_chain import CustomAperture, StopLike, _stop, custom_aperture
from .trace import PupilSampling

__all__ = [
    "Aperture",
    "CloudJacobian",
    "CustomAperture",
    "DebyePsf",
    "Domain",
    "FieldPlan",
    "FieldReference",
    "GriddedField",
    "GridlessField",
    "LogEntry",
    "RayField",
    "SampleStatus",
    "Situation",
    "Step",
    "SystemField",
    "chain",
    "circular_aperture",
    "custom_aperture",
    "debye_psf",
    "field_operator",
    "gridless_field",
    "load_reference",
    "plan_propagation",
    "rectangular_aperture",
    "trace_field",
    "trace_field_from",
    "trace_system_field",
]


_R = TypeVar("_R", RayField, DebyePsf, FieldPlan, SystemField)


def _warn(result: _R) -> _R:
    """Issues the warnings of `result` as RaytatouilleWarning (ADR 0022); they stay in
    result.warnings."""
    for d in result.warnings:
        warnings.warn(RaytatouilleWarning(d.message, d.code, d.location), stacklevel=3)
    return result


def _vector3(v: Sequence[float], name: str) -> list[float]:
    values = [float(x) for x in v]
    if len(values) != 3:
        raise ValueError(f"{name} must have three components, not {len(values)}")
    return values


def _jones(jones: Sequence[complex] | None) -> list[complex] | None:
    if jones is None:
        return None
    values = [complex(v) for v in jones]
    if len(values) != 3:
        raise ValueError(f"jones must have three components, not {len(values)}")
    return values


def field_operator(
    prt: npt.ArrayLike,
    *,
    weight: float = 1.0,
    direction_in: Sequence[float] = (0.0, 0.0, 1.0),
    direction_out: Sequence[float] = (0.0, 0.0, 1.0),
    n_in: float = 1.0,
    n_out: float = 1.0,
    area_ratio: float = 1.0,
    maslov: int = 0,
    normal_in: Sequence[float] = (0.0, 0.0, 1.0),
    normal_out: Sequence[float] = (0.0, 0.0, 1.0),
) -> npt.NDArray[np.complex128]:
    """Field amplitude operator M of one ray with U_out = M U_in (Fieldtracing ADR 0004):

        M = sqrt(s n_in cos gamma_in / (n_out cos gamma_out |J|)) exp(-i pi mu / 2) P_T,

    P_T = (I - k k^T) P the power-normalised polarization ray-tracing matrix ``prt`` (3 x 3,
    RayBatch prt) restricted to the plane transverse to ``direction_out``, s = ``weight`` /
    (||P_T||_F^2 / 2), cos gamma = |k . normal| on the input and output planes, J =
    ``area_ratio`` dA_out / dA_in of the ray tube and mu = ``maslov`` (only mu mod 4 counts).
    Directions and normals are unit vectors in global coordinates; indices are absolute.

    Returns the (3, 3) complex operator, dimensionless. Raises ValueError if ``prt`` is not 3 x 3,
    a direction or normal has not three components, an index is not finite and > 0 or
    area_ratio is NaN.
    """
    p = np.ascontiguousarray(prt, dtype=np.complex128)
    if p.shape != (3, 3):
        raise ValueError(f"prt must have the shape (3, 3), not {p.shape}")
    out: npt.NDArray[np.complex128] = _core.field_operator(
        p, weight, _vector3(direction_in, "direction_in"), _vector3(direction_out, "direction_out"),
        n_in, n_out, area_ratio, maslov, _vector3(normal_in, "normal_in"),
        _vector3(normal_out, "normal_out"))
    return out


def trace_field(
    system: SystemLike,
    z_plane: float,
    path: int | str = 0,
    field: int = 0,
    *,
    rays: str | PupilSampling = "hexapolar:20",
    jones: Sequence[complex] | None = None,
    max_edge_mm: float | None = None,
    min_quality: float = 0.2,
    caustic_threshold: float = 1e-2,
    materials: MaterialLibrary | None = None,
) -> RayField:
    """Field on the plane z = ``z_plane`` (global, mm) in image space from the rays of ``rays``
    (pupil sampling as in rt.analysis.spot) for ``field`` at the reference wavelength (#467).

    The field must be at infinity: the rays start on a plane input wavefront with amplitude 1
    and polarization ``jones`` (three components; None: x projected transverse to the start
    direction). Each ray that arrived is extended straight to the plane, also backwards. The
    result has one sample per ray (``result.field``, a GridlessField in the space domain):

    - ``phase`` k_0 (OPL + n_out t), ``gradient`` k_0 n_out (k_x, k_y) in 1/mm;
    - ``amplitude`` from field_operator with the Jacobian J and the Maslov index of the mesh of
      the start points (``result.jacobian``, mesh options ``max_edge_mm``, ``min_quality``,
      ``caustic_threshold``);
    - ``hessian`` from the fitted derivatives, 1/mm^2;
    - ``status`` SampleStatus: OK, CAUSTIC, MESH_UNDETERMINED for rays that arrived (indices in
      ``result.meshed``); OUTSIDE_STOP, TOTAL_REFLECTION, EVANESCENT or RAY_LOST with NaN
      columns for the others.

    A path with a reflection gets the warning field.maslov_mirrors: the Maslov count takes a
    mirror flip or a turn by 180 degrees for a caustic, so the absolute phase may be wrong by a
    constant factor; intensities are right.

    Raises ValueError for a field not at infinity, a field index outside the system, invalid
    options or fewer than three rays that arrived; ParaxialError for a path that is not
    rotationally symmetric.
    """
    if field < 0:
        raise ValueError(f"field must be >= 0, not {field}")
    return _warn(_core.trace_field(
        compiled(system, materials), path, sampling(rays), z_plane, field, _jones(jones),
        max_edge_mm, min_quality, caustic_threshold))


def debye_psf(
    system: SystemLike,
    exit_z: float,
    path: int | str = 0,
    *,
    rings: int = 40,
    n: int = 128,
    pad: int = 4,
    jones: Sequence[complex] | None = None,
    max_edge_mm: float | None = None,
    min_quality: float = 0.2,
    caustic_threshold: float = 1e-2,
    materials: MaterialLibrary | None = None,
) -> DebyePsf:
    """Vector PSF of field 0 at the reference wavelength by the Debye integral (ADR 0059, point
    7; #468).

    trace_field with HexapolarPupil(``rings``) gives the field on the exit plane z = ``exit_z``
    (global, mm; in image space, before the image), and the Debye integral carries it to the
    image plane, where the chief ray meets the image surface, with the reference sphere centred
    on the axis there. ``n`` samples across the k-disc and the zero padding ``pad`` give the
    grid of ``result.field`` (n pad samples per axis, ``result.field.x`` in mm); the values
    include the constant phase k f. ``result.strehl`` divides sum |E_c|^2 at the centre by the
    same integral over the same rays with the exact spherical phase.

    ``jones`` and the mesh options ``max_edge_mm`` (e.g. across a central obscuration),
    ``min_quality`` and ``caustic_threshold`` are those of trace_field.

    Meaningful for an axial field 0 (the reference sphere lies on the axis) and image space
    towards +z. Raises ValueError for rings < 1, n < 8, pad < 1, an exit plane behind the image
    plane, a chief ray that does not arrive and as trace_field.
    """
    if n < 8 or pad < 1:
        raise ValueError(f"need n >= 8 and pad >= 1, not n = {n}, pad = {pad}")
    return _warn(_core.debye_psf(
        compiled(system, materials), path, exit_z, rings, n, pad, _jones(jones), max_edge_mm,
        min_quality, caustic_threshold))


def circular_aperture(radius: float, inner_radius: float = 0.0) -> Aperture:
    """Circular stop of ``radius`` mm in the plane of the field, with an optional central
    obscuration of ``inner_radius`` mm, for plan_propagation (an Aperture of field tracing, not
    the surface aperture rt.model.CircularAperture of a system). Raises ValueError unless
    0 <= inner_radius < radius."""
    return _core.circular_aperture(radius, inner_radius)


def rectangular_aperture(half_x: float, half_y: float) -> Aperture:
    """Rectangular stop abs(x) <= ``half_x``, abs(y) <= ``half_y`` (mm) in the plane of the field.
    Raises ValueError unless both half widths are > 0."""
    return _core.rectangular_aperture(half_x, half_y)


_METHODS = ("lpia", "rigorous", "geometric", "sft", "fft", "mixed", "debye",
            "rayleigh_sommerfeld")


def plan_propagation(
    field: GridlessField,
    distance: float,
    *,
    stop: StopLike | None = None,
    tolerance: float = 0.02,
    length_u: float | None = None,
    focus_samples: int | None = None,
    focus_window: float | None = None,
    method: str | None = None,
) -> FieldPlan:
    """Plan stop + propagation of a field on a plane to the plane ``distance`` mm further
    (selection rules of the paper, section 7; ADR 0059, point 8; #471).

    ``field`` is a GridlessField in the space domain, e.g. ``trace_field(...).field``; ``stop``
    an Aperture in its plane (circular_aperture, rectangular_aperture, custom_aperture), not yet
    applied.
    ``tolerance`` is epsilon of the selection rules; ``length_u`` the length in mm over which
    the residual U varies (default: the stop size); ``focus_samples`` and ``focus_window`` (mm)
    set the focal grid of the Debye and Rayleigh-Sommerfeld chains; ``method`` forces a building
    block (one of lpia, rigorous, geometric, sft, fft, mixed, debye, rayleigh_sommerfeld).

    The result ``FieldPlan`` holds ``method``, ``reason``, the figures ``situation``, the error
    budget ``budget`` (relative to the largest amplitude in the target plane) with
    ``predicted_error()``, the grid ``parameters`` (names carry the unit) and ``warnings``
    (field.axis_zone for a circular stop on a grid, field.no_chain for a method without operator
    chain), issued as RaytatouilleWarning. Raises ValueError for a field not in the space domain,
    no usable sample inside the stop, distance <= 0, a bad option or an unknown method.
    """
    if method is not None and method not in _METHODS:
        raise ValueError(f"unknown method {method!r}; one of {', '.join(_METHODS)}")
    if focus_samples is not None and focus_samples < 8:
        raise ValueError(f"focus_samples must be >= 8, not {focus_samples}")
    return _warn(_core.plan_propagation(field, distance, None if stop is None else _stop(stop),
                                        tolerance, length_u, focus_samples, focus_window, method))


def gridless_field(
    points: npt.ArrayLike,
    phase: npt.ArrayLike,
    gradient: npt.ArrayLike,
    hessian: npt.ArrayLike,
    amplitude: npt.ArrayLike,
    wavelength_um: float,
    refractive_index: float = 1.0,
    *,
    domain: Domain = Domain.SPACE,
    status: npt.ArrayLike | None = None,
) -> GridlessField:
    """A GridlessField from arrays (copied): ``points`` (N, 2), ``phase`` (N,) in rad,
    ``gradient`` (N, 2), ``hessian`` (N, 2, 2), ``amplitude`` (N, 3) complex, ``status`` (N,)
    SampleStatus values (default all OK); units of the ``domain`` (space: mm, 1/mm, 1/mm^2).
    Raises ValueError for wrong shapes, an unknown status or an invalid field (validate)."""
    def arr(a: npt.ArrayLike, dtype: Any) -> npt.NDArray[Any]:
        return np.ascontiguousarray(np.asarray(a, dtype=dtype))
    return _core.gridless_field(
        arr(points, np.float64), arr(phase, np.float64), arr(gradient, np.float64),
        arr(hessian, np.float64), arr(amplitude, np.complex128), wavelength_um,
        refractive_index, domain, None if status is None else arr(status, np.uint8))


def trace_field_from(
    field: GridlessField,
    z_in: float,
    system: SystemLike,
    path: int | str,
    z_out: float,
    *,
    max_edge_mm: float | None = None,
    min_quality: float = 0.2,
    caustic_threshold: float = 1e-2,
    materials: MaterialLibrary | None = None,
) -> RayField:
    """Field on the plane z = ``z_out`` (global, mm) from ``field`` on the plane z = ``z_in``
    traced as rays along ``path`` (a second path of the model with the events from z_in on;
    #473). Every usable sample becomes a ray with the direction (grad psi / k, k_z > 0), start
    phase psi and start amplitude U; the output has one sample per input sample (phase
    psi + k_0 (OPL + n_out t), amplitude from field_operator with the mesh Jacobian of the start
    points on z_in), statuses as trace_field (a Caustic input sample stays CAUSTIC).

    Every path starts in the medium of object space, so the field must lie there. Raises
    ValueError for a field not in the space domain, a wavelength that is not one of the system,
    another refractive index, a path without events or fewer than three rays that arrived.
    """
    return _warn(_core.trace_field_from(field, z_in, compiled(system, materials), path, z_out,
                                        max_edge_mm, min_quality, caustic_threshold))


def trace_system_field(
    system: SystemLike,
    front: int | str,
    z_stop: float,
    stop: StopLike,
    back: int | str,
    z_target: float,
    field: int = 0,
    *,
    rays: str | PupilSampling = "grid:41",
    jones: Sequence[complex] | None = None,
    tolerance: float = 0.02,
    length_u: float | None = None,
    focus_samples: int | None = None,
    focus_window: float | None = None,
    method: str | None = None,
    max_edge_mm: float | None = None,
    min_quality: float = 0.2,
    caustic_threshold: float = 1e-2,
    materials: MaterialLibrary | None = None,
) -> SystemField:
    """Field on the plane z = ``z_target`` behind an intermediate stop (hybrid field tracing, I3;
    paper eq. system_chain; #473).

    1. trace_field along the path ``front`` (it must visit the stop element, make_rays aims at
       it) to the stop plane z = ``z_stop``;
    2. if the path ``back`` (from the stop plane on) has a surface event, the rays continue if the
       edge wave at ``stop`` is negligible: the largest edge-wave ratio w / (sqrt(2 pi) d_e) of the
       transmitted samples is at most ``tolerance``, w the smaller of |h_min|^(-1/2) and
       sqrt(L / k), L the distance to the first surface of ``back``; samples outside the stop get
       OUTSIDE_STOP. Otherwise ValueError with the message "field.wave_before_surface: ...";
    3. without a surface behind the stop (dummy planes, detectors without aperture),
       plan_propagation of the stop and the distance chooses the operators, which carry the field
       to z_target (``result.plan``).

    ``stop`` is an Aperture in the stop plane (circular_aperture, rectangular_aperture,
    custom_aperture); ``tolerance``, ``length_u``, ``focus_samples``, ``focus_window`` and
    ``method`` as plan_propagation (``method`` forces the operators without a surface behind the
    stop). The result SystemField holds ``field`` (GridlessField or GriddedField),
    ``rays``, ``edge_ratio``, ``plan``, ``front``, ``back``, ``log`` and ``warnings`` (issued as
    RaytatouilleWarning).
    """
    if field < 0:
        raise ValueError(f"field must be >= 0, not {field}")
    if focus_samples is not None and focus_samples < 8:
        raise ValueError(f"focus_samples must be >= 8, not {focus_samples}")
    if method is not None and method not in _METHODS:
        raise ValueError(f"unknown method {method!r}; one of {', '.join(_METHODS)}")
    return _warn(_core.trace_system_field(
        compiled(system, materials), front, sampling(rays), z_stop, _stop(stop), back, z_target,
        field, _jones(jones), tolerance, length_u, focus_samples, focus_window, method,
        max_edge_mm, min_quality, caustic_threshold))


@dataclasses.dataclass(frozen=True)
class FieldReference:
    """A reference case of Fieldtracing (tests/reference/field/*.result.json; ADR 0059, point 9):
    ``expected`` is the result of the same algorithm (tolerance ``tolerance``), ``reference`` an
    independent value (``reference_tolerance``). Arrays are NumPy arrays; tolerances are dicts
    with "rel" and/or "abs"."""

    case: str
    description: str
    source: str
    parameters: dict[str, Any]
    inputs: dict[str, Any]
    expected: dict[str, Any]
    tolerance: dict[str, Any]
    reference: dict[str, Any] | None
    reference_tolerance: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        """The data as plain Python values (ADR 0023, raytatouille.results)."""
        return results.to_dict(self)

    def to_json(self, indent: int | None = None) -> str:
        """JSON text in the format raytatouille-result (ADR 0023)."""
        return results.to_json(self, indent)


def load_reference(file: str | os.PathLike[str]) -> FieldReference:
    """Reads a FieldReference file (raytatouille-result, type FieldReference). The files of
    Fieldtracing carry the schema version of their writer (0.1.13); they are read like any
    0.1.x file. Raises ValueError for another type or a malformed file."""
    with open(file, encoding="utf-8") as f:
        result = results.load_json(f.read())
    if result.type != "FieldReference":
        raise ValueError(f"{os.fspath(file)}: type {result.type}, not FieldReference")
    keys = [f.name for f in dataclasses.fields(FieldReference)]
    extra = sorted(set(result.data) - set(keys))
    if extra:
        raise ValueError(f"{os.fspath(file)}: unknown keys {', '.join(extra)}")
    return FieldReference(**result.data)


from . import field_chain as chain  # noqa: E402  (rt.field.chain)
