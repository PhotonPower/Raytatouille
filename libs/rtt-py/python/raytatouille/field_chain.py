"""Operators of field tracing with a protocol (rtt::field::chain, ADR 0059; #471, Python #473).

Each operator maps a field (GridlessField or GriddedField) to a ``Step``: the new field and a
``LogEntry`` with the operator name, its figures of merit (the names carry the unit) and its
validity warnings, which are also issued as RaytatouilleWarning. A system is a list of operators
applied in order (paper eq. system_chain), e.g.::

    import functools
    import raytatouille as rt

    chain = rt.field.chain
    result = chain.run_chain(field, [
        functools.partial(chain.aperture, stop=rt.field.circular_aperture(2.0)),
        functools.partial(chain.resample, n=512, step=0.01),
        chain.fft,
        functools.partial(chain.angular_spectrum, dz=10.0),
        chain.inverse_fft,
    ])

Representations (a wrong one raises ValueError): ``geometric_propagation``, ``lpia_surface``,
``pft``, ``resample`` and ``debye`` take a space cloud; ``aperture`` a cloud or a plain space grid;
``angular_spectrum`` a frequency cloud or grid or a plain space grid; ``sft`` a grid with a
carrier, ``inverse_sft`` a grid on the lattice k = C rho'; ``fft``, ``inverse_fft`` and
``rayleigh_sommerfeld`` plain grids. Units: mm, rad, 1/mm.

Python functions are allowed where the C++ operators take functions: the surface of
``lpia_surface`` (``sag(x, y)`` in mm and ``sag_gradient(x, y)`` as a pair) and the stop of
``custom_aperture`` (``inside(x, y)`` and ``edge_distance(x, y)`` in mm).
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable, Sequence

from . import _core
from ._core import Aperture, GriddedField, GridlessField, LogEntry, Step
from .errors import RaytatouilleWarning

__all__ = [
    "ChainResult",
    "CustomAperture",
    "LogEntry",
    "Step",
    "angular_spectrum",
    "aperture",
    "custom_aperture",
    "debye",
    "fft",
    "geometric_propagation",
    "inverse_fft",
    "inverse_pft",
    "inverse_sft",
    "lpia_surface",
    "pft",
    "rayleigh_sommerfeld",
    "resample",
    "run_chain",
    "sft",
]

Field = GridlessField | GriddedField


@dataclasses.dataclass(frozen=True)
class CustomAperture:
    """A stop given by Python functions: ``inside(x, y)`` (its truth value, e.g. a bool or
    numpy.bool_) and ``edge_distance(x, y) -> float`` (mm, >= 0, any number), x and y in mm in the
    plane of the field."""

    inside: Callable[[float, float], object]
    edge_distance: Callable[[float, float], float]


StopLike = Aperture | CustomAperture


def custom_aperture(inside: Callable[[float, float], object],
                    edge_distance: Callable[[float, float], float]) -> CustomAperture:
    """A stop from Python functions (see CustomAperture), usable wherever a stop is taken
    (aperture, rt.field.plan_propagation, rt.field.trace_system_field)."""
    if not callable(inside) or not callable(edge_distance):
        raise TypeError("inside and edge_distance must be callable")
    return CustomAperture(inside, edge_distance)


def _stop(stop: StopLike) -> Aperture:
    """The C++ stop for one call; a CustomAperture is converted only for the duration of the call,
    so that no Python function stays referenced from C++."""
    if isinstance(stop, CustomAperture):
        return _core.custom_aperture(stop.inside, stop.edge_distance)
    if isinstance(stop, Aperture):
        return stop
    raise TypeError(f"stop must be an Aperture or a CustomAperture, not {type(stop).__name__}")


def _warn(step: Step) -> Step:
    for d in step.entry.warnings:
        warnings.warn(RaytatouilleWarning(d.message, d.code, d.location), stacklevel=3)
    return step


def geometric_propagation(
    field: Field,
    distance_mm: float,
    *,
    jacobian: str = "hessian",
    length_u: float | None = None,
    min_fresnel: float = 10.0,
    max_edge_mm: float | None = None,
    min_quality: float = 0.2,
    caustic_threshold: float = 1e-2,
) -> Step:
    """Geometric propagation of a space cloud by the plane distance ``distance_mm`` (Jacobi law
    with the Maslov index; ``jacobian`` "hessian" or "mesh" of the samples). ``length_u`` (mm)
    enables the Fresnel-number check against ``min_fresnel``."""
    return _warn(_core.chain_geometric_propagation(
        field, distance_mm, jacobian, length_u, min_fresnel, max_edge_mm, min_quality,
        caustic_threshold))


def lpia_surface(
    field: Field,
    n2: float,
    sag: Callable[[float, float], float],
    sag_gradient: Callable[[float, float], tuple[float, float]],
    z_out: float,
    *,
    max_edge_mm: float | None = None,
    min_quality: float = 0.2,
    caustic_threshold: float = 1e-2,
) -> Step:
    """LPIA through the surface z = sag(x, y) (mm, local coordinates of the field plane z = 0)
    into the medium of index ``n2``, field on the plane z = ``z_out``. ``sag_gradient(x, y)``
    returns (dz/dx, dz/dy)."""
    return _warn(_core.chain_lpia_surface(field, n2, sag, sag_gradient, z_out, max_edge_mm,
                                          min_quality, caustic_threshold))


def aperture(field: Field, stop: StopLike, *, tolerance: float = 1e-2,
             oversample: int = 8) -> Step:
    """Multiplies the residual by the indicator of ``stop`` (Kirchhoff model): samples outside get
    U = 0 on a cloud, cells are weighted by their covered fraction on a plain grid
    (``oversample`` sub-samples per axis). Logs the edge-wave ratio; field.edge_wave above
    ``tolerance``."""
    return _warn(_core.chain_aperture(field, _stop(stop), tolerance, oversample))


def pft(field: Field, *, length_u: float | None = None, min_fresnel: float = 10.0) -> Step:
    """Pointwise Fourier transform of a space cloud (stationary phase)."""
    return _warn(_core.chain_pft(field, False, length_u, min_fresnel))


def inverse_pft(field: Field, *, length_u: float | None = None,
                min_fresnel: float = 10.0) -> Step:
    """Inverse pointwise Fourier transform of a frequency cloud."""
    return _warn(_core.chain_pft(field, True, length_u, min_fresnel))


def angular_spectrum(field: Field, dz: float) -> Step:
    """Angular-spectrum propagation by ``dz`` mm (exact in every representation)."""
    return _warn(_core.chain_angular_spectrum(field, dz))


def sft(field: Field, *, q_min: float = 4.0) -> Step:
    """Semi-analytical Fourier transform of a grid with a carrier; field.sft_sampling below
    ``q_min`` samples per Fresnel width."""
    return _warn(_core.chain_sft(field, False, q_min))


def inverse_sft(field: Field) -> Step:
    """Inverse SFT of a grid on the lattice k = C rho'."""
    return _warn(_core.chain_sft(field, True, 4.0))


def fft(field: Field) -> Step:
    """FFT of a plain space grid."""
    return _warn(_core.chain_fft(field, False))


def inverse_fft(field: Field) -> Step:
    """Inverse FFT of a plain frequency grid."""
    return _warn(_core.chain_fft(field, True))


def resample(field: Field, n: int, step: float,
             curvature: Sequence[Sequence[float]] | None = None) -> Step:
    """Resamples a space cloud on the centred n x n grid of ``step`` mm with the carrier
    ``curvature`` C (2 x 2, 1/mm^2; default 0): only U is interpolated, the phase is evaluated."""
    c = [0.0, 0.0, 0.0, 0.0] if curvature is None else [
        float(curvature[0][0]), float(curvature[0][1]), float(curvature[1][0]),
        float(curvature[1][1])]
    return _warn(_core.chain_resample(field, n, step, c))


def debye(field: Field, distance_mm: float, sin_max: float, *, n: int = 64,
          pad: int = 4) -> Step:
    """Debye integral of an exit-plane cloud onto the plane at ``distance_mm`` (k-disc of
    ``sin_max``, ``n`` samples across, zero padding ``pad``)."""
    return _warn(_core.chain_debye(field, distance_mm, sin_max, n, pad))


def rayleigh_sommerfeld(field: Field, distance_mm: float, n_out: int, step_out: float) -> Step:
    """Rayleigh-Sommerfeld integral of a plain grid onto an n_out x n_out grid of ``step_out``
    mm at ``distance_mm`` (direct sum)."""
    return _warn(_core.chain_rayleigh_sommerfeld(field, distance_mm, n_out, step_out))


@dataclasses.dataclass(frozen=True)
class ChainResult:
    """Result of ``run_chain``: the final field and one LogEntry per operator."""

    field: Field
    log: list[LogEntry]


def run_chain(field: Field, operators: Sequence[Callable[[Field], Step]]) -> ChainResult:
    """Applies the operators in order (paper eq. system_chain); each is a function of the field
    that returns a Step, e.g. an operator of this module with its parameters bound by
    functools.partial."""
    log: list[LogEntry] = []
    current: Field = field
    for op in operators:
        step = op(current)
        current = step.field
        log.append(step.entry)
    return ChainResult(current, log)
