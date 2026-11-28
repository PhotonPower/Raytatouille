"""Simple plots of analysis and non-sequential results with matplotlib, without analysis logic.

matplotlib is optional (``pip install raytatouille[plot]``) and imported only when a function
is called. Every function draws into ``ax`` (None: a new figure) and returns the Axes. Rays
that did not arrive (status not ALIVE) are left out.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ._core import (
    DetectorKind,
    DistortionSweep,
    EncircledEnergy,
    FieldCurvatureSweep,
    LongitudinalColour,
    Mtf,
    NonseqDetectorField,
    OpdFan,
    OpdMap,
    Psf,
    RayFan,
    RayStatus,
    SpotDiagram,
    ThroughFocus,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = [
    "distortion",
    "encircled_energy",
    "field_curvature",
    "intensity",
    "irradiance",
    "longitudinal_colour",
    "mtf",
    "opd_fan",
    "opd_map",
    "psf",
    "ray_fan",
    "spot",
    "through_focus",
]


def _axes(ax: Axes | None, projection: str | None = None) -> Axes:
    if ax is not None:
        return ax
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError(
            "raytatouille.plot needs matplotlib: pip install raytatouille[plot]"
        ) from error
    _, new_ax = plt.subplots(subplot_kw={"projection": projection})
    return new_ax


def _arrived(status: Any) -> Any:
    return np.asarray(status) == int(RayStatus.ALIVE)


def spot(diagram: SpotDiagram, ax: Axes | None = None) -> Axes:
    """Spot points (one colour per wavelength) and the chief ray (+), local x, y in mm."""
    ax = _axes(ax)
    for wl in np.unique(diagram.wavelengths):
        sel = diagram.wavelengths == wl
        ax.scatter(diagram.x[sel], diagram.y[sel], s=4, label=f"wavelength {int(wl)}")
    ax.plot([diagram.chief.x], [diagram.chief.y], "k+", label="chief ray")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x / mm")
    ax.set_ylabel("y / mm")
    ax.set_title(f"Spot, field {diagram.field}")
    ax.legend()
    return ax


def ray_fan(fan: RayFan, ax: Axes | None = None) -> Axes:
    """Tangential ey(py) and sagittal ex(px) aberration in mm over the normalised pupil."""
    ax = _axes(ax)
    t, s = fan.tangential, fan.sagittal
    at, as_ = _arrived(t.status), _arrived(s.status)
    ax.plot(t.p[at], t.ey[at], label="tangential ey(py)")
    ax.plot(s.p[as_], s.ex[as_], label="sagittal ex(px)")
    ax.set_xlabel("normalised pupil coordinate")
    ax.set_ylabel("transverse aberration / mm")
    ax.set_title(f"Ray fan, field {fan.field}, wavelength {fan.wavelength}")
    ax.legend()
    return ax


def opd_map(opd: OpdMap, ax: Axes | None = None) -> Axes:
    """OPD in waves over the normalised pupil as coloured points."""
    ax = _axes(ax)
    p = opd.points
    arrived = _arrived(p.status)
    points = ax.scatter(p.px[arrived], p.py[arrived], c=p.w[arrived], s=12)
    ax.figure.colorbar(points, ax=ax, label="W / waves")
    ax.set_aspect("equal")
    ax.set_xlabel("px")
    ax.set_ylabel("py")
    ax.set_title(f"OPD, field {opd.field}, RMS {opd.rms:.4g}, PV {opd.pv:.4g} waves")
    return ax


def opd_fan(fan: OpdFan, ax: Axes | None = None) -> Axes:
    """Tangential W(py) and sagittal W(px) in waves."""
    ax = _axes(ax)
    t, s = fan.tangential, fan.sagittal
    at, as_ = _arrived(t.status), _arrived(s.status)
    ax.plot(t.py[at], t.w[at], label="tangential W(py)")
    ax.plot(s.px[as_], s.w[as_], label="sagittal W(px)")
    ax.set_xlabel("normalised pupil coordinate")
    ax.set_ylabel("W / waves")
    ax.set_title(f"OPD fan, field {fan.field}, wavelength {fan.wavelength}")
    ax.legend()
    return ax


def distortion(sweep: DistortionSweep, ax: Axes | None = None) -> Axes:
    """Distortion in percent (x) over the relative field (y)."""
    ax = _axes(ax)
    ax.plot(sweep.percent, sweep.fraction)
    ax.set_xlabel("distortion / %")
    ax.set_ylabel("relative field")
    ax.set_title("Distortion")
    return ax


def field_curvature(sweep: FieldCurvatureSweep, ax: Axes | None = None) -> Axes:
    """Tangential and sagittal focus from the image-surface vertex (x, mm) over the relative
    field (y)."""
    ax = _axes(ax)
    ax.plot(sweep.tangential, sweep.fraction, label="tangential")
    ax.plot(sweep.sagittal, sweep.fraction, label="sagittal")
    ax.set_xlabel("focus from the image surface / mm")
    ax.set_ylabel("relative field")
    ax.set_title("Field curvature")
    ax.legend()
    return ax


def longitudinal_colour(colour: LongitudinalColour, ax: Axes | None = None) -> Axes:
    """Paraxial and real focus (global z, mm) per wavelength index."""
    ax = _axes(ax)
    foci = colour.foci
    ax.plot(foci.paraxial_z, foci.wavelength, "o-", label="paraxial")
    ax.plot(foci.real_z, foci.wavelength, "s-", label="real zone ray")
    ax.set_xlabel("focus z / mm")
    ax.set_ylabel("wavelength index")
    ax.set_title("Longitudinal colour")
    ax.legend()
    return ax


def psf(result: Psf, ax: Axes | None = None, *, log: bool = True,
        floor: float = 1e-6) -> Axes:
    """PSF relative to its peak over the lattice positions in um (Psf.positions(), also for a
    lattice that is not axis-parallel); ``log``: log10, cut at ``floor``."""
    ax = _axes(ax)
    xy = result.positions() * 1e3  # um
    values = np.asarray(result.intensity) / max(result.peak.value, np.finfo(float).tiny)
    if log:
        values = np.log10(np.maximum(values, floor))
    mesh = ax.pcolormesh(xy[..., 0], xy[..., 1], values, shading="nearest")
    ax.figure.colorbar(mesh, ax=ax, label="log10 I / I_peak" if log else "I / I_peak")
    ax.set_aspect("equal")
    ax.set_xlabel("x / um (e_x)")
    ax.set_ylabel("y / um (e_y)")
    ax.set_title(f"PSF, field {result.field}, Strehl {result.strehl:.4g}")
    return ax


def mtf(result: Mtf, ax: Axes | None = None) -> Axes:
    """Tangential and sagittal MTF over the spatial frequency in cycles per mm."""
    ax = _axes(ax)
    for name, curve in (("tangential", result.tangential), ("sagittal", result.sagittal)):
        ax.plot(curve.frequency, curve.modulation, label=name)
    ax.set_xlabel("frequency / (cycles/mm)")
    ax.set_ylabel("MTF")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"MTF, field {result.field}")
    ax.legend()
    return ax


def encircled_energy(result: EncircledEnergy, ax: Axes | None = None) -> Axes:
    """Encircled energy over the radius in um."""
    ax = _axes(ax)
    ax.plot(np.asarray(result.radii) * 1e3, result.energy, "o-")
    ax.set_xlabel("radius / um")
    ax.set_ylabel("encircled energy")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"Encircled energy, field {result.field}")
    return ax


def through_focus(result: ThroughFocus, ax: Axes | None = None) -> Axes:
    """Strehl ratio over the focus shift in mm."""
    ax = _axes(ax)
    ax.plot(result.shifts, result.strehl, "o-")
    ax.set_xlabel("focus shift / mm")
    ax.set_ylabel("Strehl ratio")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"Through focus, field {result.field}, wavelength {result.wavelength}")
    return ax


def _field_values(field: NonseqDetectorField, kind: DetectorKind, wavelength: int | None,
                  name: str) -> Any:
    """The cells of `field` (rows, cols): one wavelength index, or the sum over all (None)."""
    if field.kind != kind:
        raise ValueError(f"rt.plot.{name}: the field '{field.name}' is {field.kind.name}, "
                         f"not {kind.name}")
    values = np.asarray(field.value)
    if wavelength is None:
        return values.sum(axis=0)
    if not 0 <= wavelength < values.shape[0]:
        raise ValueError(f"rt.plot.{name}: wavelength {wavelength} is not an index of the field "
                         f"(0 ... {values.shape[0] - 1})")
    return values[wavelength]


def irradiance(field: NonseqDetectorField, ax: Axes | None = None, *,
               wavelength: int | None = None) -> Axes:
    """Irradiance of a non-sequential detector field (rt.nonseq.trace, ADR 0057) in W/mm^2
    over the local x and y of the detector surface in mm, the cells between ``col_edges`` and
    ``row_edges``. ``wavelength``: an index of the system wavelengths, None the sum over all.

    Raises ValueError for an intensity field or a wavelength index outside the field."""
    values = _field_values(field, DetectorKind.IRRADIANCE, wavelength, "irradiance")
    ax = _axes(ax)
    mesh = ax.pcolormesh(field.col_edges, field.row_edges, values, shading="flat")
    ax.figure.colorbar(mesh, ax=ax, label="E / (W/mm^2)")
    ax.set_aspect("equal")
    ax.set_xlabel("x / mm (local)")
    ax.set_ylabel("y / mm (local)")
    which = "all wavelengths" if wavelength is None else f"wavelength {wavelength}"
    ax.set_title(f"Irradiance '{field.name}', {which}")
    return ax


def intensity(field: NonseqDetectorField, ax: Axes | None = None, *,
              wavelength: int | None = None) -> Axes:
    """Intensity of a non-sequential far-field detector (rt.nonseq.trace, ADR 0057) in W/sr
    over theta (from the detector axis) and phi (from its local x axis). Without ``ax`` and on
    a polar Axes: phi as the angle, theta in degree as the radius; on other Axes: a map with
    phi in degree along x and theta in degree along y. ``wavelength``: an index of the system
    wavelengths, None the sum over all.

    Raises ValueError for an irradiance field or a wavelength index outside the field."""
    values = _field_values(field, DetectorKind.INTENSITY, wavelength, "intensity")
    ax = _axes(ax, "polar")
    theta_deg = np.degrees(np.asarray(field.row_edges))
    phi = np.asarray(field.col_edges)
    if ax.name == "polar":
        mesh = ax.pcolormesh(phi, theta_deg, values, shading="flat")
    else:
        mesh = ax.pcolormesh(np.degrees(phi), theta_deg, values, shading="flat")
        ax.set_xlabel("phi / deg")
        ax.set_ylabel("theta / deg")
    ax.figure.colorbar(mesh, ax=ax, label="I / (W/sr)")
    which = "all wavelengths" if wavelength is None else f"wavelength {wavelength}"
    ax.set_title(f"Intensity '{field.name}', {which}")
    return ax
