"""Non-sequential ray tracing (rtt-nonseq, ADR 0057): sources, bodies and detectors from the
section ``nonsequential`` of a system (schema 0.14).

Rays start at the sources, split at every hit by Monte Carlo or full splitting and end on a
detector, absorbed, escaped, cut or not modelled. The result has the detector fields (irradiance
in W/mm^2, intensity in W/sr), the power balance per source and wavelength in W, the faces of the
scene and the ray path report::

    import raytatouille as rt

    system = rt.load("plate_full.rtt.json")
    result = rt.nonseq.trace(system)
    screen = result.detectors[0]
    print(screen.name, screen.value.shape)   # (wavelengths, rows, cols)
    b = result.balance
    print(b.source[0, 0], b.detected[0, 0].sum(), b.escaped[0, 0])
    for end in result.paths[0].endpoints:
        print(end.end, end.face, end.power)

Results are bitwise the same for every number of ``threads`` (blocks of 4096 start rays, summed
in block order). ``cancel`` (a CancelToken) ends the run after the current blocks with
``result.cancelled`` True and the finished blocks, not with an exception;
``progress(done, total, stage)`` is called with the stage "nonsequential trace" (as in
raytatouille.trace). The result format is raytatouille-result (``result.to_json()``, type
NonseqResult); the command line writes the same with ``rtt nonseq``.
"""

from __future__ import annotations

from . import _core
from ._core import (
    BsdfLibrary,
    CoatingLibrary,
    DetectorKind,
    FaceKind,
    MaterialLibrary,
    NonseqBalance,
    NonseqDetectorField,
    NonseqFaces,
    NonseqPathEndpoint,
    NonseqPathReport,
    NonseqRayPath,
    NonseqResult,
    PathEnd,
    System,
)
from .trace import CancelToken, ProgressCallback

__all__ = [
    "DetectorKind",
    "FaceKind",
    "NonseqBalance",
    "NonseqDetectorField",
    "NonseqFaces",
    "NonseqPathEndpoint",
    "NonseqPathReport",
    "NonseqRayPath",
    "NonseqResult",
    "PathEnd",
    "trace",
]


def trace(
    system: System,
    *,
    materials: MaterialLibrary | None = None,
    coatings: CoatingLibrary | None = None,
    bsdfs: BsdfLibrary | None = None,
    configuration: int | str = 0,
    threads: int | None = None,
    cancel: CancelToken | None = None,
    progress: ProgressCallback | None = None,
) -> NonseqResult:
    """Traces the section ``system.nonsequential`` (ADR 0057, point 10; #450, decision 17).

    ``system`` is compiled with ``materials`` (None: only VACUUM, AIR and CONST:), ``coatings``,
    ``bsdfs`` (the BSDF tables of the scattering model ``table``, ADR 0060) and ``configuration``
    (index or name) as in rt.compile; a source or intensity detector with
    ``relative_to`` moves with its node in that configuration. Sources, detectors, bodies, stops
    and the options (splitting, seed, max_depth, min_relative_power, report_min_share,
    scatter_rays, roulette) come from the section; surfaces scatter with their field ``scatter``
    (ADR 0060).

    The result (NonseqResult) holds, in the order of the section:

    - ``detectors``: one NonseqDetectorField per detector with ``value``, ``hits`` and
      ``weights`` of shape (wavelengths, rows, cols) and the cell boundaries ``row_edges`` and
      ``col_edges`` (irradiance: local y and x of the detector surface in mm; intensity: theta
      and phi in rad);
    - ``balance``: NonseqBalance with arrays (sources, wavelengths) and (sources, wavelengths,
      faces) in W; source = detected + absorbed (summed over the faces) + volume + escaped +
      cut + not_modelled + roulette + target up to rounding; ``passed`` and ``scattered`` are
      flows per face, not part of the sum;
    - ``faces``: the faces of the scene (NonseqFaces); the face indices of the balance and of
      the paths refer to it;
    - ``paths``: the ray path report per source (NonseqPathReport).

    Raises ValueError if the system has no section ``nonsequential``, for a detector surface that
    is not a rectangular plane (codes nonseq.detector_aperture, nonseq.detector_shape in the
    message) or another input the run rejects; CompileError if the system is invalid or does not
    compile. Every warning of compile is also issued as RaytatouilleWarning.
    """
    section = system.nonsequential
    if section is None:
        raise ValueError("rt.nonseq.trace: the system has no section 'nonsequential'")
    compiled = _core.compile(system, materials, coatings, configuration=configuration,
                             bsdfs=bsdfs)
    return _core.nonseq_trace(compiled, section, threads, cancel, progress)
