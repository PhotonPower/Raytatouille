"""Non-sequential ray tracing (rtt-nonseq, ADR 0057): sources, bodies, triangle meshes
(ADR 0061) and detectors from the section ``nonsequential`` of a system (schema 0.14; meshes
from 0.17, built with mesh_from_arrays or mesh_from_stl).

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

import os
import struct
from typing import Any

import numpy as np
import numpy.typing as npt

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
    VolumeStepKind,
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
    "VolumeStepKind",
    "mesh_from_arrays",
    "mesh_from_stl",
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


def mesh_from_arrays(
    nodes: npt.ArrayLike,
    triangles: npt.ArrayLike,
    *,
    name: str,
    material: str | None = None,
    interaction: dict[str, Any] | None = None,
    pose: dict[str, Any] | None = None,
    relative_to: str | None = None,
    scatter: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """An entry of ``nonsequential.meshes`` (schema 0.17, ADR 0061) from arrays.

    ``nodes`` is (N, 3) in mm, ``triangles`` (M, 3) with 0-based vertex indices, counter-clockwise
    seen from outside, e.g. ``nurbforge.mesh.bem_mesh(shell, order=1)``. ``material``,
    ``interaction`` (as at a surface, e.g. ``{"type": "absorber"}``; None: Fresnel), ``pose``,
    ``relative_to`` and ``scatter`` are written as given and omitted when None. Returns a dict
    for the file (flat lists, row by row); validate checks closedness, orientation and nesting
    (nonsequential.mesh_*) when the system is loaded or compiled::

        d = json.loads(system.to_json())
        d.setdefault("nonsequential", {}).setdefault("meshes", []).append(
            rt.nonseq.mesh_from_arrays(m.nodes, m.triangles, name="part", material="SCHOTT:N-BK7"))
        system = rt.System.from_json(json.dumps(d))

    Raises ValueError for arrays that are not (N, 3) and (M, 3), a vertex that is not finite, an
    index that is not an integer, negative or out of range, or an empty name.
    """
    if not name:
        raise ValueError("mesh_from_arrays: name must not be empty")
    v = np.asarray(nodes, dtype=np.float64)
    t = np.asarray(triangles)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"mesh_from_arrays: nodes must have the shape (N, 3), not {v.shape}")
    if t.ndim != 2 or t.shape[1] != 3:
        raise ValueError(f"mesh_from_arrays: triangles must have the shape (M, 3), not {t.shape}")
    if not np.all(np.isfinite(v)):
        raise ValueError("mesh_from_arrays: a vertex is not finite")
    if t.size and not np.issubdtype(t.dtype, np.integer):
        if not np.all(np.equal(np.mod(t, 1), 0)):
            raise ValueError("mesh_from_arrays: triangle indices must be integers")
    ti = t.astype(np.int64)
    if ti.size and (ti.min() < 0 or ti.max() >= len(v)):
        raise ValueError("mesh_from_arrays: a vertex index is out of range")
    entry: dict[str, Any] = {"name": name}
    if pose is not None:
        entry["pose"] = pose
    if relative_to is not None:
        entry["relative_to"] = relative_to
    if material is not None:
        entry["material"] = material
    if interaction is not None:
        entry["interaction"] = interaction
    if scatter is not None:
        entry["scatter"] = scatter
    entry["nodes"] = [float(x) for x in v.reshape(-1)]
    entry["triangles"] = [int(i) for i in ti.reshape(-1)]
    return entry


def _stl_triangles(data: bytes) -> npt.NDArray[np.float32]:
    """The corners (M, 3, 3) of an STL file, binary or ASCII; the normals are ignored."""
    if len(data) >= 84:
        (count,) = struct.unpack_from("<I", data, 80)
        if 84 + 50 * count == len(data):  # binary: 80 bytes header, count, 50 bytes per facet
            record = np.dtype([("normal", "<f4", (3,)), ("corners", "<f4", (3, 3)),
                               ("attribute", "<u2")])
            facets = np.frombuffer(data, dtype=record, count=count, offset=84)
            return np.array(facets["corners"], dtype=np.float32)
    not_stl = "mesh_from_stl: neither a binary STL (84 + 50 count bytes) nor an ASCII STL"
    try:
        text = data.decode("ascii", errors="strict")
    except UnicodeDecodeError:
        raise ValueError(not_stl) from None
    words = text.split()
    if not words or words[0].lower() != "solid":
        raise ValueError(not_stl)
    corners: list[list[float]] = []
    try:
        for i, w in enumerate(words):
            if w.lower() == "vertex":
                corners.append([float(words[i + 1]), float(words[i + 2]), float(words[i + 3])])
    except (IndexError, ValueError):
        raise ValueError("mesh_from_stl: a vertex of the ASCII STL lacks three numbers") from None
    if len(corners) % 3 != 0:
        raise ValueError("mesh_from_stl: the number of vertices is not a multiple of 3")
    # ASCII numbers as float32, the precision of the format, so that both forms weld alike
    return np.asarray(corners, dtype=np.float32).reshape(-1, 3, 3)


def mesh_from_stl(
    path: str | os.PathLike[str],
    *,
    name: str,
    material: str | None = None,
    interaction: dict[str, Any] | None = None,
    pose: dict[str, Any] | None = None,
    relative_to: str | None = None,
    scatter: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """An entry of ``nonsequential.meshes`` from an STL file (binary or ASCII; ADR 0061, point 2).

    Vertices are welded only where they are bitwise equal (float32, no tolerance; -0.0 counts as
    +0.0, decision on #460); the STL normals are ignored, the orientation follows from the order of the corners (counter-clockwise
    seen from outside). The other arguments as in mesh_from_arrays. An STL from a display
    tessellation is often not watertight; validate then reports nonsequential.mesh_open.

    Raises ValueError for a file that is no STL or has no facet, and as mesh_from_arrays;
    OSError if the file cannot be read.
    """
    with open(path, "rb") as f:
        corners = _stl_triangles(f.read())
    if len(corners) == 0:
        raise ValueError("mesh_from_stl: the file has no facet")
    # -0.0 + 0.0 = +0.0: a signed zero welds with the other one (decision on #460)
    flat = corners.reshape(-1, 3) + np.float32(0.0)
    # weld bitwise equal float32 vertices, in the order of their first appearance
    keys = np.ascontiguousarray(flat).view(np.dtype((np.void, 12))).reshape(-1)
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    nodes = flat[first[order]].astype(np.float64)
    triangles = rank[inverse.reshape(-1)].reshape(-1, 3)
    return mesh_from_arrays(nodes, triangles, name=name, material=material,
                            interaction=interaction, pose=pose, relative_to=relative_to,
                            scatter=scatter)
