"""rt.nonseq.trace (ADR 0057, point 10; #450, decision 17): the section ``nonsequential`` of a
system as a NonseqResult with NumPy fields, the balance as arrays, the face table, the cell edges
and the ray path report; threads, cancellation and progress as in the other runs. The C++ side
of the same calls is compared byte for byte in test_result_json.py."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from conftest import CATALOG_DIR, REFERENCE_DIR

import raytatouille as rt

M9 = REFERENCE_DIR / "m9"


def _load(name: str, rays: int | None = None) -> rt.System:
    system = rt.load(M9 / f"{name}.rtt.json")
    if rays is not None:
        system = rt.apply_patch(system, [{"op": "replace", "path": "/nonsequential/sources/0/rays",
                                          "value": rays}])
    return system


def test_plate_full_gives_the_multiple_reflection_transmission() -> None:
    # T = (1 - R)/(1 + R) for normal incidence (Whittaker and Gehring, arXiv:1012.3677, Eq. (3)),
    # R = ((n - n0)/(n + n0))^2 (Byrnes, arXiv:1603.02720v5, Eqs. (1)-(6), (23)); n0 of the air
    # around the plate and n = 1.5 from the compiled media.
    system = _load("plate_full")
    media = {m.reference: m.index[0].real for m in rt.compile(system).media}
    n0, n = media["AIR"], media["CONST:1.5"]
    assert n0 > 1.0  # guard: the environment is air, not vacuum
    result = rt.nonseq.trace(system)
    r = ((n - n0) / (n + n0)) ** 2
    b = result.balance
    assert abs(b.detected[0, 0].sum() - (1.0 - r) / (1.0 + r)) < 1e-14
    sinks = (b.detected.sum(axis=2) + b.absorbed.sum(axis=2) + b.volume + b.escaped + b.cut
             + b.not_modelled)
    assert np.allclose(sinks, b.source, rtol=0.0, atol=1e-14)
    assert result.detectors[0].hits[0].sum() > 16  # guard: the multiple passes reach it too
    assert not result.cancelled


def test_volume_scatter_is_refused_until_the_tracer_models_it() -> None:
    # ADR 0062, point 2 (transition): a section with volume_scatter is not run as if the body did
    # not scatter. Content guard: the file has it at the body and at the mesh, and the same
    # section without the entries runs.
    system = _load("volume_diffuser", rays=100)
    section = system.nonsequential
    assert section is not None
    assert section.bodies[0].volume_scatter is not None
    assert section.meshes[0].volume_scatter is not None
    assert rt.validate(system) == []
    with pytest.raises(ValueError, match="volume_scatter"):
        rt.nonseq.trace(system)
    plain = rt.apply_patch(system, [
        {"op": "remove", "path": "/nonsequential/bodies/0/volume_scatter"},
        {"op": "remove", "path": "/nonsequential/meshes/0/volume_scatter"}])
    result = rt.nonseq.trace(plain)
    assert result.balance.source[0, 0] > 0.0


def test_the_result_has_names_arrays_and_edges() -> None:
    result = rt.nonseq.trace(_load("light_guide"))
    assert isinstance(result, rt.nonseq.NonseqResult)
    assert result.sources == ["point"]
    assert result.wavelengths_um.tolist() == [0.5876]
    faces = result.faces
    assert len(faces) == 4
    assert faces.kind == [rt.nonseq.FaceKind.BODY, rt.nonseq.FaceKind.BODY,
                          rt.nonseq.FaceKind.MANTLE, rt.nonseq.FaceKind.DETECTOR]
    assert faces.surface_id == ["R.S1", "R.S2", "R.S1", "IMG"]
    assert faces.element == ["R", "R", "R", "image"]
    assert faces.surface.dtype == np.uint32 and faces.segment.tolist() == [0, 0, 0, 0]
    field = result.detectors[0]
    assert (field.name, field.kind) == ("end", rt.nonseq.DetectorKind.IRRADIANCE)
    assert field.value.shape == field.hits.shape == field.weights.shape == (1, 1, 1)
    assert field.value.dtype == np.float64 and field.hits.dtype == np.uint64
    assert field.hits[0, 0, 0] == 400
    assert field.row_edges.tolist() == field.col_edges.tolist() == [-2.00001, 2.00001]
    assert field.cell_size.tolist() == [(2 * 2.00001) * (2 * 2.00001)]
    # E = Phi / A_pixel (PBRT 4ed, §4.1, Eq. (4.1)): the whole 1 W on the one pixel
    assert field.value[0, 0, 0] == pytest.approx(1.0 / field.cell_size[0], rel=1e-12)
    b = result.balance
    assert b.source.shape == (1, 1) and b.detected.shape == (1, 1, 4)
    assert b.detected[0, 0, 3] == pytest.approx(1.0, abs=1e-12)
    end = result.paths[0].endpoints[0]
    assert (end.end, end.face) == (rt.nonseq.PathEnd.DETECTED, 3)
    path = end.paths[0]
    assert path.kinds[0] == rt.model.EventKind.REFRACT and rt.model.EventKind.REFLECT in path.kinds
    assert path.faces.dtype == np.uint32 and path.orders.dtype == np.int32
    assert set(path.faces.tolist()) <= {0, 1, 2}  # body faces and the mantle, not the detector
    assert 2 in path.faces.tolist()  # guard: TIR at the mantle
    assert path.share == pytest.approx(path.power / result.paths[0].source)


def test_intensity_cells_and_escaped_paths() -> None:
    result = rt.nonseq.trace(_load("point_intensity", rays=400))
    field = result.detectors[0]
    assert (field.name, field.kind) == ("far", rt.nonseq.DetectorKind.INTENSITY)
    assert field.value.shape == (1, 10, 8)
    theta_max = math.radians(60.0)
    assert field.row_edges.tolist() == [theta_max * (k / 10) for k in range(11)]
    assert field.col_edges.tolist() == [2 * math.pi * (k / 8) for k in range(9)]
    assert field.row_edges[-1] == theta_max and field.col_edges[-1] == 2 * math.pi
    assert field.cell_size.shape == (10,)
    assert field.hits.sum() == 400
    escaped = [e for e in result.paths[0].endpoints if e.end == rt.nonseq.PathEnd.ESCAPED]
    assert len(escaped) == 1 and escaped[0].face is None
    assert escaped[0].power == pytest.approx(1.5, rel=1e-12)


def test_threads_do_not_change_the_result() -> None:
    system = _load("plate_monte_carlo", rays=10000)  # three blocks of 4096
    one = rt.nonseq.trace(system, threads=1).to_json()
    four = rt.nonseq.trace(system, threads=4).to_json()
    assert one == four
    assert '"REFLECT"' in one  # guard: Monte Carlo chose reflected branches


def test_cancel_and_progress() -> None:
    system = _load("plate_monte_carlo", rays=10000)
    token = rt.CancelToken()
    token.cancel()
    cancelled = rt.nonseq.trace(system, cancel=token)
    assert cancelled.cancelled and cancelled.rays == 0
    calls: list[tuple[int, int, str]] = []
    done = rt.nonseq.trace(system, progress=lambda d, t, s: calls.append((d, t, s)))
    assert not done.cancelled and done.rays == 10000
    assert calls and {s for _, _, s in calls} == {"nonsequential trace"}
    assert calls[-1][0] == calls[-1][1] == 10000


def test_without_section_and_options_of_compile() -> None:
    with pytest.raises(ValueError, match="no section 'nonsequential'"):
        rt.nonseq.trace(rt.load(REFERENCE_DIR / "m1" / "singlet_const.rtt.json"))
    with pytest.raises(rt.errors.CompileError, match="config.unknown"):
        rt.nonseq.trace(_load("plate_full"), configuration="none")
    with pytest.raises(ValueError, match="threads"):
        rt.nonseq.trace(_load("plate_full"), threads=0)
    plain = rt.nonseq.trace(_load("plate_full")).to_json()
    library: Any = rt.MaterialLibrary()
    assert rt.nonseq.trace(_load("plate_full"), materials=library,
                           coatings=rt.CoatingLibrary(), configuration=0).to_json() == plain


def test_a_detector_that_is_no_rectangle_is_a_value_error() -> None:
    # The scene error of the run (ADR 0057, Nachtrag PR 4, b) with its code in the message.
    system = rt.apply_patch(_load("light_guide"), [
        {"op": "replace", "path": "/root/children/1/surfaces/0/aperture",
         "value": {"type": "circular", "radius": 2.0}}])
    with pytest.raises(ValueError, match=r"nonseq\.detector_aperture"):
        rt.nonseq.trace(system)


def test_scattering_tracks_flags_and_bsdf_tables() -> None:
    # Surface scattering (ADR 0060; #459 PR 6): m9/plate_scatter has Gauss and ABg with target
    # aid and Russian roulette; the balance closes with the signed tracks roulette and target,
    # scattered is a flow per face, a path step carries its flag and a killed branch ends as
    # ROULETTE.
    system = _load("plate_scatter", 300)
    system = rt.apply_patch(system, [{"op": "add", "path": "/nonsequential/report_min_share",
                                      "value": 0.0}])
    result = rt.nonseq.trace(system)
    b = result.balance
    sinks = (b.detected.sum(axis=2) + b.absorbed.sum(axis=2) + b.volume + b.escaped + b.cut
             + b.not_modelled + b.roulette + b.target)
    assert np.allclose(sinks, b.source, rtol=0.0, atol=1e-12)
    assert b.scattered.shape == b.passed.shape
    assert b.scattered.sum() > 0.0 and b.roulette[0, 0] != 0.0
    ends = [e for report in result.paths for e in report.endpoints]
    assert any(e.end == rt.nonseq.PathEnd.ROULETTE for e in ends)
    paths = [p for e in ends for p in e.paths]
    assert all(p.scattered.dtype == np.bool_ and p.scattered.shape == p.orders.shape
               for p in paths)
    assert any(p.scattered.any() for p in paths)
    # a BSDF table needs its catalogue (scatter.table_unknown otherwise)
    table = rt.apply_patch(system, [
        {"op": "replace", "path": "/root/children/0/surfaces/0/scatter/reflect",
         "value": {"type": "table", "name": "DEMO:LAMBERT_20"}}])
    with pytest.raises(rt.CompileError, match="scatter.table_unknown"):
        rt.nonseq.trace(table)
    bsdfs = rt.BsdfLibrary()
    bsdfs.add_catalog(CATALOG_DIR / "bsdf" / "demo.json")
    assert "DEMO:LAMBERT_20" in bsdfs and "DEMO:NONE" not in bsdfs
    traced = rt.nonseq.trace(table, bsdfs=bsdfs)
    assert traced.balance.scattered.sum() > 0.0
    assert rt.compile(table, bsdfs=bsdfs) is not None  # rt.compile takes bsdfs= as well


def test_a_malformed_bsdf_catalog_is_a_bsdf_catalog_error(tmp_path: Any) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text('{"format": "raytatouille-bsdf", "schema_version": "0.1.0", "catalog": "X", '
                   '"bsdfs": [{"name": "A"}]}', encoding="utf-8")
    with pytest.raises(rt.BsdfCatalogError) as e:
        rt.BsdfLibrary().add_catalog(bad)
    assert e.value.pointer == "/bsdfs/0" and e.value.file.endswith("bad.json")
