"""raytatouille.field (#469; ADR 0059, point 10): the API, the result types DebyePsf and
FieldReference, the reference files of Fieldtracing and the warnings.

The physics is tested in C++ (libs/rtt-field/tests); here: the Python API reaches the same
reference values, the result format round trip and the warnings.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest
from conftest import REFERENCE_DIR

import raytatouille as rt

FIELD_DIR = REFERENCE_DIR / "field"


def lens() -> rt.CompiledSystem:
    return rt.compile(rt.load(REFERENCE_DIR / "m6" / "planoconvex_f10.rtt.json"))


@pytest.mark.parametrize("file", sorted(FIELD_DIR.glob("*.result.json")), ids=lambda p: p.stem)
def test_every_reference_file_loads_and_round_trips(file: Path) -> None:
    ref = rt.field.load_reference(file)
    assert ref.case == file.name.removesuffix(".result.json")
    raw = json.loads(file.read_text(encoding="utf-8"))
    assert raw["type"] == "FieldReference"
    assert raw["schema_version"] == "0.1.13"  # Fieldtracing's writer; read as any 0.1.x
    back = rt.results.load_json(ref.to_json())
    assert back.type == "FieldReference"
    assert back.schema_version == rt.results.SCHEMA_VERSION == "0.1.28"
    assert rt.results.load_json(rt.results.encode_json("FieldReference", back.data)).data.keys() \
        == ref.to_dict().keys()
    for key in ("expected", "inputs"):
        for name, value in ref.to_dict()[key].items():
            again = back.data[key][name]
            if isinstance(value, np.ndarray):
                assert again.dtype == value.dtype
                assert again.tobytes() == value.tobytes()


def test_field_operator_reaches_the_plate_reference() -> None:
    ref = rt.field.load_reference(FIELD_DIR / "field_operator_plate.result.json")
    prt, weight, direction = ref.inputs["prt"], ref.inputs["weight"], ref.inputs["direction"]
    expected = ref.expected["operator"]
    assert weight[0] != weight[3]  # content guard: four different angles
    rel, tol = ref.tolerance["rel"], ref.tolerance["abs"]
    for q in range(4):
        k = list(direction[q])
        m = rt.field.field_operator(prt[q], weight=float(weight[q]), direction_in=k,
                                    direction_out=k)
        assert m.shape == (3, 3) and m.dtype == np.complex128
        assert np.all(np.abs(m - expected[q]) <= tol + rel * np.abs(expected[q]))


def test_field_operator_checks_its_input() -> None:
    with pytest.raises(ValueError):
        rt.field.field_operator(np.eye(2))
    with pytest.raises(ValueError):
        rt.field.field_operator(np.eye(3), n_in=0.0)
    with pytest.raises(ValueError, match="direction_out"):
        rt.field.field_operator(np.eye(3), direction_out=[0.0, 1.0])


def test_debye_psf_result_and_round_trip() -> None:
    psf = rt.field.debye_psf(lens(), 10.0, rings=12, n=32, pad=2)
    assert isinstance(psf, rt.field.DebyePsf)
    assert 0.6 < psf.strehl < 0.9
    f = psf.field
    assert f.values.shape == (64, 64, 3) and f.values.dtype == np.complex128
    assert f.x.shape == (64,) and f.x[32] == 0.0
    assert np.allclose(np.diff(f.x), f.step)
    assert f.domain == rt.field.Domain.SPACE
    assert psf.warnings == []
    data = psf.to_dict()
    assert list(data) == ["field", "strehl", "z_image", "exit_z", "sin_max", "fresnel_number",
                          "warnings"]
    assert data["field"]["domain"] == "SPACE"
    back = rt.results.load_json(psf.to_json())
    assert back.type == "DebyePsf"
    assert back.data["strehl"] == psf.strehl
    assert back.data["field"]["values"].tobytes() == f.values.tobytes()


def test_trace_field_columns_and_status() -> None:
    r = rt.field.trace_field(lens(), 50.0, rays="hexapolar:6", jones=[0, 1, 0])
    f = r.field
    n = len(f)
    assert n == 1 + 3 * 6 * 7
    assert f.points.shape == (n, 2) and f.gradient.shape == (n, 2)
    assert f.hessian.shape == (n, 2, 2) and f.amplitude.shape == (n, 3)
    assert f.status.dtype == np.uint8
    assert np.all(f.status == int(rt.field.SampleStatus.OK))
    assert list(r.meshed) == list(range(n))
    assert r.jacobian.determinant.shape == (n,)
    assert np.max(np.abs(f.amplitude[:, 0])) < 1e-3 < np.max(np.abs(f.amplitude[:, 1]))
    assert f.refractive_index == 1.0 and f.wavelength_um == 0.5876
    with pytest.raises(ValueError):
        rt.field.trace_field(lens(), 50.0, jones=[1, 0])


def test_a_mirror_path_warns() -> None:
    mirror = rt.compile(rt.load(REFERENCE_DIR / "m6" / "paraboloid_f10.rtt.json"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = rt.field.trace_field(mirror, -80.0, rays="hexapolar:4")
    codes = [w.message.code for w in caught if isinstance(w.message, rt.errors.RaytatouilleWarning)]
    assert codes == ["field.maslov_mirrors"]
    assert [d.code for d in r.warnings] == ["field.maslov_mirrors"]
    assert r.warnings[0].location == "/paths/0"
    assert caught[0].filename == __file__


def test_a_small_fresnel_number_warns() -> None:
    with pytest.warns(rt.errors.RaytatouilleWarning, match=r"field\.debye_small_fresnel"):
        psf = rt.field.debye_psf(lens(), 106.36286919831225 - 1.0, rings=12, n=32, pad=1)
    assert psf.fresnel_number < 15.0
    assert [d.location for d in psf.warnings] == ["/paths/0"]


def test_path_by_name_and_errors() -> None:
    a = rt.field.debye_psf(lens(), 10.0, "main", rings=6, n=16, pad=1)
    b = rt.field.debye_psf(lens(), 10.0, 0, rings=6, n=16, pad=1)
    assert a.strehl == b.strehl
    with pytest.raises(ValueError):
        rt.field.debye_psf(lens(), 10.0, "nope")
    with pytest.raises(ValueError):
        rt.field.debye_psf(lens(), 200.0)  # behind the image plane
    with pytest.raises(ValueError):
        rt.field.debye_psf(lens(), 10.0, rings=0)
    with pytest.raises(ValueError):
        rt.field.debye_psf(lens(), 10.0, n=-1)
    with pytest.raises(ValueError):
        rt.field.trace_field(lens(), 50.0, field=-1)
    # the mesh options reach the trace: an edge limit below the ray spacing leaves no mesh
    with pytest.raises(ValueError):
        rt.field.debye_psf(lens(), 10.0, rings=6, n=16, pad=1, max_edge_mm=1e-6)


def test_load_reference_rejects_unknown_keys(tmp_path: Path) -> None:
    data = json.loads((FIELD_DIR / "debye_airy.result.json").read_text(encoding="utf-8"))
    data["data"]["extra"] = 1
    bad = tmp_path / "bad.result.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="extra"):
        rt.field.load_reference(bad)


def test_plan_propagation_result_and_round_trip() -> None:
    field = rt.field.trace_field(lens(), 10.0, rays="hexapolar:12").field
    with pytest.warns(rt.errors.RaytatouilleWarning, match=r"field\.axis_zone"):
        plan = rt.field.plan_propagation(field, 5.0, stop=rt.field.circular_aperture(4.0))
    assert isinstance(plan, rt.field.FieldPlan)
    assert plan.method == "sft" and "SFT" in plan.reason
    assert set(plan.budget) == {"hard_edge_grid", "interpolation", "phase_taylor"}
    assert plan.budget["hard_edge_grid"] == 0.4 / plan.parameters["q"]
    assert plan.predicted_error() == pytest.approx(sum(plan.budget.values()), rel=1e-15)
    assert plan.parameters["samples"] % 2 == 0 and plan.parameters["axis_zone_mm"] > 0.0
    assert [d.code for d in plan.warnings] == ["field.axis_zone"]
    s = plan.situation
    assert s.fresnel_min <= s.fresnel_max and s.sft_samples < s.fft_samples
    data = plan.to_dict()
    assert list(data) == ["method", "reason", "situation", "budget", "predicted_error",
                          "parameters", "warnings"]
    back = rt.results.load_json(plan.to_json())
    assert back.type == "FieldPlan" and back.schema_version == "0.1.28"
    assert back.data["budget"] == plan.budget
    assert back.data["situation"]["curvature_radius_mm"] == math.inf


def test_plan_propagation_options_and_errors() -> None:
    field = rt.field.trace_field(lens(), 10.0, rays="hexapolar:12").field
    geometric = rt.field.plan_propagation(field, 5.0)  # no stop: away from edges
    assert geometric.method == "geometric" and geometric.warnings == []
    assert set(geometric.budget) == {"stationary_phase", "edge_wave"}
    # a rectangular stop has no axis zone: no warning
    forced = rt.field.plan_propagation(field, 5.0, stop=rt.field.rectangular_aperture(3.0, 2.0),
                                       method="fft")
    assert forced.method == "fft" and forced.reason.startswith("forced")
    rect = rt.field.rectangular_aperture(3.0, 2.0)
    assert rect.shape == "rectangular" and rect.size_mm == 2.0
    assert rect.inside(2.9, -1.9) and not rect.inside(0.0, 2.1)
    assert rect.edge_distance(0.0, 0.0) == 2.0
    with pytest.raises(ValueError, match="unknown method"):
        rt.field.plan_propagation(field, 5.0, method="magic")
    with pytest.raises(ValueError):
        rt.field.plan_propagation(field, 0.0)
    with pytest.raises(ValueError):
        rt.field.plan_propagation(field, 5.0, stop=rt.field.circular_aperture(0.001, 0.0005))
    with pytest.raises(ValueError):
        rt.field.plan_propagation(field, 5.0, focus_samples=4)
    with pytest.raises(ValueError):
        rt.field.circular_aperture(1.0, 2.0)
