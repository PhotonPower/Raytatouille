"""Field tracing from Python is bitwise equal to C++ (#469; ADR 0059, point 10).

rtt_py_reference (field_cases.cpp) runs the same calls and writes every result as named .npy
arrays; the flatten_* functions below build the same arrays from the Python results. Systems:
m6/planoconvex_f10 (Debye PSF and the field from rays with y polarization) and
m6/paraboloid_f10 (a mirror path: the warning field.maslov_mirrors), one field operator of a
tilted ray, the plan of a stop and a propagation (#471) and the field behind an intermediate
stop of m11/two_lenses_stop, by rays and by the plan's operators (#473).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from conftest import REFERENCE_DIR, REFERENCE_EXE

import raytatouille as rt

pytestmark = [
    pytest.mark.skipif(REFERENCE_EXE is None,
                       reason="RTT_PY_REFERENCE_EXE not set (run through ctest in the build tree)"),
    pytest.mark.filterwarnings(
        r"ignore:warning \[field\.maslov_mirrors\]:raytatouille.errors.RaytatouilleWarning"),
]

Arrays = dict[str, npt.NDArray[Any]]
Systems = dict[str, rt.CompiledSystem]


def f8(values: Any) -> npt.NDArray[np.float64]:
    return np.array(values, dtype=np.float64).ravel()


def u8(values: Any) -> npt.NDArray[np.uint64]:
    return np.array(values, dtype=np.uint64).ravel()


def c16(values: Any) -> npt.NDArray[np.complex128]:
    return np.array(values, dtype=np.complex128).ravel()


# Flattening; names and order as the write_* functions in field_cases.cpp.

def flatten_ray_field(r: rt.field.RayField) -> Arrays:
    f = r.field
    return {
        "points": f8(f.points), "phase": f8(f.phase), "gradient": f8(f.gradient),
        "hessian": f8(f.hessian), "amplitude": c16(f.amplitude), "status": u8(f.status),
        "scalars": f8([f.wavelength_um, f.refractive_index]), "meshed": u8(r.meshed),
        "determinant": f8(r.jacobian.determinant), "area_ratio": f8(r.jacobian.area_ratio),
        "matrix": f8(r.jacobian.matrix), "triangles": u8(r.jacobian.triangles),
        "maslov": u8(r.jacobian.maslov),
        "warnings": u8([len(r.warnings)]),
    }


def flatten_psf(p: rt.field.DebyePsf) -> Arrays:
    return {
        "values": c16(p.field.values),
        "scalars": f8([p.strehl, p.z_image, p.exit_z, p.sin_max, p.fresnel_number,
                       p.field.step]),
        "ints": u8([p.field.n, len(p.warnings)]),
    }


_METHODS = ("lpia", "rigorous", "geometric", "sft", "fft", "mixed", "debye", "rayleigh_sommerfeld")


def flatten_plan(p: rt.field.FieldPlan) -> Arrays:
    s = p.situation
    return {
        "situation": f8([s.fresnel_min, s.fresnel_max, s.edge_ratio, s.target_fresnel,
                         s.fresnel_number, s.fft_samples, s.sft_samples, float(s.interface),
                         s.curvature_radius_mm, s.wavelength_mm]),
        "budget": f8([p.budget[k] for k in sorted(p.budget)] + [p.predicted_error()]),
        "parameters": f8([p.parameters[k] for k in sorted(p.parameters)]),
        "ints": u8([_METHODS.index(p.method), len(p.warnings)]),
    }


def flatten_gridless(f: rt.field.GridlessField) -> Arrays:
    return {
        "points": f8(f.points), "phase": f8(f.phase), "gradient": f8(f.gradient),
        "hessian": f8(f.hessian), "amplitude": c16(f.amplitude), "status": u8(f.status),
        "scalars": f8([f.wavelength_um, f.refractive_index]),
    }


def flatten_gridded(g: rt.field.GriddedField) -> Arrays:
    c, lat = g.curvature, g.lattice
    return {
        "values": c16(g.values),
        "grid": f8([g.step, c[0, 0], c[0, 1], c[1, 0], c[1, 1], lat[0, 0], lat[0, 1], lat[1, 0],
                    lat[1, 1], g.wavelength_um, g.refractive_index]),
        "ints": u8([g.n, 0 if g.domain == rt.field.Domain.SPACE else 1]),  # Domain as in C++
    }


def flatten_system(r: rt.field.SystemField) -> Arrays:
    out = (flatten_gridless(r.field) if isinstance(r.field, rt.field.GridlessField)
           else flatten_gridded(r.field))
    out["decision"] = f8([r.edge_ratio, 0.0 if r.plan is None else r.plan.predicted_error()])
    out["counts"] = u8([int(r.rays), len(r.log), len(r.warnings)])
    return out


def two_lenses_stop() -> rt.CompiledSystem:
    """m11/two_lenses_stop (#473); its paths back and free start behind the stop element
    (stop.not_on_path, expected)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", r"warning \[stop\.not_on_path\]",
                                rt.errors.RaytatouilleWarning)
        return rt.compile(rt.load(REFERENCE_DIR / "m11" / "two_lenses_stop.rtt.json"))


def tilted_operator() -> npt.NDArray[np.complex128]:
    """As in field_cases.cpp."""
    prt = np.array([[0.9 + 0.1j, 0.05, 0.02j], [-0.04, 0.95 - 0.03j, 0.01],
                    [0.0, 0.02 + 0.01j, 1.0]])
    k = np.array([0.1, -0.2, 1.0])
    k = k / np.linalg.norm(k)
    return rt.field.field_operator(prt, weight=0.8, direction_out=list(k), n_out=1.5,
                                   area_ratio=0.25, maslov=2)


def systems() -> Systems:
    return {"lens": rt.compile(rt.load(REFERENCE_DIR / "m6" / "planoconvex_f10.rtt.json")),
            "mirror": rt.compile(rt.load(REFERENCE_DIR / "m6" / "paraboloid_f10.rtt.json")),
            "two": two_lenses_stop()}


CASES: dict[str, Callable[[Systems], Arrays]] = {
    "planoconvex_psf": lambda s: flatten_psf(
        rt.field.debye_psf(s["lens"], 10.0, rings=12, n=32, pad=2)),
    "planoconvex_trace_field": lambda s: flatten_ray_field(
        rt.field.trace_field(s["lens"], 50.0, rays="hexapolar:8", jones=[0, 1, 0])),
    "paraboloid_trace_field": lambda s: flatten_ray_field(
        rt.field.trace_field(s["mirror"], -80.0, rays="hexapolar:4")),
    "field_operator": lambda s: {"values": c16(tilted_operator())},
    "planoconvex_plan": lambda s: flatten_plan(rt.field.plan_propagation(
        rt.field.trace_field(s["lens"], 10.0, rays="hexapolar:12").field, 5.0,
        stop=rt.field.rectangular_aperture(3.0, 2.0))),
    "two_lenses_rays": lambda s: flatten_system(rt.field.trace_system_field(
        s["two"], "front", 30.0, rt.field.circular_aperture(6.5), "back", 70.0, rays="grid:15")),
    "two_lenses_wave": lambda s: flatten_system(rt.field.trace_system_field(
        s["two"], "front", 30.0, rt.field.rectangular_aperture(1.5, 1.5), "free", 40.0,
        rays="grid:31")),
}


@pytest.fixture(scope="module")
def compiled_systems() -> Systems:
    return systems()


@pytest.mark.parametrize("name", list(CASES))
def test_field_results_equal_cpp_bitwise(name: str, cpp_dir: Path,
                                         compiled_systems: Systems) -> None:
    results = CASES[name](compiled_systems)
    expected_files = sorted(cpp_dir.glob(f"{name}.*.npy"))
    assert sorted(f"{name}.{k}.npy" for k in results) == [f.name for f in expected_files]
    for array, actual in results.items():
        expected = np.load(cpp_dir / f"{name}.{array}.npy")
        assert actual.dtype == expected.dtype, array
        assert actual.shape == expected.shape, array
        assert actual.tobytes() == expected.tobytes(), array


def test_the_cases_have_content(compiled_systems: Systems) -> None:
    """The compared arrays carry content (AGENTS.md): an aberrated PSF, a y-polarized field with
    rays that arrived, a mirror path with its warning and an operator with the factor -1 of
    mu = 2."""
    psf = CASES["planoconvex_psf"](compiled_systems)
    assert 0.6 < psf["scalars"][0] < 0.9  # spherical aberration
    assert np.max(np.abs(psf["values"])) > 0.0
    lens = CASES["planoconvex_trace_field"](compiled_systems)
    assert np.all(lens["status"] == int(rt.field.SampleStatus.OK))
    assert np.max(np.abs(lens["amplitude"][1::3])) > 1.0  # E_y dominates
    assert np.max(np.abs(lens["amplitude"][0::3])) < 1e-3
    m = lens["matrix"].reshape(-1, 2, 2)  # d rho_2 / d rho_1 of a converging lens: not symmetric
    assert np.max(np.abs(m[:, 0, 1] - m[:, 1, 0])) > 0.0 and lens["triangles"].size > 0
    mirror = CASES["paraboloid_trace_field"](compiled_systems)
    assert mirror["warnings"][0] == 1
    op = CASES["field_operator"](compiled_systems)["values"].reshape(3, 3)
    assert op[0, 0].real < 0.0  # exp(-i pi) of mu = 2


def test_the_plan_case_has_content(compiled_systems: Systems) -> None:
    """The plan of the bitwise case (#471): a grid method with the hard-edge term in its budget
    and no warning (a rectangular stop has no axis zone)."""
    plan = CASES["planoconvex_plan"](compiled_systems)
    assert plan["ints"][0] in (_METHODS.index("sft"), _METHODS.index("fft"))
    assert plan["ints"][1] == 0
    assert plan["budget"][-1] > 0.0 and plan["parameters"].size > 3


def test_the_system_cases_have_content(compiled_systems: Systems) -> None:
    """The cases of trace_system_field (#473): rays behind the wide stop (a converging field,
    edge ratio > 0, one log entry); the plan's operators behind the stop in the beam (a grid with
    a non-zero field and a predicted error)."""
    rays = CASES["two_lenses_rays"](compiled_systems)
    assert rays["counts"][0] == 1 and rays["counts"][1] == 1
    assert 0.0 < rays["decision"][0] <= 0.02
    assert np.all(rays["status"] == int(rt.field.SampleStatus.OK))
    assert np.max(np.abs(rays["amplitude"][0::3])) > 0.5  # E_x
    wave = CASES["two_lenses_wave"](compiled_systems)
    assert wave["counts"][0] == 0 and wave["counts"][1] >= 2
    assert wave["decision"][1] > 0.0
    values = np.abs(wave["values"][0::3])  # E_x
    assert np.max(values) > 0.0 and np.std(values) > 0.1 * np.max(values)  # not constant
