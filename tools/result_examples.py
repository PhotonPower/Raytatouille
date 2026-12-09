"""Writes example files of the result format (ADR 0023) to tests/reference/results.

Run from the repository root with the Python package of a build on the path, e.g.:

    PYTHONPATH=build/py/python python tools/result_examples.py ToleranceItems ToleranceSensitivity \
        MonteCarloResult

Each name writes <name>.result.json with to_json(indent=1) at the current SCHEMA_VERSION. Only
the types listed here have a generator; the older examples were written by hand in their PRs
and keep their version (ADR 0023: an example is not rewritten when the format version rises).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "tests" / "reference"
CATALOGS = ROOT / "tests" / "catalogs"


def tolerance_items() -> Any:
    """expand of the M7 reference achromat with the SCHOTT catalogue (#261)."""
    import raytatouille as rt

    lib = rt.MaterialLibrary()
    lib.add_catalog(CATALOGS / "schott.agf")
    system = rt.load(REFERENCE / "m7" / "achromat_tolerances.rtt.json")
    return rt.tolerance.expand(system, materials=lib)


def tolerance_sensitivity() -> Any:
    """sensitivity of the three explicit items of the M7 reference achromat (class none), with
    the confirmation, so that the example holds TrialResult lists at both levels (#261)."""
    import raytatouille as rt

    lib = rt.MaterialLibrary()
    lib.add_catalog(CATALOGS / "schott.agf")
    system = rt.apply_patch(rt.load(REFERENCE / "m7" / "achromat_tolerances.rtt.json"), [
        {"op": "replace", "path": "/tolerances/class", "value": "none"},
        {"op": "remove", "path": "/tolerances/overrides/4"},
        {"op": "remove", "path": "/tolerances/overrides/0"},
    ])
    return rt.tolerance.sensitivity(system, materials=lib)


def monte_carlo_result() -> Any:
    """Monte Carlo of the same three items, 8 trials with the seed of the file (#261)."""
    import raytatouille as rt

    lib = rt.MaterialLibrary()
    lib.add_catalog(CATALOGS / "schott.agf")
    system = rt.apply_patch(rt.load(REFERENCE / "m7" / "achromat_tolerances.rtt.json"), [
        {"op": "replace", "path": "/tolerances/class", "value": "none"},
        {"op": "remove", "path": "/tolerances/overrides/4"},
        {"op": "remove", "path": "/tolerances/overrides/0"},
    ])
    return rt.tolerance.monte_carlo(system, materials=lib, trials=8)


def irradiance_map() -> Any:
    """Irradiance map of m1/singlet_const on IMG at field 1 (3.5 degree), 21 x 21 grid pupil,
    from the batch after the trace; 9 x 7 cells around the spot, an odd number across its symmetry
    axis x = 0 (#379)."""
    import raytatouille as rt

    cs = rt.compile(rt.load(REFERENCE / "m1" / "singlet_const.rtt.json"))
    rays = rt.trace.make_rays(cs, rt.trace.GridPupil(21), fields=[1])
    rt.trace.trace(cs, rays)
    return rt.analysis.irradiance_map(cs, rays, nx=9, ny=7, extent=(-0.18, 0.18, 5.86, 6.30))


def debye_psf() -> Any:
    """Vector Debye PSF of m6/planoconvex_f10 from an exit plane at z = 10 mm, 6 rings, 8 samples
    across the k-disc without padding: a small example of the type (#469)."""
    import raytatouille as rt

    cs = rt.compile(rt.load(REFERENCE / "m6" / "planoconvex_f10.rtt.json"))
    return rt.field.debye_psf(cs, 10.0, rings=6, n=8, pad=1)


def field_reference() -> Any:
    """The reference case fresnel_convention_a of Fieldtracing (tests/reference/field), written
    at the current version (#469)."""
    import raytatouille as rt

    return rt.field.load_reference(REFERENCE / "field" / "fresnel_convention_a.result.json")


def field_plan() -> Any:
    """The plan of a stop of 4 mm radius and a propagation by 5 mm for the field of
    m6/planoconvex_f10 on z = 10 mm from 12 hexapolar rings: an SFT with the axis zone (#471)."""
    import raytatouille as rt

    cs = rt.compile(rt.load(REFERENCE / "m6" / "planoconvex_f10.rtt.json"))
    field = rt.field.trace_field(cs, 10.0, rays="hexapolar:12").field
    return rt.field.plan_propagation(field, 5.0, stop=rt.field.circular_aperture(4.0))


def system_field() -> Any:
    """The field of m11/two_lenses_stop on z = 70 mm behind the intermediate stop of 6.5 mm
    radius at z = 30 mm, from 7 x 7 grid rays: the rays continue (#473)."""
    import warnings

    import raytatouille as rt

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", r"warning \[stop\.not_on_path\]")
        cs = rt.compile(rt.load(REFERENCE / "m11" / "two_lenses_stop.rtt.json"))
    return rt.field.trace_system_field(cs, "front", 30.0, rt.field.circular_aperture(6.5), "back",
                                       70.0, rays="grid:7")


def nonseq_result() -> Any:
    """m9/plate_scatter with 20 start rays and every path in the report: Gauss and ABg scattering
    with target aid and Russian roulette, so that the balance holds the tracks scattered,
    roulette and target and the path report scattered steps (#459); and an absorbing cube mesh
    beside the plate, so that the faces hold a MESH face with its name (#460); and a diffuser
    plate (mu_s 0.3 / mm, Henyey-Greenstein g 0.8), so that the result names a body in
    volume_bodies, holds the track volume_scattered and the path step VOLUME_SCATTER (#494)."""
    import raytatouille as rt

    cube = [[k & 1, (k >> 1) & 1, (k >> 2) & 1] for k in range(8)]
    triangles = [[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7],
                 [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]]
    mesh = rt.nonseq.mesh_from_arrays(cube, triangles, name="absorber",
                                      interaction={"type": "absorber"},
                                      pose={"position": [30.0, 0.0, 5.0]})
    system = rt.load(REFERENCE / "m9" / "plate_scatter.rtt.json")
    system = rt.apply_patch(system, [
        {"op": "replace", "path": "/nonsequential/sources/0/rays", "value": 20},
        {"op": "add", "path": "/nonsequential/report_min_share", "value": 0.0},
        {"op": "add", "path": "/nonsequential/meshes", "value": [mesh]},
        {"op": "add", "path": "/nonsequential/bodies", "value": [
            {"element": "P", "volume_scatter": {
                "mu_s": 0.3, "phase": {"type": "henyey_greenstein", "g": 0.8}}}]}])
    return rt.nonseq.trace(system, threads=1)


GENERATORS: dict[str, Callable[[], Any]] = {
    "DebyePsf": debye_psf,
    "FieldPlan": field_plan,
    "FieldReference": field_reference,
    "IrradianceMap": irradiance_map,
    "ToleranceItems": tolerance_items,
    "ToleranceSensitivity": tolerance_sensitivity,
    "MonteCarloResult": monte_carlo_result,
    "NonseqResult": nonseq_result,
    "SystemField": system_field,
}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="+", choices=sorted(GENERATORS),
                        help="result types to write")
    args = parser.parse_args(argv)
    for name in args.names:
        out = REFERENCE / "results" / f"{name}.result.json"
        text = GENERATORS[name]().to_json(indent=1)
        out.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8",
                       newline="\n")
        print(out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
