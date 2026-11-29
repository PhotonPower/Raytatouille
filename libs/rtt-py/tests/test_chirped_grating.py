"""The phase layer chirped_grating (schema 0.15, ADR 0058, #363) from Python: the model class,
the reference system m4/chirped_grating and its orders against the grating equation with the
local line density, sin beta = m lambda0 G(u) (Palmer, Diffraction Grating Handbook, Eq. (2-1);
docs/quellen.md)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from conftest import REFERENCE_DIR

import raytatouille as rt

FILE = REFERENCE_DIR / "m4" / "chirped_grating.rtt.json"
G = (300.0, 60.0, -8.0)  # lines/mm for (u/R)^k, as in the file
R = 5.0  # mm
LAMBDA_MM = 0.5876e-3


def _frequency(u: float) -> float:
    return sum(g * (u / R) ** k for k, g in enumerate(G))


def test_model_class_reads_the_file() -> None:
    system = rt.load(FILE)
    element = system.root.children[1]
    assert isinstance(element, rt.model.Element)
    grating = element.surfaces[0].phases[0]
    assert isinstance(grating, rt.model.ChirpedGrating)
    assert [p.value for p in grating.lines_per_mm] == list(G)
    assert grating.normalization_radius.value == R
    assert grating.orientation_deg == 0.0


@pytest.mark.parametrize("order", [-1, 0, 1])
def test_orders_follow_the_local_line_density(order: int) -> None:
    # Rays at normal incidence through x = -4 ... 4 mm on the grating (z = 10); in vacuum the
    # order m leaves with direction x component m lambda0 G(x) (ADR 0058, point 2). The detector
    # transmits without changing the direction. A few operations on numbers of order 1: 1e-12.
    cs = rt.compile(rt.load(FILE))
    xs = [-4.0, -1.5, 0.0, 2.0, 4.0]
    rays = rt.trace.RayBatch(len(xs))
    for i, x in enumerate(xs):
        rays.pos_x[i] = x
        rays.pos_z[i] = -1.0
    name = {-1: "order -1", 0: "order 0", 1: "order +1"}[order]
    rt.trace.trace(cs, rays, path=name)
    assert list(rays.status) == [int(rt.trace.RayStatus.ALIVE)] * len(xs)
    expected = np.array([order * LAMBDA_MM * _frequency(x) for x in xs])
    assert np.allclose(rays.dir_x, expected, rtol=0.0, atol=1e-12)
    if order != 0:  # content guard: the deflection varies over the grating
        assert abs(rays.dir_x[-1] - rays.dir_x[0]) > 0.04 * LAMBDA_MM * 300.0


def test_only_g0_traces_as_the_linear_grating() -> None:
    # ADR 0058, point 3: with only G0 the layer is bitwise the linear grating.
    doc = json.loads(FILE.read_text(encoding="utf-8"))
    phase = doc["root"]["children"][1]["surfaces"][0]["phases"]
    phase[0] = {"type": "chirped_grating", "lines_per_mm": [300.0], "normalization_radius": 5.0,
                "orientation_deg": 20.0}
    chirped = rt.compile(rt.System.from_json(json.dumps(doc)))
    phase[0] = {"type": "linear_grating", "lines_per_mm": 300.0, "orientation_deg": 20.0}
    linear = rt.compile(rt.System.from_json(json.dumps(doc)))
    results = []
    for cs in (chirped, linear):
        rays = rt.trace.RayBatch(3)
        for i, (x, y) in enumerate([(-2.0, 1.0), (0.5, 0.0), (3.0, -2.5)]):
            rays.pos_x[i], rays.pos_y[i], rays.pos_z[i] = x, y, -1.0
        rt.trace.trace(cs, rays, path="order +1")
        results.append((rays.dir_x.copy(), rays.dir_y.copy(), rays.opl.copy()))
    for a, b in zip(results[0], results[1]):
        assert np.array_equal(a, b)
    assert math.isclose(math.hypot(results[0][0][0], results[0][1][0]), LAMBDA_MM * 300.0,
                        rel_tol=1e-12)  # guard: the order is deflected by lambda0 G0
