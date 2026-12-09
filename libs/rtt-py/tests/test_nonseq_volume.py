"""Volume scattering in the Python result (ADR 0062, point 3; #494 PR 3): the names of the
scattering bodies, the track volume_scattered of the balance, the path step VOLUME_SCATTER, the
result format 0.1.32 and its reading rule."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
from conftest import REFERENCE_DIR

import raytatouille as rt

VOLUME_FILE = REFERENCE_DIR / "m9" / "volume_diffuser.rtt.json"
EXAMPLE = REFERENCE_DIR / "results" / "NonseqResult.result.json"
SENTINEL = 2**32 - 1


@pytest.fixture(scope="module")
def result() -> Any:
    system = rt.apply_patch(rt.load(VOLUME_FILE), [
        {"op": "replace", "path": "/nonsequential/sources/0/rays", "value": 300},
        {"op": "add", "path": "/nonsequential/report_min_share", "value": 0.0}])
    return rt.nonseq.trace(system, threads=1)


def test_the_bodies_are_named_in_the_order_of_the_file(result: Any) -> None:
    # ADR 0062, point 3: first the entries of `bodies`, then those of `meshes`.
    assert result.volume_bodies == ["P", "octahedron"]


def test_balance_volume_scattered_is_a_track_per_body(result: Any) -> None:
    v = result.balance.volume_scattered
    assert v.shape == (1, 1, 2) and v.dtype == np.float64
    # P: mu_s = 0.5 / mm over 4 mm: about 1 - exp(-2) = 0.86 of the power scatters at least once,
    # and every event counts (rays caught between the faces by total reflection scatter many
    # times): a flux that exceeds the source power, not part of the sum of the balance.
    assert float(v[0, 0, 0]) > 0.5 * float(result.balance.source[0, 0])
    assert float(v[0, 0, 1]) >= 0.0
    b = result.balance
    total = (b.detected.sum() + b.absorbed.sum() + b.volume + b.escaped + b.cut + b.not_modelled
             + b.roulette + b.target)
    assert abs(float(total[0, 0]) - float(b.source[0, 0])) < 1e-9 * float(b.source[0, 0])


def test_a_volume_step_is_a_path_step_of_its_own(result: Any) -> None:
    steps = [(p, i) for r in result.paths for e in r.endpoints for p in e.paths
             for i, k in enumerate(p.kinds) if k == rt.nonseq.VolumeStepKind.VOLUME_SCATTER]
    assert len(steps) > 0  # guard: the diffuser scatters
    for p, i in steps:
        assert p.faces[i] == SENTINEL and p.orders[i] == 0 and not p.scattered[i]
        assert i == 0 or p.kinds[i - 1] != p.kinds[i]  # all events between two faces: one step
    # the other steps keep their EventKind
    kinds = [k for r in result.paths for e in r.endpoints for p in e.paths for k in p.kinds]
    assert rt.model.EventKind.REFRACT in kinds


def test_the_json_names_the_step_and_the_body(result: Any) -> None:
    doc = json.loads(result.to_json())
    assert doc["schema_version"] == "0.1.32" == rt.results.SCHEMA_VERSION
    data = doc["data"]
    assert data["volume_bodies"] == ["P", "octahedron"]
    assert data["balance"]["volume_scattered"]["shape"] == [1, 1, 2]
    kinds = [k for r in data["paths"] for e in r["endpoints"] for p in e["paths"]
             for k in p["kinds"]]
    assert "VOLUME_SCATTER" in kinds
    assert list(data) == ["sources", "wavelengths_um", "faces", "volume_bodies", "detectors",
                          "balance", "paths", "rays", "events", "cancelled"]
    loaded = rt.results.load_json(result.to_json())
    assert loaded.data["volume_bodies"] == ["P", "octahedron"]
    assert loaded.data["balance"]["volume_scattered"].shape == (1, 1, 2)


def test_a_system_without_volume_scatter_has_no_body_and_no_step() -> None:
    result = rt.nonseq.trace(rt.load(REFERENCE_DIR / "m9" / "plate_full.rtt.json"), threads=1)
    assert result.volume_bodies == []
    assert result.balance.volume_scattered.shape == (1, 1, 0)
    kinds = [k for r in result.paths for e in r.endpoints for p in e.paths for k in p.kinds]
    assert len(kinds) > 0  # guard: there are paths
    assert all(isinstance(k, rt.model.EventKind) for k in kinds)


def test_older_nonseq_result_reads_without_volume_scattering() -> None:
    # Reading rule of NonseqResult before 0.1.32 (#494, ADR 0062, point 3; ADR 0023 addendum):
    # no body scatters in its volume, so volume_bodies is [] (after faces) and the track
    # volume_scattered has the shape (sources, wavelengths, 0) (after scattered).
    doc = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    doc["schema_version"] = "0.1.31"
    del doc["data"]["volume_bodies"]
    del doc["data"]["balance"]["volume_scattered"]
    loaded = rt.results.load_json(json.dumps(doc))
    assert list(loaded.data)[:4] == ["sources", "wavelengths_um", "faces", "volume_bodies"]
    assert loaded.data["volume_bodies"] == []
    b = loaded.data["balance"]
    assert list(b)[-2:] == ["scattered", "volume_scattered"]
    assert b["volume_scattered"].shape == (*b["source"].shape, 0)
    assert b["volume_scattered"].dtype == np.float64
    assert b["scattered"].shape[-1] > 0  # guard: the example has faces
