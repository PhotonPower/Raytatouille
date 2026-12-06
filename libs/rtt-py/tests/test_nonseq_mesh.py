"""Triangle mesh bodies in Python (ADR 0061, point 8; #460 PR 4): the model class, the faces of
the result, mesh_from_arrays and mesh_from_stl, and the acceptance over the reference file
m9/mesh_cube (a cube meshed by Nurbforge)."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from conftest import REFERENCE_DIR

import raytatouille as rt

CUBE_FILE = REFERENCE_DIR / "m9" / "mesh_cube.rtt.json"

#: The unit cube: 8 vertices and 12 triangles, counter-clockwise seen from outside.
NODES = np.array([[k & 1, (k >> 1) & 1, (k >> 2) & 1] for k in range(8)], dtype=np.float64)
TRIANGLES = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4],
                      [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])


def with_meshes(*meshes: dict[str, Any]) -> rt.System:
    """m9/plate_full without its plate, with the given meshes."""
    d = json.loads(rt.load(REFERENCE_DIR / "m9" / "plate_full.rtt.json").to_json())
    d["root"]["children"] = d["root"]["children"][1:]  # the detector only
    d["nonsequential"]["meshes"] = list(meshes)
    return rt.System.from_json(json.dumps(d))


def test_the_cube_from_nurbforge_transmits_t_and_names_its_face() -> None:
    # ADR 0061, point 9, case 1 over the file: T = (1 - R)/(1 + R) at normal incidence
    # (Whittaker and Gehring, arXiv:1012.3677, Eqs. (1)-(3); R = ((n - n0)/(n + n0))^2, Byrnes,
    # arXiv:1603.02720v5, Eqs. (1)-(6)), as the C++ acceptance test; the face table names the
    # mesh (ADR 0061, point 7; decision on #460: surface 2^32 - 1, surface_id and element None).
    system = rt.load(CUBE_FILE)
    section = system.nonsequential
    assert section is not None
    mesh = section.meshes[0]
    assert mesh.name == "cube" and mesh.material == "CONST:1.5"
    assert mesh.nodes.shape == (272, 3) and mesh.nodes.dtype == np.float64
    assert mesh.triangles.shape == (540, 3) and mesh.triangles.dtype == np.uint32
    result = rt.nonseq.trace(system)
    faces = result.faces
    k = [i for i, kind in enumerate(faces.kind) if kind == rt.nonseq.FaceKind.MESH]
    assert len(k) == 1
    i = k[0]
    assert faces.mesh[i] == "cube"
    assert faces.surface[i] == 2**32 - 1
    assert faces.surface_id[i] is None and faces.element[i] is None
    assert all(m is None for j, m in enumerate(faces.mesh) if j != i)
    n0 = rt.compile(system).media[0].index[0].real  # media[0] is the environment (AIR)
    assert n0 > 1.0  # guard: air, not vacuum
    n1 = 1.5
    r = ((n1 - n0) / (n1 + n0)) ** 2
    b = result.balance
    assert abs(float(b.detected[0, 0].sum()) - (1 - r) / (1 + r)) < 1e-14
    assert abs(float(b.escaped[0, 0]) - 2 * r / (1 + r)) < 1e-14
    assert result.events > 10 * result.rays  # guard: the passes were followed
    # the result format: the C++ writer gives the same text (rtt nonseq), mesh column included
    doc = json.loads(result.to_json())
    assert doc["schema_version"] == "0.1.31"
    assert doc["data"]["faces"]["mesh"][i] == "cube"
    assert doc["data"]["faces"]["surface_id"][i] is None


def test_mesh_from_arrays_builds_a_mesh_entry() -> None:
    entry = rt.nonseq.mesh_from_arrays(NODES + [0.0, 0.0, 10.0], TRIANGLES, name="cube",
                                       material="CONST:1.5")
    assert entry["name"] == "cube" and entry["material"] == "CONST:1.5"
    assert entry["nodes"][:6] == [0.0, 0.0, 10.0, 1.0, 0.0, 10.0]
    assert entry["triangles"][:3] == [0, 2, 3] and len(entry["triangles"]) == 36
    assert "interaction" not in entry and "pose" not in entry
    system = with_meshes(entry)
    section = system.nonsequential
    assert section is not None
    mesh = section.meshes[0]
    np.testing.assert_array_equal(mesh.nodes, NODES + [0.0, 0.0, 10.0])
    np.testing.assert_array_equal(mesh.triangles, TRIANGLES)
    result = rt.nonseq.trace(system)
    assert "MESH" in [str(k.name) for k in result.faces.kind]
    # the other keys as given
    black = rt.nonseq.mesh_from_arrays(NODES, TRIANGLES, name="b",
                                       interaction={"type": "absorber"},
                                       pose={"position": [0.0, 0.0, 30.0]},
                                       relative_to="/root/children/0")
    assert black["interaction"] == {"type": "absorber"}
    assert black["relative_to"] == "/root/children/0"
    section = with_meshes(black).nonsequential
    assert section is not None
    assert section.meshes[0].material is None


@pytest.mark.parametrize("nodes, triangles, message", [
    (np.zeros((4, 2)), TRIANGLES, "shape"),
    (NODES, TRIANGLES[:, :2], "shape"),
    (np.where(NODES == 1.0, np.nan, NODES), TRIANGLES, "finite"),
    (NODES, TRIANGLES + 8, "out of range"),
    (NODES, TRIANGLES - 1, "out of range"),
    (NODES, TRIANGLES + 0.5, "integers"),
])
def test_mesh_from_arrays_rejects_bad_arrays(nodes: Any, triangles: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        rt.nonseq.mesh_from_arrays(nodes, triangles, name="m")


def _write_binary_stl(path: Path, corners: npt.NDArray[Any],
                      header: bytes = b"binary STL") -> None:
    with open(path, "wb") as f:
        f.write(header.ljust(80, b" "))
        f.write(struct.pack("<I", len(corners)))
        for tri in corners:
            f.write(struct.pack("<3f", 9.0, 9.0, 9.0))  # a wrong normal: ignored
            f.write(np.asarray(tri, dtype="<f4").tobytes())
            f.write(struct.pack("<H", 0))


def _write_ascii_stl(path: Path, corners: npt.NDArray[Any]) -> None:
    lines = ["solid cube"]
    for tri in corners:
        lines += ["  facet normal 0 0 0", "    outer loop"]
        lines += [f"      vertex {float(x)!r} {float(y)!r} {float(z)!r}" for x, y, z in tri]
        lines += ["    endloop", "  endfacet"]
    lines.append("endsolid cube")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


@pytest.mark.parametrize("writer", [_write_binary_stl, _write_ascii_stl], ids=["binary", "ascii"])
def test_mesh_from_stl_welds_equal_vertices(tmp_path: Path, writer: Any) -> None:
    # ADR 0061, point 2: bitwise equal vertices are welded (no tolerance), the normals ignored;
    # 12 facets with 36 corners give the 8 vertices of the cube in the order of first appearance
    corners = (NODES + [0.0, 0.0, 10.0])[TRIANGLES]
    path = tmp_path / "cube.stl"
    writer(path, corners)
    entry = rt.nonseq.mesh_from_stl(path, name="cube", material="CONST:1.5")
    nodes = np.array(entry["nodes"]).reshape(-1, 3)
    triangles = np.array(entry["triangles"]).reshape(-1, 3)
    assert nodes.shape == (8, 3) and triangles.shape == (12, 3)
    np.testing.assert_array_equal(nodes[triangles], corners)  # same corners, same order
    system = with_meshes(entry)  # closed and outward: validate passes
    assert rt.validate(system) == []
    # a vertex shifted by one float32 ulp is not welded: the mesh is open
    shifted = corners.copy()
    shifted[0, 0, 0] = np.nextafter(np.float32(shifted[0, 0, 0]), np.float32(1.0))
    writer(path, shifted)
    entry = rt.nonseq.mesh_from_stl(path, name="cube", material="CONST:1.5")
    assert len(entry["nodes"]) == 27  # one more vertex
    codes = [d.code for d in rt.validate(with_meshes(entry))]
    assert "nonsequential.mesh_open" in codes


def test_mesh_from_stl_binary_with_a_solid_header_and_signed_zeros(tmp_path: Path) -> None:
    # a binary STL whose header begins with "solid" (as some exporters write) is read as binary
    # because its size fits; -0.0 and +0.0 weld (decision on #460), other values only bitwise
    corners = (NODES + [0.0, 0.0, 10.0])[TRIANGLES].astype(np.float32)
    signed = corners.copy()
    signed[0, 0, 0] = np.float32(-0.0)  # vertex 0 written once as -0.0
    assert np.signbit(signed[0, 0, 0]) and corners[0, 0, 0] == 0.0
    path = tmp_path / "cube.stl"
    _write_binary_stl(path, signed, header=b"solid cube")
    entry = rt.nonseq.mesh_from_stl(path, name="cube", material="CONST:1.5")
    assert len(entry["nodes"]) == 24  # 8 vertices: the signed zero is welded
    assert entry["nodes"][0] == 0.0 and not np.signbit(entry["nodes"][0])
    assert rt.validate(with_meshes(entry)) == []


def test_mesh_from_arrays_needs_a_name() -> None:
    with pytest.raises(ValueError, match="name"):
        rt.nonseq.mesh_from_arrays(NODES, TRIANGLES, name="")


def test_mesh_from_stl_rejects_other_files(tmp_path: Path) -> None:
    path = tmp_path / "x.stl"
    path.write_text("not an stl\n", encoding="ascii")
    with pytest.raises(ValueError, match="STL"):
        rt.nonseq.mesh_from_stl(path, name="x")
    path.write_text("solid empty\nendsolid empty\n", encoding="ascii")
    with pytest.raises(ValueError, match="no facet"):
        rt.nonseq.mesh_from_stl(path, name="x")
    path.write_bytes(b"\x80\x81 a binary file of the wrong size")
    with pytest.raises(ValueError, match="neither a binary STL"):
        rt.nonseq.mesh_from_stl(path, name="x")
    path.write_text("solid cut\n facet normal 0 0 0\n outer loop\n vertex 1 2", encoding="ascii")
    with pytest.raises(ValueError, match="three numbers"):
        rt.nonseq.mesh_from_stl(path, name="x")
