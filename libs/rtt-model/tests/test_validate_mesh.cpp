// validate for the triangle meshes of the section "nonsequential" (ADR 0061, point 3; acceptance
// case 4 of point 9): closed, consistently oriented meshes pass; open, misoriented, wrongly
// nested, too large and crystalline meshes are errors with their code. Nesting by the generalized
// winding number (Jacobson et al. 2013, Eqs. (5) and (6)).

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "rtt/model/model.hpp"
#include "rtt/model/validate.hpp"
#include "test_support.hpp"

using rtt::model::Diagnostic;
using rtt::model::NonseqMesh;
using rtt::model::Severity;
using rtt::model::System;

namespace {

/// Appends the box [lo, hi] (12 triangles, counter-clockwise seen from outside, or reversed for
/// `inward`) to the flat lists of `m`.
void add_box(NonseqMesh& m, std::array<double, 3> lo, std::array<double, 3> hi, bool inward) {
  const auto base = static_cast<std::uint32_t>(m.nodes.size() / 3);
  for (int k = 0; k < 8; ++k) {
    m.nodes.push_back((k & 1) != 0 ? hi[0] : lo[0]);
    m.nodes.push_back((k & 2) != 0 ? hi[1] : lo[1]);
    m.nodes.push_back((k & 4) != 0 ? hi[2] : lo[2]);
  }
  const std::array<std::uint32_t, 36> t{0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6, 0, 1, 5, 0, 5, 4,
                                        2, 6, 7, 2, 7, 3, 0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5};
  for (std::size_t k = 0; k < t.size(); k += 3) {
    m.triangles.push_back(base + t[k]);
    m.triangles.push_back(base + (inward ? t[k + 2] : t[k + 1]));
    m.triangles.push_back(base + (inward ? t[k + 1] : t[k + 2]));
  }
}

NonseqMesh mesh() {
  NonseqMesh m;
  m.name = "body";
  m.material = "CONST:1.5";
  return m;
}

/// The diagnostics of make_singlet with the mesh `m`.
std::vector<Diagnostic> validate_with(const NonseqMesh& m) {
  System s = rtt::model::test::make_singlet();
  s.nonsequential = rtt::model::Nonsequential{};
  s.nonsequential->meshes = {m};
  return rtt::model::validate(s);
}

/// The codes of the error diagnostics at locations under the mesh.
std::vector<std::string> mesh_errors(const NonseqMesh& m) {
  std::vector<std::string> codes;
  for (const Diagnostic& d : validate_with(m)) {
    if (d.severity == Severity::Error && d.location.starts_with("/nonsequential/meshes/0")) {
      codes.push_back(d.code);
    }
  }
  return codes;
}

using Codes = std::vector<std::string>;

}  // namespace

TEST_CASE("validate mesh: closed outward boxes, cavities and islands pass", "[validate][mesh]") {
  NonseqMesh m = mesh();
  add_box(m, {0, 0, 0}, {1, 1, 1}, false);
  CHECK(mesh_errors(m).empty());
  // two boxes side by side, both outward
  add_box(m, {2, 0, 0}, {3, 1, 1}, false);
  CHECK(mesh_errors(m).empty());
  // a box with a cavity (inward) and an island in the cavity (outward again), depth 0, 1, 2
  NonseqMesh nested = mesh();
  add_box(nested, {-3, -3, -3}, {3, 3, 3}, false);
  add_box(nested, {-2, -2, -2}, {2, 2, 2}, true);
  add_box(nested, {-1, -1, -1}, {1, 1, 1}, false);
  CHECK(mesh_errors(nested).empty());
  // many cavities in one shell (the grid over the component boxes): 10 x 10 x 10 cavities
  NonseqMesh foam = mesh();
  add_box(foam, {0, 0, 0}, {21, 21, 21}, false);
  for (int i = 0; i < 10; ++i) {
    for (int j = 0; j < 10; ++j) {
      for (int k = 0; k < 10; ++k) {
        const double x = 1.0 + 2.0 * i;
        const double y = 1.0 + 2.0 * j;
        const double z = 1.0 + 2.0 * k;
        add_box(foam, {x, y, z}, {x + 1.0, y + 1.0, z + 1.0}, true);
      }
    }
  }
  CHECK(mesh_errors(foam).empty());
  // the last cavity turned outward: a second outward shell inside the first
  for (std::size_t k = foam.triangles.size() - 36; k < foam.triangles.size(); k += 3) {
    std::swap(foam.triangles[k + 1], foam.triangles[k + 2]);
  }
  CHECK(mesh_errors(foam) == Codes{"nonsequential.mesh_nesting"});
}

TEST_CASE("validate mesh: wrong nesting is rejected", "[validate][mesh]") {
  // two outward shells inside each other (ADR 0061, point 3: rejected)
  NonseqMesh two = mesh();
  add_box(two, {-3, -3, -3}, {3, 3, 3}, false);
  add_box(two, {-1, -1, -1}, {1, 1, 1}, false);
  CHECK(mesh_errors(two) == Codes{"nonsequential.mesh_nesting"});
  // a single inward box: a cavity without anything around it
  NonseqMesh inward = mesh();
  add_box(inward, {0, 0, 0}, {1, 1, 1}, true);
  CHECK(mesh_errors(inward) == Codes{"nonsequential.mesh_nesting"});
  // an island in a cavity with inward normals
  NonseqMesh island = mesh();
  add_box(island, {-3, -3, -3}, {3, 3, 3}, false);
  add_box(island, {-2, -2, -2}, {2, 2, 2}, true);
  add_box(island, {-1, -1, -1}, {1, 1, 1}, true);
  CHECK(mesh_errors(island) == Codes{"nonsequential.mesh_nesting"});
  // the test vertex (1, 1, 1) of the inner box lies on the space diagonal through the corner
  // vertex 0 of the outer box, where a ray cast along it would meet a vertex; the winding number
  // casts no ray
  NonseqMesh aligned = mesh();
  add_box(aligned, {0, 0, 0}, {4, 4, 4}, false);
  add_box(aligned, {1, 1, 1}, {2, 2, 2}, false);
  CHECK(mesh_errors(aligned) == Codes{"nonsequential.mesh_nesting"});
}

TEST_CASE("validate mesh: open, misoriented, degenerate and too large meshes", "[validate][mesh]") {
  NonseqMesh open = mesh();
  add_box(open, {0, 0, 0}, {1, 1, 1}, false);
  open.triangles.resize(open.triangles.size() - 3);
  CHECK(mesh_errors(open) == Codes{"nonsequential.mesh_open"});
  NonseqMesh flipped = mesh();
  add_box(flipped, {0, 0, 0}, {1, 1, 1}, false);
  std::swap(flipped.triangles[4], flipped.triangles[5]);  // one triangle reversed
  CHECK(mesh_errors(flipped) == Codes{"nonsequential.mesh_orientation"});
  NonseqMesh flat = mesh();
  add_box(flat, {0, 0, 0}, {1, 1, 1}, false);
  // vertex 3 onto the middle of the segment 0-1: triangle 1 = (0, 3, 1) has zero area
  flat.nodes[9] = 0.5;
  flat.nodes[10] = 0.0;
  flat.nodes[11] = 0.0;
  CHECK(mesh_errors(flat) == Codes{"nonsequential.mesh_degenerate"});
  // two opposite triangles: closed and oriented, but no volume
  NonseqMesh sheet = mesh();
  sheet.nodes = {0, 0, 0, 1, 0, 0, 0, 1, 0};
  sheet.triangles = {0, 1, 2, 0, 2, 1};
  CHECK(mesh_errors(sheet) == Codes{"nonsequential.mesh_degenerate"});
  NonseqMesh short_list = mesh();
  add_box(short_list, {0, 0, 0}, {1, 1, 1}, false);
  short_list.triangles.pop_back();
  CHECK(mesh_errors(short_list) == Codes{"nonsequential.mesh_list"});
  NonseqMesh big = mesh();
  big.nodes = {0, 0, 0};
  big.triangles.assign(3 * (rtt::model::kMaxNonseqMeshTriangles + 1), 0);
  CHECK(mesh_errors(big) == Codes{"nonsequential.mesh_size"});
  const NonseqMesh empty = mesh();
  CHECK(mesh_errors(empty) == Codes{"nonsequential.mesh_list"});
}

TEST_CASE("validate mesh: material, crystal, interaction, name and pose", "[validate][mesh]") {
  NonseqMesh m = mesh();
  add_box(m, {0, 0, 0}, {1, 1, 1}, false);
  NonseqMesh no_material = m;
  no_material.material.reset();
  CHECK(mesh_errors(no_material) == Codes{"nonsequential.mesh_material"});
  no_material.interaction = rtt::model::Absorber{};  // no material needed
  CHECK(mesh_errors(no_material).empty());
  no_material.interaction = rtt::model::IdealMirror{};
  CHECK(mesh_errors(no_material).empty());
  NonseqMesh crystal = m;  // the crystal object of an element (ADR 0026): an error
  crystal.material.reset();
  crystal.crystal = rtt::model::CrystalMaterial{"BIREFRINGENT:CALCITE", "BIREFRINGENT:CALCITE-E"};
  CHECK(mesh_errors(crystal) == Codes{"nonsequential.mesh_crystal"});
  NonseqMesh ar = m;
  ar.interaction = rtt::model::IdealAntiReflection{};
  CHECK(mesh_errors(ar) == Codes{"nonsequential.mesh_interaction"});
  NonseqMesh coat = m;
  coat.interaction = rtt::model::CoatingRef{"NO_COLON"};
  CHECK(mesh_errors(coat) == Codes{"interaction.coating_reference_invalid"});
  NonseqMesh unnamed = m;
  unnamed.name.clear();
  CHECK(mesh_errors(unnamed) == Codes{"nonsequential.name_empty"});
  NonseqMesh rel = m;
  rel.relative_to = "/root/children/9";
  CHECK(mesh_errors(rel) == Codes{"nonsequential.relative_to_unknown"});
  NonseqMesh scatter = m;
  scatter.interaction = rtt::model::Absorber{};
  scatter.scatter = rtt::model::SurfaceScatter{};
  scatter.scatter->transmit = rtt::model::LambertScatter{0.5};
  bool side = false;
  for (const Diagnostic& d : validate_with(scatter)) {
    side = side || (d.code == "scatter.side_without_branch" &&
                    d.location == "/nonsequential/meshes/0/scatter/transmit");
  }
  CHECK(side);
  // two meshes with one name
  System s = rtt::model::test::make_singlet();
  s.nonsequential = rtt::model::Nonsequential{};
  s.nonsequential->meshes = {m, m};
  bool duplicate = false;
  for (const Diagnostic& d : rtt::model::validate(s)) {
    duplicate = duplicate || (d.code == "nonsequential.name_duplicate" &&
                              d.location == "/nonsequential/meshes/1/name");
  }
  CHECK(duplicate);
}
