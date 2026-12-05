// compile for the triangle meshes of the section "nonsequential" (ADR 0061, point 4): medium,
// global frame from relative_to and the pose, coating on the medium as substrate, scattering
// tables, and the lists as vertices and triangles.

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

#include "rtt/coating/bsdf.hpp"
#include "rtt/coating/catalog.hpp"
#include "rtt/compile/compiled_system.hpp"
#include "rtt/compile/errors.hpp"
#include "rtt/material/material.hpp"
#include "rtt/math/isometry.hpp"
#include "rtt/model/model.hpp"
#include "rtt/model/pose.hpp"
#include "test_support.hpp"

using rtt::compile::CompiledMesh;
using rtt::compile::CompiledSystem;
using rtt::math::Vec3;
using rtt::model::NonseqMesh;
using rtt::model::System;

namespace {

/// The unit cube [0, 1]^3, 12 triangles counter-clockwise seen from outside.
NonseqMesh cube() {
  NonseqMesh m;
  m.name = "cube";
  m.material = "CONST:1.5";
  for (int k = 0; k < 8; ++k) {
    m.nodes.push_back(static_cast<double>(k & 1));
    m.nodes.push_back(static_cast<double>((k >> 1) & 1));
    m.nodes.push_back(static_cast<double>((k >> 2) & 1));
  }
  m.triangles = {0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6, 0, 1, 5, 0, 5, 4,
                 2, 6, 7, 2, 7, 3, 0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5};
  return m;
}

/// make_singlet in CONST:1.5168 with the mesh `m`.
System with_mesh(const NonseqMesh& m) {
  System s = rtt::model::test::make_singlet();
  rtt::model::test::element(s, 1).material = "CONST:1.5168";
  s.nonsequential = rtt::model::Nonsequential{};
  s.nonsequential->meshes = {m};
  return s;
}

const CompiledMesh& only_mesh(const CompiledSystem& system) {
  REQUIRE(system.meshes().size() == 1);
  return system.meshes()[0];
}

}  // namespace

TEST_CASE("compile mesh: medium, lists and the frame of relative_to", "[compile][mesh]") {
  // The lens L1 is turned by (10, 20, 30) deg and shifted; the mesh sits relative to it with a
  // pose of its own. The global frame is that of the element times the pose (ADR 0061, point 4;
  // as the sources, ADR 0057, point 6), so the mesh origin lands at the element frame applied to
  // the pose position.
  NonseqMesh m = cube();
  m.relative_to = "/root/children/1";
  m.pose.position = {rtt::model::Param(1.0), rtt::model::Param(-2.0), rtt::model::Param(3.0)};
  m.pose.rotation_deg = {rtt::model::Param(0.0), rtt::model::Param(0.0), rtt::model::Param(90.0)};
  System s = with_mesh(m);
  rtt::model::Pose& lens_pose = rtt::model::test::element(s, 1).pose;
  lens_pose.rotation_deg = {rtt::model::Param(10.0), rtt::model::Param(20.0),
                            rtt::model::Param(30.0)};
  const rtt::material::MaterialLibrary lib;
  const CompiledSystem system = rtt::compile::compile(s, lib);
  const CompiledMesh& c = only_mesh(system);
  CHECK(c.name == "cube");
  CHECK(c.location == "/nonsequential/meshes/0");
  CHECK(system.media()[c.medium].reference == "CONST:1.5");
  CHECK(c.nodes.size() == 8);
  CHECK((c.nodes[7] - Vec3(1.0, 1.0, 1.0)).norm() == 0.0);
  REQUIRE(c.triangles.size() == 12);
  CHECK(c.triangles[11] == std::array<std::uint32_t, 3>{1, 7, 5});
  // independent of compile: the element frame from its model pose (root at the identity)
  const rtt::math::Isometry3 element = rtt::model::to_isometry(lens_pose);
  const rtt::math::Isometry3 want = element * rtt::model::to_isometry(m.pose);
  CHECK(c.to_global.is_approx(want, 1e-14));
  CHECK((c.to_global.apply_point(Vec3::Zero()) - element.apply_point(Vec3(1.0, -2.0, 3.0))).norm() <
        1e-13);
  // the local x axis is turned by 90 deg about the local z of the pose: it becomes the
  // element's y axis
  CHECK((c.to_global.apply_vector(Vec3::UnitX()) - element.apply_vector(Vec3::UnitY())).norm() <
        1e-15);
}

TEST_CASE("compile mesh: absorber and ideal mirror without material, coating on the medium",
          "[compile][mesh]") {
  const rtt::material::MaterialLibrary lib;
  NonseqMesh black = cube();
  black.material.reset();
  black.interaction = rtt::model::Absorber{};
  const CompiledSystem a = rtt::compile::compile(with_mesh(black), lib);
  CHECK(only_mesh(a).medium == a.environment_medium());
  CHECK(std::holds_alternative<rtt::model::Absorber>(only_mesh(a).interaction));
  NonseqMesh mirror = cube();
  mirror.material.reset();
  mirror.interaction = rtt::model::IdealMirror{};
  const CompiledSystem b = rtt::compile::compile(with_mesh(mirror), lib);
  CHECK(only_mesh(b).medium == b.environment_medium());
  // a coating has the medium of the mesh as its substrate (ADR 0061, point 4)
  rtt::coating::CoatingLibrary coatings;
  coatings.add_catalog(std::string(RTT_CATALOG_DIR) + "/coatings/demo.json");
  NonseqMesh coated = cube();
  coated.interaction = rtt::model::CoatingRef{"DEMO:AR_MGF2"};
  const CompiledSystem c = rtt::compile::compile(with_mesh(coated), lib, coatings);
  const CompiledMesh& cm = only_mesh(c);
  REQUIRE(cm.coating.has_value());
  const rtt::compile::SurfaceCoating sc =
      *cm.coating;  // NOLINT(bugprone-unchecked-optional-access): REQUIRE above
  CHECK(sc.substrate_medium == cm.medium);
  CHECK(c.media()[cm.medium].reference == "CONST:1.5");
  CHECK(c.coatings()[sc.coating].reference == "DEMO:AR_MGF2");
}

TEST_CASE("compile mesh: scattering tables and unknown materials", "[compile][mesh]") {
  // a table model is resolved as at a surface (ADR 0060, point 6)
  rtt::coating::BsdfTable t;
  t.name = "FLAT";
  t.theta_i_deg = {0.0, 85.0};
  t.wavelengths_um = {0.5876};
  t.cells = 2;
  t.bsdf.assign(8, 0.01);
  rtt::coating::BsdfLibrary bsdfs;
  bsdfs.add(rtt::coating::BsdfCatalog{"T", {t}});
  NonseqMesh m = cube();
  m.scatter = rtt::model::SurfaceScatter{};
  m.scatter->reflect = rtt::model::TableScatter{"T:FLAT"};
  m.scatter->transmit = rtt::model::LambertScatter{0.1};
  const rtt::material::MaterialLibrary lib;
  const rtt::coating::CoatingLibrary coatings;
  const CompiledSystem system = rtt::compile::compile(with_mesh(m), lib, coatings, bsdfs);
  const CompiledMesh& c = only_mesh(system);
  CHECK(c.scatter == m.scatter);
  CHECK(c.reflect_table != nullptr);
  CHECK(c.transmit_table == nullptr);  // Lambert needs no table
  // an unknown material is a compile error at the material of the mesh
  NonseqMesh unknown = cube();
  unknown.material = "NOPE:GLASS";
  bool found = false;
  try {
    [[maybe_unused]] const CompiledSystem bad = rtt::compile::compile(with_mesh(unknown), lib);
  } catch (const rtt::compile::CompileError& e) {
    for (const auto& d : e.diagnostics()) {
      found = found ||
              (d.code == "material.unknown" && d.location == "/nonsequential/meshes/0/material");
    }
  }
  CHECK(found);
}
