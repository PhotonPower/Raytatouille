// Schema 0.17 (ADR 0061, point 2; decisions on #460): the list "meshes" of "nonsequential" with
// triangle mesh bodies (flat nodes and triangles, pose and relative_to, material, interaction and
// scatter in the form of a surface). The migration 0.16 -> 0.17 changes only the version; meshes
// in an older file are a read error.

#include <catch2/catch_test_macros.hpp>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

#include "rtt/io/edit.hpp"
#include "rtt/io/json_io.hpp"
#include "rtt/model/nonsequential.hpp"
#include "rtt/model/surface.hpp"
#include "rtt/model/system.hpp"
#include "rtt/model/validate.hpp"
#include "test_support.hpp"

using nlohmann::json;
using rtt::model::NonseqMesh;
using rtt::model::System;

namespace {

std::string error_pointer(const std::string& text) {
  try {
    [[maybe_unused]] const System s = rtt::io::parse_system(text);
  } catch (const rtt::io::ParseError& e) {
    return e.pointer();
  }
  return "<no error>";
}

/// The unit cube [0, 1]^3 as a mesh of CONST:1.5, 20 mm behind the lens element.
NonseqMesh cube() {
  NonseqMesh m;
  m.name = "cube";
  m.pose.position[2].value = 20.0;
  m.relative_to = "/root/children/1";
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

System with_mesh(const NonseqMesh& m) {
  System s = rtt::model::test::make_singlet();
  s.nonsequential = rtt::model::Nonsequential{};
  s.nonsequential->meshes = {m};
  return s;
}

}  // namespace

TEST_CASE("schema version is 0.18.0", "[io][0.17]") {
  REQUIRE(rtt::model::kSchemaVersion == "0.18.0");
}

TEST_CASE("meshes round-trip in both forms", "[io][0.17]") {
  const System s = with_mesh(cube());
  CHECK(rtt::model::validate(s).empty());
  CHECK(rtt::io::parse_system(rtt::io::to_json(s)) == s);
  CHECK(rtt::io::parse_system(rtt::io::to_edit_json(s)) == s);
  const json j = json::parse(rtt::io::to_json(s));
  const json& m = j["nonsequential"]["meshes"][0];
  CHECK(m["name"] == "cube");
  CHECK(m["relative_to"] == "/root/children/1");
  CHECK(m["material"] == "CONST:1.5");
  CHECK(m["nodes"].size() == 24);
  CHECK(m["nodes"][3] == 1.0);
  CHECK(m["triangles"].size() == 36);
  CHECK(m["triangles"][1] == 2);
  CHECK_FALSE(m.contains("interaction"));  // Fresnel is the default of the canonical form
  CHECK(json::parse(rtt::io::to_edit_json(s))["nonsequential"]["meshes"][0]["interaction"] ==
        json{{"type", "fresnel"}});
  // coating, scattering and another interaction keep their form of a surface
  NonseqMesh coated = cube();
  coated.interaction = rtt::model::CoatingRef{"DEMO:AR_MGF2"};
  coated.scatter = rtt::model::SurfaceScatter{};
  coated.scatter->reflect = rtt::model::LambertScatter{0.1};
  const System sc = with_mesh(coated);
  CHECK(rtt::io::parse_system(rtt::io::to_json(sc)) == sc);
  const json jc = json::parse(rtt::io::to_json(sc))["nonsequential"]["meshes"][0];
  CHECK(jc["interaction"] == json{{"type", "coating"}, {"name", "DEMO:AR_MGF2"}});
  CHECK(jc["scatter"]["reflect"] == json{{"type", "lambert"}, {"rho", 0.1}});
  NonseqMesh mirror = cube();
  mirror.interaction = rtt::model::IdealMirror{};
  mirror.material.reset();
  CHECK(rtt::io::parse_system(rtt::io::to_json(with_mesh(mirror))) == with_mesh(mirror));
  // no meshes: the key is omitted in the canonical form, an empty list in the edit form
  System plain = rtt::model::test::make_singlet();
  plain.nonsequential = rtt::model::Nonsequential{};
  CHECK_FALSE(json::parse(rtt::io::to_json(plain))["nonsequential"].contains("meshes"));
  CHECK(json::parse(rtt::io::to_edit_json(plain))["nonsequential"]["meshes"] == json::array());
}

TEST_CASE("meshes: read errors at their pointers", "[io][0.17]") {
  const json j = json::parse(rtt::io::to_json(with_mesh(cube())));
  const std::string at = "/nonsequential/meshes/0";
  json bad = j;
  bad["nonsequential"]["meshes"][0].erase("nodes");
  CHECK(error_pointer(bad.dump()) == at);
  bad = j;
  bad["nonsequential"]["meshes"][0]["triangles"][4] = -1;
  CHECK(error_pointer(bad.dump()) == at + "/triangles/4");
  bad = j;
  bad["nonsequential"]["meshes"][0]["triangles"][4] = 1.5;
  CHECK(error_pointer(bad.dump()) == at + "/triangles/4");
  bad = j;
  bad["nonsequential"]["meshes"][0]["nodes"][2] = "x";
  CHECK(error_pointer(bad.dump()) == at + "/nodes/2");
  bad = j;
  bad["nonsequential"]["meshes"][0]["optic_axis"] = json::array({0, 0, 1});  // no such key
  CHECK(error_pointer(bad.dump()) == at + "/optic_axis");
  bad = j;
  bad["nonsequential"]["meshes"][0]["material"] = json{{"ordinary", "BIREFRINGENT:CALCITE"}};
  CHECK(error_pointer(bad.dump()) == at + "/material");
  bad = j;
  bad["nonsequential"]["meshes"][0]["interaction"] = json{{"type", "phong"}};
  CHECK(error_pointer(bad.dump()) == at + "/interaction/type");
}

TEST_CASE("meshes: a crystal material is read and rejected by validate", "[io][0.17]") {
  // ADR 0061, point 2 (decision on #460): the crystal object of an element (ADR 0026) is read,
  // round-trips, and validate reports nonsequential.mesh_crystal at the material
  json j = json::parse(rtt::io::to_json(with_mesh(cube())));
  j["nonsequential"]["meshes"][0]["material"] =
      json{{"ordinary", "BIREFRINGENT:CALCITE"}, {"extraordinary", "BIREFRINGENT:CALCITE-E"}};
  const System s = rtt::io::parse_system(j.dump());
  REQUIRE(s.nonsequential.has_value());
  const rtt::model::Nonsequential& n =
      *s.nonsequential;  // NOLINT(bugprone-unchecked-optional-access): REQUIRE above
  CHECK_FALSE(n.meshes[0].material.has_value());
  CHECK(n.meshes[0].crystal ==
        rtt::model::CrystalMaterial{"BIREFRINGENT:CALCITE", "BIREFRINGENT:CALCITE-E"});
  CHECK(rtt::io::parse_system(rtt::io::to_json(s)) == s);
  bool found = false;
  for (const auto& d : rtt::model::validate(s)) {
    found = found || (d.code == "nonsequential.mesh_crystal" &&
                      d.location == "/nonsequential/meshes/0/material");
  }
  CHECK(found);
}

TEST_CASE("migration 0.16 -> 0.17: content unchanged, meshes need 0.17", "[io][0.17]") {
  System plain = rtt::model::test::make_singlet();
  plain.nonsequential = rtt::model::Nonsequential{};
  json j = json::parse(rtt::io::to_json(plain));
  j["schema_version"] = "0.16.0";
  const System read = rtt::io::parse_system(j.dump());
  CHECK(read.schema_version == "0.18.0");
  CHECK(read == plain);
  CHECK(json::parse(rtt::io::to_json(read))["schema_version"] == "0.18.0");
  json old = json::parse(rtt::io::to_json(with_mesh(cube())));
  old["schema_version"] = "0.16.0";
  CHECK(error_pointer(old.dump()) == "/nonsequential/meshes");
  old["schema_version"] = "0.14.0";
  CHECK(error_pointer(old.dump()) == "/nonsequential/meshes");
}
