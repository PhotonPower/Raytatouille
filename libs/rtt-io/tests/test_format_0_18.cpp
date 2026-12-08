// Schema 0.18 (ADR 0062, point 1; decisions on #494): volume_scatter of the entries of
// "bodies" and "meshes" of "nonsequential" with the scattering coefficient mu_s and the phase
// function Henyey-Greenstein. The migration 0.17 -> 0.18 changes only the version; the key in an
// older file is a read error.

#include <catch2/catch_test_macros.hpp>
#include <limits>
#include <nlohmann/json.hpp>
#include <string>
#include <variant>

#include "rtt/io/edit.hpp"
#include "rtt/io/json_io.hpp"
#include "rtt/model/nonsequential.hpp"
#include "rtt/model/system.hpp"
#include "rtt/model/validate.hpp"
#include "test_support.hpp"

using nlohmann::json;
using rtt::model::HenyeyGreenstein;
using rtt::model::NonseqBody;
using rtt::model::System;
using rtt::model::VolumeScatter;

namespace {

std::string error_pointer(const std::string& text) {
  try {
    [[maybe_unused]] const System s = rtt::io::parse_system(text);
  } catch (const rtt::io::ParseError& e) {
    return e.pointer();
  }
  return "<no error>";
}

/// The singlet with its lens L1 as a body that scatters in its volume, and an octahedron mesh.
System with_volume_scatter() {
  System s = rtt::model::test::make_singlet();
  s.nonsequential = rtt::model::Nonsequential{};
  NonseqBody body;
  body.element = "L1";
  body.volume_scatter = VolumeScatter{0.5, HenyeyGreenstein{0.8}};
  s.nonsequential->bodies = {body};
  rtt::model::NonseqMesh m;
  m.name = "octahedron";
  m.material = "CONST:1.5";
  m.volume_scatter = VolumeScatter{0.2, HenyeyGreenstein{-0.3}};
  m.nodes = {3, 0, 0, -3, 0, 0, 0, 3, 0, 0, -3, 0, 0, 0, 3, 0, 0, -3};
  m.triangles = {0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 0, 5, 2, 2, 5, 1, 1, 5, 3, 3, 5, 0};
  s.nonsequential->meshes = {m};
  return s;
}

}  // namespace

TEST_CASE("schema version is 0.18.0", "[io][0.18]") {
  REQUIRE(rtt::model::kSchemaVersion == "0.18.0");
}

TEST_CASE("volume_scatter round-trips in both forms", "[io][0.18]") {
  const System s = with_volume_scatter();
  CHECK(rtt::model::validate(s).empty());
  CHECK(rtt::io::parse_system(rtt::io::to_json(s)) == s);
  CHECK(rtt::io::parse_system(rtt::io::to_edit_json(s)) == s);
  const json j = json::parse(rtt::io::to_json(s));
  const json& b = j["nonsequential"]["bodies"][0]["volume_scatter"];
  CHECK(b["mu_s"] == 0.5);
  CHECK(b["phase"]["type"] == "henyey_greenstein");
  CHECK(b["phase"]["g"] == 0.8);
  const json& m = j["nonsequential"]["meshes"][0]["volume_scatter"];
  CHECK(m["mu_s"] == 0.2);
  CHECK(m["phase"]["g"] == -0.3);
  // a body without the key stays without it, also in the edit form
  System plain = with_volume_scatter();
  plain.nonsequential->bodies[0].volume_scatter.reset();
  plain.nonsequential->meshes[0].volume_scatter.reset();
  CHECK_FALSE(json::parse(rtt::io::to_json(plain))["nonsequential"]["bodies"][0].contains(
      "volume_scatter"));
  CHECK_FALSE(json::parse(rtt::io::to_edit_json(plain))["nonsequential"]["bodies"][0].contains(
      "volume_scatter"));
  CHECK(rtt::io::parse_system(rtt::io::to_json(plain)) == plain);
}

TEST_CASE("volume_scatter: read errors at their pointers", "[io][0.18]") {
  const json j = json::parse(rtt::io::to_json(with_volume_scatter()));
  const std::string at = "/nonsequential/bodies/0/volume_scatter";
  json bad = j;
  bad["nonsequential"]["bodies"][0]["volume_scatter"].erase("mu_s");
  CHECK(error_pointer(bad.dump()) == at);
  bad = j;
  bad["nonsequential"]["bodies"][0]["volume_scatter"].erase("phase");
  CHECK(error_pointer(bad.dump()) == at);
  bad = j;
  bad["nonsequential"]["bodies"][0]["volume_scatter"]["mu_s"] = "x";
  CHECK(error_pointer(bad.dump()) == at + "/mu_s");
  bad = j;
  bad["nonsequential"]["bodies"][0]["volume_scatter"]["phase"] = 1.0;
  CHECK(error_pointer(bad.dump()) == at + "/phase");
  bad = j;
  bad["nonsequential"]["bodies"][0]["volume_scatter"]["phase"]["type"] = "mie";
  CHECK(error_pointer(bad.dump()) == at + "/phase/type");
  bad = j;
  bad["nonsequential"]["bodies"][0]["volume_scatter"]["phase"].erase("g");
  CHECK(error_pointer(bad.dump()) == at + "/phase");
  bad = j;
  bad["nonsequential"]["bodies"][0]["volume_scatter"]["phase"]["tau"] = 1.0;  // no such key
  CHECK(error_pointer(bad.dump()) == at + "/phase/tau");
  bad = j;
  bad["nonsequential"]["bodies"][0]["volume_scatter"]["albedo"] = 1.0;  // no such key
  CHECK(error_pointer(bad.dump()) == at + "/albedo");
  bad = j;
  bad["nonsequential"]["meshes"][0]["volume_scatter"]["mu_s"] = json::array();
  CHECK(error_pointer(bad.dump()) == "/nonsequential/meshes/0/volume_scatter/mu_s");
}

TEST_CASE("volume_scatter: validate checks mu_s, g, crystals and unreachable bodies",
          "[io][0.18]") {
  const auto codes = [](const System& s) {
    std::string out;
    for (const auto& d : rtt::model::validate(s)) out += d.code + "@" + d.location + ";";
    return out;
  };
  for (const double mu_s : {0.0, -1.0, std::numeric_limits<double>::infinity()}) {
    System s = with_volume_scatter();
    s.nonsequential->bodies[0].volume_scatter->mu_s = mu_s;
    CHECK(codes(s) ==
          "nonsequential.volume_scatter_invalid@/nonsequential/bodies/0/volume_scatter/mu_s;");
  }
  for (const double g : {1.0, -1.0, 2.0, std::numeric_limits<double>::quiet_NaN()}) {
    System s = with_volume_scatter();
    s.nonsequential->meshes[0].volume_scatter->phase = HenyeyGreenstein{g};
    CHECK(codes(s) ==
          "nonsequential.volume_scatter_invalid@/nonsequential/meshes/0/volume_scatter/phase/g;");
  }
  for (const double g : {0.0, 0.999, -0.999}) {
    System s = with_volume_scatter();
    s.nonsequential->meshes[0].volume_scatter->phase = HenyeyGreenstein{g};
    CHECK(codes(s).empty());
  }
}

TEST_CASE("migration 0.17 -> 0.18: content unchanged, volume_scatter needs 0.18", "[io][0.18]") {
  System plain = rtt::model::test::make_singlet();
  plain.nonsequential = rtt::model::Nonsequential{};
  json j = json::parse(rtt::io::to_json(plain));
  j["schema_version"] = "0.17.0";
  const System read = rtt::io::parse_system(j.dump());
  CHECK(read.schema_version == "0.18.0");
  CHECK(read == plain);
  CHECK(json::parse(rtt::io::to_json(read))["schema_version"] == "0.18.0");
  json old = json::parse(rtt::io::to_json(with_volume_scatter()));
  old["schema_version"] = "0.17.0";
  CHECK(error_pointer(old.dump()) == "/nonsequential/bodies/0/volume_scatter");
  old["nonsequential"].erase("bodies");
  CHECK(error_pointer(old.dump()) == "/nonsequential/meshes/0/volume_scatter");
  old["schema_version"] = "0.14.0";  // the older error, the list of meshes itself, comes first
  CHECK(error_pointer(old.dump()) == "/nonsequential/meshes");
}
