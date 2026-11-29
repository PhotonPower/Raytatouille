// Schema 0.15 (ADR 0058; decisions on #363): the phase layer "chirped_grating" with a polynomial
// line density G(u) = sum_k G_k (u/R)^k. The migration 0.14 -> 0.15 changes only the version; the
// layer in an older file is a read error.

#include <catch2/catch_test_macros.hpp>
#include <limits>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "rtt/io/edit.hpp"
#include "rtt/io/json_io.hpp"
#include "rtt/model/parameters.hpp"
#include "rtt/model/surface.hpp"
#include "rtt/model/system.hpp"
#include "rtt/model/validate.hpp"
#include "test_support.hpp"

using nlohmann::json;
using rtt::model::ChirpedGrating;
using rtt::model::Param;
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

std::vector<std::string> codes(const System& s) {
  std::vector<std::string> out;
  for (const auto& d : rtt::model::validate(s)) out.push_back(d.code);
  return out;
}

/// The singlet with a chirped grating on L1.S1: G = (1350, -187.5 variable, 12), R = 0.019 mm.
System with_grating(double orientation_deg = 15.0) {
  System s = rtt::model::test::make_singlet();
  ChirpedGrating g;
  Param g1(-187.5);
  g1.variable = true;
  g.lines_per_mm = {Param(1350.0), g1, Param(12.0)};
  g.normalization_radius = Param(0.019);
  g.orientation_deg = orientation_deg;
  rtt::model::test::element(s, 1).surfaces[0].phases.push_back(g);
  return s;
}

const std::string kPhase = "/root/children/1/surfaces/0/phases/0";

}  // namespace

TEST_CASE("schema version is 0.15.0", "[io][0.15]") {
  REQUIRE(rtt::model::kSchemaVersion == "0.15.0");
}

TEST_CASE("chirped grating: round trip, canonical and edit form (ADR 0058, point 1)",
          "[io][0.15]") {
  const System s = with_grating();
  const std::string text = rtt::io::to_json(s);
  CHECK(rtt::io::parse_system(text) == s);
  const json p = json::parse(text)["root"]["children"][1]["surfaces"][0]["phases"][0];
  CHECK(p["type"] == "chirped_grating");
  CHECK(p["lines_per_mm"].size() == 3);
  CHECK(p["lines_per_mm"][1]["variable"] == true);
  CHECK(p["normalization_radius"] == 0.019);
  CHECK(p["orientation_deg"] == 15.0);
  // The canonical form leaves out orientation_deg 0; the edit form writes every key.
  const System plain = with_grating(0.0);
  const json c =
      json::parse(rtt::io::to_json(plain))["root"]["children"][1]["surfaces"][0]["phases"][0];
  CHECK_FALSE(c.contains("orientation_deg"));
  CHECK(rtt::io::parse_system(rtt::io::to_json(plain)) == plain);
  const json e =
      json::parse(rtt::io::to_edit_json(plain))["root"]["children"][1]["surfaces"][0]["phases"][0];
  CHECK(e.contains("orientation_deg"));
  CHECK(e["normalization_radius"].is_object());
  CHECK(e["lines_per_mm"][0].is_object());
}

TEST_CASE("chirped grating: Params in the order of the file (ADR 0058, point 1)", "[io][0.15]") {
  const System s = with_grating();
  std::vector<std::string> pointers;
  rtt::model::for_each_param(s, [&](std::string_view pointer, const Param& /*param*/) {
    if (pointer.starts_with(kPhase)) pointers.emplace_back(pointer);
  });
  CHECK(pointers == std::vector<std::string>{kPhase + "/lines_per_mm/0", kPhase + "/lines_per_mm/1",
                                             kPhase + "/lines_per_mm/2",
                                             kPhase + "/normalization_radius"});
  // Every pointer addresses its Param in the edit form.
  const json e = json::parse(rtt::io::to_edit_json(s));
  for (const std::string& p : pointers) CHECK(e.at(json::json_pointer(p)).contains("value"));
}

TEST_CASE("chirped grating: read errors at their pointers", "[io][0.15]") {
  const json base = json::parse(rtt::io::to_json(with_grating()));
  const auto with = [&](const auto& mutate) {
    json j = base;
    mutate(j["root"]["children"][1]["surfaces"][0]["phases"][0]);
    return error_pointer(j.dump());
  };
  CHECK(with([](json& p) { p.erase("lines_per_mm"); }) == kPhase);
  CHECK(with([](json& p) { p.erase("normalization_radius"); }) == kPhase);
  CHECK(with([](json& p) { p["coefficients"] = json::array(); }) == kPhase + "/coefficients");
  CHECK(with([](json& p) { p["lines_per_mm"] = 1350.0; }) == kPhase + "/lines_per_mm");
  CHECK(with([](json& p) { p["orientation_deg"] = "x"; }) == kPhase + "/orientation_deg");
}

TEST_CASE("chirped grating: validate (ADR 0058, point 4)", "[io][0.15]") {
  const auto code_of = [](const auto& mutate) {
    System s = with_grating();
    auto& g = std::get<ChirpedGrating>(rtt::model::test::element(s, 1).surfaces[0].phases[0]);
    mutate(g);
    return rtt::model::validate(s);
  };
  CHECK(codes(with_grating()).empty());
  // A negative higher coefficient and a negative orientation are fine.
  CHECK(code_of([](ChirpedGrating& g) {
          g.lines_per_mm[2].value = -40.0;
          g.orientation_deg = -30.0;
        }).empty());
  const auto one = [](const std::vector<rtt::model::Diagnostic>& d) {
    REQUIRE(d.size() == 1);
    return std::pair{d[0].code, d[0].location};
  };
  CHECK(one(code_of([](ChirpedGrating& g) { g.lines_per_mm.clear(); })) ==
        std::pair{std::string("phase.lines_per_mm_invalid"), kPhase + "/lines_per_mm"});
  CHECK(one(code_of([](ChirpedGrating& g) { g.lines_per_mm[0].value = 0.0; })) ==
        std::pair{std::string("phase.lines_per_mm_invalid"), kPhase + "/lines_per_mm/0"});
  // A G_0 that is not finite (API only) is one diagnostic, as at linear_grating.
  CHECK(one(code_of([](ChirpedGrating& g) {
          g.lines_per_mm[0].value = std::numeric_limits<double>::quiet_NaN();
        })) == std::pair{std::string("phase.lines_per_mm_invalid"), kPhase + "/lines_per_mm/0"});
  // ... while a higher coefficient that is not finite is value.not_finite at its value.
  CHECK(one(code_of([](ChirpedGrating& g) {
          g.lines_per_mm[1].value = std::numeric_limits<double>::infinity();
        })).first == "value.not_finite");
  CHECK(one(code_of([](ChirpedGrating& g) { g.normalization_radius.value = -1.0; })) ==
        std::pair{std::string("phase.radius_invalid"), kPhase + "/normalization_radius"});
}

TEST_CASE("migration 0.14 -> 0.15: content unchanged, the chirped grating needs 0.15",
          "[io][0.15]") {
  const System plain = rtt::model::test::make_singlet();
  json j = json::parse(rtt::io::to_json(plain));
  j["schema_version"] = "0.14.0";
  const System read = rtt::io::parse_system(j.dump());
  CHECK(read.schema_version == "0.15.0");
  CHECK(read == plain);
  CHECK(json::parse(rtt::io::to_json(read))["schema_version"] == "0.15.0");
  json old = json::parse(rtt::io::to_json(with_grating()));
  old["schema_version"] = "0.14.0";
  CHECK(error_pointer(old.dump()) == kPhase + "/type");
  old["schema_version"] = "0.9.0";
  CHECK(error_pointer(old.dump()) == kPhase + "/type");
  // An older file with the other phase layers still reads.
  json linear = json::parse(rtt::io::to_json(plain));
  linear["schema_version"] = "0.14.0";
  linear["root"]["children"][1]["surfaces"][0]["phases"] =
      json::array({json{{"type", "linear_grating"}, {"lines_per_mm", 300.0}}});
  CHECK(error_pointer(linear.dump()) == "<no error>");
}
