// Schema 0.14 (ADR 0057, point 9; decisions 13 and 14 on #450): the section "nonsequential" with
// sources, detectors, bodies and stops. The migration 0.13 -> 0.14 changes only the version; the
// section in an older file is a read error.

#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "rtt/io/edit.hpp"
#include "rtt/io/json_io.hpp"
#include "rtt/model/nonsequential.hpp"
#include "rtt/model/system.hpp"
#include "rtt/model/validate.hpp"
#include "test_support.hpp"

using nlohmann::json;
using rtt::model::IntensityDetectorSpec;
using rtt::model::IrradianceDetectorSpec;
using rtt::model::NonseqSource;
using rtt::model::NonseqSplitting;
using rtt::model::Nonsequential;
using rtt::model::RimInteraction;
using rtt::model::SourceCircle;
using rtt::model::SourceKind;
using rtt::model::SourceRectangle;
using rtt::model::SourceSampling;
using rtt::model::SurfaceId;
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

/// The singlet with every kind of source and detector and values off the defaults.
System with_section() {
  System s = rtt::model::test::make_singlet();
  Nonsequential n;
  n.splitting = NonseqSplitting::Full;
  n.seed = 7;
  n.max_depth = 12;
  n.min_relative_power = 0.0;
  n.report_min_share = 0.25;
  NonseqSource point;
  point.name = "P";
  point.max_angle_deg = 30.0;
  point.pose.position[2] = -10.0;
  point.power = 2.0;
  point.rays = 1000;
  NonseqSource coll;
  coll.name = "C";
  coll.kind = SourceKind::Collimated;
  coll.shape = SourceRectangle{1.5, 0.5};
  coll.relative_to = "/root/children/1";
  coll.pose.rotation_deg[0] = 5.0;
  coll.power = 0.5;
  coll.rays = 400;
  coll.sampling = SourceSampling::Grid;
  coll.wavelengths = {0};
  NonseqSource lambert;
  lambert.name = "L";
  lambert.kind = SourceKind::Lambert;
  lambert.shape = SourceCircle{0.25};
  lambert.max_angle_deg = 60.0;
  lambert.power = 0.1;
  lambert.rays = 10;
  n.sources = {point, coll, lambert};
  IrradianceDetectorSpec irr;
  irr.name = "screen";
  irr.surface = SurfaceId("IMG");
  irr.pixels = {20, 10};
  irr.transparent = true;
  IntensityDetectorSpec far;
  far.name = "far";
  far.theta_max_deg = 45.0;
  far.bins = {9, 4};
  far.relative_to = "/root";
  n.detectors = {irr, far};
  n.bodies = {{"L1", RimInteraction::Absorber}};
  n.stops = {{"stop", 3.0}};
  s.nonsequential = n;
  return s;
}

}  // namespace

TEST_CASE("schema version is 0.18.0", "[io][0.14]") {
  REQUIRE(rtt::model::kSchemaVersion == "0.18.0");
}

TEST_CASE("the section nonsequential round-trips in both forms", "[io][0.14]") {
  const System s = with_section();
  REQUIRE(codes(s).empty());
  CHECK(rtt::io::parse_system(rtt::io::to_json(s)) == s);
  CHECK(rtt::io::parse_system(rtt::io::to_edit_json(s)) == s);
  const json j = json::parse(rtt::io::to_json(s));
  const json& n = j["nonsequential"];
  CHECK(n["splitting"] == "full");
  CHECK(n["seed"] == 7);
  CHECK(n["max_depth"] == 12);
  CHECK(n["sources"][0] ==
        json::parse(R"({"name": "P", "kind": "point", "pose": {"position": [0.0, 0.0, -10.0]},
                        "max_angle_deg": 30.0, "power": 2.0, "rays": 1000})"));
  CHECK(n["sources"][1] == json::parse(R"({"name": "C", "kind": "collimated",
                        "pose": {"rotation_deg": [5.0, 0.0, 0.0]}, "relative_to": "/root/children/1",
                        "shape": {"type": "rectangular", "half_width_x": 1.5, "half_width_y": 0.5},
                        "power": 0.5, "rays": 400, "sampling": "grid", "wavelengths": [0]})"));
  CHECK(n["sources"][2] == json::parse(R"({"name": "L", "kind": "lambert",
                        "shape": {"type": "circular", "radius": 0.25}, "max_angle_deg": 60.0,
                        "power": 0.1, "rays": 10})"));
  CHECK(n["detectors"][0] ==
        json::parse(R"({"name": "screen", "kind": "irradiance", "surface": "IMG",
                        "pixels": [20, 10], "transparent": true})"));
  CHECK(n["detectors"][1] ==
        json::parse(R"({"name": "far", "kind": "intensity", "relative_to": "/root",
                        "theta_max_deg": 45.0, "bins": [9, 4]})"));
  CHECK(n["bodies"] == json::parse(R"([{"element": "L1", "rim": "absorber"}])"));
  CHECK(n["stops"] == json::parse(R"([{"element": "stop", "screen_scale": 3.0}])"));
}

TEST_CASE("the canonical form omits the defaults of the section", "[io][0.14]") {
  System s = rtt::model::test::make_singlet();
  s.nonsequential = Nonsequential{};
  const json j = json::parse(rtt::io::to_json(s));
  CHECK(j["nonsequential"] == json::parse(R"({"sources": [], "detectors": []})"));
  CHECK(rtt::io::parse_system(j.dump()) == s);
  // the edit form writes every value
  const json e = json::parse(rtt::io::to_edit_json(s))["nonsequential"];
  for (const char* key : {"splitting", "seed", "max_depth", "min_relative_power",
                          "report_min_share", "sources", "detectors", "bodies", "stops"}) {
    INFO(key);
    CHECK(e.contains(key));
  }
  // without the section nothing is written
  const System plain = rtt::model::test::make_singlet();
  CHECK_FALSE(json::parse(rtt::io::to_json(plain)).contains("nonsequential"));
  CHECK_FALSE(json::parse(rtt::io::to_edit_json(plain)).contains("nonsequential"));
}

TEST_CASE("reading the section: keys and types are checked", "[io][0.14]") {
  const json j = json::parse(rtt::io::to_json(with_section()));
  const auto broken = [&](const std::string& pointer, const json& value) {
    json k = j;
    k[json::json_pointer(pointer)] = value;
    return error_pointer(k.dump());
  };
  CHECK(broken("/nonsequential/splitting", "russian") == "/nonsequential/splitting");
  CHECK(broken("/nonsequential/seed", -1) == "/nonsequential/seed");
  CHECK(broken("/nonsequential/max_depth", 4294967296ULL) == "/nonsequential/max_depth");
  CHECK(broken("/nonsequential/unknown", 1) == "/nonsequential/unknown");
  CHECK(broken("/nonsequential/sources/0/kind", "laser") == "/nonsequential/sources/0/kind");
  // a point source has no shape, a collimated one no angle (an unknown key is an error at its
  // pointer); shapes need their keys
  CHECK(broken("/nonsequential/sources/0/shape", json{{"type", "circular"}, {"radius", 1.0}}) ==
        "/nonsequential/sources/0/shape");
  CHECK(broken("/nonsequential/sources/1/max_angle_deg", 10.0) ==
        "/nonsequential/sources/1/max_angle_deg");
  CHECK(broken("/nonsequential/sources/2/shape", json{{"type", "circular"}}) ==
        "/nonsequential/sources/2/shape");
  CHECK(broken("/nonsequential/sources/2/shape/type", "hexagon") ==
        "/nonsequential/sources/2/shape/type");
  CHECK(broken("/nonsequential/sources/0/rays", 1.5) == "/nonsequential/sources/0/rays");
  CHECK(broken("/nonsequential/sources/1/wavelengths/0", 65536) ==
        "/nonsequential/sources/1/wavelengths/0");
  CHECK(broken("/nonsequential/sources/1/sampling", "sobol") ==
        "/nonsequential/sources/1/sampling");
  CHECK(broken("/nonsequential/detectors/0/pixels", json::array({1, 2, 3})) ==
        "/nonsequential/detectors/0/pixels");
  CHECK(broken("/nonsequential/detectors/1/surface", "IMG") ==
        "/nonsequential/detectors/1/surface");
  CHECK(broken("/nonsequential/detectors/0/kind", "radiance") == "/nonsequential/detectors/0/kind");
  CHECK(broken("/nonsequential/bodies/0/rim", "black") == "/nonsequential/bodies/0/rim");
  CHECK(broken("/nonsequential/stops/0/screen_scale", "big") ==
        "/nonsequential/stops/0/screen_scale");
  json missing = j;
  missing["nonsequential"]["sources"][0].erase("power");
  CHECK(error_pointer(missing.dump()) == "/nonsequential/sources/0");
  json no_shape = j;
  no_shape["nonsequential"]["sources"][1].erase("shape");
  CHECK(error_pointer(no_shape.dump()) == "/nonsequential/sources/1");
}

TEST_CASE("validate: a pose of the section holds plain numbers (decision 14 on #450)",
          "[io][0.14]") {
  // A Param object reads, but anything beyond a plain value is nonsequential.pose_param.
  json j = json::parse(rtt::io::to_json(with_section()));
  j["nonsequential"]["sources"][0]["pose"]["position"][2] =
      json{{"value", -10.0}, {"variable", true}};
  CHECK(codes(rtt::io::parse_system(j.dump())) ==
        std::vector<std::string>{"nonsequential.pose_param"});
  j["nonsequential"]["sources"][0]["pose"]["position"][2] = json{{"value", -10.0}};
  CHECK(codes(rtt::io::parse_system(j.dump())).empty());
  j["nonsequential"]["detectors"][1]["pose"] = json{{"rotation_deg", {json{{"param", "A"}}, 0, 0}}};
  bool found = false;
  for (const std::string& c : codes(rtt::io::parse_system(j.dump()))) {
    found = found || c == "nonsequential.pose_param";
  }
  CHECK(found);
}

TEST_CASE("migration 0.13 -> 0.14: content unchanged, the section needs 0.14", "[io][0.14]") {
  const System plain = rtt::model::test::make_singlet();
  json j = json::parse(rtt::io::to_json(plain));
  j["schema_version"] = "0.13.0";
  const System read = rtt::io::parse_system(j.dump());
  CHECK(read.schema_version == "0.18.0");
  CHECK(read == plain);
  CHECK(json::parse(rtt::io::to_json(read))["schema_version"] == "0.18.0");
  json old = json::parse(rtt::io::to_json(with_section()));
  old["schema_version"] = "0.13.0";
  CHECK(error_pointer(old.dump()) == "/nonsequential");
  old["schema_version"] = "0.4.0";
  CHECK(error_pointer(old.dump()) == "/nonsequential");
}

TEST_CASE("validate: shape and angle by the kind of a source", "[io][0.14]") {
  // with_section() always has the section; bound by value (bugprone-unchecked-optional-access).
  const auto code_of = [](const auto& mutate) {
    System s = with_section();
    Nonsequential n = s.nonsequential.value_or(Nonsequential{});
    mutate(n.sources);
    s.nonsequential = n;
    return codes(s);
  };
  using Codes = std::vector<std::string>;
  CHECK(code_of([](auto& v) { v[0].shape = SourceCircle{1.0}; }) ==
        Codes{"nonsequential.shape_invalid"});  // a point has no shape
  CHECK(code_of([](auto& v) { v[1].shape.reset(); }) ==
        Codes{"nonsequential.shape_invalid"});  // a collimated source needs one
  CHECK(code_of([](auto& v) { v[1].max_angle_deg = 10.0; }) ==
        Codes{"nonsequential.angle_invalid"});                          // and has no angle
  CHECK(code_of([](auto& v) { v[2].max_angle_deg = 90.0; }).empty());   // the Lambert limit
  CHECK(code_of([](auto& v) { v[0].max_angle_deg.reset(); }).empty());  // default 180
  // the writer keeps an explicit angle, also the default value of the kind
  System s = with_section();
  Nonsequential n = s.nonsequential.value_or(Nonsequential{});
  n.sources[0].max_angle_deg = 180.0;
  s.nonsequential = n;
  CHECK(json::parse(rtt::io::to_json(s))["nonsequential"]["sources"][0]["max_angle_deg"] == 180.0);
  CHECK(rtt::io::parse_system(rtt::io::to_json(s)) == s);
}

TEST_CASE("validate: the ranges of the section, at and beyond each limit", "[io][0.14]") {
  // Review of PR 5: every limit once just inside (no diagnostic) and once beyond (its code).
  const auto code_of = [](const auto& mutate) {
    System s = with_section();
    Nonsequential n = s.nonsequential.value_or(Nonsequential{});
    mutate(n);
    s.nonsequential = n;
    return codes(s);
  };
  using Codes = std::vector<std::string>;
  using N = Nonsequential;
  const Codes option{"nonsequential.option_invalid"};
  CHECK(code_of([](N& n) { n.seed = (std::uint64_t{1} << 53U) - 1U; }).empty());
  CHECK(code_of([](N& n) { n.seed = std::uint64_t{1} << 53U; }) == option);
  CHECK(code_of([](N& n) { n.min_relative_power = -1e-300; }) == option);
  CHECK(code_of([](N& n) { n.min_relative_power = std::nan(""); }) == option);
  CHECK(code_of([](N& n) { n.report_min_share = 1.0; }).empty());
  CHECK(code_of([](N& n) { n.report_min_share = 1.0 + 1e-15; }) == option);
  CHECK(code_of([](N& n) { n.report_min_share = 0.0; }).empty());
  const Codes angle{"nonsequential.angle_invalid"};
  CHECK(code_of([](N& n) { n.sources[0].max_angle_deg = 180.0; }).empty());
  CHECK(code_of([](N& n) { n.sources[0].max_angle_deg = 180.0 + 1e-13; }) == angle);
  CHECK(code_of([](N& n) { n.sources[0].max_angle_deg = 0.0; }) == angle);
  CHECK(code_of([](N& n) { n.sources[2].max_angle_deg = 90.0 + 1e-13; }) == angle);
  CHECK(code_of([](N& n) {
          std::get<IntensityDetectorSpec>(n.detectors[1]).theta_max_deg = 180.0;
        }).empty());
  CHECK(code_of([](N& n) {
          std::get<IntensityDetectorSpec>(n.detectors[1]).theta_max_deg = 0.0;
        }) == angle);
  const Codes rays{"nonsequential.rays_invalid"};
  CHECK(code_of([](N& n) { n.sources[0].rays = std::uint64_t{1} << 40U; }).empty());
  CHECK(code_of([](N& n) { n.sources[0].rays = (std::uint64_t{1} << 40U) + 1U; }) == rays);
  CHECK(code_of([](N& n) { n.sources[0].rays = 0; }) == rays);
  const Codes wl{"nonsequential.wavelength_invalid"};
  CHECK(code_of([](N& n) { n.sources[0].wavelengths = {0}; }).empty());
  CHECK(code_of([](N& n) { n.sources[0].wavelengths = {1}; }) == wl);  // one wavelength
  const Codes shape{"nonsequential.shape_invalid"};
  CHECK(code_of([](N& n) { n.sources[2].shape = SourceCircle{0.0}; }) == shape);
  CHECK(code_of([](N& n) { n.sources[1].shape = SourceRectangle{0.0, 1.0}; }) == shape);
  const Codes bins{"nonsequential.bins_invalid"};
  CHECK(code_of([](N& n) {
          std::get<IntensityDetectorSpec>(n.detectors[1]).bins = {4096, 4096};
        }).empty());  // exactly 2^24
  CHECK(code_of([](N& n) {
          std::get<IntensityDetectorSpec>(n.detectors[1]).bins = {4096, 4097};
        }) == bins);
  CHECK(code_of([](N& n) {
          std::get<IrradianceDetectorSpec>(n.detectors[0]).pixels = {65536, 65536};
        }) == bins);
  // a pose with a reference or a non-finite pivot
  CHECK(code_of([](N& n) {
          n.sources[0].pose.reference = rtt::model::PoseReference::RelativeToPreceding;
        }) == Codes{"nonsequential.pose_param"});
  CHECK(code_of([](N& n) { n.sources[0].pose.pivot[1] = std::nan(""); }) ==
        Codes{"value.not_finite"});
  // names are unique per list: a source and a detector may share one, two sources may not
  CHECK(code_of([](N& n) { n.sources[0].name = "screen"; }).empty());
  CHECK(code_of([](N& n) { n.sources[1].name = "P"; }) == Codes{"nonsequential.name_duplicate"});
  // a body must be a lens or plate, a stop entry a stop
  CHECK(code_of([](N& n) { n.bodies[0].element = "stop"; }) == Codes{"nonsequential.element_kind"});
  CHECK(code_of([](N& n) { n.bodies.push_back({"image", RimInteraction::Fresnel}); }) ==
        Codes{"nonsequential.element_kind"});
  // entries for inactive elements are allowed (Nachtrag PR 5, d)
  System inactive = with_section();
  rtt::model::test::element(inactive, 1).active = false;
  rtt::model::test::element(inactive, 0).active = false;
  for (const std::string& c : codes(inactive)) CHECK(c.rfind("nonsequential.", 0) != 0);
}

TEST_CASE("a pose Param that is not plain survives the round trip", "[io][0.14]") {
  // Only from the API (validate: nonsequential.pose_param); the writer keeps it as an object.
  System s = with_section();
  Nonsequential n = s.nonsequential.value_or(Nonsequential{});
  n.sources[0].pose.position[2].variable = true;
  s.nonsequential = n;
  CHECK(rtt::io::parse_system(rtt::io::to_json(s)) == s);
  CHECK(rtt::io::parse_system(rtt::io::to_edit_json(s)) == s);
}
