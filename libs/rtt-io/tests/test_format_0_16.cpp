// Schema 0.16 (ADR 0060, point 1; decisions on #459): the surface field "scatter" (Lambert, Gauss,
// ABg, table; target aid and q) and the options "scatter_rays" and "roulette" of "nonsequential".
// The migration 0.15 -> 0.16 changes only the version; the new keys in an older file are read
// errors. No effect in the tracer yet (PR 1 of ADR 0060, point 10).

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <limits>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "rtt/io/edit.hpp"
#include "rtt/io/json_io.hpp"
#include "rtt/model/nonsequential.hpp"
#include "rtt/model/surface.hpp"
#include "rtt/model/system.hpp"
#include "rtt/model/validate.hpp"
#include "test_support.hpp"

using nlohmann::json;
using rtt::model::AbgScatter;
using rtt::model::GaussScatter;
using rtt::model::LambertScatter;
using rtt::model::ScatterTargetElement;
using rtt::model::ScatterTargetSphere;
using rtt::model::SurfaceScatter;
using rtt::model::System;
using rtt::model::TableScatter;

namespace {

std::string error_pointer(const std::string& text) {
  try {
    [[maybe_unused]] const System s = rtt::io::parse_system(text);
  } catch (const rtt::io::ParseError& e) {
    return e.pointer();
  }
  return "<no error>";
}

/// (code, location) of every diagnostic.
std::vector<std::pair<std::string, std::string>> diagnostics(const System& s) {
  std::vector<std::pair<std::string, std::string>> out;
  for (const auto& d : rtt::model::validate(s)) out.emplace_back(d.code, d.location);
  return out;
}

const std::string kScatter = "/root/children/1/surfaces/0/scatter";

/// The singlet with scattering on L1.S1: Lambert in reflection, ABg in transmission, a sphere as
/// target with q = 0.3; and the nonsequential options scatter_rays 4 and roulette 1e-3.
/// The nonsequential options scatter_rays 4 and roulette 1e-3.
rtt::model::Nonsequential options() {
  rtt::model::Nonsequential n;
  n.scatter_rays = 4;
  n.roulette_threshold = 1e-3;
  return n;
}

System with_scatter() {
  System s = rtt::model::test::make_singlet();
  SurfaceScatter sc;
  sc.reflect = LambertScatter{0.02};
  sc.transmit = AbgScatter{0.01, 1e-3, 2.0};
  sc.target = ScatterTargetSphere{{0.0, 0.0, 100.0}, 5.0};
  sc.q = 0.3;
  rtt::model::test::element(s, 1).surfaces[0].scatter = sc;
  s.nonsequential = options();
  return s;
}

/// with_scatter() with other nonsequential options (bound by value: no optional access).
System with_options(const rtt::model::Nonsequential& n) {
  System s = with_scatter();
  s.nonsequential = n;
  return s;
}

}  // namespace

TEST_CASE("schema version is 0.16.0", "[io][0.16]") {
  REQUIRE(rtt::model::kSchemaVersion == "0.16.0");
}

TEST_CASE("scatter and the nonsequential options round-trip in both forms", "[io][0.16]") {
  System s = with_scatter();
  CHECK(diagnostics(s).empty());
  CHECK(rtt::io::parse_system(rtt::io::to_json(s)) == s);
  CHECK(rtt::io::parse_system(rtt::io::to_edit_json(s)) == s);
  const json j = json::parse(rtt::io::to_json(s));
  const json& sc = j["root"]["children"][1]["surfaces"][0]["scatter"];
  CHECK(sc["reflect"] == json{{"type", "lambert"}, {"rho", 0.02}});
  CHECK(sc["transmit"] == json{{"type", "abg"}, {"a", 0.01}, {"b", 1e-3}, {"g", 2.0}});
  CHECK(sc["target"] == json{{"sphere", {{"centre", {0.0, 0.0, 100.0}}, {"radius", 5.0}}}});
  CHECK(sc["q"] == 0.3);
  CHECK(j["nonsequential"]["scatter_rays"] == 4);
  CHECK(j["nonsequential"]["roulette"] == json{{"threshold", 1e-3}});
  // the other models and the element target
  auto& surface = rtt::model::test::element(s, 1).surfaces[0];
  surface.scatter = SurfaceScatter{GaussScatter{0.05, 0.2}, TableScatter{"SPECKLE:ground_glass"},
                                   ScatterTargetElement{"L1"}, 0.3};
  CHECK(diagnostics(s).empty());
  CHECK(rtt::io::parse_system(rtt::io::to_json(s)) == s);
  // defaults are omitted in the canonical form, written in the edit form
  System plain = rtt::model::test::make_singlet();
  plain.nonsequential = rtt::model::Nonsequential{};
  const json canonical = json::parse(rtt::io::to_json(plain));
  CHECK_FALSE(canonical["nonsequential"].contains("scatter_rays"));
  CHECK_FALSE(canonical["nonsequential"].contains("roulette"));
  CHECK(json::parse(rtt::io::to_edit_json(plain))["nonsequential"]["scatter_rays"] == 1);
}

TEST_CASE("scatter: read errors at their pointers", "[io][0.16]") {
  json j = json::parse(rtt::io::to_json(with_scatter()));
  json& sc = j["root"]["children"][1]["surfaces"][0]["scatter"];
  json bad = j;
  bad["root"]["children"][1]["surfaces"][0]["scatter"]["reflect"]["type"] = "phong";
  CHECK(error_pointer(bad.dump()) == kScatter + "/reflect/type");
  bad = j;
  bad["root"]["children"][1]["surfaces"][0]["scatter"]["transmit"].erase("g");
  CHECK(error_pointer(bad.dump()) == kScatter + "/transmit");
  bad = j;
  bad["root"]["children"][1]["surfaces"][0]["scatter"]["target"] =
      json{{"element", "L1"}, {"sphere", sc["target"]["sphere"]}};
  CHECK(error_pointer(bad.dump()) == kScatter + "/target");
  bad = j;
  bad["root"]["children"][1]["surfaces"][0]["scatter"]["spin"] = 1;
  CHECK(error_pointer(bad.dump()) == kScatter + "/spin");
  bad = j;
  bad["nonsequential"]["roulette"] = json{{"limit", 1e-3}};
  CHECK(error_pointer(bad.dump()) == "/nonsequential/roulette/limit");
}

TEST_CASE("scatter: validate checks ranges, targets and sides", "[io][0.16]") {
  using D = std::pair<std::string, std::string>;
  const auto one = [](const System& s) {
    const auto d = diagnostics(s);
    REQUIRE(d.size() == 1);
    return d[0];
  };
  const auto with = [](auto change) {
    System s = with_scatter();
    change(rtt::model::test::element(s, 1).surfaces[0], s);
    return s;
  };
  CHECK(one(with([](auto& f, System&) { f.scatter->reflect = LambertScatter{1.5}; })) ==
        D{"scatter.parameter_invalid", kScatter + "/reflect/rho"});
  CHECK(one(with([](auto& f, System&) { f.scatter->reflect = GaussScatter{0.1, 0.0}; })) ==
        D{"scatter.parameter_invalid", kScatter + "/reflect/sigma"});
  CHECK(one(with([](auto& f, System&) { f.scatter->transmit = AbgScatter{0.01, 0.0, 2.0}; })) ==
        D{"scatter.parameter_invalid", kScatter + "/transmit/b"});
  CHECK(one(with([](auto& f, System&) {
          f.scatter->transmit = AbgScatter{0.01, 1e-3, std::numeric_limits<double>::quiet_NaN()};
        })) == D{"scatter.parameter_invalid", kScatter + "/transmit/g"});
  CHECK(one(with([](auto& f, System&) { f.scatter->transmit = TableScatter{"no_catalog"}; })) ==
        D{"scatter.parameter_invalid", kScatter + "/transmit/name"});
  CHECK(one(with([](auto& f, System&) { f.scatter->q = 1.0; })) ==
        D{"scatter.target_invalid", kScatter + "/q"});
  CHECK(one(with([](auto& f, System&) { f.scatter->target.reset(); })) ==
        D{"scatter.target_invalid", kScatter + "/q"});
  CHECK(one(with([](auto& f, System&) { f.scatter->target = ScatterTargetElement{"nobody"}; })) ==
        D{"scatter.target_invalid", kScatter + "/target/element"});
  CHECK(one(with([](auto& f, System&) {
          f.scatter->target = ScatterTargetSphere{{0.0, 0.0, 0.0}, -1.0};
        })) == D{"scatter.target_invalid", kScatter + "/target/sphere/radius"});
  // an absorber has neither a reflected nor a transmitted branch
  const auto absorber =
      diagnostics(with([](auto& f, System&) { f.interaction = rtt::model::Absorber{}; }));
  CHECK(absorber == std::vector<D>{{"scatter.side_without_branch", kScatter + "/transmit"},
                                   {"scatter.side_without_branch", kScatter + "/reflect"}});
  // reflect at an ideal lens, transmit at an ideal mirror: one branch only
  for (const rtt::model::Interaction& only_transmit :
       {rtt::model::Interaction{rtt::model::IdealLens{}},
        rtt::model::Interaction{rtt::model::IdealPolarizer{}}}) {
    // an ideal element inside a lens has diagnostics of its own; only this one counts here
    const auto d = diagnostics(with([&](auto& f, System&) { f.interaction = only_transmit; }));
    CHECK(std::find(d.begin(), d.end(), D{"scatter.side_without_branch", kScatter + "/reflect"}) !=
          d.end());
  }
  CHECK(one(with([](auto& f, System&) { f.interaction = rtt::model::IdealMirror{}; })) ==
        D{"scatter.side_without_branch", kScatter + "/transmit"});
  // a target without a model
  CHECK(one(with([](auto& f, System&) {
          f.scatter->reflect.reset();
          f.scatter->transmit.reset();
        })) == D{"scatter.target_invalid", kScatter});
  // a detector surface has no branches; a mirror element no transmitted branch
  System s = with_scatter();
  auto& image = rtt::model::test::element(s, 2);
  REQUIRE(image.kind == rtt::model::ElementKind::Detector);
  image.surfaces[0].scatter = SurfaceScatter{LambertScatter{0.1}, {}, {}, {}};
  CHECK(one(s) == D{"scatter.side_without_branch", "/root/children/2/surfaces/0/scatter"});
  s = with_scatter();
  rtt::model::test::element(s, 1).surfaces[0].scatter =
      SurfaceScatter{LambertScatter{0.02}, AbgScatter{0.01, 1e-3, 2.0}, {}, {}};
  rtt::model::test::element(s, 1).kind = rtt::model::ElementKind::Mirror;
  rtt::model::test::element(s, 1).surfaces.resize(1);
  const auto mirror = diagnostics(s);
  CHECK(std::find(mirror.begin(), mirror.end(),
                  D{"scatter.side_without_branch", kScatter + "/transmit"}) != mirror.end());
  // nonsequential options
  rtt::model::Nonsequential n = options();
  n.scatter_rays = 0;
  CHECK(one(with_options(n)) == D{"nonsequential.option_invalid", "/nonsequential/scatter_rays"});
  n = options();
  n.roulette_threshold = -1.0;
  CHECK(one(with_options(n)) ==
        D{"nonsequential.option_invalid", "/nonsequential/roulette/threshold"});
  n = options();
  n.roulette_threshold = 1e-7;  // below min_relative_power 1e-6
  CHECK(one(with_options(n)) ==
        D{"nonsequential.roulette_ineffective", "/nonsequential/roulette/threshold"});
}

TEST_CASE("migration 0.15 -> 0.16: content unchanged, scattering needs 0.16", "[io][0.16]") {
  const System plain = rtt::model::test::make_singlet();
  json j = json::parse(rtt::io::to_json(plain));
  j["schema_version"] = "0.15.0";
  const System read = rtt::io::parse_system(j.dump());
  CHECK(read.schema_version == "0.16.0");
  CHECK(read == plain);
  CHECK(json::parse(rtt::io::to_json(read))["schema_version"] == "0.16.0");
  json old = json::parse(rtt::io::to_json(with_scatter()));
  old.erase("nonsequential");
  old["schema_version"] = "0.15.0";
  CHECK(error_pointer(old.dump()) == kScatter);
  old["schema_version"] = "0.9.0";
  CHECK(error_pointer(old.dump()) == kScatter);
  json options = json::parse(rtt::io::to_json(plain));
  options["schema_version"] = "0.15.0";
  options["nonsequential"] = json{{"scatter_rays", 2}};
  CHECK(error_pointer(options.dump()) == "/nonsequential/scatter_rays");
  options["nonsequential"] = json{{"roulette", {{"threshold", 1e-3}}}};
  CHECK(error_pointer(options.dump()) == "/nonsequential/roulette");
}

TEST_CASE("scatter: ABg with a TIS above 1 at normal incidence is invalid", "[io][0.16]") {
  // Decision 5 on #459: TIS(0) = 2 pi A integral_0^1 r / (B + r^g) dr (Freniere 2012) must not
  // exceed 1; g = 2: pi A ln((B + 1) / B), g = 0: pi A / (B + 1). The limits lie between the
  // values below (B = 0.01, g = 2: A = 1 / (pi ln 101) = 0.068972...; B = 1, g = 0: A = 2 / pi).
  const auto with_abg = [](double a, double b, double g) {
    System s = with_scatter();
    rtt::model::test::element(s, 1).surfaces[0].scatter =
        SurfaceScatter{LambertScatter{0.02}, AbgScatter{a, b, g},
                       ScatterTargetSphere{{0.0, 0.0, 100.0}, 5.0}, 0.3};
    return diagnostics(s);
  };
  using D = std::pair<std::string, std::string>;
  const std::vector<D> invalid{{"scatter.parameter_invalid", kScatter + "/transmit/a"}};
  CHECK(with_abg(0.068, 0.01, 2.0).empty());
  CHECK(with_abg(0.070, 0.01, 2.0) == invalid);
  CHECK(with_abg(0.63, 1.0, 0.0).empty());
  CHECK(with_abg(0.64, 1.0, 0.0) == invalid);
}
