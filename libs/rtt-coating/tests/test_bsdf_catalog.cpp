// BSDF catalogues (ADR 0060, point 6; #459 PR 5): format, strict parser with JSON pointers and
// the BsdfLibrary that resolves "CATALOG:NAME".

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "rtt/coating/bsdf.hpp"

using Catch::Matchers::ContainsSubstring;
using nlohmann::json;
using rtt::coating::BsdfCatalog;
using rtt::coating::BsdfCatalogError;
using rtt::coating::BsdfLibrary;
using rtt::coating::BsdfTable;
using rtt::coating::UnknownBsdf;

namespace fs = std::filesystem;

namespace {

const fs::path kDemo = fs::path(RTT_CATALOG_DIR) / "bsdf" / "demo.json";

/// A small valid catalogue: 2 angles, 1 wavelength, 2 x 2 cells.
json small() {
  return json{{"format", "raytatouille-bsdf"},
              {"schema_version", "0.1.0"},
              {"catalog", "T"},
              {"bsdfs",
               {{{"name", "A"},
                 {"theta_i_deg", {0.0, 60.0}},
                 {"wavelengths_um", {0.55}},
                 {"cells", 2},
                 {"bsdf",
                  {{"dtype", "float64"},
                   {"shape", {2, 1, 2, 2}},
                   {"values", {0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.2, 0.2}}}}}}}};
}

std::string error_pointer(const json& j) {
  try {
    (void)rtt::coating::parse_bsdf_catalog(j.dump(), "t.json");
  } catch (const BsdfCatalogError& e) {
    return e.pointer();
  }
  return "<no error>";
}

}  // namespace

TEST_CASE("BSDF catalogue: the demo file", "[coating][bsdf]") {
  const BsdfCatalog c = rtt::coating::load_bsdf_catalog(kDemo);
  CHECK(c.name == "DEMO");
  REQUIRE(c.bsdfs.size() == 1);
  const BsdfTable& t = c.bsdfs[0];
  CHECK(t.name == "LAMBERT_20");
  CHECK(t.theta_i_deg == std::vector<double>{0.0, 45.0, 85.0});
  CHECK(t.phi_i_deg.empty());
  CHECK(t.phi_count() == 1);
  CHECK(t.wavelengths_um == std::vector<double>{0.5, 0.65});
  CHECK(t.cells == 4);
  CHECK(t.theta_s_max_deg == 90.0);
  REQUIRE(t.bsdf.size() == 3 * 2 * 4 * 4);
  CHECK(std::abs(t.bsdf[0] - 0.2 / std::numbers::pi) < 1e-15);
  CHECK(t.specular.size() == 6);
  CHECK(t.standard_error.empty());
  CHECK(t.provenance.solver == "analytic");
}

TEST_CASE("BSDF catalogue: errors at their pointers", "[coating][bsdf]") {
  CHECK(error_pointer(small()) == "<no error>");
  json j = small();
  j["format"] = "raytatouille-coatings";
  CHECK(error_pointer(j) == "/format");
  j = small();
  j["schema_version"] = "0.2.0";
  CHECK(error_pointer(j) == "/schema_version");
  j = small();
  j["bsdfs"][0]["extra"] = 1;
  CHECK(error_pointer(j) == "/bsdfs/0/extra");
  j = small();
  j["bsdfs"][0]["name"] = "A:B";
  CHECK(error_pointer(j) == "/bsdfs/0/name");
  j = small();
  j["bsdfs"][0]["theta_i_deg"] = {60.0, 0.0};
  CHECK(error_pointer(j) == "/bsdfs/0/theta_i_deg/1");
  j = small();
  j["bsdfs"][0]["theta_i_deg"] = {0.0, 90.0};
  CHECK(error_pointer(j) == "/bsdfs/0/theta_i_deg/1");
  j = small();
  j["bsdfs"][0]["cells"] = 0;
  CHECK(error_pointer(j) == "/bsdfs/0/cells");
  j = small();
  j["bsdfs"][0]["bsdf"]["shape"] = {2, 1, 2, 3};
  CHECK(error_pointer(j) == "/bsdfs/0/bsdf/shape");
  j = small();
  j["bsdfs"][0]["bsdf"]["dtype"] = "float32";
  CHECK(error_pointer(j) == "/bsdfs/0/bsdf/dtype");
  j = small();
  j["bsdfs"][0]["bsdf"]["values"][3] = -0.1;
  CHECK(error_pointer(j) == "/bsdfs/0/bsdf/values/3");
  j = small();
  j["bsdfs"][0]["bsdf"]["values"].erase(7);
  CHECK(error_pointer(j) == "/bsdfs/0/bsdf/values");
  j = small();
  j["bsdfs"][0]["specular"] = {{"dtype", "float64"}, {"shape", {2, 1}}, {"values", {0.5, 1.5}}};
  CHECK(error_pointer(j) == "/bsdfs/0/specular/values/1");
  j = small();
  j["bsdfs"][0]["theta_s_max_deg"] = 95.0;
  CHECK(error_pointer(j) == "/bsdfs/0/theta_s_max_deg");
  j = small();
  j["bsdfs"].push_back(j["bsdfs"][0]);
  CHECK(error_pointer(j) == "/bsdfs/1/name");
  // anisotropic: phi_i adds the first axis
  j = small();
  j["bsdfs"][0]["phi_i_deg"] = {0.0, 90.0};
  CHECK(error_pointer(j) == "/bsdfs/0/bsdf/shape");
  j["bsdfs"][0]["bsdf"]["shape"] = {2, 2, 1, 2, 2};
  j["bsdfs"][0]["bsdf"]["values"] = std::vector<double>(16, 0.1);
  CHECK(error_pointer(j) == "<no error>");
}

TEST_CASE("BsdfLibrary: files, directories, references", "[coating][bsdf]") {
  BsdfLibrary lib;
  lib.add_catalog(kDemo.parent_path());
  const auto t = lib.resolve("DEMO:LAMBERT_20");
  REQUIRE(t != nullptr);
  CHECK(t->cells == 4);
  CHECK(lib.find("DEMO:NONE") == nullptr);
  CHECK_THROWS_WITH(lib.resolve("DEMO:NONE"), ContainsSubstring("not found in catalog DEMO"));
  CHECK_THROWS_WITH(lib.resolve("X:Y"), ContainsSubstring("not loaded"));
  CHECK_THROWS_AS(lib.resolve("NOCOLON"), UnknownBsdf);
  CHECK_THROWS_AS(lib.add_catalog(kDemo), std::invalid_argument);  // already loaded
  // a catalogue built in code is checked like a file
  BsdfCatalog c = rtt::coating::parse_bsdf_catalog(small().dump());
  c.name = "CODE";
  c.bsdfs[0].bsdf[0] = -1.0;
  CHECK_THROWS_AS(lib.add(c), std::invalid_argument);
  c.bsdfs[0].bsdf[0] = 0.1;
  lib.add(c);
  CHECK(lib.find("CODE:A") != nullptr);
}
