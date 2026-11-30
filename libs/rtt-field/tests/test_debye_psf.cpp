// Vector Debye PSF from rays (#468; rays.hpp `debye_psf`; ADR 0059, point 7; Fieldtracing
// `rtt_bridge.debye_psf`, test test_rtt_psf.py) and the warnings of rtt-field.
//
// Reference independent of the field path: the FFT PSF of rtt-analysis (pupil function, ADR 0032
// and 0033). At small NA (plano-convex singlet f = 100 mm, NA 0.05, about 0.4 waves of spherical
// aberration, m6/planoconvex_f10) the affine pupil mapping of rtt-analysis is exact enough and the
// vector field is almost scalar: Fieldtracing measured the same Strehl ratio within 1e-3 and the
// profile within 5e-4 (Strehl units).

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "rtt/analysis/psf.hpp"
#include "rtt/analysis/pupil.hpp"
#include "rtt/compile/compiled_system.hpp"
#include "rtt/diagnostics/codes.hpp"
#include "rtt/field/focus.hpp"
#include "rtt/field/fourier.hpp"
#include "rtt/field/rays.hpp"
#include "rtt/io/json_io.hpp"
#include "rtt/material/material.hpp"
#include "rtt/trace/sources.hpp"

using rtt::compile::CompiledSystem;
using rtt::compile::PathId;
using rtt::field::CVec3;
using rtt::field::debye_psf;
using rtt::field::DebyePsf;
using rtt::field::DebyePsfOptions;

namespace {

CompiledSystem load(const std::string& name) {
  const auto model = rtt::io::load_system(std::string(RTT_REFERENCE_DIR) + "/" + name);
  const rtt::material::MaterialLibrary lib;
  return rtt::compile::compile(model, lib);
}

bool has_code(const std::vector<rtt::model::Diagnostic>& d, const std::string& code) {
  for (const auto& x : d) {
    if (x.code == code) return true;
  }
  return false;
}

}  // namespace

TEST_CASE("debye_psf: small NA against the FFT PSF of rtt-analysis", "[field][psf]") {
  const CompiledSystem system = load("m6/planoconvex_f10.rtt.json");
  const DebyePsf psf = debye_psf(system, PathId{0}, 10.0);
  REQUIRE(psf.field.n == 512);
  CHECK(psf.exit_z == 10.0);
  CHECK(std::abs(psf.z_image - 106.36286919831225) < 1e-9);
  CHECK(std::abs(psf.sin_max - 0.05) < 2e-3);  // EPD 10 mm, f = 100 mm
  CHECK(psf.warnings.empty());                 // no mirror, N_F in the hundreds
  CHECK(psf.fresnel_number > 100.0);

  rtt::analysis::PupilFunctionOptions pupil_options;
  pupil_options.grid = 256;
  const auto pupil = rtt::analysis::pupil_function(system, PathId{0}, 0, 0, pupil_options);
  rtt::analysis::PsfOptions psf_options;
  psf_options.pupil = pupil_options;
  const double rt_strehl = rtt::analysis::psf(system, PathId{0}, 0, psf_options).strehl;
  REQUIRE(rt_strehl > 0.7);  // content guard: about 0.4 waves of spherical aberration
  REQUIRE(rt_strehl < 0.8);
  INFO("Strehl: Debye " << psf.strehl << ", FFT PSF " << rt_strehl);
  CHECK(std::abs(psf.strehl - rt_strehl) < 1e-3);

  // profile along x and y within three Airy radii, in Strehl units
  const std::vector<double> x = rtt::field::centered_grid(psf.field.n, psf.field.step);
  const std::size_t c = psf.field.n / 2;
  const double airy = 0.61 * 0.5876e-3 / 0.05;
  const auto steps = static_cast<std::size_t>(3.0 * airy / psf.field.step);
  REQUIRE(steps > 10);
  std::vector<rtt::analysis::Point2> pts;
  std::vector<double> ours;
  const double centre = psf.field.values[c * psf.field.n + c].squaredNorm();
  for (std::size_t j = 0; j < steps; ++j) {
    pts.push_back({x[c + j], 0.0});
    ours.push_back(psf.field.values[c * psf.field.n + c + j].squaredNorm() / centre * psf.strehl);
  }
  for (std::size_t j = 0; j < steps; ++j) {
    pts.push_back({0.0, x[c + j]});
    ours.push_back(psf.field.values[(c + j) * psf.field.n + c].squaredNorm() / centre * psf.strehl);
  }
  const std::vector<double> ref = rtt::analysis::psf_at(pupil, pts);
  double worst = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) worst = std::max(worst, std::abs(ours[i] - ref[i]));
  INFO("largest profile deviation " << worst);
  CHECK(worst < 5e-4);
}

TEST_CASE("debye_psf: a small Fresnel number is reported with the path", "[field][psf]") {
  const CompiledSystem system = load("m6/planoconvex_f10.rtt.json");
  DebyePsfOptions options;
  options.rings = 12;
  options.n = 32;
  options.pad = 1;
  // exit plane 1 mm before the image: N_F = a^2 / (lambda f) with a = 0.05 mm, about 4
  const DebyePsf psf = debye_psf(system, PathId{0}, 106.36286919831225 - 1.0, options);
  CHECK(psf.fresnel_number < 15.0);
  REQUIRE(has_code(psf.warnings, "field.debye_small_fresnel"));
  for (const auto& w : psf.warnings) CHECK(w.location == "/paths/0");
}

// debye_psf passes these warnings on (rays.cpp); a rotationally symmetric mirror path with image
// space towards +z is not among the reference systems, so the pass-through is not tested here.
TEST_CASE("trace_field marks a path with a mirror", "[field][psf]") {
  // on-axis paraboloid mirror (trace_field needs a rotationally symmetric path); the reflected
  // light runs towards -z to the focus at z = -100
  const CompiledSystem mirror = load("m6/paraboloid_f10.rtt.json");
  const auto field =
      rtt::field::trace_field(mirror, PathId{0}, rtt::trace::HexapolarPupil{6}, -80.0);
  REQUIRE(field.warnings.size() == 1);
  CHECK(field.warnings[0].code == "field.maslov_mirrors");
  CHECK(field.warnings[0].severity == rtt::model::Severity::Warning);
  CHECK(field.warnings[0].location == "/paths/0");

  const CompiledSystem lens = load("m6/planoconvex_f10.rtt.json");
  CHECK(rtt::field::trace_field(lens, PathId{0}, rtt::trace::HexapolarPupil{6}, 50.0)
            .warnings.empty());
}

TEST_CASE("debye_psf: input checks", "[field][psf]") {
  const CompiledSystem system = load("m6/planoconvex_f10.rtt.json");
  DebyePsfOptions options;
  options.rings = 0;
  CHECK_THROWS_AS(debye_psf(system, PathId{0}, 10.0, options), std::invalid_argument);
  CHECK_THROWS_AS(debye_psf(system, PathId{0}, 200.0), std::invalid_argument);  // behind the image
}

TEST_CASE("every field code has a case in rtt-field", "[field][diagnostics]") {
  const std::set<std::string> covered = {"field.debye_small_fresnel", "field.maslov_mirrors"};
  for (const rtt::diagnostics::CodeInfo& info : rtt::diagnostics::kCodes) {
    if (info.producer != "field") continue;
    INFO("no case for " << info.code);
    REQUIRE(covered.contains(std::string(info.code)));
  }
}
