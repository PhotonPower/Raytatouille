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
#include <limits>
#include <set>
#include <sstream>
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

// Ideal lens of focal length f behind a stop of radius a = f tan(asin NA), image in the focus
// (Fieldtracing test_rtt_psf.py, `_ideal_lens`): no aberration, the exit field is that of an
// aplanatic lens (ideal lens: sine condition, ADR 0031).
CompiledSystem ideal_lens(double na, double f) {
  const double a = f * std::tan(std::asin(na));
  std::ostringstream text;
  text.precision(17);
  text
      << R"({"schema_version": "0.16.0", "name": "ideal lens", "units": {"length": "mm",)"
      << R"( "wavelength": "um"}, "environment": {"medium": "VACUUM"}, "wavelengths": [{"um": 0.5,)"
      << R"( "reference": true}], "aperture": {"type": "epd", "value": )" << 2.0 * a
      << R"(}, "fields": {"points": [{}]}, "root": {"type": "assembly", "name": "system",)"
      << R"( "children": [{"type": "stop", "name": "stop", "surfaces": [{"id": "STO", "aperture":)"
      << R"( {"type": "circular", "radius": )" << a
      << R"(}}]}, {"type": "thin_element", "name": "IL", "pose": {"position": [0, 0, 1.0]},)"
      << R"( "surfaces": [{"id": "IL", "aperture": {"type": "circular", "radius": )" << 1.2 * a
      << R"(}, "interaction": {"type": "ideal_lens", "focal_length": )" << f
      << R"(}}]}, {"type": "detector", "name": "image", "pose": {"position": [0, 0, )" << 1.0 + f
      << R"(]}, "surfaces": [{"id": "IMG"}]}]}, "paths": [{"name": "main", "events": "auto"}]})";
  const rtt::material::MaterialLibrary lib;
  return rtt::compile::compile(rtt::io::parse_system(text.str()), lib);
}

// Full width at half maximum of a profile y(x) that falls from its value at x[0], linear
// interpolation at the first crossing.
double fwhm(const std::vector<double>& x, const std::vector<double>& y) {
  const double half = 0.5 * y[0];
  for (std::size_t i = 1; i < y.size(); ++i) {
    if (y[i] < half) {
      return 2.0 * (x[i - 1] + (half - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1]));
    }
  }
  return std::numeric_limits<double>::quiet_NaN();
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

TEST_CASE("debye_psf: ideal lens at NA 0.9, the vector focus", "[field][psf]") {
  // Fieldtracing test_rtt_psf.py: Strehl 1 without aberration; the focus is longer along the
  // polarization (x) than across, and E_z carries about a third of the energy (Richards and Wolf;
  // the vector field of an aplanatic lens, richards_wolf_focus).
  const double na = 0.9;
  const double f = 2.0;
  const CompiledSystem system = ideal_lens(na, f);
  DebyePsfOptions options;
  options.rings = 60;
  options.n = 128;
  options.pad = 8;
  const DebyePsf psf = debye_psf(system, PathId{0}, 1.0, options);
  INFO("Strehl " << psf.strehl << ", sin_max " << psf.sin_max);
  CHECK(std::abs(psf.strehl - 1.0) < 1e-5);
  CHECK(std::abs(psf.sin_max - na) < 1e-6);  // the rim rays pass the stop edge
  const std::size_t n = psf.field.n;
  const std::size_t c = n / 2;
  const std::vector<double> x = rtt::field::centered_grid(n, psf.field.step);
  std::vector<double> r;
  std::vector<double> along;
  std::vector<double> across;
  for (std::size_t j = 0; c + j < n && x[c + j] <= 1e-3; ++j) {
    r.push_back(x[c + j]);
    along.push_back(psf.field.values[c * n + c + j].squaredNorm());
    across.push_back(psf.field.values[(c + j) * n + c].squaredNorm());
  }
  REQUIRE(r.size() > 10);
  const double fw_x = fwhm(r, along);
  const double fw_y = fwhm(r, across);
  double ez = 0.0;
  double total = 0.0;
  for (const CVec3& v : psf.field.values) {
    ez += std::norm(v(2));
    total += v.squaredNorm();
  }
  INFO("FWHM along " << fw_x << " mm, across " << fw_y << " mm, E_z share " << ez / total);
  CHECK(fw_x > 1.3 * fw_y);
  CHECK(ez / total > 0.25);
  CHECK(ez / total < 0.40);
  CHECK(psf.warnings.empty());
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
  const std::set<std::string> covered = {
      "field.asymptotic_small_fresnel",  // test_pft.cpp
      "field.axis_zone",                 // test_plan.cpp
      "field.caustic",                   // test_chain.cpp
      "field.debye_small_fresnel",
      "field.edge_wave",  // test_chain.cpp
      "field.maslov_mirrors",
      "field.mesh_undetermined",    // test_chain.cpp
      "field.no_chain",             // test_plan.cpp
      "field.sft_sampling",         // test_sft.cpp
      "field.wave_before_surface",  // test_system.cpp
  };
  for (const rtt::diagnostics::CodeInfo& info : rtt::diagnostics::kCodes) {
    if (info.producer != "field") continue;
    INFO("no case for " << info.code);
    REQUIRE(covered.contains(std::string(info.code)));
  }
}
