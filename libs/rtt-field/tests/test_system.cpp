// Hybrid field tracing through a system (#473, part A; ADR 0059; rays.hpp `trace_field_from`,
// system.hpp `trace_system_field`).
//
// References:
// - Chaining (paper eq. system_chain): the field traced along a front path to an intermediate
//   plane and from there as new rays along a back path equals the field of one path through the
//   whole system: landing points and gradients to rounding, phase to 1e-8 rad (phases ~1e6
//   rad), amplitude to the mesh accuracy (two mesh Jacobians against one; O(h^2) inside).
// - Fieldtracing tests/test_rtt_adapter.py, test_adapter_matches_the_lpia_chain: the singlet
//   from rays against two `chain::lpia_surface` steps (landing points < 1e-12 mm, phase < 1e-8
//   rad, amplitude 1.4e-4 relative as in #473, Fieldtracing 2e-4, and O(h^2) inside).
// - System with an intermediate stop whose edge wave is not negligible: the field of the plan at
//   the target plane against the Rayleigh-Sommerfeld integral of the first kind over the stop
//   disc with an exact edge (polar Gauss quadrature as in test_plan.cpp; for the same boundary
//   values identical to the angular spectrum, Stamnes, PHYS 261 Part 2, Eqs. (0.1.18), (0.1.19);
//   decision on #473: a grid reference of the angular spectrum converges only to first order at
//   the hard edge, 0.7 % at half the step).

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "rtt/compile/compiled_system.hpp"
#include "rtt/field/chain.hpp"
#include "rtt/field/field.hpp"
#include "rtt/field/lpia.hpp"
#include "rtt/field/propagation.hpp"
#include "rtt/field/rays.hpp"
#include "rtt/field/system.hpp"
#include "rtt/io/json_io.hpp"
#include "rtt/material/material.hpp"
#include "rtt/math/quadrature.hpp"
#include "rtt/trace/ray_batch.hpp"
#include "rtt/trace/sources.hpp"

namespace chain = rtt::field::chain;
using rtt::compile::CompiledSystem;
using rtt::compile::PathId;
using rtt::field::CVec3;
using rtt::field::GriddedField;
using rtt::field::GridlessField;
using rtt::field::Mat2;
using rtt::field::RayField;
using rtt::field::SampleStatus;
using rtt::field::SystemField;
using rtt::field::Vec2;
using C = std::complex<double>;

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kZStop = 30.0;   // intermediate plane between the lenses (air), mm
constexpr double kZOut = 70.0;    // target plane behind the second lens, mm
constexpr double kZClose = 40.0;  // target plane 10 mm behind the stop, before the second lens
constexpr double kZFar = 110.0;   // target plane behind the focus of both lenses

/// Two plano-convex lenses (f ~ 100 mm, n = 1.5168) with an air gap and a stop plane between
/// them; EPD 5 mm, one wavelength (0.5876 um unless given). Paths: main (auto, through everything),
/// front (first lens and the stop plane; make_rays aims at the stop), back (second lens and image),
/// free (only the detector plane MID behind the stop), plain (the stop alone: the beam is
/// collimated there) and plain_main (stop, second lens, image). STO is a stop surface of
/// `stop_radius` mm at z = 30 mm; the image plane lies behind the focus of both lenses (z ~ 88 mm).
std::string two_lenses(double stop_radius, double wavelength_um = 0.5876) {
  return R"({
  "schema_version": "0.15.0",
  "name": "two singlets with an intermediate stop",
  "units": {"length": "mm", "wavelength": "um"},
  "wavelengths": [{"um": )" +
         std::to_string(wavelength_um) + R"(, "reference": true}],
  "aperture": {"type": "epd", "value": 5.0},
  "fields": {"points": [{}]},
  "root": {"type": "assembly", "name": "system", "children": [
    {"type": "lens", "name": "L1", "pose": {"position": [0.0, 0.0, 5.0]},
     "material": "CONST:1.5168", "surfaces": [
       {"id": "L1.S1", "shape": {"base": {"type": "conic", "radius": 51.68}},
        "aperture": {"type": "circular", "radius": 12.7}},
       {"id": "L1.S2", "pose": {"position": [0.0, 0.0, 4.0]},
        "aperture": {"type": "circular", "radius": 12.7}}]},
    {"type": "stop", "name": "stop", "pose": {"position": [0.0, 0.0, 30.0]},
     "surfaces": [{"id": "STO", "aperture": {"type": "circular", "radius": )" +
         std::to_string(stop_radius) + R"(}}]},
    {"type": "detector", "name": "mid", "pose": {"position": [0.0, 0.0, 40.0]},
     "surfaces": [{"id": "MID"}]},
    {"type": "lens", "name": "L2", "pose": {"position": [0.0, 0.0, 50.0]},
     "material": "CONST:1.5168", "surfaces": [
       {"id": "L2.S1", "shape": {"base": {"type": "conic", "radius": 51.68}},
        "aperture": {"type": "circular", "radius": 12.7}},
       {"id": "L2.S2", "pose": {"position": [0.0, 0.0, 4.0]},
        "aperture": {"type": "circular", "radius": 12.7}}]},
    {"type": "detector", "name": "image", "pose": {"position": [0.0, 0.0, 120.0]},
     "surfaces": [{"id": "IMG"}]}]},
  "paths": [
    {"name": "main", "events": "auto"},
    {"name": "front", "events": [{"surface": "L1.S1"}, {"surface": "L1.S2"}, {"surface": "STO"}]},
    {"name": "back", "events": [{"surface": "L2.S1"}, {"surface": "L2.S2"}, {"surface": "IMG"}]},
    {"name": "free", "events": [{"surface": "MID"}]},
    {"name": "plain", "events": [{"surface": "STO"}]},
    {"name": "plain_main", "events": [{"surface": "STO"}, {"surface": "L2.S1"}, {"surface": "L2.S2"},
                                      {"surface": "IMG"}]}]
})";
}

CompiledSystem compile_text(const std::string& text) {
  const rtt::material::MaterialLibrary lib;
  return rtt::compile::compile(rtt::io::parse_system(text), lib);
}

PathId path_of(const CompiledSystem& system, const char* name) {
  const auto path = system.find_path(name);
  REQUIRE(path.has_value());
  return path.value_or(PathId{});
}

/// Largest |a - b| of the amplitudes over the samples, relative to max |b|; all, and within
/// `inner` times the largest radius of the landing points.
std::array<double, 2> amplitude_error(const GridlessField& a,
                                      const GridlessField& b,
                                      double inner) {
  double scale = 0.0;
  double r_max = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    scale = std::max(scale, b.amplitude[i].norm());
    r_max = std::max(r_max, b.points[i].norm());
  }
  std::array<double, 2> e{};
  for (std::size_t i = 0; i < b.size(); ++i) {
    const double d = (a.amplitude[i] - b.amplitude[i]).norm() / scale;
    e[0] = std::max(e[0], d);
    if (b.points[i].norm() < inner * r_max) e[1] = std::max(e[1], d);
  }
  return e;
}

}  // namespace

TEST_CASE("trace_field_from: front path + back path equals the whole path", "[field][system]") {
  const CompiledSystem system = compile_text(two_lenses(6.5));
  const PathId main = path_of(system, "main");
  const PathId front = path_of(system, "front");
  const PathId back = path_of(system, "back");
  std::array<std::array<double, 2>, 2> errors{};
  for (std::size_t run = 0; run < 2; ++run) {
    const rtt::trace::GridPupil pupil{run == 0 ? 21 : 41};
    const RayField whole = rtt::field::trace_field(system, main, pupil, kZOut);
    const RayField at_stop = rtt::field::trace_field(system, front, pupil, kZStop);
    const RayField behind =
        rtt::field::trace_field_from(at_stop.field, kZStop, system, back, kZOut);
    const GridlessField& a = behind.field;
    const GridlessField& b = whole.field;
    REQUIRE(a.size() == b.size());
    CHECK(a.refractive_index == b.refractive_index);
    CHECK(a.wavelength_um == b.wavelength_um);
    for (std::size_t i = 0; i < b.size(); ++i) {
      INFO("sample " << i);
      REQUIRE(b.status[i] == SampleStatus::Ok);
      REQUIRE(a.status[i] == SampleStatus::Ok);
      CHECK((a.points[i] - b.points[i]).norm() < 1e-12);
      CHECK(std::abs(a.phase[i] - b.phase[i]) < 1e-8);  // phases ~ 1e6 rad
      CHECK((a.gradient[i] - b.gradient[i]).norm() < 1e-12 * b.gradient[i].norm() + 1e-9);
    }
    CHECK(rtt::field::transversality_error(a) < 1e-12);
    errors.at(run) = amplitude_error(a, b, 0.8);
    // content guard: the field converges behind the second lens (curved phase, Hessian < 0)
    CHECK(b.hessian[b.size() / 2](0, 0) < 0.0);
  }
  CHECK(errors[1][0] < 5e-5);                // two mesh Jacobians against one (measured 1.7e-5)
  CHECK(errors[0][1] / errors[1][1] > 2.5);  // O(h^2) inside
}

TEST_CASE("trace_field_from: input checks and statuses", "[field][system]") {
  const CompiledSystem system = compile_text(two_lenses(6.5));
  const PathId front = path_of(system, "front");
  const PathId back = path_of(system, "back");
  const RayField at_stop =
      rtt::field::trace_field(system, front, rtt::trace::GridPupil{11}, kZStop);
  GridlessField f = at_stop.field;
  CHECK_THROWS_AS(rtt::field::trace_field_from(f, kZStop, system, PathId{99}, kZOut),
                  std::out_of_range);
  CHECK_THROWS_AS(rtt::field::trace_field_from(f, std::nan(""), system, back, kZOut),
                  std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::trace_field_from(f, kZStop, system, back, std::nan("")),
                  std::invalid_argument);
  GridlessField other_wavelength = f;
  other_wavelength.wavelength_um = 0.6;
  CHECK_THROWS_AS(rtt::field::trace_field_from(other_wavelength, kZStop, system, back, kZOut),
                  std::invalid_argument);
  GridlessField in_glass = f;
  in_glass.refractive_index = 1.5168;
  CHECK_THROWS_AS(rtt::field::trace_field_from(in_glass, kZStop, system, back, kZOut),
                  std::invalid_argument);
  // a blocked sample keeps its status; a gradient beyond k gives Evanescent
  std::size_t blocked = 0;
  std::size_t steep = 1;
  while (f.status[blocked] != SampleStatus::Ok) ++blocked;
  steep = blocked + 1;
  while (f.status[steep] != SampleStatus::Ok) ++steep;
  std::size_t caustic = steep + 1;
  while (f.status[caustic] != SampleStatus::Ok) ++caustic;
  f.status[blocked] = SampleStatus::OutsideStop;
  const double k = 2.0 * kPi * f.refractive_index / (f.wavelength_um * 1e-3);
  f.gradient[steep] = Vec2(1.1 * k, 0.0);
  f.status[caustic] = SampleStatus::Caustic;  // traced, and stays Caustic
  f.hessian[caustic] = Mat2::Constant(kNaN);  // the Hessian is not needed to start a ray
  const RayField out = rtt::field::trace_field_from(f, kZStop, system, back, kZOut);
  CHECK(out.field.status[blocked] == SampleStatus::OutsideStop);
  CHECK(out.field.status[steep] == SampleStatus::Evanescent);
  CHECK(out.field.status[caustic] == SampleStatus::Caustic);
  CHECK(std::isfinite(out.field.phase[caustic]));
  CHECK(std::isnan(out.field.phase[blocked]));
  CHECK(std::isnan(out.field.phase[steep]));
}

TEST_CASE("trace_system_field: a stop far from the beam lets the rays continue",
          "[field][system]") {
  // stop radius 6.5 mm, beam radius ~2 mm at z = 30: edge ratio ~ 0.008 < 0.02 (w from the
  // curvature of the converging beam, smaller than sqrt(L / k) with L = 20 mm)
  const CompiledSystem system = compile_text(two_lenses(6.5));
  const rtt::trace::GridPupil pupil{21};
  const SystemField r =
      rtt::field::trace_system_field(system, path_of(system, "front"), pupil, kZStop,
                                     chain::circular_aperture(6.5), path_of(system, "back"), kZOut);
  REQUIRE(r.rays);
  REQUIRE(r.back.has_value());
  CHECK_FALSE(r.plan.has_value());
  CHECK(r.edge_ratio <= 0.02);
  CHECK(r.edge_ratio > 0.0);
  REQUIRE(r.log.size() == 1);
  CHECK(r.log[0].op == "aperture");
  CHECK(r.log[0].metrics.at("next_surface_distance_mm") == 20.0);
  CHECK(r.log[0].metrics.at("edge_wave_ratio_max") == r.edge_ratio);
  const RayField whole = rtt::field::trace_field(system, path_of(system, "main"), pupil, kZOut);
  const auto& g = std::get<GridlessField>(r.field);
  REQUIRE(g.size() == whole.field.size());
  for (std::size_t i = 0; i < g.size(); ++i) {
    INFO("sample " << i);
    CHECK((g.points[i] - whole.field.points[i]).norm() < 1e-12);
    CHECK(std::abs(g.phase[i] - whole.field.phase[i]) < 1e-8);
  }
  CHECK(amplitude_error(g, whole.field, 0.8)[0] < 1e-4);  // as the chaining test at 21 x 21
  CHECK(r.warnings.empty());
}

TEST_CASE("trace_system_field: a collimated beam at the stop continues as rays",
          "[field][system]") {
  // decision on #473 after the review: at the stop the beam is collimated (H = 0, w = inf from the
  // curvature); the Fresnel width sqrt(L / k) at the second lens (L = 20 mm) decides.
  const CompiledSystem system = compile_text(two_lenses(6.5));
  const rtt::trace::GridPupil pupil{21};
  const SystemField r =
      rtt::field::trace_system_field(system, path_of(system, "plain"), pupil, kZStop,
                                     chain::circular_aperture(6.5), path_of(system, "back"), kZOut);
  REQUIRE(r.rays);
  const GridlessField& at_stop = r.front.field;
  const double k = 2.0 * kPi * at_stop.refractive_index / (at_stop.wavelength_um * 1e-3);
  CHECK(at_stop.hessian[at_stop.size() / 2].norm() < 1e-6);  // collimated
  CHECK(r.edge_ratio > 0.0);
  CHECK(r.edge_ratio <= std::sqrt(20.0 / k) / (std::sqrt(2.0 * kPi) * (6.5 - 2.5)) * 1.000001);
  const RayField whole =
      rtt::field::trace_field(system, path_of(system, "plain_main"), pupil, kZOut);
  const auto& g = std::get<GridlessField>(r.field);
  REQUIRE(g.size() == whole.field.size());
  for (std::size_t i = 0; i < g.size(); ++i) {
    INFO("sample " << i);
    REQUIRE(whole.field.status[i] == SampleStatus::Ok);
    CHECK((g.points[i] - whole.field.points[i]).norm() < 1e-12);
    CHECK(std::abs(g.phase[i] - whole.field.phase[i]) < 1e-8);
  }
  CHECK(amplitude_error(g, whole.field, 0.8)[0] < 1e-4);
}

TEST_CASE("trace_system_field: samples outside the stop are not traced", "[field][system]") {
  // a custom stop x < 1 mm whose edge distance is declared large: the rays continue, the samples
  // with x >= 1 mm get OutsideStop and NaN, the others match the whole path
  const CompiledSystem system = compile_text(two_lenses(6.5));
  chain::Aperture half;
  half.inside = [](double x, double) { return x < 1.0; };
  half.edge_distance = [](double, double) { return 10.0; };
  const rtt::trace::GridPupil pupil{21};
  const SystemField r = rtt::field::trace_system_field(
      system, path_of(system, "front"), pupil, kZStop, half, path_of(system, "back"), kZOut);
  REQUIRE(r.rays);
  const RayField whole = rtt::field::trace_field(system, path_of(system, "main"), pupil, kZOut);
  const auto& g = std::get<GridlessField>(r.field);
  std::size_t outside = 0;
  for (std::size_t i = 0; i < g.size(); ++i) {
    INFO("sample " << i);
    if (r.front.field.points[i].x() >= 1.0) {
      ++outside;
      CHECK(g.status[i] == SampleStatus::OutsideStop);
      CHECK(std::isnan(g.phase[i]));
      continue;
    }
    CHECK((g.points[i] - whole.field.points[i]).norm() < 1e-12);
    CHECK(std::abs(g.phase[i] - whole.field.phase[i]) < 1e-8);
  }
  CHECK(outside > 20);  // content guard
  CHECK(r.log.at(0).metrics.at("transmitted_samples") ==
        static_cast<double>(r.back ? r.back->meshed.size() : 0U));
}

TEST_CASE("trace_field_from: a focus in the back section (Maslov phase)", "[field][system]") {
  // the target plane z = 110 lies behind the focus of both lenses (z ~ 88): mu = 2 in the back
  // section only; the chained field still equals the whole path
  const CompiledSystem system = compile_text(two_lenses(6.5));
  const rtt::trace::GridPupil pupil{21};
  const RayField whole = rtt::field::trace_field(system, path_of(system, "main"), pupil, kZFar);
  const RayField at_stop = rtt::field::trace_field(system, path_of(system, "front"), pupil, kZStop);
  const RayField behind =
      rtt::field::trace_field_from(at_stop.field, kZStop, system, path_of(system, "back"), kZFar);
  for (const int mu : at_stop.jacobian.maslov) REQUIRE(mu == 0);
  for (const int mu : behind.jacobian.maslov) REQUIRE(mu == 2);  // content guard
  const GridlessField& a = behind.field;
  const GridlessField& b = whole.field;
  for (std::size_t i = 0; i < b.size(); ++i) {
    INFO("sample " << i);
    REQUIRE(a.status[i] == SampleStatus::Ok);
    CHECK((a.points[i] - b.points[i]).norm() < 1e-12);
    CHECK(std::abs(a.phase[i] - b.phase[i]) < 1e-8);
  }
  CHECK(amplitude_error(a, b, 0.8)[0] < 2e-4);  // measured 1.2e-4: the mesh behind the focus
  // the sign of the amplitude: -1 = exp(-i pi mu / 2) against the field before the focus
  const RayField before = rtt::field::trace_field(system, path_of(system, "main"), pupil, kZOut);
  const std::size_t c = b.size() / 2;
  CHECK(std::real(b.amplitude[c](0) / before.field.amplitude[c](0)) < 0.0);
}

TEST_CASE("trace_system_field: a stop in the beam before a lens is an input error",
          "[field][system]") {
  // stop radius 1.5 mm cuts the ~2 mm beam: the edge wave is not negligible, and the second lens
  // follows (decision on #473: field.wave_before_surface)
  const CompiledSystem system = compile_text(two_lenses(6.5));
  try {
    static_cast<void>(rtt::field::trace_system_field(
        system, path_of(system, "front"), rtt::trace::GridPupil{21}, kZStop,
        chain::circular_aperture(1.5), path_of(system, "back"), kZOut));
    FAIL("no exception");
  } catch (const std::invalid_argument& e) {
    CHECK(std::string(e.what()).starts_with("field.wave_before_surface: "));
  }
  CHECK_THROWS_AS(rtt::field::trace_system_field(
                      system, path_of(system, "front"), rtt::trace::GridPupil{21}, kZStop,
                      chain::circular_aperture(1.5), path_of(system, "back"), kZStop),
                  std::invalid_argument);  // z_target <= z_stop
  chain::Aperture no_edge = chain::circular_aperture(6.5);
  no_edge.edge_distance = nullptr;
  CHECK_THROWS_AS(
      rtt::field::trace_system_field(system, path_of(system, "front"), rtt::trace::GridPupil{21},
                                     kZStop, no_edge, path_of(system, "back"), kZOut),
      std::invalid_argument);
  chain::Aperture no_inside = chain::circular_aperture(6.5);
  no_inside.inside = nullptr;
  CHECK_THROWS_AS(
      rtt::field::trace_system_field(system, path_of(system, "front"), rtt::trace::GridPupil{21},
                                     kZStop, no_inside, path_of(system, "back"), kZOut),
      std::invalid_argument);
}

namespace {

/// Rayleigh-Sommerfeld integral of the first kind of the field `f` (plane z = 0) over the disc
/// |rho| <= a to `targets` on the plane at `distance` (exact edge): Gauss-Legendre panels in r
/// (one 20-node panel per 40 rad of the largest radial phase change, as test_plan.cpp), the
/// trapezoidal rule in phi (periodic); the field at the nodes by the hybrid rule (`residual_at`,
/// `phase_at`).
std::vector<CVec3> rayleigh_sommerfeld_disc(const GridlessField& f,
                                            double a,
                                            double sin_max,
                                            double distance,
                                            const std::vector<Vec2>& targets) {
  const double k = 2.0 * kPi * f.refractive_index / (f.wavelength_um * 1e-3);
  double r_t = 0.0;
  for (const Vec2& t : targets) r_t = std::max(r_t, t.norm());
  const auto n_phi = static_cast<std::size_t>(1.3 * k * a * r_t / distance + 64.0);
  const auto panels =
      static_cast<std::size_t>(k * a * (sin_max + (r_t + a) / distance) / 40.0 + 4.0);
  const rtt::math::GaussLegendre gl = rtt::math::gauss_legendre(20);
  std::vector<Vec2> nodes;
  std::vector<double> weights;
  for (std::size_t p = 0; p < panels; ++p) {
    const double r0 = a * static_cast<double>(p) / static_cast<double>(panels);
    const double r1 = a * static_cast<double>(p + 1) / static_cast<double>(panels);
    for (std::size_t g = 0; g < 20; ++g) {
      const double r = 0.5 * (r0 + r1) + 0.5 * (r1 - r0) * gl.x[g];
      const double w = 0.5 * (r1 - r0) * gl.w[g] * r * 2.0 * kPi / static_cast<double>(n_phi);
      for (std::size_t j = 0; j < n_phi; ++j) {
        const double phi = 2.0 * kPi * static_cast<double>(j) / static_cast<double>(n_phi);
        nodes.emplace_back(r * std::cos(phi), r * std::sin(phi));
        weights.push_back(w);
      }
    }
  }
  const std::vector<CVec3> u = rtt::field::residual_at(f, nodes);
  const std::vector<double> psi = rtt::field::phase_at(f, nodes);
  std::vector<CVec3> source(nodes.size());
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    source[i] = weights[i] * std::polar(1.0, psi[i]) * u[i];
  }
  std::vector<CVec3> out;
  for (const Vec2& t : targets) {
    CVec3 sum = CVec3::Zero();
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      sum += rtt::field::rayleigh_sommerfeld_kernel(t.x() - nodes[i].x(), t.y() - nodes[i].y(),
                                                    distance, k) *
             source[i];
    }
    out.push_back(sum);
  }
  return out;
}

}  // namespace

TEST_CASE(
    "trace_system_field: a stop in the beam with free space behind against "
    "Rayleigh-Sommerfeld",
    "[field][system]") {
  // stop radius 1.5 mm cuts the ~2 mm beam; behind it only the detector plane: the plan's
  // operators carry the field 10 mm to z = 40. lambda = 2 um (decision on #473).
  const CompiledSystem system = compile_text(two_lenses(6.5, 2.0));
  const double radius = 1.5;
  const SystemField r = rtt::field::trace_system_field(
      system, path_of(system, "front"), rtt::trace::GridPupil{61}, kZStop,
      chain::circular_aperture(radius), path_of(system, "free"), kZClose);
  CHECK_FALSE(r.rays);
  REQUIRE(r.plan.has_value());
  const rtt::field::Plan& plan = r.plan.value_or(rtt::field::Plan{});
  CHECK(plan.situation.edge_ratio > 0.02);  // content guard: the edge wave matters
  for (const auto& w : plan.warnings) CHECK(w.code == "field.axis_zone");
  const double zone =
      plan.parameters.count("axis_zone_mm") != 0U ? plan.parameters.at("axis_zone_mm") : 0.0;
  for (const chain::LogEntry& e : r.log) {
    INFO(e.op);
    CHECK(e.warnings.empty());
  }
  const auto& out = std::get<GriddedField>(r.field);
  // probes on the output grid within 1.2 mm of the axis
  const std::vector<Vec2> pts = rtt::field::sample_points(out);
  const std::vector<double> phi = rtt::field::carrier(out);
  std::vector<Vec2> probes;
  std::vector<CVec3> values;
  for (std::size_t i = 0; i < pts.size() && probes.size() < 24; i += 37) {
    if (pts[i].norm() > 1.2 || pts[i].norm() < zone) continue;  // the budget fails in the zone
    probes.push_back(pts[i]);
    values.push_back(out.values[i] * std::polar(1.0, phi[i]));
  }
  REQUIRE(probes.size() >= 10);
  const std::vector<CVec3> ref =
      rayleigh_sommerfeld_disc(r.front.field, radius, 0.03, kZClose - kZStop, probes);
  double ref_max = 0.0;
  for (const CVec3& v : ref) ref_max = std::max(ref_max, v.norm());
  double worst = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    worst = std::max(worst, (values[i] - ref[i]).norm() / ref_max);
  }
  INFO("method " << rtt::field::method_name(plan.method) << ", error " << worst << ", budget "
                 << plan.predicted_error());
  CHECK(worst < plan.predicted_error());
  CHECK(worst > 1e-5);  // content guard: not the same computation
}

TEST_CASE("singlet_const from rays against the LPIA chain", "[field][system][reference]") {
  // Fieldtracing test_adapter_matches_the_lpia_chain: the singlet m1/singlet_const traced as rays
  // (trace_field, field on z = 60 mm) and recomputed with two chain::lpia_surface steps from the
  // start rays (z = -1): through the sphere (R = 51.68 mm, vertex z = 5) into a plane in the glass
  // 1 mm before the back surface, then through the plane back surface (z = 9) to z = 60.
  constexpr double kRadius = 51.68;
  constexpr double kZVertex = 5.0;
  constexpr double kZBack = 9.0;
  constexpr double kZPlane = 60.0;
  const rtt::material::MaterialLibrary lib;
  const CompiledSystem system = rtt::compile::compile(
      rtt::io::load_system(std::string(RTT_REFERENCE_DIR) + "/m1/singlet_const.rtt.json"), lib);
  const PathId main = path_of(system, "main");
  const std::uint16_t wl = system.reference_wavelength();
  const double n_air =
      system.media()[system.path(main).events.front().medium_before].index[wl].real();
  const double n_glass = 1.5168;
  std::array<std::array<double, 2>, 2> errors{};
  for (std::size_t run = 0; run < 2; ++run) {
    const rtt::trace::GridPupil pupil{run == 0 ? 21 : 41};
    const RayField rays = rtt::field::trace_field(system, main, pupil, kZPlane);
    const std::array<std::uint16_t, 1> fields{0};
    const rtt::trace::RayBatch start = rtt::trace::make_rays(system, main, fields, wl, pupil);
    const double z0 = start.pos_z()[0];
    GridlessField f;
    f.wavelength_um = system.wavelengths_um()[wl];
    f.refractive_index = n_air;
    for (std::size_t i = 0; i < start.size(); ++i) {
      f.points.emplace_back(start.pos_x()[i], start.pos_y()[i]);
      f.phase.push_back(0.0);
      f.gradient.push_back(Vec2::Zero());
      f.hessian.push_back(Mat2::Zero());
      f.amplitude.push_back(CVec3(1.0, 0.0, 0.0));
      f.status.push_back(SampleStatus::Ok);
    }
    const double centre = kZVertex + kRadius - z0;  // local coordinates: start plane at z = 0
    const rtt::field::Sag sphere = [centre](double x, double y) {
      return centre - std::sqrt(kRadius * kRadius - x * x - y * y);
    };
    const rtt::field::SagGradient sphere_gradient = [](double x, double y) {
      const double root = std::sqrt(kRadius * kRadius - x * x - y * y);
      return Vec2(x / root, y / root);
    };
    const rtt::field::Sag flat = [](double, double) { return 1.0; };
    const rtt::field::SagGradient flat_gradient = [](double, double) { return Vec2::Zero(); };
    const double z_mid = kZBack - 1.0 - z0;
    const chain::Step inside =
        chain::lpia_surface(chain::Field{f}, n_glass, sphere, sphere_gradient, z_mid);
    const chain::Step out =
        chain::lpia_surface(inside.field, n_air, flat, flat_gradient, kZPlane - (kZBack - 1.0));
    const auto& ref = std::get<GridlessField>(out.field);
    const GridlessField& a = rays.field;
    REQUIRE(a.size() == ref.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      INFO("sample " << i);
      REQUIRE(a.status[i] == SampleStatus::Ok);
      CHECK((a.points[i] - ref.points[i]).norm() < 1e-12);
      CHECK(std::abs(a.phase[i] - ref.phase[i]) < 1e-8);  // phases ~ 1e6 rad
      CHECK((a.gradient[i] - ref.gradient[i]).norm() < 1e-12 * ref.gradient[i].norm() + 1e-9);
    }
    CHECK(rtt::field::transversality_error(a) < 1e-12);
    errors.at(run) = amplitude_error(a, ref, 0.8);
  }
  CHECK(errors[1][0] < 1.4e-4);  // #473 (Fieldtracing: 2e-4); both are mesh estimates of J
  CHECK(errors[0][1] / errors[1][1] > 2.5);  // O(h^2) inside
}
