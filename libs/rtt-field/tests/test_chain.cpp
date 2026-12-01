// Operators with a protocol (#471 part A; ADR 0059; chain.hpp).
//
// After Fieldtracing tests/test_chain.py: every operator gives the result of its building block
// (regression), exact operators are invertible to rounding, and two independent cross-checks of
// the bookkeeping: PFT -> angular spectrum -> inverse PFT equals the geometric propagation (an
// algebraic identity, the Legendre transform), and SFT -> angular spectrum -> inverse SFT equals
// the angular spectrum of the physical field on a fine grid. The LPIA step on the cloud equals the
// grid version and, for a sphere about its focus, the closed form |E_2| = |t| |E_1| r_1 / r_2
// (test_lpia.cpp). The Rayleigh-Sommerfeld operator agrees with the angular spectrum (Stamnes,
// PHYS 261 Part 2, Eq. (0.1.15)-(0.1.19): the kernel is the exact propagator of the angular
// spectrum).

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "rtt/field/chain.hpp"
#include "rtt/field/field.hpp"
#include "rtt/field/fourier.hpp"
#include "rtt/field/geometric.hpp"
#include "rtt/field/propagation.hpp"
#include "rtt/field/selection.hpp"

namespace chain = rtt::field::chain;
using chain::Field;
using chain::Step;
using rtt::field::CVec3;
using rtt::field::Domain;
using rtt::field::GriddedField;
using rtt::field::GridlessField;
using rtt::field::Mat2;
using rtt::field::SampleStatus;
using rtt::field::Vec2;
using C = std::complex<double>;

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kLambdaUm = 0.5;
const double kK = 2.0 * kPi / (kLambdaUm * 1e-3);

std::vector<Vec2> grid_points(double half, std::size_t n) {
  std::vector<Vec2> out;
  out.reserve(n * n);
  const double h = 2.0 * half / static_cast<double>(n - 1);
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t c = 0; c < n; ++c) {
      out.emplace_back(-half + h * static_cast<double>(c), -half + h * static_cast<double>(r));
    }
  }
  return out;
}

/// Gaussian envelope exp(-|rho|^2 / 4) times a unit vector perpendicular to the local wave vector
/// (k_hat x x_hat), in a medium with wave number k.
CVec3 transversal(const Vec2& p, const Vec2& gradient, double k = kK) {
  const double kz = std::sqrt(k * k - gradient.squaredNorm());
  const Eigen::Vector3d pol = Eigen::Vector3d(0.0, kz / k, -gradient.y() / k).normalized();
  return std::exp(-p.squaredNorm() / 4.0) * pol.cast<C>();
}

/// Converging sphere (f = 25 mm) on an n x n grid of half width 2 mm.
GridlessField sphere(std::size_t n = 21, double half = 2.0, double f = 25.0) {
  const std::vector<Vec2> pts = grid_points(half, n);
  std::vector<CVec3> amp;
  amp.reserve(pts.size());
  for (const Vec2& p : pts)
    amp.push_back(transversal(p, -kK * p / std::sqrt(f * f + p.squaredNorm())));
  return rtt::field::spherical_field(pts, amp, f, kLambdaUm);
}

/// Tilted astigmatic quadratic phase, line foci near 25 and 50 mm.
GridlessField tilted(std::size_t n = 11) {
  const Mat2 c{{-400.0, 60.0}, {60.0, -250.0}};
  const std::vector<Vec2> pts = grid_points(2.0, n);
  std::vector<CVec3> amp;
  amp.reserve(pts.size());
  for (const Vec2& p : pts) amp.push_back(transversal(p, c * p));
  return rtt::field::quadratic_field(pts, amp, c, kLambdaUm);
}

const GridlessField& as_cloud(const Field& f) {
  return std::get<GridlessField>(f);
}
const GriddedField& as_grid(const Field& f) {
  return std::get<GriddedField>(f);
}

GriddedField plain_grid(std::size_t n, double step, Domain domain = Domain::Space) {
  GriddedField g;
  g.n = n;
  g.step = step;
  g.values.assign(n * n, CVec3::Zero());
  g.wavelength_um = kLambdaUm;
  g.domain = domain;
  return g;
}

/// Options of geometric_propagation (assigned, not designated: GCC 13 reports missing
/// initializers for members without a default member initializer).
chain::GeometricStepOptions with_length(double length_u) {
  chain::GeometricStepOptions o;
  o.length_u = length_u;
  return o;
}

chain::GeometricStepOptions from_mesh() {
  chain::GeometricStepOptions o;
  o.jacobian = chain::JacobianSource::Mesh;
  return o;
}

/// Deterministic rough values in [-1, 1] (no RNG: the same on every platform).
double rough(std::size_t i, double a) {
  return std::sin(a * static_cast<double>(i) + 0.3);
}

bool has_code(const chain::LogEntry& e, const std::string& code) {
  return std::ranges::any_of(e.warnings,
                             [&](const rtt::model::Diagnostic& d) { return d.code == code; });
}

}  // namespace

TEST_CASE("chain::geometric_propagation equals propagate and logs the figures", "[field][chain]") {
  const GridlessField field = sphere();
  const Step s = chain::geometric_propagation(field, 10.0, with_length(2.0));
  const rtt::field::GeometricResult ref = rtt::field::propagate(field, 10.0);
  const GridlessField& out = as_cloud(s.field);
  CHECK(out.points == ref.field.points);
  CHECK(out.amplitude == ref.field.amplitude);
  CHECK(out.hessian == ref.field.hessian);
  CHECK(s.entry.op == "geometric_propagation");
  CHECK(s.entry.warnings.empty());
  // eigenvalues k f^2 / r^3 (radial) ... k / f (centre)
  double h_min = 1e300;
  double h_max = 0.0;
  for (const Mat2& h : field.hessian) {
    const double a = std::abs(h(0, 0) + h(1, 1)) / 2.0;
    const double r = std::hypot((h(0, 0) - h(1, 1)) / 2.0, h(0, 1));
    h_min = std::min(h_min, a - r);
    h_max = std::max(h_max, a + r);
  }
  CHECK(std::abs(s.entry.metrics.at("fresnel_number_min") - h_min * 4.0) <= 1e-12 * h_min * 4.0);
  CHECK(std::abs(s.entry.metrics.at("fresnel_width_min_mm") - 1.0 / std::sqrt(h_max)) <= 1e-12);
  CHECK(s.entry.metrics.at("distance_mm") == 10.0);
  // behind the focus: Maslov index 2
  CHECK(chain::geometric_propagation(field, 40.0).entry.metrics.at("maslov_max") == 2.0);
  // near the focus: a caustic warning
  const Step near = chain::geometric_propagation(field, 24.9);
  CHECK(has_code(near.entry, "field.caustic"));
  // a small Fresnel number
  CHECK(has_code(chain::geometric_propagation(field, 10.0, with_length(0.01)).entry,
                 "field.asymptotic_small_fresnel"));
}

TEST_CASE("chain::geometric_propagation from the mesh agrees to second order", "[field][chain]") {
  // a tilted astigmatic quadratic phase: the ray map is non-linear (exact k_z); for a sphere it
  // would be a linear scaling and the mesh trivially exact
  std::vector<double> amp_err;
  std::vector<double> hess_err;
  for (const std::size_t n : {std::size_t{21}, std::size_t{41}}) {
    const GridlessField field = tilted(n);
    const GridlessField exact = as_cloud(chain::geometric_propagation(field, 10.0).field);
    const Step mesh = chain::geometric_propagation(field, 10.0, from_mesh());
    const GridlessField& m = as_cloud(mesh.field);
    double scale = 0.0;
    double a = 0.0;
    double h_scale = 0.0;
    double h = 0.0;
    for (std::size_t i = 0; i < field.size(); ++i) {
      scale = std::max(scale, exact.amplitude[i].cwiseAbs().maxCoeff());
      a = std::max(a, (m.amplitude[i] - exact.amplitude[i]).cwiseAbs().maxCoeff());
      h_scale = std::max(h_scale, exact.hessian[i].cwiseAbs().maxCoeff());
      h = std::max(h, (m.hessian[i] - exact.hessian[i]).cwiseAbs().maxCoeff());
    }
    amp_err.push_back(a / scale);
    hess_err.push_back(h / h_scale);
    CHECK(mesh.entry.metrics.at("caustic_nodes") == 0.0);
    CHECK(mesh.entry.warnings.empty());
  }
  INFO("amplitude " << amp_err[0] << ", " << amp_err[1] << "; Hessian " << hess_err[0] << ", "
                    << hess_err[1]);
  CHECK(amp_err[0] < 1e-4);
  CHECK(hess_err[0] < 1e-4);
  CHECK(amp_err[0] / amp_err[1] > 3.0);
  CHECK(amp_err[0] / amp_err[1] < 5.5);
  CHECK(hess_err[0] / hess_err[1] > 3.0);
  CHECK(hess_err[0] / hess_err[1] < 5.5);
}

TEST_CASE("chain::geometric_propagation: an isolated ray has no mesh Jacobian", "[field][chain]") {
  // a cloud with one ray far outside: the edge limit leaves it without triangles
  GridlessField field = tilted(11);
  const GridlessField far = rtt::field::quadratic_field(std::vector<Vec2>{Vec2(5.0, 5.0)},
                                                        std::vector<CVec3>{field.amplitude[0]},
                                                        field.hessian[0], kLambdaUm);
  field.points.push_back(far.points[0]);
  field.phase.push_back(far.phase[0]);
  field.gradient.push_back(far.gradient[0]);
  field.hessian.push_back(far.hessian[0]);
  field.amplitude.push_back(far.amplitude[0]);
  field.status.push_back(SampleStatus::Ok);
  chain::GeometricStepOptions options = from_mesh();
  options.mesh.max_edge_mm = 1.0;
  const Step s = chain::geometric_propagation(field, 10.0, options);
  CHECK(has_code(s.entry, "field.mesh_undetermined"));
  const GridlessField& out = as_cloud(s.field);
  CHECK(out.status.back() == SampleStatus::MeshUndetermined);
  CHECK(out.status.front() == SampleStatus::Ok);
}

TEST_CASE("chain::geometric_propagation from the mesh ignores a missing Hessian",
          "[field][chain]") {
  // field_from_rays leaves the Hessian NaN where its fit fails, with the status Ok; the mesh
  // needs no Hessian, so the sample stays Ok with finite values
  GridlessField field = tilted(21);
  const std::size_t inner = 10 * 21 + 10;
  field.hessian[inner] = Mat2::Constant(std::nan(""));
  const Step s = chain::geometric_propagation(field, 10.0, from_mesh());
  const GridlessField& out = as_cloud(s.field);
  CHECK(out.status[inner] == SampleStatus::Ok);
  CHECK(out.amplitude[inner].allFinite());
  CHECK(out.hessian[inner].allFinite());
  CHECK(s.entry.warnings.empty());
  // with the Hessian source the sample has no J: Caustic as propagate decides, no mesh warning
  const Step h = chain::geometric_propagation(field, 10.0);
  CHECK(as_cloud(h.field).status[inner] == SampleStatus::Caustic);
  CHECK_FALSE(has_code(h.entry, "field.mesh_undetermined"));
}

TEST_CASE("chain::sft and inverse_sft: building block, round trip, figures and warnings",
          "[field][chain]") {
  // Fieldtracing test_chain.py, test_sft_matches_sft_2d_and_round_trip_is_exact
  constexpr std::size_t kN = 128;
  const double step = 0.01;
  const Mat2 c{{-300.0, 80.0}, {80.0, -200.0}};
  const std::vector<double> x = rtt::field::centered_grid(kN, step);
  GriddedField g = plain_grid(kN, step);
  g.curvature = c;
  for (std::size_t r = 0; r < kN; ++r) {
    for (std::size_t col = 0; col < kN; ++col) {
      const double v = std::exp(-(x[col] * x[col] + 2.0 * x[r] * x[r]) / 0.08);
      g.values[r * kN + col] = CVec3(C(v), C(0.0, 0.5 * v), C(0.0));
    }
  }
  const Step spec = chain::sft(g);
  const rtt::field::SftResult ref = rtt::field::sft(g);
  CHECK(as_grid(spec.field).values == ref.field.values);
  CHECK(as_grid(spec.field).lattice == ref.field.lattice);
  // the window 1.28 mm is below 2 pi / (|c| step) = 4.0 mm for the smaller eigenvalue: the
  // warning of the building block reaches the log (the round trip is exact all the same)
  REQUIRE(spec.entry.warnings.size() == ref.warnings.size());
  REQUIRE_FALSE(spec.entry.warnings.empty());
  CHECK(spec.entry.warnings[0].message.find("transfer chirp") != std::string::npos);
  // figures by hand: eigenvalues -250 -+ sqrt(50^2 + 80^2) of C
  const double c_small = 250.0 - std::sqrt(8900.0);
  const double c_large = 250.0 + std::sqrt(8900.0);
  const double w_c = std::sqrt(2.0 / c_large);
  const double window = static_cast<double>(kN) * step;
  CHECK(std::abs(spec.entry.metrics.at("fresnel_width_min_mm") - 1.0 / std::sqrt(c_large)) < 1e-14);
  CHECK(std::abs(spec.entry.metrics.at("samples_per_w_c") - w_c / step) < 1e-12);
  CHECK(spec.entry.metrics.at("window_mm") == window);
  const double gain = std::sqrt(2.0 * c_small * window * window / 4.0) / (kPi * w_c / step);
  CHECK(std::abs(spec.entry.metrics.at("sft_gain") - gain) < 1e-12 * gain);
  CHECK(spec.entry.metrics.at("samples_per_w_c") > 4.0);  // content guard: well sampled
  const Step back = chain::inverse_sft(spec.field);
  const GriddedField& b = as_grid(back.field);
  CHECK((b.lattice - Mat2::Identity()).cwiseAbs().maxCoeff() < 1e-12);
  CHECK((b.curvature - c).cwiseAbs().maxCoeff() < 1e-12);
  double err = 0.0;
  for (std::size_t i = 0; i < kN * kN; ++i) err = std::max(err, (b.values[i] - g.values[i]).norm());
  CHECK(err < 1e-10);
  CHECK(back.entry.metrics.contains("samples_per_w_c"));
  // sampling violations end up in the log: every fourth sample and 20 C
  GriddedField coarse = plain_grid(kN / 4, 0.05);
  coarse.curvature = 20.0 * c;
  for (std::size_t r = 0; r < kN / 4; ++r) {
    for (std::size_t col = 0; col < kN / 4; ++col)
      coarse.values[r * kN / 4 + col] = g.values[4 * r * kN + 4 * col];
  }
  const Step bad = chain::sft(coarse);
  REQUIRE_FALSE(bad.entry.warnings.empty());
  CHECK(bad.entry.warnings[0].code == "field.sft_sampling");
  CHECK(bad.entry.warnings[0].message.find("edge resolution") != std::string::npos);
}

TEST_CASE("selection: figures of merit by hand", "[field][chain]") {
  CHECK(rtt::field::fresnel_width(-400.0) == 0.05);
  CHECK(std::isinf(rtt::field::fresnel_width(0.0)));
  CHECK(rtt::field::local_fresnel_number(-400.0, 0.5) == 100.0);
  CHECK(std::abs(rtt::field::edge_wave_ratio(0.05, 2.0) - 0.05 / (2.0 * std::sqrt(2.0 * kPi))) <
        1e-17);
  // N_F = 100: F_a = 2 pi N_F; q = 10: sqrt(2 F_a) / (pi q) = sqrt(400 pi) / (10 pi)
  CHECK(std::abs(rtt::field::sft_gain(2.0 * kPi * 100.0, 10.0) -
                 std::sqrt(400.0 * kPi) / (10.0 * kPi)) < 1e-15);
  CHECK(rtt::field::debye_error(15.0) == 0.1);
  CHECK(std::isinf(rtt::field::debye_error(0.0)));
}

TEST_CASE("chain::pft and inverse_pft equal the building blocks and collect warnings",
          "[field][chain]") {
  const GridlessField field = sphere(11);
  const Step spec = chain::pft(field, {.length_u = 2.0});
  const rtt::field::PftResult ref = rtt::field::pft(field);
  const GridlessField& s = as_cloud(spec.field);
  CHECK(s.domain == Domain::Frequency);
  CHECK(s.points == ref.field.points);
  CHECK(s.amplitude == ref.field.amplitude);
  CHECK(s.phase == ref.field.phase);
  CHECK(spec.entry.warnings.empty());
  CHECK(spec.entry.metrics.contains("fresnel_width_min_mm"));
  const Step back = chain::inverse_pft(spec.field);
  const GridlessField& b = as_cloud(back.field);
  CHECK(b.points == rtt::field::inverse_pft(s).field.points);
  CHECK(back.entry.metrics.contains("fresnel_width_min_per_mm"));
  for (std::size_t i = 0; i < field.size(); ++i) {
    CHECK((b.amplitude[i] - field.amplitude[i]).norm() < 1e-12);
  }
  const Step weak = chain::pft(field, {.length_u = 0.01});  // F = |h| L_U^2 about 0.05
  REQUIRE(weak.entry.warnings.size() == 1);
  CHECK(weak.entry.warnings[0].code == "field.asymptotic_small_fresnel");
}

TEST_CASE("chain::fft equals ft and the round trip is exact", "[field][chain]") {
  constexpr std::size_t kN = 64;
  const double step = 0.02;
  GriddedField g = plain_grid(kN, step);
  for (std::size_t i = 0; i < kN * kN; ++i) {
    g.values[i] = CVec3(C(rough(i, 1.1), rough(i, 2.3)), C(rough(i, 3.7), rough(i, 0.7)),
                        C(rough(i, 5.3), rough(i, 4.1)));
  }
  const Step spec = chain::fft(g);
  const GriddedField& s = as_grid(spec.field);
  CHECK(s.domain == Domain::Frequency);
  CHECK(s.step == rtt::field::frequency_step(kN, step));
  std::vector<C> comp(kN * kN);
  for (std::size_t i = 0; i < kN * kN; ++i) comp[i] = g.values[i][1];
  const std::vector<C> ref = rtt::field::ft(comp, kN, kN, step);
  for (std::size_t i = 0; i < kN * kN; ++i) CHECK(s.values[i][1] == ref[i]);
  const Step back = chain::inverse_fft(spec.field);
  const GriddedField& b = as_grid(back.field);
  CHECK(std::abs(b.step - step) < 1e-15);
  CHECK(b.domain == Domain::Space);
  double err = 0.0;
  for (std::size_t i = 0; i < kN * kN; ++i) err = std::max(err, (b.values[i] - g.values[i]).norm());
  CHECK(err < 1e-12);
}

TEST_CASE("chain::aperture on a cloud and on a grid", "[field][chain]") {
  const GridlessField field = sphere(41);
  const Step s = chain::aperture(field, chain::circular_aperture(1.45, 0.27));
  const GridlessField& out = as_cloud(s.field);
  double expected = 0.0;
  for (std::size_t i = 0; i < field.size(); ++i) {
    const double r = field.points[i].norm();
    const bool inside = r <= 1.45 && r >= 0.27;
    CHECK(out.amplitude[i] == (inside ? field.amplitude[i] : CVec3::Zero()));
    CHECK(out.phase[i] == field.phase[i]);
    if (inside) {
      // edge-wave ratio (paper eq. edge_ratio) at the transmitted sample closest to an edge
      const Mat2& h = field.hessian[i];
      const double a = std::abs(h(0, 0) + h(1, 1)) / 2.0;
      const double rad = std::hypot((h(0, 0) - h(1, 1)) / 2.0, h(0, 1));
      const double d_e = std::min(1.45 - r, r - 0.27);
      expected = std::max(expected, 1.0 / std::sqrt(a - rad) / (std::sqrt(2.0 * kPi) * d_e));
    }
  }
  CHECK(std::abs(s.entry.metrics.at("edge_wave_ratio_max") - expected) <= 1e-12 * expected);
  CHECK(has_code(s.entry, "field.edge_wave"));  // samples within w / (sqrt(2 pi) 1 %) of an edge
  GriddedField g = plain_grid(64, 0.05);
  for (CVec3& v : g.values) v = CVec3(C(1.0), C(1.0), C(1.0));
  const Step stopped = chain::aperture(g, chain::circular_aperture(1.0));
  const std::vector<double> w = rtt::field::circular_aperture_weights(64, 0.05, 1.0);
  for (std::size_t i = 0; i < w.size(); ++i) CHECK(as_grid(stopped.field).values[i][1] == w[i]);
  const chain::Aperture rect = chain::rectangular_aperture(1.0, 0.5);
  CHECK(std::abs(rect.edge_distance(0.2, 0.1) - 0.4) < 1e-15);
  CHECK(std::abs(rect.edge_distance(2.0, 1.5) - std::sqrt(2.0)) < 1e-15);
  CHECK(rect.inside(0.9, -0.4));
  CHECK_FALSE(rect.inside(0.9, 0.6));
}

TEST_CASE("chain::lpia_surface on the cloud equals the grid version and the closed form",
          "[field][chain]") {
  // converging wave through a sphere about its focus (normal incidence, test_lpia.cpp)
  const double z_c = 30.0;
  const double radius = 20.0;
  const double z_out = 20.0;
  const double n2 = 1.5;
  const rtt::field::Sag sag = [&](double x, double y) {
    return z_c - std::sqrt(radius * radius - x * x - y * y);
  };
  const rtt::field::SagGradient grad = [&](double x, double y) {
    const double root = std::sqrt(radius * radius - x * x - y * y);
    return Vec2(x / root, y / root);
  };
  constexpr std::size_t kN = 41;
  const GridlessField field = sphere(kN, 3.0, z_c);
  const Step s = chain::lpia_surface(field, n2, sag, grad, z_out);
  const GridlessField& out = as_cloud(s.field);
  CHECK(out.refractive_index == n2);
  const rtt::field::SurfaceTrace trace = rtt::field::trace_surface(field, n2, sag, grad, z_out);
  const std::vector<CVec3> ref = rtt::field::interface_amplitude(
      trace, rtt::field::grid_jacobian(field.points, trace.points, kN, kN));
  const double t = 2.0 / (1.0 + n2);
  const GridlessField about =
      rtt::field::spherical_field(out.points, out.amplitude, z_c - z_out, kLambdaUm, n2);
  double amp = 0.0;
  double closed = 0.0;
  double grad_err = 0.0;
  double hess = 0.0;
  double hess_scale = 0.0;
  for (std::size_t i = 0; i < field.size(); ++i) {
    amp = std::max(amp, (out.amplitude[i] - ref[i]).norm());  // radial scaling: both exact
    CHECK(std::abs(out.phase[i] - trace.phase[i]) <= 1e-14 * std::abs(trace.phase[i]));
    const double r1 = std::sqrt(z_c * z_c + field.points[i].squaredNorm());
    const double r2 = std::sqrt((z_c - z_out) * (z_c - z_out) + out.points[i].squaredNorm());
    closed = std::max(closed,
                      std::abs(out.amplitude[i].norm() - t * field.amplitude[i].norm() * r1 / r2));
    grad_err = std::max(grad_err, (out.gradient[i] - about.gradient[i]).norm() /
                                      std::max(about.gradient[i].norm(), 1.0));
    hess = std::max(hess, (out.hessian[i] - about.hessian[i]).cwiseAbs().maxCoeff());
    hess_scale = std::max(hess_scale, about.hessian[i].cwiseAbs().maxCoeff());
  }
  CHECK(amp < 1e-12);
  CHECK(closed < 1e-12);
  CHECK(grad_err < 1e-12);
  CHECK(hess / hess_scale < 1e-4);  // fitted d k_perp / d rho_1: O(h^2)
  CHECK(rtt::field::transversality_error(out) < 1e-12);
  CHECK(std::abs(s.entry.metrics.at("wavefront_radius_min_mm") - (z_c - z_out)) <
        1e-3 * (z_c - z_out));
  CHECK(s.entry.metrics.at("cos_incidence_min") > 0.999999);
}

TEST_CASE("chain::angular_spectrum is invertible on a cloud and on a grid", "[field][chain]") {
  const Step spec = chain::pft(sphere(11));
  const Step there = chain::angular_spectrum(spec.field, 7.0);
  const Step back = chain::angular_spectrum(there.field, -7.0);
  const GridlessField& s = as_cloud(spec.field);
  const GridlessField& b = as_cloud(back.field);
  for (std::size_t i = 0; i < s.size(); ++i) {
    CHECK(std::abs(b.phase[i] - s.phase[i]) < 1e-9);
    CHECK((b.hessian[i] - s.hessian[i]).cwiseAbs().maxCoeff() <=
          1e-12 * s.hessian[i].cwiseAbs().maxCoeff());
    CHECK(b.amplitude[i] == s.amplitude[i]);
  }
  for (const Mat2& curvature : {Mat2::Zero().eval(), Mat2{{-2e-3, 0.0}, {0.0, -3e-3}}}) {
    GriddedField g = plain_grid(32, 30.0, Domain::Frequency);
    g.curvature = curvature;
    for (std::size_t i = 0; i < g.values.size(); ++i) {
      g.values[i] = CVec3(C(rough(i, 1.3)), C(rough(i, 2.9)), C(rough(i, 0.37)));
    }
    const Step moved = chain::angular_spectrum(g, 5.0);
    const Step again = chain::angular_spectrum(moved.field, -5.0);
    const GriddedField& a = as_grid(again.field);
    double err = 0.0;
    for (std::size_t i = 0; i < g.values.size(); ++i) {
      err = std::max(err, (a.values[i] - g.values[i]).cwiseAbs().maxCoeff());
    }
    CHECK(err < 1e-12);
    CHECK((a.curvature - curvature).cwiseAbs().maxCoeff() <= 1e-15);
  }
  CHECK_THROWS_AS(chain::angular_spectrum(sphere(5), 1.0), std::invalid_argument);
  // an evanescent sample of a cloud is a status (rule 3)
  GridlessField ev = s;
  ev.points[0] = Vec2(1.01 * kK, 0.0);
  const GridlessField moved = as_cloud(chain::angular_spectrum(ev, 1.0).field);
  CHECK(moved.status[0] == SampleStatus::Evanescent);
  CHECK(std::isnan(moved.phase[0]));
  CHECK(moved.status[1] == SampleStatus::Ok);
}

TEST_CASE("chain: fft -> angular spectrum -> inverse fft equals direct propagation",
          "[field][chain]") {
  constexpr std::size_t kN = 128;
  const double step = 0.004;
  const double dz = 0.3;
  const std::vector<double> x = rtt::field::centered_grid(kN, step);
  GriddedField start = plain_grid(kN, step);
  std::vector<C> v(kN * kN);
  for (std::size_t r = 0; r < kN; ++r) {
    for (std::size_t c = 0; c < kN; ++c) {
      v[r * kN + c] =
          std::exp(-(x[c] * x[c] + x[r] * x[r]) / 0.01) * std::exp(C(0.0, 900.0 * x[c]));
      start.values[r * kN + c] = CVec3(v[r * kN + c], C(0.0), 0.3 * v[r * kN + c]);
    }
  }
  const std::array<chain::Operator, 3> ops = {
      [](const Field& f) { return chain::fft(f); },
      [dz](const Field& f) { return chain::angular_spectrum(f, dz); },
      [](const Field& f) { return chain::inverse_fft(f); }};
  const chain::ChainResult r = chain::run_chain(start, ops);
  REQUIRE(r.log.size() == 3);
  CHECK(r.log[0].op == "fft");
  CHECK(r.log[1].op == "angular_spectrum");
  CHECK(r.log[2].op == "inverse_fft");
  const std::vector<C> ref = rtt::field::angular_spectrum(v, kN, step, kK, dz);
  const Step direct = chain::angular_spectrum(start, dz);
  double chained = 0.0;
  double one = 0.0;
  for (std::size_t i = 0; i < kN * kN; ++i) {
    chained = std::max(chained, std::abs(as_grid(r.field).values[i][0] - ref[i]));
    one = std::max(one, std::abs(as_grid(direct.field).values[i][2] - 0.3 * ref[i]));
  }
  CHECK(chained < 1e-12);
  CHECK(one < 1e-12);
}

TEST_CASE("chain: PFT -> angular spectrum -> inverse PFT is the geometric propagation",
          "[field][chain]") {
  for (const bool use_sphere : {true, false}) {
    const GridlessField field = use_sphere ? sphere(11) : tilted();
    for (const double d : {10.0, 40.0}) {
      INFO((use_sphere ? "sphere" : "tilted") << ", d = " << d);
      const std::array<chain::Operator, 3> ops = {
          [](const Field& f) { return chain::pft(f); },
          [d](const Field& f) { return chain::angular_spectrum(f, d); },
          [](const Field& f) { return chain::inverse_pft(f); }};
      const GridlessField out = as_cloud(chain::run_chain(field, ops).field);
      const rtt::field::GeometricResult ref = rtt::field::propagate(field, d);
      for (std::size_t i = 0; i < field.size(); ++i) {
        CHECK((out.points[i] - ref.field.points[i]).cwiseAbs().maxCoeff() < 1e-12);
        CHECK((out.amplitude[i] - ref.field.amplitude[i]).norm() < 1e-10);
        CHECK(std::abs(out.phase[i] - ref.field.phase[i]) <= 1e-12 * std::abs(ref.field.phase[i]));
        CHECK((out.hessian[i] - ref.field.hessian[i]).cwiseAbs().maxCoeff() <=
              1e-9 * ref.field.hessian[i].cwiseAbs().maxCoeff());
      }
    }
  }
}

TEST_CASE("chain: SFT -> angular spectrum -> inverse SFT equals the angular spectrum",
          "[field][chain]") {
  // Gaussian times a converging chirp (f = 50 mm) propagated halfway to the focus: the output
  // lattice rho = (1 + dz c / k) u' = u' / 2 coincides with a reference grid of half the step
  const double f = 50.0;
  constexpr std::size_t kN = 320;
  const double step = 0.0125;
  const double c = -kK / f;
  const double dz = f / 2.0;
  const std::vector<double> x = rtt::field::centered_grid(kN, step);
  GriddedField start = plain_grid(kN, step);
  start.curvature = c * Mat2::Identity();
  for (std::size_t r = 0; r < kN; ++r) {
    for (std::size_t col = 0; col < kN; ++col) {
      start.values[r * kN + col][0] = std::exp(-(x[col] * x[col] + x[r] * x[r]) / 0.25);
    }
  }
  const std::array<chain::Operator, 3> ops = {
      [](const Field& g) { return chain::sft(g); },
      [dz](const Field& g) { return chain::angular_spectrum(g, dz); },
      [](const Field& g) { return chain::inverse_sft(g); }};
  const chain::ChainResult res = chain::run_chain(start, ops);
  for (const chain::LogEntry& e : res.log) CHECK(e.warnings.empty());
  const GriddedField& out = as_grid(res.field);
  CHECK((out.lattice - 0.5 * Mat2::Identity()).cwiseAbs().maxCoeff() < 1e-12);
  const std::vector<CVec3> field = rtt::field::physical(out);
  // reference: the plain angular spectrum of the physical field on the half-step grid
  constexpr std::size_t kM = 2 * kN;
  const std::vector<double> xr = rtt::field::centered_grid(kM, step / 2.0);
  std::vector<C> phys(kM * kM);
  for (std::size_t r = 0; r < kM; ++r) {
    for (std::size_t col = 0; col < kM; ++col) {
      const double rho_sq = xr[col] * xr[col] + xr[r] * xr[r];
      phys[r * kM + col] = std::exp(-rho_sq / 0.25) * std::exp(C(0.0, 0.5 * c * rho_sq));
    }
  }
  const std::vector<C> ref = rtt::field::angular_spectrum(phys, kM, step / 2.0, kK, dz);
  double err = 0.0;
  double peak = 0.0;
  for (std::size_t r = 0; r < kN; ++r) {
    for (std::size_t col = 0; col < kN; ++col) {
      const C want = ref[(r + kN / 2) * kM + col + kN / 2];
      err = std::max(err, std::abs(field[r * kN + col][0] - want));
      peak = std::max(peak, std::abs(want));
    }
  }
  INFO("error " << err / peak);
  CHECK(err < 1e-6 * peak);
}

TEST_CASE("chain::resample equals to_grid and logs the residual phase", "[field][chain]") {
  const GridlessField field = sphere(81);
  const Mat2 c = -kK / 25.0 * Mat2::Identity();
  const Step s = chain::resample(field, 64, 0.05, c);
  CHECK(as_grid(s.field).values == rtt::field::to_grid(field, 64, 0.05, c).values);
  CHECK(s.entry.metrics.at("residual_phase_per_step") < kPi);
  CHECK(s.entry.metrics.at("window_mm") == 64 * 0.05);
}

TEST_CASE("chain::rayleigh_sommerfeld agrees with the angular spectrum", "[field][chain]") {
  // a Gaussian of waist 0.05 mm propagated by 20 mm: the Rayleigh-Sommerfeld kernel is the exact
  // propagator of the angular spectrum (Stamnes Eq. (0.1.15)-(0.1.19)). The kernel phase k r
  // changes by k x / d step, about 0.5 rad per step over the beam, so the rectangle rule
  // resolves it (at d = 1 mm it would not); the window of +-0.26 mm keeps the beam (radius
  // 0.08 mm at 20 mm) away from the periodic copies of the angular spectrum
  constexpr std::size_t kN = 128;
  const double step = 0.004;
  const double d = 20.0;
  const std::vector<double> x = rtt::field::centered_grid(kN, step);
  GriddedField g = plain_grid(kN, step);
  std::vector<C> v(kN * kN);
  for (std::size_t r = 0; r < kN; ++r) {
    for (std::size_t c = 0; c < kN; ++c) {
      v[r * kN + c] = std::exp(-(x[c] * x[c] + x[r] * x[r]) / (0.05 * 0.05));
      g.values[r * kN + c] = CVec3(v[r * kN + c], C(0.0), C(0.0));
    }
  }
  const Step s = chain::rayleigh_sommerfeld(g, d, 9, 4.0 * step);
  CHECK(s.entry.metrics.at("sources") == static_cast<double>(kN * kN));
  const std::vector<C> ref = rtt::field::angular_spectrum(v, kN, step, kK, d);
  double err = 0.0;
  double peak = 0.0;
  for (std::size_t r = 0; r < 9; ++r) {
    for (std::size_t c = 0; c < 9; ++c) {
      const C want = ref[(kN / 2 - 16 + 4 * r) * kN + kN / 2 - 16 + 4 * c];
      err = std::max(err, std::abs(as_grid(s.field).values[r * 9 + c][0] - want));
      peak = std::max(peak, std::abs(want));
    }
  }
  INFO("error " << err / peak);
  // measured 2e-11 (numpy, the same kernel): the rectangle rule of a smooth Gaussian is spectrally
  // accurate
  CHECK(err < 1e-9 * peak);
  CHECK(peak > 0.1);  // content guard: the beam is there
}

TEST_CASE("chain::debye equals debye and logs the Fresnel number", "[field][chain]") {
  const std::vector<Vec2> pts = grid_points(2.0, 21);
  const GridlessField field = rtt::field::aplanatic_field(pts, 20.0, kLambdaUm);
  const double sin_max = 2.0 / std::sqrt(400.0 + 4.0);
  const Step s = chain::debye(field, 20.0, sin_max, {.n = 16, .pad = 1});
  const rtt::field::DebyeField ref = rtt::field::debye(field, 20.0, sin_max, {.n = 16, .pad = 1});
  CHECK(as_grid(s.field).values == ref.field.values);
  CHECK(s.entry.metrics.at("fresnel_number") == ref.fresnel_number);
  CHECK(s.entry.warnings.size() == ref.warnings.size());
}

TEST_CASE("chain: a wrong representation is rejected", "[field][chain]") {
  const GridlessField field = sphere(5);
  const Step spec = chain::pft(field);
  CHECK_THROWS_AS(chain::pft(spec.field), std::invalid_argument);
  CHECK_THROWS_AS(chain::inverse_pft(field), std::invalid_argument);
  CHECK_THROWS_AS(chain::sft(field), std::invalid_argument);
  CHECK_THROWS_AS(chain::sft(plain_grid(8, 0.1)), std::invalid_argument);  // C = 0: use fft
  CHECK_THROWS_AS(chain::fft(field), std::invalid_argument);
  CHECK_THROWS_AS(chain::inverse_fft(plain_grid(8, 0.1)), std::invalid_argument);
  CHECK_THROWS_AS(chain::inverse_sft(plain_grid(8, 0.1, Domain::Frequency)), std::invalid_argument);
  CHECK_THROWS_AS(chain::resample(spec.field, 8, 0.1), std::invalid_argument);
  CHECK_THROWS_AS(chain::debye(plain_grid(8, 0.1), 10.0, 0.1), std::invalid_argument);
  CHECK_THROWS_AS(chain::rayleigh_sommerfeld(field, 1.0, 4, 0.1), std::invalid_argument);
  CHECK_THROWS_AS(chain::rayleigh_sommerfeld(plain_grid(8, 0.1), 0.0, 4, 0.1),
                  std::invalid_argument);
  CHECK_THROWS_AS(chain::aperture(field, chain::Aperture{}), std::invalid_argument);
  CHECK_THROWS_AS(chain::circular_aperture(1.0, 1.0), std::invalid_argument);
  CHECK_THROWS_AS(chain::rectangular_aperture(0.0, 1.0), std::invalid_argument);
  CHECK_THROWS_AS(chain::geometric_propagation(spec.field, 1.0), std::invalid_argument);
  CHECK_THROWS_AS(chain::angular_spectrum(spec.field, std::nan("")), std::invalid_argument);
  const std::array<chain::Operator, 1> empty = {chain::Operator{}};
  CHECK_THROWS_AS(chain::run_chain(field, empty), std::invalid_argument);
}
