// Planner (#471 part B; ADR 0059, point 8; selection.hpp).
//
// After Fieldtracing tests/test_plan.py and tests/test_example_7_5.py.
//
// Integration (acceptance of #471): collimated beam -> spherical air/glass surface (LPIA) ->
// circular stop -> plane halfway to the focus and the focal plane. Reference: a direct
// Rayleigh-Sommerfeld quadrature (kernel of the first kind, Stamnes, PHYS 261 Part 2, Eq.
// (0.1.15)-(0.1.19)) over the stop in polar coordinates (Gauss-Legendre panels in r, trapezoid
// in phi), with the exit field from closed-form meridional ray tracing: Snell's law, Fresnel
// Convention A (Byrnes Eq. (6)) and the radial Jacobian (docs/quellen.md, row "LPIA an einer
// Fläche"); no chain code involved. The errors must stay within the predicted budget outside the
// axis zone.
//
// Example 7.5 of the paper (D = 25 mm, NA 0.5, lambda = 0.5 um): the figures of the paper's table,
// the plan of the intermediate plane (minimax c = -521 1/mm², step 6.19 um, 5234 samples) and the
// focus by Debye against Richards-Wolf (focus.hpp). A reduced system (same NA, a = 0.1 mm) at the
// focus against the direct Rayleigh-Sommerfeld quadrature of the closed-form aplanatic exit field.

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "rtt/field/chain.hpp"
#include "rtt/field/field.hpp"
#include "rtt/field/focus.hpp"
#include "rtt/field/fourier.hpp"
#include "rtt/field/propagation.hpp"
#include "rtt/field/selection.hpp"
#include "rtt/math/quadrature.hpp"

namespace chain = rtt::field::chain;
using rtt::field::CVec3;
using rtt::field::GriddedField;
using rtt::field::GridlessField;
using rtt::field::Mat2;
using rtt::field::Method;
using rtt::field::Plan;
using rtt::field::PlanOptions;
using rtt::field::SampleStatus;
using rtt::field::Vec2;
using C = std::complex<double>;

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kLambdaUm = 0.5;
const double kK0 = 2.0 * kPi / (kLambdaUm * 1e-3);

/// Spherical surface R (centre behind the vertex z_v), glass n2, stop radius a at z_out
/// (Fieldtracing tests/test_plan.py, System).
struct System {
  double a;
  double radius = 5.0;
  double z_v = 1.0;
  double n2 = 1.5;
  [[nodiscard]] double z_out() const {  // behind the surface over the whole cloud
    return z_v + 1.3 * (1.1 * a) * (1.1 * a) / (2.0 * radius);
  }
  [[nodiscard]] double focus() const {  // paraxial focus behind the exit plane
    return n2 * radius / (n2 - 1.0) - (z_out() - z_v);
  }
  [[nodiscard]] double k2() const { return n2 * kK0; }
  [[nodiscard]] double sag(double x, double y) const {
    return z_v + radius - std::sqrt(radius * radius - x * x - y * y);
  }
  [[nodiscard]] Vec2 sag_gradient(double x, double y) const {
    const double root = std::sqrt(radius * radius - x * x - y * y);
    return {x / root, y / root};
  }
  /// x-polarised collimated beam on z = 0 (air), an n x n grid cut to the disc of 1.1 a.
  [[nodiscard]] GridlessField cloud(std::size_t n) const {
    const double half = 1.1 * a;
    GridlessField f;
    f.wavelength_um = kLambdaUm;
    for (std::size_t r = 0; r < n; ++r) {
      for (std::size_t c = 0; c < n; ++c) {
        const Vec2 p(-half + 2.0 * half * static_cast<double>(c) / static_cast<double>(n - 1),
                     -half + 2.0 * half * static_cast<double>(r) / static_cast<double>(n - 1));
        if (p.norm() > half) continue;
        f.points.push_back(p);
        f.phase.push_back(0.0);
        f.gradient.emplace_back(Vec2::Zero());
        f.hessian.emplace_back(Mat2::Zero());
        f.amplitude.emplace_back(C(1.0), C(0.0), C(0.0));
        f.status.push_back(SampleStatus::Ok);
      }
    }
    return f;
  }
};

/// Closed-form exit field of System: a meridional ray from height r1 refracts at the sphere
/// (Snell), lands at rho2(r1) on z_out; phase k0 (z_s + n2 L), amplitude t sqrt(cos t / (cos i cos
/// theta |J|)) with the radial Jacobian J = (rho2 / r1) d rho2 / d r1 (docs/quellen.md, row "LPIA
/// an einer Fläche"; Fieldtracing ExitField). E = e^{i psi} (-A_s sin phi e_phi + A_p cos phi (cos
/// theta e_r + sin theta e_z)) for x-polarised input.
struct ExitField {
  const System& s;

  struct Ray {
    double rho2;
    double psi;
    double theta;
    double cos_i;
    double cos_t;
  };

  [[nodiscard]] Ray ray(double r1) const {
    const double z_s = s.z_v + s.radius - std::sqrt(s.radius * s.radius - r1 * r1);
    const double sin_i = r1 / s.radius;
    const double sin_t = sin_i / s.n2;
    const double theta = std::asin(sin_i) - std::asin(sin_t);  // converging
    const double path = (s.z_out() - z_s) / std::cos(theta);
    return {r1 - (s.z_out() - z_s) * std::tan(theta), kK0 * (z_s + s.n2 * path), theta,
            std::sqrt(1.0 - sin_i * sin_i), std::sqrt(1.0 - sin_t * sin_t)};
  }

  /// The field on the ring of radius rho at the angles 2 pi j / n_phi: the ray is found once per
  /// ring (bisection of the monotone rho2(r1) before the focus), the angle only sets the
  /// polarisation.
  [[nodiscard]] std::vector<CVec3> ring(double rho, std::size_t n_phi) const {
    double lo = 0.0;
    double hi = 1.2 * s.a;
    for (int it = 0; it < 200 && hi - lo > 1e-15; ++it) {
      const double mid = 0.5 * (lo + hi);
      (ray(mid).rho2 < rho ? lo : hi) = mid;
    }
    const double r1 = 0.5 * (lo + hi);
    const Ray r = ray(r1);
    const double h = 1e-6;
    const double d_rho =
        (ray(r1 + h).rho2 - ray(std::max(r1 - h, 0.0)).rho2) / (r1 + h - std::max(r1 - h, 0.0));
    const double jac = r1 > 1e-9 ? r.rho2 / r1 * d_rho : d_rho * d_rho;
    const double t_s = 2.0 * r.cos_i / (r.cos_i + s.n2 * r.cos_t);
    const double t_p = 2.0 * r.cos_i / (s.n2 * r.cos_i + r.cos_t);
    const double energy = std::sqrt(r.cos_t / (r.cos_i * std::cos(r.theta) * std::abs(jac)));
    const double a_s = t_s * energy;
    const double a_p = t_p * energy;
    const C phase = std::exp(C(0.0, r.psi));
    std::vector<CVec3> out;
    out.reserve(n_phi);
    for (std::size_t j = 0; j < n_phi; ++j) {
      const double phi = 2.0 * kPi * static_cast<double>(j) / static_cast<double>(n_phi);
      const double c = std::cos(phi);
      const double sn = std::sin(phi);
      out.push_back(CVec3(C(a_s * sn * sn + a_p * std::cos(r.theta) * c * c),
                          C((a_p * std::cos(r.theta) - a_s) * sn * c),
                          C(a_p * std::sin(r.theta) * c)) *
                    phase);
    }
    return out;
  }
};

/// Sources of a Rayleigh-Sommerfeld quadrature over the disc |rho| <= a: Gauss-Legendre panels
/// in r (exact edge), trapezoid in phi (periodic). Node counts from the largest phase change of
/// the integrand for targets within r_t (Fieldtracing rs_reference: one 20-node panel per 10 rad
/// of radial phase change; here per 40 rad, which changed the reference of the plane case by
/// 1e-11 relative in a measurement in #471, while fewer angles changed it by 10 %). `exit.ring(r,
/// n_phi)` gives the field on a ring.
struct Sources {
  std::vector<Vec2> points;
  std::vector<CVec3> weight;
};

template <class Exit>
Sources rs_sources(const Exit& exit,
                   double a,
                   double k,
                   double sin_max,
                   double r_t,
                   double d,
                   double rad_per_panel = 40.0) {
  const auto n_phi = static_cast<std::size_t>(1.3 * k * a * r_t / d + 64.0);
  const std::size_t n_r =
      20 * static_cast<std::size_t>(k * a * (sin_max + (r_t + a) / d) / rad_per_panel + 4.0);
  const rtt::math::GaussLegendre gl = rtt::math::gauss_legendre(20);
  const std::size_t panels = n_r / 20;
  Sources s;
  for (std::size_t p = 0; p < panels; ++p) {
    const double r0 = a * static_cast<double>(p) / static_cast<double>(panels);
    const double r1 = a * static_cast<double>(p + 1) / static_cast<double>(panels);
    for (std::size_t g = 0; g < 20; ++g) {
      const double r = 0.5 * (r0 + r1) + 0.5 * (r1 - r0) * gl.x[g];
      const double w = 0.5 * (r1 - r0) * gl.w[g] * r * 2.0 * kPi / static_cast<double>(n_phi);
      const std::vector<CVec3> ring = exit.ring(r, n_phi);
      for (std::size_t j = 0; j < n_phi; ++j) {
        const double phi = 2.0 * kPi * static_cast<double>(j) / static_cast<double>(n_phi);
        s.points.emplace_back(r * std::cos(phi), r * std::sin(phi));
        s.weight.push_back(ring[j] * w);
      }
    }
  }
  return s;
}

std::vector<CVec3> rs_apply(const Sources& s,
                            const std::vector<Vec2>& targets,
                            double d,
                            double k) {
  std::vector<CVec3> out;
  out.reserve(targets.size());
  for (const Vec2& t : targets) {
    CVec3 sum = CVec3::Zero();
    for (std::size_t i = 0; i < s.points.size(); ++i) {
      sum += rtt::field::rayleigh_sommerfeld_kernel(t.x() - s.points[i].x(),
                                                    t.y() - s.points[i].y(), d, k) *
             s.weight[i];
    }
    out.push_back(sum);
  }
  return out;
}

/// Deterministic points in [0, 1) (Halton sequence).
double halton(std::size_t i, std::size_t base) {
  double f = 1.0;
  double r = 0.0;
  for (std::size_t j = i; j > 0; j /= base) {
    f /= static_cast<double>(base);
    r += f * static_cast<double>(j % base);
  }
  return r;
}

struct Probes {
  std::vector<Vec2> points;
  std::vector<CVec3> values;
};

/// Lattice points along +x from the axis to `reach` and spread ones in the disc of that radius;
/// the physical field there (Fieldtracing _probe_points, with a Halton sequence for the RNG).
Probes probe_points(const GriddedField& g, double reach, std::size_t count) {
  const std::vector<Vec2> p = rtt::field::sample_points(g);
  const std::vector<double> phi = rtt::field::carrier(g);
  const std::size_t n = g.n;
  const std::size_t c = n / 2;
  const double step = (p[c * n + c + 1] - p[c * n + c]).norm();
  const auto span = static_cast<std::size_t>(reach / step);
  std::vector<std::size_t> idx;
  const std::size_t along = count / 2;
  for (std::size_t j = 0; j < along; ++j) {
    const auto col =
        c + static_cast<std::size_t>(static_cast<double>(span) * static_cast<double>(j) /
                                     static_cast<double>(along - 1));
    idx.push_back(c * n + col);
  }
  for (std::size_t j = 1; idx.size() < count; ++j) {
    const auto row =
        c - span + static_cast<std::size_t>(halton(j, 2) * 2.0 * static_cast<double>(span));
    const auto col =
        c - span + static_cast<std::size_t>(halton(j, 3) * 2.0 * static_cast<double>(span));
    idx.push_back(row * n + col);
  }
  std::sort(idx.begin(), idx.end());
  idx.erase(std::unique(idx.begin(), idx.end()), idx.end());
  Probes out;
  for (const std::size_t i : idx) {
    if (p[i].norm() > reach) continue;
    out.points.push_back(p[i]);
    out.values.push_back(g.values[i] * std::exp(C(0.0, phi[i])));
  }
  return out;
}

struct Outcome {
  Method method;
  double budget;
  double error_outside;  ///< max error outside the axis zone, relative to max |E_ref|
  double error_inside;
};

GridlessField through_surface(const System& s, double tolerance, double& interface_budget) {
  const GridlessField start = s.cloud(61);
  const Plan interface = rtt::field::plan_interface(
      start, s.n2, [&s](double x, double y) { return s.sag(x, y); },
      [&s](double x, double y) { return s.sag_gradient(x, y); }, s.z_out(), s.radius, tolerance);
  REQUIRE(interface.method == Method::Lpia);
  interface_budget = interface.predicted_error();
  return std::get<GridlessField>(interface.run(start).field);
}

Outcome plane_case(const System& s,
                   const Sources& sources,
                   double tolerance,
                   std::optional<Method> method,
                   std::size_t count) {
  double interface_budget = 0.0;
  const GridlessField out = through_surface(s, tolerance, interface_budget);
  const double d = s.focus() / 2.0;
  PlanOptions o;
  o.stop = chain::circular_aperture(s.a);
  o.tolerance = tolerance;
  o.method = method;
  const Plan plan = rtt::field::plan_propagation(out, d, o);
  const chain::ChainResult r = plan.run(out);
  for (const chain::LogEntry& e : r.log) {
    INFO(e.op);
    CHECK(e.warnings.empty());
  }
  const Probes probes = probe_points(std::get<GriddedField>(r.field), 0.65 * s.a, count);
  const std::vector<CVec3> ref = rs_apply(sources, probes.points, d, s.k2());
  double ref_max = 0.0;
  for (const CVec3& v : ref) ref_max = std::max(ref_max, v.norm());
  const double zone = plan.parameters.at("axis_zone_mm");
  Outcome o_out{plan.method, plan.predicted_error() + interface_budget, 0.0, 0.0};
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double e = (probes.values[i] - ref[i]).norm() / ref_max;
    (probes.points[i].norm() < zone ? o_out.error_inside : o_out.error_outside) =
        std::max(probes.points[i].norm() < zone ? o_out.error_inside : o_out.error_outside, e);
  }
  return o_out;
}

double focus_case(const System& s, double tolerance, std::size_t focus_samples, Plan& plan) {
  double interface_budget = 0.0;
  const GridlessField out = through_surface(s, tolerance, interface_budget);
  PlanOptions o;
  o.stop = chain::circular_aperture(s.a);
  o.tolerance = tolerance;
  o.focus_samples = focus_samples;
  plan = rtt::field::plan_propagation(out, s.focus(), o);
  const chain::ChainResult r = plan.run(out);
  const double sin_max = s.a / std::hypot(s.a, s.focus());
  const double airy = 0.61 * 2.0 * kPi / s.k2() / sin_max;
  const Probes probes = probe_points(std::get<GriddedField>(r.field), 2.0 * airy, 16);
  const ExitField exit{s};
  const Sources sources = rs_sources(exit, s.a, s.k2(), sin_max, 2.0 * airy, s.focus());
  const std::vector<CVec3> ref = rs_apply(sources, probes.points, s.focus(), s.k2());
  double ref_max = 0.0;
  for (const CVec3& v : ref) ref_max = std::max(ref_max, v.norm());
  double err = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    err = std::max(err, (probes.values[i] - ref[i]).norm() / ref_max);
  }
  return err;
}

/// Centre plus rings j = 1..rings with 6 j points on radius j / rings (Fieldtracing polar_cloud).
std::vector<Vec2> polar_cloud(double radius, int rings) {
  std::vector<Vec2> pts{Vec2::Zero()};
  for (int j = 1; j <= rings; ++j) {
    const double r = radius * j / rings;
    for (int i = 0; i < 6 * j; ++i) {
      const double phi = 2.0 * kPi * i / (6.0 * j);
      pts.emplace_back(r * std::cos(phi), r * std::sin(phi));
    }
  }
  return pts;
}

// paper section 7.5
constexpr double kA = 12.5;
constexpr double kNa = 0.5;
const double kF = kA / std::tan(std::asin(kNa));  // 21.65 mm

}  // namespace

TEST_CASE("plan_propagation: the rows on real fields", "[field][plan]") {
  const std::vector<Vec2> pts = [] {
    std::vector<Vec2> p;
    for (int r = 0; r < 21; ++r) {
      for (int c = 0; c < 21; ++c) p.emplace_back(-1.0 + 0.1 * c, -1.0 + 0.1 * r);
    }
    return p;
  }();
  const std::vector<CVec3> ex(pts.size(), CVec3(C(1.0), C(0.0), C(0.0)));
  const GridlessField sphere = rtt::field::spherical_field(pts, ex, 25.0, kLambdaUm);
  const Plan geometric = rtt::field::plan_propagation(sphere, 12.5);
  CHECK(geometric.method == Method::Geometric);
  const chain::ChainResult run = geometric.run(sphere);
  CHECK(std::get<GridlessField>(run.field).amplitude ==
        std::get<GridlessField>(chain::geometric_propagation(sphere, 12.5).field).amplitude);
  CHECK(geometric.budget.at("stationary_phase") == 1.0 / geometric.situation.fresnel_min);
  PlanOptions stopped;
  stopped.stop = chain::circular_aperture(0.8);
  const Plan grid = rtt::field::plan_propagation(sphere, 12.5, stopped);
  CHECK((grid.method == Method::Sft || grid.method == Method::Fft));
  CHECK(grid.budget.at("hard_edge_grid") > 0.0);
  CHECK(grid.parameters.contains("axis_zone_mm"));
  REQUIRE_FALSE(grid.warnings.empty());
  CHECK(grid.warnings[0].code == "field.axis_zone");
  const Plan focus = rtt::field::plan_propagation(sphere, 25.0, stopped);
  CHECK((focus.method == Method::Debye || focus.method == Method::RayleighSommerfeld));
  // cylindrical wave: curved in x only -> mixed chart, no operator chain yet
  const GridlessField cyl =
      rtt::field::quadratic_field(pts, ex, Mat2{{-kK0 / 25.0, 0.0}, {0.0, 0.0}}, kLambdaUm);
  const Plan mixed = rtt::field::plan_propagation(cyl, 10.0);
  CHECK(mixed.method == Method::Mixed);
  REQUIRE(mixed.warnings.size() == 1);
  CHECK(mixed.warnings[0].code == "field.no_chain");
  CHECK_THROWS_AS(mixed.run(cyl), std::invalid_argument);
  // collimated beam behind a stop: weakly curved -> direct FFT
  const GridlessField flat = rtt::field::quadratic_field(pts, ex, Mat2::Zero(), kLambdaUm);
  CHECK(rtt::field::plan_propagation(flat, 10.0, stopped).method == Method::Fft);
  // an interface with a curvature radius of a few wavelengths: LPIA not valid
  const System small{0.354};
  const Plan tiny = rtt::field::plan_interface(
      flat, 1.5, [&small](double x, double y) { return small.sag(x, y); },
      [&small](double x, double y) { return small.sag_gradient(x, y); }, 2.0, 0.002);
  CHECK(tiny.method == Method::Rigorous);
  CHECK(tiny.operators.empty());
  CHECK(tiny.warnings.at(0).code == "field.no_chain");
  // input errors
  CHECK_THROWS_AS(rtt::field::plan_propagation(sphere, 0.0), std::invalid_argument);
  // a forced SFT without a minimax curvature (weakly curved): no grid, an input error
  PlanOptions forced = stopped;
  forced.method = Method::Sft;
  CHECK_THROWS_AS(rtt::field::plan_propagation(flat, 10.0, forced), std::invalid_argument);
  // all lit samples on the axis: no size
  const GridlessField centre = rtt::field::spherical_field(
      std::vector<Vec2>{Vec2::Zero()}, std::vector<CVec3>{ex[0]}, 25.0, kLambdaUm);
  CHECK_THROWS_AS(rtt::field::plan_propagation(centre, 10.0), std::invalid_argument);
  PlanOptions far;
  far.stop = chain::circular_aperture(0.05, 0.01);
  far.stop->inside = [](double, double) { return false; };
  CHECK_THROWS_AS(rtt::field::plan_propagation(sphere, 10.0, far), std::invalid_argument);
}

TEST_CASE("plan: lens -> stop -> plane halfway to the focus, within the budget", "[field][plan]") {
  // N_F about 25 (a = 0.354 mm, NA about 0.036): the direct FFT is cheaper; forced SFT as well
  const System small{0.354};
  // one quadrature for both runs: the probes lie within 0.65 a
  const Sources sources =
      rs_sources(ExitField{small}, small.a, small.k2(),
                 small.a / std::hypot(small.a, small.focus()), 0.65 * small.a, small.focus() / 2.0);
  for (const std::optional<Method> method : {std::optional<Method>{}, std::optional{Method::Sft}}) {
    const Outcome r = plane_case(small, sources, 0.04, method, 20);
    INFO("method " << rtt::field::method_name(r.method) << ": error " << r.error_outside
                   << " (inside the axis zone " << r.error_inside << "), budget " << r.budget);
    CHECK(r.method == method.value_or(Method::Fft));
    CHECK(r.error_outside <= r.budget);
    CHECK(r.error_outside > 0.0);  // content guard: compared with the field, not with itself
  }
}

TEST_CASE("plan: lens -> stop -> focus, small Fresnel number by Rayleigh-Sommerfeld",
          "[field][plan]") {
  Plan plan;
  const double error = focus_case(System{0.354}, 0.04, 24, plan);
  INFO("error " << error << ", budget " << plan.predicted_error());
  CHECK(plan.method == Method::RayleighSommerfeld);  // Debye error 1.5 / N_F about 6 % > eps
  CHECK(error <= plan.predicted_error());
}

TEST_CASE("plan: lens -> stop -> focus by Debye within the budget", "[field][plan]") {
  Plan plan;
  const double error = focus_case(System{0.707}, 0.02, 64, plan);
  INFO("error " << error << ", budget " << plan.predicted_error());
  CHECK(plan.method == Method::Debye);  // 1.5 / N_F about 1.5 % <= eps
  CHECK(error <= plan.predicted_error());
}

TEST_CASE("plan: the figures of the paper's example 7.5", "[field][plan]") {
  const GridlessField cloud =
      rtt::field::aplanatic_field(polar_cloud(1.02 * kA, 40), kF, kLambdaUm);
  PlanOptions o;
  o.stop = chain::circular_aperture(kA);
  o.tolerance = 0.01;
  o.focus_window = 0.02;
  const Plan plan = rtt::field::plan_propagation(cloud, kF, o);
  const rtt::field::Situation& s = plan.situation;
  // paper, table of section 7.5: h = k0 / f = 580 1/mm² (centre), radial 377 at the rim
  CHECK(std::abs(s.fresnel_max / (kA * kA) - kK0 / kF) <= 1e-12 * kK0 / kF);
  CHECK(std::abs(kK0 / kF - 580.4) < 0.1);
  CHECK(std::abs(s.fresnel_min / (kA * kA) - 377.0) < 0.01 * 377.0);  // samples just inside a
  CHECK(std::abs(rtt::field::fresnel_width(kK0 / kF) - 41.5e-3) < 1e-3 * 41.5e-3);
  CHECK(std::abs(s.fresnel_number - 1.443e4) < 1e-3 * 1.443e4);  // N_F = a² / (lambda f)
  CHECK(std::abs(rtt::field::min_edge_distance(rtt::field::fresnel_width(kK0 / kF), 0.01) - 1.66) <
        0.01);
  CHECK(plan.method == Method::Debye);  // step 3a: Debye with the sharp k-boundary
}

TEST_CASE("plan: the intermediate plane of the paper's example 7.5", "[field][plan]") {
  // paper, section 7.5 step 3b: minimax c = -521 1/mm², residual gradient 230 1/mm, step 6.2 um
  const GridlessField cloud =
      rtt::field::aplanatic_field(polar_cloud(1.05 * kA, 60), kF, kLambdaUm);
  PlanOptions o;
  o.stop = chain::circular_aperture(kA);
  o.tolerance = 0.04;
  const Plan plan = rtt::field::plan_propagation(cloud, kF / 2.0, o);
  const auto& p = plan.parameters;
  CHECK(plan.method == Method::Sft);
  CHECK(p.at("q") == 10.0);  // 0.4 / q <= 4 %
  CHECK(std::abs(p.at("curvature_min_per_mm2") + 521.0) < 1.0);
  CHECK(std::abs(p.at("curvature_max_per_mm2") + 521.0) < 1.0);
  CHECK(std::abs(p.at("residual_gradient_per_mm") - 230.0) < 2.5);
  CHECK(std::abs(p.at("step_mm") - 6.2e-3) < 0.05e-3);
  CHECK(std::abs(p.at("samples") - 5234.0) <= 2.0);  // window 1.3 x 25 mm (paper: L = 30 mm)
  CHECK(std::abs(p.at("memory_gb") - 1.31) < 0.01);  // per (n, n, 3) complex array
  // the direct FFT for the same edge accuracy needs far more samples
  CHECK(plan.situation.fft_samples > 30.0 * p.at("samples"));
}

TEST_CASE("plan: the focus of the paper's example 7.5 against Richards-Wolf", "[field][plan]") {
  const GridlessField cloud =
      rtt::field::aplanatic_field(polar_cloud(1.02 * kA, 80), kF, kLambdaUm);
  PlanOptions o;
  o.stop = chain::circular_aperture(kA);
  o.tolerance = 0.01;
  o.focus_window = 0.02;
  const Plan plan = rtt::field::plan_propagation(cloud, kF, o);
  REQUIRE(plan.method == Method::Debye);
  const chain::ChainResult r = plan.run(cloud);
  CHECK(r.log.at(0).op == "debye");
  CHECK(plan.parameters.at("window_mm") == 0.02);
  const GriddedField& g = std::get<GriddedField>(r.field);
  const std::size_t m = g.n / 2;
  const std::vector<double> x = rtt::field::centered_grid(g.n, g.step);
  const auto reach = static_cast<std::size_t>(0.01 / g.step);  // L_F = 20 um
  std::vector<Vec2> pts;
  std::vector<CVec3> got;
  const C unphase = std::exp(C(0.0, -kK0 * kF));
  for (std::size_t j = 0; j < reach; ++j) {
    pts.emplace_back(x[m + j], 0.0);
    got.push_back(g.values[m * g.n + m + j] * unphase);
    pts.emplace_back(0.0, x[m + j]);
    got.push_back(g.values[(m + j) * g.n + m] * unphase);
    if (static_cast<double>(j) < static_cast<double>(reach) / std::sqrt(2.0)) {
      pts.emplace_back(x[m + j], x[m + j]);
      got.push_back(g.values[(m + j) * g.n + m + j] * unphase);
    }
  }
  const std::vector<CVec3> ref = rtt::field::richards_wolf(pts, kF, kK0, kNa);
  double err = 0.0;
  double peak = 0.0;
  for (std::size_t i = 0; i < pts.size(); ++i) {
    err = std::max(err, (got[i] - ref[i]).norm());
    peak = std::max(peak, ref[i].norm());
  }
  INFO("error " << err / peak << ", budget " << plan.predicted_error());
  CHECK(err / peak <= plan.predicted_error());
  CHECK(err / peak < 1e-3);  // issue #471: 6.5e-4
}

TEST_CASE("plan: reduced example 7.5, focus against Rayleigh-Sommerfeld", "[field][plan]") {
  // same NA 0.5, a = 0.1 mm: N_F about 115, Debye; the exit field of the aplanatic lens in closed
  // form, cos^(3/2) theta [J_rho (cos theta e_rho + sin theta e_z) + J_phi e_phi] e^{i psi},
  // written out here (Fieldtracing tests/test_example_7_5.py, _aplanatic_exit)
  const double a = 0.1;
  const double f = a / std::tan(std::asin(kNa));
  const auto exit = [f](double x, double y) -> CVec3 {
    const double r = std::hypot(x, y);
    const double root = std::sqrt(f * f + r * r);
    const double c = f / root;
    const double s = r / root;
    const double cp = r > 0.0 ? x / r : 1.0;
    const double sp = r > 0.0 ? y / r : 0.0;
    const double j_r = cp;  // x_hat = cos phi e_rho - sin phi e_phi
    const double j_p = -sp;
    const CVec3 u(C(j_r * c * cp - j_p * sp), C(j_r * c * sp + j_p * cp), C(j_r * s));
    return std::pow(c, 1.5) * u * std::exp(C(0.0, -kK0 * (root - f)));
  };
  const GridlessField cloud = rtt::field::aplanatic_field(polar_cloud(1.05 * a, 60), f, kLambdaUm);
  PlanOptions o;
  o.stop = chain::circular_aperture(a);
  o.tolerance = 0.04;
  const Plan plan = rtt::field::plan_propagation(cloud, f, o);
  REQUIRE(plan.method == Method::Debye);
  const chain::ChainResult r = plan.run(cloud);
  const double airy = 0.61 * kLambdaUm * 1e-3 / kNa;
  const Probes probes = probe_points(std::get<GriddedField>(r.field), 3.0 * airy, 24);
  REQUIRE(probes.points.size() > 10);
  struct Aplanatic {
    decltype(exit) field;
    [[nodiscard]] std::vector<CVec3> ring(double r, std::size_t n_phi) const {
      std::vector<CVec3> out;
      out.reserve(n_phi);
      for (std::size_t j = 0; j < n_phi; ++j) {
        const double phi = 2.0 * kPi * static_cast<double>(j) / static_cast<double>(n_phi);
        out.push_back(field(r * std::cos(phi), r * std::sin(phi)));
      }
      return out;
    }
  };
  const Sources sources = rs_sources(Aplanatic{exit}, a, kK0, kNa, 3.0 * airy, f);
  const std::vector<CVec3> ref = rs_apply(sources, probes.points, f, kK0);
  double err = 0.0;
  double peak = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    err = std::max(err, (probes.values[i] - ref[i]).norm());
    peak = std::max(peak, ref[i].norm());
  }
  INFO("error " << err / peak << ", budget " << plan.predicted_error());
  CHECK(err / peak <= plan.predicted_error());
  CHECK(peak > 0.0);
}
