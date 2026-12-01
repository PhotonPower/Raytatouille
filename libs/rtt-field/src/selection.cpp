#include "rtt/field/selection.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <numbers>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "simplex.hpp"

namespace rtt::field {

namespace {

/// A number with three significant digits (printf %.3g).
std::string number(double value) {
  std::ostringstream s;
  s << std::setprecision(3) << value;
  return s.str();
}

/// The linear program of `fit_curvature` over the samples `index`: variables (c11, c12, c22, t),
/// minimise t subject to +-(g_x - c11 x - c12 y) <= t and +-(g_y - c12 x - c22 y) <= t.
CurvatureFit curvature_lp(std::span<const Vec2> p,
                          std::span<const Vec2> g,
                          const std::vector<std::size_t>& index) {
  std::vector<double> a;
  std::vector<double> b;
  a.reserve(16 * index.size());
  b.reserve(4 * index.size());
  for (const std::size_t i : index) {
    const double x = p[i].x();
    const double y = p[i].y();
    // c11 x + c12 y - t <= g_x, -(c11 x + c12 y) - t <= -g_x, and the same for y
    a.insert(a.end(), {x, y, 0.0, -1.0});
    b.push_back(g[i].x());
    a.insert(a.end(), {-x, -y, 0.0, -1.0});
    b.push_back(-g[i].x());
    a.insert(a.end(), {0.0, x, y, -1.0});
    b.push_back(g[i].y());
    a.insert(a.end(), {0.0, -x, -y, -1.0});
    b.push_back(-g[i].y());
  }
  const std::array<double, 4> c{0.0, 0.0, 0.0, 1.0};
  const detail::LinearProgramResult r = detail::minimize_free(c, a, b);
  if (!r.ok) {
    throw std::invalid_argument("fit_curvature: the samples do not determine the curvature");
  }
  CurvatureFit out;
  out.curvature = Mat2{{r.x[0], r.x[1]}, {r.x[1], r.x[2]}};
  out.residual = r.x[3];
  return out;
}

double residual_at(const Vec2& p, const Vec2& g, const Mat2& c) {
  const Vec2 r = g - c * p;  // C symmetric
  return std::max(std::abs(r.x()), std::abs(r.y()));
}

/// Samples of the first subproblem of `fit_curvature` (Fieldtracing `CURVATURE_SUBSET`).
constexpr std::size_t kCurvatureSubset = 400;

}  // namespace

double fresnel_width(double h) noexcept {
  // paper section 7.1: w = |h|^(-1/2)
  if (h == 0.0) return std::numeric_limits<double>::infinity();
  return 1.0 / std::sqrt(std::abs(h));
}

double local_fresnel_number(double h, double length_u) noexcept {
  return std::abs(h) * length_u * length_u;  // paper section 7.1: F = |h| L_U^2
}

double edge_wave_ratio(double w, double edge_distance) noexcept {
  // paper eq. edge_ratio: 1 / (2 sqrt(pi) |z|) with |z| = d_e / (sqrt(2) w)
  return w / (std::sqrt(2.0 * std::numbers::pi) * edge_distance);
}

double sft_gain(double fresnel_aperture, double q) noexcept {
  return std::sqrt(2.0 * fresnel_aperture) / (std::numbers::pi * q);  // paper eq. sft_gain
}

double debye_error(double fresnel_number) noexcept {
  if (!(fresnel_number > 0.0)) return std::numeric_limits<double>::infinity();
  return kDebyeErrorConstant / fresnel_number;
}

double min_edge_distance(double w, double tolerance) noexcept {
  return w / (std::sqrt(2.0 * std::numbers::pi) * tolerance);
}

double sft_step(double c, double q, double max_residual_gradient) noexcept {
  // paper section 7.4: min(w_c / q, pi / max |grad psi_res|), w_c = sqrt(2 / |c|)
  double step = std::sqrt(2.0 / std::abs(c)) / q;
  if (max_residual_gradient > 0.0) step = std::min(step, std::numbers::pi / max_residual_gradient);
  return step;
}

double nyquist_samples(double window, double max_gradient) noexcept {
  return window * max_gradient / std::numbers::pi;
}

double grid_edge_error(double q) noexcept {
  if (!(q > 0.0)) return std::numeric_limits<double>::infinity();
  return kSftEdgeConstant / q;
}

double q_for_tolerance(double tolerance, double q_min) noexcept {
  return std::max(q_min, std::ceil(kSftEdgeConstant / tolerance));
}

CurvatureFit fit_curvature_radial(std::span<const double> rho, std::span<const double> gradient) {
  if (rho.size() != gradient.size() || rho.empty()) {
    throw std::invalid_argument("fit_curvature_radial: one gradient per radius, at least one");
  }
  std::vector<double> a;
  std::vector<double> b;
  bool any = false;
  for (std::size_t i = 0; i < rho.size(); ++i) {
    if (!std::isfinite(rho[i]) || !std::isfinite(gradient[i])) {
      throw std::invalid_argument("fit_curvature_radial: radii and gradients must be finite");
    }
    any = any || rho[i] != 0.0;
    // +-(g - c r) <= t: c r - t <= g, -c r - t <= -g
    a.insert(a.end(), {rho[i], -1.0});
    b.push_back(gradient[i]);
    a.insert(a.end(), {-rho[i], -1.0});
    b.push_back(-gradient[i]);
  }
  if (!any) throw std::invalid_argument("fit_curvature_radial: all radii are zero");
  const std::array<double, 2> c{0.0, 1.0};
  const detail::LinearProgramResult r = detail::minimize_free(c, a, b);
  if (!r.ok) throw std::invalid_argument("fit_curvature_radial: the fit failed");
  return {r.x[0] * Mat2::Identity(), r.x[1]};
}

CurvatureFit fit_curvature(std::span<const Vec2> points, std::span<const Vec2> gradient) {
  const std::size_t n = points.size();
  if (gradient.size() != n || n < 3) {
    throw std::invalid_argument("fit_curvature: one gradient per point, at least 3 points");
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (!points[i].allFinite() || !gradient[i].allFinite()) {
      throw std::invalid_argument("fit_curvature: points and gradients must be finite");
    }
  }
  std::vector<std::size_t> subset(n);
  std::iota(subset.begin(), subset.end(), std::size_t{0});
  if (n > kCurvatureSubset) {
    // Fieldtracing: the samples farthest out and with the largest gradients, and an even spread
    const std::size_t k = kCurvatureSubset / 4;
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::vector<std::size_t> picks;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
      return points[i].norm() < points[j].norm();
    });
    picks.insert(picks.end(), order.end() - static_cast<std::ptrdiff_t>(k), order.end());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
      return gradient[i].cwiseAbs().maxCoeff() < gradient[j].cwiseAbs().maxCoeff();
    });
    picks.insert(picks.end(), order.end() - static_cast<std::ptrdiff_t>(k), order.end());
    for (std::size_t s = 0; s < 2 * k; ++s) {
      // numpy.linspace(0, n - 1, 2k).astype(int)
      picks.push_back(static_cast<std::size_t>(static_cast<double>(s) * static_cast<double>(n - 1) /
                                               static_cast<double>(2 * k - 1)));
    }
    std::sort(picks.begin(), picks.end());
    picks.erase(std::unique(picks.begin(), picks.end()), picks.end());
    subset = picks;
  }
  double g_max = 0.0;
  for (const Vec2& g : gradient) g_max = std::max(g_max, g.cwiseAbs().maxCoeff());
  while (true) {
    const CurvatureFit fit = curvature_lp(points, gradient, subset);
    std::vector<std::pair<double, std::size_t>> violated;
    double worst = 0.0;
    const double tolerance = 1e-9 * std::max({fit.residual, g_max, 1e-300});
    for (std::size_t i = 0; i < n; ++i) {
      const double r = residual_at(points[i], gradient[i], fit.curvature);
      worst = std::max(worst, r);
      if (r > fit.residual + tolerance) violated.emplace_back(r, i);
    }
    if (violated.empty()) return {fit.curvature, std::max(fit.residual, worst)};
    // add the worst violated samples (at most kCurvatureSubset)
    std::stable_sort(violated.begin(), violated.end(),
                     [](const auto& x, const auto& y) { return x.first > y.first; });
    if (violated.size() > kCurvatureSubset) violated.resize(kCurvatureSubset);
    const std::size_t before = subset.size();
    for (const auto& v : violated) subset.push_back(v.second);
    std::sort(subset.begin(), subset.end());
    subset.erase(std::unique(subset.begin(), subset.end()), subset.end());
    // every violated sample is in the subset: the violation is the solver's accuracy (#86 there)
    if (subset.size() == before) return {fit.curvature, std::max(fit.residual, worst)};
  }
}

std::string_view method_name(Method m) noexcept {
  switch (m) {
    case Method::Lpia:
      return "lpia";
    case Method::Rigorous:
      return "rigorous";
    case Method::Geometric:
      return "geometric";
    case Method::Sft:
      return "sft";
    case Method::Fft:
      return "fft";
    case Method::Mixed:
      return "mixed";
    case Method::Debye:
      return "debye";
    case Method::RayleighSommerfeld:
      return "rayleigh_sommerfeld";
  }
  return "fft";
}

Selection select_method(const Situation& s, double tolerance) {
  if (!std::isfinite(tolerance) || tolerance <= 0.0) {
    throw std::invalid_argument("select_method: tolerance must be finite and > 0");
  }
  const double eps = tolerance;
  // Fieldtracing `select_method`, table tab:selection, rules in this order
  if (s.interface) {
    const double ratio = s.wavelength_mm / s.curvature_radius_mm;
    if (ratio <= eps) return {Method::Lpia, "interface: lambda/R_c = " + number(ratio) + " <= eps"};
    return {Method::Rigorous,
            "interface: lambda/R_c = " + number(ratio) + " > eps, LPIA not valid"};
  }
  if (s.fresnel_max <= 1.0) {
    return {Method::Fft, "weakly curved: F_max = " + number(s.fresnel_max) + " <= 1"};
  }
  if (s.fresnel_min <= 1.0) {
    if (s.fresnel_max >= 1.0 / eps) {
      return {Method::Mixed, "mixed: F_min = " + number(s.fresnel_min) +
                                 " <= 1, F_max = " + number(s.fresnel_max)};
    }
    return {Method::Fft, "weakly curved overall: F_min = " + number(s.fresnel_min) + " <= 1"};
  }
  if (s.target_fresnel * eps < 1.0) {
    const double err = debye_error(s.fresnel_number);
    const std::string where = "target near a caustic (F_target = " + number(s.target_fresnel) +
                              "); Debye error 1.5/N_F = " + number(err);
    if (err <= eps) return {Method::Debye, where + " <= eps"};
    return {Method::RayleighSommerfeld, where + " > eps"};
  }
  if (1.0 / s.fresnel_min <= eps && s.edge_ratio <= eps) {
    return {Method::Geometric,
            "strongly curved, away from edges: 1/F_min = " + number(1.0 / s.fresnel_min) +
                ", edge ratio " + number(s.edge_ratio) + " <= eps"};
  }
  if (s.fft_samples <= s.sft_samples) {
    return {Method::Fft, "direct FFT cheaper: " + number(s.fft_samples) +
                             " <= " + number(s.sft_samples) + " samples per direction"};
  }
  return {Method::Sft, "strongly curved near edges or F_min = " + number(s.fresnel_min) +
                           " < 1/eps (edge ratio " + number(s.edge_ratio) + "); SFT " +
                           number(s.sft_samples) + " vs FFT " + number(s.fft_samples) +
                           " samples per direction"};
}

}  // namespace rtt::field
