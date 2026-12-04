#include "rtt/nonseq/scatter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <variant>
#include <vector>

#include "rtt/math/quadrature.hpp"

namespace rtt::nonseq {

namespace {

constexpr double kPi = std::numbers::pi;

/// Cells of the grid about r = 0 and in the band [1 - b0, 1 + b0] (Nachtrag PR 3).
constexpr std::size_t kCoreCells = 256;
constexpr std::size_t kBandCells = 128;

/// Width scale w0 of a model in direction cosines: sigma for Gauss, B^(1/g) for ABg with g > 0
/// (where f has fallen to half), 1 otherwise; at least 1e-9.
double width(const model::ScatterModel& m) noexcept {
  double w = 1.0;
  if (const auto* gauss = std::get_if<model::GaussScatter>(&m)) {
    w = gauss->sigma;
  } else if (const auto* abg = std::get_if<model::AbgScatter>(&m)) {
    if (abg->g > 0.0) w = std::pow(abg->b, 1.0 / abg->g);
  }
  return std::max(w, 1e-9);
}

}  // namespace

double scatter_bsdf(const model::ScatterModel& m, double r) noexcept {
  if (const auto* lambert = std::get_if<model::LambertScatter>(&m)) return lambert->rho / kPi;
  if (const auto* gauss = std::get_if<model::GaussScatter>(&m)) {
    const double s2 = gauss->sigma * gauss->sigma;
    return gauss->tis / (kPi * s2) * std::exp(-r * r / s2);
  }
  if (const auto* abg = std::get_if<model::AbgScatter>(&m)) {
    return abg->a / (abg->b + std::pow(r, abg->g));
  }
  return 0.0;
}

double arc_angle(double r, double b0) noexcept {
  if (r <= 1.0 - b0) return 2.0 * kPi;
  if (r >= 1.0 + b0) return 0.0;
  // |beta_0 + r (cos psi, sin psi)|^2 = b0^2 + r^2 + 2 b0 r cos psi <= 1 for cos psi <= c with
  // c = (1 - b0^2 - r^2) / (2 b0 r): the arc psi in [arccos c, 2 pi - arccos c], of length
  // 2 pi - 2 arccos c = 2 arccos(-c).
  const double c = (r * r + b0 * b0 - 1.0) / (2.0 * r * b0);
  return 2.0 * std::acos(std::clamp(c, -1.0, 1.0));
}

RadialScatter::RadialScatter(const model::ScatterModel& m, double b0) {
  if (!std::holds_alternative<model::GaussScatter>(m) &&
      !std::holds_alternative<model::AbgScatter>(m)) {
    throw std::invalid_argument("RadialScatter: only the models gauss and abg");
  }
  b0_ = std::clamp(b0, 0.0, 1.0 - 1e-12);
  const double r_max = 1.0 + b0_;
  const double inner = 1.0 - b0_;  // Delta phi = 2 pi below
  const double w0 = width(m);
  // Nodes about 0: w0 sinh(x asinh(r_max / w0)), x uniform in [0, 1].
  edges_.reserve(kCoreCells + kBandCells + 2);
  const double span = std::asinh(r_max / w0);
  for (std::size_t k = 0; k <= kCoreCells; ++k) {
    edges_.push_back(w0 * std::sinh(span * static_cast<double>(k) / kCoreCells));
  }
  edges_.back() = r_max;
  // The band where Delta phi falls from 2 pi to 0, clustered at both ends (square-root ends).
  if (b0_ > 0.0) {
    for (std::size_t k = 0; k <= kBandCells; ++k) {
      const double t = 0.5 * (1.0 - std::cos(kPi * static_cast<double>(k) / kBandCells));
      edges_.push_back(inner + (r_max - inner) * t);
    }
    std::sort(edges_.begin(), edges_.end());
    edges_.erase(std::unique(edges_.begin(), edges_.end()), edges_.end());
  }
  // Masses per cell: four-point Gauss-Legendre of f(r) r Delta phi(r) (NIST DLMF, Eq. (3.5.21)).
  static const math::GaussLegendre gl = math::gauss_legendre(4);
  density_.reserve(edges_.size());
  for (const double r : edges_) density_.push_back(scatter_bsdf(m, r) * r * arc_angle(r, b0_));
  cdf_.reserve(edges_.size() - 1);
  double sum = 0.0;
  for (std::size_t k = 0; k + 1 < edges_.size(); ++k) {
    const double a = edges_[k];
    const double h = edges_[k + 1] - a;
    double cell = 0.0;
    for (std::size_t q = 0; q < gl.x.size(); ++q) {
      const double r = a + 0.5 * h * (gl.x[q] + 1.0);
      cell += gl.w[q] * scatter_bsdf(m, r) * r * arc_angle(r, b0_);
    }
    sum += 0.5 * h * cell;
    cdf_.push_back(sum);
  }
  tis_ = sum;
}

std::array<double, 2> RadialScatter::sample(const std::array<double, 2>& beta0,
                                            double u1,
                                            double u2) const noexcept {
  if (!(tis_ > 0.0)) return beta0;
  // The cell: the first with cdf > u1 tis.
  const double target = u1 * tis_;
  const auto it = std::upper_bound(cdf_.begin(), cdf_.end(), target);
  const std::size_t k = std::min<std::size_t>(it - cdf_.begin(), cdf_.size() - 1);
  const double lo = k == 0 ? 0.0 : cdf_[k - 1];
  const double mass = cdf_[k] - lo;
  const double t = mass > 0.0 ? std::clamp((target - lo) / mass, 0.0, 1.0) : 0.5;
  // r in the cell with a density linear between g_a = f(r_a) r_a Delta phi(r_a) and g_b: the
  // root of g_a x + (g_b - g_a) x^2 / 2 = t (g_a + g_b) / 2 for x = (r - r_a) / h in [0, 1].
  const double ra = edges_[k];
  const double h = edges_[k + 1] - ra;
  const double ga = density_[k];
  const double gb = density_[k + 1];
  double x = t;
  const double d = gb - ga;
  if (std::abs(d) > 1e-12 * (ga + gb) && ga + gb > 0.0) {
    // x = (-g_a + sqrt(g_a^2 + d t (g_a + g_b))) / d, written without cancellation; the
    // denominator is 0 only for g_a = 0 and t = 0 (the first cell, u1 = 0), where x = 0.
    const double den = ga + std::sqrt(ga * ga + d * t * (ga + gb));
    x = den > 0.0 ? t * (ga + gb) / den : 0.0;
  }
  const double r = ra + h * std::clamp(x, 0.0, 1.0);
  // The angle on the arc inside the unit circle, centred on the direction towards the origin
  // (psi = pi from the direction of beta_0).
  const double arc = arc_angle(r, b0_);
  const double psi = kPi + (u2 - 0.5) * arc;
  double ex = 1.0;
  double ey = 0.0;
  if (b0_ > 0.0) {
    const double n = std::hypot(beta0[0], beta0[1]);
    ex = beta0[0] / n;
    ey = beta0[1] / n;
  }
  const double c = std::cos(psi);
  const double s = std::sin(psi);
  std::array<double, 2> p{beta0[0] + r * (c * ex - s * ey), beta0[1] + r * (c * ey + s * ex)};
  // Rounding may leave the point a hair outside the circle.
  const double norm2 = p[0] * p[0] + p[1] * p[1];
  if (norm2 >= 1.0) {
    const double f = (1.0 - 1e-15) / std::sqrt(norm2);
    p = {p[0] * f, p[1] * f};
  }
  return p;
}

}  // namespace rtt::nonseq
