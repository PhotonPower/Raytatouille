#include "rtt/nonseq/scatter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>
#include <stdexcept>
#include <utility>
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

BsdfSampler::BsdfSampler(const compile::CompiledBsdf& table, std::size_t wavelength)
    : table_(&table), wavelength_(wavelength) {
  const std::size_t n = table.cells;
  const std::size_t incidences = table.phi_count() * table.theta_i.size();
  const std::vector<double>& v = table.values.at(wavelength);
  row_cdf_.assign(incidences * n, 0.0);
  column_cdf_.assign(incidences * n * n, 0.0);
  inside_.resize(n * n);
  const double h = 2.0 / static_cast<double>(n);
  for (std::size_t q = 0; q < n * n; ++q) {
    if (!(table.area[q] > 0.0) || !(table.area[q] < h * h)) continue;
    const auto r = static_cast<std::uint32_t>(q / n);
    const auto c = static_cast<std::uint32_t>(q % n);
    const std::uint32_t m = compile::kBsdfRimSubcells;
    for (std::uint32_t sr = 0; sr < m; ++sr) {
      for (std::uint32_t sc = 0; sc < m; ++sc) {
        if (compile::bsdf_subcell_inside(table.cells, r, c, sr, sc, table.radius))
          inside_[q].push_back(sr * m + sc);
      }
    }
  }
  for (std::size_t k = 0; k < incidences; ++k) {
    double rows = 0.0;
    for (std::size_t r = 0; r < n; ++r) {
      double cols = 0.0;
      for (std::size_t c = 0; c < n; ++c) {
        const std::size_t q = r * n + c;
        cols += v[k * n * n + q] * table.area[q];
        column_cdf_[(k * n + r) * n + c] = cols;
      }
      rows += cols;
      row_cdf_[k * n + r] = rows;
    }
  }
}

double BsdfSampler::tis(std::size_t incidence) const noexcept {
  return table_->tis[wavelength_][incidence];
}

BsdfSampler::Mix BsdfSampler::mix(double theta, double phi) const noexcept {
  // weights along one axis: (index, weight) of the bracketing grid points
  const auto bracket = [](const std::vector<double>& grid, double x) {
    std::array<std::pair<std::size_t, double>, 2> out{std::pair{std::size_t{0}, 1.0},
                                                      std::pair{std::size_t{0}, 0.0}};
    if (grid.size() == 1 || x <= grid.front()) return out;
    if (x >= grid.back()) {
      out[0] = {grid.size() - 1, 1.0};
      return out;
    }
    const auto k =
        static_cast<std::size_t>(std::upper_bound(grid.begin(), grid.end(), x) - grid.begin()) - 1;
    const double t = (x - grid[k]) / (grid[k + 1] - grid[k]);
    out[0] = {k, 1.0 - t};
    out[1] = {k + 1, t};
    return out;
  };
  const auto th = bracket(table_->theta_i, theta);
  std::array<std::pair<std::size_t, double>, 2> ph{std::pair{std::size_t{0}, 1.0},
                                                   std::pair{std::size_t{0}, 0.0}};
  const std::vector<double>& grid = table_->phi_i;
  if (grid.size() > 1) {
    // periodic over 2 pi: between the last and the first + 2 pi
    double x = std::fmod(phi, 2.0 * kPi);
    if (x < 0.0) x += 2.0 * kPi;
    const auto k =
        static_cast<std::size_t>(std::upper_bound(grid.begin(), grid.end(), x) - grid.begin());
    const std::size_t lo = k == 0 ? grid.size() - 1 : k - 1;
    const std::size_t hi = k == grid.size() ? 0 : k;
    const double x0 = k == 0 ? grid.back() - 2.0 * kPi : grid[lo];
    const double x1 = k == grid.size() ? grid.front() + 2.0 * kPi : grid[hi];
    const double t = (x - x0) / (x1 - x0);
    ph[0] = {lo, 1.0 - t};
    ph[1] = {hi, t};
  }
  Mix m;
  for (const auto& [p, wp] : ph) {
    for (const auto& [t, wt] : th) {
      if (!(wp * wt > 0.0)) continue;
      m.incidence[m.count] = p * table_->theta_i.size() + t;
      m.weight[m.count] = wp * wt;
      ++m.count;
    }
  }
  return m;
}

double BsdfSampler::value(std::size_t incidence, double a, double b) const noexcept {
  const std::uint32_t n = table_->cells;
  const double h = 2.0 / n;
  const auto cell = [&](double x) {
    return static_cast<std::uint32_t>(std::clamp(std::floor((x + 1.0) / h), 0.0, n - 1.0));
  };
  const std::uint32_t c = cell(a);
  const std::uint32_t r = cell(b);
  const std::size_t q = std::size_t{r} * n + c;
  const double area = table_->area[q];
  if (!(area > 0.0)) return 0.0;
  if (area < h * h) {  // rim cell: only its inside sub-cells
    const double hs = h / compile::kBsdfRimSubcells;
    const auto sub = [&](double x, std::uint32_t k) {
      return static_cast<std::uint32_t>(
          std::clamp(std::floor((x + 1.0 - k * h) / hs), 0.0, compile::kBsdfRimSubcells - 1.0));
    };
    if (!compile::bsdf_subcell_inside(n, r, c, sub(b, r), sub(a, c), table_->radius)) return 0.0;
  }
  return table_->values[wavelength_][incidence * n * n + q];
}

std::array<double, 2> BsdfSampler::sample(std::size_t incidence,
                                          double u1,
                                          double u2) const noexcept {
  const std::uint32_t n = table_->cells;
  const double h = 2.0 / n;
  const auto rows = std::span<const double>(row_cdf_).subspan(incidence * n, n);
  const double total = rows[n - 1];
  // row by the marginal, column by the conditional; the remainders place the point
  const double tr = u1 * total;
  const std::size_t r =
      std::min<std::size_t>(std::upper_bound(rows.begin(), rows.end(), tr) - rows.begin(), n - 1);
  const double r_lo = r == 0 ? 0.0 : rows[r - 1];
  const double r_mass = rows[r] - r_lo;
  const double fr = r_mass > 0.0 ? std::clamp((tr - r_lo) / r_mass, 0.0, 1.0) : 0.5;
  const auto cols = std::span<const double>(column_cdf_).subspan((incidence * n + r) * n, n);
  const double tc = u2 * cols[n - 1];
  const std::size_t c =
      std::min<std::size_t>(std::upper_bound(cols.begin(), cols.end(), tc) - cols.begin(), n - 1);
  const double c_lo = c == 0 ? 0.0 : cols[c - 1];
  const double c_mass = cols[c] - c_lo;
  const double fc = c_mass > 0.0 ? std::clamp((tc - c_lo) / c_mass, 0.0, 1.0) : 0.5;
  const std::size_t q = r * n + c;
  // a point inside the unit circle (see the header)
  const auto inside_circle = [](double a, double b) -> std::array<double, 2> {
    const double norm2 = a * a + b * b;
    if (norm2 < 1.0 - 1e-12) return {a, b};
    const double f = (1.0 - 1e-12) / std::sqrt(norm2);
    return {a * f, b * f};
  };
  const std::vector<std::uint32_t>& inside = inside_[q];
  if (!inside.empty()) {
    // rim cell: the k-th inside sub-cell (row-major) by fr, the position from the rest
    const std::uint32_t m = compile::kBsdfRimSubcells;
    {
      const double pos = fr * static_cast<double>(inside.size());
      const std::size_t k = std::min<std::size_t>(static_cast<std::size_t>(pos), inside.size() - 1);
      const double s1 = std::clamp(pos - static_cast<double>(k), 0.0, 1.0);
      const double hs = h / m;
      const std::uint32_t sr = inside[k] / m;
      const std::uint32_t sc = inside[k] % m;
      return inside_circle(-1.0 + static_cast<double>(c) * h + (sc + fc) * hs,
                           -1.0 + static_cast<double>(r) * h + (sr + s1) * hs);
    }
  }
  return inside_circle(-1.0 + (static_cast<double>(c) + fc) * h,
                       -1.0 + (static_cast<double>(r) + fr) * h);
}

}  // namespace rtt::nonseq
