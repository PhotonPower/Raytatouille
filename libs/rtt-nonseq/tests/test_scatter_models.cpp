// The scattering distributions Gauss and ABg (ADR 0060, point 2; #459 PR 3): acceptance cases 2
// and 3 of point 8 on the level of RadialScatter: TIS at normal incidence against closed forms,
// TIS(theta_i) against an independent quadrature over the unit circle, the samples against the
// histogram of f (also at grazing incidence) and the second moments of Gauss.

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "rtt/math/philox.hpp"
#include "rtt/model/surface.hpp"
#include "rtt/nonseq/scatter.hpp"

using rtt::model::AbgScatter;
using rtt::model::GaussScatter;
using rtt::model::ScatterModel;
using rtt::nonseq::arc_angle;
using rtt::nonseq::RadialScatter;
using rtt::nonseq::scatter_bsdf;

namespace {

constexpr double kPi = std::numbers::pi;

/// TIS at normal incidence of ABg in closed form (Freniere 2012, table "ABg Total Scatter";
/// TS = 2 pi A integral_0^1 beta / (B + beta^g) d beta): g = 0: pi A / (B + 1); g = 1:
/// 2 pi A (1 - B ln((B + 1) / B)); g = 2: pi A ln((B + 1) / B); g = 3 with alpha = B^(1/3):
/// 2 pi A (1 / (3 alpha)) [(1/2) ln((1 - alpha + alpha^2) / (1 + alpha)^2)
/// + sqrt(3) (atan((2 - alpha) / (alpha sqrt(3))) + pi / 6)]. The last form is derived here by
/// partial fractions, x / (x^3 + a^3) = (1 / (3 a)) [-1 / (x + a) + (x + a) / (x^2 - a x + a^2)],
/// and agrees with Freniere's (atan(-alpha / (alpha sqrt 3)) = -pi / 6).
double abg_closed(double a, double b, int g) {
  switch (g) {
    case 0:
      return kPi * a / (b + 1.0);
    case 1:
      return 2.0 * kPi * a * (1.0 - b * std::log((b + 1.0) / b));
    case 2:
      return kPi * a * std::log((b + 1.0) / b);
    default: {
      const double al = std::cbrt(b);
      const double s3 = std::sqrt(3.0);
      const double i = (0.5 * std::log((1.0 - al + al * al) / ((1.0 + al) * (1.0 + al))) +
                        s3 * (std::atan((2.0 - al) / (al * s3)) + kPi / 6.0)) /
                       (3.0 * al);
      return 2.0 * kPi * a * i;
    }
  }
}

/// Independent quadrature of f(|beta - beta_0|) over the unit circle: midpoint rule in polar
/// coordinates about the origin (not about beta_0), n x n cells.
double disc_integral(const ScatterModel& m, double b0, int n) {
  double sum = 0.0;
  const double dr = 1.0 / n;
  const double dphi = 2.0 * kPi / n;
  for (int i = 0; i < n; ++i) {
    const double rho = (i + 0.5) * dr;
    for (int j = 0; j < n; ++j) {
      const double phi = (j + 0.5) * dphi;
      const double x = rho * std::cos(phi) - b0;
      const double y = rho * std::sin(phi);
      sum += scatter_bsdf(m, std::hypot(x, y)) * rho;
    }
  }
  return sum * dr * dphi;
}

/// Uniform numbers in [0, 1) from Philox-4x32-10 with a fixed key, the same stream on every
/// platform (rtt/math/philox.hpp).
struct Uniform {
  std::uint32_t n = 0;
  double operator()() {
    const auto w = rtt::math::philox4x32_10({n++, 0, 0, 0}, {20261204, 459});
    return rtt::math::uniform53(w[0], w[1]);
  }
};

}  // namespace

TEST_CASE("ADR 0060, case 2: ABg TIS at normal incidence against Freniere's closed forms",
          "[nonseq][scatter][acceptance]") {
  for (const int g : {0, 1, 2, 3}) {
    for (const double b : {1e-4, 1e-2, 0.5, 2.0}) {
      INFO("g " << g << ", B " << b);
      const double a = 0.01;
      const RadialScatter rs(ScatterModel{AbgScatter{a, b, static_cast<double>(g)}}, 0.0);
      const double expected = abg_closed(a, b, g);
      CHECK(std::abs(rs.tis() - expected) <= 1e-9 * expected);
    }
  }
}

TEST_CASE("ADR 0060, case 3: Gauss TIS at normal incidence is tis (1 - exp(-1 / sigma^2))",
          "[nonseq][scatter][acceptance]") {
  // integral_0^1 (T / (pi s^2)) exp(-r^2 / s^2) 2 pi r dr = T (1 - exp(-1 / s^2)).
  for (const double sigma : {0.01, 0.1, 0.5, 1.0, 3.0}) {
    INFO("sigma " << sigma);
    const RadialScatter rs(ScatterModel{GaussScatter{0.3, sigma}}, 0.0);
    const double expected = 0.3 * -std::expm1(-1.0 / (sigma * sigma));
    CHECK(std::abs(rs.tis() - expected) <= 1e-9 * expected);
  }
}

TEST_CASE("ADR 0060, cases 2 and 3: TIS(theta_i) against an independent quadrature",
          "[nonseq][scatter][acceptance]") {
  // At oblique and grazing incidence part of f lies outside the unit circle, and TIS falls
  // (decision "Integral je theta_i", no renormalisation). The reference integrates in polar
  // coordinates about the origin with 1000 x 1000 cells.
  for (const ScatterModel& m :
       {ScatterModel{AbgScatter{0.02, 0.01, 2.0}}, ScatterModel{AbgScatter{0.002, 0.05, 1.5}},
        ScatterModel{GaussScatter{0.4, 0.2}}}) {
    const double normal = RadialScatter(m, 0.0).tis();
    for (const double b0 : {0.0, 0.3, 0.7, 0.95, 0.999}) {
      INFO("b0 " << b0);
      const RadialScatter rs(m, b0);
      const double expected = disc_integral(m, b0, 1000);
      CHECK(std::abs(rs.tis() - expected) <= 2e-5 * expected);
      if (b0 >= 0.95) CHECK(rs.tis() < 0.9 * normal);  // guard: TIS falls at grazing incidence
    }
  }
}

TEST_CASE("ADR 0060, case 2: samples follow the histogram of f, also at grazing incidence",
          "[nonseq][scatter][acceptance]") {
  // 1.5 10^5 points in 16 x 16 bins over [-1, 1]^2 against N integral_bin f / TIS (32 x 32
  // midpoints per bin, only those inside the unit circle); binomial 4 sigma per bin, plus 1e-3 of
  // the expected count for the midpoints at the rim of the circle. Sizes kept small for the
  // sanitizer build of the CI.
  constexpr int kBins = 16;
  constexpr std::size_t kCells = std::size_t{kBins} * kBins;
  constexpr int kSub = 32;
  constexpr std::uint64_t kN = 150000;
  for (const ScatterModel& m :
       {ScatterModel{AbgScatter{0.02, 0.01, 2.0}}, ScatterModel{GaussScatter{0.4, 0.25}}}) {
    for (const double b0 : {0.0, 0.5, 0.95}) {
      INFO("b0 " << b0);
      // beta_0 along a skew direction, so that the frame of the arc is tested
      const std::array<double, 2> beta0{b0 * 0.6, b0 * -0.8};
      const RadialScatter rs(m, b0);
      std::vector<double> expected(kCells, 0.0);
      const double h = 2.0 / kBins;
      const double hs = h / kSub;
      for (int bx = 0; bx < kBins; ++bx) {
        for (int by = 0; by < kBins; ++by) {
          double sum = 0.0;
          for (int i = 0; i < kSub; ++i) {
            for (int j = 0; j < kSub; ++j) {
              const double x = -1.0 + bx * h + (i + 0.5) * hs;
              const double y = -1.0 + by * h + (j + 0.5) * hs;
              if (x * x + y * y >= 1.0) continue;
              sum += scatter_bsdf(m, std::hypot(x - beta0[0], y - beta0[1]));
            }
          }
          expected[by * kBins + bx] = sum * hs * hs / rs.tis();
        }
      }
      std::vector<std::uint64_t> counts(kCells, 0);
      std::uint64_t outside = 0;
      Uniform u;
      for (std::uint64_t n = 0; n < kN; ++n) {
        const double u1 = u();
        const double u2 = u();
        const std::array<double, 2> p = rs.sample(beta0, u1, u2);
        if (!(p[0] * p[0] + p[1] * p[1] < 1.0)) ++outside;
        const auto bin = [&](double v) {
          return std::min(kBins - 1, static_cast<int>(std::floor((v + 1.0) / h)));
        };
        ++counts[bin(p[1]) * kBins + bin(p[0])];
      }
      CHECK(outside == 0);  // every sample is a real direction
      double total = 0.0;
      for (std::size_t k = 0; k < counts.size(); ++k) {
        INFO("bin " << k);
        const double mean = expected[k] * kN;
        total += expected[k];
        const double sigma = std::sqrt(mean * (1.0 - expected[k]));
        CHECK(std::abs(static_cast<double>(counts[k]) - mean) < 4.0 * sigma + 1e-3 * mean + 1.0);
      }
      CHECK(std::abs(total - 1.0) < 2e-3);  // the reference covers the mass of the grid
    }
  }
}

TEST_CASE("ADR 0060, case 3: Gauss second moment against the model width",
          "[nonseq][scatter][acceptance]") {
  // At normal incidence r = |beta| has the density proportional to exp(-r^2 / s^2) r on [0, 1]:
  // E[r^2] = s^2 (1 - (1 + 1 / s^2) e^(-1 / s^2)) / (1 - e^(-1 / s^2)) (integration by parts),
  // s^2 for a narrow model. 4 sigma of the sample mean of r^2. The mean of beta - beta_0 at
  // b0 = 0.3 is checked to vanish along the axis perpendicular to beta_0 (symmetry of the arc).
  constexpr std::uint64_t kN = 150000;
  for (const double s : {0.05, 0.3, 0.8}) {
    INFO("sigma " << s);
    const RadialScatter rs(ScatterModel{GaussScatter{0.5, s}}, 0.0);
    Uniform u;
    double m1 = 0.0;
    double m2 = 0.0;
    for (std::uint64_t n = 0; n < kN; ++n) {
      const double u1 = u();
      const double u2 = u();
      const auto p = rs.sample({0.0, 0.0}, u1, u2);
      const double r2 = p[0] * p[0] + p[1] * p[1];
      m1 += r2;
      m2 += r2 * r2;
    }
    const double mean = m1 / kN;
    const double sd = std::sqrt((m2 / kN - mean * mean) / kN);
    const double e = std::exp(-1.0 / (s * s));
    const double expected = s * s * (1.0 - (1.0 + 1.0 / (s * s)) * e) / (1.0 - e);
    CHECK(std::abs(mean - expected) < 4.0 * sd);
  }
  const RadialScatter rs(ScatterModel{GaussScatter{0.5, 0.2}}, 0.3);
  Uniform u;
  double perp = 0.0;
  double perp2 = 0.0;
  for (std::uint64_t n = 0; n < kN; ++n) {
    const double u1 = u();
    const double u2 = u();
    const auto p = rs.sample({0.3, 0.0}, u1, u2);
    perp += p[1];
    perp2 += p[1] * p[1];
  }
  const double mean = perp / kN;
  CHECK(std::abs(mean) < 4.0 * std::sqrt((perp2 / kN - mean * mean) / kN));
}

TEST_CASE("arc_angle and the model checks of RadialScatter", "[nonseq][scatter]") {
  CHECK(arc_angle(0.2, 0.5) == 2.0 * kPi);
  CHECK(arc_angle(1.6, 0.5) == 0.0);
  // r = 1 about beta_0 = (0.5, 0): inside for cos psi <= (1 - b0^2 - r^2) / (2 b0 r) = -1/4, an
  // arc of 2 pi - 2 arccos(-1/4) = 2 arccos(1/4).
  CHECK(std::abs(arc_angle(1.0, 0.5) - 2.0 * std::acos(0.25)) < 1e-15);
  CHECK_THROWS_AS(RadialScatter(ScatterModel{rtt::model::LambertScatter{0.5}}, 0.0),
                  std::invalid_argument);
  const RadialScatter zero(ScatterModel{AbgScatter{0.0, 1.0, 2.0}}, 0.4);
  CHECK(zero.tis() == 0.0);
  // u1 = 0 (uniform53 can return exactly 0): the first cell starts at r = 0 with density 0; the
  // point is beta_0 itself, finite and inside the circle (review of PR 3).
  for (const double b0 : {0.0, 0.5}) {
    const RadialScatter rs(ScatterModel{GaussScatter{0.4, 0.2}}, b0);
    const auto p = rs.sample({b0, 0.0}, 0.0, 0.3);
    CHECK(std::isfinite(p[0]));
    CHECK(std::isfinite(p[1]));
    CHECK(p[0] * p[0] + p[1] * p[1] < 1.0);
    CHECK(std::abs(p[0] - b0) < 1e-12);
  }
}
