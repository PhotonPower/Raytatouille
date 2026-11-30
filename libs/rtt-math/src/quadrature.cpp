#include "rtt/math/quadrature.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rtt::math {

// Algorithm and sources: quadrature.hpp (moved unchanged from rtt-trace sources.cpp, #468).
GaussLegendre gauss_legendre(int n) {
  if (n < 1 || n > kGaussLegendreMaxNodes) {
    throw std::invalid_argument("gauss_legendre: n must lie in [1, " +
                                std::to_string(kGaussLegendreMaxNodes) + "]");
  }
  const auto beta = [](int m) { return static_cast<double>(m) * m / (4.0 * m * m - 1.0); };
  // p_n(x) and p_n'(x) from the recurrence.
  const auto monic = [&](double x) {
    double p_prev = 0.0;
    double p = 1.0;
    double d_prev = 0.0;
    double d = 0.0;
    for (int m = 0; m < n; ++m) {
      const double b = m > 0 ? beta(m) : 0.0;
      const double p_next = x * p - b * p_prev;
      const double d_next = p + x * d - b * d_prev;
      p_prev = p;
      p = p_next;
      d_prev = d;
      d = d_next;
    }
    return std::pair{p, d};
  };
  // 1 / sum_{m < n} p_m(x)^2 / h_m.
  const auto weight = [&](double x) {
    double p_prev = 0.0;
    double p = 1.0;
    double h = 2.0;
    double sum = 0.0;
    for (int m = 0; m < n; ++m) {
      sum += p * p / h;
      const double b = m > 0 ? beta(m) : 0.0;
      const double p_next = x * p - b * p_prev;
      p_prev = p;
      p = p_next;
      h *= beta(m + 1);
    }
    return 1.0 / sum;
  };
  GaussLegendre g;
  g.x.assign(static_cast<std::size_t>(n), 0.0);
  g.w.assign(static_cast<std::size_t>(n), 0.0);
  for (int k = 0; k < n / 2; ++k) {
    double x = -std::cos(std::numbers::pi * (k + 0.75) / (n + 0.5));
    for (int i = 0; i < 100; ++i) {
      const auto [p, d] = monic(x);
      const double dx = p / d;
      x -= dx;
      if (std::abs(dx) <= 2.0 * std::numeric_limits<double>::epsilon()) break;
    }
    const auto lo = static_cast<std::size_t>(k);
    const auto hi = static_cast<std::size_t>(n - 1 - k);
    g.x[lo] = x;
    g.x[hi] = -x;
    g.w[lo] = weight(x);
    g.w[hi] = g.w[lo];
  }
  if (n % 2 == 1) g.w[static_cast<std::size_t>(n / 2)] = weight(0.0);
  return g;
}

}  // namespace rtt::math
