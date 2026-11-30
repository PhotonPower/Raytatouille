// Gauss-Legendre quadrature (#468; moved from rtt-trace, #168). Source: NIST DLMF, Sec. 3.5(v),
// Eqs. (3.5.20_1) (exact for degree <= 2n - 1), (3.5.21), Table 3.5.1 (docs/quellen.md).

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "rtt/math/quadrature.hpp"

using rtt::math::gauss_legendre;
using rtt::math::GaussLegendre;
using rtt::math::kGaussLegendreMaxNodes;

TEST_CASE("gauss_legendre: nodes and weights of DLMF Table 3.5.1 (5 points)", "[quadrature]") {
  // The table has 15 decimals (rounding <= 5e-16).
  const GaussLegendre g = gauss_legendre(5);
  REQUIRE(g.x.size() == 5);
  REQUIRE(g.w.size() == 5);
  const std::array<double, 5> x{-0.906179845938664, -0.538469310105683, 0.0, 0.538469310105683,
                                0.906179845938664};
  const std::array<double, 5> w{0.236926885056189, 0.478628670499366, 0.568888888888889,
                                0.478628670499366, 0.236926885056189};
  for (std::size_t k = 0; k < 5; ++k) {
    INFO("node " << k);
    CHECK(std::abs(g.x[k] - x[k]) <= 1e-15);
    CHECK(std::abs(g.w[k] - w[k]) <= 1e-15);
  }
}

TEST_CASE("gauss_legendre: exact for x^p, p <= 2n - 1, symmetric, ascending", "[quadrature]") {
  // \int_{-1}^{1} x^p dx = 2 / (p + 1) for even p, 0 for odd p (Eq. (3.5.20_1)).
  for (const int n : {1, 2, 3, 7, 20}) {
    const GaussLegendre g = gauss_legendre(n);
    const auto size = static_cast<std::size_t>(n);
    REQUIRE(g.x.size() == size);
    for (std::size_t k = 0; k < size; ++k) {
      CHECK(g.x[k] == -g.x[size - 1 - k]);
      CHECK(g.w[k] == g.w[size - 1 - k]);
      CHECK(g.w[k] > 0.0);
      if (k > 0) CHECK(g.x[k] > g.x[k - 1]);
    }
    for (int p = 0; p <= 2 * n - 1; ++p) {
      INFO("n " << n << " p " << p);
      double sum = 0.0;
      for (std::size_t k = 0; k < size; ++k) sum += g.w[k] * std::pow(g.x[k], p);
      const double exact = p % 2 == 0 ? 2.0 / (p + 1) : 0.0;
      CHECK(std::abs(sum - exact) <= 1e-14);
    }
  }
}

TEST_CASE("gauss_legendre: the largest n still integrates, and the input range", "[quadrature]") {
  const GaussLegendre g = gauss_legendre(kGaussLegendreMaxNodes);
  double sum = 0.0;
  double second = 0.0;
  for (std::size_t k = 0; k < g.x.size(); ++k) {
    sum += g.w[k];
    second += g.w[k] * g.x[k] * g.x[k];
  }
  CHECK(std::abs(sum - 2.0) <= 1e-12);
  CHECK(std::abs(second - 2.0 / 3.0) <= 1e-12);
  CHECK_THROWS_AS(gauss_legendre(0), std::invalid_argument);
  CHECK_THROWS_AS(gauss_legendre(-1), std::invalid_argument);
  CHECK_THROWS_AS(gauss_legendre(kGaussLegendreMaxNodes + 1), std::invalid_argument);
}
