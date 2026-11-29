// Bessel functions J0, J1 (#373) and J2 (#285) (rtt/math/bessel.hpp) against the power series of
// NIST DLMF, Version 1.2.8, Eq. (10.2.2): J_nu(x) = (x/2)^nu sum_k (-1)^k (x^2/4)^k / (k!
// Gamma(nu+k+1)).

#include <catch2/catch_test_macros.hpp>
#include <cmath>

#include "rtt/math/bessel.hpp"

namespace {

// Partial sum of (10.2.2) for integer nu = 0, 1; 60 terms leave a remainder far below 1e-16 for
// x <= 6. Its rounding error is below 1e-15 absolute here (checked against exact rational
// arithmetic: at most 5.3e-16, J1 at x = 6). The bound 1e-13 leaves room for the library
// (libstdc++ evaluates small x as exp(nu log(x/2) - lgamma(nu + 1)) times a series, a few ulp).
double series_j(int nu, double x) {
  const double q = 0.25 * x * x;
  double term = nu == 0 ? 1.0 : 0.5 * x;  // k = 0: (x/2)^nu / Gamma(nu + 1)
  double sum = term;
  for (int k = 1; k < 60; ++k) {
    term *= -q / (static_cast<double>(k) * static_cast<double>(k + nu));
    sum += term;
  }
  return sum;
}

}  // namespace

TEST_CASE("bessel_j0 and bessel_j1 at the origin", "[bessel]") {
  REQUIRE(rtt::math::bessel_j0(0.0) == 1.0);
  REQUIRE(rtt::math::bessel_j1(0.0) == 0.0);
}

TEST_CASE("bessel_j0 and bessel_j1 follow the power series (DLMF 10.2.2)", "[bessel]") {
  for (const double x :
       {1e-3, 0.1, 0.5, 1.0, 2.0, 2.404825557695773, 3.0, 3.831705970207512, 5.0, 6.0}) {
    CAPTURE(x);
    REQUIRE(std::abs(rtt::math::bessel_j0(x) - series_j(0, x)) <= 1e-13);
    REQUIRE(std::abs(rtt::math::bessel_j1(x) - series_j(1, x)) <= 1e-13);
  }
}

namespace {

// Partial sum of (10.2.2) for nu = 2 (#285): k = 0 term (x/2)^2 / Gamma(3) = x^2 / 8, then the
// same ratio as series_j. For x <= 6 the largest term is smaller than for nu = 1 (about 15.2
// against 20.3 at x = 6), so the rounding stays below about 1e-14 (measured 1.0e-15) and the
// remainder after 60 terms is negligible.
double series_j2(double x) {
  const double q = 0.25 * x * x;
  double term = x * x / 8.0;
  double sum = term;
  for (int k = 1; k < 60; ++k) {
    term *= -q / (static_cast<double>(k) * static_cast<double>(k + 2));
    sum += term;
  }
  return sum;
}

}  // namespace

TEST_CASE("bessel_j2 at the origin and against the power series (DLMF 10.2.2)", "[bessel]") {
  REQUIRE(rtt::math::bessel_j2(0.0) == 0.0);
  // 5.135622301840683: the first zero j_{2,1} of J2, as the zeros in the list above.
  for (const double x : {1e-3, 0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 5.135622301840683, 6.0}) {
    CAPTURE(x);
    REQUIRE(std::abs(rtt::math::bessel_j2(x) - series_j2(x)) <= 1e-13);
  }
  // Content guard: at x = 1e-6, J2 = x^2/8 (1 - x^2/12 + ...) relative to 1e-12 (the platform
  // functions: about 8e-14); the recurrence (2/x) J1 - J0 cancels there and misses by about 1e-3.
  const double tiny = 1e-6;
  REQUIRE(std::abs(rtt::math::bessel_j2(tiny) / (tiny * tiny / 8.0) - 1.0) <= 1e-12);
}

TEST_CASE("bessel_j2 satisfies the recurrence J0 + J2 = (2/x) J1 (DLMF 10.6.1)", "[bessel]") {
  // DLMF (10.6.1) with nu = 1: C_0(z) + C_2(z) = (2/z) C_1(z), C = J. Checked away from small x,
  // where the test would be insensitive to J2 (J2 ~ x^2/8); the bound covers a few ulp of each
  // library value. Where jn(2, x) is itself this forward recurrence for x >= 2 (FreeBSD msun,
  // possibly the macOS libm), the check is nearly tautological; the series test above is the
  // independent one.
  for (const double x : {2.0, 7.5, 10.0, 20.0, 35.0}) {
    CAPTURE(x);
    const double lhs = rtt::math::bessel_j0(x) + rtt::math::bessel_j2(x);
    const double rhs = 2.0 / x * rtt::math::bessel_j1(x);
    REQUIRE(std::abs(lhs - rhs) <= 1e-14);
  }
}
