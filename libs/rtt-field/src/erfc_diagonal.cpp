#include "erfc_diagonal.hpp"

#include <cmath>
#include <complex>
#include <limits>
#include <numbers>

namespace rtt::field::detail {

namespace {

using Complex = std::complex<double>;

constexpr double kSeriesLimit = 2.0;  // |u| up to which the Maclaurin series is used
constexpr int kFractionDepth = 40;    // levels of the continued fraction for |u| > kSeriesLimit
constexpr int kMaxTerms = 200;        // guard of the series; |u| <= 2 needs fewer than 60 terms

/// erf z by DLMF Eq. (7.6.1): (2/sqrt(pi)) sum (-1)^n z^(2n+1) / (n! (2n+1)); z2 = z^2.
Complex erf_series(Complex z, Complex z2) {
  Complex sum = 0.0;
  Complex term = z;  // (-1)^n z^(2n+1) / n!
  for (int n = 0; n < kMaxTerms; ++n) {
    const Complex c = term / static_cast<double>(2 * n + 1);
    sum += c;
    if (n > 3 && std::abs(c) <= 1e-17 * std::abs(sum)) break;
    term *= -z2 / static_cast<double>(n + 1);
  }
  return 2.0 / std::sqrt(std::numbers::pi) * sum;
}

/// erfc z for Re z > 0 by the continued fraction DLMF Eq. (7.9.2),
///   sqrt(pi) e^(z^2) erfc z = 2z / (2z^2 + 1 - 1*2 / (2z^2 + 5 - 3*4 / (2z^2 + 9 - ...))),
/// the m-th denominator 2z^2 + 4m - 3 and the numerator between levels m and m + 1 (2m - 1) 2m;
/// the tail beyond level kFractionDepth is replaced by its denominator. e_mz2 = exp(-z^2).
Complex erfc_fraction(Complex z, Complex z2, Complex e_mz2) {
  const Complex two_z2 = 2.0 * z2;
  Complex t = two_z2 + static_cast<double>(4 * kFractionDepth + 1);
  for (int m = kFractionDepth; m >= 1; --m) {
    t = two_z2 + static_cast<double>(4 * m - 3) - static_cast<double>((2 * m - 1) * (2 * m)) / t;
  }
  return 2.0 * z / t * e_mz2 / std::sqrt(std::numbers::pi);
}

}  // namespace

Complex erfc_diagonal(double u, double sign) noexcept {
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  if (!std::isfinite(u) || !(sign != 0.0) || !std::isfinite(sign)) return {kNaN, kNaN};
  const double s = sign > 0.0 ? 1.0 : -1.0;
  // z = exp(-i pi/4 s) u = (1 - i s) u / sqrt(2); z^2 = -i s u^2 exactly.
  const double r = u / std::numbers::sqrt2;
  const double u2 = u * u;
  if (std::abs(u) <= kSeriesLimit) {
    const Complex z(r, -s * r);
    return 1.0 - erf_series(z, Complex(0.0, -s * u2));
  }
  // For u < 0 erfc(z) = 2 - erfc(-z) (DLMF Eq. (7.4.2)); -z lies in Re > 0.
  const double a = std::abs(u) / std::numbers::sqrt2;
  const Complex w(a, -s * a);  // |u| exp(-i pi/4 s), Re w > 0
  const Complex value = erfc_fraction(w, Complex(0.0, -s * u2), std::polar(1.0, s * u2));
  return u > 0.0 ? value : 2.0 - value;
}

}  // namespace rtt::field::detail
