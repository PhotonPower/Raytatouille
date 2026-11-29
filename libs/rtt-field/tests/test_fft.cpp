// Internal DFT of rtt-field (ADR 0059, point 6): pocketfft behind detail::fft1/fft2, the same
// wrapper as rtt-analysis (ADR 0033, point 1).
//
// Error bound as in rtt-analysis/tests/test_fft.cpp (estimate of #204, coarse, docs/quellen.md):
// c_fft(L) u sum_j |x_j| per element with c_fft(L) = 30 ceil(log2(2L)), u = 2^-53, plus 12 u
// sum_j |x_j| for the naive reference DFT. It separates the errors that matter here (sign
// convention, index, normalisation, wrong axis), which are O(1).

#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "../src/fft.hpp"

using rtt::field::detail::fft1;
using rtt::field::detail::fft2;
using rtt::field::detail::FftDirection;
using C = std::complex<double>;

namespace {

constexpr double kU = 0x1p-53;

double c_fft(std::size_t n) {
  return 30.0 * std::ceil(std::log2(2.0 * static_cast<double>(n)));
}

// Naive DFT of a row-major rows x cols array, sign -1 (Forward) or +1 (Backward); twiddles from
// the reduced index (j k) mod L.
std::vector<C> naive_dft2(const std::vector<C>& x,
                          std::size_t rows,
                          std::size_t cols,
                          double sign) {
  std::vector<C> y(x.size());
  for (std::size_t kr = 0; kr < rows; ++kr) {
    for (std::size_t kc = 0; kc < cols; ++kc) {
      C sum{0.0, 0.0};
      for (std::size_t jr = 0; jr < rows; ++jr) {
        for (std::size_t jc = 0; jc < cols; ++jc) {
          const double ar = 2.0 * std::numbers::pi * static_cast<double>((jr * kr) % rows) /
                            static_cast<double>(rows);
          const double ac = 2.0 * std::numbers::pi * static_cast<double>((jc * kc) % cols) /
                            static_cast<double>(cols);
          sum += x[jr * cols + jc] * std::polar(1.0, sign * (ar + ac));
        }
      }
      y[kr * cols + kc] = sum;
    }
  }
  return y;
}

std::vector<C> sample(std::size_t n) {
  std::vector<C> x(n);
  for (std::size_t i = 0; i < n; ++i) {
    const auto t = static_cast<double>(i);
    x[i] = C{std::sin(1.3 * t + 0.2), std::cos(0.7 * t * t - 0.4)};
  }
  return x;
}

double abs_sum(const std::vector<C>& x) {
  double s = 0.0;
  for (const C& v : x) s += std::abs(v);
  return s;
}

}  // namespace

TEST_CASE("fft2 matches the naive DFT in both directions", "[field][fft]") {
  const std::size_t shapes[][2] = {{1, 1}, {1, 2}, {1, 7}, {1, 8}, {3, 5}, {4, 6}, {6, 4}};
  for (const auto& s : shapes) {
    const std::size_t rows = s[0];
    const std::size_t cols = s[1];
    const std::vector<C> x = sample(rows * cols);
    const double bound = (c_fft(rows * cols) + 12.0) * kU * abs_sum(x);
    for (const FftDirection dir : {FftDirection::Forward, FftDirection::Backward}) {
      std::vector<C> y = x;
      fft2(y, rows, cols, dir);
      const std::vector<C> ref =
          naive_dft2(x, rows, cols, dir == FftDirection::Forward ? -1.0 : 1.0);
      for (std::size_t i = 0; i < y.size(); ++i) {
        INFO("rows " << rows << " cols " << cols << " index " << i);
        CHECK(std::abs(y[i] - ref[i]) <= bound);
      }
    }
  }
}

TEST_CASE("fft1 forward has the sign -2 pi i j k / n (shifted delta)", "[field][fft]") {
  // x = delta_1: X_k = exp(-2 pi i k / n).
  const std::size_t n = 5;
  std::vector<C> x(n, C{0.0, 0.0});
  x[1] = C{1.0, 0.0};
  fft1(x, FftDirection::Forward);
  for (std::size_t k = 0; k < n; ++k) {
    const C expected =
        std::polar(1.0, -2.0 * std::numbers::pi * static_cast<double>(k) / static_cast<double>(n));
    CHECK(std::abs(x[k] - expected) <= 1e-15);
  }
}

TEST_CASE("fft2 backward after forward gives rows * cols * x, bitwise repeatable", "[field][fft]") {
  const std::size_t rows = 6;
  const std::size_t cols = 10;
  const std::vector<C> x = sample(rows * cols);
  std::vector<C> y = x;
  fft2(y, rows, cols, FftDirection::Forward);
  std::vector<C> again = x;
  fft2(again, rows, cols, FftDirection::Forward);
  CHECK(again == y);  // no plan cache, no state: the same bits on every call
  fft2(y, rows, cols, FftDirection::Backward);
  const double scale = static_cast<double>(rows * cols);
  const double bound = 2.0 * (c_fft(rows * cols) + 12.0) * kU * abs_sum(x) * scale;
  for (std::size_t i = 0; i < x.size(); ++i) CHECK(std::abs(y[i] - scale * x[i]) <= bound);
}

TEST_CASE("fft2 rejects an empty axis or a size mismatch", "[field][fft]") {
  std::vector<C> x(6);
  CHECK_THROWS_AS(fft2(x, 0, 6, FftDirection::Forward), std::invalid_argument);
  CHECK_THROWS_AS(fft2(x, 2, 0, FftDirection::Forward), std::invalid_argument);
  CHECK_THROWS_AS(fft2(x, 2, 4, FftDirection::Forward), std::invalid_argument);
  std::vector<C> empty;
  CHECK_THROWS_AS(fft1(empty, FftDirection::Forward), std::invalid_argument);
}
