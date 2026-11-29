// Fourier transform on centred grids (#465; ADR 0059; fourier.hpp).
//
// Reference file fourier_gaussian (Fieldtracing): `expected` is the same algorithm (rel 1e-12,
// abs 1e-14), `reference` the analytic transform (abs 1e-15). Independently, the transform of a
// Gaussian follows from BSc Optics Eq. (E.15) (2D and separable, so per axis): with exp(-pi a^2
// x^2) -> (1/|a|) exp(-pi xi^2/a^2) and k = 2 pi xi, f(x) = exp(-x^2 / (2 sigma^2)) has F(k) =
// sigma / sqrt(2 pi) exp(-sigma^2 k^2 / 2) in the convention (2 pi)^-1 \int f exp(-i k x) dx; in 2D
// the product of two such factors.

#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "field_reference.hpp"
#include "rtt/field/fourier.hpp"

using rtt::field::centered_grid;
using rtt::field::frequency_step;
using rtt::field::ft;
using rtt::field::ift;
using rtt::field::test::Array;
using rtt::field::test::decode_array;
using rtt::field::test::decode_float;
using rtt::field::test::load_field_reference;
using C = std::complex<double>;

namespace {

// numpy.testing.assert_allclose: |a - b| <= abs + rel |b|.
bool close(C a, C b, double rel, double abs) {
  return std::abs(a - b) <= abs + rel * std::abs(b);
}

double gaussian_ft(double k, double sigma) {
  return sigma / std::sqrt(2.0 * std::numbers::pi) * std::exp(-sigma * sigma * k * k / 2.0);
}

}  // namespace

TEST_CASE("centered_grid and frequency_step", "[field][fourier]") {
  CHECK(centered_grid(4, 0.5) == std::vector<double>{-1.0, -0.5, 0.0, 0.5});
  CHECK(centered_grid(5, 0.5) == std::vector<double>{-1.0, -0.5, 0.0, 0.5, 1.0});
  CHECK(centered_grid(1, 2.0) == std::vector<double>{0.0});
  CHECK(frequency_step(8, 0.25) == 2.0 * std::numbers::pi / 2.0);
  CHECK_THROWS_AS(centered_grid(0, 1.0), std::invalid_argument);
  CHECK_THROWS_AS(centered_grid(3, std::nan("")), std::invalid_argument);
  CHECK_THROWS_AS(frequency_step(4, 0.0), std::invalid_argument);
  CHECK_THROWS_AS(frequency_step(0, 1.0), std::invalid_argument);
}

TEST_CASE("fourier_gaussian: ft against the reference file and the analytic transform",
          "[field][fourier][reference]") {
  const auto r =
      load_field_reference(std::string(RTT_REFERENCE_DIR) + "/field/fourier_gaussian.result.json");
  const double step = decode_float(r.parameters.at("step_mm"), "/step_mm");
  const double sigma = decode_float(r.parameters.at("sigma_mm"), "/sigma_mm");
  const Array x = decode_array(r.inputs.at("x_mm"), "/x_mm");
  const Array f = decode_array(r.inputs.at("f"), "/f");
  const Array k_expected = decode_array(r.expected.at("k_per_mm"), "/k_per_mm");
  const Array expected = decode_array(r.expected.at("spectrum"), "/spectrum");
  const Array reference = decode_array(r.reference.at("spectrum"), "/reference/spectrum");
  const std::size_t n = f.real.size();
  REQUIRE(n == 128);
  REQUIRE(x.real == centered_grid(n, step));  // same grid as Fieldtracing, bit for bit

  const std::vector<C> samples(f.real.begin(), f.real.end());
  const std::vector<C> spectrum = ft(samples, step);
  const std::vector<double> k = centered_grid(n, frequency_step(n, step));
  REQUIRE(spectrum.size() == n);
  REQUIRE(r.tolerance.rel.has_value());
  REQUIRE(r.tolerance.abs.has_value());
  REQUIRE(r.reference_tolerance.abs.has_value());
  const double rel = r.tolerance.rel.value_or(0.0);
  const double abs = r.tolerance.abs.value_or(0.0);
  const double ref_abs = r.reference_tolerance.abs.value_or(0.0);
  for (std::size_t m = 0; m < n; ++m) {
    INFO("m = " << m);
    CHECK(close(C{k[m]}, C{k_expected.real[m]}, rel, abs));
    CHECK(close(spectrum[m], expected.complex[m], rel, abs));
    CHECK(std::abs(spectrum[m] - reference.complex[m]) <= ref_abs);
    CHECK(std::abs(spectrum[m] - gaussian_ft(k[m], sigma)) <= ref_abs);
  }
  // Content guard: the peak is sigma / sqrt(2 pi) at k = 0 (index n/2), not zero.
  CHECK(std::abs(spectrum[n / 2].real() - sigma / std::sqrt(2.0 * std::numbers::pi)) < 1e-15);
}

TEST_CASE("2D Gaussian: product of the 1D transforms, ift inverts ft", "[field][fourier]") {
  // Window and sampling large enough that truncation (half width / sigma >= 12, e^-72) and
  // aliasing (sigma^2 k_max^2 / 2 >= 79 with k_max = pi / dx) stay far below 1e-15.
  const std::size_t rows = 128;
  const std::size_t cols = 96;  // unequal, even and with an odd factor
  const double step = 0.05;
  const double sx = 0.2;
  const double sy = 0.25;
  const std::vector<double> x = centered_grid(cols, step);
  const std::vector<double> y = centered_grid(rows, step);
  std::vector<C> f(rows * cols);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t c = 0; c < cols; ++c) {
      f[r * cols + c] = std::exp(-x[c] * x[c] / (2.0 * sx * sx) - y[r] * y[r] / (2.0 * sy * sy));
    }
  }
  // Grids conjugate to rows and cols differ when rows != cols: dk = 2 pi / (n dx) per axis.
  // The 2D transform takes one step for both axes and so returns F on k_x of the columns and k_y
  // of the rows.
  const std::vector<C> spectrum = ft(f, rows, cols, step);
  const std::vector<double> kx = centered_grid(cols, frequency_step(cols, step));
  const std::vector<double> ky = centered_grid(rows, frequency_step(rows, step));
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t c = 0; c < cols; ++c) {
      const double expected = gaussian_ft(kx[c], sx) * gaussian_ft(ky[r], sy);
      CHECK(std::abs(spectrum[r * cols + c] - expected) <= 1e-15);
    }
  }
  // ift(ft(f)) = f: one k_step serves both axes only for a square grid, so take rows == cols.
  const std::size_t n = 32;
  const std::vector<double> g = centered_grid(n, step);
  std::vector<C> h(n * n);
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t c = 0; c < n; ++c) h[r * n + c] = C{std::exp(-g[c] * g[c]), g[r]};
  }
  const std::vector<C> back = ift(ft(h, n, n, step), n, n, frequency_step(n, step));
  for (std::size_t i = 0; i < h.size(); ++i) CHECK(std::abs(back[i] - h[i]) <= 1e-13);
}

TEST_CASE("1D: a shifted delta gives exp(-i k x_0) / (2 pi), odd n", "[field][fourier]") {
  // f = 1/dx at x_0 (a discrete delta of unit integral): F(k) = exp(-i k x_0) / (2 pi), exactly
  // the definition (no sampling error), checks sign, shift and factor.
  const std::size_t n = 7;
  const double step = 0.3;
  const std::vector<double> x = centered_grid(n, step);
  const std::vector<double> k = centered_grid(n, frequency_step(n, step));
  const std::size_t j0 = 5;  // x_0 = 2 dx
  std::vector<C> f(n, C{0.0});
  f[j0] = C{1.0 / step};
  const std::vector<C> spectrum = ft(f, step);
  for (std::size_t m = 0; m < n; ++m) {
    const C expected = std::polar(1.0 / (2.0 * std::numbers::pi), -k[m] * x[j0]);
    CHECK(std::abs(spectrum[m] - expected) <= 1e-15);
  }
  const std::vector<C> back = ift(spectrum, frequency_step(n, step));
  for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(back[i] - f[i]) <= 1e-14);
}

TEST_CASE("2D: a shifted delta on odd rows and columns, ift on an odd square grid",
          "[field][fourier]") {
  // f = 1/(dx dy) at (x_0, y_0): F = exp(-i (k_x x_0 + k_y y_0)) / (2 pi)^2 exactly; rows 5 and
  // cols 7 exercise the shift by n/2 along both axes with odd n.
  const std::size_t rows = 5;
  const std::size_t cols = 7;
  const double step = 0.2;
  const std::vector<double> x = centered_grid(cols, step);
  const std::vector<double> y = centered_grid(rows, step);
  const std::vector<double> kx = centered_grid(cols, frequency_step(cols, step));
  const std::vector<double> ky = centered_grid(rows, frequency_step(rows, step));
  const std::size_t r0 = 1;  // y_0 = -dy
  const std::size_t c0 = 6;  // x_0 = 3 dx
  std::vector<C> f(rows * cols, C{0.0});
  f[r0 * cols + c0] = C{1.0 / (step * step)};
  const std::vector<C> spectrum = ft(f, rows, cols, step);
  const double norm = 1.0 / (4.0 * std::numbers::pi * std::numbers::pi);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t c = 0; c < cols; ++c) {
      const C expected = std::polar(norm, -(kx[c] * x[c0] + ky[r] * y[r0]));
      CHECK(std::abs(spectrum[r * cols + c] - expected) <= 1e-15);
    }
  }
  const std::size_t n = 5;
  std::vector<C> g(n * n);
  for (std::size_t i = 0; i < g.size(); ++i) g[i] = C{static_cast<double>(i), 1.0};
  const std::vector<C> back = ift(ft(g, n, n, step), n, n, frequency_step(n, step));
  for (std::size_t i = 0; i < g.size(); ++i) CHECK(std::abs(back[i] - g[i]) <= 1e-13);
}

TEST_CASE("ft and ift reject bad input", "[field][fourier]") {
  const std::vector<C> f(6);
  CHECK_THROWS_AS(ft(std::vector<C>{}, 1.0), std::invalid_argument);
  CHECK_THROWS_AS(ft(f, 0.0), std::invalid_argument);
  CHECK_THROWS_AS(ft(f, std::nan("")), std::invalid_argument);
  CHECK_THROWS_AS(ft(f, 2, 4, 1.0), std::invalid_argument);
  CHECK_THROWS_AS(ft(f, 0, 6, 1.0), std::invalid_argument);
  CHECK_THROWS_AS(ift(f, -1.0), std::invalid_argument);
  CHECK_THROWS_AS(ift(f, 3, 3, 1.0), std::invalid_argument);
  CHECK_THROWS_AS(ift(f, 2, 3, 1.0), std::invalid_argument);  // not square
  const std::vector<C> sq(4);
  CHECK_THROWS_AS(ft(sq, 2, 2, std::nan("")), std::invalid_argument);
  CHECK_THROWS_AS(ft(sq, 2, 2, -1.0), std::invalid_argument);
  CHECK_THROWS_AS(ift(sq, 2, 2, 0.0), std::invalid_argument);
  CHECK_THROWS_AS(ift(sq, 2, 2, std::nan("")), std::invalid_argument);
}
