// Angular spectrum and Rayleigh-Sommerfeld kernels (#465; ADR 0059; propagation.hpp).
//
// Reference file angular_spectrum_tilted_wave (Fieldtracing): `expected` is the same algorithm
// (rel 1e-10, abs 1e-12), `reference` the exact plane wave (abs 1e-10). Independently: a plane
// wave exp(i (k_x x + k_y y)) with (k_x, k_y) on the frequency grid is one plane wave of the
// angular spectrum and gains exactly exp(i k_z dz) (Stamnes, PHYS 261 Part 2, Eq. (0.1.5),
// (0.1.6)); evanescent with |k_perp| > k it decays as exp(-sqrt(|k_perp|^2 - k^2) dz) (Eq.
// (0.1.8)).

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
#include "rtt/field/propagation.hpp"

using rtt::field::angular_spectrum;
using rtt::field::centered_grid;
using rtt::field::frequency_step;
using rtt::field::longitudinal_wavenumber;
using rtt::field::rayleigh_sommerfeld_kernel;
using rtt::field::van_vleck_kernel;
using rtt::field::test::Array;
using rtt::field::test::decode_array;
using rtt::field::test::decode_float;
using rtt::field::test::load_field_reference;
using C = std::complex<double>;

namespace {

bool close(C a, C b, double rel, double abs) {
  return std::abs(a - b) <= abs + rel * std::abs(b);
}

}  // namespace

TEST_CASE("longitudinal_wavenumber: real for propagating, +i for evanescent waves",
          "[field][propagation]") {
  CHECK(longitudinal_wavenumber(0.0, 5.0) == C{5.0, 0.0});
  CHECK(longitudinal_wavenumber(9.0, 5.0) == C{4.0, 0.0});
  CHECK(longitudinal_wavenumber(25.0, 5.0) == C{0.0, 0.0});  // grazing: k_z = 0
  CHECK(longitudinal_wavenumber(34.0, 5.0) == C{0.0, 3.0});  // Im k_z >= 0: decays in +z
}

TEST_CASE("angular_spectrum_tilted_wave: against the reference file and the exact plane wave",
          "[field][propagation][reference]") {
  const auto r = load_field_reference(std::string(RTT_REFERENCE_DIR) +
                                      "/field/angular_spectrum_tilted_wave.result.json");
  const auto n = r.parameters.at("n").get<std::size_t>();
  const double step = decode_float(r.parameters.at("step_mm"), "/step_mm");
  const double dz = decode_float(r.parameters.at("dz_mm"), "/dz_mm");
  const double k = decode_float(r.parameters.at("k_per_mm"), "/k_per_mm");
  const double kx = decode_float(r.parameters.at("kx_per_mm"), "/kx_per_mm");
  const double ky = decode_float(r.parameters.at("ky_per_mm"), "/ky_per_mm");
  const Array input = decode_array(r.inputs.at("field"), "/inputs/field");
  const Array expected = decode_array(r.expected.at("field"), "/expected/field");
  const Array reference = decode_array(r.reference.at("field"), "/reference/field");
  REQUIRE(input.shape == std::vector<std::size_t>{n, n});
  REQUIRE(r.tolerance.rel.has_value());
  REQUIRE(r.tolerance.abs.has_value());
  REQUIRE(r.reference_tolerance.abs.has_value());
  const double rel = r.tolerance.rel.value_or(0.0);
  const double abs = r.tolerance.abs.value_or(0.0);
  const double ref_abs = r.reference_tolerance.abs.value_or(0.0);

  const std::vector<C> out = angular_spectrum(input.complex, n, step, k, dz);
  REQUIRE(out.size() == n * n);
  const std::vector<double> x = centered_grid(n, step);
  const C kz = longitudinal_wavenumber(kx * kx + ky * ky, k);
  REQUIRE(kz.imag() == 0.0);  // content guard: a propagating wave, phase changes with dz
  REQUIRE(std::abs(std::exp(C{0.0, kz.real() * dz}) - 1.0) > 0.1);  // output differs from input
  for (std::size_t row = 0; row < n; ++row) {
    for (std::size_t col = 0; col < n; ++col) {
      const std::size_t i = row * n + col;
      INFO("row " << row << " col " << col);
      CHECK(close(out[i], expected.complex[i], rel, abs));
      CHECK(std::abs(out[i] - reference.complex[i]) <= ref_abs);
      const C exact = std::exp(C{0.0, kx * x[col] + ky * x[row] + kz.real() * dz});
      CHECK(std::abs(out[i] - exact) <= 1e-10);
    }
  }
}

TEST_CASE("angular spectrum 1D: plane wave, evanescent decay, dz = 0, back and forth",
          "[field][propagation]") {
  const std::size_t n = 32;
  const double step = 0.01;
  const double dk = frequency_step(n, step);
  const std::vector<double> x = centered_grid(n, step);
  const double k = 1000.0;
  const double kx = 3.0 * dk;  // on the frequency grid, |kx| < k
  std::vector<C> wave(n);
  for (std::size_t i = 0; i < n; ++i) wave[i] = std::exp(C{0.0, kx * x[i]});
  const double dz = 0.7;
  const std::vector<C> out = angular_spectrum(wave, step, k, dz);
  const double kz = std::sqrt(k * k - kx * kx);
  for (std::size_t i = 0; i < n; ++i) {
    CHECK(std::abs(out[i] - wave[i] * std::exp(C{0.0, kz * dz})) <= 1e-12);
  }
  // Evanescent: |kx| > k decays by exp(-sqrt(kx^2 - k^2) dz), phase of x unchanged.
  const double k_small = 2.0 * dk;
  const std::vector<C> damped = angular_spectrum(wave, step, k_small, dz);
  const double kappa = std::sqrt(kx * kx - k_small * k_small);
  for (std::size_t i = 0; i < n; ++i) {
    CHECK(std::abs(damped[i] - wave[i] * std::exp(-kappa * dz)) <= 1e-12);
  }
  // dz = 0 is the identity (up to rounding), and -dz undoes +dz for a propagating field.
  const std::vector<C> same = angular_spectrum(wave, step, k, 0.0);
  const std::vector<C> back = angular_spectrum(out, step, k, -dz);
  for (std::size_t i = 0; i < n; ++i) {
    CHECK(std::abs(same[i] - wave[i]) <= 1e-13);
    CHECK(std::abs(back[i] - wave[i]) <= 1e-12);
  }
}

TEST_CASE("angular spectrum n x n: evanescent plane wave decays", "[field][propagation]") {
  const std::size_t n = 16;
  const double step = 0.02;
  const double dk = frequency_step(n, step);
  const std::vector<double> x = centered_grid(n, step);
  const double kx = 2.0 * dk;
  const double ky = -3.0 * dk;
  const double k = 2.5 * dk;  // |k_perp| = sqrt(13) dk > k
  std::vector<C> wave(n * n);
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t c = 0; c < n; ++c) wave[r * n + c] = std::exp(C{0.0, kx * x[c] + ky * x[r]});
  }
  const double dz = 0.01;
  const std::vector<C> out = angular_spectrum(wave, n, step, k, dz);
  const double kappa = std::sqrt(kx * kx + ky * ky - k * k);
  REQUIRE(std::exp(-kappa * dz) < 0.9);  // content guard: a visible decay
  for (std::size_t i = 0; i < wave.size(); ++i) {
    CHECK(std::abs(out[i] - wave[i] * std::exp(-kappa * dz)) <= 1e-12);
  }
}

TEST_CASE("Rayleigh-Sommerfeld kernel: -(1/2 pi) d/dz (exp(ikr)/r), ratio to Van Vleck 1 + i/(kr)",
          "[field][propagation]") {
  const double k = 2.0 * std::numbers::pi / 0.5e-3;  // lambda = 0.5 µm in mm
  const double points[][3] = {{0.0, 0.0, 1.0}, {0.01, -0.02, 0.05}, {0.3, 0.4, 2.0}};
  for (const auto& p : points) {
    const double dx = p[0];
    const double dy = p[1];
    const double d = p[2];
    const double r = std::sqrt(d * d + dx * dx + dy * dy);
    const C rs = rayleigh_sommerfeld_kernel(dx, dy, d, k);
    const C vv = van_vleck_kernel(dx, dy, d, k);
    INFO("d = " << d);
    // Fieldtracing T1: K_RS / K_VV = 1 + i/(k r).
    CHECK(std::abs(rs / vv - C{1.0, 1.0 / (k * r)}) <= 1e-14);
    // Van Vleck as BSc Optics Eq. (6.13): (1/(i lambda)) (d/r) exp(i k r)/r.
    const double lambda = 2.0 * std::numbers::pi / k;
    const C bsc = 1.0 / C{0.0, lambda} * (d / r) * std::exp(C{0.0, k * r}) / r;
    CHECK(std::abs(vv - bsc) <= 1e-12 * std::abs(bsc));
  }
  // Stamnes Eq. (0.1.18): K = -(1/2 pi) d/dz (exp(i k r)/r), checked by a central difference in
  // z at a small k (smooth on the step): truncation about (h/r)^2 ~ 1e-11 and rounding about
  // u/h ~ 1e-11, both far below the 1e-8 relative bound.
  const double k1 = 3.0;
  const double dx = 0.2;
  const double dy = -0.1;
  const double d = 0.8;
  const double h = 1e-5;
  const auto g = [&](double z) {
    const double rr = std::sqrt(z * z + dx * dx + dy * dy);
    return std::exp(C{0.0, k1 * rr}) / rr;
  };
  const C fd = -(g(d + h) - g(d - h)) / (2.0 * h) / (2.0 * std::numbers::pi);
  const C rs = rayleigh_sommerfeld_kernel(dx, dy, d, k1);
  CHECK(std::abs(rs - fd) <= 1e-8 * std::abs(rs));
}

TEST_CASE("angular_spectrum rejects bad input", "[field][propagation]") {
  const std::vector<C> f(4, C{1.0});
  CHECK_THROWS_AS(angular_spectrum(std::vector<C>{}, 1.0, 1.0, 0.0), std::invalid_argument);
  CHECK_THROWS_AS(angular_spectrum(f, 0.0, 1.0, 0.0), std::invalid_argument);
  CHECK_THROWS_AS(angular_spectrum(f, 1.0, 0.0, 0.0), std::invalid_argument);
  CHECK_THROWS_AS(angular_spectrum(f, 1.0, 1.0, std::nan("")), std::invalid_argument);
  CHECK_THROWS_AS(angular_spectrum(f, 3, 1.0, 1.0, 0.0), std::invalid_argument);
  CHECK_NOTHROW(angular_spectrum(f, 2, 1.0, 1.0, 0.0));
}
