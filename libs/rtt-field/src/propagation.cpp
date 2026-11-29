#include "rtt/field/propagation.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>

#include "rtt/field/fourier.hpp"

namespace rtt::field {

namespace {

using C = std::complex<double>;

void check(double step, double k, double dz) {
  if (!std::isfinite(step) || step <= 0.0) {
    throw std::invalid_argument("angular_spectrum: step must be finite and > 0");
  }
  if (!std::isfinite(k) || k <= 0.0) {
    throw std::invalid_argument("angular_spectrum: k must be finite and > 0");
  }
  if (!std::isfinite(dz)) throw std::invalid_argument("angular_spectrum: dz must be finite");
}

}  // namespace

C longitudinal_wavenumber(double k_perp_sq, double k) noexcept {
  // Stamnes, PHYS 261 Part 2, Eq. (0.1.8): real root for k^2 >= |k_perp|^2, +i sqrt(...)
  // otherwise. The difference k^2 - |k_perp|^2 as in Fieldtracing (the reference files compare
  // against it; ift normalises differently from numpy, so the results agree to rounding, not
  // bitwise).
  const double a = k * k - k_perp_sq;
  return a >= 0.0 ? C{std::sqrt(a), 0.0} : C{0.0, std::sqrt(-a)};
}

std::vector<C> angular_spectrum(std::span<const C> field, double step, double k, double dz) {
  if (field.empty()) throw std::invalid_argument("angular_spectrum: field must not be empty");
  check(step, k, dz);
  const std::size_t n = field.size();
  std::vector<C> spectrum = ft(field, step);
  const double dk = frequency_step(n, step);
  const std::vector<double> kx = centered_grid(n, dk);
  // Stamnes Eq. (0.1.5): each plane wave gains exp(i k_z dz).
  for (std::size_t m = 0; m < n; ++m) {
    spectrum[m] *= std::exp(C{0.0, 1.0} * longitudinal_wavenumber(kx[m] * kx[m], k) * dz);
  }
  return ift(spectrum, dk);
}

std::vector<C> angular_spectrum(
    std::span<const C> field, std::size_t n, double step, double k, double dz) {
  if (n == 0 || field.size() != n * n) {
    throw std::invalid_argument("angular_spectrum: field must hold n * n samples, n > 0");
  }
  check(step, k, dz);
  std::vector<C> spectrum = ft(field, n, n, step);
  const double dk = frequency_step(n, step);
  const std::vector<double> kv = centered_grid(n, dk);
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t c = 0; c < n; ++c) {
      const double k_perp_sq = kv[c] * kv[c] + kv[r] * kv[r];
      spectrum[r * n + c] *= std::exp(C{0.0, 1.0} * longitudinal_wavenumber(k_perp_sq, k) * dz);
    }
  }
  return ift(spectrum, n, n, dk);
}

C rayleigh_sommerfeld_kernel(double dx, double dy, double d, double k) noexcept {
  // -(1/2 pi) d/dz (exp(i k r)/r) = -(1/2 pi) (i k - 1/r) (z/r) exp(i k r)/r at z = d
  // (Stamnes Eq. (0.1.18), (0.1.19)).
  const double r = std::sqrt(d * d + dx * dx + dy * dy);
  return d / (2.0 * std::numbers::pi * r * r) * C{1.0 / r, -k} * std::exp(C{0.0, k * r});
}

C van_vleck_kernel(double dx, double dy, double d, double k) noexcept {
  // k d / (2 pi i r^2) exp(i k r) (BSc Optics Eq. (6.13) with 1/(i lambda) = k/(2 pi i)).
  const double r = std::sqrt(d * d + dx * dx + dy * dy);
  return k * d / (2.0 * std::numbers::pi * r * r) * C{0.0, -1.0} * std::exp(C{0.0, k * r});
}

}  // namespace rtt::field
