#include "rtt/field/sft.hpp"

#include <array>
#include <cmath>
#include <iomanip>
#include <numbers>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>

#include "fft.hpp"
#include "rtt/diagnostics/codes.hpp"
#include "rtt/field/fourier.hpp"

namespace rtt::field {

namespace {

constexpr double kPi = std::numbers::pi;

Mat2 symmetric(const Mat2& m) {
  return 0.5 * (m + m.transpose());
}

double det2(const Mat2& m) {
  return m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0);
}

/// Eigenvalues of a symmetric 2x2 matrix, ascending.
std::array<double, 2> eigenvalues(const Mat2& s) {
  const double mean = 0.5 * (s(0, 0) + s(1, 1));
  const double radius = std::hypot(0.5 * (s(0, 0) - s(1, 1)), s(0, 1));
  return {mean - radius, mean + radius};
}

/// Angular frequency 2 pi j' / (n step) of DFT bin j, j' = j for j < (n + 1) / 2, else j - n
/// (numpy.fft.fftfreq times 2 pi).
double bin_frequency(std::size_t j, std::size_t n, double step) {
  const double index =
      j < (n + 1) / 2 ? static_cast<double>(j) : static_cast<double>(j) - static_cast<double>(n);
  return 2.0 * kPi * index / (static_cast<double>(n) * step);
}

/// \int v(u) g_Q(u' - u) d^2 u on the centred n x n grid (rows y, columns x), Q symmetric and
/// invertible, by the convolution theorem with the analytic transfer function of g_Q (sft.hpp):
/// 2 pi exp(i pi sigma / 4) / sqrt|det Q| exp(-i/2 kappa^T Q^-1 kappa). Shifts as numpy's
/// ifftshift / fftshift (Fieldtracing `sft._chirp_convolution`). v is component `j` of `in`;
/// the result times `factor` goes to component j of `out`. One work array of n^2 values.
void chirp_convolution(std::span<const CVec3> in,
                       std::span<CVec3> out,
                       int j,
                       std::size_t n,
                       double step,
                       const Mat2& q,
                       double factor) {
  const std::size_t half = n / 2;
  std::vector<Complex> work(n * n);
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t c = 0; c < n; ++c) {
      work[r * n + c] = in[((r + half) % n) * n + (c + half) % n][j];
    }
  }
  detail::fft2(work, n, n, detail::FftDirection::Forward);
  const double det = det2(q);
  const Mat2 q_inv = Mat2{{q(1, 1), -q(0, 1)}, {-q(1, 0), q(0, 0)}} / det;
  const std::array<double, 2> eig = eigenvalues(q);
  const double sigma = (eig[0] > 0.0 ? 1.0 : -1.0) + (eig[1] > 0.0 ? 1.0 : -1.0);
  // DLMF Eq. (7.7.6) per principal axis (docs/quellen.md): sqrt(2 pi / |q|) exp(i pi sgn q / 4)
  // exp(-i kappa^2 / (2 q)); the 1 / (n n) of the backward DFT is folded in
  const Complex scale = 2.0 * kPi * std::exp(Complex(0.0, 0.25 * kPi * sigma)) /
                        std::sqrt(std::abs(det)) /
                        (static_cast<double>(n) * static_cast<double>(n));
  for (std::size_t r = 0; r < n; ++r) {
    const double ky = bin_frequency(r, n, step);
    for (std::size_t c = 0; c < n; ++c) {
      const double kx = bin_frequency(c, n, step);
      const double form =
          q_inv(0, 0) * kx * kx + 2.0 * q_inv(0, 1) * kx * ky + q_inv(1, 1) * ky * ky;
      work[r * n + c] *= scale * std::exp(Complex(0.0, -0.5 * form));
    }
  }
  detail::fft2(work, n, n, detail::FftDirection::Backward);
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t c = 0; c < n; ++c) {
      out[r * n + c][j] = factor * work[((r + n - half) % n) * n + (c + n - half) % n];
    }
  }
}

/// Applies `chirp_convolution` to each component in turn (ADR 0059, point 11), times `factor`.
std::vector<CVec3> convolve_components(const GriddedField& field, const Mat2& q, double factor) {
  std::vector<CVec3> values(field.n * field.n);
  for (int j = 0; j < 3; ++j) {
    chirp_convolution(field.values, values, j, field.n, field.step, q, factor);
  }
  return values;
}

/// A number with three significant digits for the diagnostics (printf %.3g).
std::string number(double value) {
  std::ostringstream s;
  s << std::setprecision(3) << value;
  return s.str();
}

/// Lattice equal to I within 1e-12 per entry, as Fieldtracing `GriddedField.plain`; the lattice
/// -B L after `inverse_sft` of an SFT is C^-1 C, I to rounding.
bool plain(const Mat2& lattice) {
  return ((lattice - Mat2::Identity()).cwiseAbs().array() <= 1e-12).all();
}

/// The field without its values (they are replaced; copying them would double the peak memory).
GriddedField metadata(const GriddedField& field) {
  GriddedField out;
  out.step = field.step;
  out.n = field.n;
  out.curvature = field.curvature;
  out.lattice = field.lattice;
  out.wavelength_um = field.wavelength_um;
  out.refractive_index = field.refractive_index;
  out.domain = field.domain;
  return out;
}

void check_q_min(double q_min, const char* what) {
  if (!std::isfinite(q_min) || q_min <= 0.0) {
    throw std::invalid_argument(std::string(what) + ": q_min must be finite and > 0");
  }
}

}  // namespace

std::vector<model::Diagnostic> check_sft_sampling(std::size_t n,
                                                  double step,
                                                  const Mat2& curvature,
                                                  double q_min) {
  if (n == 0) throw std::invalid_argument("check_sft_sampling: n must be > 0");
  if (!std::isfinite(step) || step <= 0.0) {
    throw std::invalid_argument("check_sft_sampling: step must be finite and > 0");
  }
  check_q_min(q_min, "check_sft_sampling");
  const Mat2 c = symmetric(curvature);
  if (!c.allFinite() || det2(c) == 0.0) {
    throw std::invalid_argument("check_sft_sampling: the curvature must be finite and invertible");
  }
  constexpr diagnostics::DiagnosticCode kCode = "field.sft_sampling";
  std::vector<model::Diagnostic> problems;
  const auto add = [&](const std::string& message) {
    problems.push_back({kCode.severity(), "", message, std::string(kCode.str())});
  };
  const double window = static_cast<double>(n) * step;
  for (const double value : eigenvalues(c)) {
    // Fieldtracing `sft.check_sft_sampling` (paper section 6.4)
    const double w_c = std::sqrt(2.0 / std::abs(value));
    if (step > w_c / q_min) {
      add("SFT edge resolution: step " + number(step) + " mm > w_c / q = " + number(w_c / q_min) +
          " mm (c = " + number(value) + " 1/mm^2)");
    }
    const double needed = 2.0 * kPi / (std::abs(value) * step);
    if (window < needed) {
      add("SFT transfer chirp aliased: window " + number(window) + " mm < " + number(needed) +
          " mm (c = " + number(value) + " 1/mm^2)");
    }
  }
  return problems;
}

SftResult sft(const GriddedField& field, const SftOptions& options) {
  validate(field);
  if (field.domain != Domain::Space) {
    throw std::invalid_argument("sft: the field must be in the space domain");
  }
  if (!plain(field.lattice)) {
    throw std::invalid_argument("sft: the field must be a plain grid (lattice I within 1e-12)");
  }
  check_q_min(options.q_min, "sft");
  const Mat2 c = symmetric(field.curvature);
  const double det = det2(c);
  if (det == 0.0) {
    throw std::invalid_argument("sft: the carrier C must be invertible (zero curvature: FFT)");
  }
  SftResult out;
  out.field = metadata(field);
  // F(k) = (2 pi)^-2 exp(-i/2 k^T C^-1 k) W(C^-1 k) (sft.hpp), on the lattice k = C u
  out.field.values = convolve_components(field, c, 1.0 / (4.0 * kPi * kPi));
  out.field.lattice = c;
  out.field.curvature = -Mat2{{c(1, 1), -c(0, 1)}, {-c(1, 0), c(0, 0)}} / det;
  out.field.domain = Domain::Frequency;
  out.warnings = check_sft_sampling(field.n, field.step, c, options.q_min);
  return out;
}

SftResult inverse_sft(const GriddedField& field) {
  validate(field);
  if (field.domain != Domain::Frequency) {
    throw std::invalid_argument("inverse_sft: the field must be in the frequency domain");
  }
  const Mat2 b = symmetric(field.curvature);
  const double det_b = det2(b);
  if (det_b == 0.0) {
    throw std::invalid_argument("inverse_sft: the carrier B must be invertible (zero: FFT)");
  }
  const Mat2& lattice = field.lattice;
  const Mat2 q = symmetric(lattice.transpose() * b * lattice);
  if (det2(q) == 0.0) throw std::invalid_argument("inverse_sft: L^T B L must be invertible");
  SftResult out;
  out.field = metadata(field);
  out.field.values = convolve_components(field, q, std::abs(det2(lattice)));
  out.field.lattice = -b * lattice;
  out.field.curvature = -Mat2{{b(1, 1), -b(0, 1)}, {-b(1, 0), b(0, 0)}} / det_b;
  out.field.domain = Domain::Space;
  return out;
}

std::vector<double> region_weights(std::size_t n,
                                   double step,
                                   const std::function<bool(double, double)>& inside,
                                   std::size_t oversample) {
  if (n == 0 || oversample == 0) {
    throw std::invalid_argument("region_weights: n and oversample must be > 0");
  }
  if (!std::isfinite(step) || step <= 0.0) {
    throw std::invalid_argument("region_weights: step must be finite and > 0");
  }
  if (!inside) throw std::invalid_argument("region_weights: inside must not be empty");
  const std::vector<double> x = centered_grid(n, step);
  const auto m = static_cast<double>(oversample);
  std::vector<double> total(n * n, 0.0);
  // Fieldtracing `sft.region_weights`: offsets (i + 1/2) / m - 1/2 of the cell, rows y
  for (std::size_t sy = 0; sy < oversample; ++sy) {
    const double dy = (static_cast<double>(sy) + 0.5) / m - 0.5;
    for (std::size_t sx = 0; sx < oversample; ++sx) {
      const double dx = (static_cast<double>(sx) + 0.5) / m - 0.5;
      for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t c = 0; c < n; ++c) {
          if (inside(x[c] + step * dx, x[r] + step * dy)) total[r * n + c] += 1.0;
        }
      }
    }
  }
  for (double& t : total) t /= m * m;
  return total;
}

std::vector<double> circular_aperture_weights(std::size_t n,
                                              double step,
                                              double radius,
                                              std::size_t oversample) {
  if (!std::isfinite(radius) || radius <= 0.0) {
    throw std::invalid_argument("circular_aperture_weights: radius must be finite and > 0");
  }
  const double r_sq = radius * radius;
  return region_weights(
      n, step, [r_sq](double x, double y) { return x * x + y * y <= r_sq; }, oversample);
}

}  // namespace rtt::field
