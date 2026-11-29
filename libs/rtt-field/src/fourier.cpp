#include "rtt/field/fourier.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

#include "fft.hpp"

namespace rtt::field {

namespace {

using C = std::complex<double>;

void check_step(double step, const char* what) {
  if (!std::isfinite(step) || step <= 0.0) {
    throw std::invalid_argument(std::string(what) + ": step must be finite and > 0");
  }
}

void check_shape(std::size_t size, std::size_t rows, std::size_t cols, const char* what) {
  if (rows == 0 || cols == 0 || size != rows * cols) {
    throw std::invalid_argument(std::string(what) +
                                ": rows and cols must be positive and match the data size");
  }
}

// Centred index i of a grid of n samples holds x = (i - n/2) dx; the DFT index of the same
// sample is (i - n/2) mod n. `to_dft` moves sample i to position (i - n/2) mod n (numpy's
// ifftshift), `from_dft` moves it back (fftshift); both act on rows and columns.
std::vector<C> to_dft(std::span<const C> in, std::size_t rows, std::size_t cols) {
  std::vector<C> out(in.size());
  const std::size_t hr = rows / 2;
  const std::size_t hc = cols / 2;
  for (std::size_t r = 0; r < rows; ++r) {
    const std::size_t rr = (r + rows - hr) % rows;
    for (std::size_t c = 0; c < cols; ++c) {
      out[rr * cols + (c + cols - hc) % cols] = in[r * cols + c];
    }
  }
  return out;
}

std::vector<C> from_dft(std::span<const C> in, std::size_t rows, std::size_t cols) {
  std::vector<C> out(in.size());
  const std::size_t hr = rows / 2;
  const std::size_t hc = cols / 2;
  for (std::size_t r = 0; r < rows; ++r) {
    const std::size_t rr = (r + hr) % rows;
    for (std::size_t c = 0; c < cols; ++c) out[rr * cols + (c + hc) % cols] = in[r * cols + c];
  }
  return out;
}

// Transform of a rows x cols array over `dims` axes (1: one row, 2: both axes): shifted DFT
// times the factor `scale` for each transformed axis.
std::vector<C> transform(std::span<const C> in,
                         std::size_t rows,
                         std::size_t cols,
                         int dims,
                         double scale,
                         detail::FftDirection direction) {
  std::vector<C> work = to_dft(in, rows, cols);
  detail::fft2(work, rows, cols, direction);
  std::vector<C> out = from_dft(work, rows, cols);
  const double factor = dims == 1 ? scale : scale * scale;
  for (C& v : out) v *= factor;
  return out;
}

}  // namespace

std::vector<double> centered_grid(std::size_t n, double step) {
  if (n == 0) throw std::invalid_argument("centered_grid: n must be > 0");
  if (!std::isfinite(step)) throw std::invalid_argument("centered_grid: step must be finite");
  std::vector<double> x(n);
  const std::size_t half_index = n / 2;  // integer division: x = 0 at index n/2
  const auto half = static_cast<double>(half_index);
  for (std::size_t i = 0; i < n; ++i) x[i] = (static_cast<double>(i) - half) * step;
  return x;
}

double frequency_step(std::size_t n, double step) {
  if (n == 0) throw std::invalid_argument("frequency_step: n must be > 0");
  check_step(step, "frequency_step");
  return 2.0 * std::numbers::pi / (static_cast<double>(n) * step);
}

std::vector<C> ft(std::span<const C> f, double step) {
  check_shape(f.size(), 1, f.size(), "ft");
  check_step(step, "ft");
  return transform(f, 1, f.size(), 1, step / (2.0 * std::numbers::pi),
                   detail::FftDirection::Forward);
}

std::vector<C> ft(std::span<const C> f, std::size_t rows, std::size_t cols, double step) {
  check_shape(f.size(), rows, cols, "ft");
  check_step(step, "ft");
  return transform(f, rows, cols, 2, step / (2.0 * std::numbers::pi),
                   detail::FftDirection::Forward);
}

std::vector<C> ift(std::span<const C> spectrum, double k_step) {
  check_shape(spectrum.size(), 1, spectrum.size(), "ift");
  check_step(k_step, "ift");
  // \int F exp(i k x) dk by the rectangle rule: the unnormalised backward DFT times dk per axis.
  return transform(spectrum, 1, spectrum.size(), 1, k_step, detail::FftDirection::Backward);
}

std::vector<C> ift(std::span<const C> spectrum, std::size_t rows, std::size_t cols, double k_step) {
  check_shape(spectrum.size(), rows, cols, "ift");
  if (rows != cols) throw std::invalid_argument("ift: a 2D spectrum must be square");
  check_step(k_step, "ift");
  return transform(spectrum, rows, cols, 2, k_step, detail::FftDirection::Backward);
}

}  // namespace rtt::field
