#pragma once

/// @file fft.hpp
/// Internal discrete Fourier transform of rtt-field (ADR 0059, point 6): a thin wrapper around
/// pocketfft after the pattern of ADR 0033, point 1, which only fft.cpp includes. Not part of
/// the public API. The Fourier convention of the physics building blocks ((2 pi)^-d, centred
/// grids) is built on top of it with #465.

#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>

namespace rtt::field::detail {

/// Direction of the transform.
enum class FftDirection : std::uint8_t {
  Forward,   ///< y_k = sum_j x_j exp(-2 pi i j k / n) along each axis
  Backward,  ///< y_k = sum_j x_j exp(+2 pi i j k / n) along each axis
};

/// Two-dimensional complex DFT in place, unnormalised: Backward(Forward(x)) = rows * cols * x.
/// `data` is row-major, rows x cols (index r * cols + c); both axes are transformed. Any length
/// (mixed radix, Bluestein for large prime factors). Single-threaded, without global state and
/// without a plan cache; the result depends only on the input (bitwise the same on every call
/// and thread).
/// @throws std::invalid_argument if rows or cols is 0 or data.size() != rows * cols
void fft2(std::span<std::complex<double>> data,
          std::size_t rows,
          std::size_t cols,
          FftDirection direction);

/// One-dimensional complex DFT in place: fft2 with one row.
/// @throws std::invalid_argument if data is empty
void fft1(std::span<std::complex<double>> data, FftDirection direction);

}  // namespace rtt::field::detail
