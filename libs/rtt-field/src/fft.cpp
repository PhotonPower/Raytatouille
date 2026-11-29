// The only translation unit of rtt-field that includes pocketfft (ADR 0059, point 6, after the
// pattern of ADR 0033, point 1). It defines the same configuration macros as
// rtt-analysis/src/fft.cpp, so both instantiate identical definitions of the header-only
// library (ODR): without its thread pool, without SIMD paths that depend on -m flags, and without
// the plan cache, so the dependency holds no mutable global state (rule 4) and the result
// depends only on the input.
//
// GCC reports middle-end warnings inside the header after inlining into fft2, which the SYSTEM
// include does not cover; see rtt-analysis/src/fft.cpp for the two cases (GCC 16 at -O2:
// -Wnull-dereference; GCC 13 at -O3: -Wmaybe-uninitialized). The suppression covers this
// translation unit, which holds only the wrapper, and is limited to GCC.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

#define POCKETFFT_NO_MULTITHREADING
#define POCKETFFT_NO_VECTORS
#define POCKETFFT_CACHE_SIZE 0

#include "fft.hpp"

#include <pocketfft_hdronly.h>

#include <cstddef>
#include <stdexcept>

namespace rtt::field::detail {

void fft2(std::span<std::complex<double>> data,
          std::size_t rows,
          std::size_t cols,
          FftDirection direction) {
  if (rows == 0 || cols == 0 || data.size() != rows * cols) {
    throw std::invalid_argument("fft2: rows and cols must be positive and match data.size()");
  }
  const pocketfft::shape_t shape{rows, cols};
  // Strides in bytes, row-major.
  const auto row_stride = static_cast<std::ptrdiff_t>(cols * sizeof(std::complex<double>));
  const pocketfft::stride_t stride{row_stride,
                                   static_cast<std::ptrdiff_t>(sizeof(std::complex<double>))};
  const pocketfft::shape_t axes{0, 1};
  // pocketfft FORWARD is sum_j x_j exp(-2 pi i j k / n) per axis (checked in test_fft.cpp); in
  // place, factor 1, one thread.
  pocketfft::c2c(shape, stride, stride, axes, direction == FftDirection::Forward, data.data(),
                 data.data(), 1.0, 1);
}

void fft1(std::span<std::complex<double>> data, FftDirection direction) {
  fft2(data, 1, data.size(), direction);
}

}  // namespace rtt::field::detail

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
