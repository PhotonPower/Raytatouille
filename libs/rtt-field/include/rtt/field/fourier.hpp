#pragma once

/// @file fourier.hpp
/// Continuous Fourier transform on centred grids (ADR 0059, point 2; Fieldtracing
/// `fieldtracing.fourier`, paper eq. ft_convention).
///
/// Convention (d = 1 or 2 dimensions):
///   F(k) = (2 pi)^-d \int f(x) exp(-i k.x) d^d x,   f(x) = \int F(k) exp(+i k.x) d^d k.
/// It is the angular spectrum of Stamnes, PHYS 261 Lecture Notes Part 2, Eq. (0.1.9), divided by
/// (2 pi)^d, so that the inverse is Eq. (0.1.6) at z = 0 without the factor (1/2 pi)^2; with
/// k = 2 pi xi it equals (2 pi)^-d times the transform of Konijnenberg, Adam, Urbach, BSc Optics,
/// Eq. (E.1) (docs/quellen.md). Time dependence exp(-i omega t) (Stamnes Eq. (0.1.2)).
///
/// Grids are centred: x_i = (i - n/2) dx for i = 0 .. n-1 (integer division), and the conjugate
/// grid is k_m = (m - n/2) dk with dk = 2 pi / (n dx). The samples of f on the x grid map to
/// samples of F on the k grid by a DFT with the index shifted by n/2 and the factor (dx / 2 pi)^d
/// (rectangle rule). The transform is periodic: f must decay inside the window and be sampled
/// finely enough for its spectrum (no zero padding is added).

#include <complex>
#include <cstddef>
#include <span>
#include <vector>

namespace rtt::field {

/// The centred grid (i - n/2) step for i = 0 .. n-1 (integer division), in the unit of `step`.
/// @throws std::invalid_argument if n is 0 or step is not finite
[[nodiscard]] std::vector<double> centered_grid(std::size_t n, double step);

/// The step 2 pi / (n step) of the grid conjugate to `centered_grid(n, step)`: 1/mm for a step
/// in mm and vice versa.
/// @throws std::invalid_argument if n is 0 or step is not finite and > 0
[[nodiscard]] double frequency_step(std::size_t n, double step);

/// Fourier transform of samples on a 1D centred grid: F(k_m), convention (2 pi)^-1 \int f
/// exp(-i k x) dx, on the conjugate grid (`centered_grid(n, frequency_step(n, step))`).
/// @param f samples f(x_i), i = 0 .. n-1
/// @param step grid step dx in mm (or 1/mm for a transform from the frequency domain)
/// @throws std::invalid_argument if f is empty or step is not finite and > 0
[[nodiscard]] std::vector<std::complex<double>> ft(std::span<const std::complex<double>> f,
                                                   double step);

/// Fourier transform of samples on a 2D centred grid, rows x cols, row-major (rows y, columns
/// x), both axes with the same step: F(k), convention (2 pi)^-2 \int f exp(-i k.x) d^2 x. The
/// result lies on k_x = `centered_grid(cols, frequency_step(cols, step))` and k_y =
/// `centered_grid(rows, frequency_step(rows, step))`; for rows != cols the two k steps differ,
/// and the 2D `ift` (one k step) cannot invert it.
/// @param f samples f(x_c, y_r) at index r * cols + c
/// @param rows samples along y
/// @param cols samples along x
/// @param step grid step dx = dy in mm (or 1/mm for a transform from the frequency domain)
/// @throws std::invalid_argument if rows or cols is 0, f.size() != rows * cols, or step is not
///         finite and > 0
[[nodiscard]] std::vector<std::complex<double>> ft(std::span<const std::complex<double>> f,
                                                   std::size_t rows,
                                                   std::size_t cols,
                                                   double step);

/// Inverse of the 1D `ft`: f(x_i) = \int F(k) exp(i k x) dk sampled on the conjugate grid.
/// @param spectrum samples F(k_m), m = 0 .. n-1
/// @param k_step frequency step dk in 1/mm (or mm)
/// @throws std::invalid_argument if spectrum is empty or k_step is not finite and > 0
[[nodiscard]] std::vector<std::complex<double>> ift(std::span<const std::complex<double>> spectrum,
                                                    double k_step);

/// Inverse of the 2D `ft`, rows x cols, row-major, with the same k_step on both axes. The grids
/// conjugate to a non-square array have different steps 2 pi / (n dx) per axis, so the array
/// must be square (Fieldtracing takes one step as well, without the check).
/// @param spectrum samples F(k_x, k_y) at index r * cols + c
/// @param rows samples along k_y
/// @param cols samples along k_x, equal to rows
/// @param k_step frequency step dk in 1/mm (or mm)
/// @throws std::invalid_argument as the 2D `ft`, or if rows != cols
[[nodiscard]] std::vector<std::complex<double>> ift(std::span<const std::complex<double>> spectrum,
                                                    std::size_t rows,
                                                    std::size_t cols,
                                                    double k_step);

}  // namespace rtt::field
