#pragma once

/// @file propagation.hpp
/// Exact propagation in a homogeneous medium (ADR 0059, point 2; Fieldtracing
/// `fieldtracing.propagation`, paper section 2): angular spectrum, Rayleigh-Sommerfeld kernel of
/// the first kind and its leading (semiclassical) term.
///
/// Sources lie in z < 0, the field propagates in +z; time dependence exp(-i omega t). Lengths in
/// mm, wave numbers in 1/mm; k = n k_0 is the wave number in the medium. Fourier convention and
/// centred grids as in fourier.hpp.

#include <complex>
#include <cstddef>
#include <span>
#include <vector>

namespace rtt::field {

/// Longitudinal wave number k_z = sqrt(k^2 - |k_perp|^2) with Im k_z >= 0: real for propagating
/// waves (|k_perp| <= k), +i sqrt(|k_perp|^2 - k^2) for evanescent waves, which decay in +z
/// (Stamnes, PHYS 261 Part 2, Eq. (0.1.8)). In 1/mm.
/// @param k_perp_sq |k_perp|^2 = k_x^2 + k_y^2 in 1/mm²
/// @param k wave number of the medium in 1/mm
[[nodiscard]] std::complex<double> longitudinal_wavenumber(double k_perp_sq, double k) noexcept;

/// Propagates samples of a forward field on a 1D centred grid by dz with the angular spectrum:
/// U(x, z + dz) = \int F(k_x) exp(i (k_x x + k_z dz)) dk_x with F the transform of U(x, z)
/// (Stamnes Eq. (0.1.5), (0.1.6), (0.1.9), reduced to one dimension; BSc Optics Eq. (6.9)). Exact
/// up to the sampling; the transform is periodic, so the window must hold the propagated field (no
/// zero padding is added).
/// @param field samples U(x_i, z), i = 0 .. n-1
/// @param step grid step in mm
/// @param k wave number of the medium in 1/mm
/// @param dz propagation distance in mm; negative dz back-propagates, which amplifies evanescent
///        components by exp(kappa |dz|) (ill-posed; rounding noise at high frequencies grows too)
/// @return U(x_i, z + dz) on the same grid
/// @throws std::invalid_argument if field is empty, step is not finite and > 0, k is not finite
///         and > 0, or dz is not finite
[[nodiscard]] std::vector<std::complex<double>> angular_spectrum(
    std::span<const std::complex<double>> field, double step, double k, double dz);

/// Propagates samples of a forward field on an n x n centred grid (row-major, rows y, columns
/// x) by dz with the angular spectrum, U(x, y, z + dz) = \int F(k_x, k_y) exp(i (k_x x + k_y y +
/// k_z dz)) d^2 k (Stamnes Eq. (0.1.5), (0.1.6), (0.1.9)). Same conditions as the 1D form.
/// @param field samples U(x_c, y_r, z) at index r * n + c
/// @param n samples per axis
/// @param step grid step dx = dy in mm
/// @param k wave number of the medium in 1/mm
/// @param dz propagation distance in mm (negative: as in the 1D form)
/// @return U(x_c, y_r, z + dz) on the same grid
/// @throws std::invalid_argument as the 1D form, or if n is 0 or field.size() != n * n
[[nodiscard]] std::vector<std::complex<double>> angular_spectrum(
    std::span<const std::complex<double>> field, std::size_t n, double step, double k, double dz);

/// Rayleigh-Sommerfeld kernel of the first kind,
/// K_d(dx, dy) = d / (2 pi r^2) (1/r - i k) exp(i k r), r = sqrt(d^2 + dx^2 + dy^2):
/// U(x, y, d) = \int U(x', y', 0) K_d(x - x', y - y') dx' dy' is exact for a field with sources
/// in z < 0. K_d = -(1 / 2 pi) d/dz (exp(i k r) / r) at z = d (Stamnes Eq. (0.1.18), (0.1.19)).
/// In 1/mm².
/// @param dx, dy transverse offsets rho_2 - rho_1 in mm
/// @param d distance of the planes in mm, > 0 (not checked: d < 0 flips the sign, r = 0 gives
///        a non-finite value)
/// @param k wave number of the medium in 1/mm
[[nodiscard]] std::complex<double> rayleigh_sommerfeld_kernel(double dx,
                                                              double dy,
                                                              double d,
                                                              double k) noexcept;

/// Leading term of the Rayleigh-Sommerfeld kernel for k r >> 1 (semiclassical, Van Vleck form
/// with S = n r): k d / (2 pi i r^2) exp(i k r) = (1 / (i lambda)) (d / r) exp(i k r) / r with
/// lambda = 2 pi / k (BSc Optics Eq. (6.13), (6.14)). The full kernel is this one times
/// 1 + i / (k r). In 1/mm².
/// @param dx, dy transverse offsets rho_2 - rho_1 in mm
/// @param d distance of the planes in mm, > 0 (not checked, as rayleigh_sommerfeld_kernel)
/// @param k wave number of the medium in 1/mm
[[nodiscard]] std::complex<double> van_vleck_kernel(double dx,
                                                    double dy,
                                                    double d,
                                                    double k) noexcept;

}  // namespace rtt::field
