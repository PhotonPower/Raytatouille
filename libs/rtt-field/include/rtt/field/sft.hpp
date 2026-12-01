#pragma once

/// @file sft.hpp
/// Semi-analytical Fourier transform (SFT) of a gridded field with a quadratic carrier (ADR 0059,
/// point 2; Fieldtracing `sft.sft_2d`, `sft.inverse_sft_2d`, `chain.sft`, `chain.inverse_sft`;
/// paper section 6.4, eq. sft_formula).
///
/// For E = V exp(i/2 rho^T C rho) with C symmetric and invertible, completing the square gives
/// the exact identity (convention of fourier.hpp)
///   F(k) = (2 pi)^-2 exp(-i/2 k^T C^-1 k) W(C^-1 k),   W = V * g_C,   g_C = exp(i/2 u^T C u),
/// a convolution of V with the chirp g_C ("virtual Fresnel propagation"). W is computed on the
/// grid of V with two FFTs and the analytic transfer function
///   \int g_Q(u) exp(-i kappa.u) d^2 u = 2 pi exp(i pi sigma / 4) / sqrt|det Q|
///                                       exp(-i/2 kappa^T Q^-1 kappa)
/// (DLMF Eq. (7.7.6) per principal axis of Q in the limit Re a -> 0+; docs/quellen.md, row
/// "Semianalytische Fourier-Transformation"), sigma the signature of Q. The result lives on the
/// lattice k = C rho' (rho' the grid of V) and keeps the hybrid form: only the residual may be
/// interpolated, the phase -1/2 k^T C^-1 k is the carrier (ADR 0059, point 4). The transform is
/// periodic over the window; the discretisation error is first order in the step at a hard edge.

#include <cstddef>
#include <functional>
#include <vector>

#include "rtt/field/types.hpp"
#include "rtt/model/validate.hpp"

namespace rtt::field {

/// Options of `sft`.
struct SftOptions {
  double q_min = 4.0;  ///< minimum samples per Fresnel width w_c (`check_sft_sampling`), > 0
};

/// Result of `sft` and `inverse_sft`.
struct SftResult {
  GriddedField field;  ///< transformed grid
  /// field.sft_sampling (location empty), one per violated condition of `check_sft_sampling`
  /// (`sft` only).
  std::vector<model::Diagnostic> warnings;
};

/// The violated sampling conditions of the SFT, per eigenvalue c of C (Fieldtracing
/// `sft.check_sft_sampling`, paper section 6.4), as field.sft_sampling diagnostics (location
/// empty; empty if all hold):
/// - edge resolution: step <= w_c / q_min with the Fresnel width w_c = sqrt(2 / |c|);
/// - transfer chirp: window n step >= 2 pi / (|c| step); otherwise the virtual Fresnel
///   propagation of the highest grid frequencies wraps around the periodic window.
/// @param n samples per axis
/// @param step grid step in mm
/// @param curvature C in 1/mm², symmetric (its symmetric part is used)
/// @param q_min minimum samples per Fresnel width
/// @throws std::invalid_argument if n is 0, step is not finite and > 0, C is not finite or
///         singular, or q_min is not finite and > 0
[[nodiscard]] std::vector<model::Diagnostic> check_sft_sampling(std::size_t n,
                                                                double step,
                                                                const Mat2& curvature,
                                                                double q_min = 4.0);

/// SFT of a plain space grid (lattice I within 1e-12 per entry, as Fieldtracing
/// `GriddedField.plain`, so that the output of `inverse_sft` qualifies) with carrier C: the output
/// is the frequency grid on the lattice L = C (same u grid and step, k = C u in 1/mm) with carrier
/// -C^-1 (mm²) and values W(u) / (2 pi)^2 per component, so that F(k) = values exp(-i/2 k^T C^-1
/// k). The components are transformed one after another (ADR 0059, point 11).
/// @param field space grid: step in mm, carrier C in 1/mm² (symmetric part), lattice I
/// @param options sampling check
/// @throws std::invalid_argument if the field is not valid (`validate`), not in the space domain,
///         the lattice differs from I by more than 1e-12 in an entry, C is singular, or q_min is
///         not finite and > 0
[[nodiscard]] SftResult sft(const GriddedField& field, const SftOptions& options = {});

/// Inverse SFT of a frequency grid with carrier B (mm², symmetric part, invertible) on the
/// lattice k = L u: E(rho) = \int R(k) exp(i/2 k^T B k) exp(i k.rho) d^2 k. Completing the square
/// gives
///   E(rho) = exp(-i/2 rho^T B^-1 rho) |det L| \int R(L u) g_Q(u' - u) d^2 u,   Q = L^T B L,
/// at rho = -B L u'. The output is the space grid on the lattice -B L with carrier -B^-1 (1/mm²);
/// after `sft` alone (B = -C^-1, L = C) it is the original plain grid (lattice I to rounding), and
/// the round trip is exact to rounding.
/// @param field frequency grid: carrier B in mm², lattice L in 1/mm² for a step in mm (any unit
///        of u as long as L u is in 1/mm)
/// @throws std::invalid_argument if the field is not valid (`validate`), not in the frequency
///         domain, or B or L^T B L is singular
[[nodiscard]] SftResult inverse_sft(const GriddedField& field);

/// Covered fraction of each cell of the n x n centred grid (`centered_grid(n, step)` on both
/// axes; row-major, rows y, columns x) by the region `inside(x, y)`: cells are squares of side
/// `step` around each sample, estimated with oversample^2 sub-samples per cell (Fieldtracing
/// `sft.region_weights`). Subpixel weights shrink the discretisation error at a hard edge.
/// @param n samples per axis
/// @param step grid step in mm
/// @param inside region test, (x, y) in mm
/// @param oversample sub-samples per cell and axis (>= 1)
/// @throws std::invalid_argument if n or oversample is 0, step is not finite and > 0, or inside
///         is empty
[[nodiscard]] std::vector<double> region_weights(std::size_t n,
                                                 double step,
                                                 const std::function<bool(double, double)>& inside,
                                                 std::size_t oversample = 8);

/// `region_weights` of the disc x^2 + y^2 <= radius^2.
/// @param n samples per axis
/// @param step grid step in mm
/// @param radius radius of the disc in mm
/// @param oversample sub-samples per cell and axis (>= 1)
/// @throws std::invalid_argument as `region_weights`, or if radius is not finite and > 0
[[nodiscard]] std::vector<double> circular_aperture_weights(std::size_t n,
                                                            double step,
                                                            double radius,
                                                            std::size_t oversample = 8);

}  // namespace rtt::field
