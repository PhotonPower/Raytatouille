#pragma once

/// @file field.hpp
/// Construction and evaluation of hybrid fields (ADR 0059, points 3 and 4; Fieldtracing
/// `field.GridlessField` and `field.GriddedField`; #485).
///
/// Constructors sample analytic phases (sphere, aplanatic lens, quadratic phase); the evaluation
/// follows the interpolation rule of ADR 0059, point 4: only the residual U is interpolated
/// (linearly on the Delaunay triangles), the phase comes from its second-order Taylor expansion
/// about the nearest sample. Units: lengths in mm, wavelengths in µm, phases in rad, gradients in
/// 1/mm, Hessians in 1/mm².

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "rtt/field/types.hpp"

namespace rtt::field {

/// Samples an analytic phase psi at `points` (space domain, status Ok).
/// @param points sample positions in mm
/// @param amplitude residual U per sample
/// @param phase psi(rho) in rad
/// @param gradient grad psi(rho) in 1/mm
/// @param hessian Hessian of psi(rho) in 1/mm²
/// @param wavelength_um vacuum wavelength in µm
/// @param refractive_index index of the medium
/// @throws std::invalid_argument if amplitude.size() != points.size(), a function is empty, or the
///         field is not valid (`validate`)
[[nodiscard]] GridlessField from_phase(std::span<const Vec2> points,
                                       std::span<const CVec3> amplitude,
                                       const std::function<double(const Vec2&)>& phase,
                                       const std::function<Vec2(const Vec2&)>& gradient,
                                       const std::function<Mat2(const Vec2&)>& hessian,
                                       double wavelength_um,
                                       double refractive_index = 1.0);

/// Spherical wave converging to (0, 0, f) for f > 0, diverging from (0, 0, f) for f < 0
/// (Fieldtracing `GridlessField.spherical`): psi = -sgn(f) k (R - |f|), R = sqrt(f^2 + |rho|^2),
/// grad psi = -sgn(f) k rho / R, Hessian -sgn(f) k (I / R - rho rho^T / R^3), k = 2 pi n / lambda.
/// @param points sample positions in mm on the plane z = 0
/// @param amplitude residual U per sample
/// @param f_mm position of the centre on the axis in mm (!= 0)
/// @param wavelength_um vacuum wavelength in µm
/// @param refractive_index index of the medium
/// @throws std::invalid_argument as `from_phase`, or if f_mm is not finite and != 0
[[nodiscard]] GridlessField spherical_field(std::span<const Vec2> points,
                                            std::span<const CVec3> amplitude,
                                            double f_mm,
                                            double wavelength_um,
                                            double refractive_index = 1.0);

/// Exit-plane field of an aplanatic lens focusing a plane wave to (0, 0, f) (Fieldtracing
/// `GridlessField.aplanatic`, paper section 5.3). The lens obeys the sine condition and conserves
/// energy; the ray through rho has tan theta = |rho| / f. With e_rho = rho / |rho|, e_phi = e_z x
/// e_rho and the input polarisation J (its z part dropped, scaled to |J| = amplitude):
///   U = cos^(3/2) theta [(J.e_rho)(cos theta e_rho + sin theta e_z) + (J.e_phi) e_phi],
/// with the phase of `spherical_field`; |U|^2 cos theta dA_exit = |J|^2 dA_pupil, and the Debye
/// integral of U gives the Richards-Wolf field (focus.hpp). On the axis e_rho = x_hat.
/// @param points exit-plane points in mm
/// @param f_mm focal length in mm (> 0)
/// @param wavelength_um vacuum wavelength in µm
/// @param jones input polarisation (default x_hat; the z part is ignored, not zero otherwise)
/// @param refractive_index index of the medium
/// @param amplitude |J| after scaling (finite)
/// @throws std::invalid_argument as `spherical_field`, or if f_mm <= 0, the transverse part of
///         jones is zero or not finite, or amplitude is not finite
[[nodiscard]] GridlessField aplanatic_field(std::span<const Vec2> points,
                                            double f_mm,
                                            double wavelength_um,
                                            const CVec3& jones = CVec3(1.0, 0.0, 0.0),
                                            double refractive_index = 1.0,
                                            double amplitude = 1.0);

/// Quadratic phase psi = 1/2 rho^T C rho, grad psi = C^T rho (rho^T C as Fieldtracing), Hessian C
/// (Fieldtracing `GridlessField.quadratic`).
/// @param points sample positions in mm
/// @param amplitude residual U per sample
/// @param curvature C in 1/mm², symmetric
/// @param wavelength_um vacuum wavelength in µm
/// @param refractive_index index of the medium
/// @throws std::invalid_argument as `from_phase`, or if C is not finite or not symmetric within
///         8 u max|C_ij| (as `validate(GriddedField)`)
[[nodiscard]] GridlessField quadratic_field(std::span<const Vec2> points,
                                            std::span<const CVec3> amplitude,
                                            const Mat2& curvature,
                                            double wavelength_um,
                                            double refractive_index = 1.0);

/// max |k_hat . U| / max |U| over the samples with the status Ok or Caustic and finite columns:
/// zero for a field transverse to its local wave vector (grad psi, k_z) in the space domain, (k,
/// k_z) in the frequency domain (Fieldtracing `transversality_error`); samples with |k_perp| >= k
/// (no real local wave vector) are skipped; 0 without such samples or for U = 0.
/// @throws std::invalid_argument if the field is not valid (`validate`)
[[nodiscard]] double transversality_error(const GridlessField& field);

/// What `residual_at` returns outside the triangles of the samples.
enum class Outside : std::uint8_t {
  Zero,     ///< U = 0
  Nearest,  ///< U of the nearest sample (for integrals whose boundary is applied separately)
};

/// psi at arbitrary points from the second-order Taylor expansion about the nearest sample
/// (Fieldtracing `phase_at`); the error is third order in the distance to it. Only samples with
/// the status Ok or Caustic and finite columns take part (as `debye`); nearest = smallest index
/// among equal distances.
/// @param field cloud (either domain; query in the unit of its points)
/// @param query points
/// @throws std::invalid_argument if the field is not valid (`validate`) or has no usable sample
[[nodiscard]] std::vector<double> phase_at(const GridlessField& field, std::span<const Vec2> query);

/// Residual U at arbitrary points by linear interpolation on the Delaunay triangles of the usable
/// samples (Fieldtracing `residual_at`, method "linear"; the full triangulation as scipy's).
/// @param field cloud (either domain)
/// @param query points
/// @param outside value outside all triangles
/// @throws std::invalid_argument if the field is not valid (`validate`), has fewer than 3 usable
///         samples, or they are collinear
[[nodiscard]] std::vector<CVec3> residual_at(const GridlessField& field,
                                             std::span<const Vec2> query,
                                             Outside outside = Outside::Zero);

/// Resamples a space-domain cloud on the centred n x n grid of `step` with the analytic carrier
/// 1/2 rho^T C rho (Fieldtracing `to_grid`): the values are U exp(i (psi - 1/2 rho^T C rho)) with U
/// from `residual_at` (zero outside) and psi from `phase_at`. The rest of the phase must be
/// resolved: max over the usable samples of |d/dx_j (psi - 1/2 rho^T C rho)| step <= pi.
/// @param field cloud in the space domain
/// @param n samples per axis (> 0)
/// @param step grid step in mm (> 0)
/// @param curvature carrier C in 1/mm² (symmetric)
/// @throws std::invalid_argument as `residual_at`, if the field is not in the space domain, n is
///         0, step is not finite and > 0, C is not finite or not symmetric (as `quadratic_field`),
///         or the rest of the phase is not resolved
[[nodiscard]] GriddedField to_grid(const GridlessField& field,
                                   std::size_t n,
                                   double step,
                                   const Mat2& curvature = Mat2::Zero());

/// Sample positions p = L u of a gridded field, row-major (rows y, columns x): mm in the space
/// domain, 1/mm in the frequency domain.
/// @throws std::invalid_argument if the field is not valid (`validate`)
[[nodiscard]] std::vector<Vec2> sample_points(const GriddedField& field);

/// Carrier phase 1/2 p^T C p in rad at each sample.
/// @throws std::invalid_argument if the field is not valid (`validate`)
[[nodiscard]] std::vector<double> carrier(const GriddedField& field);

/// The physical field values exp(i/2 p^T C p) (Fieldtracing `GriddedField.physical`). The carrier
/// must be resolved by the grid: max |L^T C p| step <= pi.
/// @throws std::invalid_argument if the field is not valid (`validate`) or the carrier is not
///         resolved
[[nodiscard]] std::vector<CVec3> physical(const GriddedField& field);

}  // namespace rtt::field
