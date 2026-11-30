#pragma once

/// @file focus.hpp
/// Focal fields of converging waves (ADR 0059, point 2; #468; Fieldtracing `fieldtracing.focus`
/// and `chain.airy_alias_error`, paper section 5.3).
///
/// A wave converges from the exit plane z = 0 to a focus at (0, 0, f) in a homogeneous medium of
/// wave number k. On the exit plane it is U(rho) exp(i psi(rho)) with the exactly spherical phase
/// psi = -k (sqrt(f^2 + |rho|^2) - f); aberrations belong to the residual field U. The angular
/// spectrum of this field by the stationary phase, propagated to the plane z = f + dz, gives the
/// Debye integral (derived in docs/quellen.md, row "Debye-Integral", from Stamnes, PHYS 261
/// Part 2, Eqs. (0.1.6) and (0.8.12)):
///
///     E(rho, f + dz) = -(i f exp(i k f) / (2 pi k))
///                      \int_{|k_perp| <= k sin_max} U(rho_s) / cos^2 theta
///                      exp(i (k_perp . rho + k_z dz)) d^2 k_perp,
///
/// rho_s = -f k_perp / k_z the exit-plane point of the ray with transverse wave vector k_perp,
/// k_z = sqrt(k^2 - |k_perp|^2) = k cos theta. Valid for a Fresnel number of the aperture >> 1.
///
/// Units as everywhere: lengths in mm, wave numbers in 1/mm, phases in rad; lateral coordinates
/// (x, y) relative to the axis, z along the axis, dz positive away from the exit plane. Time
/// dependence exp(-i omega t).

#include <cstddef>
#include <functional>
#include <span>
#include <vector>

#include "rtt/field/types.hpp"
#include "rtt/model/validate.hpp"

namespace rtt::field {

/// Residual field U(x, y) of a scalar wave on the exit plane; x, y in mm.
using ScalarResidual = std::function<Complex(double, double)>;
/// Residual field U(x, y) = (U_x, U_y, U_z) of a vector wave on the exit plane; x, y in mm.
using VectorResidual = std::function<CVec3(double, double)>;

/// Options of `debye_focus` and `debye_focus_scalar`.
struct DebyeFocusOptions {
  /// Samples across the diameter of the k-disc (>= 8). The k step is dk = 2 k sin_max / (n - 2);
  /// the focal window n pad times the output step is 2 pi / dk = n lambda / (2 sin_max) roughly.
  std::size_t n = 256;
  /// Zero-padding factor (>= 1); the output grid has n pad samples per axis and the step
  /// 2 pi / (n pad dk) in mm.
  std::size_t pad = 4;
  double defocus_mm = 0.0;  ///< dz in mm, positive away from the exit plane
  /// Weight the cells at the boundary of the k-domain by their covered fraction (recommended);
  /// otherwise a cell counts fully if its centre lies inside.
  bool subpixel = true;
  /// Sub-samples per cell and axis for the covered fraction (>= 1); oversample^2 per cell.
  std::size_t oversample = 8;
  /// Pupil on the exit plane, support(x, y) with x, y in mm, when it is not the centred disc of
  /// the stop (vignetting, an obscuration, a covered part). The k-domain is then
  /// {|k_perp| <= k sin_max} and {k_perp : support(rho_s(k_perp))}. Empty: the disc alone.
  std::function<bool(double, double)> support;
};

/// Focal field of a scalar wave on the centred grid of the plane z = f + dz.
struct FocalField {
  double step = 0.0;  ///< grid step in mm; the coordinates are `centered_grid(n, step)`
  std::size_t n = 0;  ///< samples per axis (n pad of the options)
  /// n * n samples, row-major (rows y, columns x), without the constant phase factor
  /// exp(i phase_offset).
  std::vector<Complex> values;
  double phase_offset = 0.0;  ///< the constant phase k f in rad
};

/// Focal field of a vector wave on the centred grid of the plane z = f + dz.
struct VectorFocalField {
  double step = 0.0;  ///< grid step in mm; the coordinates are `centered_grid(n, step)`
  std::size_t n = 0;  ///< samples per axis (n pad of the options)
  /// n * n samples (E_x, E_y, E_z), row-major (rows y, columns x), without the constant phase
  /// factor exp(i phase_offset).
  std::vector<CVec3> values;
  double phase_offset = 0.0;  ///< the constant phase k f in rad
};

/// Debye integral of a vector wave by FFT (Fieldtracing `focus.debye_focus`; paper eq. debye):
/// the integrand on the centred k grid with step dk, the k-domain weighted per cell, zero-padded
/// to n pad samples and transformed with the 2D `ift` (fourier.hpp). U is evaluated at
/// rho_s = -f k_perp / k_z at the centre of every cell of non-zero weight; boundary cells are
/// evaluated at their centre, so U must be defined up to half a cell diagonal beyond the
/// k-domain (cells of weight 0 are not evaluated). k_z is computed with |k_perp|^2 limited to
/// (k (1 + sin_max) / 2)^2.
/// @param residual U on the exit plane (mm in; same unit out as the field)
/// @param f_mm distance from the exit plane to the focus in mm
/// @param k_per_mm wave number of the medium, 2 pi n / lambda_vac, in 1/mm
/// @param sin_max sine of the marginal-ray angle, NA / n
/// @param options sampling, defocus, boundary weights and pupil support
/// @return field E(rho, f + dz) exp(-i k f), unit of U
/// @throws std::invalid_argument if f_mm or k_per_mm is not finite and > 0, sin_max is not in
///         (0, 1), n < 8, pad or oversample is 0, or defocus_mm is not finite
[[nodiscard]] VectorFocalField debye_focus(const VectorResidual& residual,
                                           double f_mm,
                                           double k_per_mm,
                                           double sin_max,
                                           const DebyeFocusOptions& options = {});

/// `debye_focus` for a scalar wave.
/// @throws as `debye_focus`
[[nodiscard]] FocalField debye_focus_scalar(const ScalarResidual& residual,
                                            double f_mm,
                                            double k_per_mm,
                                            double sin_max,
                                            const DebyeFocusOptions& options = {});

/// Upper bound of the Gauss-Legendre nodes of `richards_wolf` (about 32 MB of node data).
inline constexpr std::size_t kRichardsWolfMaxNodes = 1'000'000;

/// Focal field of an aplanatic lens for x-polarised illumination of unit amplitude (Richards and
/// Wolf; Fieldtracing `focus.richards_wolf`), independent of the FFT path. On the reference sphere
/// E_sphere = sqrt(cos theta) (cos theta cos^2 phi + sin^2 phi, (cos theta - 1) sin phi cos phi,
/// -sin theta cos phi), phi the azimuth of k_perp, and
///
///     E = -(i k f / (2 pi)) \int E_sphere exp(i k (rho sin theta cos(phi - phi_p)
///                                                  + dz cos theta)) dOmega,
///
/// which the angular integral (Caprile, Masullo, Stefani, PyFocus, Eq. (12); DLMF 10.9.2) reduces
/// to E_x = -(i k f / 2)(I_0 + I_2 cos 2 phi_p), E_y = -(i k f / 2) I_2 sin 2 phi_p,
/// E_z = -k f I_1 cos phi_p with I_m = \int_0^theta_max sqrt(cos t) w_m(t) J_m(k rho sin t)
/// exp(i k dz cos t) dt, w_0 = sin t (1 + cos t), w_1 = sin^2 t, w_2 = sin t (1 - cos t)
/// (docs/quellen.md, row "Richards-Wolf"). Same normalisation as `debye_focus` with the exit field
/// U = cos theta E_sphere; the constant phase k f is not included. Gauss-Legendre in theta
/// (rtt::math::gauss_legendre), split into equal panels of at most 500 nodes.
/// @param points points (x, y) in mm in the plane z = f + dz, relative to the axis
/// @param f_mm focal length in mm
/// @param k_per_mm wave number of the medium in 1/mm
/// @param sin_max NA / n
/// @param defocus_mm dz in mm, positive away from the lens
/// @param nodes Gauss-Legendre nodes in theta in total; 0: max(200, floor(8 phase)) with the
///        largest phase k (max |rho| sin_max + |dz| (1 - cos theta_max))
/// @return (E_x, E_y, E_z) per point, unit of the input amplitude
/// @throws std::invalid_argument if f_mm or k_per_mm is not finite and > 0, sin_max is not in
///         (0, 1), defocus_mm or a point is not finite, or the nodes (given or from the phase)
///         exceed kRichardsWolfMaxNodes
[[nodiscard]] std::vector<CVec3> richards_wolf(std::span<const Vec2> points,
                                               double f_mm,
                                               double k_per_mm,
                                               double sin_max,
                                               double defocus_mm = 0.0,
                                               std::size_t nodes = 0);

/// Integral of exp(i k_perp . rho) over the disc |k_perp| <= k_max: 2 pi k_max^2 J_1(x) / x with
/// x = k_max |rho| (AOI chapter 6, Eq. (20); DLMF 10.9.1 and 10.22.1, docs/quellen.md, row
/// "Airy-Muster"); pi k_max^2 for x < 1e-12. In 1/mm^2.
/// @param rho_mm distance from the axis in mm (the sign is ignored)
/// @param k_max_per_mm radius of the disc in 1/mm
/// @throws std::invalid_argument if rho_mm is not finite or k_max_per_mm is not finite and >= 0
[[nodiscard]] double airy_integral(double rho_mm, double k_max_per_mm);

/// Amplitude of the periodic copies of a focal spot at the edge of the target window, relative to
/// the peak (Fieldtracing `chain.airy_alias_error`). The FFT of the Debye integral is periodic
/// with `period_mm`; a point with |x| <= window / 2 sees the nearest copy at the distance
/// r = period - window / 2. Bound: the envelope sqrt(8 / pi) x^(-3/2) of 2 J_1(x) / x at
/// x = k sin_max r, from the leading term of DLMF 10.17.3 (aberration-free spot; a bound for
/// well-corrected systems). Dimensionless; +inf if r <= 0.
/// @param period_mm period of the FFT in mm (n pad times the output step)
/// @param window_mm full width of the region of interest in mm
/// @param k_per_mm wave number of the medium in 1/mm
/// @param sin_max NA / n
/// @throws std::invalid_argument if period_mm or k_per_mm is not finite and > 0, window_mm is not
///         finite and >= 0, or sin_max is not in (0, 1)
[[nodiscard]] double airy_alias_error(double period_mm,
                                      double window_mm,
                                      double k_per_mm,
                                      double sin_max);

/// Options of `debye`.
struct DebyeOptions {
  std::size_t n = 64;   ///< samples across the diameter of the k-disc (>= 8), as DebyeFocusOptions
  std::size_t pad = 4;  ///< zero-padding factor (>= 1), as DebyeFocusOptions
};

/// Result of `debye`.
struct DebyeField {
  /// Field in the target plane z = distance on the centred n pad grid, space domain, with the
  /// constant phase k f included; curvature 0, lattice I, wavelength and index of the input.
  GriddedField field;
  /// Fresnel number of the aperture N_F = a^2 / (lambda f) (Stamnes, PHYS 261 Part 2, section
  /// 0.4.4) with a = f tan theta_max, lambda the wavelength in the medium and f = distance;
  /// dimensionless.
  double fresnel_number = 0.0;
  /// field.debye_small_fresnel (location empty) if 1.5 / N_F > 0.1.
  std::vector<model::Diagnostic> warnings;
};

/// Field near the focus from a cloud on the exit plane by the Debye integral (Fieldtracing
/// `chain.debye`; ADR 0059, point 4). The reference sphere is centred on the axis in the target
/// plane, f = distance. Its phase psi_s = -k (sqrt(f^2 + |rho|^2) - f) is removed from the cloud,
/// and only the rest U exp(i (psi - psi_s)) enters `debye_focus`:
/// - U by linear interpolation on the Delaunay triangles of the samples; outside their convex
///   hull the value of the nearest sample (the k-disc sets the edge there);
/// - psi by its second-order Taylor expansion about the nearest sample (error third order in the
///   distance to it).
/// The k-domain is the disc |k_perp| <= k sin_max cut to the image of the pupil the samples
/// cover (the support, Fieldtracing `chain._support`, issues #79 and #85 there): the union of
/// their Delaunay triangles without triangles across gaps (longest edge above 3 times the
/// spacing; a hull triangle stays if its height is at most 2 spacings), widened around each sample
/// by half its distance to the nearest sample, except for samples on a smooth outline (the rim
/// of a ray-traced pupil). The edge is known to half a sample spacing (first order). Nearest
/// samples and triangles are found with uniform buckets over the cloud (decision on #468).
///
/// Samples are used if their status is Ok or Caustic and point, phase, gradient, Hessian and
/// amplitude are finite; the others are left out (rays lost by `field_from_rays`).
/// @param field cloud on the exit plane z = 0 in the space domain, mm and rad
/// @param distance_mm distance f from the exit plane to the target plane, mm
/// @param sin_max sine of the marginal-ray angle (stop radius a: a / sqrt(a^2 + f^2))
/// @param options sampling of `debye_focus`
/// @throws std::invalid_argument if the field is not valid (`validate`) or not in the space
///         domain, fewer than 3 samples are used or they are collinear, distance_mm is not finite
///         and > 0, or as `debye_focus`
[[nodiscard]] DebyeField debye(const GridlessField& field,
                               double distance_mm,
                               double sin_max,
                               const DebyeOptions& options = {});

}  // namespace rtt::field
