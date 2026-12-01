#pragma once

/// @file lpia.hpp
/// Local plane interface approximation (LPIA) at one surface (ADR 0059, point 2; Fieldtracing
/// `lpia.*`, paper section 3.2; #485).
///
/// Every sample of a hybrid field U exp(i psi) on the plane z = 0 is a ray with the direction
/// (grad psi, k_z) / k (Stamnes, PHYS 261 Part 2, Eq. (0.1.6), (0.1.7)). At the surface the local
/// plane wave is refracted by the vector law of refraction (de Greve, Eq. (22)) and multiplied by
/// the Fresnel transmission operator T = t_s s s^T + t_p p_out p_in^T in Convention A (Byrnes,
/// arXiv:1603.02720v5, Eq. (6)) with s = k_in x N / |k_in x N|, p = k x s for each wave and N
/// pointing into medium 2. On the output plane the amplitude follows from the conservation of
/// n |U|^2 cos gamma dA along the tube of rays (docs/quellen.md, row "LPIA an einer Fläche").
/// Units: lengths in mm, wave numbers in 1/mm, phases in rad; directions are unit vectors in the
/// frame of the field (+z the axis).

#include <cstddef>
#include <functional>
#include <span>
#include <vector>

#include "rtt/field/types.hpp"
#include "rtt/math/types.hpp"

namespace rtt::field {

/// Fresnel amplitude coefficients in Convention A and the cosine of the transmission angle;
/// beyond the critical angle cos_t is imaginary with Im >= 0 and |r_s| = |r_p| = 1.
struct FresnelCoefficients {
  Complex r_s;
  Complex r_p;
  Complex t_s;
  Complex t_p;
  Complex cos_t;
};

/// Fresnel amplitude coefficients for real indices (Byrnes, Eq. (6), Convention A):
/// r_s = (n1 cos i - n2 cos t)/(n1 cos i + n2 cos t), r_p = (n2 cos i - n1 cos t)/(n2 cos i +
/// n1 cos t), t_s = 2 n1 cos i/(n1 cos i + n2 cos t), t_p = 2 n1 cos i/(n2 cos i + n1 cos t), with
/// cos t = sqrt(1 - (n1/n2)^2 (1 - cos^2 i)) (principal root, Im >= 0).
/// @param n1 refractive index of the incidence medium (> 0)
/// @param n2 refractive index of the transmission medium (> 0)
/// @param cos_i cosine of the angle of incidence, 0 < cos_i <= 1
[[nodiscard]] FresnelCoefficients fresnel(double n1, double n2, double cos_i) noexcept;

/// Result of `refract`.
struct Refraction {
  math::Vec3 k_out;         ///< refracted wave vector in 1/mm; NaN on total reflection
  bool total_reflection{};  ///< no transmitted wave
};

/// Vector law of refraction k_out = k_in + (sqrt(k2^2 - |k_in|^2 + (k_in.N)^2) - k_in.N) N, with N
/// the unit normal turned into medium 2 (k_in.N >= 0). The same law as de Greve, Eq. (22), written
/// for wave vectors (docs/quellen.md, row "LPIA an einer Fläche").
/// @param k_in incident wave vector in 1/mm (|k_in| = n1 k0)
/// @param normal surface normal, any length and orientation (not zero)
/// @param k2 wave number n2 k0 of medium 2 in 1/mm
[[nodiscard]] Refraction refract(const math::Vec3& k_in,
                                 const math::Vec3& normal,
                                 double k2) noexcept;

/// Result of `fresnel_operator`.
struct FresnelOperator {
  math::Vec3 direction;     ///< unit direction of the transmitted wave; NaN on total reflection
  math::CMat3 t;            ///< T = t_s s s^T + t_p p_out p_in^T; zero on total reflection
  bool total_reflection{};  ///< no transmitted wave
};

/// The Fresnel transmission operator acting on the full field vector (Fieldtracing
/// `lpia.fresnel_operator`, paper eq. fresnel_operator). At normal incidence s is the unit vector
/// x_hat x N (or y_hat x N if |N_x| >= 0.9), as in Fieldtracing.
/// @param k_in incident direction or wave vector (only its direction is used; not zero)
/// @param normal surface normal, any length and orientation (not zero)
/// @param n1 refractive index before the surface (> 0)
/// @param n2 refractive index behind the surface (> 0)
[[nodiscard]] FresnelOperator fresnel_operator(const math::Vec3& k_in,
                                               const math::Vec3& normal,
                                               double n1,
                                               double n2) noexcept;

/// Surface z = h(x, y) in mm, x and y in mm.
using Sag = std::function<double(double, double)>;
/// Gradient (dh/dx, dh/dy) of the surface, dimensionless.
using SagGradient = std::function<Vec2(double, double)>;

/// Rays of a field traced through one surface to an output plane; one entry per sample.
struct SurfaceTrace {
  std::vector<Vec2> points;               ///< landing points on the output plane in mm
  std::vector<double> phase;              ///< psi_2 = psi_1 + k0 (n1 L1 + n2 L2) in rad
  std::vector<CVec3> transmitted;         ///< T U_1, the Fresnel operator at the surface point
  std::vector<math::Vec3> direction_in;   ///< unit ray direction before the surface
  std::vector<math::Vec3> direction_out;  ///< unit ray direction behind the surface
  std::vector<double> cos_in;             ///< cos theta_e = direction_in . N (N into medium 2)
  std::vector<double> cos_out;            ///< cos theta_a = direction_out . N
  /// Ok, Caustic (kept from the input), TotalReflection, Evanescent (|grad psi| >= n1 k0),
  /// RayLost (a gradient that is not finite, or no finite intersection or landing point: the
  /// surface was missed), or the status of an input sample that is not Ok or Caustic. Samples
  /// that are not Ok or Caustic have NaN landing point, phase, direction_out and cos_out and zero
  /// `transmitted`; direction_in and cos_in are kept where they exist.
  std::vector<SampleStatus> status;
};

/// Traces the rays of a field on the plane z = 0 through the surface z = h(x, y) to the plane
/// z = z_out (Fieldtracing `lpia.trace_surface`). The intersection solves t s_z = h(rho + t s_perp)
/// by Newton's method from t_0 = h(rho) / s_z with `newton_steps` steps (no convergence test, as
/// Fieldtracing). Medium 1 is the medium of the field (index field.refractive_index).
/// @param field cloud in the space domain on z = 0 (mm, rad, 1/mm); samples with the status Ok
///        or Caustic are traced
/// @param n2 refractive index behind the surface (> 0)
/// @param sag surface in mm; h > 0 over the cloud and below z_out
/// @param sag_gradient gradient of the surface
/// @param z_out output plane in mm behind the surface
/// @param newton_steps Newton steps of the intersection (>= 1)
/// @throws std::invalid_argument if the field is not valid (`validate`) or not in the space
///         domain, n2 or z_out is not finite (n2 > 0), sag or sag_gradient is empty, or
///         newton_steps is 0
[[nodiscard]] SurfaceTrace trace_surface(const GridlessField& field,
                                         double n2,
                                         const Sag& sag,
                                         const SagGradient& sag_gradient,
                                         double z_out,
                                         std::size_t newton_steps = 30);

/// Jacobian matrices d rho_2 / d rho_1 of a ray map on a regular grid of start points (Fieldtracing
/// `lpia.mesh_jacobian`): second-order differences of the landing points, central inside and
/// one-sided of second order on the border (as numpy.gradient with edge_order 2). Row-major
/// (rows y, columns x); entry (c, 0) is d rho_2c / dx, (c, 1) is d rho_2c / dy.
/// @param start regular grid of start points in mm, rows * cols, row-major, step from the first
///        two points of the first row and column
/// @param landing landing points in mm, same layout
/// @param rows samples along y (>= 3)
/// @param cols samples along x (>= 3)
/// @throws std::invalid_argument if rows or cols is below 3, a size differs from rows * cols, or a
///         grid step is not finite and != 0
[[nodiscard]] std::vector<Mat2> grid_jacobian(std::span<const Vec2> start,
                                              std::span<const Vec2> landing,
                                              std::size_t rows,
                                              std::size_t cols);

/// Amplitude on the output plane (paper eq. interface_amplitude):
/// U_2 = sqrt(cos theta_a cos gamma_1 / (cos theta_e cos gamma_2 |J|)) exp(-i pi mu / 2) T U_1,
/// J = det d rho_2 / d rho_1, mu the number of eigenvalues of d rho_2 / d rho_1 with negative real
/// part (caustics between the surface and the plane), cos gamma the z component of the ray
/// direction. NaN for samples whose trace status is not Ok or Caustic.
/// @param trace rays through the surface
/// @param jacobian d rho_2 / d rho_1 per sample (`grid_jacobian` or `mesh_jacobian`)
/// @throws std::invalid_argument if jacobian.size() differs from the number of rays
[[nodiscard]] std::vector<CVec3> interface_amplitude(const SurfaceTrace& trace,
                                                     std::span<const Mat2> jacobian);

}  // namespace rtt::field
