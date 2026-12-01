#pragma once

/// @file geometric.hpp
/// Geometric propagation of a hybrid field in a homogeneous medium (ADR 0059, point 2;
/// Fieldtracing `semiclassical.propagate_2d`, paper section 3.4, eq. jacobian_amplitude).
///
/// Each sample of U exp(i psi) is a ray with the local wave vector (grad psi, k_z), k_z =
/// sqrt(k^2 - |grad psi|^2) (Stamnes, PHYS 261 Part 2, Eq. (0.1.6), (0.1.7)). After the plane
/// distance d it lands at rho_2 = rho_1 + d grad psi / k_z and carries
///   U_2 = U_1 / sqrt|J| exp(-i pi mu / 2),   psi_2 = psi_1 + k^2 d / k_z (= k r),
/// with the ray map M = d rho_2 / d rho_1 = I + d (I / k_z + g g^T / k_z^3) H (g = grad psi, H the
/// Hessian of psi), J = det M and mu the number of eigenvalues of M with negative real part
/// (docs/quellen.md, rows "Landepunkt und Jacobi-Matrix" and "Maslov-Index und Phasenfaktor").
/// The transverse wave vector is conserved along a ray, so grad psi_2 = grad psi_1 at the landing
/// point and H_2 = H_1 M^-1. Leading order in 1/k; it fails near caustics (J -> 0).

#include <cstddef>
#include <vector>

#include "rtt/field/types.hpp"

namespace rtt::field {

/// Options of `propagate`.
struct GeometricOptions {
  /// A propagated sample with |J| below this bound gets the status Caustic (dimensionless,
  /// >= 0); its values are still computed. The default is the one of `MeshOptions`.
  double caustic_threshold = 1e-2;
};

/// Result of `propagate`; all columns have one entry per sample of the input.
struct GeometricResult {
  /// Field in the target plane, space domain: points rho_2 in mm, phase psi_2 in rad, gradient
  /// grad psi (unchanged, 1/mm), Hessian H_2 in 1/mm², amplitude U_2; wavelength and index of the
  /// input. Samples that are not propagated have NaN in every column.
  GridlessField field;
  std::vector<double> jacobian;  ///< J = det d rho_2 / d rho_1, signed, dimensionless; NaN if not
                                 ///< propagated
  std::vector<int> maslov;       ///< mu (0, 1 or 2); 0 if not propagated
};

/// Propagates a cloud geometrically by the plane distance `distance_mm` in its medium
/// (k = 2 pi n / lambda). Samples with the status Ok or Caustic are propagated; a Caustic sample
/// stays Caustic, an Ok sample becomes Caustic if |J| < caustic_threshold. A sample with
/// |grad psi| >= k gets the status Evanescent. Samples with any other status keep it. Neither
/// gets values (NaN). A sample with a non-finite gradient keeps its status and gets NaN values;
/// other non-finite columns give non-finite values with the status kept (as in `debye`, only
/// samples with finite columns are usable).
/// @param field cloud in the space domain: points in mm, phase in rad, gradient in 1/mm, Hessian
///        in 1/mm² (its symmetric part is not taken: the matrix enters as given)
/// @param distance_mm plane distance d in mm along +z (negative: backwards)
/// @param options caustic threshold
/// @throws std::invalid_argument if the field is not valid (`validate`) or not in the space
///         domain, distance_mm is not finite, or caustic_threshold is negative or not finite
[[nodiscard]] GeometricResult propagate(const GridlessField& field,
                                        double distance_mm,
                                        const GeometricOptions& options = {});

}  // namespace rtt::field
