#pragma once

/// @file pft.hpp
/// Pointwise Fourier transform (PFT) of a hybrid field cloud (ADR 0059, point 2; Fieldtracing
/// `pft.pft_2d`, `pft.inverse_pft_2d`, `chain.pft`, `chain.inverse_pft`; paper section 4, eq.
/// pft_final).
///
/// Stationary-phase evaluation of the Fourier integral of U exp(i psi), convention of
/// fourier.hpp, F(k) = (2 pi)^-2 \int E exp(-i k.rho) d^2 rho (Stamnes, PHYS 261 Part 2, Eq.
/// (0.8.12) per principal axis of the Hessian; docs/quellen.md, row "Punktweise
/// Fourier-Transformation"): at the stationary point rho_s with k = grad psi(rho_s),
///   F(k) = U(rho_s) exp(i pi sigma / 4) / (2 pi sqrt|det H|) exp(i psi~(k)),
///   psi~(k) = psi(rho_s) - k.rho_s,  grad psi~ = -rho_s,  Hessian of psi~ = -H^-1
/// (Legendre transform), sigma = sum of the signs of the eigenvalues of H. The inverse transform
/// E(rho) = \int F exp(i k.rho) d^2 k is evaluated the same way with rho = -grad psi~(k_s),
/// psi = psi~ + k.rho, factor 2 pi exp(i pi sigma~ / 4) / sqrt|det H~| and Hessian -H~^-1.
/// Exact for a quadratic phase and constant U; otherwise the relative error is O(1/F) with the
/// local Fresnel number F = |h| L_U^2 (h the smallest eigenvalue of H in magnitude, L_U the
/// length over which U varies). Not valid near edges or caustics of the map.

#include <optional>
#include <vector>

#include "rtt/field/types.hpp"
#include "rtt/model/validate.hpp"

namespace rtt::field {

/// Options of `pft` and `inverse_pft`.
struct PftOptions {
  /// Variation length L_U of the residual: mm for `pft`, 1/mm for `inverse_pft`. If set, the
  /// smallest local Fresnel number min |h| L_U^2 over the transformed samples is checked.
  std::optional<double> length_u;
  double min_fresnel = 10.0;  ///< warn below this Fresnel number (dimensionless, > 0)
};

/// Result of `pft` and `inverse_pft`.
struct PftResult {
  GridlessField field;  ///< transformed cloud, one sample per input sample
  /// field.asymptotic_small_fresnel (location empty) if length_u is set and the smallest local
  /// Fresnel number is below min_fresnel.
  std::vector<model::Diagnostic> warnings;
};

/// Pointwise Fourier transform of a space-domain cloud into the frequency domain: points k =
/// grad psi in 1/mm, phase psi~ in rad, gradient -rho_s in mm, Hessian -H^-1 in mm², amplitude U
/// exp(i pi sigma / 4) / (2 pi sqrt|det H|) per component. Samples with the status Ok or Caustic
/// are transformed (Caustic stays Caustic); a sample with det H = 0 (collimated in one direction:
/// a caustic in k-space) gets the status Caustic and NaN values; samples with any other status
/// keep it with NaN values. A sample with a non-finite Hessian determinant keeps its status and
/// gets NaN values (as in `debye`, only samples with finite columns are usable).
/// @param field cloud in the space domain (mm, rad, 1/mm, 1/mm²); the Hessian is used as given
/// @param options Fresnel-number check (length_u in mm)
/// @throws std::invalid_argument if the field is not valid (`validate`) or not in the space
///         domain, or length_u is set and not finite and > 0, or min_fresnel is not finite and > 0
[[nodiscard]] PftResult pft(const GridlessField& field, const PftOptions& options = {});

/// Inverse pointwise Fourier transform of a frequency-domain cloud into the space domain:
/// points rho = -grad psi~ in mm, phase psi~ + k.rho in rad, gradient k in 1/mm, Hessian
/// -H~^-1 in 1/mm², amplitude 2 pi exp(i pi sigma~ / 4) / sqrt|det H~| times the residual. After
/// `pft` it returns the input (Legendre transform). Status rules as `pft`.
/// @param field cloud in the frequency domain (1/mm, rad, mm, mm²)
/// @param options Fresnel-number check (length_u in 1/mm)
/// @throws std::invalid_argument as `pft`, or if the field is not in the frequency domain
[[nodiscard]] PftResult inverse_pft(const GridlessField& field, const PftOptions& options = {});

}  // namespace rtt::field
