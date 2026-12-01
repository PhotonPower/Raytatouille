#pragma once

/// @file selection.hpp
/// Local figures of merit of field tracing (ADR 0059, point 8; Fieldtracing `selection.*`, paper
/// section 7.1 and 7.4). With #471 part A only the figures the operators log (chain.hpp); the
/// selection rules and the planner follow with part B (decision on #471).
///
/// h is an eigenvalue of the phase Hessian (1/mm² in the space domain); lengths in mm.

namespace rtt::field {

/// Constant of the relative error of the Debye integral, 1.5 / N_F (Fieldtracing table
/// tab:errors; measured, docs/quellen.md, row "Fresnel-Zahl der Apertur").
inline constexpr double kDebyeErrorConstant = 1.5;

/// Fresnel-zone width w = |h|^(-1/2) in mm for a phase-Hessian eigenvalue h in 1/mm² (paper
/// section 7.1); +inf for h = 0.
[[nodiscard]] double fresnel_width(double h) noexcept;

/// Local Fresnel number F = |h| L_U^2 (paper section 7.1), dimensionless; L_U the length in mm over
/// which the residual U varies. The stationary phase (PFT, geometric propagation) has relative
/// corrections of order 1 / F.
[[nodiscard]] double local_fresnel_number(double h, double length_u) noexcept;

/// Ratio of the neglected edge wave to the geometric part, w / (sqrt(2 pi) d_e) (paper eq.
/// edge_ratio, from the asymptotics of the uniform edge solution; docs/quellen.md, row
/// "Kennzahlen"), dimensionless; w the Fresnel width and d_e the distance of the stationary point
/// to the nearest edge, both in mm (d_e > 0).
[[nodiscard]] double edge_wave_ratio(double w, double edge_distance) noexcept;

/// Samples per direction of a direct FFT over the SFT, sqrt(2 F_a) / (pi q) (paper eq.
/// sft_gain), with the Fresnel number of the aperture F_a = |h| a^2 = 2 pi N_F and q the samples
/// per Fresnel width of the SFT grid; dimensionless.
[[nodiscard]] double sft_gain(double fresnel_aperture, double q) noexcept;

/// Relative error of the Debye integral, kDebyeErrorConstant / N_F with the Fresnel number of the
/// aperture N_F = a^2 / (lambda f); +inf for N_F <= 0.
[[nodiscard]] double debye_error(double fresnel_number) noexcept;

}  // namespace rtt::field
