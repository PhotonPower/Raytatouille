#pragma once

// Complementary error function on the diagonals of the complex plane, for the uniform edge
// solutions of edge.hpp (decision on #472: Fresnel integrals of a real argument, internal to
// rtt-field). Not part of the public API.

#include <complex>

namespace rtt::field::detail {

/// erfc(z) for z = exp(-i pi/4 sign) u, u real, sign = +1 or -1: the arguments of the uniform
/// Fresnel solutions (Fieldtracing paper, eqs. fresnel_edge and fresnel_edge_2d). On these lines
/// erfc is the Fresnel integral of a real argument, NIST DLMF Eqs. (7.5.7), (7.5.8) for the
/// series part and (7.5.10) for the auxiliary functions f, g (docs/quellen.md, row
/// "Fehlerfunktion auf der Diagonale"):
///  - |u| <= 2: erfc z = 1 - erf z with the Maclaurin series of DLMF Eq. (7.6.1); on the diagonal
///    z^2 = -i sign u^2 is imaginary, so the terms grow at most like exp(u^2) (cancellation
///    below 1e-14);
///  - u > 2: the continued fraction DLMF Eq. (7.9.2) (Re z > 0), 40 levels, evaluated from the
///    tail; exp(-z^2) = exp(i sign u^2) exactly on the unit circle;
///  - u < -2: erfc(-z) = 2 - erfc(z), DLMF Eq. (7.4.2).
/// Relative error about 1e-14, at large |u| limited by the rounding of the phase u^2 (about
/// u^2 * 1e-16). NaN for a non-finite u.
/// @param u real coordinate along the diagonal (dimensionless)
/// @param sign +1 for z = exp(-i pi/4) u, -1 for z = exp(+i pi/4) u; any other value counts by
///        its sign (0 is not allowed and gives NaN)
[[nodiscard]] std::complex<double> erfc_diagonal(double u, double sign) noexcept;

}  // namespace rtt::field::detail
