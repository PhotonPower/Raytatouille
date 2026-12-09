#pragma once

/// @file volume.hpp
/// Sampling of the scattering in the volume of a body (ADR 0062, point 2): the free path to the
/// next event, the deflection angle of the Henyey-Greenstein phase function and the new direction.
/// The formulas follow [MCML] = L. Wang, S. L. Jacques, Monte Carlo Modeling of Light Transport in
/// Multi-layered Tissues in Standard C (1992), Chapter 3 (docs/quellen.md).
///
/// Conventions: lengths in mm, the scattering coefficient mu_s in 1/mm, angles in rad, directions
/// are unit vectors in global coordinates. theta is the deflection angle between the old and the
/// new direction, g = <cos theta> in (-1, 1) the anisotropy.

#include "rtt/math/types.hpp"

namespace rtt::nonseq {

/// Free path to the next scattering event, mm: s = -ln(1 - xi) / mu_s for xi in [0, 1)
/// ([MCML] Eq. (3.9a) with mu_t = mu_s, absorption handled separately, ADR 0062, "Hergeleitet").
/// Eq. (3.9b) is the same with xi for 1 - xi; the form with 1 - xi in (0, 1] is finite for xi = 0
/// (s = 0). P{s >= x} = exp(-mu_s x) ([MCML] Eq. (3.7)).
/// @param mu_s  scattering coefficient in 1/mm, finite and > 0
/// @param xi    uniform number in [0, 1)
[[nodiscard]] double free_path(double mu_s, double xi) noexcept;

/// cos theta of the Henyey-Greenstein phase function for xi in [0, 1), the inverse of its
/// distribution function ([MCML] Eq. (3.19)) in the form that is stable for small |g|:
/// a = 2 xi - 1, D = 1 + g a,
/// cos theta = [a (1 + g^2) + (g / 2) ((a^2 + 3) + g^2 (a^2 - 1))] / D^2,
/// equal to Eq. (3.19) algebraically (ADR 0062, "Hergeleitet") but continuous at g = 0, where
/// it gives 2 xi - 1. Clamped to [-1, 1]. Increases with xi for every g.
/// @param g   mean cosine, dimensionless, in (-1, 1)
/// @param xi  uniform number in [0, 1)
[[nodiscard]] double henyey_greenstein_cosine(double g, double xi) noexcept;

/// The same by [MCML] Eq. (3.19) literally, cos theta = (1 / (2 g)) [1 + g^2 - ((1 - g^2) /
/// (1 - g + 2 g xi))^2] for g != 0 and 2 xi - 1 for g = 0, clamped to [-1, 1]; loses precision
/// for small |g|. For comparison in the tests.
[[nodiscard]] double henyey_greenstein_cosine_mcml(double g, double xi) noexcept;

/// The new direction for the old direction `k`, the deflection cos(theta) and the azimuth
/// psi = 2 pi xi_2 ([MCML] Eq. (3.20)): cos(theta) k + sin(theta) (cos(psi) e1 + sin(psi) e2) with
/// e1, e2 a right-handed orthonormal pair perpendicular to k; equivalent to [MCML] Eqs. (3.21),
/// (3.22). Unit vector.
/// @param k          old direction, unit vector
/// @param cos_theta  in [-1, 1]
/// @param psi        rad
[[nodiscard]] math::Vec3 deflect(const math::Vec3& k, double cos_theta, double psi) noexcept;

}  // namespace rtt::nonseq
