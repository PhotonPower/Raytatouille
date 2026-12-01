#pragma once

/// @file edge.hpp
/// Edge diffraction of a truncated hybrid field (ADR 0059; Fieldtracing `edge`, paper section 6,
/// docs/quellen.md, row "Kantenbeugung"). Kirchhoff model: the aperture multiplies the field by
/// its indicator.
///
/// - One dimension (paper section 6.1): the edge integral (1/2 pi) \int_{-inf}^{x_e} U e^{i Phi}
///   dx, Phi = psi - k x (eq. edge_integral), far from the edge ray by the edge wave (eq.
///   keller_gtd), near it by the uniform Fresnel solution E~ = E~_PFT (1/2) erfc(z) (eq.
///   fresnel_edge).
/// - Two dimensions (paper section 6.2): the area integral \iint_Omega U e^{i Phi} d^2 rho, Phi =
///   psi - k.rho, as the PFT terms of the stationary points in Omega plus the boundary-diffraction
///   integral (eq. bdw), and its asymptotics by the critical points of the second kind (edge
///   points with t.grad Phi = 0, relative order k^(-1/2)) and third kind (corners, k^(-1)); with
///   `uniform` the stationary point and a second-kind point that coalesce on a shadow boundary are
///   replaced by the Fresnel factor (eq. fresnel_edge_2d), on polygons also a second-kind point
///   passing a corner.
///
/// Units: rho in mm, k in 1/mm, psi in rad, grad psi in 1/mm, Hessian in 1/mm². Not covered (as in
/// Fieldtracing): the double transition, a stationary point on a corner; there the uniform result
/// is only O(1/k) accurate.

#include <functional>
#include <span>
#include <vector>

#include "rtt/field/types.hpp"

namespace rtt::field {

/// The factor (1/2) erfc(exp(-i pi/4 sgn c) sqrt(|c| / 2) (x_s - x_e)) of the uniform Fresnel
/// solution, eq. fresnel_edge: E~(k) = E~_PFT(k) times this factor for a field kept for x <= x_e.
/// It is 1/2 on the shadow boundary x_s = x_e, tends to 1 in the lit region (x_s < x_e) and to
/// the edge wave in the shadow (paper, "Konsistenz beider Fälle").
/// @param x_s stationary point (mm)
/// @param x_e edge position (mm)
/// @param curvature psi''(x_s) in 1/mm², not 0
/// @throws std::invalid_argument if an argument is not finite or curvature is 0
[[nodiscard]] Complex uniform_edge_factor(double x_s, double x_e, double curvature);

/// Edge wave of a field cut at x_e, eq. keller_gtd:
/// (1/(2 pi i)) U(x_e) / (psi'(x_e) - k) exp(i (psi(x_e) - k x_e)). Diverges on the edge ray
/// k = psi'(x_e) (there use `uniform_edge_factor`).
/// @param amplitude_e U(x_e)
/// @param phase_e psi(x_e) in rad
/// @param gradient_e psi'(x_e) in 1/mm
/// @param x_e edge position (mm)
/// @param k transverse frequency (1/mm)
[[nodiscard]] Complex edge_wave_1d(
    Complex amplitude_e, double phase_e, double gradient_e, double x_e, double k) noexcept;

/// Quadrature nodes on a closed boundary traversed counter-clockwise.
struct BoundaryNodes {
  std::vector<Vec2> points;     ///< node positions (mm)
  std::vector<Vec2> normals;    ///< outward unit normals
  std::vector<double> weights;  ///< arc-length weights (mm)
};

/// Gauss-Legendre nodes on every edge of a counter-clockwise polygon. Each edge is split into
/// equal panels of at most rtt::math::kGaussLegendreMaxNodes nodes (decision on #472), so an
/// edge gets at least `per_edge` nodes (the next multiple of the panel count above it).
/// @param vertices at least 3 corners (mm), counter-clockwise (positive signed area), no two
///        consecutive ones equal
/// @param per_edge nodes per edge, >= 1
/// @throws std::invalid_argument for fewer than 3 or non-finite vertices, a degenerate edge, a
///         clockwise polygon or per_edge < 1
[[nodiscard]] BoundaryNodes polygon_nodes(std::span<const Vec2> vertices, int per_edge = 2000);

/// Equidistant nodes on the circle of `radius` about the origin (trapezoidal rule, spectrally
/// accurate for smooth periodic integrands); the first node at angle 0.
/// @param radius circle radius (mm), finite and > 0
/// @param count number of nodes, >= 3
/// @throws std::invalid_argument otherwise
[[nodiscard]] BoundaryNodes circle_nodes(double radius, int count = 20000);

/// The integrand U e^{i psi} of an aperture integral, as functions of the point rho (mm).
struct ApertureIntegrand {
  std::function<Complex(const Vec2&)> amplitude;  ///< U (smooth)
  std::function<double(const Vec2&)> phase;       ///< psi in rad
  std::function<Vec2(const Vec2&)> gradient;      ///< grad psi in 1/mm
};

/// Boundary-diffraction integral of eq. bdw,
///   \oint U (nu.grad Phi) / (i |grad Phi|^2) e^{i Phi} dl,  Phi = psi - k.rho,
/// by the quadrature `nodes`. Together with the PFT terms of the stationary points inside Omega
/// it approximates \iint_Omega U e^{i Phi} d^2 rho; the neglected term \iint e^{i Phi} div F is one
/// order of 1/k smaller, and zero for U = 1 and an isotropic quadratic psi.
/// @param nodes quadrature nodes of the boundary (points, normals and weights of equal length)
/// @param integrand U, psi and grad psi
/// @param k transverse frequency (1/mm)
/// @return the integral in the unit of U times mm²
/// @throws std::invalid_argument if a function of `integrand` is empty or the lengths of
///         points, normals and weights differ
[[nodiscard]] Complex boundary_integral(const BoundaryNodes& nodes,
                                        const ApertureIntegrand& integrand,
                                        const Vec2& k);

/// Asymptotic contributions to \iint_Omega U e^{i Phi} d^2 rho, Phi = psi - k.rho; each in the
/// unit of U times mm².
struct EdgeTerms {
  /// First kind: the PFT term 2 pi U e^{i Phi} e^{i pi sigma/4} / sqrt|det H| of the stationary
  /// point if it lies inside Omega, else 0; with `uniform` the PFT term times the indicator
  /// smoothed by (1/2) erfc across the edges.
  Complex first{0.0, 0.0};
  /// Second kind: sum over the edge points with t.grad Phi = 0 of
  /// A sqrt(2 pi / |Phi_ll|) e^{i Phi + i pi/4 sgn Phi_ll}, A = U (nu.grad Phi) / (i |grad Phi|^2);
  /// with `uniform` the bounded remainders of eq. fresnel_edge_2d.
  Complex second{0.0, 0.0};
  /// Third kind (polygons only): sum over the edges of [A e^{i Phi} / (i Phi_l)] between the end
  /// points; with `uniform` the bounded corner brackets.
  Complex third{0.0, 0.0};

  /// first + second + third
  [[nodiscard]] Complex sum() const noexcept { return first + second + third; }
};

/// Asymptotics of the aperture integral over a counter-clockwise polygon for a quadratic phase
/// with the constant symmetric Hessian H: every edge then has at most one critical point of the
/// second kind and the corners are those of the third kind (van Kampen 1949). The stationary
/// point is rho_s = H^-1 (k - grad psi(0)). Without `uniform` a term on a shadow boundary or a
/// corner transition divides by zero (inf or NaN). With `uniform` the first two terms stay finite
/// on the shadow boundary of an edge and the third across a corner transition; far from all
/// transitions the sum agrees with the non-uniform one asymptotically.
/// @param vertices at least 3 corners (mm), counter-clockwise
/// @param integrand U, psi and grad psi (psi quadratic)
/// @param hessian H of psi (1/mm²), finite, symmetric and regular
/// @param k transverse frequency (1/mm), finite
/// @param uniform uniform solution across shadow boundaries and corner transitions
/// @throws std::invalid_argument for a bad polygon (as `polygon_nodes`), an empty function, or a
///         non-finite, unsymmetric or singular H, or a non-finite k
[[nodiscard]] EdgeTerms polygon_asymptotics(std::span<const Vec2> vertices,
                                            const ApertureIntegrand& integrand,
                                            const Mat2& hessian,
                                            const Vec2& k,
                                            bool uniform = false);

/// Asymptotics of the aperture integral over the disc |rho| <= radius about the origin for a
/// quadratic phase (constant H). The second-kind points satisfy t.grad Phi = 0 on the circle and
/// are found by bisection to machine precision between sign changes on 4096 equal arcs; a grid
/// node where t.grad Phi is exactly 0 counts as a point itself (both decisions on #472; with an
/// isotropic phase and k along an axis the points lie on grid nodes). There Phi_ll = t^T H t -
/// (nu.grad Phi) / R. `third` stays 0. With `uniform` the terms stay finite on the shadow
/// boundary, as in `polygon_asymptotics`. Limit: for an isotropic H and rho_s = 0 the whole
/// circle is critical and the terms are infinite or NaN.
/// @param radius disc radius (mm), finite and > 0
/// @param integrand U, psi and grad psi (psi quadratic)
/// @param hessian H of psi (1/mm²), finite, symmetric and regular
/// @param k transverse frequency (1/mm), finite
/// @param uniform uniform solution across the shadow boundary
/// @throws std::invalid_argument for a bad radius, an empty function, or a non-finite,
///         unsymmetric or singular H, or a non-finite k
[[nodiscard]] EdgeTerms circle_asymptotics(double radius,
                                           const ApertureIntegrand& integrand,
                                           const Mat2& hessian,
                                           const Vec2& k,
                                           bool uniform = false);

}  // namespace rtt::field
