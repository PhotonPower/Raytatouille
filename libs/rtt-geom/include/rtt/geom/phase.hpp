#pragma once

/// @file phase.hpp
/// Phase functions of the phase layers of a surface and their gradient (ADR 0025, #126).
///
/// Conventions (ADR 0025, point 1; docs/architecture.md):
/// - The phase phi(x, y) is in rad, a function of the local surface coordinates (x, y) in mm,
///   i.e. of the lateral position, not of the arc length on a curved surface. It describes a
///   wavelength-independent groove structure: phi / (2 pi) is the characteristic function F of
///   M. Mansuripur, Proc. SPIE 6620, 66200N (2007), Sec. 2 (F counts periods).
/// - The phase of a surface is the sum of its layers (phase(), phase_grad()).
/// - Sign: phi grows along the gradient; order m adds m phi lambda_0 / (2 pi) to the optical
///   path (a larger phase is a delay, ADR 0025, point 3) and m lambda_0 / (2 pi) times the
///   tangential gradient to n t (ADR 0025, point 2, Mansuripur Eq. (7b)).
/// - The model (rtt::model::LinearGrating, RadialPhase, ChirpedGrating) and the file format store
///   the same numbers: lines per mm, coefficients in rad (no factor 2 pi, not in waves),
///   coefficient k for rho^(2k) starting at k = 1; the chirped grating its frequency
///   coefficients G_k in 1/mm for (u/R)^k starting at k = 0. A conversion only turns parameters
///   into values and orientation_deg into rad, without a factor 2 pi and without a change of sign.
/// - Gradients are in rad/mm. The functions do not throw; input errors are rejected by the
///   constructors (std::invalid_argument).

#include <cassert>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

#include "rtt/math/real.hpp"
#include "rtt/math/types.hpp"

namespace rtt::geom {

/// Straight-line grating: phi = 2 pi G (x cos psi + y sin psi) (ADR 0025, point 1). The grating
/// vector (cos psi, sin psi) is normal to the grooves; psi = 0 puts the grooves parallel to the
/// local y axis. phi(0, 0) = 0.
template <rtt::math::Real T>
class LinearGratingPhase {
 public:
  /// @param lines_per_mm G in 1/mm, finite (a negative G reverses the grating vector)
  /// @param orientation  psi in rad, from the local x axis towards the local y axis (right-handed
  ///                     about the local +z axis), finite
  /// @throws std::invalid_argument if a value is not finite
  LinearGratingPhase(T lines_per_mm, T orientation);

  /// G in 1/mm.
  [[nodiscard]] T lines_per_mm() const noexcept { return lines_per_mm_; }
  /// psi in rad.
  [[nodiscard]] T orientation() const noexcept { return orientation_; }

  /// phi(x, y) in rad at the local point (x, y) in mm.
  [[nodiscard]] T phase(T x, T y) const noexcept { return gx_ * x + gy_ * y; }

  /// (dphi/dx, dphi/dy) = 2 pi G (cos psi, sin psi) in rad/mm, independent of (x, y).
  [[nodiscard]] std::pair<T, T> grad(T /*x*/, T /*y*/) const noexcept { return {gx_, gy_}; }

 private:
  T lines_per_mm_;
  T orientation_;
  T gx_;  ///< 2 pi G cos psi, rad/mm
  T gy_;  ///< 2 pi G sin psi, rad/mm
};

/// Rotationally symmetric phase phi = sum_k c_k rho^(2k), k = 1..N, rho = r / R with
/// r^2 = x^2 + y^2 and R the normalization radius (ADR 0025, point 1). With u = rho^2 the
/// gradient is (2 x / R^2, 2 y / R^2) dphi/du, dphi/du = sum_k k c_k u^(k-1); it is regular at
/// r = 0.
///
/// Relation to Mansuripur, Proc. SPIE 6620, 66200N (2007), Eq. (9), F(r) = sum_n a_n r^n:
/// phi = 2 pi F gives a_n = c_(n/2) / (2 pi R^n) for even n >= 2 and a_n = 0 otherwise
/// (including a_0: phi has no constant term).
template <rtt::math::Real T>
class RadialPhasePolynomial {
 public:
  /// @param normalization_radius R in mm, finite and > 0
  /// @param coefficients         c_1, c_2, ... in rad for rho^2, rho^4, ...; finite; may be
  ///                             empty (phi = 0)
  /// @throws std::invalid_argument for R <= 0 or a value that is not finite
  RadialPhasePolynomial(T normalization_radius, std::vector<T> coefficients);

  /// R in mm.
  [[nodiscard]] T normalization_radius() const noexcept { return radius_; }
  /// c_1, c_2, ... in rad.
  [[nodiscard]] const std::vector<T>& coefficients() const noexcept { return coefficients_; }

  /// phi(x, y) in rad at the local point (x, y) in mm.
  [[nodiscard]] T phase(T x, T y) const noexcept;

  /// (dphi/dx, dphi/dy) in rad/mm at (x, y) in mm.
  [[nodiscard]] std::pair<T, T> grad(T x, T y) const noexcept;

 private:
  T radius_;
  std::vector<T> coefficients_;
};

/// Grating with a polynomial line density along its grating vector (ADR 0058, point 2):
/// G(u) = sum_k G_k s^k, k = 0..N, s = u / R, u = x cos psi + y sin psi, and
/// phi = 2 pi integral_0^u G du' = 2 pi u sum_k G_k s^k / (k + 1), so phi(0, 0) = 0 and
/// grad phi = 2 pi G(u) (cos psi, sin psi). The term k = 0 is computed exactly as
/// LinearGratingPhase(G_0, psi); the others are added only if present (ADR 0058, point 3), so a
/// grating with only G_0 is bitwise the linear grating. The local grating equation (ADR 0025,
/// point 2) holds for a line density that varies with position (M. Mansuripur, Proc. SPIE 6620,
/// 66200N (2007), Eq. (7b)).
template <rtt::math::Real T>
class ChirpedGratingPhase {
 public:
  /// @param lines_per_mm         G_0, G_1, ... in 1/mm for s^0, s^1, ...; finite, at least one
  /// @param normalization_radius R in mm, finite and > 0
  /// @param orientation          psi in rad, from the local x axis towards the local y axis,
  ///                             finite
  /// @throws std::invalid_argument for an empty list, R <= 0 or a value that is not finite
  ChirpedGratingPhase(std::vector<T> lines_per_mm, T normalization_radius, T orientation);

  /// G_0, G_1, ... in 1/mm.
  [[nodiscard]] const std::vector<T>& lines_per_mm() const noexcept { return lines_per_mm_; }
  /// R in mm.
  [[nodiscard]] T normalization_radius() const noexcept { return radius_; }
  /// psi in rad.
  [[nodiscard]] T orientation() const noexcept { return orientation_; }

  /// phi(x, y) in rad at the local point (x, y) in mm.
  [[nodiscard]] T phase(T x, T y) const noexcept;

  /// (dphi/dx, dphi/dy) = 2 pi G(u) (cos psi, sin psi) in rad/mm at (x, y) in mm.
  [[nodiscard]] std::pair<T, T> grad(T x, T y) const noexcept;

 private:
  std::vector<T> lines_per_mm_;
  T radius_;
  T orientation_;
  T cos_;  ///< cos psi
  T sin_;  ///< sin psi
  T gx_;   ///< 2 pi G_0 cos psi, rad/mm, as LinearGratingPhase
  T gy_;   ///< 2 pi G_0 sin psi, rad/mm
};

/// One phase layer of a surface.
template <rtt::math::Real T>
using PhaseFunction =
    std::variant<LinearGratingPhase<T>, RadialPhasePolynomial<T>, ChirpedGratingPhase<T>>;

/// Phase of a surface: the sum of its layers at (x, y) in mm, in rad; 0 without layers.
template <rtt::math::Real T>
[[nodiscard]] T phase(std::span<const PhaseFunction<T>> layers, T x, T y) noexcept;

/// Gradient of the phase of a surface: the sum of the layer gradients at (x, y) in mm, in
/// rad/mm; (0, 0) without layers.
template <rtt::math::Real T>
[[nodiscard]] std::pair<T, T> phase_grad(std::span<const PhaseFunction<T>> layers,
                                         T x,
                                         T y) noexcept;

/// Tangential part g_par = (I - N N^T) g of the lateral phase gradient g = (gx, gy, 0) at a
/// point with unit normal N, all in local surface coordinates (ADR 0025, point 2). This is the
/// surface gradient of phi: g_par . dr = dphi for every tangential displacement dr. On a
/// surface of revolution with rotationally symmetric phi it equals Mansuripur, Proc. SPIE 6620,
/// 66200N (2007), Eq. (11), dF/ds = (dF/dr) / sqrt(1 + (dh/dr)^2), along the meridional tangent.
/// @param g           (dphi/dx, dphi/dy) in rad/mm
/// @param unit_normal N, |N| = 1 (either orientation; assert in the debug build)
/// @return g_par in rad/mm
template <rtt::math::Real T>
[[nodiscard]] math::Vec3T<T> tangential_gradient(std::pair<T, T> g,
                                                 const math::Vec3T<T>& unit_normal) noexcept;

// ------------------------------------------------------------------- implementation -----

template <rtt::math::Real T>
LinearGratingPhase<T>::LinearGratingPhase(T lines_per_mm, T orientation)
    : lines_per_mm_(lines_per_mm), orientation_(orientation), gx_(T(0)), gy_(T(0)) {
  using std::cos;
  using std::isfinite;
  using std::sin;
  if (!isfinite(lines_per_mm) || !isfinite(orientation)) {
    throw std::invalid_argument("geom: grating lines_per_mm and orientation must be finite");
  }
  const T k = T(2.0 * std::numbers::pi) * lines_per_mm;
  gx_ = k * cos(orientation);
  gy_ = k * sin(orientation);
}

template <rtt::math::Real T>
RadialPhasePolynomial<T>::RadialPhasePolynomial(T normalization_radius, std::vector<T> coefficients)
    : radius_(normalization_radius), coefficients_(std::move(coefficients)) {
  using std::isfinite;
  if (!isfinite(radius_) || !(radius_ > T(0))) {
    throw std::invalid_argument("geom: radial phase normalization_radius must be finite and > 0");
  }
  for (const T& c : coefficients_) {
    if (!isfinite(c)) {
      throw std::invalid_argument("geom: radial phase coefficients must be finite");
    }
  }
}

template <rtt::math::Real T>
T RadialPhasePolynomial<T>::phase(T x, T y) const noexcept {
  // phi = sum_k c_k u^k = u (c_1 + u (c_2 + ...)), Horner's scheme in u = rho^2.
  const T u = (x * x + y * y) / (radius_ * radius_);
  T acc = T(0);
  for (std::size_t k = coefficients_.size(); k > 0; --k) {
    acc = acc * u + coefficients_[k - 1];
  }
  return acc * u;
}

template <rtt::math::Real T>
std::pair<T, T> RadialPhasePolynomial<T>::grad(T x, T y) const noexcept {
  // dphi/dx = dphi/du * du/dx with du/dx = 2 x / R^2 (same for y);
  // dphi/du = sum_k k c_k u^(k-1), Horner's scheme in u.
  const T r2 = radius_ * radius_;
  const T u = (x * x + y * y) / r2;
  T dphi_du = T(0);
  for (std::size_t k = coefficients_.size(); k > 0; --k) {
    dphi_du = dphi_du * u + T(static_cast<double>(k)) * coefficients_[k - 1];
  }
  const T scale = T(2) * dphi_du / r2;
  return {scale * x, scale * y};
}

template <rtt::math::Real T>
ChirpedGratingPhase<T>::ChirpedGratingPhase(std::vector<T> lines_per_mm,
                                            T normalization_radius,
                                            T orientation)
    : lines_per_mm_(std::move(lines_per_mm)),
      radius_(normalization_radius),
      orientation_(orientation),
      cos_(T(1)),
      sin_(T(0)),
      gx_(T(0)),
      gy_(T(0)) {
  using std::cos;
  using std::isfinite;
  using std::sin;
  if (lines_per_mm_.empty()) {
    throw std::invalid_argument("geom: chirped grating needs at least one lines_per_mm value");
  }
  for (const T& g : lines_per_mm_) {
    if (!isfinite(g)) throw std::invalid_argument("geom: chirped grating lines_per_mm not finite");
  }
  if (!isfinite(radius_) || !(radius_ > T(0))) {
    throw std::invalid_argument("geom: chirped grating normalization_radius must be > 0");
  }
  if (!isfinite(orientation)) {
    throw std::invalid_argument("geom: chirped grating orientation must be finite");
  }
  cos_ = cos(orientation);
  sin_ = sin(orientation);
  // As LinearGratingPhase(G_0, psi), so that only G_0 gives the same bits (ADR 0058, point 3).
  const T k = T(2.0 * std::numbers::pi) * lines_per_mm_[0];
  gx_ = k * cos_;
  gy_ = k * sin_;
}

template <rtt::math::Real T>
T ChirpedGratingPhase<T>::phase(T x, T y) const noexcept {
  const T linear = gx_ * x + gy_ * y;
  if (lines_per_mm_.size() == 1) return linear;
  // 2 pi u sum_{k>=1} G_k s^k / (k + 1) = 2 pi u s (G_1/2 + s (G_2/3 + ...)), Horner in s.
  const T u = x * cos_ + y * sin_;
  const T s = u / radius_;
  T acc = T(0);
  for (std::size_t k = lines_per_mm_.size() - 1; k >= 1; --k) {
    acc = acc * s + lines_per_mm_[k] / T(static_cast<double>(k + 1));
  }
  return linear + T(2.0 * std::numbers::pi) * u * s * acc;
}

template <rtt::math::Real T>
std::pair<T, T> ChirpedGratingPhase<T>::grad(T x, T y) const noexcept {
  if (lines_per_mm_.size() == 1) return {gx_, gy_};
  // 2 pi (sum_{k>=1} G_k s^k) (cos psi, sin psi) = 2 pi s (G_1 + s (G_2 + ...)), Horner in s.
  const T s = (x * cos_ + y * sin_) / radius_;
  T acc = T(0);
  for (std::size_t k = lines_per_mm_.size() - 1; k >= 1; --k) acc = acc * s + lines_per_mm_[k];
  const T higher = T(2.0 * std::numbers::pi) * s * acc;
  return {gx_ + higher * cos_, gy_ + higher * sin_};
}

template <rtt::math::Real T>
T phase(std::span<const PhaseFunction<T>> layers, T x, T y) noexcept {
  T sum = T(0);
  for (const PhaseFunction<T>& layer : layers) {
    // std::get_if instead of std::visit: visit may throw (valueless variant), get_if does not.
    if (const auto* grating = std::get_if<LinearGratingPhase<T>>(&layer)) {
      sum += grating->phase(x, y);
    } else if (const auto* radial = std::get_if<RadialPhasePolynomial<T>>(&layer)) {
      sum += radial->phase(x, y);
    } else if (const auto* chirped = std::get_if<ChirpedGratingPhase<T>>(&layer)) {
      sum += chirped->phase(x, y);
    }
  }
  return sum;
}

template <rtt::math::Real T>
std::pair<T, T> phase_grad(std::span<const PhaseFunction<T>> layers, T x, T y) noexcept {
  T gx = T(0);
  T gy = T(0);
  for (const PhaseFunction<T>& layer : layers) {
    std::pair<T, T> g{T(0), T(0)};
    if (const auto* grating = std::get_if<LinearGratingPhase<T>>(&layer)) {
      g = grating->grad(x, y);
    } else if (const auto* radial = std::get_if<RadialPhasePolynomial<T>>(&layer)) {
      g = radial->grad(x, y);
    } else if (const auto* chirped = std::get_if<ChirpedGratingPhase<T>>(&layer)) {
      g = chirped->grad(x, y);
    }
    gx += g.first;
    gy += g.second;
  }
  return {gx, gy};
}

template <rtt::math::Real T>
math::Vec3T<T> tangential_gradient(std::pair<T, T> g, const math::Vec3T<T>& unit_normal) noexcept {
  using std::abs;
  // Precondition |N| = 1, checked in the debug build (docs/architecture.md, error handling of
  // the kernels); a normalised vector deviates by a few ulp.
  assert(abs(unit_normal.squaredNorm() - T(1)) <= T(1e-12));
  const math::Vec3T<T> lateral(g.first, g.second, T(0));
  return lateral - unit_normal * unit_normal.dot(lateral);
}

}  // namespace rtt::geom
