#pragma once

/// @file mesh.hpp
/// Jacobian factor from unstructured ray clouds (ADR 0059, point 2; #466; Fieldtracing
/// `fieldtracing.mesh`, paper section 3.4).
///
/// The ray map rho_1 -> rho_2 (start plane to target plane, lateral coordinates in mm) is known
/// only at the rays. The area ratio J = dA_2/dA_1 = det d rho_2 / d rho_1 is recovered from the
/// neighbours of each ray on a Delaunay mesh of the start points:
/// - `triangulate`: mesh of the start points without triangles over holes and boundary slivers;
/// - `triangle_area_ratio`: signed dA_2/dA_1 per triangle and its start-area-weighted mean per
///   node (first order in the spacing h on irregular clouds);
/// - `fit_derivatives`: first and second derivatives of sampled fields by a quadratic
///   least-squares fit over the two-ring of mesh neighbours (first derivatives O(h^2));
/// - `mesh_jacobian`: d rho_2 / d rho_1, J, the Maslov index and caustic flags.

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "rtt/field/types.hpp"

namespace rtt::field {

/// Triangles of a mesh as point indices, counter-clockwise in the plane of the points.
using Triangles = std::vector<std::array<std::size_t, 3>>;

/// Options of `triangulate` and `mesh_jacobian` (API sketch of Fieldtracing, MeshOptions).
struct MeshOptions {
  /// Drop triangles whose longest edge exceeds this length in mm (gaps, a central obscuration,
  /// long slivers at the hull); none if empty.
  std::optional<double> max_edge_mm;
  /// Illuminated region inside(x, y), x and y in mm: triangles whose centroid or an edge midpoint
  /// lies outside are dropped (exact for known obscurations); none if empty.
  std::function<bool(double, double)> region;
  /// Boundary triangles with shape quality 4 sqrt(3) A / (a^2 + b^2 + c^2) below this value
  /// (1 for an equilateral triangle) are peeled repeatedly; dimensionless.
  double min_quality = 0.2;
  /// Nodes with |J| below this value are flagged as caustic; dimensionless.
  double caustic_threshold = 1e-2;
};

/// Delaunay mesh of a 2D point cloud without triangles over holes (own Bowyer-Watson, ADR 0059,
/// addendum #285). Duplicates of earlier points (also within rounding) get no triangle. On
/// co-circular points (regular grids) the result is a valid triangulation that is Delaunay up to
/// the rounding bound of the predicates. With min_quality below about 0.01, very flat hull
/// triangles of the exact Delaunay triangulation may be missing.
/// @param points start points in mm
/// @param options max_edge_mm, region and min_quality are used
/// @return counter-clockwise triangles
/// @throws std::invalid_argument if fewer than 3 points, a point is not finite, all points are
///         collinear, max_edge_mm is not > 0, or min_quality is negative or not finite
/// @throws std::logic_error on an internal inconsistency of the triangulation
[[nodiscard]] Triangles triangulate(std::span<const Vec2> points, const MeshOptions& options = {});

/// Signed area ratio per triangle and its mean per node.
struct AreaRatio {
  std::vector<double> triangle;  ///< dA_2/dA_1 per triangle, dimensionless; negative if flipped
  std::vector<double> node;      ///< start-area-weighted mean per node, dimensionless; NaN without
                                 ///< triangle
};

/// Signed area ratio dA_2/dA_1 of every triangle (the determinant of the affine map from its
/// start vertices to their landing points) and its start-area-weighted mean per node.
/// @param start start points in mm
/// @param landing landing points of the same rays in mm
/// @param triangles counter-clockwise triangles of `start`
/// @throws std::invalid_argument if the sizes differ or a triangle index is out of range
[[nodiscard]] AreaRatio triangle_area_ratio(std::span<const Vec2> start,
                                            std::span<const Vec2> landing,
                                            const Triangles& triangles);

/// Derivatives of a sampled field from the quadratic fit over the two-ring of mesh neighbours.
struct Derivatives {
  std::size_t components = 0;  ///< components per point, as passed to `fit_derivatives`
  /// d v_c / d(x, y) per node and component, index (i * components + c) * 2 + j; unit of v per mm.
  std::vector<double> gradient;
  /// Second derivatives per node and component, symmetric, index (i * components + c) * 4 +
  /// 2 r + s; unit of v per mm².
  std::vector<double> hessian;
  /// False where fewer than five neighbours or a degenerate neighbourhood leave the fit
  /// undetermined; gradient and hessian are NaN there.
  std::vector<std::uint8_t> valid;
};

/// For every node i, the fit v(rho_j) - v(rho_i) ~ D d + 1/2 d^T Q_c d with d = rho_j - rho_i
/// over the two-ring of mesh neighbours (unweighted least squares, 5 unknowns per component; the
/// node value is kept exactly). First derivatives have error O(h^2), second O(h); quadratic
/// fields are reproduced to rounding.
/// @param points sample positions in mm
/// @param values samples, `components` per point (index i * components + c), any unit
/// @param components number of components per point, > 0
/// @param triangles mesh of `points`; it defines the neighbourhoods, so no fit reaches across a
///        removed obscuration
/// @throws std::invalid_argument if values.size() != points.size() * components, components is
///         0, or a triangle index is out of range
[[nodiscard]] Derivatives fit_derivatives(std::span<const Vec2> points,
                                          std::span<const double> values,
                                          std::size_t components,
                                          const Triangles& triangles);

/// Jacobian of a ray map on an unstructured cloud.
struct CloudJacobian {
  Triangles triangles;                 ///< mesh of the start points
  std::vector<double> triangle_ratio;  ///< signed dA_2/dA_1 per triangle, dimensionless
  std::vector<double> area_ratio;      ///< start-area-weighted mean per node (O(h)), dimensionless
  std::vector<Mat2>
      matrix;  ///< d rho_2 / d rho_1 from the fit (O(h^2)), dimensionless; NaN if invalid
  std::vector<double>
      determinant;          ///< J = det d rho_2 / d rho_1, signed, dimensionless; NaN if invalid
  std::vector<int> maslov;  ///< number of eigenvalues of the matrix with real part < 0
  std::vector<std::uint8_t> caustic;  ///< |J| below the threshold or a sign change of J to a
                                      ///< mesh neighbour; the geometric amplitude fails there
  std::vector<std::uint8_t> valid;    ///< false where the fit is undetermined
};

/// d rho_2 / d rho_1, J, Maslov index mu and caustic flags of a ray cloud. The Maslov index is
/// the number of eigenvalues of d rho_2 / d rho_1 with negative real part (homogeneous medium;
/// line focus mu = 1, point focus mu = 2): in one step through a homogeneous medium it is the
/// number of negative eigenvalues of the phase Hessian at the stationary point, which gives the
/// factor exp(-i pi mu / 2) (derived in docs/quellen.md, row "Maslov-Index und Phasenfaktor",
/// from Stamnes, PHYS 261 Part 2, Eq. (0.8.12), and BSc Optics Eq. (6.13); #467). The real part
/// is used because a fitted matrix can have complex eigenvalues from rounding. Across several
/// caustics of the same eigenvalue only mu mod 2 per eigenvalue is seen. 0 where the fit is
/// invalid.
/// @param start ray start points in mm (any arrangement)
/// @param landing landing points of the same rays on the target plane in mm
/// @param options mesh options (used when `triangles` is empty) and caustic_threshold
/// @param triangles mesh of the start points; built with `triangulate(start, options)` if empty
/// @throws std::invalid_argument as `triangulate`, `triangle_area_ratio` or `fit_derivatives`,
///         or if caustic_threshold is negative or not finite
[[nodiscard]] CloudJacobian mesh_jacobian(std::span<const Vec2> start,
                                          std::span<const Vec2> landing,
                                          const MeshOptions& options = {},
                                          const Triangles& triangles = {});

}  // namespace rtt::field
