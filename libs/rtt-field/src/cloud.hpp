#pragma once

// Search structures over a 2D point cloud and its Delaunay triangles (#468; internal, not part
// of the public API): nearest sample, point location with barycentric weights, and the pupil the
// samples cover (Fieldtracing `chain._support`, `chain._on_smooth_outline` and the C++
// `SupportTest` in `cpp/mesh_module.cpp`, Stand 26be0ed). Uniform buckets over the bounding box
// of the cloud, about two samples per bucket (decision on #468: no nanoflann).

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "rtt/field/mesh.hpp"
#include "rtt/field/types.hpp"

namespace rtt::field::detail {

/// True if sample i of `field` carries a field for the Debye integral: status Ok or Caustic and
/// point, phase, gradient, Hessian and amplitude finite (the rays that arrived, as Fieldtracing's
/// live rays; `field_from_rays` keeps lost rays as NaN rows).
[[nodiscard]] bool usable_sample(const GridlessField& field, std::size_t i);

/// True if sample i of `field` can start a ray (`trace_field_from`, `trace_system_field`):
/// status Ok or Caustic and point, phase, gradient and amplitude finite; the Hessian is not
/// needed.
[[nodiscard]] bool can_launch(const GridlessField& field, std::size_t i);

/// Point location in a triangle: its index and the barycentric weights of its three corners.
struct Location {
  std::size_t triangle = 0;
  std::array<double, 3> weights{};  ///< sum 1; q = sum_c weights[c] corner_c
};

/// Buckets over a point cloud and its triangles. Deterministic: ties go to the smaller index.
/// `debye` builds it on the full Delaunay triangulation of `triangulate` with min_quality 0; that
/// may miss very flat hull triangles of the exact Delaunay triangulation (mesh.hpp), where the
/// reach of the nearest sample then decides (an edge error of first order, as the support's).
class CloudIndex {
 public:
  /// @param points the samples (finite), at least one
  /// @param triangles triangles of `points` (counter-clockwise or not), indices in range
  CloudIndex(std::span<const Vec2> points, Triangles triangles);

  /// Index of the sample nearest to q (Euclidean); the smallest index among equal distances.
  [[nodiscard]] std::size_t nearest(const Vec2& q) const;

  /// Distance from sample i to the nearest other sample (0 for a duplicate; +inf for a single
  /// sample), as the second neighbour of a KD-tree query with k = 2.
  [[nodiscard]] double spacing(std::size_t i) const;

  /// The first triangle (in index order) that contains q, with the tolerance of scipy's
  /// find_simplex (barycentric weights >= -100 eps); none outside all triangles.
  [[nodiscard]] std::optional<Location> locate(const Vec2& q) const;

  /// `locate` with a hint, for many queries close to each other: a walk from triangle `hint`
  /// across neighbouring triangles; a triangle that contains q with every weight above the
  /// tolerance is returned without a search, otherwise the full search of `locate(q)` decides.
  /// `hint` becomes the triangle returned. The result equals `locate(q)` except for q within the
  /// tolerance band of an edge of a neighbouring triangle, where both triangles contain q and
  /// interpolate the same value up to rounding. Deterministic for a fixed order of queries.
  [[nodiscard]] std::optional<Location> locate(const Vec2& q, std::size_t& hint) const;

  /// No neighbour (an edge on the outline).
  static constexpr std::size_t kNone = static_cast<std::size_t>(-1);

  /// The triangle across edge e (corners e and e + 1) of triangle t, or kNone.
  [[nodiscard]] std::size_t neighbour(std::size_t t, std::size_t e) const;

  /// Barycentric weights of q in triangle t (they may be negative outside it); none for a
  /// degenerate triangle.
  [[nodiscard]] std::optional<std::array<double, 3>> barycentric(std::size_t t,
                                                                 const Vec2& q) const;

  [[nodiscard]] const std::vector<Vec2>& points() const noexcept { return points_; }
  [[nodiscard]] const Triangles& triangles() const noexcept { return triangles_; }

  /// Distance from q to the bounding box of the bucket grid (0 inside).
  [[nodiscard]] double outside_distance(const Vec2& q) const;

  /// Index of the sample nearest to sample i other than i itself (the second neighbour of a
  /// KD-tree query with k = 2); none for a single sample.
  [[nodiscard]] std::optional<std::size_t> nearest_other(std::size_t i) const;

  /// Index of the sample nearest to q among those within `radius` of q (the search stops at
  /// that radius); none if there is no sample within it.
  [[nodiscard]] std::optional<std::size_t> nearest_within(const Vec2& q, double radius) const;

 private:
  [[nodiscard]] long cell_x(double x) const;
  [[nodiscard]] long cell_y(double y) const;
  [[nodiscard]] std::size_t bucket(long i, long j) const;
  // Nearest sample other than `skip` (none: all), searched up to `radius`.
  [[nodiscard]] std::optional<std::size_t> search(const Vec2& q,
                                                  double radius,
                                                  std::optional<std::size_t> skip) const;

  std::vector<Vec2> points_;
  Triangles triangles_;
  std::vector<double> geometry_;         // per triangle: a_x, a_y, e1_x, e1_y, e2_x, e2_y, det
  std::vector<std::size_t> neighbours_;  // per triangle and edge: the triangle across, or kNone
  double x0_ = 0.0;
  double y0_ = 0.0;
  double cell_ = 1.0;
  long nx_ = 1;
  long ny_ = 1;
  std::vector<std::vector<std::size_t>> point_buckets_;
  std::vector<std::vector<std::size_t>> triangle_buckets_;
};

/// The pupil a cloud covers (Fieldtracing `chain._support`, issues #79 and #85 there). Built on
/// the full Delaunay triangulation of the samples in `index`:
/// - spacing s_i: distance of sample i to its nearest other sample;
/// - a triangle is allowed if its longest edge is at most kSupportGap times the largest spacing of
///   its corners, or if it has an edge on the outline of the triangulation (the convex hull) and
///   its height 2 A / longest edge is at most kSupportHullHeight times that spacing;
/// - reach r_i = s_i / 2, except 0 for a sample on a smooth outline of the allowed triangles
///   (exactly two outline neighbours, distance from the line through them between 1e-6 and
///   kSupportSmooth times s_i, and the neighbours' distances within a factor 2 of its own).
/// A point is inside if it lies in an allowed triangle, or (outside all triangles, or in a
/// triangle that is not allowed) within the reach of its nearest sample.
class PupilSupport {
 public:
  static constexpr double kSupportGap = 3.0;         ///< Fieldtracing SUPPORT_GAP
  static constexpr double kSupportHullHeight = 2.0;  ///< Fieldtracing SUPPORT_HULL_HEIGHT
  static constexpr double kSupportSmooth = 0.1;      ///< Fieldtracing SUPPORT_SMOOTH

  /// @param index cloud with its full Delaunay triangulation; must outlive the support
  explicit PupilSupport(const CloudIndex& index);
  PupilSupport(const CloudIndex&& index) = delete;

  /// True if (x, y) in mm lies in the pupil. Keeps the last triangle as a hint for the next call
  /// (consecutive queries are close): not thread-safe, the result does not depend on the hint.
  [[nodiscard]] bool inside(double x, double y) const;

  [[nodiscard]] const std::vector<std::uint8_t>& allowed() const noexcept { return allowed_; }
  [[nodiscard]] const std::vector<double>& reach() const noexcept { return reach_; }

 private:
  const CloudIndex* index_;
  mutable std::size_t hint_ = 0;
  std::vector<std::uint8_t> allowed_;
  std::vector<double> reach_;
  double max_reach_ = 0.0;
};

}  // namespace rtt::field::detail
