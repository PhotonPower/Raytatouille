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

/// Point location in a triangle: its index and the barycentric weights of its three corners.
struct Location {
  std::size_t triangle = 0;
  std::array<double, 3> weights{};  ///< sum 1; q = sum_c weights[c] corner_c
};

/// Buckets over a point cloud and its triangles. Deterministic: ties go to the smaller index.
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

  /// Barycentric weights of q in triangle t (they may be negative outside it); none for a
  /// degenerate triangle.
  [[nodiscard]] std::optional<std::array<double, 3>> barycentric(std::size_t t,
                                                                 const Vec2& q) const;

  [[nodiscard]] const std::vector<Vec2>& points() const noexcept { return points_; }
  [[nodiscard]] const Triangles& triangles() const noexcept { return triangles_; }

  /// Distance from q to the bounding box of the bucket grid (0 inside).
  [[nodiscard]] double outside_distance(const Vec2& q) const;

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

  /// @param index cloud with its full Delaunay triangulation
  explicit PupilSupport(const CloudIndex& index);

  /// True if (x, y) in mm lies in the pupil.
  [[nodiscard]] bool inside(double x, double y) const;

  [[nodiscard]] const std::vector<std::uint8_t>& allowed() const noexcept { return allowed_; }
  [[nodiscard]] const std::vector<double>& reach() const noexcept { return reach_; }

 private:
  const CloudIndex* index_;
  std::vector<std::uint8_t> allowed_;
  std::vector<double> reach_;
  double max_reach_ = 0.0;
};

}  // namespace rtt::field::detail
