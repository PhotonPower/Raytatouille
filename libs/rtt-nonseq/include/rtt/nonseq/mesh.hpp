#pragma once

/// @file mesh.hpp
/// Triangle meshes of the non-sequential tracer (ADR 0061, points 1 and 5; #460 PR 1): the
/// watertight ray/triangle test of Woop, Benthin and Wald (JCGT 2(1), 2013) in double and a BVH
/// over the triangles of one mesh with the tie rule at shared edges and vertices.
///
/// Conventions: positions in mm in the frame of the mesh, directions unit vectors in the same
/// frame. A triangle (a, b, c) is counter-clockwise seen from outside; its normal
/// (b - a) x (c - a) points outward. Each triangle has its own plane normal (no smoothing).

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "rtt/math/types.hpp"
#include "rtt/nonseq/aabb.hpp"
#include "rtt/nonseq/bvh.hpp"

namespace rtt::nonseq {

/// Largest number of triangles of one mesh (ADR 0061, point 2: 2^21).
inline constexpr std::size_t kMaxMeshTriangles = std::size_t{1} << 21U;

/// Tie window of the mesh query, mm: hits within it of the nearest one are one event (ADR 0061,
/// point 5; the t_min of Scene::closest_hit, 1e-9 mm).
inline constexpr double kMeshTieWindow = 1e-9;

/// A triangle mesh in its local frame.
struct TriangleMesh {
  std::vector<math::Vec3> nodes;                        ///< vertices, mm
  std::vector<std::array<std::uint32_t, 3>> triangles;  ///< vertex indices, counter-clockwise
};

/// A ray prepared for the watertight test (Woop 2013, §3 and Appendix A): the axis kz of the
/// largest |direction| component becomes z, kx and ky the others in cyclic order, swapped for a
/// negative direction[kz] so that the winding is kept; the shear constants
/// S_x = D_x / D_z, S_y = D_y / D_z, S_z = 1 / D_z.
struct WoopRay {
  math::Vec3 origin = math::Vec3::Zero();      ///< mm
  math::Vec3 direction = math::Vec3::UnitZ();  ///< unit vector
  int kx = 0;                                  ///< axis that becomes the sheared x
  int ky = 1;                                  ///< axis that becomes the sheared y
  int kz = 2;                                  ///< axis of the largest |direction| component
  double sx = 0.0;                             ///< S_x = D_x / D_z
  double sy = 0.0;                             ///< S_y = D_y / D_z
  double sz = 1.0;                             ///< S_z = 1 / D_z, 1/mm for a unit direction

  /// @param origin mm; @param direction unit vector (a zero vector gives no hits)
  [[nodiscard]] static WoopRay from(const math::Vec3& origin, const math::Vec3& direction) noexcept;
};

/// A ray/triangle intersection.
struct TriangleHit {
  double t = 0.0;  ///< parameter along the ray, mm for a unit direction (any sign)
  double u = 0.0;  ///< barycentric weight of vertex a
  double v = 0.0;  ///< barycentric weight of vertex b
  double w = 0.0;  ///< barycentric weight of vertex c
  /// True if the ray meets the triangle from its outer side (d . n < 0; det > 0 in Woop's test).
  bool from_outside = false;
};

/// Two-sided watertight test of one ray against the triangle (a, b, c) (Woop 2013, §3, Appendix
/// A, in double without the precision fallback of the float version): vertices relative to the
/// origin, sheared and scaled; the edge functions U = C'_x B'_y - C'_y B'_x, V = A'_x C'_y -
/// A'_y C'_x, W = B'_x A'_y - B'_y A'_x; a miss if one is < 0 and one > 0 (an edge with the value
/// 0 counts as inside), and if det = U + V + W is 0 (a ray in the plane of the triangle or a
/// degenerate triangle, §3.1); T = U A'_z + V B'_z + W C'_z, t = T / det, u = U / det, v, w.
[[nodiscard]] std::optional<TriangleHit> intersect_triangle(const WoopRay& ray,
                                                            const math::Vec3& a,
                                                            const math::Vec3& b,
                                                            const math::Vec3& c) noexcept;

/// A hit of a mesh query.
struct MeshHit {
  std::uint32_t triangle = 0;  ///< index into TriangleMesh::triangles
  TriangleHit hit;
};

/// A triangle mesh with a BVH over its triangles (Bvh, PBRT 4ed, §7.3). Immutable after
/// construction; safe to read from many threads.
class MeshBvh {
 public:
  /// Builds the tree. Each triangle box gets the relative margin of the scene,
  /// 1e-9 (1 + max |coordinate of the triangle|) per side (ADR 0061, point 5): it covers the
  /// ray-dependent bound 5 eps (|K - P| + max |K_z - P_z|) of Woop 2013, §3.3, for the box K of
  /// the triangle, as long as the distance of a ray origin from it stays below about
  /// 1e6 (1 + max |coordinate of the triangle|).
  /// @throws std::invalid_argument for no triangle, more than kMaxMeshTriangles triangles, a
  ///         vertex index out of range, a vertex that is not finite, or a tree deeper than the
  ///         traversal stack of Bvh
  explicit MeshBvh(TriangleMesh mesh);

  [[nodiscard]] const TriangleMesh& mesh() const noexcept { return mesh_; }
  /// Box of all triangles (margin included), mm.
  [[nodiscard]] const Aabb& bounds() const noexcept { return bounds_; }
  /// Unit outward normal of a triangle, (b - a) x (c - a) normalised; zero for a degenerate one.
  /// @param triangle index into TriangleMesh::triangles, < mesh().triangles.size()
  [[nodiscard]] math::Vec3 normal(std::uint32_t triangle) const noexcept;

  /// The nearest event of the ray in (t_min, t_max) with the tie rule of ADR 0061, point 5: the
  /// hits with t within `tie` of the nearest one form a group (the conservative edge rule of
  /// Woop's test reports several triangles at a shared edge or vertex). If all of them meet the
  /// mesh from the same side, the triangle with the smallest index is the event; if the sides
  /// differ, the ray grazes the edge (outside at a convex edge, inside at a concave one) and the
  /// search goes on beyond the group. None if there is no event. The window is absolute: beyond
  /// t of about 1e7 mm, best + tie rounds to best and a group can split into single events.
  /// @param origin mm; @param direction unit vector
  /// @param t_min, t_max open interval of t, mm; only t >= 0 is searched (the box test of the
  ///        BVH starts at the origin), so a negative t_min finds nothing behind the origin
  /// @param tie tie window, mm (default kMeshTieWindow)
  [[nodiscard]] std::optional<MeshHit> closest(const math::Vec3& origin,
                                               const math::Vec3& direction,
                                               double t_min,
                                               double t_max,
                                               double tie = kMeshTieWindow) const noexcept;

 private:
  TriangleMesh mesh_;
  std::vector<Aabb> boxes_;
  Aabb bounds_;
  Bvh bvh_;
};

}  // namespace rtt::nonseq
