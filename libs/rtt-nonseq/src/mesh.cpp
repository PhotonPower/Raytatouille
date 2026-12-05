#include "rtt/nonseq/mesh.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace rtt::nonseq {

namespace {

using math::Vec3;

/// Relative margin of the boxes, as the scene (ADR 0057, point 3; ADR 0061, point 5).
constexpr double kBoxRelMargin = 1e-9;

/// The mesh after the checks of the constructor (indices, finite vertices, size).
TriangleMesh checked(TriangleMesh mesh) {
  if (mesh.triangles.empty()) throw std::invalid_argument("MeshBvh: a mesh needs a triangle");
  if (mesh.triangles.size() > kMaxMeshTriangles)
    throw std::invalid_argument("MeshBvh: more than 2^21 triangles");
  for (const Vec3& p : mesh.nodes) {
    if (!p.allFinite()) throw std::invalid_argument("MeshBvh: a vertex is not finite");
  }
  for (const auto& tri : mesh.triangles) {
    for (const std::uint32_t i : tri) {
      if (i >= mesh.nodes.size()) throw std::invalid_argument("MeshBvh: vertex index out of range");
    }
  }
  return mesh;
}

/// Box of one triangle with the relative margin 1e-9 (1 + max |coordinate|).
Aabb triangle_box(const TriangleMesh& mesh, const std::array<std::uint32_t, 3>& tri) {
  Aabb b;
  for (const std::uint32_t i : tri) b.grow(mesh.nodes[i]);
  const double scale = 1.0 + std::max(b.lo.cwiseAbs().maxCoeff(), b.hi.cwiseAbs().maxCoeff());
  const Vec3 m = Vec3::Constant(kBoxRelMargin * scale);
  b.lo -= m;
  b.hi += m;
  return b;
}

std::vector<Aabb> triangle_boxes(const TriangleMesh& mesh) {
  std::vector<Aabb> boxes;
  boxes.reserve(mesh.triangles.size());
  for (const auto& tri : mesh.triangles) boxes.push_back(triangle_box(mesh, tri));
  return boxes;
}

Aabb union_box(const std::vector<Aabb>& boxes) {
  Aabb b;
  for (const Aabb& box : boxes) b.grow(box);
  return b;
}

}  // namespace

WoopRay WoopRay::from(const Vec3& origin, const Vec3& direction) noexcept {
  WoopRay r;
  r.origin = origin;
  r.direction = direction;
  // the axis of the largest |D| becomes z (Woop 2013, Appendix A; the first on equal values)
  const Vec3 a = direction.cwiseAbs();
  r.kz = a.x() >= a.y() ? (a.x() >= a.z() ? 0 : 2) : (a.y() >= a.z() ? 1 : 2);
  r.kx = r.kz + 1 == 3 ? 0 : r.kz + 1;
  r.ky = r.kx + 1 == 3 ? 0 : r.kx + 1;
  // swap kx and ky for a negative D_z, so that the winding of the triangles is kept
  if (direction[r.kz] < 0.0) std::swap(r.kx, r.ky);
  r.sx = direction[r.kx] / direction[r.kz];
  r.sy = direction[r.ky] / direction[r.kz];
  r.sz = 1.0 / direction[r.kz];
  return r;
}

std::optional<TriangleHit> intersect_triangle(const WoopRay& ray,
                                              const Vec3& a,
                                              const Vec3& b,
                                              const Vec3& c) noexcept {
  // vertices relative to the ray origin, sheared and scaled (Woop 2013, §3, Appendix A)
  const Vec3 pa = a - ray.origin;
  const Vec3 pb = b - ray.origin;
  const Vec3 pc = c - ray.origin;
  const double ax = pa[ray.kx] - ray.sx * pa[ray.kz];
  const double ay = pa[ray.ky] - ray.sy * pa[ray.kz];
  const double bx = pb[ray.kx] - ray.sx * pb[ray.kz];
  const double by = pb[ray.ky] - ray.sy * pb[ray.kz];
  const double cx = pc[ray.kx] - ray.sx * pc[ray.kz];
  const double cy = pc[ray.ky] - ray.sy * pc[ray.kz];
  // scaled barycentric coordinates
  const double u = cx * by - cy * bx;
  const double v = ax * cy - ay * cx;
  const double w = bx * ay - by * ax;
  // two-sided edge test: a miss if the signs differ; 0 counts as inside
  if ((u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0)) return std::nullopt;
  const double det = u + v + w;
  if (det == 0.0) return std::nullopt;  // in the plane of the triangle or degenerate (§3.1)
  // scaled z of the vertices and the scaled hit distance
  const double az = ray.sz * pa[ray.kz];
  const double bz = ray.sz * pb[ray.kz];
  const double cz = ray.sz * pc[ray.kz];
  const double t_scaled = u * az + v * bz + w * cz;
  if (!std::isfinite(t_scaled) || !std::isfinite(det)) return std::nullopt;
  const double inv = 1.0 / det;
  const double t = t_scaled * inv;
  if (!std::isfinite(t)) return std::nullopt;  // e.g. a subnormal det
  return TriangleHit{t, u * inv, v * inv, w * inv, det > 0.0};
}

MeshBvh::MeshBvh(TriangleMesh mesh)
    : mesh_(checked(std::move(mesh))),
      boxes_(triangle_boxes(mesh_)),
      bounds_(union_box(boxes_)),
      bvh_(boxes_) {}

Vec3 MeshBvh::normal(std::uint32_t triangle) const noexcept {
  const auto& tri = mesh_.triangles[triangle];
  const Vec3& a = mesh_.nodes[tri[0]];
  const Vec3 n = (mesh_.nodes[tri[1]] - a).cross(mesh_.nodes[tri[2]] - a);
  const double len = n.norm();
  return len > 0.0 ? Vec3(n / len) : Vec3::Zero();
}

std::optional<MeshHit> MeshBvh::closest(const Vec3& origin,
                                        const Vec3& direction,
                                        double t_min,
                                        double t_max,
                                        double tie) const noexcept {
  const WoopRay ray = WoopRay::from(origin, direction);
  const SlabRay slab = SlabRay::from(origin, direction);
  const auto test = [&](std::uint32_t k) {
    const auto& tri = mesh_.triangles[k];
    return intersect_triangle(ray, mesh_.nodes[tri[0]], mesh_.nodes[tri[1]], mesh_.nodes[tri[2]]);
  };
  double lo = t_min;
  for (;;) {
    // the nearest hit beyond lo
    double best = std::numeric_limits<double>::infinity();
    bvh_.traverse(slab, t_max, [&](std::uint32_t k, double) {
      if (const std::optional<TriangleHit> h = test(k); h && h->t > lo && h->t < best) {
        best = h->t;
      }
      return std::min(best, t_max);
    });
    if (!(best < t_max)) return std::nullopt;
    // every hit within the tie window of it and before t_max: one event if the sides agree
    // (the smallest triangle index), a graze otherwise (ADR 0061, point 5)
    const double end = best + tie;
    std::optional<MeshHit> first;
    bool outside = false;
    bool inside = false;
    bvh_.traverse(slab, std::min(end, t_max), [&](std::uint32_t k, double) {
      if (const std::optional<TriangleHit> h = test(k);
          h && h->t > lo && h->t <= end && h->t < t_max) {
        (h->from_outside ? outside : inside) = true;
        if (!first || k < first->triangle) first = MeshHit{k, *h};
      }
      return std::min(end, t_max);
    });
    if (first && !(outside && inside)) return first;
    lo = end;  // grazed: on beyond the group
    if (!(lo < t_max)) return std::nullopt;
  }
}

}  // namespace rtt::nonseq
