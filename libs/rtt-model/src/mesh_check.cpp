#include "mesh_check.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "rtt/math/types.hpp"
#include "rtt/model/nonsequential.hpp"

namespace rtt::model::detail {

namespace {

using math::Vec3;

std::string tri_at(std::size_t t) {
  return "/triangles/" + std::to_string(3 * t);
}

/// Union-find over the triangles (path halving, union by index for a deterministic root).
struct Components {
  std::vector<std::uint32_t> parent;
  explicit Components(std::size_t n) : parent(n) {
    std::iota(parent.begin(), parent.end(), std::uint32_t{0});
  }
  std::uint32_t find(std::uint32_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }
  void join(std::uint32_t a, std::uint32_t b) {
    a = find(a);
    b = find(b);
    if (a != b) parent[std::max(a, b)] = std::min(a, b);
  }
};

/// One component: its triangles, its signed volume and its box.
struct Component {
  std::vector<std::uint32_t> triangles;
  double volume = 0.0;
  double volume_scale = 0.0;  ///< sum of |v0 . (v1 x v2)| / 6, the scale of the rounding of V
  Vec3 lo = Vec3::Constant(std::numeric_limits<double>::infinity());
  Vec3 hi = Vec3::Constant(-std::numeric_limits<double>::infinity());
};

}  // namespace

void check_mesh(const std::vector<double>& nodes,
                const std::vector<std::uint32_t>& triangles,
                const MeshReport& report) {
  // 1. lists and size
  bool ok = true;
  if (nodes.size() % 3 != 0) {
    report("nonsequential.mesh_list", "/nodes", "the length of nodes must be a multiple of 3");
    ok = false;
  }
  if (triangles.size() % 3 != 0 || triangles.empty()) {
    report("nonsequential.mesh_list", "/triangles",
           "triangles must hold at least one triangle and a multiple of 3 indices");
    ok = false;
  }
  if (triangles.size() / 3 > kMaxNonseqMeshTriangles) {
    report("nonsequential.mesh_size", "/triangles", "more than 2^21 triangles");
    ok = false;
  }
  if (!ok) return;
  const std::size_t n_nodes = nodes.size() / 3;
  const std::size_t n_tri = triangles.size() / 3;
  const auto node = [&](std::uint32_t i) {
    const std::size_t k = std::size_t{3} * i;
    return Vec3(nodes[k], nodes[k + 1], nodes[k + 2]);
  };
  // vertex k of triangle t
  const auto corner = [&](std::uint32_t t, std::size_t k) {
    return triangles[std::size_t{3} * t + k];
  };
  // 2. finite vertices and indices in range
  for (std::size_t k = 0; k < nodes.size(); ++k) {
    if (!std::isfinite(nodes[k])) {
      report("nonsequential.mesh_node", "/nodes/" + std::to_string(k), "a vertex is not finite");
      ok = false;
      break;
    }
  }
  for (std::size_t k = 0; k < triangles.size(); ++k) {
    if (triangles[k] >= n_nodes) {
      report("nonsequential.mesh_index", "/triangles/" + std::to_string(k),
             "vertex index " + std::to_string(triangles[k]) + " out of range (" +
                 std::to_string(n_nodes) + " vertices)");
      ok = false;
      break;
    }
  }
  if (!ok) return;
  // 3. degenerate triangles: a repeated index or an exactly vanishing cross product
  std::size_t degenerate = 0;
  std::size_t first_degenerate = 0;
  for (std::size_t t = 0; t < n_tri; ++t) {
    const std::uint32_t a = triangles[3 * t];
    const std::uint32_t b = triangles[3 * t + 1];
    const std::uint32_t c = triangles[3 * t + 2];
    const bool repeated = a == b || b == c || a == c;
    if (repeated || (node(b) - node(a)).cross(node(c) - node(a)) == Vec3::Zero()) {
      if (degenerate++ == 0) first_degenerate = t;
    }
  }
  if (degenerate > 0) {
    report("nonsequential.mesh_degenerate", tri_at(first_degenerate),
           std::to_string(degenerate) +
               " triangle(s) with a repeated vertex or zero area, the first here");
    return;
  }
  // 4. closed (every undirected edge twice) and consistently oriented (every directed edge once)
  std::vector<std::uint64_t> directed;
  std::vector<std::pair<std::uint64_t, std::uint32_t>> undirected;
  directed.reserve(3 * n_tri);
  undirected.reserve(3 * n_tri);
  for (std::size_t t = 0; t < n_tri; ++t) {
    for (std::size_t k = 0; k < 3; ++k) {
      const std::uint64_t a = triangles[3 * t + k];
      const std::uint64_t b = triangles[3 * t + (k + 1) % 3];
      directed.push_back((a << 32U) | b);
      undirected.emplace_back((std::min(a, b) << 32U) | std::max(a, b),
                              static_cast<std::uint32_t>(t));
    }
  }
  std::sort(undirected.begin(), undirected.end());
  std::size_t open = 0;
  std::size_t first_open = 0;
  Components comp(n_tri);
  for (std::size_t i = 0; i < undirected.size();) {
    std::size_t j = i;
    while (j < undirected.size() && undirected[j].first == undirected[i].first) ++j;
    if (j - i != 2) {
      if (open++ == 0) first_open = undirected[i].second;
    } else {
      comp.join(undirected[i].second, undirected[i + 1].second);
    }
    i = j;
  }
  if (open > 0) {
    report("nonsequential.mesh_open", tri_at(first_open),
           std::to_string(open) +
               " edge(s) not shared by exactly two triangles (the mesh is open or not manifold), "
               "the first at this triangle");
    return;
  }
  std::sort(directed.begin(), directed.end());
  for (std::size_t i = 1; i < directed.size(); ++i) {
    if (directed[i] == directed[i - 1]) {
      const auto a = static_cast<std::uint32_t>(directed[i] >> 32U);
      const auto b = static_cast<std::uint32_t>(directed[i] & 0xffffffffU);
      report("nonsequential.mesh_orientation", "/triangles",
             "the edge " + std::to_string(a) + " -> " + std::to_string(b) +
                 " runs the same way in two triangles: the orientation is not consistent");
      return;
    }
  }
  // 5. components, their volumes and their nesting
  std::vector<Component> parts;
  std::vector<std::uint32_t> part_of_root(n_tri, std::uint32_t{0xffffffffU});
  for (std::size_t t = 0; t < n_tri; ++t) {
    const std::uint32_t r = comp.find(static_cast<std::uint32_t>(t));
    if (part_of_root[r] == 0xffffffffU) {
      part_of_root[r] = static_cast<std::uint32_t>(parts.size());
      parts.emplace_back();
    }
    Component& p = parts[part_of_root[r]];
    p.triangles.push_back(static_cast<std::uint32_t>(t));
    const Vec3 v0 = node(triangles[3 * t]);
    const Vec3 v1 = node(triangles[3 * t + 1]);
    const Vec3 v2 = node(triangles[3 * t + 2]);
    // Gauss's theorem with F = x / 3 (derived in ADR 0061): V = (1/6) sum v0 . (v1 x v2)
    const double contribution = v0.dot(v1.cross(v2)) / 6.0;
    p.volume += contribution;
    p.volume_scale += std::abs(contribution);
    for (const Vec3* v : {&v0, &v1, &v2}) {
      p.lo = p.lo.cwiseMin(*v);
      p.hi = p.hi.cwiseMax(*v);
    }
  }
  // A volume within the rounding of its sum (64 eps times the sum of the magnitudes) has no
  // reliable sign: the component encloses no volume, e.g. a flat doubly covered surface.
  for (const Component& p : parts) {
    if (std::abs(p.volume) <= 64.0 * std::numeric_limits<double>::epsilon() * p.volume_scale) {
      report("nonsequential.mesh_degenerate", tri_at(p.triangles.front()),
             "a component of the mesh encloses no volume");
      return;
    }
  }
  // Generalized winding number of component b at p (Jacobson et al. 2013, Eq. (5)): the sum of
  // the solid angles of its triangles over 4 pi, each from tan(Omega / 2) = det[a b c] /
  // (|a||b||c| + (a . b)|c| + (b . c)|a| + (c . a)|b|) (Eq. (6), van Oosterom and Strackee).
  const auto winding = [&](const Component& b, const Vec3& p) {
    double omega = 0.0;
    for (const std::uint32_t t : b.triangles) {
      const Vec3 a = node(corner(t, 0)) - p;
      const Vec3 bb = node(corner(t, 1)) - p;
      const Vec3 c = node(corner(t, 2)) - p;
      const double la = a.norm();
      const double lb = bb.norm();
      const double lc = c.norm();
      const double num = a.dot(bb.cross(c));
      const double den = la * lb * lc + a.dot(bb) * lc + bb.dot(c) * la + c.dot(a) * lb;
      omega += 2.0 * std::atan2(num, den);
    }
    return omega / (4.0 * std::numbers::pi);
  };
  // A uniform grid over the boxes of the components, so that a point is tested only against the
  // components whose box may contain it (about cbrt(C) cells per axis, at most 64).
  Vec3 g_lo = parts.front().lo;
  Vec3 g_hi = parts.front().hi;
  for (const Component& b : parts) {
    g_lo = g_lo.cwiseMin(b.lo);
    g_hi = g_hi.cwiseMax(b.hi);
  }
  const auto cells = static_cast<int>(
      std::clamp(std::ceil(std::cbrt(static_cast<double>(parts.size()))), 1.0, 64.0));
  const auto cell_of = [&](double x, int axis) {
    const double extent = g_hi[axis] - g_lo[axis];
    if (!(extent > 0.0)) return 0;
    const auto k = static_cast<int>(std::floor((x - g_lo[axis]) / extent * cells));
    return std::clamp(k, 0, cells - 1);
  };
  const auto cell_index = [&](int x, int y, int z) {
    const auto n = static_cast<std::size_t>(cells);
    return (static_cast<std::size_t>(z) * n + static_cast<std::size_t>(y)) * n +
           static_cast<std::size_t>(x);
  };
  std::vector<std::vector<std::uint32_t>> grid(static_cast<std::size_t>(cells) * cells * cells);
  for (std::size_t k = 0; k < parts.size(); ++k) {
    const Component& b = parts[k];
    for (int z = cell_of(b.lo.z(), 2); z <= cell_of(b.hi.z(), 2); ++z) {
      for (int y = cell_of(b.lo.y(), 1); y <= cell_of(b.hi.y(), 1); ++y) {
        for (int x = cell_of(b.lo.x(), 0); x <= cell_of(b.hi.x(), 0); ++x) {
          grid[cell_index(x, y, z)].push_back(static_cast<std::uint32_t>(k));
        }
      }
    }
  }
  for (std::size_t i = 0; i < parts.size(); ++i) {
    // the centroid of a triangle of component i: not a vertex, so a component touching another
    // one in a vertex does not put it on the other's surface (touching is a limit of the model,
    // ADR 0061, point 6, and not checked)
    const std::uint32_t t0 = parts[i].triangles.front();
    const Vec3 p = (node(corner(t0, 0)) + node(corner(t0, 1)) + node(corner(t0, 2))) / 3.0;
    int depth = 0;
    for (const std::uint32_t k :
         grid[cell_index(cell_of(p.x(), 0), cell_of(p.y(), 1), cell_of(p.z(), 2))]) {
      if (k == i) continue;
      const Component& b = parts[k];
      if ((p.array() < b.lo.array()).any() || (p.array() > b.hi.array()).any()) continue;
      if (std::abs(winding(b, p)) > 0.5) ++depth;
    }
    const bool want_positive = depth % 2 == 0;
    if ((parts[i].volume > 0.0) != want_positive) {
      report("nonsequential.mesh_nesting", tri_at(parts[i].triangles.front()),
             "a component inside " + std::to_string(depth) + " other component(s) must have " +
                 (want_positive ? "outward" : "inward") +
                 " normals (positive volume outside, negative for a cavity)");
      return;
    }
  }
}

}  // namespace rtt::model::detail
