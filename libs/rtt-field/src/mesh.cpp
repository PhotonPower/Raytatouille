#include "rtt/field/mesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "delaunay.hpp"

namespace rtt::field {

namespace {

constexpr std::size_t kMinNeighbours = 5;  // unknowns of the quadratic fit per component
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

double signed_area(const Vec2& a, const Vec2& b, const Vec2& c) {
  const Vec2 u = b - a;
  const Vec2 v = c - a;
  return 0.5 * (u.x() * v.y() - u.y() * v.x());
}

void check_indices(const Triangles& triangles, std::size_t n, const char* what) {
  for (const auto& t : triangles) {
    if (t[0] >= n || t[1] >= n || t[2] >= n) {
      throw std::invalid_argument(std::string(what) + ": triangle index out of range");
    }
  }
}

// Unique undirected edges (a < b), sorted.
std::vector<std::pair<std::size_t, std::size_t>> edges(const Triangles& triangles) {
  std::vector<std::pair<std::size_t, std::size_t>> e;
  e.reserve(3 * triangles.size());
  for (const auto& t : triangles) {
    for (std::size_t s = 0; s < 3; ++s) {
      const std::size_t a = t[s];
      const std::size_t b = t[(s + 1) % 3];
      e.emplace_back(std::min(a, b), std::max(a, b));
    }
  }
  std::sort(e.begin(), e.end());
  e.erase(std::unique(e.begin(), e.end()), e.end());
  return e;
}

// True for triangles with an edge that belongs to no other triangle.
std::vector<std::uint8_t> on_boundary(const Triangles& triangles) {
  std::vector<std::pair<std::pair<std::size_t, std::size_t>, std::size_t>> sides;
  sides.reserve(3 * triangles.size());
  for (std::size_t i = 0; i < triangles.size(); ++i) {
    const auto& t = triangles[i];
    for (std::size_t s = 0; s < 3; ++s) {
      const std::size_t a = t[s];
      const std::size_t b = t[(s + 1) % 3];
      sides.push_back({{std::min(a, b), std::max(a, b)}, i});
    }
  }
  std::sort(sides.begin(), sides.end());
  std::vector<std::uint8_t> boundary(triangles.size(), 0);
  for (std::size_t k = 0; k < sides.size();) {
    std::size_t m = k + 1;
    while (m < sides.size() && sides[m].first == sides[k].first) ++m;
    if (m - k == 1) boundary[sides[k].second] = 1;
    k = m;
  }
  return boundary;
}

// Neighbours up to two edges away, without the node itself, sorted ascending per node (the order
// of the sparse rows in Fieldtracing).
std::vector<std::vector<std::size_t>> two_ring(std::size_t n, const Triangles& triangles) {
  std::vector<std::vector<std::size_t>> adj(n);
  for (const auto& [a, b] : edges(triangles)) {
    adj[a].push_back(b);
    adj[b].push_back(a);
  }
  std::vector<std::vector<std::size_t>> ring(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::vector<std::size_t>& r = ring[i];
    for (const std::size_t j : adj[i]) {
      r.push_back(j);
      for (const std::size_t k : adj[j]) r.push_back(k);
    }
    std::sort(r.begin(), r.end());
    r.erase(std::unique(r.begin(), r.end()), r.end());
    r.erase(std::remove(r.begin(), r.end(), i), r.end());
  }
  return ring;
}

// 5 x 5 helpers of the quadratic fit, after Fieldtracing cpp/mesh_module.cpp (MIT, same author):
// plain arrays instead of Eigen's decompositions, whose fixed-size 5 x 5 instantiations trip
// GCC 13's -Wnull-dereference at -O3 (AGENTS.md).
using Mat5 = std::array<double, 25>;  // row-major
using Vec5 = std::array<double, 5>;

// Eigenvalues of a symmetric 5 x 5 matrix by cyclic Jacobi rotations, ascending. Each rotation
// annihilates one off-diagonal pair and keeps the Frobenius norm; stops when the off-diagonal
// part is at rounding level (1e-32 of the squared norm) or after 50 sweeps.
Vec5 symmetric_eigenvalues(Mat5 a) {
  double norm = 0.0;
  for (const double x : a) norm += x * x;
  for (int sweep = 0; sweep < 50; ++sweep) {
    double off = 0.0;
    for (std::size_t p = 0; p < 5; ++p) {
      for (std::size_t q = p + 1; q < 5; ++q) off += a[5 * p + q] * a[5 * p + q];
    }
    if (off <= 1e-32 * norm || norm == 0.0) break;
    for (std::size_t p = 0; p < 5; ++p) {
      for (std::size_t q = p + 1; q < 5; ++q) {
        const double apq = a[5 * p + q];
        if (std::abs(apq) < 1e-300) continue;
        const double theta = (a[5 * q + q] - a[5 * p + p]) / (2.0 * apq);
        const double tan =
            (theta >= 0.0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(tan * tan + 1.0);
        const double s = tan * c;
        for (std::size_t k = 0; k < 5; ++k) {
          const double akp = a[5 * k + p];
          const double akq = a[5 * k + q];
          a[5 * k + p] = c * akp - s * akq;
          a[5 * k + q] = s * akp + c * akq;
        }
        for (std::size_t k = 0; k < 5; ++k) {
          const double apk = a[5 * p + k];
          const double aqk = a[5 * q + k];
          a[5 * p + k] = c * apk - s * aqk;
          a[5 * q + k] = s * apk + c * aqk;
        }
      }
    }
  }
  Vec5 e{};
  for (std::size_t i = 0; i < 5; ++i) e[i] = a[6 * i];
  std::sort(e.begin(), e.end());
  return e;
}

// Solves A x = b for several right sides (one Vec5 each) by LU with partial pivoting.
void solve5(Mat5 a, std::vector<Vec5>& rhs) {
  for (std::size_t k = 0; k < 5; ++k) {
    std::size_t piv = k;
    for (std::size_t i = k + 1; i < 5; ++i) {
      if (std::abs(a[5 * i + k]) > std::abs(a[5 * piv + k])) piv = i;
    }
    if (piv != k) {
      for (std::size_t j = 0; j < 5; ++j) std::swap(a[5 * k + j], a[5 * piv + j]);
      for (Vec5& b : rhs) std::swap(b[k], b[piv]);
    }
    for (std::size_t i = k + 1; i < 5; ++i) {
      const double f = a[5 * i + k] / a[5 * k + k];
      for (std::size_t j = k + 1; j < 5; ++j) a[5 * i + j] -= f * a[5 * k + j];
      for (Vec5& b : rhs) b[i] -= f * b[k];
    }
  }
  for (Vec5& b : rhs) {
    for (std::size_t i = 5; i-- > 0;) {
      double s = b[i];
      for (std::size_t j = i + 1; j < 5; ++j) s -= a[5 * i + j] * b[j];
      b[i] = s / a[5 * i + i];
    }
  }
}

}  // namespace

Triangles triangulate(std::span<const Vec2> points, const MeshOptions& options) {
  if (options.max_edge_mm && !(*options.max_edge_mm > 0.0)) {
    throw std::invalid_argument("triangulate: max_edge_mm must be > 0");
  }
  if (!std::isfinite(options.min_quality) || options.min_quality < 0.0) {
    throw std::invalid_argument("triangulate: min_quality must be finite and >= 0");
  }
  const Triangles tri = detail::delaunay(points);
  // Region and edge filter (Fieldtracing mesh.triangulate).
  Triangles kept;
  kept.reserve(tri.size());
  for (const auto& t : tri) {
    const Vec2& a = points[t[0]];
    const Vec2& b = points[t[1]];
    const Vec2& c = points[t[2]];
    if (options.max_edge_mm) {
      const double longest = std::max({(b - a).norm(), (c - b).norm(), (a - c).norm()});
      if (longest > *options.max_edge_mm) continue;
    }
    if (options.region) {
      const std::array<Vec2, 4> probes{(a + b + c) / 3.0, (a + b) / 2.0, (b + c) / 2.0,
                                       (c + a) / 2.0};
      bool inside = true;
      for (const Vec2& q : probes) inside = inside && options.region(q.x(), q.y());
      if (!inside) continue;
    }
    kept.push_back(t);
  }
  // Peel boundary slivers repeatedly: quality 4 sqrt(3) |A| / (a^2 + b^2 + c^2).
  std::vector<double> quality(kept.size());
  for (std::size_t i = 0; i < kept.size(); ++i) {
    const Vec2& a = points[kept[i][0]];
    const Vec2& b = points[kept[i][1]];
    const Vec2& c = points[kept[i][2]];
    const double squares = (b - a).squaredNorm() + (c - b).squaredNorm() + (a - c).squaredNorm();
    quality[i] = 4.0 * std::sqrt(3.0) * std::abs(signed_area(a, b, c)) / squares;
  }
  while (!kept.empty()) {
    const std::vector<std::uint8_t> boundary = on_boundary(kept);
    Triangles next;
    std::vector<double> next_quality;
    for (std::size_t i = 0; i < kept.size(); ++i) {
      if (boundary[i] != 0 && quality[i] < options.min_quality) continue;
      next.push_back(kept[i]);
      next_quality.push_back(quality[i]);
    }
    if (next.size() == kept.size()) break;
    kept = std::move(next);
    quality = std::move(next_quality);
  }
  return kept;
}

AreaRatio triangle_area_ratio(std::span<const Vec2> start,
                              std::span<const Vec2> landing,
                              const Triangles& triangles) {
  if (start.size() != landing.size()) {
    throw std::invalid_argument("triangle_area_ratio: start and landing must have equal size");
  }
  check_indices(triangles, start.size(), "triangle_area_ratio");
  AreaRatio r;
  r.triangle.assign(triangles.size(), 0.0);
  std::vector<double> weight(start.size(), 0.0);
  std::vector<double> total(start.size(), 0.0);
  for (std::size_t i = 0; i < triangles.size(); ++i) {
    const auto& t = triangles[i];
    const double a1 = signed_area(start[t[0]], start[t[1]], start[t[2]]);
    const double a2 = signed_area(landing[t[0]], landing[t[1]], landing[t[2]]);
    r.triangle[i] = a2 / a1;
  }
  // Accumulated vertex slot by vertex slot as numpy's add.at in Fieldtracing.
  for (std::size_t j = 0; j < 3; ++j) {
    for (std::size_t i = 0; i < triangles.size(); ++i) {
      const auto& t = triangles[i];
      const double a1 = signed_area(start[t[0]], start[t[1]], start[t[2]]);
      weight[t[j]] += a1;
      total[t[j]] += a1 * r.triangle[i];
    }
  }
  r.node.assign(start.size(), kNaN);
  for (std::size_t n = 0; n < start.size(); ++n) {
    if (weight[n] > 0.0) r.node[n] = total[n] / weight[n];
  }
  return r;
}

Derivatives fit_derivatives(std::span<const Vec2> points,
                            std::span<const double> values,
                            std::size_t components,
                            const Triangles& triangles) {
  if (components == 0 || values.size() != points.size() * components) {
    throw std::invalid_argument(
        "fit_derivatives: values must hold `components` > 0 entries per point");
  }
  check_indices(triangles, points.size(), "fit_derivatives");
  const std::size_t n = points.size();
  const std::size_t nc = components;
  Derivatives out;
  out.components = nc;
  out.gradient.assign(n * nc * 2, kNaN);
  out.hessian.assign(n * nc * 4, kNaN);
  out.valid.assign(n, 0);
  const auto ring = two_ring(n, triangles);
  for (std::size_t i = 0; i < n; ++i) {
    const std::vector<std::size_t>& nb = ring[i];
    if (nb.size() < kMinNeighbours) continue;
    double scale_sq = 0.0;
    for (const std::size_t j : nb)
      scale_sq = std::max(scale_sq, (points[j] - points[i]).squaredNorm());
    double scale = std::sqrt(scale_sq);
    if (!(scale > 0.0)) scale = 1.0;
    // Normal equations of the basis (u_x, u_y, u_x^2/2, u_x u_y, u_y^2/2), u = d / scale.
    Mat5 normal{};
    std::vector<Vec5> right(nc, Vec5{});
    for (const std::size_t j : nb) {
      const Vec2 u = (points[j] - points[i]) / scale;
      const Vec5 basis{u.x(), u.y(), 0.5 * u.x() * u.x(), u.x() * u.y(), 0.5 * u.y() * u.y()};
      for (std::size_t r = 0; r < 5; ++r) {
        for (std::size_t c = 0; c < 5; ++c) normal[5 * r + c] += basis[r] * basis[c];
      }
      for (std::size_t c = 0; c < nc; ++c) {
        const double dv = values[j * nc + c] - values[i * nc + c];
        for (std::size_t r = 0; r < 5; ++r) right[c][r] += basis[r] * dv;
      }
    }
    // Determined if the smallest eigenvalue exceeds 1e-10 times the largest (Fieldtracing).
    const Vec5 ev = symmetric_eigenvalues(normal);
    if (!(ev[0] > 1e-10 * std::max(ev[4], 1e-300))) continue;
    solve5(normal, right);
    out.valid[i] = 1;
    const double s2 = scale * scale;
    for (std::size_t c = 0; c < nc; ++c) {
      const Vec5& coef = right[c];
      const std::size_t g = (i * nc + c) * 2;
      out.gradient[g] = coef[0] / scale;
      out.gradient[g + 1] = coef[1] / scale;
      const std::size_t h = (i * nc + c) * 4;
      out.hessian[h] = coef[2] / s2;
      out.hessian[h + 1] = coef[3] / s2;
      out.hessian[h + 2] = coef[3] / s2;
      out.hessian[h + 3] = coef[4] / s2;
    }
  }
  return out;
}

CloudJacobian mesh_jacobian(std::span<const Vec2> start,
                            std::span<const Vec2> landing,
                            const MeshOptions& options,
                            const Triangles& triangles) {
  if (start.size() != landing.size()) {
    throw std::invalid_argument("mesh_jacobian: start and landing must have equal size");
  }
  if (!std::isfinite(options.caustic_threshold) || options.caustic_threshold < 0.0) {
    throw std::invalid_argument("mesh_jacobian: caustic_threshold must be finite and >= 0");
  }
  CloudJacobian r;
  r.triangles = triangles.empty() ? triangulate(start, options) : triangles;
  const AreaRatio ratio = triangle_area_ratio(start, landing, r.triangles);
  r.triangle_ratio = ratio.triangle;
  r.area_ratio = ratio.node;
  std::vector<double> values(2 * landing.size());
  for (std::size_t i = 0; i < landing.size(); ++i) {
    values[2 * i] = landing[i].x();
    values[2 * i + 1] = landing[i].y();
  }
  const Derivatives d = fit_derivatives(start, values, 2, r.triangles);
  const std::size_t n = start.size();
  r.matrix.assign(n, Mat2::Constant(kNaN));
  r.determinant.assign(n, kNaN);
  r.maslov.assign(n, 0);
  r.caustic.assign(n, 0);
  r.valid = d.valid;
  for (std::size_t i = 0; i < n; ++i) {
    if (d.valid[i] == 0) continue;
    Mat2 m;
    m << d.gradient[4 * i], d.gradient[4 * i + 1], d.gradient[4 * i + 2], d.gradient[4 * i + 3];
    r.matrix[i] = m;
    const double det = m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0);
    r.determinant[i] = det;
    // Maslov index: eigenvalues with negative real part (docs/quellen.md, row "Maslov-Index und
    // Phasenfaktor": Stamnes Eq. (0.8.12), BSc Optics Eq. (6.13); #467). Eigenvalues of a real
    // 2x2 matrix: tr/2 +- sqrt(tr^2/4 - det); a complex pair has real part tr/2 for both.
    const double half = 0.5 * (m(0, 0) + m(1, 1));
    const double disc = half * half - det;
    if (disc >= 0.0) {
      const double root = std::sqrt(disc);
      r.maslov[i] = static_cast<int>(half - root < 0.0) + static_cast<int>(half + root < 0.0);
    } else {
      r.maslov[i] = half < 0.0 ? 2 : 0;
    }
    if (std::abs(det) < options.caustic_threshold) r.caustic[i] = 1;
  }
  // A sign change of J along a mesh edge between valid nodes marks both ends.
  const auto sign = [](double v) { return static_cast<int>(v > 0.0) - static_cast<int>(v < 0.0); };
  for (const auto& [a, b] : edges(r.triangles)) {
    if (r.valid[a] != 0 && r.valid[b] != 0 && sign(r.determinant[a]) != sign(r.determinant[b])) {
      r.caustic[a] = 1;
      r.caustic[b] = 1;
    }
  }
  return r;
}

}  // namespace rtt::field
