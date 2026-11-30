#include "cloud.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace rtt::field::detail {

CloudIndex::CloudIndex(std::span<const Vec2> points, Triangles triangles)
    : points_(points.begin(), points.end()), triangles_(std::move(triangles)) {
  if (points_.empty()) throw std::invalid_argument("CloudIndex: no points");
  double x1 = -std::numeric_limits<double>::infinity();
  double y1 = x1;
  x0_ = std::numeric_limits<double>::infinity();
  y0_ = x0_;
  for (const Vec2& p : points_) {
    if (!p.allFinite()) throw std::invalid_argument("CloudIndex: points must be finite");
    x0_ = std::min(x0_, p.x());
    x1 = std::max(x1, p.x());
    y0_ = std::min(y0_, p.y());
    y1 = std::max(y1, p.y());
  }
  for (const auto& t : triangles_) {
    for (const std::size_t v : t) {
      if (v >= points_.size())
        throw std::invalid_argument("CloudIndex: triangle index out of range");
    }
  }
  // About two samples per bucket (Fieldtracing SupportTest).
  const double w = std::max(x1 - x0_, 1e-300);
  const double h = std::max(y1 - y0_, 1e-300);
  const double cells = std::max(1.0, static_cast<double>(points_.size()) / 2.0);
  cell_ = std::sqrt(w * h / cells);
  if (!(cell_ > 0.0) || !std::isfinite(cell_)) cell_ = std::max(w, h);
  // A very flat cloud would get a huge number of buckets along its long side: cap at the count of
  // samples per axis.
  const double cap = static_cast<double>(points_.size());
  cell_ = std::max({cell_, w / cap, h / cap});
  nx_ = static_cast<long>(std::floor(w / cell_)) + 1;
  ny_ = static_cast<long>(std::floor(h / cell_)) + 1;
  const auto buckets = static_cast<std::size_t>(nx_ * ny_);
  point_buckets_.assign(buckets, {});
  triangle_buckets_.assign(buckets, {});
  for (std::size_t i = 0; i < points_.size(); ++i) {
    point_buckets_[bucket(cell_x(points_[i].x()), cell_y(points_[i].y()))].push_back(i);
  }
  for (std::size_t t = 0; t < triangles_.size(); ++t) {
    double a0 = std::numeric_limits<double>::infinity();
    double a1 = -a0;
    double b0 = a0;
    double b1 = -a0;
    for (const std::size_t v : triangles_[t]) {
      a0 = std::min(a0, points_[v].x());
      a1 = std::max(a1, points_[v].x());
      b0 = std::min(b0, points_[v].y());
      b1 = std::max(b1, points_[v].y());
    }
    for (long j = cell_y(b0); j <= cell_y(b1); ++j) {
      for (long i = cell_x(a0); i <= cell_x(a1); ++i) triangle_buckets_[bucket(i, j)].push_back(t);
    }
  }
}

long CloudIndex::cell_x(double x) const {
  const double c = std::floor((x - x0_) / cell_);
  if (!(c > 0.0)) return 0;  // also NaN
  return c >= static_cast<double>(nx_ - 1) ? nx_ - 1 : static_cast<long>(c);
}

long CloudIndex::cell_y(double y) const {
  const double c = std::floor((y - y0_) / cell_);
  if (!(c > 0.0)) return 0;
  return c >= static_cast<double>(ny_ - 1) ? ny_ - 1 : static_cast<long>(c);
}

std::size_t CloudIndex::bucket(long i, long j) const {
  return static_cast<std::size_t>(j * nx_ + i);
}

double CloudIndex::outside_distance(const Vec2& q) const {
  const double ox = std::max({x0_ - q.x(), q.x() - (x0_ + static_cast<double>(nx_) * cell_), 0.0});
  const double oy = std::max({y0_ - q.y(), q.y() - (y0_ + static_cast<double>(ny_) * cell_), 0.0});
  return std::hypot(ox, oy);
}

std::optional<std::size_t> CloudIndex::search(const Vec2& q,
                                              double radius,
                                              std::optional<std::size_t> skip) const {
  // Rings of buckets around the (clamped) bucket of q. Every sample in ring r lies at least
  // max(outside, (r - 1) cell) from q; the search stops once that bound exceeds the best
  // distance or the radius.
  const long i0 = cell_x(q.x());
  const long j0 = cell_y(q.y());
  const double outside = outside_distance(q);
  if (outside > radius) return std::nullopt;
  double best = std::numeric_limits<double>::infinity();
  std::optional<std::size_t> arg;
  const long rings = std::max(nx_, ny_);
  for (long r = 0; r <= rings; ++r) {
    const double bound = std::max(outside, (static_cast<double>(r) - 1.0) * cell_);
    if (bound > radius || (arg && bound > best)) break;
    for (long j = j0 - r; j <= j0 + r; ++j) {
      if (j < 0 || j >= ny_) continue;
      for (long i = i0 - r; i <= i0 + r; ++i) {
        if (i < 0 || i >= nx_ || (std::abs(i - i0) != r && std::abs(j - j0) != r)) continue;
        for (const std::size_t v : point_buckets_[bucket(i, j)]) {
          if (skip && v == *skip) continue;
          const double d = (points_[v] - q).norm();
          if (d < best || (d == best && arg && v < *arg)) {
            best = d;
            arg = v;
          }
        }
      }
    }
  }
  if (arg && best > radius) return std::nullopt;
  return arg;
}

std::size_t CloudIndex::nearest(const Vec2& q) const {
  const std::optional<std::size_t> i = search(q, std::numeric_limits<double>::infinity(), {});
  return i.value_or(0);  // never empty: there is at least one point
}

std::optional<std::size_t> CloudIndex::nearest_within(const Vec2& q, double radius) const {
  return search(q, radius, {});
}

double CloudIndex::spacing(std::size_t i) const {
  const std::optional<std::size_t> j =
      search(points_.at(i), std::numeric_limits<double>::infinity(), i);
  if (!j) return std::numeric_limits<double>::infinity();
  return (points_[*j] - points_[i]).norm();
}

std::optional<std::array<double, 3>> CloudIndex::barycentric(std::size_t t, const Vec2& q) const {
  const auto& tri = triangles_.at(t);
  const Vec2& a = points_[tri[0]];
  const Vec2 e1 = points_[tri[1]] - a;
  const Vec2 e2 = points_[tri[2]] - a;
  const double det = e1.x() * e2.y() - e1.y() * e2.x();
  if (det == 0.0) return std::nullopt;
  const Vec2 d = q - a;
  const double l1 = (d.x() * e2.y() - d.y() * e2.x()) / det;
  const double l2 = (e1.x() * d.y() - e1.y() * d.x()) / det;
  return std::array<double, 3>{1.0 - l1 - l2, l1, l2};
}

std::optional<Location> CloudIndex::locate(const Vec2& q) const {
  if (!q.allFinite()) return std::nullopt;
  if (q.x() < x0_ - cell_ || q.y() < y0_ - cell_ ||
      q.x() > x0_ + (static_cast<double>(nx_) + 1.0) * cell_ ||
      q.y() > y0_ + (static_cast<double>(ny_) + 1.0) * cell_) {
    return std::nullopt;
  }
  // tolerance of scipy's find_simplex
  const double eps = 100.0 * std::numeric_limits<double>::epsilon();
  std::optional<Location> found;
  for (const std::size_t t : triangle_buckets_[bucket(cell_x(q.x()), cell_y(q.y()))]) {
    if (found && t >= found->triangle) continue;  // the first triangle in index order
    const auto w = barycentric(t, q);
    if (w && (*w)[0] >= -eps && (*w)[1] >= -eps && (*w)[2] >= -eps) found = Location{t, *w};
  }
  return found;
}

namespace {

// Outline edges of the allowed triangles (used by exactly one), with each end's two outline
// neighbours: the samples through which the outline runs smoothly get no widening
// (Fieldtracing `chain._on_smooth_outline`, issue #85 there).
std::vector<std::uint8_t> on_smooth_outline(const CloudIndex& index,
                                            const std::vector<std::uint8_t>& allowed,
                                            const std::vector<double>& local) {
  const auto& pts = index.points();
  const auto& tris = index.triangles();
  std::map<std::pair<std::size_t, std::size_t>, int> count;
  for (std::size_t t = 0; t < tris.size(); ++t) {
    if (allowed[t] == 0) continue;
    for (std::size_t e = 0; e < 3; ++e) {
      const std::size_t a = tris[t][e];
      const std::size_t b = tris[t][(e + 1) % 3];
      ++count[{std::min(a, b), std::max(a, b)}];
    }
  }
  // neighbours on the outline per vertex, in the order of the sorted outline edges (numpy's
  // stable argsort of the edge ends)
  std::vector<std::vector<std::size_t>> neighbours(pts.size());
  for (const auto& [edge, c] : count) {
    if (c != 1) continue;
    neighbours[edge.first].push_back(edge.second);
    neighbours[edge.second].push_back(edge.first);
  }
  std::vector<double> deviation(pts.size(), 0.0);
  for (std::size_t v = 0; v < pts.size(); ++v) {
    if (neighbours[v].size() != 2) continue;
    const Vec2& a = pts[neighbours[v][0]];
    const Vec2& b = pts[neighbours[v][1]];
    const Vec2 chord = b - a;
    const double length = chord.norm();
    const double cross =
        std::abs(chord.x() * (pts[v].y() - a.y()) - chord.y() * (pts[v].x() - a.x()));
    deviation[v] = cross / std::max(length, 1e-300);
  }
  std::vector<std::uint8_t> smooth(pts.size(), 0);
  for (std::size_t v = 0; v < pts.size(); ++v) {
    if (neighbours[v].size() != 2) continue;
    // a curve sampled along its length bends a little at every sample, evenly; a grid cut by
    // the pupil runs straight between steps (zero) and turns at them (large)
    const double d = deviation[v];
    const bool small = d > 1e-6 * local[v] && d <= PupilSupport::kSupportSmooth * local[v];
    const double dl = deviation[neighbours[v][0]];
    const double dr = deviation[neighbours[v][1]];
    const bool ok_left = dl >= 0.5 * d && dl <= 2.0 * d;
    const bool ok_right = dr >= 0.5 * d && dr <= 2.0 * d;
    smooth[v] = small && ok_left && ok_right ? 1 : 0;
  }
  return smooth;
}

}  // namespace

PupilSupport::PupilSupport(const CloudIndex& index) : index_(&index) {
  const auto& pts = index.points();
  const auto& tris = index.triangles();
  std::vector<double> local(pts.size());
  for (std::size_t i = 0; i < pts.size(); ++i) local[i] = index.spacing(i);
  // edges of the triangulation used once: on the outline (the convex hull of a full Delaunay
  // triangulation)
  std::map<std::pair<std::size_t, std::size_t>, int> count;
  for (const auto& t : tris) {
    for (std::size_t e = 0; e < 3; ++e) {
      const std::size_t a = t[e];
      const std::size_t b = t[(e + 1) % 3];
      ++count[{std::min(a, b), std::max(a, b)}];
    }
  }
  allowed_.assign(tris.size(), 0);
  for (std::size_t t = 0; t < tris.size(); ++t) {
    double longest = 0.0;
    bool on_hull = false;
    double spacing = 0.0;
    for (std::size_t e = 0; e < 3; ++e) {
      const std::size_t a = tris[t][e];
      const std::size_t b = tris[t][(e + 1) % 3];
      longest = std::max(longest, (pts[a] - pts[b]).norm());
      on_hull = on_hull || count[{std::min(a, b), std::max(a, b)}] == 1;
      spacing = std::max(spacing, local[a]);
    }
    const Vec2 ea = pts[tris[t][1]] - pts[tris[t][0]];
    const Vec2 eb = pts[tris[t][2]] - pts[tris[t][0]];
    const double area = 0.5 * std::abs(ea.x() * eb.y() - ea.y() * eb.x());
    const bool flat = 2.0 * area / std::max(longest, 1e-300) <= kSupportHullHeight * spacing;
    allowed_[t] = (longest <= kSupportGap * spacing) || (on_hull && flat) ? 1 : 0;
  }
  reach_.resize(pts.size());
  for (std::size_t i = 0; i < pts.size(); ++i) reach_[i] = 0.5 * local[i];
  const std::vector<std::uint8_t> smooth = on_smooth_outline(index, allowed_, local);
  for (std::size_t i = 0; i < pts.size(); ++i) {
    if (smooth[i] != 0) reach_[i] = 0.0;
    if (std::isfinite(reach_[i])) max_reach_ = std::max(max_reach_, reach_[i]);
  }
}

bool PupilSupport::inside(double x, double y) const {
  const Vec2 q(x, y);
  const std::optional<Location> loc = index_->locate(q);
  if (loc && allowed_[loc->triangle] != 0) return true;
  // outside all triangles, or in a triangle across a gap: the reach of the nearest sample
  // decides; every reach is <= max_reach_, so the search stops there (same answer as the exact
  // nearest sample)
  const std::optional<std::size_t> i = index_->nearest_within(q, max_reach_);
  return i && (index_->points()[*i] - q).norm() <= reach_[*i];
}

}  // namespace rtt::field::detail
