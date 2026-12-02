#include "cloud.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace rtt::field::detail {

bool can_launch(const GridlessField& field, std::size_t i) {
  const SampleStatus st = field.status[i];
  if (st != SampleStatus::Ok && st != SampleStatus::Caustic) return false;
  const CVec3& u = field.amplitude[i];
  return field.points[i].allFinite() && std::isfinite(field.phase[i]) &&
         field.gradient[i].allFinite() && u.real().allFinite() && u.imag().allFinite();
}

bool usable_sample(const GridlessField& field, std::size_t i) {
  const SampleStatus st = field.status[i];
  if (st != SampleStatus::Ok && st != SampleStatus::Caustic) return false;
  const CVec3& u = field.amplitude[i];
  return field.points[i].allFinite() && std::isfinite(field.phase[i]) &&
         field.gradient[i].allFinite() && field.hessian[i].allFinite() && u.real().allFinite() &&
         u.imag().allFinite();
}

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
  geometry_.reserve(7 * triangles_.size());
  for (const auto& t : triangles_) {
    const Vec2& a = points_[t[0]];
    const Vec2 e1 = points_[t[1]] - a;
    const Vec2 e2 = points_[t[2]] - a;
    geometry_.insert(geometry_.end(), {a.x(), a.y(), e1.x(), e1.y(), e2.x(), e2.y(),
                                       e1.x() * e2.y() - e1.y() * e2.x()});
  }
  // Neighbour across edge e = (corner e, corner e + 1) of every triangle: sorted edge keys, an
  // edge shared by exactly two triangles links them (no std::map: this runs on large clouds, also
  // in Debug builds with sanitizers).
  struct Side {
    std::size_t lo;
    std::size_t hi;
    std::size_t index;  // 3 t + e
  };
  std::vector<Side> sides;
  sides.reserve(3 * triangles_.size());
  for (std::size_t t = 0; t < triangles_.size(); ++t) {
    for (std::size_t e = 0; e < 3; ++e) {
      const std::size_t a = triangles_[t][e];
      const std::size_t b = triangles_[t][(e + 1) % 3];
      sides.push_back({std::min(a, b), std::max(a, b), 3 * t + e});
    }
  }
  std::sort(sides.begin(), sides.end(), [](const Side& x, const Side& y) {
    return x.lo != y.lo ? x.lo < y.lo : (x.hi != y.hi ? x.hi < y.hi : x.index < y.index);
  });
  neighbours_.assign(3 * triangles_.size(), kNone);
  for (std::size_t i = 0; i < sides.size();) {
    std::size_t j = i + 1;
    while (j < sides.size() && sides[j].lo == sides[i].lo && sides[j].hi == sides[i].hi) ++j;
    if (j - i == 2) {
      neighbours_[sides[i].index] = sides[i + 1].index / 3;
      neighbours_[sides[i + 1].index] = sides[i].index / 3;
    }
    i = j;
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

std::optional<std::size_t> CloudIndex::nearest_other(std::size_t i) const {
  return search(points_[i], std::numeric_limits<double>::infinity(), i);
}

double CloudIndex::spacing(std::size_t i) const {
  const std::optional<std::size_t> j =
      search(points_.at(i), std::numeric_limits<double>::infinity(), i);
  if (!j) return std::numeric_limits<double>::infinity();
  return (points_[*j] - points_[i]).norm();
}

std::optional<std::array<double, 3>> CloudIndex::barycentric(std::size_t t, const Vec2& q) const {
  if (t >= triangles_.size()) throw std::out_of_range("CloudIndex::barycentric: no such triangle");
  // corner a, edges e1 = b - a and e2 = c - a, det = e1 x e2 (precomputed, plain doubles: the
  // support test calls this millions of times, also in Debug builds with sanitizers)
  const double* g = &geometry_[7 * t];
  const double det = g[6];
  if (det == 0.0) return std::nullopt;
  const double dx = q.x() - g[0];
  const double dy = q.y() - g[1];
  const double l1 = (dx * g[5] - dy * g[4]) / det;
  const double l2 = (g[2] * dy - g[3] * dx) / det;
  return std::array<double, 3>{1.0 - l1 - l2, l1, l2};
}

std::optional<Location> CloudIndex::locate(const Vec2& q, std::size_t& hint) const {
  // Walk from the hint towards q across the edge of the most negative weight (consecutive queries
  // are close, so this takes a step or two). A triangle with every weight above the tolerance
  // contains q well inside; otherwise (an edge or a corner within the tolerance, the outline, a
  // degenerate triangle) the full search decides.
  const double eps = 100.0 * std::numeric_limits<double>::epsilon();
  if (!q.allFinite()) return std::nullopt;
  // a few steps only: a query far from the hint (outside the pupil, across a gap) goes to the
  // bucket search at once
  std::size_t t = hint;
  for (int step = 0; step < 8 && t < triangles_.size(); ++step) {
    const auto w = barycentric(t, q);
    if (!w) break;
    const std::array<double, 3>& l = *w;
    if (l[0] > eps && l[1] > eps && l[2] > eps) {
      hint = t;
      return Location{t, l};
    }
    const std::size_t c = l[0] <= l[1] ? (l[0] <= l[2] ? 0 : 2) : (l[1] <= l[2] ? 1 : 2);
    if (l[c] >= -eps) break;               // on an edge within the tolerance
    t = neighbours_[3 * t + (c + 1) % 3];  // across the edge opposite corner c
  }
  const std::optional<Location> found = locate(q);
  if (found) hint = found->triangle;
  return found;
}

std::size_t CloudIndex::neighbour(std::size_t t, std::size_t e) const {
  return neighbours_.at(3 * t + e);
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
  // An edge of an allowed triangle is on the outline if no allowed triangle lies across it.
  // Each such edge is collected once, in the order of the sorted edge (numpy's np.unique).
  std::vector<std::pair<std::size_t, std::size_t>> outline;
  for (std::size_t t = 0; t < tris.size(); ++t) {
    if (allowed[t] == 0) continue;
    for (std::size_t e = 0; e < 3; ++e) {
      const std::size_t nb = index.neighbour(t, e);
      if (nb != CloudIndex::kNone && allowed[nb] != 0) continue;
      const std::size_t a = tris[t][e];
      const std::size_t b = tris[t][(e + 1) % 3];
      outline.emplace_back(std::min(a, b), std::max(a, b));
    }
  }
  std::sort(outline.begin(), outline.end());
  std::vector<std::vector<std::size_t>> neighbours(pts.size());
  for (const auto& [a, b] : outline) {
    neighbours[a].push_back(b);
    neighbours[b].push_back(a);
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
  allowed_.assign(tris.size(), 0);
  for (std::size_t t = 0; t < tris.size(); ++t) {
    double longest = 0.0;
    bool on_hull = false;
    double spacing = 0.0;
    for (std::size_t e = 0; e < 3; ++e) {
      const std::size_t a = tris[t][e];
      const std::size_t b = tris[t][(e + 1) % 3];
      longest = std::max(longest, (pts[a] - pts[b]).norm());
      // an edge without a neighbour is on the outline (the convex hull of a full Delaunay
      // triangulation)
      on_hull = on_hull || index.neighbour(t, e) == CloudIndex::kNone;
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
  const std::optional<Location> loc = index_->locate(q, hint_);
  if (loc && allowed_[loc->triangle] != 0) return true;
  // outside all triangles, or in a triangle across a gap: the reach of the nearest sample
  // decides; every reach is <= max_reach_, so the search stops there (same answer as the exact
  // nearest sample)
  const std::optional<std::size_t> i = index_->nearest_within(q, max_reach_);
  return i && (index_->points()[*i] - q).norm() <= reach_[*i];
}

}  // namespace rtt::field::detail
