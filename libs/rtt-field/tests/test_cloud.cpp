// Search structures over a cloud (#468; src/cloud.hpp, internal): nearest sample and point
// location against brute force, the pupil support (Fieldtracing `chain._support`) on clouds with
// known edges.

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <vector>

#include "../src/cloud.hpp"
#include "rtt/field/mesh.hpp"
#include "rtt/math/philox.hpp"

using rtt::field::MeshOptions;
using rtt::field::Triangles;
using rtt::field::triangulate;
using rtt::field::Vec2;
using rtt::field::detail::CloudIndex;
using rtt::field::detail::PupilSupport;

namespace {

constexpr double kPi = std::numbers::pi;

// Uniform numbers in [lo, hi) from Philox (deterministic on every platform).
struct Uniform {
  std::uint32_t seed;
  std::uint32_t counter = 0;
  double operator()(double lo, double hi) {
    const auto w = rtt::math::philox4x32_10({counter++, 0, 0, 0}, {seed, 0x434C4F55u});
    return lo + (hi - lo) * rtt::math::uniform53(w[0], w[1]);
  }
};

// The full Delaunay triangulation (no triangle removed), as scipy's Delaunay.
Triangles full_delaunay(const std::vector<Vec2>& points) {
  MeshOptions options;
  options.min_quality = 0.0;
  return triangulate(points, options);
}

std::size_t brute_nearest(const std::vector<Vec2>& points, const Vec2& q) {
  std::size_t best = 0;
  for (std::size_t i = 1; i < points.size(); ++i) {
    if ((points[i] - q).norm() < (points[best] - q).norm()) best = i;
  }
  return best;
}

// Grid of step h over [-r, r]^2, only points with keep(x, y).
template <class Keep>
std::vector<Vec2> grid_cloud(double r, int samples, Keep keep) {
  std::vector<Vec2> pts;
  const double h = 2.0 * r / (samples - 1);
  for (int j = 0; j < samples; ++j) {
    for (int i = 0; i < samples; ++i) {
      const Vec2 p(-r + h * i, -r + h * j);
      if (keep(p.x(), p.y())) pts.push_back(p);
    }
  }
  return pts;
}

// Centre plus rings k = 1..rings with 6k samples on radius k / rings of `radius` (the rim
// samples lie on the edge, as for a ray-traced pupil).
std::vector<Vec2> ring_cloud(double radius, int rings) {
  std::vector<Vec2> pts = {Vec2(0.0, 0.0)};
  for (int k = 1; k <= rings; ++k) {
    for (int j = 0; j < 6 * k; ++j) {
      const double a = 2.0 * kPi * j / (6 * k);
      pts.emplace_back(radius * k / rings * std::cos(a), radius * k / rings * std::sin(a));
    }
  }
  return pts;
}

}  // namespace

TEST_CASE("CloudIndex: nearest sample and spacing equal brute force", "[field][cloud]") {
  Uniform u{7};
  std::vector<Vec2> pts;
  pts.reserve(401);
  for (int i = 0; i < 400; ++i) pts.emplace_back(u(-1.0, 1.0), u(-0.5, 0.5));
  pts.push_back(pts[17]);  // a duplicate: spacing 0
  const CloudIndex index(pts, full_delaunay(pts));
  for (int i = 0; i < 2000; ++i) {
    const Vec2 q(u(-1.6, 1.6), u(-1.2, 1.2));  // also far outside the cloud
    const std::size_t got = index.nearest(q);
    const std::size_t want = brute_nearest(pts, q);
    INFO("query " << q.transpose());
    CHECK((pts[got] - q).norm() == (pts[want] - q).norm());
    CHECK(got <= want);  // ties go to the smaller index
  }
  for (std::size_t i = 0; i < pts.size(); ++i) {
    double want = std::numeric_limits<double>::infinity();
    for (std::size_t j = 0; j < pts.size(); ++j) {
      if (j != i) want = std::min(want, (pts[j] - pts[i]).norm());
    }
    CHECK(index.spacing(i) == want);
  }
  CHECK(index.spacing(17) == 0.0);
  // nearest_within stops at the radius
  const Vec2 far(5.0, 0.0);
  CHECK_FALSE(index.nearest_within(far, 1.0).has_value());
  REQUIRE(index.nearest_within(far, 10.0).has_value());
  CHECK(index.nearest_within(far, 10.0).value_or(0) == brute_nearest(pts, far));
}

TEST_CASE("CloudIndex: point location reproduces the query, none outside the hull",
          "[field][cloud]") {
  Uniform u{11};
  std::vector<Vec2> pts;
  for (int i = 0; i < 300; ++i) {
    const double r = std::sqrt(u(0.0, 1.0));
    const double a = u(0.0, 2.0 * kPi);
    pts.emplace_back(r * std::cos(a), r * std::sin(a));
  }
  const CloudIndex index(pts, full_delaunay(pts));
  int inside = 0;
  for (int i = 0; i < 2000; ++i) {
    const Vec2 q(u(-1.2, 1.2), u(-1.2, 1.2));
    const std::optional<rtt::field::detail::Location> loc = index.locate(q);
    if (q.norm() < 0.9 && !loc) FAIL("no triangle for an inner point " << q.transpose());
    if (q.norm() > 1.0 + 1e-12) CHECK_FALSE(loc.has_value());  // outside the unit disc
    if (!loc) continue;
    ++inside;
    const rtt::field::detail::Location& l = *loc;
    const auto& t = index.triangles()[l.triangle];
    Vec2 back = Vec2::Zero();
    double sum = 0.0;
    for (std::size_t c = 0; c < 3; ++c) {
      back += l.weights[c] * pts[t[c]];
      sum += l.weights[c];
      CHECK(l.weights[c] >= -1e-13);
    }
    CHECK(std::abs(sum - 1.0) < 1e-14);
    CHECK((back - q).norm() < 1e-14);
  }
  CHECK(inside > 1000);

  // the hint changes no result, also for queries near edges and outside
  std::size_t hint = 0;
  for (int i = 0; i < 4000; ++i) {
    const Vec2 q = i % 2 == 0 ? Vec2(u(-1.1, 1.1), u(-1.1, 1.1))
                              : pts[static_cast<std::size_t>(i) % pts.size()];
    const auto plain = index.locate(q);
    const auto hinted = index.locate(q, hint);
    REQUIRE(plain.has_value() == hinted.has_value());
    if (plain && hinted) {
      CHECK(plain->triangle == hinted->triangle);
      CHECK(plain->weights == hinted->weights);
    }
  }
}

TEST_CASE("PupilSupport: a grid disc is widened by half a spacing", "[field][cloud]") {
  const double r = 1.0;
  const int samples = 41;
  const double h = 2.0 * r / (samples - 1);
  const auto pts =
      grid_cloud(r, samples, [r](double x, double y) { return x * x + y * y <= r * r; });
  const CloudIndex index(pts, full_delaunay(pts));
  const PupilSupport support(index);
  CHECK(support.inside(0.0, 0.0));
  CHECK(support.inside(0.3, -0.2));
  // the outermost sample on +x is (1, 0): the edge lies half a step beyond it
  CHECK(support.inside(1.0 + 0.4 * h, 0.0));
  CHECK_FALSE(support.inside(1.0 + 0.6 * h, 0.0));
  // the grid staircase is not a smooth outline: every reach is half the spacing
  for (std::size_t i = 0; i < pts.size(); ++i) CHECK(support.reach()[i] == 0.5 * index.spacing(i));
}

TEST_CASE("PupilSupport: rim samples on a smooth outline are not widened", "[field][cloud]") {
  const double radius = 1.2;
  const int rings = 24;
  const auto pts = ring_cloud(radius, rings);
  const CloudIndex index(pts, full_delaunay(pts));
  const PupilSupport support(index);
  const std::size_t rim_first = pts.size() - static_cast<std::size_t>(6 * rings);
  std::size_t on_edge = 0;
  for (std::size_t i = rim_first; i < pts.size(); ++i) on_edge += support.reach()[i] == 0.0 ? 1 : 0;
  CHECK(on_edge == 6 * rings);  // every rim sample
  for (std::size_t i = 0; i < rim_first; ++i) CHECK(support.reach()[i] > 0.0);
  const double spacing = radius / rings;
  // just outside a rim sample: no widening; inside the disc everywhere
  const double a = 2.0 * kPi * 5 / (6 * rings);
  CHECK_FALSE(support.inside((radius + 0.1 * spacing) * std::cos(a),
                             (radius + 0.1 * spacing) * std::sin(a)));
  CHECK(support.inside((radius - 0.1 * spacing) * std::cos(a),
                       (radius - 0.1 * spacing) * std::sin(a)));
}

TEST_CASE("PupilSupport: an obstruction stays a hole, a concave outline is not filled",
          "[field][cloud]") {
  const double r = 4.4;
  const auto annulus = grid_cloud(
      r, 61, [r](double x, double y) { return std::hypot(x, y) <= r && std::hypot(x, y) >= 1.5; });
  const CloudIndex a(annulus, full_delaunay(annulus));
  const PupilSupport hole(a);
  CHECK_FALSE(hole.inside(0.0, 0.0));
  CHECK_FALSE(hole.inside(0.8, 0.5));
  CHECK(hole.inside(3.0, 0.1));

  // sector of an annulus about (0, -3): concave towards (0, -3)
  const auto sector = grid_cloud(r, 61, [r](double x, double y) {
    const double rr = std::hypot(x, y + 3.0);
    return rr <= 7.0 && rr >= 4.5 && std::hypot(x, y) <= r;
  });
  const CloudIndex s(sector, full_delaunay(sector));
  const PupilSupport concave(s);
  CHECK_FALSE(concave.inside(0.0, 1.0));  // inside the hull, outside the sector (r = 4 < 4.5)
  CHECK(concave.inside(0.0, 2.5));        // in the sector (r = 5.5)
}
