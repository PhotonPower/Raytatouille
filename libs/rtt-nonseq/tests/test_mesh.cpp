// Triangle meshes of the non-sequential tracer (ADR 0061, points 1 and 5; #460 PR 1): the
// watertight ray/triangle test of Woop, Benthin and Wald (JCGT 2(1), 2013) and the BVH over the
// triangles of a mesh with the tie rule at shared edges and vertices.

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <vector>

#include "rtt/math/philox.hpp"
#include "rtt/math/types.hpp"
#include "rtt/nonseq/mesh.hpp"

using rtt::math::Vec3;
using rtt::nonseq::intersect_triangle;
using rtt::nonseq::MeshBvh;
using rtt::nonseq::MeshHit;
using rtt::nonseq::TriangleHit;
using rtt::nonseq::TriangleMesh;
using rtt::nonseq::WoopRay;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

std::optional<TriangleHit> hit(
    const Vec3& origin, const Vec3& dir, const Vec3& a, const Vec3& b, const Vec3& c) {
  return intersect_triangle(WoopRay::from(origin, dir.normalized()), a, b, c);
}

/// The unit cube [0, 1]^3 with 12 triangles, counter-clockwise seen from outside.
TriangleMesh cube() {
  TriangleMesh m;
  for (int k = 0; k < 8; ++k) m.nodes.emplace_back(k & 1, (k >> 1) & 1, (k >> 2) & 1);
  // faces as quads (counter-clockwise from outside), split along one diagonal
  const std::array<std::array<std::uint32_t, 4>, 6> quads{{{0, 2, 3, 1},    // z = 0, normal -z
                                                           {4, 5, 7, 6},    // z = 1, +z
                                                           {0, 1, 5, 4},    // y = 0, -y
                                                           {2, 6, 7, 3},    // y = 1, +y
                                                           {0, 4, 6, 2},    // x = 0, -x
                                                           {1, 3, 7, 5}}};  // x = 1, +x
  for (const auto& q : quads) {
    m.triangles.push_back({q[0], q[1], q[2]});
    m.triangles.push_back({q[0], q[2], q[3]});
  }
  return m;
}

/// Uniform numbers from Philox (the same stream on every platform).
struct Uniform {
  std::uint32_t n = 0;
  double operator()() {
    const auto w = rtt::math::philox4x32_10({n++, 0, 0, 0}, {460, 1});
    return rtt::math::uniform53(w[0], w[1]);
  }
};

Vec3 random_direction(Uniform& u) {
  const double z = 2.0 * u() - 1.0;
  const double phi = 2.0 * std::numbers::pi * u();
  const double r = std::sqrt(1.0 - z * z);
  return {r * std::cos(phi), r * std::sin(phi), z};
}

}  // namespace

TEST_CASE("Woop: hit point, barycentric weights, distance and side", "[nonseq][mesh]") {
  // The triangle (0,0,0), (1,0,0), (0,1,0) is counter-clockwise seen from +z (normal +z). A ray
  // from z = 1 downwards meets it from outside at (0.2, 0.2, 0): t = 1, u = 0.6 (weight of a),
  // v = w = 0.2 (hand computation of the edge functions, Woop 2013, §3).
  const Vec3 a(0, 0, 0);
  const Vec3 b(1, 0, 0);
  const Vec3 c(0, 1, 0);
  const auto h = hit({0.2, 0.2, 1.0}, {0, 0, -1}, a, b, c);
  REQUIRE(h);
  const TriangleHit r = *h;  // NOLINT(bugprone-unchecked-optional-access): REQUIRE above
  CHECK(std::abs(r.t - 1.0) < 1e-15);
  CHECK(std::abs(r.u - 0.6) < 1e-15);
  CHECK(std::abs(r.v - 0.2) < 1e-15);
  CHECK(std::abs(r.w - 0.2) < 1e-15);
  CHECK(r.from_outside);
  // from below: two-sided, the other side
  const auto below = hit({0.2, 0.2, -2.0}, {0, 0, 1}, a, b, c);
  REQUIRE(below);
  const TriangleHit rb = *below;  // NOLINT(bugprone-unchecked-optional-access): REQUIRE above
  CHECK(std::abs(rb.t - 2.0) < 1e-15);
  CHECK_FALSE(rb.from_outside);
  // an oblique ray: the hit point is origin + t d
  const Vec3 o(0.9, -0.4, 0.7);
  const Vec3 target(0.25, 0.35, 0.0);
  const Vec3 d = (target - o).normalized();
  const auto oblique = hit(o, d, a, b, c);
  REQUIRE(oblique);
  const TriangleHit ro = *oblique;  // NOLINT(bugprone-unchecked-optional-access): REQUIRE above
  CHECK(((o + ro.t * d) - target).norm() < 1e-14);
  CHECK(std::abs(ro.u + ro.v + ro.w - 1.0) < 1e-15);
  // behind the origin: a negative t (the caller filters by t_min)
  const auto back = hit({0.2, 0.2, 1.0}, {0, 0, 1}, a, b, c);
  REQUIRE(back);
  const TriangleHit rk = *back;  // NOLINT(bugprone-unchecked-optional-access): REQUIRE above
  CHECK(rk.t < 0.0);
}

TEST_CASE("Woop: misses, the plane of the triangle and degenerate triangles", "[nonseq][mesh]") {
  const Vec3 a(0, 0, 0);
  const Vec3 b(1, 0, 0);
  const Vec3 c(0, 1, 0);
  CHECK_FALSE(hit({0.8, 0.8, 1.0}, {0, 0, -1}, a, b, c));  // beyond the hypotenuse
  CHECK_FALSE(hit({-0.1, 0.5, 1.0}, {0, 0, -1}, a, b, c));
  // a ray in the plane of the triangle: det = 0, a miss (Woop 2013, §3.1)
  CHECK_FALSE(hit({-1.0, 0.2, 0.0}, {1, 0, 0}, a, b, c));
  // degenerate triangles: a line and a point
  CHECK_FALSE(hit({0.5, 0.0, 1.0}, {0, 0, -1}, a, b, Vec3(2, 0, 0)));
  CHECK_FALSE(hit({0.0, 0.0, 1.0}, {0, 0, -1}, a, a, a));
  // a zero direction gives no hit
  CHECK_FALSE(intersect_triangle(WoopRay::from({0.2, 0.2, 1.0}, Vec3::Zero()), a, b, c));
}

TEST_CASE("Woop: an edge counts as inside, so shared edges and vertices lose no ray",
          "[nonseq][mesh]") {
  // Two triangles of the square [0,1]^2 share the diagonal (0,0)-(1,1); rays exactly through
  // inner points of it hit at least one of them (Woop 2013, §3, §3.1). Also for rays in the
  // directions where kx and ky are swapped (negative D_z).
  const Vec3 p0(0, 0, 0);
  const Vec3 p1(1, 0, 0);
  const Vec3 p2(1, 1, 0);
  const Vec3 p3(0, 1, 0);
  for (const double dz : {-1.0, 1.0}) {
    // inner points of the shared edge (its end points are corners of the square, on its outer
    // boundary, where no neighbour catches a ray that rounding moves outside)
    for (int k = 1; k < 64; ++k) {
      const double s = k / 64.0;
      const Vec3 target(s, s, 0.0);
      for (const Vec3& tilt : {Vec3(0, 0, 0), Vec3(0.3, -0.2, 0), Vec3(-0.7, 0.1, 0)}) {
        const Vec3 d = (Vec3(0, 0, dz) + tilt).normalized();
        const Vec3 o = target - 2.0 * d;
        const bool first = hit(o, d, p0, p1, p2).has_value();
        const bool second = hit(o, d, p0, p2, p3).has_value();
        INFO("s " << s << " dz " << dz);
        CHECK((first || second));
      }
    }
  }
}

TEST_CASE("MeshBvh: rays through a closed cube are never lost", "[nonseq][mesh]") {
  // From an inside point every direction leaves the cube exactly once, also through edges and
  // corners; from outside, rays aimed at random points of the surface (with exact edge points
  // among them; corners from outside in their own test case) enter. Philox numbers, the same on
  // every platform.
  const MeshBvh mesh(cube());
  Uniform u;
  const Vec3 centre(0.5, 0.5, 0.5);
  for (int k = 0; k < 2000; ++k) {
    const Vec3 d = random_direction(u);
    const auto h = mesh.closest(centre, d, 0.0, kInf);
    REQUIRE(h);
    const MeshHit r = *h;             // NOLINT(bugprone-unchecked-optional-access): REQUIRE above
    CHECK_FALSE(r.hit.from_outside);  // leaving: the inner side
    const Vec3 p = centre + r.hit.t * d;
    CHECK(std::abs((p - centre).cwiseAbs().maxCoeff() - 0.5) < 1e-12);  // on the surface
  }
  // corners and edges exactly, from inside
  for (int k = 0; k < 8; ++k) {
    const Vec3 corner(k & 1, (k >> 1) & 1, (k >> 2) & 1);
    const Vec3 d = (corner - centre).normalized();
    const auto h = mesh.closest(centre, d, 0.0, kInf);
    REQUIRE(h);
    const MeshHit r = *h;  // NOLINT(bugprone-unchecked-optional-access): REQUIRE above
    CHECK((centre + r.hit.t * d - corner).norm() < 1e-12);
  }
  // from outside onto random surface points
  for (int k = 0; k < 2000; ++k) {
    Vec3 target(u(), u(), u());
    target[k % 3] = (k / 3) % 2;                // on a face
    if (k % 7 == 0) target[(k + 1) % 3] = 1.0;  // on an edge
    const Vec3 inward = (centre - target).normalized();
    const Vec3 o = target - 3.0 * inward;
    const auto h = mesh.closest(o, inward, 0.0, kInf);
    INFO("target " << target.transpose());
    REQUIRE(h);
    const MeshHit r = *h;  // NOLINT(bugprone-unchecked-optional-access): REQUIRE above
    CHECK(r.hit.from_outside);
    CHECK((o + r.hit.t * inward - target).norm() < 1e-12);
  }
}

TEST_CASE("MeshBvh: a ray grazing a convex edge passes, one meeting it from outside enters",
          "[nonseq][mesh]") {
  // ADR 0061, point 5: at the edge x = y = 1 of the cube the faces x = 1 and y = 1 both report
  // a hit. Along (1, -1, 0) the ray meets x = 1 from inside and y = 1 from outside: the sides
  // differ, it grazes and stays outside (no event). Along (-1, -1, 0) both faces are met from
  // outside: one event, the triangle with the smaller index. The origins are chosen so that the
  // sheared coordinates of the edge are exactly 0 (S_x = -1 or 1 exactly, Woop 2013, §3): the
  // rays pass exactly through the edge on every IEEE platform.
  const MeshBvh mesh(cube());
  const Vec3 graze = Vec3(1, -1, 0).normalized();
  CHECK_FALSE(mesh.closest({0.0, 2.0, 0.5}, graze, 0.0, kInf));
  const Vec3 enter = Vec3(-1, -1, 0).normalized();
  const auto h = mesh.closest({2.0, 2.0, 0.5}, enter, 0.0, kInf);
  REQUIRE(h);
  const MeshHit r = *h;  // NOLINT(bugprone-unchecked-optional-access): REQUIRE above
  CHECK(r.hit.from_outside);
  CHECK(std::abs(r.hit.t - std::sqrt(2.0)) < 1e-12);
  // the edge 3-7 lies in triangle 7 = (2, 7, 3) of the face y = 1 and in triangle 10 = (1, 3, 7)
  // of the face x = 1; the smaller index is the event
  CHECK(r.triangle == 7);
}

TEST_CASE("MeshBvh: through a corner from outside, entering and grazing", "[nonseq][mesh]") {
  // The corner (1, 1, 1) is node 7 of the cube, a vertex of the triangles 2, 3, 6, 7, 10 and 11.
  // Along (-1, -1, -1) all of them are met from outside: one event, triangle 2. Along
  // (1, -1, 0.5) the faces x = 1 and z = 1 are met from inside and y = 1 from outside: the ray
  // touches the corner from outside and leaves, no event. Exact origins as above (the ratios of
  // the direction components are powers of two).
  const MeshBvh mesh(cube());
  const Vec3 corner(1, 1, 1);
  const Vec3 enter = Vec3(-1, -1, -1).normalized();
  const auto h = mesh.closest({3.0, 3.0, 3.0}, enter, 0.0, kInf);
  REQUIRE(h);
  const MeshHit r = *h;  // NOLINT(bugprone-unchecked-optional-access): REQUIRE above
  CHECK(r.hit.from_outside);
  CHECK(r.triangle == 2);
  CHECK((Vec3(3.0, 3.0, 3.0) + r.hit.t * enter - corner).norm() < 1e-12);
  const Vec3 graze = Vec3(1, -1, 0.5).normalized();
  CHECK_FALSE(mesh.closest({-1.0, 3.0, 0.0}, graze, 0.0, kInf));
}

TEST_CASE("MeshBvh: a ray grazing a concave edge inside goes on to the far face",
          "[nonseq][mesh]") {
  // An L-shaped prism: the cross-section (0,0), (2,0), (2,1), (1,1), (1,2), (0,2), z in [0, 1];
  // the concave edge is x = y = 1. A ray inside along (2, -1, 0) through (1, 1, 0.5) meets the
  // face x = 1 (outward +x) from inside and the face y = 1 (outward +y) from outside: it grazes
  // the edge and stays inside (ADR 0061, point 5), and the search goes on to the exit through
  // the face x = 2 at (2, 0.5, 0.5). S_x = -1/2 exactly, so the ray passes exactly through the
  // edge. Without the graze rule the event would be the edge at t = sqrt(0.3125).
  TriangleMesh m;
  const std::array<std::array<double, 2>, 6> poly{{{0, 0}, {2, 0}, {2, 1}, {1, 1}, {1, 2}, {0, 2}}};
  for (const double z : {0.0, 1.0}) {
    for (const auto& p : poly) m.nodes.emplace_back(p[0], p[1], z);
  }
  // bottom (normal -z, clockwise seen from +z) and top (+z): fans from the corner (0, 0)
  for (std::uint32_t i = 1; i + 1 < 6; ++i) {
    m.triangles.push_back({0, i + 1, i});
    m.triangles.push_back({6, 6 + i, 6 + i + 1});
  }
  // sides: the quad (i, i+1, i+1+6, i+6) is counter-clockwise from outside
  for (std::uint32_t i = 0; i < 6; ++i) {
    const std::uint32_t j = (i + 1) % 6;
    m.triangles.push_back({i, j, j + 6});
    m.triangles.push_back({i, j + 6, i + 6});
  }
  const MeshBvh mesh(m);
  // the mesh is closed and outward: from inside the exit is met from inside
  const Vec3 o(0.5, 1.25, 0.5);
  const Vec3 d = Vec3(2, -1, 0).normalized();
  const auto h = mesh.closest(o, d, 0.0, kInf);
  REQUIRE(h);
  const MeshHit r = *h;  // NOLINT(bugprone-unchecked-optional-access): REQUIRE above
  CHECK_FALSE(r.hit.from_outside);
  CHECK((o + r.hit.t * d - Vec3(2.0, 0.5, 0.5)).norm() < 1e-12);
  CHECK(std::abs(mesh.normal(r.triangle).x() - 1.0) < 1e-15);  // the face x = 2
}

TEST_CASE("MeshBvh: t_min and t_max bound the event and its tie group", "[nonseq][mesh]") {
  // Two triangles parallel to x = 0 (normal +x): index 0 at x = 1 + 4e-10, index 1 at x = 1,
  // both within the tie window of a ray along +x. Without bounds the group is one event with
  // the smaller index 0. With t_max = 1 + 2e-10 the triangle 0 lies beyond t_max and must not
  // enter the group; with t_min = 1 + 2e-10 only triangle 0 is left. t_max at the hit itself
  // excludes it (open interval).
  constexpr double kFar = 1.0 + 4e-10;
  TriangleMesh m;
  for (const double x : {kFar, 1.0}) {
    m.nodes.emplace_back(x, 0.0, 0.0);
    m.nodes.emplace_back(x, 1.0, 0.0);
    m.nodes.emplace_back(x, 0.0, 1.0);
  }
  m.triangles = {{0, 1, 2}, {3, 4, 5}};
  const MeshBvh mesh(m);
  const Vec3 o(0.0, 0.25, 0.25);
  const Vec3 d(1.0, 0.0, 0.0);
  const auto both = mesh.closest(o, d, 0.0, kInf);
  REQUIRE(both);
  const MeshHit rb = *both;  // NOLINT(bugprone-unchecked-optional-access): REQUIRE above
  CHECK(rb.triangle == 0);
  CHECK_FALSE(rb.hit.from_outside);
  const auto near = mesh.closest(o, d, 0.0, 1.0 + 2e-10);
  REQUIRE(near);
  const MeshHit rn = *near;  // NOLINT(bugprone-unchecked-optional-access): REQUIRE above
  CHECK(rn.triangle == 1);
  CHECK(rn.hit.t == 1.0);
  const auto far = mesh.closest(o, d, 1.0 + 2e-10, kInf);
  REQUIRE(far);
  const MeshHit rf = *far;  // NOLINT(bugprone-unchecked-optional-access): REQUIRE above
  CHECK(rf.triangle == 0);
  CHECK(std::abs(rf.hit.t - kFar) < 1e-15);
  CHECK_FALSE(mesh.closest(o, d, 0.0, 1.0));
}

TEST_CASE("MeshBvh: the BVH finds the nearest hit as the brute force does", "[nonseq][mesh]") {
  // A tessellated sphere of radius 2 (latitude-longitude, 40 x 80 cells, outward); random rays
  // from outside and inside: the BVH query and a loop over all triangles give the same triangle
  // and t (no ties for random rays).
  TriangleMesh m;
  constexpr int kLat = 40;
  constexpr int kLon = 80;
  for (int i = 0; i <= kLat; ++i) {
    for (int j = 0; j < kLon; ++j) {
      const double th = std::numbers::pi * i / kLat;
      const double ph = 2.0 * std::numbers::pi * j / kLon;
      m.nodes.emplace_back(2.0 * std::sin(th) * std::cos(ph), 2.0 * std::sin(th) * std::sin(ph),
                           2.0 * std::cos(th));
    }
  }
  const auto id = [](int i, int j) { return static_cast<std::uint32_t>(i * kLon + (j % kLon)); };
  for (int i = 0; i < kLat; ++i) {
    for (int j = 0; j < kLon; ++j) {
      // outward: counter-clockwise seen from outside
      if (i > 0) m.triangles.push_back({id(i, j), id(i + 1, j), id(i, j + 1)});
      if (i + 1 < kLat) m.triangles.push_back({id(i, j + 1), id(i + 1, j), id(i + 1, j + 1)});
    }
  }
  const MeshBvh mesh(m);
  Uniform u;
  int hits = 0;
  for (int k = 0; k < 500; ++k) {
    const Vec3 o = k % 2 == 0 ? Vec3(4.0 * (u() - 0.5), 4.0 * (u() - 0.5), 5.0)
                              : Vec3(0.5 * (u() - 0.5), 0.5 * (u() - 0.5), 0.1);
    const Vec3 d = k % 2 == 0 ? Vec3(0.3 * (u() - 0.5), 0.3 * (u() - 0.5), -1.0).normalized()
                              : random_direction(u);
    const auto h = mesh.closest(o, d, 0.0, kInf);
    std::optional<MeshHit> brute;
    double best_t = kInf;
    const WoopRay ray = WoopRay::from(o, d);
    for (std::uint32_t t = 0; t < m.triangles.size(); ++t) {
      const auto& tri = m.triangles[t];
      const auto th = intersect_triangle(ray, m.nodes[tri[0]], m.nodes[tri[1]], m.nodes[tri[2]]);
      if (th && th->t > 0.0 && th->t < best_t) {
        best_t = th->t;
        brute = MeshHit{t, *th};
      }
    }
    REQUIRE(h.has_value() == brute.has_value());
    if (h) {
      ++hits;
      const MeshHit got = *h;       // NOLINT(bugprone-unchecked-optional-access): checked above
      const MeshHit want = *brute;  // NOLINT(bugprone-unchecked-optional-access): equal presence
      CHECK(got.triangle == want.triangle);
      CHECK(got.hit.t == want.hit.t);  // the same kernel on the same ray
      CHECK(got.hit.from_outside == (k % 2 == 0));
    }
  }
  CHECK(hits > 300);  // guard: most rays meet the sphere
  // the outward normal of a triangle
  const Vec3 n = mesh.normal(0);
  const auto& tri = m.triangles[0];
  const Vec3 centroid = (m.nodes[tri[0]] + m.nodes[tri[1]] + m.nodes[tri[2]]) / 3.0;
  CHECK(n.dot(centroid) > 0.0);
  CHECK(std::abs(n.norm() - 1.0) < 1e-15);
}

TEST_CASE("MeshBvh: invalid meshes are rejected", "[nonseq][mesh]") {
  TriangleMesh m = cube();
  m.triangles.push_back({0, 1, 8});  // index out of range
  CHECK_THROWS_AS(MeshBvh(m), std::invalid_argument);
  m = cube();
  m.nodes[3] = Vec3(std::numeric_limits<double>::quiet_NaN(), 0, 0);
  CHECK_THROWS_AS(MeshBvh(m), std::invalid_argument);
  CHECK_THROWS_AS(MeshBvh(TriangleMesh{}), std::invalid_argument);
}
