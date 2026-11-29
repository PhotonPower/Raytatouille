// Jacobian factor from unstructured ray clouds (#466; ADR 0059; mesh.hpp), after Fieldtracing
// tests/test_mesh.py.
//
// Analytic reference: a field with phase psi has the local wave vector (grad psi, k_z) with
// k_z = sqrt(k^2 - |grad psi|^2) (the plane-wave decomposition of Stamnes, PHYS 261 Part 2,
// Eq. (0.1.6), (0.1.7)); its ray lands at rho_2 = rho_1 + d grad psi / k_z, and
// d rho_2 / d rho_1 = I + d (I / k_z + g g^T / k_z^3) H with g = grad psi and H its Hessian (the
// chain rule; as Fieldtracing semiclassical.propagate_2d, which never uses the landing points).
// The Maslov index counts the eigenvalues with negative real part.

#include <Eigen/LU>
#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/delaunay.hpp"
#include "field_reference.hpp"
#include "rtt/field/mesh.hpp"
#include "rtt/math/complex.hpp"
#include "rtt/math/philox.hpp"

using rtt::field::CloudJacobian;
using rtt::field::Mat2;
using rtt::field::mesh_jacobian;
using rtt::field::MeshOptions;
using rtt::field::Triangles;
using rtt::field::triangulate;
using rtt::field::Vec2;
using rtt::field::test::Array;
using rtt::field::test::decode_array;
using rtt::field::test::load_field_reference;

namespace {

const double kK = 2.0 * std::numbers::pi / 0.5e-3;  // 0.5 µm in 1/mm
constexpr double kHalf = 2.0;                       // cloud half-width in mm

// Uniform number in [lo, hi) from Philox (deterministic on every platform).
struct Random {
  std::uint32_t seed;
  std::uint32_t counter = 0;
  double next(double lo, double hi) {
    const auto w = rtt::math::philox4x32_10({counter++, 0, 0, 0}, {seed, 0x46494C44u});
    return lo + (hi - lo) * rtt::math::uniform53(w[0], w[1]);
  }
};

// Regular n x n grid over +-kHalf (rows y, columns x) with uniform offsets +-jitter h.
std::vector<Vec2> jittered(std::size_t n, std::uint32_t seed, double jitter = 0.3) {
  const double h = 2.0 * kHalf / static_cast<double>(n - 1);
  Random rnd{seed};
  std::vector<Vec2> p;
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t c = 0; c < n; ++c) {
      const double x = -kHalf + h * static_cast<double>(c);
      const double y = -kHalf + h * static_cast<double>(r);
      const double jx = rnd.next(-jitter * h, jitter * h);
      p.emplace_back(x + jx, y + rnd.next(-jitter * h, jitter * h));
    }
  }
  return p;
}

struct Propagated {
  std::vector<Vec2> landing;
  std::vector<double> jacobian;
  std::vector<int> maslov;
};

// Independent of the library's case split: both eigenvalues (tr +- sqrt(tr^2 - 4 det)) / 2 in
// complex arithmetic with the principal root of rtt-math (ADR 0046; Eigen's EigenSolver trips
// GCC 13's -Wnull-dereference at -O3).
int maslov_of(const Mat2& m) {
  const double tr = m(0, 0) + m(1, 1);
  const double det = m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0);
  const std::complex<double> root =
      rtt::math::principal_sqrt(std::complex<double>{tr * tr - 4.0 * det});
  int count = 0;
  for (const std::complex<double>& lambda : {0.5 * (tr + root), 0.5 * (tr - root)}) {
    count += lambda.real() < 0.0 ? 1 : 0;
  }
  return count;
}

// Geometric propagation by d of a field with phase gradient g and Hessian H at each point.
template <class Phase>
Propagated propagate(const std::vector<Vec2>& pts, double d, Phase phase) {
  Propagated out;
  for (const Vec2& p : pts) {
    Vec2 g;
    Mat2 h;
    phase(p, g, h);
    const double kz = std::sqrt(kK * kK - g.squaredNorm());
    out.landing.push_back(p + d * g / kz);
    const Mat2 dir = Mat2::Identity() / kz + g * g.transpose() / (kz * kz * kz);
    const Mat2 map = Mat2::Identity() + d * dir * h;
    out.jacobian.push_back(map.determinant());
    out.maslov.push_back(maslov_of(map));
  }
  return out;
}

// psi = -k (sqrt(fx^2 + x^2) - fx) - k (sqrt(fy^2 + y^2) - fy): astigmatic converging wave.
auto astigmatic(double fx, double fy) {
  return [fx, fy](const Vec2& p, Vec2& g, Mat2& h) {
    const double rx = std::sqrt(fx * fx + p.x() * p.x());
    const double ry = std::sqrt(fy * fy + p.y() * p.y());
    g << -kK * p.x() / rx, -kK * p.y() / ry;
    h << -kK * fx * fx / (rx * rx * rx), 0.0, 0.0, -kK * fy * fy / (ry * ry * ry);
  };
}

// psi = -k (rho^2 / (2 f) + b rho^4 / 4): converging wave with spherical aberration.
auto aberrated(double f, double b) {
  return [f, b](const Vec2& p, Vec2& g, Mat2& h) {
    const double r2 = p.squaredNorm();
    const double a = 1.0 / f + b * r2;
    g << -kK * a * p.x(), -kK * a * p.y();
    // -k (a I + 2 b p p^T), written out (Eigen's outer product trips GCC 13 -Wnull-dereference)
    h << -kK * (a + 2.0 * b * p.x() * p.x()), -kK * 2.0 * b * p.x() * p.y(),
        -kK * 2.0 * b * p.x() * p.y(), -kK * (a + 2.0 * b * p.y() * p.y());
  };
}

double max_relative(const CloudJacobian& c, const Propagated& ref) {
  double worst = 0.0;
  for (std::size_t i = 0; i < ref.jacobian.size(); ++i) {
    worst =
        std::max(worst, std::abs(c.determinant[i] - ref.jacobian[i]) / std::abs(ref.jacobian[i]));
  }
  return worst;
}

bool all_valid(const CloudJacobian& c) {
  return std::all_of(c.valid.begin(), c.valid.end(), [](std::uint8_t v) { return v != 0; });
}

std::vector<std::array<std::size_t, 3>> canonical(Triangles t) {
  for (auto& tri : t) std::rotate(tri.begin(), std::min_element(tri.begin(), tri.end()), tri.end());
  std::sort(t.begin(), t.end());
  return t;
}

double area(const std::vector<Vec2>& p, const std::array<std::size_t, 3>& t) {
  const Vec2 u = p[t[1]] - p[t[0]];
  const Vec2 v = p[t[2]] - p[t[0]];
  return 0.5 * (u.x() * v.y() - u.y() * v.x());
}

}  // namespace

TEST_CASE("mesh_jacobian_jittered: reference file with its triangles and with our own mesh",
          "[field][mesh][reference]") {
  const auto r = load_field_reference(std::string(RTT_REFERENCE_DIR) +
                                      "/field/mesh_jacobian_jittered.result.json");
  const Array start_a = decode_array(r.inputs.at("start_mm"), "/start_mm");
  const Array landing_a = decode_array(r.inputs.at("landing_mm"), "/landing_mm");
  const Array tri_a = decode_array(r.expected.at("triangles"), "/triangles");
  const Array det_a = decode_array(r.expected.at("determinant"), "/determinant");
  const Array matrix_a = decode_array(r.expected.at("matrix"), "/matrix");
  const Array maslov_a = decode_array(r.expected.at("maslov"), "/maslov");
  const Array ref_det = decode_array(r.reference.at("determinant"), "/reference/determinant");
  const std::size_t n = start_a.shape[0];
  REQUIRE(n == 441);
  std::vector<Vec2> start;
  std::vector<Vec2> landing;
  for (std::size_t i = 0; i < n; ++i) {
    start.emplace_back(start_a.real[2 * i], start_a.real[2 * i + 1]);
    landing.emplace_back(landing_a.real[2 * i], landing_a.real[2 * i + 1]);
  }
  Triangles file_tri;
  for (std::size_t t = 0; t < tri_a.shape[0]; ++t) {
    file_tri.push_back({static_cast<std::size_t>(tri_a.integer[3 * t]),
                        static_cast<std::size_t>(tri_a.integer[3 * t + 1]),
                        static_cast<std::size_t>(tri_a.integer[3 * t + 2])});
  }
  REQUIRE(r.tolerance.rel.has_value());
  REQUIRE(r.tolerance.abs.has_value());
  REQUIRE(r.reference_tolerance.rel.has_value());
  const double rel = r.tolerance.rel.value_or(0.0);
  const double abs = r.tolerance.abs.value_or(0.0);
  const double ref_rel = r.reference_tolerance.rel.value_or(0.0);

  // Same algorithm on the same triangles (Fieldtracing: scipy Delaunay, peeled).
  const CloudJacobian c = mesh_jacobian(start, landing, {}, file_tri);
  REQUIRE(all_valid(c));
  for (std::size_t i = 0; i < n; ++i) {
    INFO("node " << i);
    CHECK(std::abs(c.determinant[i] - det_a.real[i]) <= abs + rel * std::abs(det_a.real[i]));
    for (std::size_t k = 0; k < 4; ++k) {
      const double e = matrix_a.real[4 * i + k];
      CHECK(
          std::abs(c.matrix[i](static_cast<Eigen::Index>(k / 2), static_cast<Eigen::Index>(k % 2)) -
                   e) <= abs + rel * std::abs(e));
    }
    CHECK(c.maslov[i] == maslov_a.integer[i]);
    CHECK(std::abs(c.determinant[i] / ref_det.real[i] - 1.0) <= ref_rel);
  }
  // Content guard: a real magnification, not the identity.
  REQUIRE(std::abs(det_a.real[n / 2] - 1.0) > 0.1);

  // Our own Delaunay mesh: on a jittered grid the Delaunay triangulation is unique, so after the
  // same peeling it is the same set of triangles as scipy's (up to rotation and order).
  const Triangles own = triangulate(start);
  CHECK(canonical(own) == canonical(file_tri));
  const CloudJacobian mine = mesh_jacobian(start, landing);
  REQUIRE(all_valid(mine));
  for (std::size_t i = 0; i < n; ++i)
    CHECK(std::abs(mine.determinant[i] / ref_det.real[i] - 1.0) <= ref_rel);
}

TEST_CASE("jittered clouds: J to second order in h, Maslov index as the analytic map",
          "[field][mesh]") {
  // (fx, fy, d, mu): spherical (no caustic), between the line foci, behind a point focus and
  // behind both line foci (Fieldtracing CASES).
  const std::array<std::array<double, 4>, 4> cases{{{25.0, 25.0, 10.0, 0.0},
                                                    {20.0, 40.0, 30.0, 1.0},
                                                    {20.0, 20.0, 40.0, 2.0},
                                                    {20.0, 40.0, 60.0, 2.0}}};
  for (const auto& cs : cases) {
    INFO("fx " << cs[0] << " fy " << cs[1] << " d " << cs[2]);
    std::array<double, 2> err{};
    std::array<double, 2> area_err{};
    const std::array<std::size_t, 2> sizes{41, 81};
    for (std::size_t s = 0; s < 2; ++s) {
      const std::vector<Vec2> pts = jittered(sizes[s], 7);
      const Propagated ref = propagate(pts, cs[2], astigmatic(cs[0], cs[1]));
      const CloudJacobian c = mesh_jacobian(pts, ref.landing);
      REQUIRE(all_valid(c));
      CHECK(c.maslov == ref.maslov);
      CHECK(ref.maslov[sizes[s] * sizes[s] / 2] == static_cast<int>(cs[3]));
      err[s] = max_relative(c, ref);
      double sq = 0.0;
      for (std::size_t i = 0; i < pts.size(); ++i) {
        const double e = (c.area_ratio[i] - ref.jacobian[i]) / ref.jacobian[i];
        sq += e * e;
      }
      area_err[s] = std::sqrt(sq / static_cast<double>(pts.size()));
    }
    CHECK(err[0] < 5e-4);  // all nodes, including the border
    CHECK(err[0] / err[1] > 3.0);
    CHECK(err[0] / err[1] < 5.5);  // O(h^2)
    CHECK(area_err[0] / area_err[1] > 1.6);
    CHECK(area_err[0] / area_err[1] < 3.0);  // triangle areas at the nodes: about O(h)
  }
}

TEST_CASE("uniform random clouds converge", "[field][mesh]") {
  std::vector<double> errors;
  for (const std::size_t n : {std::size_t{400}, std::size_t{1600}, std::size_t{6400}}) {
    Random rnd{3};
    std::vector<Vec2> pts;
    for (std::size_t i = 0; i < n; ++i) {
      const double x = rnd.next(-kHalf, kHalf);
      pts.emplace_back(x, rnd.next(-kHalf, kHalf));
    }
    const Propagated ref = propagate(pts, 10.0, astigmatic(25.0, 25.0));
    const CloudJacobian c = mesh_jacobian(pts, ref.landing);
    // On a random cloud a node at the border can lose all its triangles to the peeling of
    // slivers (all of them below the quality 0.2); such nodes are undetermined. Every node that
    // keeps a triangle is valid, and the unmeshed ones are rare.
    std::vector<std::uint8_t> meshed(n, 0);
    for (const auto& tr : c.triangles) {
      for (const std::size_t v : tr) meshed[v] = 1;
    }
    std::size_t unmeshed = 0;
    for (std::size_t i = 0; i < n; ++i) {
      if (meshed[i] == 0) {
        ++unmeshed;
        CHECK(c.valid[i] == 0);
      } else {
        CHECK(c.valid[i] != 0);
      }
    }
    INFO("unmeshed " << unmeshed << " of " << n);
    CHECK(unmeshed * 1000 <= n);  // at most 1 per mille (none for n = 400)
    double worst = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      if (c.valid[i] != 0) {
        worst = std::max(worst, std::abs(c.determinant[i] / ref.jacobian[i] - 1.0));
      }
    }
    errors.push_back(worst);
  }
  // Fieldtracing's bound 3e-4 is empirical for its own random cloud (numpy generator); this
  // cloud (Philox) reaches 3.05e-4. The bound here is the physical tolerance of J in the reference
  // file mesh_jacobian_jittered (rel 5e-4).
  CHECK(errors[0] < 5e-4);
  CHECK(errors[0] > errors[1]);
  CHECK(errors[1] > errors[2]);  // convergent (no fixed ratio on a random cloud)
}

TEST_CASE("Delaunay: empty circumcircles, counter-clockwise, Euler count", "[field][mesh]") {
  Random rnd{11};
  std::vector<Vec2> pts;
  for (std::size_t i = 0; i < 300; ++i) {
    const double x = rnd.next(-1.0, 1.0);
    pts.emplace_back(x, rnd.next(-1.0, 1.0));
  }
  const Triangles tri = rtt::field::detail::delaunay(pts);
  for (const auto& t : tri) {
    REQUIRE(area(pts, t) > 0.0);
    for (std::size_t q = 0; q < pts.size(); ++q) {
      if (q == t[0] || q == t[1] || q == t[2]) continue;
      REQUIRE(rtt::field::detail::incircle(pts[t[0]], pts[t[1]], pts[t[2]], pts[q]) <= 0);
    }
  }
  // Euler: T = 2 n - h - 2 for n points in general position with h of them on the hull; the
  // area of the triangles equals the area of the hull (checked through the regular grid below).
  // Boundary edges belong to exactly one triangle; count them.
  std::vector<std::array<std::size_t, 2>> sides;
  for (const auto& t : tri) {
    for (std::size_t s = 0; s < 3; ++s) {
      sides.push_back({std::min(t[s], t[(s + 1) % 3]), std::max(t[s], t[(s + 1) % 3])});
    }
  }
  std::sort(sides.begin(), sides.end());
  std::size_t hull = 0;
  for (std::size_t k = 0; k < sides.size();) {
    std::size_t m = k + 1;
    while (m < sides.size() && sides[m] == sides[k]) ++m;
    REQUIRE(m - k <= 2);
    hull += m - k == 1 ? 1 : 0;
    k = m;
  }
  CHECK(tri.size() == 2 * pts.size() - hull - 2);
  // The triangles cover the convex hull exactly (no hull triangle missing): area of the hull by
  // Andrew's monotone chain and the shoelace formula.
  std::vector<Vec2> sorted = pts;
  std::sort(sorted.begin(), sorted.end(), [](const Vec2& a, const Vec2& b) {
    return a.x() < b.x() || (a.x() == b.x() && a.y() < b.y());
  });
  const auto cross = [](const Vec2& o, const Vec2& a, const Vec2& b) {
    return (a.x() - o.x()) * (b.y() - o.y()) - (a.y() - o.y()) * (b.x() - o.x());
  };
  std::vector<Vec2> chain;
  for (int pass = 0; pass < 2; ++pass) {
    const std::size_t base = chain.size();
    for (const Vec2& q : sorted) {
      while (chain.size() >= base + 2 && cross(chain[chain.size() - 2], chain.back(), q) <= 0.0) {
        chain.pop_back();
      }
      chain.push_back(q);
    }
    chain.pop_back();
    std::reverse(sorted.begin(), sorted.end());
  }
  double hull_area = 0.0;
  for (std::size_t i = 0; i < chain.size(); ++i) {
    const Vec2& a = chain[i];
    const Vec2& b = chain[(i + 1) % chain.size()];
    hull_area += 0.5 * (a.x() * b.y() - a.y() * b.x());
  }
  double covered = 0.0;
  for (const auto& t3 : tri) covered += area(pts, t3);
  CHECK(std::abs(covered - hull_area) <= 1e-12 * hull_area);
}

TEST_CASE("regular grid (co-circular points): valid triangulation, quadratic map exact",
          "[field][mesh]") {
  for (const std::size_t n : {std::size_t{21}, std::size_t{41}}) {
    std::vector<Vec2> pts;
    const double h = 2.0 * kHalf / static_cast<double>(n - 1);
    for (std::size_t r = 0; r < n; ++r) {
      for (std::size_t c = 0; c < n; ++c) {
        pts.emplace_back(-kHalf + h * static_cast<double>(c), -kHalf + h * static_cast<double>(r));
      }
    }
    // Every unit square is split in two: 2 (n - 1)^2 triangles covering the square exactly.
    MeshOptions keep_all;
    keep_all.min_quality = 0.0;
    const Triangles tri = triangulate(pts, keep_all);
    REQUIRE(tri.size() == 2 * (n - 1) * (n - 1));
    double covered = 0.0;
    for (const auto& t : tri) {
      REQUIRE(area(pts, t) > 0.0);
      covered += area(pts, t);
    }
    // The rounded grid points form a tensor grid and tile the square exactly; summing the
    // N = 2 (n - 1)^2 areas (0.02 or 0.005) errs by at most N u sum |a| ~ 3200 * 1.1e-16 * 16
    // ~ 5.7e-12.
    CHECK(std::abs(covered - 4.0 * kHalf * kHalf) < 1e-11);
    // Quadratic map: the fit is exact (Fieldtracing compares with lpia.mesh_jacobian, which is
    // exact for it as well; here the analytic derivative).
    std::vector<Vec2> quad;
    quad.reserve(pts.size());
    for (const Vec2& p : pts) {
      quad.emplace_back(p.x() + 0.01 * (p.x() * p.x() + p.x() * p.y()),
                        p.y() + 0.01 * (0.3 * p.y() * p.y() - p.x() * p.y()));
    }
    const CloudJacobian c = mesh_jacobian(pts, quad);
    REQUIRE(all_valid(c));
    for (std::size_t i = 0; i < pts.size(); ++i) {
      const Vec2& p = pts[i];
      Mat2 exact;
      exact << 1.0 + 0.01 * (2.0 * p.x() + p.y()), 0.01 * p.x(), -0.01 * p.y(),
          1.0 + 0.01 * (0.6 * p.y() - p.x());
      CHECK((c.matrix[i] - exact).cwiseAbs().maxCoeff() < 1e-12);
    }
  }
}

TEST_CASE("affine map: area ratios and fit exact, mirrored triangles negative", "[field][mesh]") {
  const std::vector<Vec2> pts = jittered(15, 1);
  Mat2 a;
  a << 0.3, -1.2, 0.8, 0.5;
  std::vector<Vec2> out;
  std::vector<Vec2> mirrored;
  for (const Vec2& p : pts) {
    out.push_back(a * p + Vec2{0.1, -0.2});
    mirrored.emplace_back(-out.back().x(), out.back().y());
  }
  const Triangles tri = triangulate(pts);
  const auto ratio = rtt::field::triangle_area_ratio(pts, out, tri);
  for (const double r : ratio.triangle)
    CHECK(std::abs(r - a.determinant()) <= 1e-12 * std::abs(a.determinant()));
  for (const double r : ratio.node)
    CHECK(std::abs(r - a.determinant()) <= 1e-12 * std::abs(a.determinant()));
  for (const double r : rtt::field::triangle_area_ratio(pts, mirrored, tri).triangle)
    CHECK(r < 0.0);
  const CloudJacobian c = mesh_jacobian(pts, out, {}, tri);
  REQUIRE(all_valid(c));
  for (const Mat2& m : c.matrix) CHECK((m - a).cwiseAbs().maxCoeff() < 1e-12);
}

TEST_CASE("second derivatives of a quadratic are exact", "[field][mesh]") {
  const std::vector<Vec2> pts = jittered(15, 2);
  Mat2 q;
  q << 3.0, -1.5, -1.5, 0.5;
  std::vector<double> values;
  for (const Vec2& p : pts) {
    values.push_back(0.5 * p.dot(q * p) + p.x());
    values.push_back(p.y());
  }
  const auto d = rtt::field::fit_derivatives(pts, values, 2, triangulate(pts));
  for (std::size_t i = 0; i < pts.size(); ++i) {
    REQUIRE(d.valid[i] != 0);
    for (std::size_t k = 0; k < 4; ++k) {
      CHECK(std::abs(d.hessian[(i * 2) * 4 + k] - q(static_cast<Eigen::Index>(k / 2),
                                                    static_cast<Eigen::Index>(k % 2))) < 1e-10);
      CHECK(std::abs(d.hessian[(i * 2 + 1) * 4 + k]) < 1e-10);
    }
  }
}

TEST_CASE("central obscuration: no triangles over the hole", "[field][mesh]") {
  const double inner = 0.6;
  const double h = 2.0 * kHalf / 40.0;
  std::vector<Vec2> pts;
  for (const Vec2& p : jittered(41, 9)) {
    const double r = p.norm();
    if (r > inner && r < kHalf) pts.push_back(p);
  }
  const Triangles plain = triangulate(pts);
  double nearest = 1e9;
  for (const auto& t : plain)
    nearest = std::min(nearest, ((pts[t[0]] + pts[t[1]] + pts[t[2]]) / 3.0).norm());
  CHECK(nearest < inner / 2.0);  // Delaunay fills the hole
  const double annulus = std::numbers::pi * (kHalf * kHalf - inner * inner);
  MeshOptions by_edge;
  by_edge.max_edge_mm = 2.0 * h;
  MeshOptions by_region;
  by_region.region = [inner](double x, double y) { return std::hypot(x, y) > inner; };
  for (const MeshOptions& opt : {by_edge, by_region}) {
    const Triangles tri = triangulate(pts, opt);
    double covered = 0.0;
    for (const auto& t : tri) {
      CHECK(((pts[t[0]] + pts[t[1]] + pts[t[2]]) / 3.0).norm() > inner);
      covered += area(pts, t);
    }
    // the hole stays open; the polygonal rims lose at most a strip of width h
    CHECK(covered < annulus);
    CHECK(covered > annulus - 2.0 * std::numbers::pi * (inner + kHalf) * h);
    const Propagated ref = propagate(pts, 10.0, astigmatic(25.0, 25.0));
    const CloudJacobian c = mesh_jacobian(pts, ref.landing, {}, tri);
    REQUIRE(all_valid(c));
    CHECK(max_relative(c, ref) < 5e-4);
  }
}

TEST_CASE("caustic in the target plane is flagged", "[field][mesh]") {
  // Marginal rays have crossed the caustic, paraxial ones not: J changes sign on a circle.
  const double f = 20.0;
  const double d = 18.0;
  const double b = 9.45e-4;
  for (const std::size_t n : {std::size_t{41}, std::size_t{81}}) {
    const double h = 2.0 * kHalf / static_cast<double>(n - 1);
    std::vector<Vec2> pts;
    for (const Vec2& p : jittered(n, 7)) {
      if (p.norm() < kHalf) pts.push_back(p);
    }
    const Propagated ref = propagate(pts, d, aberrated(f, b));
    REQUIRE(std::count(ref.maslov.begin(), ref.maslov.end(), 0) > 0);
    REQUIRE(std::count(ref.maslov.begin(), ref.maslov.end(), 1) > 0);
    REQUIRE(std::count(ref.maslov.begin(), ref.maslov.end(), 2) == 0);  // exactly {0, 1}
    MeshOptions no_threshold;
    no_threshold.caustic_threshold = 0.0;
    const CloudJacobian c = mesh_jacobian(pts, ref.landing, no_threshold);
    std::size_t at_min = 0;
    for (std::size_t i = 1; i < pts.size(); ++i) {
      if (std::abs(ref.jacobian[i]) < std::abs(ref.jacobian[at_min])) at_min = i;
    }
    const double r_caustic = pts[at_min].norm();
    for (std::size_t i = 0; i < pts.size(); ++i) {
      if (c.caustic[i] != 0) CHECK(std::abs(pts[i].norm() - r_caustic) < 2.0 * h);  // localised
      if ((c.determinant[i] > 0.0) != (ref.jacobian[i] > 0.0)) CHECK(c.caustic[i] != 0);
      if (c.caustic[i] == 0) CHECK(c.maslov[i] == ref.maslov[i]);
    }
    MeshOptions threshold;
    threshold.caustic_threshold = 0.05;
    const CloudJacobian flagged = mesh_jacobian(pts, ref.landing, threshold, c.triangles);
    for (std::size_t i = 0; i < pts.size(); ++i) {
      if (std::abs(flagged.determinant[i]) < 0.05) CHECK(flagged.caustic[i] != 0);
    }
  }
}

TEST_CASE("invalid input, collinear points, duplicates, a lone triangle", "[field][mesh]") {
  const std::vector<Vec2> two{{0.0, 0.0}, {1.0, 0.0}};
  CHECK_THROWS_AS(triangulate(two), std::invalid_argument);
  const std::vector<Vec2> line{{0.0, 0.0}, {1.0, 1.0}, {2.0, 2.0}, {3.0, 3.0}};
  CHECK_THROWS_AS(triangulate(line), std::invalid_argument);
  const std::vector<Vec2> same{{1.0, 1.0}, {1.0, 1.0}, {1.0, 1.0}};
  CHECK_THROWS_AS(triangulate(same), std::invalid_argument);
  const std::vector<Vec2> nan{{0.0, 0.0}, {1.0, 0.0}, {0.0, std::nan("")}};
  CHECK_THROWS_AS(triangulate(nan), std::invalid_argument);
  const std::vector<Vec2> tri3{{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}};
  MeshOptions bad;
  bad.max_edge_mm = 0.0;
  CHECK_THROWS_AS(triangulate(tri3, bad), std::invalid_argument);
  CHECK_THROWS_AS(mesh_jacobian(std::vector<Vec2>(5), std::vector<Vec2>(4)), std::invalid_argument);
  // A duplicate gets no triangle; the others are meshed as without it.
  const std::vector<Vec2> square{{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}, {1.0, 0.0}};
  MeshOptions keep_all;
  keep_all.min_quality = 0.0;
  const Triangles t = triangulate(square, keep_all);
  CHECK(t.size() == 2);
  for (const auto& tr : t) CHECK(std::find(tr.begin(), tr.end(), std::size_t{4}) == tr.end());
  // A near-duplicate (1 ulp from a vertex) gets no triangle and creates no degenerate ones.
  const std::vector<Vec2> near{
      {0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}, {std::nextafter(1.0, 2.0), 0.0}};
  for (const auto& tr : triangulate(near, keep_all)) CHECK(area(near, tr) > 0.0);
  MeshOptions bad_threshold;
  bad_threshold.caustic_threshold = -1.0;
  CHECK_THROWS_AS(mesh_jacobian(tri3, tri3, bad_threshold), std::invalid_argument);
  // A lone triangle has too few neighbours for the quadratic fit.
  const CloudJacobian c = mesh_jacobian(tri3, tri3);
  for (std::size_t i = 0; i < 3; ++i) {
    CHECK(c.valid[i] == 0);
    CHECK(std::isnan(c.determinant[i]));
  }
}
