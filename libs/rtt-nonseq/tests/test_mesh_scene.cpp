// Triangle mesh bodies in the scene and the tracer (ADR 0061, point 5; #460 PR 2): acceptance
// cases 1, 2, 3, 5 and 6 of point 9 with meshes built in C++ (the files follow with PR 3).

#include <oneapi/tbb/task_arena.h>

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "rtt/coating/bsdf.hpp"
#include "rtt/coating/catalog.hpp"
#include "rtt/compile/compiled_system.hpp"
#include "rtt/material/material.hpp"
#include "rtt/math/isometry.hpp"
#include "rtt/math/philox.hpp"
#include "rtt/model/model.hpp"
#include "rtt/nonseq/mesh.hpp"
#include "rtt/nonseq/scene.hpp"
#include "rtt/nonseq/setup.hpp"
#include "rtt/nonseq/trace.hpp"
#include "rtt/trace/apply_event.hpp"
#include "test_support.hpp"

using rtt::compile::CompiledSystem;
using rtt::math::Vec3;
using rtt::model::CircularAperture;
using rtt::model::Conic;
using rtt::model::Element;
using rtt::model::ElementKind;
using rtt::model::Node;
using rtt::model::Param;
using rtt::model::Pose;
using rtt::model::RectangularAperture;
using rtt::model::Surface;
using rtt::model::SurfaceId;
using rtt::model::System;
using rtt::nonseq::Balance;
using rtt::nonseq::FaceKind;
using rtt::nonseq::IrradianceDetector;
using rtt::nonseq::NonseqResult;
using rtt::nonseq::RaySource;
using rtt::nonseq::Scene;
using rtt::nonseq::SceneHit;
using rtt::nonseq::SceneMesh;
using rtt::nonseq::SceneOptions;
using rtt::nonseq::Splitting;
using rtt::nonseq::TraceOptions;
using rtt::nonseq::TriangleMesh;
using rtt::trace::RayState;

namespace {

constexpr double kPi = std::numbers::pi;

CompiledSystem compiled(const System& s) {
  const rtt::material::MaterialLibrary lib;
  return rtt::compile::compile(s, lib);
}

/// A plane-parallel plate of CONST:1.5 at z = 5 ... 5 + thickness (radius 12.7), with the
/// detector of make_singlet (no aperture) at z = 106.363 behind it; `active` false keeps only
/// the medium of the plate in the compiled system (ADR 0049), for a mesh of the same glass.
System plate_system(double thickness, bool active) {
  System s = rtt::model::test::make_singlet();
  s.root.children.erase(s.root.children.begin());
  Surface a;
  a.id = SurfaceId("P.S1");
  a.aperture = CircularAperture{12.7, 0.0};
  Surface b = a;
  b.id = SurfaceId("P.S2");
  b.pose = Pose::along_z(thickness);
  Element plate{"P", ElementKind::Plate, Pose::along_z(5.0), "CONST:1.5", {a, b}};
  plate.active = active;
  s.root.children[0] = Node{plate};
  return s;
}

/// The box [lo, hi] as 12 triangles, counter-clockwise seen from outside (as in test_mesh.cpp).
TriangleMesh box_mesh(const Vec3& lo, const Vec3& hi) {
  TriangleMesh m;
  for (int k = 0; k < 8; ++k) {
    m.nodes.emplace_back((k & 1) != 0 ? hi.x() : lo.x(), (k & 2) != 0 ? hi.y() : lo.y(),
                         (k & 4) != 0 ? hi.z() : lo.z());
  }
  const std::array<std::array<std::uint32_t, 4>, 6> quads{{{0, 2, 3, 1},    // z = lo, -z
                                                           {4, 5, 7, 6},    // z = hi, +z
                                                           {0, 1, 5, 4},    // y = lo, -y
                                                           {2, 6, 7, 3},    // y = hi, +y
                                                           {0, 4, 6, 2},    // x = lo, -x
                                                           {1, 3, 7, 5}}};  // x = hi, +x
  for (const auto& q : quads) {
    m.triangles.push_back({q[0], q[1], q[2]});
    m.triangles.push_back({q[0], q[2], q[3]});
  }
  return m;
}

/// A mesh body of the medium of element 0 (Fresnel), global frame = mesh frame.
SceneMesh glass(const CompiledSystem& system, TriangleMesh mesh) {
  SceneMesh m;
  m.name = "glass";
  m.mesh = std::move(mesh);
  m.medium = system.elements()[0].media[0];
  return m;
}

RayState ray(const Vec3& pos, const Vec3& dir) {
  RayState r;
  r.pos = pos;
  r.dir = dir.normalized();
  return r;
}

std::uint32_t face_of(const Scene& scene, FaceKind kind) {
  for (std::uint32_t f = 0; f < scene.faces().size(); ++f) {
    if (scene.faces()[f].kind == kind) return f;
  }
  return rtt::nonseq::kNoFace;
}

double sum(const std::vector<double>& v) {
  double s = 0.0;
  for (const double x : v) s += x;
  return s;
}

void check_closed(const NonseqResult& r) {
  for (const Balance& b : r.balance) {
    CHECK(std::abs(b.sinks() - b.source) <= 1e-12 * (1.0 + b.source));
  }
}

/// Refracted direction for unit d and unit normal n facing the incoming ray (d . n < 0), index
/// ratio eta = n1 / n2 (de Greve 2006, Eq. (22), docs/quellen.md).
Vec3 snell(const Vec3& d, const Vec3& n, double eta) {
  const double ci = -d.dot(n);
  const double st2 = eta * eta * (1.0 - ci * ci);
  return eta * d + (eta * ci - std::sqrt(1.0 - st2)) * n;
}

}  // namespace

TEST_CASE("mesh scene: a cube is hit on its six faces at the analytic points",
          "[nonseq][mesh][acceptance]") {
  // ADR 0061, point 9, case 1 with the C++ cube (the Nurbforge file comes with the format): the
  // glass cube [-5, 5]^2 x [10, 20] with exact vertices; rays from outside towards the centre of
  // each face and to off-centre points meet it at the analytic point with the outward normal,
  // from the positive side (the environment), and enter the glass; from inside they leave.
  const CompiledSystem system = compiled(plate_system(4.0, false));
  SceneOptions o;
  o.meshes.push_back(glass(system, box_mesh({-5, -5, 10}, {5, 5, 20})));
  const Scene scene = Scene::build(system, o);
  const std::uint32_t mf = face_of(scene, FaceKind::Mesh);
  REQUIRE(mf != rtt::nonseq::kNoFace);
  CHECK(scene.faces()[mf].system_surface == rtt::nonseq::kNoFace);
  CHECK(scene.faces()[mf].element == rtt::nonseq::kNoFace);
  CHECK(scene.faces()[mf].mesh == 0);
  const std::uint32_t env = system.environment_medium();
  const std::uint32_t glass_medium = system.elements()[0].media[0];
  REQUIRE(env != glass_medium);
  const Vec3 centre(0, 0, 15);
  for (int axis = 0; axis < 3; ++axis) {
    for (const double sign : {-1.0, 1.0}) {
      Vec3 n = Vec3::Zero();
      n[axis] = sign;
      // the face point and an off-centre point (1.5, -2.5 in the two other coordinates)
      Vec3 off = Vec3::Zero();
      off[(axis + 1) % 3] = 1.5;
      off[(axis + 2) % 3] = -2.5;
      for (const Vec3& p : {Vec3(centre + 5.0 * n), Vec3(centre + 5.0 * n + off)}) {
        const SceneHit h = scene.closest_hit(ray(p + 7.0 * n, -n));
        INFO("axis " << axis << " sign " << sign);
        REQUIRE(h.status == rtt::geom::HitStatus::Hit);
        CHECK(h.face == mf);
        CHECK((h.point - p).norm() < 1e-12);
        CHECK((h.normal - n).norm() < 1e-15);
        CHECK(std::abs(h.local.t - 7.0) < 1e-12);
        CHECK(h.from_positive);
        CHECK(h.medium_before == env);
        CHECK(h.medium_beyond == glass_medium);
        // the triangle lies on this face: its normal is n
        CHECK((scene.meshes()[0].normal(h.triangle) - n).norm() < 1e-15);
        // from inside, after the entry (self-hit window on the whole mesh), the opposite face
        const SceneHit out = scene.closest_hit(ray(p, -n), mf);
        REQUIRE(out.status == rtt::geom::HitStatus::Hit);
        CHECK((out.point - (p - 10.0 * n)).norm() < 1e-12);
        CHECK_FALSE(out.from_positive);
        CHECK(out.medium_before == glass_medium);
        CHECK(out.medium_beyond == env);
      }
    }
  }
}

TEST_CASE("mesh scene: edges and corners, media and direction after the event",
          "[nonseq][mesh][acceptance]") {
  // ADR 0061, point 9, case 5. The cube [0, 1]^3 + (0, 0, 10) (exact vertices).
  const CompiledSystem system = compiled(plate_system(4.0, false));
  SceneOptions o;
  o.meshes.push_back(glass(system, box_mesh({0, 0, 10}, {1, 1, 11})));
  const Scene scene = Scene::build(system, o);
  const std::uint32_t mf = face_of(scene, FaceKind::Mesh);
  const std::uint32_t env = system.environment_medium();
  const std::uint32_t glass_medium = system.elements()[0].media[0];
  const double n0 = system.media()[env].index[0].real();
  const double n1 = system.media()[glass_medium].index[0].real();
  // the refraction of the tracer at a hit (apply_event with the media of its sides)
  const auto refract = [&](const RayState& r0, const SceneHit& h) {
    rtt::trace::EventMedia m;
    m.before = n0;
    m.beyond = n1;
    m.after = n1;
    m.wavelength_um = system.wavelengths_um()[0];
    return rtt::trace::apply_event(r0, scene.surfaces()[scene.faces()[h.face].surface], h.local,
                                   h.face, rtt::model::EventKind::Refract, 0, m);
  };
  SECTION("a ray grazing the convex edge x = y = 1 stays outside, no event") {
    // along (1, -1, 0) through (1, 1, 10.5); the origin makes the sheared edge exactly 0
    // (S_x = -1, Woop 2013, §3), as in test_mesh.cpp
    const SceneHit h = scene.closest_hit(ray({0.0, 2.0, 10.5}, {1, -1, 0}));
    CHECK(h.status == rtt::geom::HitStatus::Missed);
  }
  SECTION("a ray meeting the edge from outside enters; the triangle with the smallest index") {
    const SceneHit h = scene.closest_hit(ray({2.0, 2.0, 10.5}, {-1, -1, 0}));
    REQUIRE(h.status == rtt::geom::HitStatus::Hit);
    CHECK(h.face == mf);
    CHECK(h.triangle == 7);  // the edge 3-7 lies in triangles 7 (y = 1) and 10 (x = 1)
    CHECK(h.from_positive);
    CHECK(h.medium_beyond == glass_medium);
    CHECK((h.point - Vec3(1.0, 1.0, 10.5)).norm() < 1e-12);
    // the event is that of triangle 7: its normal +y, refracted by Snell about it
    CHECK((h.normal - Vec3::UnitY()).norm() < 1e-15);
    const Vec3 d = Vec3(-1, -1, 0).normalized();
    const RayState r1 = refract(ray({2.0, 2.0, 10.5}, d), h);
    REQUIRE(r1.status == rtt::trace::RayStatus::Alive);
    CHECK((r1.dir - snell(d, Vec3::UnitY(), n0 / n1)).norm() < 1e-14);
    const SceneHit out = scene.closest_hit(r1, h.face);
    REQUIRE(out.status == rtt::geom::HitStatus::Hit);
    CHECK_FALSE(out.from_positive);
    CHECK(out.medium_before == glass_medium);
  }
  SECTION("through a shared diagonal and a corner of a face: refracted by Snell into the glass") {
    // The top face z = 11 is split along the diagonal 4-7; rays along (1, 0, -2) onto points of
    // it and onto its corner 6 = (0, 1, 11). Both triangles of the face have the normal +z, so
    // the refracted direction is unique (de Greve 2006, Eq. (22)), and the ray then leaves
    // through the glass (from the corner exactly in the plane of the face y = 1, out through an
    // edge of it). At the corner the face x = 0 (triangles 8, 9) is met from outside too
    // and the face y = 1 lies in the plane of the ray (det = 0): the smallest index, the top
    // triangle 3, is the event. The origins p - (1, 0, -2) are exact and S_y = -1/2 is exact
    // (Woop 2013, §3), so the rays pass exactly through the points.
    const Vec3 step(1.0, 0.0, -2.0);
    const Vec3 d = step.normalized();
    for (const Vec3& p : {Vec3(0.5, 0.5, 11.0), Vec3(0.25, 0.25, 11.0), Vec3(0.0, 1.0, 11.0)}) {
      INFO("point " << p.transpose());
      const RayState r0 = ray(p - step, d);
      const SceneHit h = scene.closest_hit(r0);
      REQUIRE(h.status == rtt::geom::HitStatus::Hit);
      CHECK(h.from_positive);
      CHECK(h.medium_before == env);
      CHECK(h.medium_beyond == glass_medium);
      CHECK((h.point - p).norm() < 1e-12);
      const RayState r1 = refract(r0, h);
      REQUIRE(r1.status == rtt::trace::RayStatus::Alive);
      CHECK((r1.dir - snell(d, Vec3::UnitZ(), n0 / n1)).norm() < 1e-14);
      // inside: the next event is the exit, from the glass side
      const SceneHit out = scene.closest_hit(r1, h.face);
      REQUIRE(out.status == rtt::geom::HitStatus::Hit);
      CHECK_FALSE(out.from_positive);
      CHECK(out.medium_before == glass_medium);
      CHECK(out.medium_beyond == env);
      CHECK(out.local.t > 1e-3);  // not the entry again
    }
  }
  SECTION("a ray through a corner from outside enters") {
    const SceneHit h = scene.closest_hit(ray({3.0, 3.0, 13.0}, {-1, -1, -1}));
    REQUIRE(h.status == rtt::geom::HitStatus::Hit);
    CHECK(h.from_positive);
    CHECK(h.triangle == 2);  // the corner 7 is a vertex of triangles 2, 3, 6, 7, 10, 11
    CHECK((h.point - Vec3(1.0, 1.0, 11.0)).norm() < 1e-12);
    // the event is that of triangle 2 (the top face): its normal +z
    CHECK((h.normal - Vec3::UnitZ()).norm() < 1e-15);
    const Vec3 d = Vec3(-1, -1, -1).normalized();
    const RayState r1 = refract(ray({3.0, 3.0, 13.0}, d), h);
    REQUIRE(r1.status == rtt::trace::RayStatus::Alive);
    CHECK((r1.dir - snell(d, Vec3::UnitZ(), n0 / n1)).norm() < 1e-14);
  }
}

TEST_CASE("mesh scene: a plate of triangles gives the balance of the stage 1 plate",
          "[nonseq][mesh][acceptance]") {
  // ADR 0061, point 9, case 2: T = (1 - R)/(1 + R) and 2R/(1 + R) escaped (Whittaker and
  // Gehring, arXiv:1012.3677, Eqs. (1)-(3); R at normal incidence, Byrnes, arXiv:1603.02720v5,
  // Eqs. (1)-(6)), the same as the plate of ADR 0057, case 1. The mesh plate is the box
  // [-9, 9]^2 x [5, 9] of the same glass; the rays at normal incidence do not reach its sides.
  // The ray at (0, 0) and the one at (2, 2) meet the diagonals of the faces exactly.
  const CompiledSystem exact = compiled(plate_system(4.0, true));
  const CompiledSystem host = compiled(plate_system(4.0, false));
  const Scene plate = Scene::build(exact);
  SceneOptions o;
  o.meshes.push_back(glass(host, box_mesh({-9, -9, 5}, {9, 9, 9})));
  const Scene mesh = Scene::build(host, o);
  REQUIRE(face_of(plate, FaceKind::Mesh) == rtt::nonseq::kNoFace);
  REQUIRE(face_of(mesh, FaceKind::Body) == rtt::nonseq::kNoFace);  // the plate is inactive
  TraceOptions t;
  t.splitting = Splitting::Full;
  t.min_relative_power = 0.0;
  const double n0 = host.media()[host.environment_medium()].index[0].real();
  const double n1 = host.media()[host.elements()[0].media[0]].index[0].real();
  const double r = (n1 - n0) * (n1 - n0) / ((n1 + n0) * (n1 + n0));
  for (const Vec3& p : {Vec3(0.0, 0.0, -1.0), Vec3(2.0, 2.0, -1.0), Vec3(-3.0, 1.25, -1.0)}) {
    INFO("start " << p.transpose());
    const std::vector<RaySource> src{{{{p, Vec3::UnitZ(), 1.0, 0}}}};
    const NonseqResult a = rtt::nonseq::trace(exact, plate, src, {}, t);
    const NonseqResult b = rtt::nonseq::trace(host, mesh, src, {}, t);
    const Balance& ba = a.balance[0];
    const Balance& bb = b.balance[0];
    CHECK(std::abs(sum(bb.detected) - (1.0 - r) / (1.0 + r)) < 1e-14);
    CHECK(std::abs(bb.escaped - 2.0 * r / (1.0 + r)) < 1e-14);
    CHECK(std::abs(sum(bb.detected) - sum(ba.detected)) < 1e-14);
    CHECK(std::abs(bb.escaped - ba.escaped) < 1e-14);
    CHECK(b.events > 10);  // guard: the passes were followed
    check_closed(b);
    // the mesh face in the face table: no surface, no element, the mesh name
    const auto& info = b.faces[face_of(mesh, FaceKind::Mesh)];
    CHECK(info.surface == rtt::nonseq::kNoFace);
    CHECK(info.surface_id.empty());
    CHECK(info.element.empty());
    CHECK(info.mesh == 0);
    CHECK(info.mesh_name == "glass");
  }
}

namespace {

constexpr double kLensR = 50.0;      // radius of both caps, mm
constexpr double kLensA = 10.0;      // aperture radius, mm
constexpr double kLensZ = 5.0;       // front vertex, mm
constexpr double kLensT = 6.0;       // centre thickness, mm
constexpr double kDetectorZ = 40.0;  // detector plane, mm

/// Sag of a sphere of radius R at height r, R - sqrt(R^2 - r^2) (positive).
double sphere_sag(double r) {
  return kLensR - std::sqrt(kLensR * kLensR - r * r);
}

/// The biconvex lens: front cap z = 5 + sag(r), back cap z = 11 - sag(r), aperture 10 and the
/// cylindrical mantle between the rims (stage 1 body, ADR 0057, point 2); detector at z = 40
/// with a rectangular aperture for the recorded hits.
System lens_system(bool active) {
  System s = rtt::model::test::make_singlet();
  s.root.children.erase(s.root.children.begin());
  Surface a;
  a.id = SurfaceId("L.S1");
  a.shape.base = Conic{Param(kLensR), Param(0.0)};
  a.aperture = CircularAperture{kLensA, 0.0};
  Surface b = a;
  b.id = SurfaceId("L.S2");
  b.shape.base = Conic{Param(-kLensR), Param(0.0)};
  b.pose = Pose::along_z(kLensT);
  Element lens{"L", ElementKind::Lens, Pose::along_z(kLensZ), "CONST:1.5", {a, b}};
  lens.active = active;
  s.root.children[0] = Node{lens};
  Surface det;
  det.id = SurfaceId("D");
  det.aperture = RectangularAperture{30.0, 30.0};
  rtt::model::test::element(s, 1).pose = Pose::along_z(kDetectorZ);
  rtt::model::test::element(s, 1).surfaces = {det};
  return s;
}

/// The same lens tessellated: rings at radius i a / n_r (i = 0 ... n_r, the centre one vertex)
/// with 4 n_r vertices each on both caps, the rims shared with the mantle (watertight); every
/// triangle turned outward (the lens is convex and contains (0, 0, 8)).
TriangleMesh lens_mesh(int n_r) {
  TriangleMesh m;
  const int n_phi = 4 * n_r;
  const auto ring_point = [&](int i, int j, bool front) {
    const double r = kLensA * i / n_r;
    const double ph = 2.0 * kPi * j / n_phi;
    const double z = front ? kLensZ + sphere_sag(r) : kLensZ + kLensT - sphere_sag(r);
    return Vec3(r * std::cos(ph), r * std::sin(ph), z);
  };
  // vertex index of (ring i, j) on a cap; ring 0 is the centre
  std::array<std::uint32_t, 2> base{};
  for (int cap = 0; cap < 2; ++cap) {
    base[cap] = static_cast<std::uint32_t>(m.nodes.size());
    m.nodes.push_back(ring_point(0, 0, cap == 0));
    for (int i = 1; i <= n_r; ++i) {
      for (int j = 0; j < n_phi; ++j) m.nodes.push_back(ring_point(i, j, cap == 0));
    }
  }
  const auto id = [&](int cap, int i, int j) {
    if (i == 0) return base[cap];
    return base[cap] + static_cast<std::uint32_t>(1 + (i - 1) * n_phi + (j % n_phi));
  };
  for (int cap = 0; cap < 2; ++cap) {
    for (int j = 0; j < n_phi; ++j)
      m.triangles.push_back({id(cap, 0, 0), id(cap, 1, j), id(cap, 1, j + 1)});
    for (int i = 1; i < n_r; ++i) {
      for (int j = 0; j < n_phi; ++j) {
        m.triangles.push_back({id(cap, i, j), id(cap, i + 1, j), id(cap, i + 1, j + 1)});
        m.triangles.push_back({id(cap, i, j), id(cap, i + 1, j + 1), id(cap, i, j + 1)});
      }
    }
  }
  for (int j = 0; j < n_phi; ++j) {  // mantle between the rims
    m.triangles.push_back({id(0, n_r, j), id(1, n_r, j), id(1, n_r, j + 1)});
    m.triangles.push_back({id(0, n_r, j), id(1, n_r, j + 1), id(0, n_r, j + 1)});
  }
  const Vec3 inside(0.0, 0.0, kLensZ + 0.5 * kLensT);
  for (auto& t : m.triangles) {
    const Vec3& a = m.nodes[t[0]];
    const Vec3 n = (m.nodes[t[1]] - a).cross(m.nodes[t[2]] - a);
    if (n.dot(a - inside) < 0.0) std::swap(t[1], t[2]);
  }
  return m;
}

/// Largest sagitta deviation delta of the cap triangles (all but the 2 * 4 n_r mantle triangles
/// at the end): a planar triangle with its vertices on a sphere of radius R lies at most
/// R - sqrt(R^2 - rho^2) inside it, rho its circumradius (the plane cuts the sphere in the
/// circumcircle; the deepest point is the foot of the centre).
double max_sagitta(const TriangleMesh& m, int n_r) {
  double delta = 0.0;
  const std::size_t caps = m.triangles.size() - static_cast<std::size_t>(8 * n_r);
  for (std::size_t k = 0; k < caps; ++k) {
    const auto& t = m.triangles[k];
    const Vec3& a = m.nodes[t[0]];
    const Vec3& b = m.nodes[t[1]];
    const Vec3& c = m.nodes[t[2]];
    const double la = (b - c).norm();
    const double lb = (a - c).norm();
    const double lc = (a - b).norm();
    const double area2 = (b - a).cross(c - a).norm();  // twice the area
    const double rho = la * lb * lc / (2.0 * area2);   // circumradius abc / (4 A)
    REQUIRE(rho < kLensR);
    delta = std::max(delta, kLensR - std::sqrt(kLensR * kLensR - rho * rho));
  }
  return delta;
}

/// Direction of the strongest recorded hit of every start ray (the transmitted branch).
std::vector<Vec3> exit_directions(const NonseqResult& r, std::size_t rays) {
  std::vector<Vec3> dir(rays, Vec3::Zero());
  std::vector<double> best(rays, 0.0);
  for (const auto& h : r.hits) {
    if (h.power > best[h.index]) {
      best[h.index] = h.power;
      dir[h.index] = h.direction;
    }
  }
  for (const double p : best) CHECK(p > 0.85);  // guard: every ray went through the lens
  return dir;
}

}  // namespace

TEST_CASE("mesh scene: a tessellated lens converges to the exact element body",
          "[nonseq][mesh][acceptance]") {
  // ADR 0061, point 9, case 3. Rays parallel to the axis inside r < 8 (within the aperture 10)
  // through the biconvex lens of stage 1 and through tessellations with n_r = 8, 16, 32 rings.
  // A facet with sagitta delta has the half width sqrt(2 R delta) and a normal error up to
  // sqrt(2 delta / R). Refraction turns a normal error Delta into a direction error (1 - n0/n1)
  // Delta on entry and (n1/n0 - 1) Delta on exit (de Greve 2006, Eq. (22), at near normal
  // incidence), and the entry error inside grows by n1/n0 on exit; together at most about
  // (n1/n0 - 1)(Delta_1 + Delta_2). The test allows twice that.
  const CompiledSystem exact = compiled(lens_system(true));
  const CompiledSystem host = compiled(lens_system(false));
  const Scene lens = Scene::build(exact);
  RaySource src;
  const rtt::math::PhiloxKey key{460, 2};
  for (std::uint32_t k = 0; k < 64; ++k) {
    const auto w = rtt::math::philox4x32_10({k, 0, 0, 0}, key);
    const double r = 8.0 * std::sqrt(rtt::math::uniform53(w[0], w[1]));
    const double ph = 2.0 * kPi * rtt::math::uniform53(w[2], w[3]);
    src.rays.push_back({Vec3(r * std::cos(ph), r * std::sin(ph), 0.0), Vec3::UnitZ(), 1.0, 0});
  }
  const std::vector<RaySource> sources{src};
  TraceOptions t;
  t.splitting = Splitting::Full;
  t.min_relative_power = 0.01;  // keeps the transmitted branch, cuts the double reflections
  t.record_hits = true;
  const std::vector<rtt::nonseq::Detector> det_exact{
      IrradianceDetector{face_of(lens, FaceKind::Detector), 1, 1}};
  const NonseqResult want_r = rtt::nonseq::trace(exact, lens, sources, det_exact, t);
  const std::vector<Vec3> want = exit_directions(want_r, src.rays.size());
  // guard: the lens bends the off-axis rays
  double bend = 0.0;
  for (const Vec3& d : want) bend = std::max(bend, std::hypot(d.x(), d.y()));
  CHECK(bend > 0.05);
  const double n0 = host.media()[host.environment_medium()].index[0].real();
  const double n1 = host.media()[host.elements()[0].media[0]].index[0].real();
  double previous = 1.0;
  for (const int n_r : {8, 16, 32}) {
    SceneOptions o;
    o.meshes.push_back(glass(host, lens_mesh(n_r)));
    const Scene mesh = Scene::build(host, o);
    const double delta = max_sagitta(o.meshes[0].mesh, n_r);
    const double bound = 2.0 * (n1 / n0 - 1.0) * 2.0 * std::sqrt(2.0 * delta / kLensR);
    const std::vector<rtt::nonseq::Detector> det_mesh{
        IrradianceDetector{face_of(mesh, FaceKind::Detector), 1, 1}};
    const NonseqResult got_r = rtt::nonseq::trace(host, mesh, sources, det_mesh, t);
    const std::vector<Vec3> got = exit_directions(got_r, src.rays.size());
    double worst = 0.0;
    for (std::size_t k = 0; k < got.size(); ++k) worst = std::max(worst, (got[k] - want[k]).norm());
    INFO("n_r " << n_r << " delta " << delta << " worst " << worst << " bound " << bound);
    CHECK(worst < bound);
    CHECK(worst < previous);  // finer facets, smaller deviation
    previous = worst;
  }
}

TEST_CASE("mesh scene: bitwise the same result with 1, 2 and 8 threads",
          "[nonseq][mesh][acceptance]") {
  // ADR 0061, point 9, case 6: Monte Carlo through the tessellated lens, random start rays.
  const CompiledSystem host = compiled(lens_system(false));
  SceneOptions o;
  o.meshes.push_back(glass(host, lens_mesh(16)));
  const Scene scene = Scene::build(host, o);
  RaySource src;
  for (std::uint32_t k = 0; k < 3000; ++k) {
    const auto w = rtt::math::philox4x32_10({k, 0, 0, 0}, {460, 3});
    const double x = 24.0 * (rtt::math::uniform53(w[0], w[1]) - 0.5);
    const double y = 24.0 * (rtt::math::uniform53(w[2], w[3]) - 0.5);
    src.rays.push_back({Vec3(x, y, 0.0), Vec3(0.02 * x, -0.01 * y, 1.0), 1.0 / 3000.0, 0});
  }
  const std::vector<RaySource> sources{src};
  TraceOptions t;
  t.seed = 460;
  const auto run = [&](int threads) {
    oneapi::tbb::task_arena arena(threads);
    return arena.execute([&] { return rtt::nonseq::trace(host, scene, sources, {}, t); });
  };
  const NonseqResult a = run(1);
  const NonseqResult b = run(2);
  const NonseqResult c = run(8);
  const std::uint32_t mf = face_of(scene, FaceKind::Mesh);
  CHECK(a.events > 3000);                   // guard: rays met the lens
  CHECK(sum(a.balance[0].detected) > 0.1);  // and reached the detector
  CHECK(a.balance[0].escaped > 0.01);       // and others missed it or were reflected
  for (const NonseqResult* other : {&b, &c}) {
    CHECK(other->events == a.events);
    CHECK(other->balance[0].detected == a.balance[0].detected);
    CHECK(other->balance[0].absorbed == a.balance[0].absorbed);
    CHECK(other->balance[0].escaped == a.balance[0].escaped);
    CHECK(other->balance[0].volume == a.balance[0].volume);
    CHECK(other->balance[0].cut == a.balance[0].cut);
  }
  CHECK(std::abs(a.balance[0].absorbed[mf]) < 1e-12);  // Fresnel: no loss beyond rounding
  check_closed(a);
}

TEST_CASE("mesh scene: a mesh in a rotated and shifted frame", "[nonseq][mesh]") {
  // The cube [-1, 1]^3 in a frame at (3, -2, 20), turned by (30, 20, 10) deg (intrinsic X -> Y
  // -> Z, rtt::math::Isometry3::from_pose): rays towards each face of it meet it at the
  // transformed face point with the turned normal (frame change of the ray, of the hit point
  // and of the normal, and the scene box of the mesh). An absorbing copy absorbs a traced ray.
  const CompiledSystem system = compiled(plate_system(4.0, false));
  const rtt::math::Isometry3 frame =
      rtt::math::Isometry3::from_pose(Vec3(3.0, -2.0, 20.0), Vec3(30.0, 20.0, 10.0), Vec3::Zero());
  SceneMesh m = glass(system, box_mesh({-1, -1, -1}, {1, 1, 1}));
  m.to_global = frame;
  SceneOptions o;
  o.meshes.push_back(m);
  const Scene scene = Scene::build(system, o);
  for (int axis = 0; axis < 3; ++axis) {
    for (const double sign : {-1.0, 1.0}) {
      Vec3 n_local = Vec3::Zero();
      n_local[axis] = sign;
      Vec3 off = Vec3::Zero();
      off[(axis + 1) % 3] = 0.3;
      off[(axis + 2) % 3] = -0.6;
      const Vec3 p = frame.apply_point(n_local + off);
      const Vec3 n = frame.apply_vector(n_local);
      const SceneHit h = scene.closest_hit(ray(p + 3.0 * n, -n));
      INFO("axis " << axis << " sign " << sign);
      REQUIRE(h.status == rtt::geom::HitStatus::Hit);
      CHECK((h.point - p).norm() < 1e-12);
      CHECK((h.normal - n).norm() < 1e-14);
      CHECK(std::abs(h.local.t - 3.0) < 1e-12);
      CHECK(h.from_positive);
    }
  }
  m.interaction = rtt::model::Absorber{};
  SceneOptions absorbing;
  absorbing.meshes.push_back(m);
  const Scene black = Scene::build(system, absorbing);
  const std::uint32_t mf = face_of(black, FaceKind::Mesh);
  const Vec3 centre = frame.apply_point(Vec3::Zero());
  const std::vector<RaySource> src{{{{centre - Vec3(0.0, 0.0, 10.0), Vec3::UnitZ(), 1.0, 0}}}};
  const NonseqResult r = rtt::nonseq::trace(system, black, src, {}, TraceOptions{});
  CHECK(std::abs(r.balance[0].absorbed[mf] - 1.0) < 1e-15);
  CHECK(sum(r.balance[0].detected) == 0.0);
  check_closed(r);
}

TEST_CASE("mesh scene: ideal mirror and coated meshes", "[nonseq][mesh]") {
  SECTION("ideal_mirror reflects as d' = d - 2 (d . N) N") {
    // de Greve 2006, Eq. (13) (docs/quellen.md): the ray at 45 deg onto the top face of the
    // cube [0, 1]^3 + (0, 0, 10) leaves upwards and reaches the detector plane at z = 106.363
    // without loss.
    const CompiledSystem system = compiled(plate_system(4.0, false));
    SceneMesh m = glass(system, box_mesh({0, 0, 10}, {1, 1, 11}));
    m.interaction = rtt::model::IdealMirror{};
    SceneOptions o;
    o.meshes.push_back(m);
    const Scene scene = Scene::build(system, o);
    const Vec3 d = Vec3(1, 0, -1).normalized();
    const Vec3 start(0.0, 0.5, 11.5);  // onto (0.5, 0.5, 11)
    const SceneHit h = scene.closest_hit(ray(start, d));
    REQUIRE(h.status == rtt::geom::HitStatus::Hit);
    const RayState r1 =
        rtt::trace::apply_event(ray(start, d), scene.surfaces()[scene.faces()[h.face].surface],
                                h.local, h.face, rtt::model::EventKind::Reflect, 1.0, 1.0);
    REQUIRE(r1.status == rtt::trace::RayStatus::Alive);
    const Vec3 nz = Vec3::UnitZ();
    CHECK((r1.dir - (d - 2.0 * d.dot(nz) * nz)).norm() < 1e-15);
    const std::vector<RaySource> src{{{{start, d, 1.0, 0}}}};
    const NonseqResult r = rtt::nonseq::trace(system, scene, src, {}, TraceOptions{});
    CHECK(std::abs(sum(r.balance[0].detected) - 1.0) < 1e-15);
    CHECK(r.events == 1);
    check_closed(r);
  }
  SECTION("a coated mesh plate gives the balance of the coated stage 1 plate") {
    // DEMO:AR_MGF2 on both faces of the plate, in the mesh with the medium of the plate as its
    // substrate (ADR 0061, point 4): the light leaving the glass sees the layers reversed, as
    // at the exit face of the element plate. Same balance at normal incidence (ADR 0061, point
    // 9, case 2, with the coating), and less reflected than without it (guard).
    rtt::coating::CoatingLibrary coatings;
    coatings.add_catalog(std::string(RTT_REFERENCE_DIR) + "/../catalogs/coatings/demo.json");
    const rtt::material::MaterialLibrary lib;
    const auto coated = [&](bool active) {
      System s = plate_system(4.0, active);
      for (auto& surf : rtt::model::test::element(s, 0).surfaces) {
        surf.interaction = rtt::model::CoatingRef{"DEMO:AR_MGF2"};
      }
      return rtt::compile::compile(s, lib, coatings);
    };
    const CompiledSystem exact = coated(true);
    const CompiledSystem host = coated(false);
    std::optional<std::uint32_t> index;
    for (std::uint32_t c = 0; c < host.coatings().size(); ++c) {
      if (host.coatings()[c].reference == "DEMO:AR_MGF2") index = c;
    }
    REQUIRE(index.has_value());
    const std::uint32_t coating = *index;  // NOLINT(bugprone-unchecked-optional-access): REQUIRE
    SceneMesh m = glass(host, box_mesh({-9, -9, 5}, {9, 9, 9}));
    m.interaction = rtt::model::CoatingRef{"DEMO:AR_MGF2"};
    m.coating = rtt::compile::SurfaceCoating{coating, m.medium};
    SceneOptions o;
    o.meshes.push_back(m);
    const Scene mesh = Scene::build(host, o);
    const Scene plate = Scene::build(exact);
    TraceOptions t;
    t.splitting = Splitting::Full;
    t.min_relative_power = 0.0;
    const std::vector<RaySource> src{{{{Vec3(0.5, -1.0, -1.0), Vec3::UnitZ(), 1.0, 0}}}};
    const NonseqResult a = rtt::nonseq::trace(exact, plate, src, {}, t);
    const NonseqResult b = rtt::nonseq::trace(host, mesh, src, {}, t);
    CHECK(std::abs(sum(b.balance[0].detected) - sum(a.balance[0].detected)) < 1e-14);
    CHECK(std::abs(b.balance[0].escaped - a.balance[0].escaped) < 1e-14);
    const double n0 = host.media()[host.environment_medium()].index[0].real();
    const double n1 = host.media()[m.medium].index[0].real();
    const double r = (n1 - n0) * (n1 - n0) / ((n1 + n0) * (n1 + n0));
    CHECK(b.balance[0].escaped < 0.5 * 2.0 * r / (1.0 + r));  // guard: the coating acts
    CHECK(b.events > 10);
    check_closed(b);
  }
}

TEST_CASE("mesh scene: invalid mesh bodies are rejected", "[nonseq][mesh]") {
  const CompiledSystem system = compiled(plate_system(4.0, false));
  const auto build = [&](const SceneMesh& m) {
    SceneOptions o;
    o.meshes.push_back(m);
    return Scene::build(system, o);
  };
  const SceneMesh good = glass(system, box_mesh({0, 0, 10}, {1, 1, 11}));
  CHECK_NOTHROW(build(good));
  SceneMesh m = good;
  m.medium = static_cast<std::uint32_t>(system.media().size());
  CHECK_THROWS_AS(build(m), std::invalid_argument);
  m = good;
  m.interaction = rtt::model::IdealAntiReflection{};
  CHECK_THROWS_AS(build(m), std::invalid_argument);
  m = good;
  m.interaction = rtt::model::CoatingRef{"DEMO:AR_MGF2"};  // without its compiled coating
  CHECK_THROWS_AS(build(m), std::invalid_argument);
  m = good;
  m.coating = rtt::compile::SurfaceCoating{0, m.medium};  // a coating with Fresnel
  CHECK_THROWS_AS(build(m), std::invalid_argument);
  m.interaction = rtt::model::CoatingRef{"DEMO:AR_MGF2"};  // coating index out of range (none)
  CHECK_THROWS_AS(build(m), std::invalid_argument);
  m = good;
  m.mesh.triangles.push_back({0, 1, 99});
  CHECK_THROWS_AS(build(m), std::invalid_argument);
  m = good;
  m.to_global =
      rtt::math::Isometry3::from_pose(Vec3(std::nan(""), 0.0, 0.0), Vec3::Zero(), Vec3::Zero());
  CHECK_THROWS_AS(build(m), std::invalid_argument);
}

namespace {

/// The box [lo, hi] as a model mesh of the section (flat lists, counter-clockwise from outside,
/// or reversed for `inward`), appended to `m`.
void add_model_box(rtt::model::NonseqMesh& m, const Vec3& lo, const Vec3& hi, bool inward) {
  const TriangleMesh t = box_mesh(lo, hi);
  const auto base = static_cast<std::uint32_t>(m.nodes.size() / 3);
  for (const Vec3& v : t.nodes) m.nodes.insert(m.nodes.end(), {v.x(), v.y(), v.z()});
  for (const auto& tri : t.triangles) {
    m.triangles.insert(m.triangles.end(), {base + tri[0], base + (inward ? tri[2] : tri[1]),
                                           base + (inward ? tri[1] : tri[2])});
  }
}

}  // namespace

TEST_CASE("mesh scene from the model: scattering at a mesh, its table and a cavity",
          "[nonseq][mesh]") {
  // The path model -> compile -> scene_options -> Scene (ADR 0061, points 4 and 5).
  SECTION("Lambert at an ideal mirror mesh scatters rho of the power") {
    // ADR 0060, point 3: the reflected branch w = 1 splits into w (1 - rho) specular and w rho
    // scattered (NBS 160, Eq. (C4): TIS = rho for Lambert). The cube is convex, so no ray meets
    // it again: Balance::scattered of the mesh face is rho.
    System s = plate_system(4.0, false);
    rtt::model::NonseqMesh m;
    m.name = "mirror";
    m.interaction = rtt::model::IdealMirror{};
    m.scatter = rtt::model::SurfaceScatter{};
    m.scatter->reflect = rtt::model::LambertScatter{0.25};
    add_model_box(m, {-1, -1, 10}, {1, 1, 12}, false);
    s.nonsequential = rtt::model::Nonsequential{};
    s.nonsequential->meshes = {m};
    REQUIRE(rtt::model::validate(s).empty());
    const CompiledSystem system = compiled(s);
    const Scene scene = Scene::build(system, rtt::nonseq::scene_options(system, *s.nonsequential));
    const std::uint32_t mf = face_of(scene, FaceKind::Mesh);
    REQUIRE(mf != rtt::nonseq::kNoFace);
    const auto& surface = scene.surfaces()[scene.faces()[mf].surface];
    CHECK(surface.scatter == m.scatter);
    TraceOptions t;
    t.splitting = Splitting::Full;
    const std::vector<RaySource> src{{{{Vec3(0.2, 0.3, 20.0), -Vec3::UnitZ(), 1.0, 0}}}};
    const NonseqResult r = rtt::nonseq::trace(system, scene, src, {}, t);
    CHECK(std::abs(r.balance[0].scattered[mf] - 0.25) < 1e-15);
    check_closed(r);
  }
  SECTION("a table model reaches the mesh face") {
    rtt::coating::BsdfTable table;
    table.name = "FLAT";
    table.theta_i_deg = {0.0, 85.0};
    table.wavelengths_um = {0.5876};
    table.cells = 2;
    table.bsdf.assign(8, 0.01);
    rtt::coating::BsdfLibrary bsdfs;
    bsdfs.add(rtt::coating::BsdfCatalog{"T", {table}});
    System s = plate_system(4.0, false);
    rtt::model::NonseqMesh m;
    m.name = "glass";
    m.material = "CONST:1.5";
    m.scatter = rtt::model::SurfaceScatter{};
    m.scatter->reflect = rtt::model::TableScatter{"T:FLAT"};
    add_model_box(m, {-1, -1, 10}, {1, 1, 12}, false);
    s.nonsequential = rtt::model::Nonsequential{};
    s.nonsequential->meshes = {m};
    const rtt::material::MaterialLibrary lib;
    const rtt::coating::CoatingLibrary coatings;
    const CompiledSystem system = rtt::compile::compile(s, lib, coatings, bsdfs);
    const Scene scene = Scene::build(system, rtt::nonseq::scene_options(system, *s.nonsequential));
    const std::uint32_t mf = face_of(scene, FaceKind::Mesh);
    REQUIRE(mf != rtt::nonseq::kNoFace);
    const auto& surface = scene.surfaces()[scene.faces()[mf].surface];
    REQUIRE(system.meshes().size() == 1);
    CHECK(surface.reflect_table != nullptr);
    CHECK(surface.reflect_table == system.meshes()[0].reflect_table);
  }
  SECTION("a cavity: the ray in the glass meets its inward face from the glass side") {
    // glass box [-5, 5]^2 x [10, 20] with the cavity [-2, 2]^2 x [13, 17] (inward normals): along
    // +z the ray enters the glass at z = 10, then meets the cavity at z = 13 coming from the
    // glass (the positive side of a mesh triangle is the environment, ADR 0061, point 5)
    System s = plate_system(4.0, false);
    rtt::model::NonseqMesh m;
    m.name = "hollow";
    m.material = "CONST:1.5";
    add_model_box(m, {-5, -5, 10}, {5, 5, 20}, false);
    add_model_box(m, {-2, -2, 13}, {2, 2, 17}, true);
    s.nonsequential = rtt::model::Nonsequential{};
    s.nonsequential->meshes = {m};
    REQUIRE(rtt::model::validate(s).empty());
    const CompiledSystem system = compiled(s);
    const Scene scene = Scene::build(system, rtt::nonseq::scene_options(system, *s.nonsequential));
    const std::uint32_t mf = face_of(scene, FaceKind::Mesh);
    const std::uint32_t glass_medium = system.meshes()[0].medium;
    const std::uint32_t env = system.environment_medium();
    const SceneHit in = scene.closest_hit(ray({0.5, 0.25, 0.0}, Vec3::UnitZ()));
    REQUIRE(in.status == rtt::geom::HitStatus::Hit);
    CHECK(std::abs(in.point.z() - 10.0) < 1e-12);
    CHECK(in.medium_beyond == glass_medium);
    RayState inside = ray(in.point, Vec3::UnitZ());
    const SceneHit cavity = scene.closest_hit(inside, mf);
    REQUIRE(cavity.status == rtt::geom::HitStatus::Hit);
    CHECK(std::abs(cavity.point.z() - 13.0) < 1e-12);
    CHECK_FALSE(cavity.from_positive);
    CHECK(cavity.medium_before == glass_medium);
    CHECK(cavity.medium_beyond == env);
    CHECK((cavity.normal - Vec3::UnitZ()).norm() < 1e-15);  // into the void
    inside.pos = cavity.point;
    const SceneHit back = scene.closest_hit(inside, mf);  // through the void to z = 17
    REQUIRE(back.status == rtt::geom::HitStatus::Hit);
    CHECK(std::abs(back.point.z() - 17.0) < 1e-12);
    CHECK(back.from_positive);
    CHECK(back.medium_beyond == glass_medium);
  }
}
