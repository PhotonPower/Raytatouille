// Acceptance of M9 stage 1 over the reference systems tests/reference/m9/ (ADR 0057, point 11;
// Nachtrag PR 5, h): every case reads its file, runs the section "nonsequential" as the file
// gives it and checks the expected value of its source with the tolerance derived here. The same
// cases with explicit C++ sources are in test_trace.cpp and test_detector.cpp; this test checks
// that the files and the path through the model (setup.hpp) give them too.

#include <oneapi/tbb/task_arena.h>

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "rtt/compile/compiled_system.hpp"
#include "rtt/io/json_io.hpp"
#include "rtt/io/result_json.hpp"
#include "rtt/material/material.hpp"
#include "rtt/math/types.hpp"
#include "rtt/math/units.hpp"
#include "rtt/model/model.hpp"
#include "rtt/nonseq/scene.hpp"
#include "rtt/nonseq/setup.hpp"
#include "rtt/nonseq/source.hpp"
#include "rtt/nonseq/trace.hpp"
#include "rtt/trace/ray_batch.hpp"
#include "rtt/trace/sequential.hpp"

using rtt::compile::CompiledSystem;
using rtt::math::Vec3;
using rtt::model::Nonsequential;
using rtt::model::System;
using namespace rtt::nonseq;

namespace {

constexpr double kPi = std::numbers::pi;

System load(const std::string& name) {
  return rtt::io::load_system(std::string(RTT_REFERENCE_DIR) + "/m9/" + name + ".rtt.json");
}

CompiledSystem compiled(const System& s) {
  const rtt::material::MaterialLibrary lib;
  return rtt::compile::compile(s, lib);
}

/// The section of a reference system; every file of m9/ has one.
const Nonsequential& section(const System& s) {
  if (!s.nonsequential) throw std::runtime_error("m9 file without the section nonsequential");
  return *s.nonsequential;
}

double sum(const std::vector<double>& v) {
  double s = 0.0;
  for (const double x : v) s += x;
  return s;
}

/// Real index of the medium with this reference ("AIR", "CONST:1.5") at wavelength 0.
double index_of(const CompiledSystem& system, const std::string& reference) {
  for (const auto& m : system.media()) {
    if (m.reference == reference) return m.index[0].real();
  }
  throw std::runtime_error("no medium " + reference);
}

/// Index of the scene face of the given kind, as in NonseqResult::faces.
std::size_t face_of(const NonseqResult& r, FaceKind kind) {
  for (std::size_t f = 0; f < r.faces.size(); ++f) {
    if (r.faces[f].kind == kind) return f;
  }
  throw std::runtime_error("no face of this kind");
}

/// The balance closes (point 8): the sinks sum to the source power up to rounding.
void check_closed(const NonseqResult& r) {
  REQUIRE_FALSE(r.balance.empty());
  for (const Balance& b : r.balance) {
    CHECK(std::abs(b.sinks() - b.source) <= 1e-12 * (1.0 + b.source));
  }
}

}  // namespace

TEST_CASE("M9 case 1, m9/plate_full: T = (1 - R)/(1 + R) with full splitting",
          "[nonseq][acceptance][m9]") {
  // Whittaker and Gehring, arXiv:1012.3677, Eqs. (1)-(3): the incoherent sum of all passes of a
  // non-absorbing plate is T = (1 - R)/(1 + R), the reflected part 2 R/(1 + R); R = ((n - n0)/
  // (n + n0))^2 at normal incidence (Byrnes, arXiv:1603.02720v5, Eqs. (1)-(6), (23)), n0 of the
  // air around the plate. The file has min_relative_power 0 and max_depth 64: the series is cut
  // after R^62 < 1e-80, so the limit is the rounding of the sums (Nachtrag Review PR 1, f).
  const System sys = load("plate_full");
  const Nonsequential& n = section(sys);
  REQUIRE(n.splitting == rtt::model::NonseqSplitting::Full);
  REQUIRE(n.min_relative_power == 0.0);
  const CompiledSystem system = compiled(sys);
  const double n0 = index_of(system, "AIR");
  const double n1 = index_of(system, "CONST:1.5");
  REQUIRE(n0 > 1.0);  // guard: air, not vacuum
  const double r = (n1 - n0) * (n1 - n0) / ((n1 + n0) * (n1 + n0));
  const NonseqResult res = rtt::nonseq::trace(system, n);
  const Balance& b = res.balance[0];
  CHECK(std::abs(sum(b.detected) - (1.0 - r) / (1.0 + r)) < 1e-14);
  CHECK(std::abs(b.escaped - 2.0 * r / (1.0 + r)) < 1e-14);
  CHECK(b.cut < 1e-60);
  CHECK(res.rays == 16);              // grid 4 x 4 of the collimated rectangle (rays 16)
  CHECK(res.events > 10 * res.rays);  // guard: the passes were followed
  check_closed(res);
}

TEST_CASE("M9 case 2, m9/plate_monte_carlo: Monte Carlo within 4 sigma of T",
          "[nonseq][acceptance][m9]") {
  // Every Fresnel event of the plate loses nothing and Monte Carlo keeps the weight W = 1, so a
  // start ray ends with its full power at the detector or escaped: the detected power is a
  // binomial count, sigma = sqrt(T (1 - T) / N) (point 11, case 2). The collimated disc meets
  // the plate at normal incidence only, so T is that of case 1.
  const System sys = load("plate_monte_carlo");
  const Nonsequential& n = section(sys);
  REQUIRE(n.splitting == rtt::model::NonseqSplitting::MonteCarlo);
  const CompiledSystem system = compiled(sys);
  const double n0 = index_of(system, "AIR");
  const double n1 = index_of(system, "CONST:1.5");
  const double r = (n1 - n0) * (n1 - n0) / ((n1 + n0) * (n1 + n0));
  const double t = (1.0 - r) / (1.0 + r);
  const auto rays = static_cast<double>(n.sources[0].rays);
  const NonseqResult res = rtt::nonseq::trace(system, n);
  const Balance& b = res.balance[0];
  const double sigma = std::sqrt(t * (1.0 - t) / rays);
  CHECK(std::abs(sum(b.detected) - t) < 4.0 * sigma);
  CHECK(b.escaped > 0.0);  // guard: both branches were chosen
  CHECK(res.rays == n.sources[0].rays);
  check_closed(res);
}

TEST_CASE("M9 case 3, m9/lambert_detector: E = E0 cos^4 theta per pixel",
          "[nonseq][acceptance][m9]") {
  // NBS TN 910-1, Eq. (2.15): dPhi = L cos theta_1 dA_1 cos theta_2 dA_2 / D^2; a small source
  // of area A parallel to the detector at distance d gives E(theta) = L A cos^4 theta / d^2,
  // with L = Phi / (pi A) (Eq. (A2-14), max_angle 90 deg) E0 = Phi / (pi d^2).
  // Random sampling (Nachtrag PR 4, a), N rays: the power of a pixel is binomial with
  // p = P_pix / Phi, tolerance 4 sigma = 4 sqrt(N p (1 - p)) Phi / N, plus the finite source: a
  // source point at offset s shifts every hit by s, so the pixel mean moves by at most
  // a max|grad E| = 1.0352 a E0 / d (max of (4/d) u (1 + u^2)^-3 at u^2 = 1/5). The pixel mean
  // of E0 cos^4 theta is a midpoint sum over 100 x 100 points; its error (h/d)^2 ~ 1e-6
  // relative is far below 4 sigma.
  const System sys = load("lambert_detector");
  const Nonsequential& n = section(sys);
  const auto& src = n.sources[0];
  REQUIRE(src.kind == rtt::model::SourceKind::Lambert);
  REQUIRE(src.shape.has_value());
  // The derivation needs a full Lambert emitter (no max_angle_deg) at the origin, facing +z.
  REQUIRE_FALSE(src.max_angle_deg.has_value());
  REQUIRE_FALSE(src.relative_to.has_value());
  REQUIRE(rtt::model::to_isometry(src.pose).rotation().isIdentity(0.0));
  REQUIRE(rtt::model::to_isometry(src.pose).apply_point(Vec3::Zero()) == Vec3::Zero());
  const rtt::model::SourceShape shape =
      src.shape.value_or(rtt::model::SourceShape{rtt::model::SourceRectangle{}});
  const auto* disc = std::get_if<rtt::model::SourceCircle>(&shape);
  REQUIRE(disc != nullptr);
  const double a = disc->radius;
  const double phi = src.power;
  const auto rays = static_cast<double>(src.rays);
  const CompiledSystem system = compiled(sys);
  const NonseqResult res = rtt::nonseq::trace(system, n);
  const std::size_t det = face_of(res, FaceKind::Detector);
  const auto& image = system.surfaces()[res.faces[det].surface];
  const double d = image.to_global.apply_point(Vec3::Zero()).z();  // the source is at the origin
  REQUIRE(d == 50.0);
  // ... and a centred detector parallel to the source.
  REQUIRE(image.to_global.apply_point(Vec3::Zero()).head<2>().isZero(0.0));
  REQUIRE(image.to_global.rotation().isIdentity(0.0));
  const DetectorField& f = res.detectors[0];
  const std::uint32_t nx = f.cols;
  const std::uint32_t ny = f.rows;
  REQUIRE(nx == 10);
  REQUIRE(ny == 10);
  const double e0 = phi / (kPi * d * d);
  const double area = f.cell_size[0];
  const int m = 100;
  for (std::uint32_t row = 0; row < ny; ++row) {
    for (std::uint32_t col = 0; col < nx; ++col) {
      const double x0 = f.col_edges[col];
      const double wx = f.col_edges[col + 1] - x0;
      const double y0 = f.row_edges[row];
      const double wy = f.row_edges[row + 1] - y0;
      double mean = 0.0;
      for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
          const double x = x0 + ((i + 0.5) / m) * wx;
          const double y = y0 + ((j + 0.5) / m) * wy;
          const double c2 = d * d / (d * d + x * x + y * y);  // cos^2 theta
          mean += e0 * c2 * c2;
        }
      }
      mean /= m * m;
      const double p = mean * area / phi;
      const double sigma_e = std::sqrt(rays * p * (1.0 - p)) * phi / rays / area;
      const double tol = 4.0 * sigma_e + 1.0352 * a * e0 / d;
      const double got = f.value[(static_cast<std::size_t>(row) * nx) + col];
      INFO("pixel " << row << ", " << col << ": E = " << got << ", expected " << mean);
      CHECK(std::abs(got - mean) <= tol);
    }
  }
  // Content guard: the field falls off from the centre to the corner as cos^4 theta.
  CHECK(f.value[0] < 0.5 * f.value[(4 * nx) + 4]);
  check_closed(res);
  CHECK(std::abs(res.balance[0].detected[det] + res.balance[0].escaped - phi) < 1e-12);
}

TEST_CASE("M9 case 4, m9/point_singlet: every hit where the sequential trace hits",
          "[nonseq][acceptance][m9]") {
  // Ray by ray (Nachtrag Review PR 1, f; Nachtrag PR 5, h): the start rays of the source
  // (source_ray, as the section sets it up) traced sequentially along the automatic path and
  // non-sequentially with full splitting; ideal_anti_reflection on the lens faces leaves only
  // the transmitted branch, so each start ray hits the detector once. The limit 1e-9 mm is
  // geom::kDefaultTMin, the self-hit bound of the scene.
  const System sys = load("point_singlet");
  const Nonsequential& n = section(sys);
  REQUIRE(n.splitting == rtt::model::NonseqSplitting::Full);
  const CompiledSystem system = compiled(sys);
  const Scene scene = Scene::build(system, scene_options(system, n));
  NonseqInput in = make_input(system, scene, n);
  in.options.record_hits = true;
  const NonseqResult res = trace(system, scene, in.sources, in.detectors, in.options);
  const std::uint64_t m = source_ray_count(in.sources[0]);
  REQUIRE(m == 400);
  REQUIRE(res.hits.size() == m);
  rtt::trace::RayBatch rays(m);
  for (std::uint64_t i = 0; i < m; ++i) {
    const SourceRay sr = source_ray(in.sources[0], 0, i, in.options.seed);
    rays.pos_x()[i] = sr.position.x();
    rays.pos_y()[i] = sr.position.y();
    rays.pos_z()[i] = sr.position.z();
    rays.dir_x()[i] = sr.direction.x();
    rays.dir_y()[i] = sr.direction.y();
    rays.dir_z()[i] = sr.direction.z();
  }
  static_cast<void>(rtt::trace::SequentialTracer().trace(system, rtt::compile::PathId{0}, rays));
  double spread = 0.0;
  for (const DetectorHit& h : res.hits) {
    REQUIRE(h.index < m);
    const std::size_t i = h.index;
    REQUIRE(rays.status()[i] == rtt::trace::RayStatus::Alive);
    const Vec3 seq(rays.pos_x()[i], rays.pos_y()[i], rays.pos_z()[i]);
    INFO("ray " << i);
    CHECK((h.point - seq).norm() <= 1e-9);
    spread = std::max(spread, std::hypot(h.point.x(), h.point.y()));
  }
  CHECK(spread > 0.1);  // guard: the hits are spread, not one point
  CHECK(std::abs(sum(res.balance[0].detected) - 1.0) < 1e-12);
  check_closed(res);
}

TEST_CASE("M9 case 5, m9/light_guide: every ray of the cone reaches the end by TIR",
          "[nonseq][acceptance][m9]") {
  // A point source in air before the AR entry face of a rod of n = 1.5: inside, the rays make at
  // most asin(1/1.5) = 41.8 deg with the axis (Snell), so they meet the mantle at more than
  // 48.2 deg, beyond the critical angle asin(1/1.5) = 41.8 deg (de Greve, Eq. (25)), and are
  // totally reflected without loss; the AR exit face transmits them to the detector (Nachtrag
  // PR 5, h: only the guided part; the steeper rays start inside the rod in test_trace.cpp).
  const System sys = load("light_guide");
  const Nonsequential& n = section(sys);
  const CompiledSystem system = compiled(sys);
  const NonseqResult res = rtt::nonseq::trace(system, n);
  const Balance& b = res.balance[0];
  CHECK(std::abs(sum(b.detected) - 1.0) < 1e-12);
  CHECK(b.escaped < 1e-12);
  CHECK(sum(b.absorbed) < 1e-12);
  CHECK(res.detectors[0].hits[0] == 400);
  // Guard: the rays reflect at the mantle (TIR events on the mantle face).
  const std::size_t mantle = face_of(res, FaceKind::Mantle);
  bool reflected = false;
  for (const PathEndpoint& e : res.paths[0].endpoints) {
    for (const RayPath& p : e.paths) {
      for (const PathStep& s : p.steps) {
        reflected = reflected || (s.face == mantle && s.kind == rtt::model::EventKind::Reflect);
      }
    }
  }
  CHECK(reflected);
  check_closed(res);
}

TEST_CASE("M9 case 6, m9/point_intensity: I = Phi / (2 pi (1 - cos theta_max)) in every cell",
          "[nonseq][acceptance][m9]") {
  // PBRT 4ed, §A.5.4: uniform directions in the cone; NBS TN 910-1, Eq. (A2-10): the cone has
  // 2 pi (1 - cos theta_max) sr, so I is the same in every cell. Grid with n = 1000 (M = 10^6):
  // phi = 2 pi xi_2 at the cell centres never lies on a boundary of the n_phi = 8 cells, and
  // 1 - cos theta is linear in xi_1, so a theta cell holds the centres of an interval of xi_1:
  // at most one row more or less than n times its length. One row in one phi cell carries
  // Phi / (n n_phi), so |I - I_exact| <= Phi / (n n_phi DeltaOmega) (plus rounding). The stop of
  // the file (radius 50 mm at z = 20 mm, screen_scale 3) lies outside the cone (20 tan 60 deg =
  // 34.6 mm) and absorbs nothing.
  const System sys = load("point_intensity");
  const Nonsequential& n = section(sys);
  const auto& src = n.sources[0];
  REQUIRE(src.rays == 1000000);  // grid n = 1000
  REQUIRE(src.sampling == rtt::model::SourceSampling::Grid);
  REQUIRE(src.max_angle_deg.has_value());
  const double tmax = rtt::math::deg_to_rad(src.max_angle_deg.value_or(0.0));
  const double phi = src.power;
  const CompiledSystem system = compiled(sys);
  const NonseqResult res = rtt::nonseq::trace(system, n);
  const DetectorField& f = res.detectors[0];
  REQUIRE(f.kind == DetectorKind::Intensity);
  REQUIRE(f.row_edges.back() == tmax);  // the detector covers the cone exactly
  REQUIRE(1000 % f.cols == 0);          // no phi centre (j + 1/2)/1000 on a cell boundary
  const double expected = phi / (2.0 * kPi * (1.0 - std::cos(tmax)));
  std::uint64_t hits = 0;
  for (std::uint32_t row = 0; row < f.rows; ++row) {
    const double tol = phi / (1000.0 * f.cols * f.cell_size[row]) + 1e-12 * expected;
    for (std::uint32_t col = 0; col < f.cols; ++col) {
      const std::size_t c = (static_cast<std::size_t>(row) * f.cols) + col;
      INFO("cell " << row << ", " << col);
      CHECK(std::abs(f.value[c] - expected) <= tol);
      hits += f.hits[c];
    }
  }
  CHECK(hits == 1000000);
  CHECK(std::abs(res.balance[0].escaped - phi) < 1e-12);
  CHECK(sum(res.balance[0].absorbed) == 0.0);
  check_closed(res);
}

TEST_CASE(
    "M9 case 7: every m9 system closes its balance and is bitwise equal for 1, 2 and 8 "
    "threads",
    "[nonseq][acceptance][m9]") {
  // Point 11, case 7, and point 5: blocks of 4096 start rays summed in block order. The result
  // is compared as its JSON text (rtt::io::to_result_json), which holds every field, the
  // balance and the report. Every source runs with 8200 start rays (8281 on a grid, n = 91),
  // i.e. three blocks of 4096, so that the order of the block sums matters in every system.
  // min_relative_power is at least 1e-12: plate_full has 0, and its branches would run to
  // max_depth 64 although R^k falls below 1e-12 after about 8 reflections; the case checks no
  // expected value, and the sanitizer build of the CI needed minutes for it (#459, decision of
  // 2026-12-04).
  for (const char* name : {"plate_full", "plate_monte_carlo", "lambert_detector", "point_singlet",
                           "light_guide", "point_intensity"}) {
    INFO(name);
    const System sys = load(name);
    REQUIRE(sys.nonsequential.has_value());
    Nonsequential n = section(sys);
    for (rtt::model::NonseqSource& s : n.sources) s.rays = 8200;
    n.min_relative_power = std::max(n.min_relative_power, 1e-12);
    const CompiledSystem system = compiled(sys);
    const auto run = [&](int threads) {
      oneapi::tbb::task_arena arena(threads);
      return arena.execute([&] { return rtt::nonseq::trace(system, n); });
    };
    const NonseqResult one = run(1);
    check_closed(one);
    std::uint64_t hits = 0;
    for (const DetectorField& f : one.detectors) {
      for (const std::uint64_t h : f.hits) hits += h;
    }
    CHECK(hits > 0);  // guard: the detectors counted
    const std::string text = rtt::io::to_result_json(one);
    CHECK(rtt::io::to_result_json(run(2)) == text);
    CHECK(rtt::io::to_result_json(run(8)) == text);
  }
}

TEST_CASE("N2 case 1, m9/mesh_cube: the cube from Nurbforge is hit on its six faces",
          "[nonseq][acceptance][m9][mesh]") {
  // ADR 0061, point 9, case 1: the cube [-5, 5]^2 x [10, 20] made by Nurbforge 0.19.0
  // (make_box, bem_mesh size 2.5, order 1; 272 vertices, 540 triangles, its vertices exactly on
  // the face planes) and shifted by the pose 20 mm along z. Rays towards points of each face
  // meet it at the analytic point with the outward normal, from outside, entering the glass;
  // the run of the file transmits T = (1 - R)/(1 + R) at normal incidence (Whittaker and
  // Gehring, arXiv:1012.3677, Eqs. (1)-(3); R from Byrnes, arXiv:1603.02720v5, Eqs. (1)-(6)),
  // the beam missing the sides; and it is bitwise the same for 1, 2 and 8 threads (Monte Carlo).
  const System sys = load("mesh_cube");
  const Nonsequential& n = section(sys);
  REQUIRE(n.meshes.size() == 1);
  const CompiledSystem system = compiled(sys);
  REQUIRE(system.meshes().size() == 1);
  const rtt::compile::CompiledMesh& cm = system.meshes()[0];
  CHECK(cm.triangles.size() == 540);
  CHECK(system.media()[cm.medium].reference == "CONST:1.5");
  CHECK((cm.to_global.translation() - Vec3(0.0, 0.0, 20.0)).norm() == 0.0);
  const Scene scene = Scene::build(system, scene_options(system, n));
  std::uint32_t mf = kNoFace;
  for (std::uint32_t f = 0; f < scene.faces().size(); ++f) {
    if (scene.faces()[f].kind == FaceKind::Mesh) mf = f;
  }
  REQUIRE(mf != kNoFace);
  const Vec3 centre(0.0, 0.0, 35.0);
  for (int axis = 0; axis < 3; ++axis) {
    for (const double sign : {-1.0, 1.0}) {
      Vec3 normal = Vec3::Zero();
      normal[axis] = sign;
      Vec3 off = Vec3::Zero();
      off[(axis + 1) % 3] = 1.3;
      off[(axis + 2) % 3] = -3.1;
      for (const Vec3& p : {Vec3(centre + 5.0 * normal), Vec3(centre + 5.0 * normal + off)}) {
        rtt::trace::RayState ray;
        ray.pos = p + 4.0 * normal;
        ray.dir = -normal;
        const SceneHit h = scene.closest_hit(ray);
        INFO("axis " << axis << " sign " << sign);
        REQUIRE(h.status == rtt::geom::HitStatus::Hit);
        CHECK(h.face == mf);
        CHECK((h.point - p).norm() < 1e-12);
        CHECK((h.normal - normal).norm() < 1e-15);
        CHECK(h.from_positive);
        CHECK(h.medium_beyond == cm.medium);
      }
    }
  }
  const double n0 = index_of(system, "AIR");
  const double n1 = index_of(system, "CONST:1.5");
  const double r = (n1 - n0) * (n1 - n0) / ((n1 + n0) * (n1 + n0));
  const NonseqResult res = rtt::nonseq::trace(system, n);
  const Balance& b = res.balance[0];
  CHECK(std::abs(sum(b.detected) - (1.0 - r) / (1.0 + r)) < 1e-14);
  CHECK(std::abs(b.escaped - 2.0 * r / (1.0 + r)) < 1e-14);
  CHECK(res.events > 10 * res.rays);  // guard: the passes were followed
  check_closed(res);
  // determinism over three blocks of 4096 start rays with Monte Carlo (one branch per ray, so
  // that the sanitizer build of the CI stays short; full splitting took minutes there)
  Nonsequential many = n;
  many.sources[0].rays = 8200;
  many.splitting = rtt::model::NonseqSplitting::MonteCarlo;
  const auto run = [&](int threads) {
    oneapi::tbb::task_arena arena(threads);
    return arena.execute([&] { return rtt::nonseq::trace(system, many); });
  };
  const std::string text = rtt::io::to_result_json(run(1));
  CHECK(rtt::io::to_result_json(run(2)) == text);
  CHECK(rtt::io::to_result_json(run(8)) == text);
}

TEST_CASE("m9/volume_diffuser: the diffuser plate and the mesh scatter in their volume",
          "[nonseq][acceptance][m9][volume]") {
  // ADR 0062, points 1 to 3 over the file: the plate (mu_s = 0.5 / mm, g = 0.8) and the
  // octahedron (mu_s = 0.2 / mm, g = -0.3) scatter; the balance closes, volume_scattered has one
  // entry per body with the name of the body, in file order (bodies, then meshes), and the beam
  // passes the plate: its scattered power is positive.
  const System sys = load("volume_diffuser");
  const Nonsequential& n = section(sys);
  REQUIRE(n.bodies.size() == 1);
  REQUIRE(n.meshes.size() == 1);
  REQUIRE(n.bodies[0].volume_scatter.has_value());
  REQUIRE(n.meshes[0].volume_scatter.has_value());
  const CompiledSystem system = compiled(sys);
  const NonseqResult r = rtt::nonseq::trace(system, n);
  REQUIRE(r.volume_bodies.size() == 2);
  CHECK(r.volume_bodies[0] == "P");
  CHECK(r.volume_bodies[1] == "octahedron");
  const Balance& b = r.balance[0];
  REQUIRE(b.volume_scattered.size() == 2);
  CHECK(b.volume_scattered[0] > 0.0);
  CHECK(std::abs(b.sinks() - b.source) <= 1e-12 * b.source);
  // the same section without the entries scatters nowhere
  Nonsequential plain = n;
  plain.bodies[0].volume_scatter.reset();
  plain.meshes[0].volume_scatter.reset();
  const NonseqResult q = rtt::nonseq::trace(system, plain);
  CHECK(q.volume_bodies.empty());
  CHECK(q.balance[0].volume_scattered.empty());
}
