// Surface scattering in the non-sequential tracer, Lambert (ADR 0060, points 2, 3 and 7; #459
// PR 2): acceptance cases 1, 6 (without the target aid) and 7 of point 8, and the rules of the
// scattered branch, the counter, the report and the faces that scatter.

#include <oneapi/tbb/task_arena.h>

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "rtt/compile/compiled_system.hpp"
#include "rtt/io/result_json.hpp"
#include "rtt/material/material.hpp"
#include "rtt/model/model.hpp"
#include "rtt/nonseq/scene.hpp"
#include "rtt/nonseq/setup.hpp"
#include "rtt/nonseq/source.hpp"
#include "rtt/nonseq/trace.hpp"
#include "test_support.hpp"

using rtt::compile::CompiledSystem;
using rtt::math::Isometry3;
using rtt::math::Mat3;
using rtt::math::Vec3;
using rtt::model::CircularAperture;
using rtt::model::Element;
using rtt::model::ElementKind;
using rtt::model::LambertScatter;
using rtt::model::Node;
using rtt::model::Pose;
using rtt::model::RectangularAperture;
using rtt::model::Surface;
using rtt::model::SurfaceId;
using rtt::model::SurfaceScatter;
using rtt::model::System;
using namespace rtt::nonseq;

namespace {

constexpr double kPi = std::numbers::pi;

CompiledSystem compiled(const System& s) {
  const rtt::material::MaterialLibrary lib;
  return rtt::compile::compile(s, lib);
}

SurfaceScatter lambert_reflect(double rho) {
  SurfaceScatter sc;
  sc.reflect = LambertScatter{rho};
  return sc;
}

SurfaceScatter lambert_transmit(double rho) {
  SurfaceScatter sc;
  sc.transmit = LambertScatter{rho};
  return sc;
}

/// A mirror without material (ideal conductor, R = 1) at z = 10 whose front scatters with
/// `scatter`; nothing else in front of it.
System scattering_mirror(const SurfaceScatter& scatter) {
  Surface m;
  m.id = SurfaceId("M");
  m.aperture = CircularAperture{50.0, 0.0};
  m.scatter = scatter;
  System s = rtt::model::test::make_singlet();
  s.root.children.clear();
  s.root.children.push_back(
      Node{Element{"M", ElementKind::Mirror, Pose::along_z(10.0), std::nullopt, {m}}});
  return s;
}

/// The mirror above with Lambert rho in reflection.
System lambert_mirror(double rho) {
  return scattering_mirror(lambert_reflect(rho));
}

/// A plate of CONST:1.5 at z = 5 ... 9 whose front scatters with Lambert rho in transmission,
/// before a detector of half width 30 mm at z = 40.
System lambert_plate(double rho) {
  Surface a;
  a.id = SurfaceId("P.S1");
  a.aperture = CircularAperture{12.7, 0.0};
  a.scatter = lambert_transmit(rho);
  Surface b;
  b.id = SurfaceId("P.S2");
  b.pose = Pose::along_z(4.0);
  b.aperture = CircularAperture{12.7, 0.0};
  Surface image;
  image.id = SurfaceId("IMG");
  image.aperture = RectangularAperture{30.0, 30.0};
  System s = rtt::model::test::make_singlet();
  s.root.children.clear();
  s.root.children.push_back(
      Node{Element{"P", ElementKind::Plate, Pose::along_z(5.0), std::string("CONST:1.5"), {a, b}}});
  s.root.children.push_back(
      Node{Element{"image", ElementKind::Detector, Pose::along_z(40.0), std::nullopt, {image}}});
  return s;
}

/// The beam below turned by `deg` about x: direction (0, -sin a, cos a).
Isometry3 tilted_about_x(double deg) {
  const double a = deg * std::numbers::pi / 180.0;
  Mat3 rx = Mat3::Identity();
  rx(1, 1) = std::cos(a);
  rx(1, 2) = -std::sin(a);
  rx(2, 1) = std::sin(a);
  rx(2, 2) = std::cos(a);
  return Isometry3(rx, Vec3(0.0, 0.0, -1.0));
}

/// Collimated beam along +z from a disc of radius 1 mm at z = -1 (before every face, not in the
/// plane of the stop), 1 W, n random start rays.
Source beam(std::uint64_t n) {
  Source s;
  s.emitter = CollimatedEmitter{Disc{1.0}};
  s.pose = Isometry3(Mat3::Identity(), Vec3(0.0, 0.0, -1.0));
  s.power = 1.0;
  s.rays = n;
  return s;
}

/// Far field about -z: the local +z axis of the detector is the global -z axis (half turn about
/// x), theta in [0, 90 deg] in n_theta rings, one cell in phi.
IntensityDetector backward(std::uint32_t n_theta) {
  Mat3 turn = Mat3::Identity();
  turn(1, 1) = -1.0;
  turn(2, 2) = -1.0;
  return IntensityDetector{Isometry3(turn, Vec3::Zero()), kPi / 2.0, n_theta, 1};
}

std::uint32_t face_of(const Scene& scene, FaceKind kind) {
  for (std::uint32_t f = 0; f < scene.faces().size(); ++f) {
    if (scene.faces()[f].kind == kind) return f;
  }
  throw std::runtime_error("no face of this kind");
}

void check_closed(const NonseqResult& r) {
  REQUIRE_FALSE(r.balance.empty());
  for (const Balance& b : r.balance) {
    CHECK(std::abs(b.sinks() - b.source) <= 1e-12 * (1.0 + b.source));
  }
}

double sum(const std::vector<double>& v) {
  double s = 0.0;
  for (const double x : v) s += x;
  return s;
}

/// Power in ring r of an intensity field: I Delta Omega.
double ring_power(const DetectorField& f, std::size_t r) {
  return f.value[r] * f.cell_size[r];
}

/// Lambert: fraction of the scattered power between theta_1 and theta_2. f = rho / pi
/// (NBS 160, Eq. (C4)) and dPhi_s / Phi_i = f cos theta dOmega (ADR 0060, Herleitung), so
/// integral of cos theta sin theta dtheta dphi / pi over the ring = sin^2 theta_2 - sin^2 theta_1.
double lambert_ring(double t1, double t2) {
  return std::sin(t2) * std::sin(t2) - std::sin(t1) * std::sin(t1);
}

}  // namespace

TEST_CASE("ADR 0060, case 1: Lambert reflector, cos law and scattered power rho, Monte Carlo",
          "[nonseq][scatter][acceptance]") {
  // A collimated beam at normal incidence on an ideal conductor with Lambert rho = 0.3: the
  // specular part 1 - rho returns along -z (ring 0), the scattered part rho spreads with
  // I(theta) = rho Phi cos theta / pi. With Monte Carlo every start ray carries Phi / N into one
  // ring with probability p_r = (1 - rho) [r = 0] + rho (sin^2 theta_2 - sin^2 theta_1), so the
  // ring power is binomial: sigma = Phi sqrt(p (1 - p) / N); the check allows 4 sigma.
  constexpr double kRho = 0.3;
  constexpr std::uint64_t kN = 200000;
  constexpr std::uint32_t kRings = 9;
  const CompiledSystem system = compiled(lambert_mirror(kRho));
  const Scene scene = Scene::build(system);
  const std::uint32_t mirror = face_of(scene, FaceKind::Mirror);
  const std::vector<Source> src{beam(kN)};
  const std::vector<Detector> dets{backward(kRings)};
  TraceOptions o;
  o.seed = 459;
  const NonseqResult r = trace(system, scene, src, dets, o);
  check_closed(r);
  const Balance& b = r.balance[0];
  CHECK(std::abs(b.escaped - 1.0) < 1e-12);  // nothing absorbed: R = 1, rho only redistributes
  const double sigma_rho = std::sqrt(kRho * (1.0 - kRho) / kN);
  CHECK(std::abs(b.scattered[mirror] - kRho) < 4.0 * sigma_rho);
  CHECK(b.scattered[mirror] > 0.0);  // guard: the face scattered
  const DetectorField& f = r.detectors[0];
  REQUIRE(f.value.size() == kRings);
  for (std::size_t ring = 0; ring < kRings; ++ring) {
    INFO("ring " << ring);
    const double p = (ring == 0 ? 1.0 - kRho : 0.0) +
                     kRho * lambert_ring(f.row_edges[ring], f.row_edges[ring + 1]);
    const double sigma = std::sqrt(p * (1.0 - p) / kN);
    CHECK(std::abs(ring_power(f, ring) - p) < 4.0 * sigma);
  }
  // guard: the outer rings are not empty and fall off with cos theta
  CHECK(ring_power(f, 1) > ring_power(f, kRings - 1));
  CHECK(ring_power(f, kRings - 1) > 0.0);
}

TEST_CASE("ADR 0060, case 1: Lambert reflector with full splitting and scatter_rays samples",
          "[nonseq][scatter][acceptance]") {
  // Full splitting: the specular branch carries exactly 1 - rho into ring 0, the scattered branch
  // n samples of rho Phi / (N n). The scattered power rho Phi is exact up to rounding; each of the
  // N n samples falls into ring r with q_r = sin^2 theta_2 - sin^2 theta_1, independently, so
  // sigma_r = rho Phi sqrt(q (1 - q) / (N n)).
  constexpr double kRho = 0.3;
  constexpr std::uint64_t kN = 20000;
  constexpr std::uint32_t kSamples = 16;
  constexpr std::uint32_t kRings = 9;
  const CompiledSystem system = compiled(lambert_mirror(kRho));
  const Scene scene = Scene::build(system);
  const std::uint32_t mirror = face_of(scene, FaceKind::Mirror);
  const std::vector<Source> src{beam(kN)};
  const std::vector<Detector> dets{backward(kRings)};
  TraceOptions o;
  o.splitting = Splitting::Full;
  o.scatter_rays = kSamples;
  o.seed = 459;
  const NonseqResult r = trace(system, scene, src, dets, o);
  check_closed(r);
  const Balance& b = r.balance[0];
  CHECK(std::abs(b.scattered[mirror] - kRho) < 1e-12);
  CHECK(std::abs(b.escaped - 1.0) < 1e-12);
  const DetectorField& f = r.detectors[0];
  std::uint64_t hits = 0;
  for (const std::uint64_t h : f.hits) hits += h;
  CHECK(hits == kN * (1 + kSamples));  // one specular branch and n samples per start ray
  for (std::size_t ring = 0; ring < kRings; ++ring) {
    INFO("ring " << ring);
    const double q = lambert_ring(f.row_edges[ring], f.row_edges[ring + 1]);
    const double expected = (ring == 0 ? 1.0 - kRho : 0.0) + kRho * q;
    const double sigma = kRho * std::sqrt(q * (1.0 - q) / static_cast<double>(kN * kSamples));
    CHECK(std::abs(ring_power(f, ring) - expected) < 4.0 * sigma);
  }
}

TEST_CASE("ADR 0060, case 1: Lambert at oblique incidence follows cos theta about the normal",
          "[nonseq][scatter][acceptance]") {
  // The beam meets the mirror at 25 deg: the specular part 1 - rho goes to theta = 25 deg (ring 2
  // of 10 deg rings about -z, the mirror normal), the scattered part follows cos theta about the
  // normal, not about the specular direction (ADR 0060, point 2: Lambert does not depend on the
  // incidence). Binomial 4 sigma as in the case at normal incidence.
  constexpr double kRho = 0.4;
  constexpr std::uint64_t kN = 200000;
  constexpr std::uint32_t kRings = 9;
  const CompiledSystem system = compiled(lambert_mirror(kRho));
  const Scene scene = Scene::build(system);
  Source tilted = beam(kN);
  tilted.pose = tilted_about_x(25.0);
  const std::vector<Source> src{tilted};
  const std::vector<Detector> dets{backward(kRings)};
  TraceOptions o;
  o.seed = 25;
  const NonseqResult r = trace(system, scene, src, dets, o);
  check_closed(r);
  const DetectorField& f = r.detectors[0];
  for (std::size_t ring = 0; ring < kRings; ++ring) {
    INFO("ring " << ring);
    const double p = (ring == 2 ? 1.0 - kRho : 0.0) +
                     kRho * lambert_ring(f.row_edges[ring], f.row_edges[ring + 1]);
    const double sigma = std::sqrt(p * (1.0 - p) / kN);
    CHECK(std::abs(ring_power(f, ring) - p) < 4.0 * sigma);
  }
  CHECK(ring_power(f, 0) > 0.0);  // guard: scattered light also near the normal
}

TEST_CASE("scatter: the samples of one branch draw different directions", "[nonseq][scatter]") {
  // Guard of the counter (ADR 0060, point 3): with full splitting the 16 samples of one start ray
  // take their own counter values, so they land in many cells of a fine far field.
  const CompiledSystem system = compiled(lambert_mirror(0.5));
  const Scene scene = Scene::build(system);
  const std::vector<Source> src{beam(1)};
  const std::vector<Detector> dets{IntensityDetector{backward(1).pose, kPi / 2.0, 30, 12}};
  TraceOptions o;
  o.splitting = Splitting::Full;
  o.scatter_rays = 16;
  const NonseqResult r = trace(system, scene, src, dets, o);
  std::size_t cells = 0;
  std::uint64_t hits = 0;
  for (const std::uint64_t h : r.detectors[0].hits) {
    hits += h;
    if (h > 0) ++cells;
  }
  CHECK(hits == 17);
  CHECK(cells >= 8);  // equal numbers would put all 16 samples into one cell
}

TEST_CASE("ADR 0060, case 6: Monte Carlo and full splitting converge to the same field",
          "[nonseq][scatter][acceptance]") {
  // Lambert in transmission at the front of a Fresnel plate, a detector of 3 x 3 pixels behind:
  // both estimators are sums over independent start rays, X_i the power start ray i brings into
  // a pixel; Var(sum) = N Var(X), estimated from the recorded hits. The two results must agree
  // within 4 sigma of their difference (point 8, case 6; without the target aid, which is PR 4).
  constexpr double kRho = 0.6;
  const CompiledSystem system = compiled(lambert_plate(kRho));
  const Scene scene = Scene::build(system);
  const std::uint32_t det = face_of(scene, FaceKind::Detector);
  const std::vector<Detector> dets{IrradianceDetector{det, 3, 3}};
  struct Estimate {
    std::vector<double> power;     // W per pixel
    std::vector<double> variance;  // W^2 per pixel
  };
  const auto run = [&](Splitting splitting, std::uint64_t n, std::uint32_t samples) {
    TraceOptions o;
    o.splitting = splitting;
    o.scatter_rays = samples;
    o.seed = 60;
    o.record_hits = true;
    const std::vector<Source> src{beam(n)};
    const NonseqResult r = trace(system, scene, src, dets, o);
    check_closed(r);
    // pixel of a hit: x, y in [-30, 30] mm in 3 x 3 cells (the detector is not rotated)
    const auto pixel = [](const Vec3& p) {
      const auto cell = [](double v) {
        return static_cast<std::size_t>(std::clamp(std::floor((v + 30.0) / 20.0), 0.0, 2.0));
      };
      return cell(p.y()) * 3 + cell(p.x());
    };
    std::map<std::uint64_t, std::vector<double>> per_ray;
    for (const DetectorHit& h : r.hits) {
      auto& x = per_ray[h.index];
      x.resize(9, 0.0);
      x[pixel(h.point)] += h.power;
    }
    Estimate e{std::vector<double>(9, 0.0), std::vector<double>(9, 0.0)};
    for (std::size_t k = 0; k < 9; ++k) {
      double s1 = 0.0;
      double s2 = 0.0;
      for (const auto& [index, x] : per_ray) {
        s1 += x[k];
        s2 += x[k] * x[k];
      }
      const double mean = s1 / static_cast<double>(n);
      e.power[k] = s1;
      e.variance[k] = static_cast<double>(n) * (s2 / static_cast<double>(n) - mean * mean);
      // the field holds the same power
      CHECK(std::abs(r.detectors[0].value[k] * r.detectors[0].cell_size[0] - s1) <=
            1e-12 * (1.0 + s1));
    }
    return e;
  };
  // sizes kept small for the sanitizer build of the CI (decision 8 on #459)
  const Estimate mc = run(Splitting::MonteCarlo, 20000, 1);
  const Estimate full = run(Splitting::Full, 2000, 4);
  for (std::size_t k = 0; k < 9; ++k) {
    INFO("pixel " << k);
    CHECK(mc.power[k] > 0.0);  // guard: the scattered light reaches every pixel
    const double sigma = std::sqrt(mc.variance[k] + full.variance[k]);
    CHECK(std::abs(mc.power[k] - full.power[k]) < 4.0 * sigma);
  }
}

TEST_CASE("ADR 0060, case 7: balance closed and bitwise equal for 1, 2 and 8 threads",
          "[nonseq][scatter][acceptance]") {
  // Three blocks of 4096 start rays (8200 rays), so that the block order of the sums matters; the
  // result is compared as its JSON text and, until the result format carries it (#459 PR 6), the
  // track Balance::scattered separately. min_relative_power 1e-2 and max_depth 16 keep the trees of
  // the trapped scattered light small (sanitizer build of the CI, decision 8 on #459); the case
  // checks no expected value.
  const CompiledSystem system = compiled(lambert_plate(0.4));
  const Scene scene = Scene::build(system);
  const std::uint32_t det = face_of(scene, FaceKind::Detector);
  const std::vector<Detector> dets{IrradianceDetector{det, 8, 8}};
  for (const Splitting splitting : {Splitting::MonteCarlo, Splitting::Full}) {
    TraceOptions o;
    o.splitting = splitting;
    o.scatter_rays = 3;
    o.seed = 7;
    o.min_relative_power = 1e-2;
    o.max_depth = 16;
    const std::vector<Source> src{beam(8200)};
    const auto run = [&](int threads) {
      oneapi::tbb::task_arena arena(threads);
      return arena.execute([&] { return trace(system, scene, src, dets, o); });
    };
    const NonseqResult one = run(1);
    check_closed(one);
    CHECK(sum(one.balance[0].scattered) > 0.0);  // guard: the plate scattered
    const std::string text = rtt::io::to_result_json(one);
    for (const int threads : {2, 8}) {
      const NonseqResult other = run(threads);
      CHECK(rtt::io::to_result_json(other) == text);
      CHECK(other.balance[0].scattered == one.balance[0].scattered);
    }
  }
}

TEST_CASE("scatter: the side of the model, the report flag and no sequential path",
          "[nonseq][scatter]") {
  // reflect acts on the reflected branch only: a transmit model at the mirror does not scatter
  // (validate warns, scatter.side_without_branch), a reflect model does.
  {
    System sys = lambert_mirror(0.5);
    std::get<Element>(sys.root.children[0].value).surfaces[0].scatter = lambert_transmit(0.5);
    const CompiledSystem system = compiled(sys);
    const Scene scene = Scene::build(system);
    const std::vector<Source> src{beam(1000)};
    const NonseqResult r = trace(system, scene, src, {});
    CHECK(sum(r.balance[0].scattered) == 0.0);
  }
  const CompiledSystem system = compiled(lambert_mirror(0.5));
  const Scene scene = Scene::build(system);
  const std::uint32_t mirror = face_of(scene, FaceKind::Mirror);
  const std::vector<Source> src{beam(2000)};
  const NonseqResult r = trace(system, scene, src, {});
  REQUIRE(r.paths.size() == 1);
  bool specular = false;
  bool scattered = false;
  for (const PathEndpoint& end : r.paths[0].endpoints) {
    for (const RayPath& p : end.paths) {
      REQUIRE(p.steps.size() == 1);
      CHECK(p.steps[0].face == mirror);
      CHECK(p.steps[0].kind == rtt::model::EventKind::Reflect);
      const auto seq = to_sequential_path(system, scene, end, p, "ghost");
      if (p.steps[0].scattered) {
        scattered = true;
        CHECK_FALSE(seq.has_value());  // ADR 0060, point 7
      } else {
        specular = true;
        CHECK(seq.has_value());
      }
    }
  }
  CHECK(specular);
  CHECK(scattered);
}

TEST_CASE("scatter: a face between equal media scatters with a transmit model",
          "[nonseq][scatter]") {
  // Decision 3 on #459: the opening of a stop (air on both sides) is passed without an event;
  // with a transmit model it makes a Transmit event and scatters, rho = 1 everything.
  System sys = rtt::model::test::make_singlet();
  sys.root.children.erase(sys.root.children.begin() + 1);  // stop and detector
  const std::vector<Source> src{beam(500)};
  {
    const CompiledSystem system = compiled(sys);
    const NonseqResult r = trace(system, Scene::build(system), src, {});
    CHECK(r.events == 0);  // the pass without event, as before
  }
  std::get<Element>(sys.root.children[0].value).surfaces[0].scatter = lambert_transmit(1.0);
  const CompiledSystem system = compiled(sys);
  const Scene scene = Scene::build(system);
  const NonseqResult r = trace(system, scene, src, {});
  CHECK(r.events == 500);
  CHECK(std::abs(r.balance[0].scattered[face_of(scene, FaceKind::Stop)] - 1.0) < 1e-12);
  check_closed(r);
  // An absorber stop keeps its opening open (validate warns: scatter.side_without_branch).
  std::get<Element>(sys.root.children[0].value).surfaces[0].interaction = rtt::model::Absorber{};
  const CompiledSystem absorber = compiled(sys);
  const NonseqResult open = trace(absorber, Scene::build(absorber), src, {});
  CHECK(open.events == 0);
  CHECK(sum(open.balance[0].absorbed) == 0.0);
}

TEST_CASE("scatter: generated faces do not scatter, every model runs", "[nonseq][scatter]") {
  // Mantles copy the first surface of their segment without its scattering (ADR 0060, point 1).
  const CompiledSystem system = compiled(lambert_plate(0.5));
  const Scene scene = Scene::build(system);
  bool mantle = false;
  for (const Face& f : scene.faces()) {
    const auto& s = scene.surfaces()[f.surface];
    if (f.kind == FaceKind::Mantle) {
      mantle = true;
      CHECK_FALSE(s.scatter.has_value());
    }
    if (f.kind == FaceKind::Body && s.id.str() == "P.S1") CHECK(s.scatter.has_value());
  }
  CHECK(mantle);
  // Gauss and ABg act since PR 3, tables since PR 5 (decision 4 on #459): a table that is not
  // loaded is a compile error (scatter.table_unknown). scatter_rays 0 is an error.
  const std::vector<Source> src{beam(10)};
  for (const rtt::model::ScatterModel& m :
       {rtt::model::ScatterModel{rtt::model::GaussScatter{0.1, 0.1}},
        rtt::model::ScatterModel{rtt::model::AbgScatter{0.01, 0.01, 2.0}},
        rtt::model::ScatterModel{rtt::model::TableScatter{"BSDF:x"}}}) {
    System sys = lambert_plate(0.5);
    SurfaceScatter sc;
    sc.transmit = m;
    std::get<Element>(sys.root.children[0].value).surfaces[0].scatter = sc;
    if (std::holds_alternative<rtt::model::TableScatter>(m)) {
      CHECK_THROWS_AS(compiled(sys), rtt::compile::CompileError);
    } else {
      const CompiledSystem other = compiled(sys);
      CHECK_NOTHROW(trace(other, Scene::build(other), src, {}));
    }
  }
  TraceOptions o;
  o.scatter_rays = 0;
  CHECK_THROWS_AS(trace(system, scene, src, {}, o), std::invalid_argument);
}

TEST_CASE("scatter: the section passes scatter_rays to the run", "[nonseq][scatter]") {
  // setup.hpp: splitting full with scatter_rays 4 at the Lambert mirror gives 1 + 4 branches per
  // start ray on the intensity detector.
  const System sys = lambert_mirror(0.5);
  rtt::model::Nonsequential n;
  n.splitting = rtt::model::NonseqSplitting::Full;
  n.scatter_rays = 4;
  rtt::model::NonseqSource s;
  s.name = "beam";
  s.kind = rtt::model::SourceKind::Collimated;
  s.shape = rtt::model::SourceCircle{1.0};
  s.power = 1.0;
  s.rays = 100;
  n.sources.push_back(s);
  rtt::model::IntensityDetectorSpec far;
  far.name = "far";
  far.pose.rotation_deg[0] = rtt::model::Param(180.0);
  n.detectors.emplace_back(far);
  const CompiledSystem system = compiled(sys);
  const NonseqResult r = rtt::nonseq::trace(system, n);
  std::uint64_t hits = 0;
  for (const std::uint64_t h : r.detectors[0].hits) hits += h;
  CHECK(hits == 100 * 5);
  check_closed(r);
}

TEST_CASE("ADR 0060, case 2: ABg reflector in the tracer, TIS and rings in closed form",
          "[nonseq][scatter][acceptance]") {
  // Normal incidence on the ABg mirror (A = 0.01, B = 0.01, g = 2): TIS = pi A ln((B + 1) / B)
  // (Freniere 2012); the scattered power between theta_1 and theta_2 is, with r = sin theta,
  // 2 pi A integral r / (B + r^2) dr = pi A ln((B + sin^2 theta_2) / (B + sin^2 theta_1)). Monte
  // Carlo, binomial 4 sigma per ring. 20000 start rays: every scattering event builds the radial
  // distribution, which is slow in the sanitizer build of the CI (60 min limit).
  constexpr double kA = 0.01;
  constexpr double kB = 0.01;
  constexpr std::uint64_t kN = 20000;
  constexpr std::uint32_t kRings = 9;
  SurfaceScatter sc;
  sc.reflect = rtt::model::AbgScatter{kA, kB, 2.0};
  const CompiledSystem system = compiled(scattering_mirror(sc));
  const Scene scene = Scene::build(system);
  const std::uint32_t mirror = face_of(scene, FaceKind::Mirror);
  const std::vector<Source> src{beam(kN)};
  const std::vector<Detector> dets{backward(kRings)};
  TraceOptions o;
  o.seed = 2;
  const NonseqResult r = trace(system, scene, src, dets, o);
  check_closed(r);
  const double tis = kPi * kA * std::log((kB + 1.0) / kB);
  CHECK(std::abs(r.balance[0].scattered[mirror] - tis) < 4.0 * std::sqrt(tis * (1.0 - tis) / kN));
  const DetectorField& f = r.detectors[0];
  for (std::size_t ring = 0; ring < kRings; ++ring) {
    INFO("ring " << ring);
    const double s1 = std::sin(f.row_edges[ring]);
    const double s2 = std::sin(f.row_edges[ring + 1]);
    const double p =
        (ring == 0 ? 1.0 - tis : 0.0) + kPi * kA * std::log((kB + s2 * s2) / (kB + s1 * s1));
    CHECK(std::abs(ring_power(f, ring) - p) < 4.0 * std::sqrt(p * (1.0 - p) / kN));
  }
  CHECK(ring_power(f, kRings - 1) > 0.0);  // guard: the wide tail of ABg reaches 80 deg
}

TEST_CASE("ADR 0060, case 3: Gauss at 60 deg incidence scatters TIS(theta_i) of the unit circle",
          "[nonseq][scatter][acceptance]") {
  // At 60 deg beta_0 = sin 60 deg: part of the Gauss (tis 0.5, sigma 0.3) lies outside the unit
  // circle, and the scattered power is the integral of f over the circle (no renormalisation),
  // here by an independent midpoint rule in polar coordinates about the origin. Full splitting:
  // every start ray scatters exactly w TIS, so the check is tight (grid against midpoint rule).
  constexpr double kT = 0.5;
  constexpr double kSigma = 0.3;
  constexpr std::uint64_t kN = 1000;
  const double b0 = std::sin(60.0 * kPi / 180.0);
  double expected = 0.0;
  constexpr int kCells = 1000;
  for (int i = 0; i < kCells; ++i) {
    const double rho = (i + 0.5) / kCells;
    for (int j = 0; j < kCells; ++j) {
      const double phi = (j + 0.5) * 2.0 * kPi / kCells;
      const double d2 = std::pow(rho * std::cos(phi) - b0, 2) + std::pow(rho * std::sin(phi), 2);
      expected += kT / (kPi * kSigma * kSigma) * std::exp(-d2 / (kSigma * kSigma)) * rho;
    }
  }
  expected *= (1.0 / kCells) * (2.0 * kPi / kCells);
  REQUIRE(expected < 0.9 * kT * -std::expm1(-1.0 / (kSigma * kSigma)));  // the circle cuts f
  SurfaceScatter sc;
  sc.reflect = rtt::model::GaussScatter{kT, kSigma};
  const CompiledSystem system = compiled(scattering_mirror(sc));
  const Scene scene = Scene::build(system);
  Source s = beam(kN);
  s.pose = tilted_about_x(60.0);
  const std::vector<Source> src{s};
  TraceOptions o;
  o.seed = 3;
  o.splitting = Splitting::Full;
  const NonseqResult r = trace(system, scene, src, {}, o);
  check_closed(r);
  const double got = r.balance[0].scattered[face_of(scene, FaceKind::Mirror)];
  CHECK(std::abs(got - expected) < 1e-5 * expected);
}

TEST_CASE("ADR 0060, point 2: in transmission beta_0 is the refracted direction",
          "[nonseq][scatter][acceptance]") {
  // A beam at 60 deg on the front of a plate of CONST:1.5 with a Gauss transmit model; the back
  // and the rim absorb, so only the first refraction scatters. Its weight is the Fresnel
  // transmittance T for unpolarized light, T = 1 - (r_s^2 + r_p^2) / 2 with r_s = (n0 cos i -
  // n cos t) / (n0 cos i + n cos t), r_p = (n cos i - n0 cos t) / (n cos i + n0 cos t) (Byrnes,
  // arXiv:1603.02720v5, Eqs. (1)-(6)), n0 the index of the air around the plate, and the
  // scattered power T TIS(sin t), with sin t = n0 sin i / n in the medium behind (ADR 0060,
  // point 2), not TIS(sin i). Full splitting: exact up to the quadratures.
  constexpr double kT = 0.5;
  constexpr double kSigma = 0.3;
  System sys = lambert_plate(0.5);
  auto& plate = std::get<Element>(sys.root.children[0].value);
  SurfaceScatter sc;
  sc.transmit = rtt::model::GaussScatter{kT, kSigma};
  plate.surfaces[0].scatter = sc;
  plate.surfaces[1].interaction = rtt::model::Absorber{};
  const CompiledSystem system = compiled(sys);
  const auto& front_surface = system.surfaces()[0];
  REQUIRE(front_surface.id.str() == "P.S1");
  const double n0 = system.media()[front_surface.medium_front].index[0].real();
  const double n = system.media()[front_surface.medium_back].index[0].real();
  REQUIRE(n == 1.5);
  const double i = 60.0 * kPi / 180.0;
  const double t = std::asin(n0 * std::sin(i) / n);
  const double rs = (n0 * std::cos(i) - n * std::cos(t)) / (n0 * std::cos(i) + n * std::cos(t));
  const double rp = (n * std::cos(i) - n0 * std::cos(t)) / (n * std::cos(i) + n0 * std::cos(t));
  const double transmittance = 1.0 - 0.5 * (rs * rs + rp * rp);
  const auto tis = [&](double b0) {
    double sum = 0.0;
    constexpr int kCells = 1000;
    for (int a = 0; a < kCells; ++a) {
      const double rho = (a + 0.5) / kCells;
      for (int c = 0; c < kCells; ++c) {
        const double phi = (c + 0.5) * 2.0 * kPi / kCells;
        const double d2 = std::pow(rho * std::cos(phi) - b0, 2) + std::pow(rho * std::sin(phi), 2);
        sum += kT / (kPi * kSigma * kSigma) * std::exp(-d2 / (kSigma * kSigma)) * rho;
      }
    }
    return sum * (1.0 / kCells) * (2.0 * kPi / kCells);
  };
  const double expected = transmittance * tis(std::sin(t));
  REQUIRE(std::abs(tis(std::sin(i)) - tis(std::sin(t))) > 0.05);  // the two differ clearly
  SceneOptions so;
  so.absorbing_rims = {0};  // element P
  const Scene scene = Scene::build(system, so);
  Source s = beam(200);
  s.pose = tilted_about_x(60.0);
  const std::vector<Source> src{s};
  TraceOptions o;
  o.splitting = Splitting::Full;
  const NonseqResult r = trace(system, scene, src, {}, o);
  check_closed(r);
  std::uint32_t front = kNoFace;
  for (std::uint32_t f = 0; f < scene.faces().size(); ++f) {
    const Face& face = scene.faces()[f];
    if (face.kind == FaceKind::Body && face.system_surface == 0) front = f;
  }
  REQUIRE(front != kNoFace);
  CHECK(std::abs(r.balance[0].scattered[front] - expected) < 1e-5 * expected);
}

namespace {

/// The Lambert mirror with a small detector D (4 mm x 4 mm) off axis at (15, 0, -10), facing the
/// mirror; the specular beam returns along -z and misses it.
System mirror_with_detector(const SurfaceScatter& sc) {
  System s = scattering_mirror(sc);
  Surface image;
  image.id = SurfaceId("D.S");
  image.aperture = RectangularAperture{2.0, 2.0};
  Pose pose;
  pose.position = {15.0, 0.0, -10.0};
  s.root.children.push_back(Node{Element{"D", ElementKind::Detector, pose, std::nullopt, {image}}});
  return s;
}

/// Total power on the irradiance detectors of a run with record_hits and its variance as a sum
/// over N independent start rays: N Var(X), X the power one start ray brings.
struct Estimate {
  double power = 0.0;
  double variance = 0.0;
};

Estimate detector_estimate(const NonseqResult& r, std::uint64_t n) {
  std::map<std::uint64_t, double> per_ray;
  for (const DetectorHit& h : r.hits) per_ray[h.index] += h.power;
  double s1 = 0.0;
  double s2 = 0.0;
  for (const auto& [index, x] : per_ray) {
    s1 += x;
    s2 += x * x;
  }
  const double mean = s1 / static_cast<double>(n);
  return {s1, static_cast<double>(n) * (s2 / static_cast<double>(n) - mean * mean)};
}

}  // namespace

TEST_CASE("ADR 0060, case 6: the target aid does not change the expected value",
          "[nonseq][scatter][acceptance]") {
  // Lambert rho = 0.5 at the mirror; the power on the small detector D with Monte Carlo, without
  // target, with a sphere about D and with the element D as target (q = 0.5), and with full
  // splitting (4 samples) and the sphere: all agree within 4 sigma of their difference, and the
  // target aid lowers the variance. Each run closes its balance with the track Balance::target
  // (decision 6 on #459). Different seeds, so that the runs are independent.
  const auto run = [&](const SurfaceScatter& sc, Splitting splitting, std::uint64_t n,
                       std::uint64_t seed) {
    const CompiledSystem system = compiled(mirror_with_detector(sc));
    const Scene scene = Scene::build(system);
    std::uint32_t det = kNoFace;
    for (std::uint32_t f = 0; f < scene.faces().size(); ++f) {
      if (scene.faces()[f].kind == FaceKind::Detector) det = f;
    }
    const std::vector<Detector> dets{IrradianceDetector{det, 1, 1}};
    const std::vector<Source> src{beam(n)};
    TraceOptions o;
    o.splitting = splitting;
    o.scatter_rays = 4;
    o.seed = seed;
    o.record_hits = true;
    const NonseqResult r = trace(system, scene, src, dets, o);
    check_closed(r);
    return std::pair{detector_estimate(r, n), r.balance[0].target};
  };
  const SurfaceScatter plain = lambert_reflect(0.5);
  SurfaceScatter sphere = plain;
  sphere.target = rtt::model::ScatterTargetSphere{{15.0, 0.0, -10.0}, 2.9};
  sphere.q = 0.5;
  SurfaceScatter element = plain;
  element.target = rtt::model::ScatterTargetElement{"D"};
  const auto [a, ta] = run(plain, Splitting::MonteCarlo, 100000, 4);
  const auto [b, tb] = run(sphere, Splitting::MonteCarlo, 30000, 41);
  const auto [c, tc] = run(element, Splitting::MonteCarlo, 30000, 42);
  const auto [d, td] = run(sphere, Splitting::Full, 10000, 43);
  CHECK(a.power > 0.0);  // guard: D is reached without the aid
  CHECK(ta == 0.0);
  CHECK(tb != 0.0);  // the MIS weights differ from the nominal ones
  CHECK(tc != 0.0);
  CHECK(std::abs(a.power - b.power) < 4.0 * std::sqrt(a.variance + b.variance));
  CHECK(std::abs(a.power - c.power) < 4.0 * std::sqrt(a.variance + c.variance));
  CHECK(std::abs(a.power - d.power) < 4.0 * std::sqrt(a.variance + d.variance));
  CHECK(td != 0.0);
  // the aid sends more samples to D: a smaller variance per start ray (30000 against 100000)
  CHECK(b.variance / 30000.0 < 0.5 * a.variance / 100000.0);
}

TEST_CASE("ADR 0060, case 6: the track target has the mean 0 over the whole hemisphere",
          "[nonseq][scatter][acceptance]") {
  // E[nominal - MIS weight] = 0 (PBRT 4ed, Eq. (2.16) is unbiased): the mean of Balance::target
  // over 16 independent runs (seeds) is 0 within 4 sigma of the mean. This checks the MIS weight
  // for every direction, not only those that reach a detector: Lambert, Gauss at 30 deg (f
  // depends on beta - beta_0) and a sphere that cuts the surface (cone directions behind it get
  // the weight 0), each with Monte Carlo.
  struct Case {
    const char* name;
    SurfaceScatter scatter;
    double tilt_deg;
  };
  SurfaceScatter lambert = lambert_reflect(0.5);
  lambert.target = rtt::model::ScatterTargetSphere{{15.0, 0.0, -10.0}, 2.9};
  SurfaceScatter gauss;
  gauss.reflect = rtt::model::GaussScatter{0.5, 0.3};
  gauss.target = lambert.target;
  SurfaceScatter cutting = lambert_reflect(0.5);
  cutting.target = rtt::model::ScatterTargetSphere{{5.0, 0.0, 10.0}, 3.0};
  for (const Case& c :
       {Case{"lambert", lambert, 0.0}, Case{"gauss", gauss, 30.0}, Case{"cutting", cutting, 0.0}}) {
    INFO(c.name);
    const CompiledSystem system = compiled(scattering_mirror(c.scatter));
    const Scene scene = Scene::build(system);
    Source s = beam(2000);
    s.pose = tilted_about_x(c.tilt_deg);
    const std::vector<Source> src{s};
    constexpr int kRuns = 16;
    double m1 = 0.0;
    double m2 = 0.0;
    double escaped = 0.0;
    for (int k = 0; k < kRuns; ++k) {
      TraceOptions o;
      o.seed = 1000 + static_cast<std::uint64_t>(k);
      const NonseqResult r = trace(system, scene, src, {}, o);
      check_closed(r);
      const double t = r.balance[0].target;
      m1 += t;
      m2 += t * t;
      escaped += r.balance[0].escaped;
    }
    const double mean = m1 / kRuns;
    const double sd = std::sqrt((m2 / kRuns - mean * mean) / (kRuns - 1));
    CHECK(sd > 0.0);  // guard: the MIS weights vary
    CHECK(std::abs(mean) < 4.0 * sd);
    CHECK(escaped > 0.0);
  }
}

TEST_CASE("target aid: an element target needs a face with a finite box", "[nonseq][scatter]") {
  // A detector without aperture is an unbounded plane: its box is not finite, so it cannot be a
  // target (std::invalid_argument at the start of the run).
  SurfaceScatter sc = lambert_reflect(0.5);
  sc.target = rtt::model::ScatterTargetElement{"image"};
  System sys = scattering_mirror(sc);
  Surface image;
  image.id = SurfaceId("IMG");
  sys.root.children.push_back(
      Node{Element{"image", ElementKind::Detector, Pose::along_z(-50.0), std::nullopt, {image}}});
  const CompiledSystem system = compiled(sys);
  const std::vector<Source> src{beam(10)};
  CHECK_THROWS_AS(trace(system, Scene::build(system), src, {}), std::invalid_argument);
}

TEST_CASE("target aid: a hit inside the target sphere draws only from the model",
          "[nonseq][scatter]") {
  // Decision 7 on #459: inside the sphere q = 0, no number for the technique, weight w TIS, so
  // the run equals the run without target bit for bit.
  const auto run = [](const SurfaceScatter& sc) {
    const CompiledSystem system = compiled(scattering_mirror(sc));
    const Scene scene = Scene::build(system);
    const std::vector<Source> src{beam(5000)};
    const std::vector<Detector> dets{backward(9)};
    TraceOptions o;
    o.seed = 7;
    return trace(system, scene, src, dets, o);
  };
  SurfaceScatter inside = lambert_reflect(0.5);
  inside.target = rtt::model::ScatterTargetSphere{{0.0, 0.0, 10.0}, 5.0};
  const NonseqResult with = run(inside);
  const NonseqResult without = run(lambert_reflect(0.5));
  CHECK(rtt::io::to_result_json(with) == rtt::io::to_result_json(without));
  CHECK(with.balance[0].target == 0.0);
  CHECK(with.balance[0].scattered == without.balance[0].scattered);
}

TEST_CASE("ADR 0060, point 5: Russian roulette keeps the expected value and the balance",
          "[nonseq][scatter][acceptance]") {
  // The Lambert plate with full splitting and 4 samples: many weak branches. With the
  // threshold 0.05 the power on the detector agrees with the run without roulette within
  // 4 sigma; the balance closes with Balance::roulette, which is not 0.
  constexpr std::uint64_t kN = 1500;  // small for the sanitizer build (decision 8 on #459)
  const CompiledSystem system = compiled(lambert_plate(0.6));
  const Scene scene = Scene::build(system);
  const std::uint32_t det = face_of(scene, FaceKind::Detector);
  const std::vector<Detector> dets{IrradianceDetector{det, 1, 1}};
  const std::vector<Source> src{beam(kN)};
  const auto run = [&](std::optional<double> threshold) {
    TraceOptions o;
    o.splitting = Splitting::Full;
    o.scatter_rays = 4;
    o.seed = 5;
    o.record_hits = true;
    o.roulette_threshold = threshold;
    const NonseqResult r = trace(system, scene, src, dets, o);
    check_closed(r);
    return std::pair{detector_estimate(r, kN), r};
  };
  const auto [plain, r0] = run(std::nullopt);
  const auto [rr, r1] = run(0.05);
  CHECK(r0.balance[0].roulette == 0.0);
  CHECK(r1.balance[0].roulette != 0.0);
  CHECK(r1.events < r0.events);  // guard: the roulette ended branches
  CHECK(std::abs(plain.power - rr.power) < 4.0 * std::sqrt(plain.variance + rr.variance));
  // an invalid threshold is an error at the API boundary
  TraceOptions bad;
  bad.roulette_threshold = 0.0;
  CHECK_THROWS_AS(trace(system, scene, src, dets, bad), std::invalid_argument);
}

TEST_CASE("ADR 0060, case 7: target aid and roulette, closed and bitwise for 1, 2 and 8 threads",
          "[nonseq][scatter][acceptance]") {
  SurfaceScatter sc = lambert_reflect(0.5);
  sc.target = rtt::model::ScatterTargetElement{"D"};
  const CompiledSystem system = compiled(mirror_with_detector(sc));
  const Scene scene = Scene::build(system);
  for (const Splitting splitting : {Splitting::MonteCarlo, Splitting::Full}) {
    TraceOptions o;
    o.splitting = splitting;
    o.scatter_rays = 3;
    o.seed = 8;
    o.roulette_threshold = 0.3;
    const std::vector<Source> src{beam(8200)};  // three blocks of 4096
    const auto run = [&](int threads) {
      oneapi::tbb::task_arena arena(threads);
      return arena.execute([&] { return trace(system, scene, src, {}, o); });
    };
    const NonseqResult one = run(1);
    check_closed(one);
    CHECK(one.balance[0].target != 0.0);
    CHECK(one.balance[0].roulette != 0.0);
    const std::string text = rtt::io::to_result_json(one);
    for (const int threads : {2, 8}) {
      const NonseqResult other = run(threads);
      CHECK(rtt::io::to_result_json(other) == text);
      CHECK(other.balance[0].target == one.balance[0].target);
      CHECK(other.balance[0].roulette == one.balance[0].roulette);
      CHECK(other.balance[0].scattered == one.balance[0].scattered);
    }
  }
}

TEST_CASE("scatter: the section passes the roulette threshold to the run", "[nonseq][scatter]") {
  rtt::model::Nonsequential n;
  n.splitting = rtt::model::NonseqSplitting::Full;  // two branches of weight 0.5 per start ray
  n.roulette_threshold = 0.9;                       // both play
  rtt::model::NonseqSource s;
  s.name = "beam";
  s.kind = rtt::model::SourceKind::Collimated;
  s.shape = rtt::model::SourceCircle{1.0};
  s.power = 1.0;
  s.rays = 200;
  n.sources.push_back(s);
  const CompiledSystem system = compiled(lambert_mirror(0.5));
  const NonseqResult r = rtt::nonseq::trace(system, n);
  check_closed(r);
  CHECK(r.balance[0].roulette != 0.0);
}

TEST_CASE("Russian roulette: a killed branch ends as PathEnd::Roulette in the report",
          "[nonseq][scatter]") {
  // ADR 0060, point 7 (result format 0.1.30): with Monte Carlo and with full splitting the
  // killed branches end as ROULETTE, without a face, with the power they had before the
  // roulette; without roulette no path ends so.
  const CompiledSystem system = compiled(lambert_plate(0.6));
  const Scene scene = Scene::build(system);
  const std::vector<Source> src{beam(1000)};
  for (const Splitting splitting : {Splitting::MonteCarlo, Splitting::Full}) {
    INFO("splitting " << static_cast<int>(splitting));
    for (const bool on : {false, true}) {
      TraceOptions o;
      o.splitting = splitting;
      o.scatter_rays = 2;
      o.seed = 11;
      o.report_min_share = 0.0;
      // Monte Carlo keeps W = 1 in the lossless plate: a threshold above 1 makes it play
      if (on) o.roulette_threshold = splitting == Splitting::Full ? 0.05 : 1.5;
      const NonseqResult r = trace(system, scene, src, {}, o);
      REQUIRE(r.paths.size() == 1);
      double killed = 0.0;
      std::uint64_t rays = 0;
      for (const PathEndpoint& e : r.paths[0].endpoints) {
        if (e.end != PathEnd::Roulette) continue;
        CHECK(e.face == kNoFace);
        killed += e.power;
        rays += e.rays;
      }
      if (on) {
        CHECK(rays > 0);
        CHECK(killed > 0.0);
        // the balance books the killed power and the gain of the survivors with sign
        CHECK(r.balance[0].roulette < killed);
      } else {
        CHECK(rays == 0);
      }
    }
  }
}
