// Scattering in the volume of non-sequential bodies (ADR 0062, points 1 to 3 and 5; #494 PR 2):
// the sides of the scene, the free path and the Henyey-Greenstein direction in the tracer, the
// attenuation, the balance and the path report. Acceptance cases 1 to 5, 7 and 8 of point 5 (case
// 6, the mean cosine, is in test_volume.cpp).
//
// The glass of the slabs has the index of the surrounding vacuum (CONST:1 in VACUUM), so that no
// Fresnel loss, no refraction and no reflection act and every start ray is either unscattered or
// scattered in the volume. Statistics are binomial over the start rays (Monte Carlo: every start
// ray carries 1 / N of the power and ends in one cell), the tolerance 4 sigma.

#include <oneapi/tbb/task_arena.h>

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "rtt/compile/compiled_system.hpp"
#include "rtt/material/material.hpp"
#include "rtt/math/isometry.hpp"
#include "rtt/model/model.hpp"
#include "rtt/nonseq/scene.hpp"
#include "rtt/nonseq/setup.hpp"
#include "rtt/nonseq/source.hpp"
#include "rtt/nonseq/trace.hpp"
#include "rtt/trace/apply_event.hpp"
#include "test_support.hpp"

using rtt::compile::CompiledSystem;
using rtt::math::Isometry3;
using rtt::math::Mat3;
using rtt::math::Vec3;
using rtt::model::CircularAperture;
using rtt::model::Element;
using rtt::model::ElementKind;
using rtt::model::HenyeyGreenstein;
using rtt::model::Node;
using rtt::model::Pose;
using rtt::model::RectangularAperture;
using rtt::model::Surface;
using rtt::model::SurfaceId;
using rtt::model::System;
using rtt::model::VolumeScatter;
using namespace rtt::nonseq;

namespace {

constexpr double kPi = std::numbers::pi;

CompiledSystem compiled(const System& s) {
  const rtt::material::MaterialLibrary lib;
  return rtt::compile::compile(s, lib);
}

/// A plate `material` of the given thickness from z = 5, radius `radius` (mm), in VACUUM; with a
/// detector (half width 1000 mm) at `detector_z`, or without one, so that every escaping ray is
/// Missed and counted by the far field.
System slab(double thickness,
            double radius,
            const std::string& material,
            std::optional<double> detector_z) {
  System s = rtt::model::test::make_singlet();
  s.environment.medium = "VACUUM";
  s.root.children.clear();
  Surface a;
  a.id = SurfaceId("P.S1");
  a.aperture = CircularAperture{radius, 0.0};
  Surface b = a;
  b.id = SurfaceId("P.S2");
  b.pose = Pose::along_z(thickness);
  s.root.children.push_back(
      Node{Element{"P", ElementKind::Plate, Pose::along_z(5.0), material, {a, b}}});
  if (detector_z) {
    Surface image;
    image.id = SurfaceId("IMG");
    image.aperture = RectangularAperture{1000.0, 1000.0};
    s.root.children.push_back(Node{Element{
        "image", ElementKind::Detector, Pose::along_z(*detector_z), std::nullopt, {image}}});
  }
  return s;
}

std::uint32_t element_index(const CompiledSystem& system, const std::string& name) {
  for (std::uint32_t e = 0; e < system.elements().size(); ++e) {
    if (system.elements()[e].name == name) return e;
  }
  throw std::runtime_error("no element " + name);
}

/// Scene options with the volume scattering of element `name`.
SceneOptions scattering(const CompiledSystem& system,
                        const std::string& name,
                        double mu_s,
                        double g) {
  SceneOptions o;
  o.volume_scatters.push_back(
      {element_index(system, name), VolumeScatter{mu_s, HenyeyGreenstein{g}}});
  return o;
}

/// Collimated beam along +z from a disc of radius 1 mm at the position `z` (before every face when
/// z = -1), 1 W, n random start rays.
Source beam(std::uint64_t n, double z = -1.0) {
  Source s;
  s.emitter = CollimatedEmitter{Disc{1.0}};
  s.pose = Isometry3(Mat3::Identity(), Vec3(0.0, 0.0, z));
  s.power = 1.0;
  s.rays = n;
  return s;
}

/// The same beam running along -z: the half turn about x.
Source beam_down(std::uint64_t n, double z) {
  Source s = beam(n, z);
  Mat3 turn = Mat3::Identity();
  turn(1, 1) = -1.0;
  turn(2, 2) = -1.0;
  s.pose = Isometry3(turn, Vec3(0.0, 0.0, z));
  return s;
}

bool has_volume_step(const RayPath& p) {
  return std::any_of(p.steps.begin(), p.steps.end(), [](const PathStep& s) { return s.volume; });
}

/// Rays and power of the paths that ended at a detector, without and with a volume step.
struct Detected {
  std::uint64_t plain_rays = 0;
  std::uint64_t volume_rays = 0;
  double plain_power = 0.0;
};

Detected detected(const NonseqResult& r) {
  Detected d;
  for (const PathEndpoint& e : r.paths[0].endpoints) {
    if (e.end != PathEnd::Detected) continue;
    for (const RayPath& p : e.paths) {
      if (has_volume_step(p)) {
        d.volume_rays += p.rays;
      } else {
        d.plain_rays += p.rays;
        d.plain_power += p.power;
      }
    }
  }
  return d;
}

TraceOptions all_paths(std::uint64_t seed) {
  TraceOptions o;
  o.seed = seed;
  o.report_min_share = 0.0;
  return o;
}

void check_closed(const NonseqResult& r) {
  REQUIRE_FALSE(r.balance.empty());
  for (const Balance& b : r.balance) {
    CHECK(std::abs(b.sinks() - b.source) <= 1e-12 * (1.0 + b.source));
  }
}

/// The result of one run of `system` with the volume scattering `mu_s`, `g` of the plate P, the
/// sources and the options, no extra detectors.
NonseqResult run(const CompiledSystem& system,
                 const Scene& scene,
                 std::vector<Source> sources,
                 const TraceOptions& options,
                 std::vector<Detector> detectors = {}) {
  return trace(system, scene, sources, detectors, options);
}

double binomial_sigma(double p, std::uint64_t n) {
  return std::sqrt(p * (1.0 - p) / static_cast<double>(n));
}

}  // namespace

TEST_CASE("volume scene: the faces know the side of the scattering body",
          "[nonseq][volume][scene]") {
  // ADR 0062, point 2: a Plate is a body between its two surfaces; surface 1 (normal +z) has the
  // glass on its +z side, surface 2 on its -z side, the mantle on its negative side; the front
  // medium has none.
  const CompiledSystem system = compiled(slab(2.0, 10.0, "CONST:1.5", 40.0));
  const Scene scene = Scene::build(system, scattering(system, "P", 0.3, 0.0));
  REQUIRE(scene.volume_bodies().size() == 1);
  CHECK(scene.volume_bodies()[0].name == "P");
  CHECK(scene.volume_bodies()[0].scatter.mu_s == 0.3);
  const auto hit = [&](const Vec3& pos, const Vec3& dir) {
    rtt::trace::RayState r;
    r.pos = pos;
    r.dir = dir.normalized();
    return scene.closest_hit(r);
  };
  // from the front onto surface 1: in vacuum, no scattering body
  SceneHit h = hit(Vec3(0.0, 0.0, 0.0), Vec3::UnitZ());
  REQUIRE(h.status == rtt::geom::HitStatus::Hit);
  CHECK(h.volume_before == kNoFace);
  // inside, onto surface 2 (z = 7) running +z, onto surface 1 (z = 5) running -z, onto the mantle
  h = hit(Vec3(0.0, 0.0, 6.0), Vec3::UnitZ());
  CHECK(h.volume_before == 0);
  h = hit(Vec3(0.0, 0.0, 6.0), -Vec3::UnitZ());
  CHECK(h.volume_before == 0);
  h = hit(Vec3(0.0, 0.0, 6.0), Vec3::UnitX());
  REQUIRE(h.status == rtt::geom::HitStatus::Hit);
  CHECK(scene.faces()[h.face].kind == FaceKind::Mantle);
  CHECK(h.volume_before == 0);
  // from behind onto surface 2 running -z: vacuum again
  h = hit(Vec3(0.0, 0.0, 30.0), -Vec3::UnitZ());
  CHECK(scene.faces()[h.face].kind == FaceKind::Body);
  CHECK(h.volume_before == kNoFace);
  // the detector has no side
  for (const Face& f : scene.faces()) {
    if (f.kind == FaceKind::Detector) {
      CHECK(f.volume_positive == kNoFace);
      CHECK(f.volume_negative == kNoFace);
    }
  }
  // without the option the scene has no scattering body
  const Scene plain = Scene::build(system);
  CHECK(plain.volume_bodies().empty());
  rtt::trace::RayState inside;
  inside.pos = Vec3(0.0, 0.0, 6.0);
  inside.dir = Vec3::UnitZ();
  CHECK(plain.closest_hit(inside).volume_before == kNoFace);
}

TEST_CASE("volume scene: a cemented surface has the body on both sides",
          "[nonseq][volume][scene]") {
  System s = slab(2.0, 10.0, "CONST:1.5", std::nullopt);
  Element& p = std::get<Element>(s.root.children[0].value);
  Surface s3 = p.surfaces[1];
  s3.id = SurfaceId("P.S3");
  s3.pose = Pose::along_z(3.5);
  p.surfaces.push_back(s3);
  p.material.reset();
  p.segment_materials = {"CONST:1.5", "CONST:1.7"};
  const CompiledSystem system = compiled(s);
  const Scene scene = Scene::build(system, scattering(system, "P", 0.3, 0.0));
  // faces in the order of the surfaces: S1, S2 (the cemented one), S3
  const Face& cemented = scene.faces()[1];
  REQUIRE(cemented.kind == FaceKind::Body);
  CHECK(cemented.volume_negative == 0);
  CHECK(cemented.volume_positive == 0);
  CHECK(scene.faces()[0].volume_positive == 0);  // the front of segment 0: the glass is on +z
  CHECK(scene.faces()[0].volume_negative == kNoFace);
  CHECK(scene.faces()[2].volume_negative == 0);  // the back of segment 1: the glass is on -z
  CHECK(scene.faces()[2].volume_positive == kNoFace);
}

TEST_CASE("volume scene: a mesh body scatters inside and not outside", "[nonseq][volume][scene]") {
  // The negative side of a mesh triangle is the material (ADR 0061, point 5; ADR 0062, point 2).
  // Bodies of elements come first in Scene::volume_bodies(), the meshes after them.
  const CompiledSystem system = compiled(slab(2.0, 10.0, "CONST:1.5", std::nullopt));
  SceneMesh m;
  m.name = "cube";
  const Vec3 lo(-1.0, -1.0, 20.0);
  const Vec3 hi(1.0, 1.0, 22.0);
  for (int k = 0; k < 8; ++k) {
    m.mesh.nodes.emplace_back((k & 1) != 0 ? hi.x() : lo.x(), (k & 2) != 0 ? hi.y() : lo.y(),
                              (k & 4) != 0 ? hi.z() : lo.z());
  }
  const std::array<std::array<std::uint32_t, 4>, 6> quads{
      {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}}};
  for (const auto& q : quads) {
    m.mesh.triangles.push_back({q[0], q[1], q[2]});
    m.mesh.triangles.push_back({q[0], q[2], q[3]});
  }
  m.medium = system.elements()[0].media[0];
  m.volume_scatter = VolumeScatter{0.7, HenyeyGreenstein{-0.2}};
  SceneOptions o = scattering(system, "P", 0.3, 0.0);
  o.meshes.push_back(m);
  const Scene scene = Scene::build(system, o);
  REQUIRE(scene.volume_bodies().size() == 2);
  CHECK(scene.volume_bodies()[0].name == "P");
  CHECK(scene.volume_bodies()[1].name == "cube");
  CHECK(scene.volume_bodies()[1].scatter.mu_s == 0.7);
  const auto hit = [&](const Vec3& pos, const Vec3& dir) {
    rtt::trace::RayState r;
    r.pos = pos;
    r.dir = dir.normalized();
    return scene.closest_hit(r);
  };
  SceneHit h = hit(Vec3(0.0, 0.0, 10.0), Vec3::UnitZ());  // from outside
  REQUIRE(h.status == rtt::geom::HitStatus::Hit);
  CHECK(scene.faces()[h.face].kind == FaceKind::Mesh);
  CHECK(h.volume_before == kNoFace);
  h = hit(Vec3(0.0, 0.0, 21.0), Vec3(0.3, 0.2, 1.0));  // from inside
  REQUIRE(h.status == rtt::geom::HitStatus::Hit);
  CHECK(scene.faces()[h.face].kind == FaceKind::Mesh);
  CHECK(h.volume_before == 1);
  // a mesh without the entry does not scatter
  m.volume_scatter.reset();
  SceneOptions plain;
  plain.meshes.push_back(m);
  CHECK(Scene::build(system, plain).volume_bodies().empty());
}

TEST_CASE("volume scene: Scene::build rejects invalid volume scattering",
          "[nonseq][volume][scene]") {
  const CompiledSystem system = compiled(slab(2.0, 10.0, "CONST:1.5", 40.0));
  const auto build = [&](SceneOptions o) { return Scene::build(system, o); };
  const std::uint32_t p = element_index(system, "P");
  const auto with = [&](std::uint32_t element, double mu_s, double g) {
    SceneOptions o;
    o.volume_scatters.push_back({element, VolumeScatter{mu_s, HenyeyGreenstein{g}}});
    return o;
  };
  CHECK_NOTHROW(build(with(p, 0.3, 0.9)));
  CHECK_THROWS_AS(build(with(99, 0.3, 0.0)), std::invalid_argument);  // index out of range
  CHECK_THROWS_AS(build(with(element_index(system, "image"), 0.3, 0.0)),
                  std::invalid_argument);  // not a body
  for (const double mu_s : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                            std::numeric_limits<double>::quiet_NaN()}) {
    CHECK_THROWS_AS(build(with(p, mu_s, 0.0)), std::invalid_argument);
  }
  for (const double g : {1.0, -1.0, 1.5, std::numeric_limits<double>::quiet_NaN()}) {
    CHECK_THROWS_AS(build(with(p, 0.3, g)), std::invalid_argument);
  }
  SceneOptions twice = with(p, 0.3, 0.0);
  twice.volume_scatters.push_back({p, VolumeScatter{0.4, HenyeyGreenstein{0.1}}});
  CHECK_THROWS_AS(build(twice), std::invalid_argument);  // an element listed twice
  // a crystal body does not scatter (ADR 0062, point 1; validate: volume_scatter_crystal)
  System s = slab(2.0, 10.0, "CONST:1.5", 40.0);
  Element& el = std::get<Element>(s.root.children[0].value);
  el.material.reset();
  el.crystal = rtt::model::CrystalMaterial{"CONST:1.6584", "CONST:1.4864"};
  el.optic_axis = std::array<double, 3>{1.0, 0.0, 1.0};
  // compile rejects an automatic path through a crystal; the scene does not use the paths
  s.paths = {{"det", false, {{SurfaceId("IMG"), rtt::model::EventKind::Transmit}}}};
  const CompiledSystem crystal = compiled(s);
  SceneOptions o;
  o.volume_scatters.push_back({0, VolumeScatter{0.3, HenyeyGreenstein{0.0}}});
  CHECK_THROWS_AS(Scene::build(crystal, o), std::invalid_argument);
  // a mesh with invalid scattering
  SceneMesh m;
  m.name = "cube";
  m.mesh.nodes = {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1)};
  m.mesh.triangles = {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}};
  m.medium = system.elements()[0].media[0];
  m.volume_scatter = VolumeScatter{0.0, HenyeyGreenstein{0.0}};
  SceneOptions mo;
  mo.meshes.push_back(m);
  CHECK_THROWS_AS(build(mo), std::invalid_argument);
}

TEST_CASE("ADR 0062, case 1: the unscattered fraction of a slab is exp(-mu_s d)",
          "[nonseq][volume][acceptance]") {
  // Glass of the index of the vacuum, no absorption, normal incidence: [MCML] Eq. (3.7), the
  // fraction of start rays without an event on the length d is exp(-mu_s d) = exp(-0.8); the
  // number of such rays is binomial, sigma = sqrt(p (1 - p) / N), 4 sigma allowed. Their path in
  // the report has no volume step; every ray ends at the detector or escapes sideways.
  constexpr double kMuS = 0.4;
  constexpr double kD = 2.0;
  constexpr std::uint64_t kN = 20000;
  const CompiledSystem system = compiled(slab(kD, 1000.0, "CONST:1", 40.0));
  const Scene scene = Scene::build(system, scattering(system, "P", kMuS, 0.5));
  const NonseqResult r = run(system, scene, {beam(kN)}, all_paths(494));
  check_closed(r);
  const Detected d = detected(r);
  const double p = std::exp(-kMuS * kD);
  CHECK(std::abs(static_cast<double>(d.plain_rays) / kN - p) < 4.0 * binomial_sigma(p, kN));
  CHECK(d.volume_rays > 0);  // guard: the others were scattered and still arrive
  CHECK(std::abs(d.plain_power - p * 1.0) < 4.0 * binomial_sigma(p, kN));
  const Balance& b = r.balance[0];
  REQUIRE(b.volume_scattered.size() == 1);
  CHECK(b.volume_scattered[0] > 0.0);
  CHECK(std::abs(b.volume) < 1e-12);  // no absorption
}

TEST_CASE("ADR 0062, case 3: absorption and scattering attenuate independently",
          "[nonseq][volume][acceptance]") {
  // The complex index n + i kappa gives mu_a = 4 pi kappa / lambda (Byrnes, Eqs. (1), (2), as in
  // move_to_hit); the unscattered rays keep the weight exp(-mu_a d), so their power is
  // exp(-(mu_a + mu_s) d) (ADR 0062, "Hergeleitet": getrennte Absorption).
  constexpr double kMuS = 0.3;
  constexpr double kD = 2.0;
  constexpr double kKappa = 2e-5;
  constexpr double kLambdaMm = 0.5876e-3;
  constexpr std::uint64_t kN = 20000;
  const double mu_a = 4.0 * kPi * kKappa / kLambdaMm;
  const CompiledSystem system = compiled(slab(kD, 1000.0, "CONST:1,2e-5", 40.0));
  const Scene scene = Scene::build(system, scattering(system, "P", kMuS, -0.4));
  const NonseqResult r = run(system, scene, {beam(kN)}, all_paths(3));
  check_closed(r);
  const Detected d = detected(r);
  const double p_plain = std::exp(-kMuS * kD);
  const double w = std::exp(-mu_a * kD);
  // each unscattered ray carries the weight w up to the Fresnel loss of 1e-10 at the interfaces
  CHECK(std::abs(d.plain_power - p_plain * w) < 4.0 * binomial_sigma(p_plain, kN) * w + 1e-9);
  CHECK(r.balance[0].volume > 0.0);  // guard: the absorption acts
  // the counts of unscattered rays do not depend on kappa
  CHECK(std::abs(static_cast<double>(d.plain_rays) / kN - p_plain) <
        4.0 * binomial_sigma(p_plain, kN));
}

TEST_CASE("ADR 0062, case 4: two cemented scattering segments", "[nonseq][volume][acceptance]") {
  // Two segments of the same index, both scattering: the free path is drawn again at the cemented
  // surface, which is the same as carrying the rest ([MCML] Eqs. (3.11)-(3.13), memorylessness),
  // so the unscattered fraction is exp(-mu_s (d1 + d2)).
  constexpr double kMuS = 0.5;
  constexpr double kD1 = 0.8;
  constexpr double kD2 = 1.4;
  constexpr std::uint64_t kN = 20000;
  System s = slab(kD1, 1000.0, "CONST:1", 40.0);
  Element& p = std::get<Element>(s.root.children[0].value);
  Surface s3 = p.surfaces[1];
  s3.id = SurfaceId("P.S3");
  s3.pose = Pose::along_z(kD1 + kD2);
  p.surfaces.push_back(s3);
  p.material.reset();
  p.segment_materials = {"CONST:1", "CONST:1.0"};
  const CompiledSystem system = compiled(s);
  const Scene scene = Scene::build(system, scattering(system, "P", kMuS, 0.3));
  const NonseqResult r = run(system, scene, {beam(kN)}, all_paths(4));
  check_closed(r);
  const Detected d = detected(r);
  const double pr = std::exp(-kMuS * (kD1 + kD2));
  CHECK(std::abs(static_cast<double>(d.plain_rays) / kN - pr) < 4.0 * binomial_sigma(pr, kN));
  // guard: scattering in both segments (a single draw over d1 only would give exp(-mu_s d1))
  CHECK(std::abs(static_cast<double>(d.plain_rays) / kN - std::exp(-kMuS * kD1)) > 0.1);
}

TEST_CASE("ADR 0062, case 5: running in -z and starting inside the body",
          "[nonseq][volume][acceptance]") {
  // The sides of the first face of a plate depend on the running direction and on the start
  // (ADR 0062, point 2): a beam from +z onto surface 2, and sources inside the glass running +z
  // and -z with the half thickness to go. Each unscattered fraction is exp(-mu_s l).
  constexpr double kMuS = 0.4;
  constexpr double kD = 2.0;
  constexpr std::uint64_t kN = 20000;
  // detectors on both sides: z = 40 and z = -20
  System s = slab(kD, 1000.0, "CONST:1", 40.0);
  Surface behind;
  behind.id = SurfaceId("BACK");
  behind.aperture = RectangularAperture{1000.0, 1000.0};
  s.root.children.push_back(
      Node{Element{"back", ElementKind::Detector, Pose::along_z(-20.0), std::nullopt, {behind}}});
  const CompiledSystem system = compiled(s);
  const Scene scene = Scene::build(system, scattering(system, "P", kMuS, 0.0));
  const auto plain_fraction = [&](const Source& src, std::uint64_t seed) {
    const NonseqResult r = run(system, scene, {src}, all_paths(seed));
    check_closed(r);
    return static_cast<double>(detected(r).plain_rays) / kN;
  };
  // the same start rays run the same free paths whatever the direction: exp(-mu_s d) from either
  // side, and exp(-mu_s d / 2) from the middle of the plate in either direction
  const double full = std::exp(-kMuS * kD);
  const double half = std::exp(-kMuS * kD / 2.0);
  CHECK(std::abs(plain_fraction(beam_down(kN, 30.0), 51) - full) < 4.0 * binomial_sigma(full, kN));
  CHECK(std::abs(plain_fraction(beam(kN, 6.0), 52) - half) < 4.0 * binomial_sigma(half, kN));
  CHECK(std::abs(plain_fraction(beam_down(kN, 6.0), 53) - half) < 4.0 * binomial_sigma(half, kN));
  // guard: the source in the middle does not see the whole thickness
  CHECK(std::abs(half - full) > 0.1);
}

namespace {

/// Henyey-Greenstein density of cos(theta), [MCML] Eq. (3.18): (1 - g^2) / (2 (1 + g^2 - 2 g
/// mu)^(3/2)).
double hg_density(double g, double mu) {
  return (1.0 - g * g) / (2.0 * std::pow(1.0 + g * g - 2.0 * g * mu, 1.5));
}

/// F(mu) of a slab of optical thickness a = mu_s d at normal incidence (ADR 0062, "Hergeleitet"):
/// the probability density, per unit p_Omega, of exactly one event followed by an unobstructed
/// exit in the direction cos(theta) = mu, integrated over the depth with [MCML] Eq. (3.7) before
/// and after the event. Forward (mu > 0): mu / (1 - mu) (exp(-a) - exp(-a / mu)), with the limit
/// a exp(-a) at mu = 1 (the form of the ADR has the opposite sign in the prefactor, a typo that
/// the Nachtrag of the ADR corrects); backward: |mu| / (1 + |mu|) (1 - exp(-a (1 + 1 / |mu|))).
double slab_single(double a, double mu) {
  if (mu > 0.0) {
    if (1.0 - mu < 1e-12) return a * std::exp(-a);
    return mu * std::exp(-a) * (-std::expm1(-a * (1.0 - mu) / mu)) / (1.0 - mu);
  }
  const double m = -mu;
  if (m < 1e-12) return 0.0;
  return m / (1.0 + m) * (-std::expm1(-a * (1.0 + 1.0 / m)));
}

/// Integral of f over [lo, hi] by Simpson's rule with n (even) intervals; f is smooth on the
/// ranges used, so the error is far below the statistical tolerance.
template <typename F>
double simpson(F f, double lo, double hi, int n = 400) {
  const double h = (hi - lo) / n;
  double s = f(lo) + f(hi);
  for (int k = 1; k < n; ++k) s += f(lo + k * h) * (k % 2 == 0 ? 2.0 : 4.0);
  return s * h / 3.0;
}

}  // namespace

TEST_CASE("ADR 0062, case 2: single scattering of a thin slab follows P0 p_Omega F",
          "[nonseq][volume][acceptance]") {
  // A thin plate (d = 1 mm, R = 4 mm) in vacuum, a beam of radius 1 mm at normal incidence, the
  // far field of the escaping rays (every cell 10 deg wide in theta, theta from +z). The power per
  // solid angle after exactly one event is P0 p_Omega(theta) F(mu) (ADR 0062, "Hergeleitet"); a
  // cell receives P0 times the integral of p(mu) F(mu) over its range of mu = cos(theta)
  // (dOmega = 2 pi dmu, p_Omega = p / (2 pi)). Two groups of cells with |mu| >= 1/2 are
  // compared, 10 to 60 deg ("forward") and 120 to 180 deg ("backward"); the cell about theta = 0
  // holds the direct beam, and the rings about 90 deg run long to the mantle.
  //
  // Tolerance: the measured power is the single-scatter power plus that of rays with two or more
  // events, which lies between 0 and eps. eps bounds it: the first event has the probability at
  // most mu_s d, a ray scattered into mu has at most the path min(d / |mu|, L_max) left in the
  // plate (L_max = sqrt((2R)^2 + d^2) the longest chord), so a second event has at most the
  // probability mu_s E, E the Henyey-Greenstein mean of min(d / |mu|, L_max); every ray with two
  // events is counted by at most one cell. Statistics: the group count is binomial.
  constexpr double kMuS = 0.02;
  constexpr double kD = 1.0;
  constexpr double kR = 4.0;
  constexpr std::uint64_t kN = 200000;
  constexpr std::uint32_t kRings = 18;
  const double a = kMuS * kD;
  const double l_max = std::hypot(2.0 * kR, kD);
  const CompiledSystem system = compiled(slab(kD, kR, "CONST:1", std::nullopt));
  struct Group {
    std::size_t first;
    std::size_t last;  // inclusive
  };
  const std::array<Group, 2> groups{{{1, 5}, {12, 17}}};
  for (const double g : {0.5}) {
    INFO("g = " << g);
    const Scene scene = Scene::build(system, scattering(system, "P", kMuS, g));
    const std::vector<Detector> dets{
        IntensityDetector{Isometry3(Mat3::Identity(), Vec3::Zero()), kPi, kRings, 1}};
    TraceOptions o;
    o.seed = 20262;
    o.path_report = false;
    const NonseqResult r = run(system, scene, {beam(kN)}, o, dets);
    check_closed(r);
    const DetectorField& f = r.detectors[0];
    const double e_rem = simpson(
        [&](double mu) {
          return hg_density(g, mu) * std::min(kD / std::max(std::abs(mu), 1e-300), l_max);
        },
        -1.0, 1.0, 20000);
    const double eps = a * kMuS * e_rem;
    const double total = simpson([&](double mu) { return hg_density(g, mu) * slab_single(a, mu); },
                                 -1.0, 1.0, 20000);
    const auto ring_expected = [&](std::size_t ring) {
      const double mu_hi = std::cos(f.row_edges[ring]);
      const double mu_lo = std::cos(f.row_edges[ring + 1]);
      return simpson([&](double mu) { return hg_density(g, mu) * slab_single(a, mu); }, mu_lo,
                     mu_hi);
    };
    std::array<double, 2> measured{};
    std::array<double, 2> expected{};
    for (std::size_t k = 0; k < groups.size(); ++k) {
      for (std::size_t ring = groups[k].first; ring <= groups[k].last; ++ring) {
        measured[k] += f.value[ring] * f.cell_size[ring];
        expected[k] += ring_expected(ring);
      }
      const double sigma = binomial_sigma(expected[k], kN);
      INFO("group " << k << ": measured " << measured[k] << ", expected " << expected[k]
                    << ", sigma " << sigma << ", eps " << eps);
      CHECK(measured[k] >= expected[k] - 4.0 * sigma);
      CHECK(measured[k] <= expected[k] + 4.0 * sigma + eps);
      CHECK(measured[k] > 0.0);
    }
    // guard: the forward group is the sharp test (eps below a fifth of it), and the groups differ
    // as the anisotropy says (g > 0 scatters forward); a sign error of g would empty the forward
    // group
    CHECK(eps < 0.2 * expected[0]);
    CHECK(expected[0] > 3.0 * expected[1]);
    CHECK(total > 0.9 * a * std::exp(-a));  // sanity of the integrals: about mu_s d
    // The flux of the events: every ray with an event counts it, so the power scattered is at least
    // the probability 1 - exp(-a) of one event, and at most that times 1 + rho + rho^2 + ... with
    // rho = mu_s E the bound of a further event (geometric in expectation); the number of events
    // has a spread of at most 1.5 times the binomial one.
    const double p1 = -std::expm1(-a);
    const double flux = r.balance[0].volume_scattered[0];
    const double rho = kMuS * e_rem;
    CHECK(flux >= p1 - 4.0 * 1.5 * binomial_sigma(p1, kN));
    CHECK(flux <= p1 / (1.0 - rho) + 4.0 * 1.5 * binomial_sigma(p1, kN));
  }
}

TEST_CASE("ADR 0062, case 7: the balance closes with absorption, roulette and splitting",
          "[nonseq][volume][acceptance]") {
  // A Fresnel plate (n = 1.5, kappa = 1e-5) in vacuum with scattering: volume absorption, escape
  // and detection add up to the source power for Monte Carlo, for full splitting and with the
  // roulette; volume_scattered is a flux and not part of the sum.
  constexpr double kMuS = 0.8;
  const CompiledSystem system = compiled(slab(3.0, 6.0, "CONST:1.5,1e-5", 40.0));
  const Scene scene = Scene::build(system, scattering(system, "P", kMuS, 0.6));
  for (const Splitting splitting : {Splitting::MonteCarlo, Splitting::Full}) {
    for (const std::optional<double> roulette :
         {std::optional<double>{}, std::optional<double>{0.3}}) {
      INFO("splitting " << static_cast<int>(splitting) << ", roulette " << roulette.has_value());
      TraceOptions o;
      o.splitting = splitting;
      o.seed = 7;
      o.roulette_threshold = roulette;
      const std::uint64_t n = splitting == Splitting::Full ? 150 : 8000;
      const NonseqResult r = run(system, scene, {beam(n)}, o);
      check_closed(r);
      const Balance& b = r.balance[0];
      REQUIRE(b.volume_scattered.size() == 1);
      CHECK(b.volume_scattered[0] > 0.0);
      CHECK(b.volume > 0.0);
      CHECK(b.escaped + b.detected[3] > 0.0);
      CHECK(r.volume_bodies == std::vector<std::string>{"P"});
    }
  }
}

namespace {

/// Every number of a result that the thread count must not change.
bool same_result(const NonseqResult& x, const NonseqResult& y) {
  if (x.rays != y.rays || x.events != y.events || x.balance.size() != y.balance.size())
    return false;
  for (std::size_t k = 0; k < x.balance.size(); ++k) {
    const Balance& p = x.balance[k];
    const Balance& q = y.balance[k];
    if (p.source != q.source || p.volume != q.volume || p.escaped != q.escaped || p.cut != q.cut ||
        p.not_modelled != q.not_modelled || p.roulette != q.roulette || p.target != q.target ||
        p.detected != q.detected || p.absorbed != q.absorbed || p.passed != q.passed ||
        p.scattered != q.scattered || p.volume_scattered != q.volume_scattered) {
      return false;
    }
  }
  for (std::size_t d = 0; d < x.detectors.size(); ++d) {
    if (x.detectors[d].value != y.detectors[d].value ||
        x.detectors[d].hits != y.detectors[d].hits ||
        x.detectors[d].weights != y.detectors[d].weights) {
      return false;
    }
  }
  if (x.paths.size() != y.paths.size()) return false;
  for (std::size_t s = 0; s < x.paths.size(); ++s) {
    const auto& ex = x.paths[s].endpoints;
    const auto& ey = y.paths[s].endpoints;
    if (ex.size() != ey.size()) return false;
    for (std::size_t k = 0; k < ex.size(); ++k) {
      if (ex[k].end != ey[k].end || ex[k].face != ey[k].face || ex[k].power != ey[k].power ||
          ex[k].rays != ey[k].rays || ex[k].paths.size() != ey[k].paths.size()) {
        return false;
      }
      for (std::size_t j = 0; j < ex[k].paths.size(); ++j) {
        if (ex[k].paths[j].steps != ey[k].paths[j].steps ||
            ex[k].paths[j].power != ey[k].paths[j].power) {
          return false;
        }
      }
    }
  }
  return true;
}

}  // namespace

TEST_CASE("ADR 0062, case 8: the result is bitwise the same for 1, 2 and 8 threads",
          "[nonseq][volume][acceptance]") {
  const CompiledSystem system = compiled(slab(3.0, 6.0, "CONST:1.5,1e-5", 40.0));
  const Scene scene = Scene::build(system, scattering(system, "P", 0.8, 0.6));
  const std::vector<Detector> dets{
      IntensityDetector{Isometry3(Mat3::Identity(), Vec3::Zero()), kPi, 6, 3}};
  const auto at = [&](int threads) {
    oneapi::tbb::task_arena arena(threads);
    TraceOptions o;
    o.seed = 8;
    o.roulette_threshold = 0.4;
    NonseqResult out;
    arena.execute([&] { out = run(system, scene, {beam(2 * kNonseqBlockSize + 77)}, o, dets); });
    return out;
  };
  const NonseqResult one = at(1);
  REQUIRE(one.balance[0].volume_scattered[0] > 0.0);  // guard: it scatters
  CHECK(same_result(one, at(2)));
  CHECK(same_result(one, at(8)));
}

TEST_CASE("volume scattering: a run without it draws and counts as before", "[nonseq][volume]") {
  // ADR 0062, point 2 (Zufall): no volume scattering, no extra draw. Listing a body without the
  // option and passing no options give the same result, with an empty volume balance.
  const CompiledSystem system = compiled(slab(3.0, 6.0, "CONST:1.5", 40.0));
  const Scene plain = Scene::build(system);
  TraceOptions o;
  o.seed = 5;
  const NonseqResult r = run(system, plain, {beam(5000)}, o);
  CHECK(r.balance[0].volume_scattered.empty());
  CHECK(r.volume_bodies.empty());
  for (const RayPath& p : [&] {
         std::vector<RayPath> all;
         for (const PathEndpoint& e : r.paths[0].endpoints) {
           all.insert(all.end(), e.paths.begin(), e.paths.end());
         }
         return all;
       }()) {
    CHECK_FALSE(has_volume_step(p));
  }
  check_closed(r);
}

TEST_CASE("volume scattering: the report merges the events between two faces into one step",
          "[nonseq][volume]") {
  // ADR 0062, point 3: a volume step has no face and the number of events does not matter, so a
  // diffuser does not split into very many paths.
  const CompiledSystem system = compiled(slab(2.0, 1000.0, "CONST:1", 40.0));
  const Scene scene = Scene::build(system, scattering(system, "P", 3.0, 0.0));  // many events
  const NonseqResult r = run(system, scene, {beam(4000)}, all_paths(62));
  std::size_t with_volume = 0;
  std::size_t paths = 0;
  for (const PathEndpoint& e : r.paths[0].endpoints) {
    for (const RayPath& p : e.paths) {
      ++paths;
      for (std::size_t k = 0; k < p.steps.size(); ++k) {
        if (!p.steps[k].volume) continue;
        ++with_volume;
        CHECK(p.steps[k].face == kNoFace);
        CHECK_FALSE(p.steps[k].scattered);
        if (k > 0) CHECK_FALSE(p.steps[k - 1].volume);  // never two in a row
      }
      // a path with a volume step is no sequential path (ADR 0062, point 3)
      const std::optional<rtt::model::Path> seq = to_sequential_path(system, scene, e, p, "x");
      CHECK(seq.has_value() == !has_volume_step(p));
    }
  }
  CHECK(with_volume > 0);
  CHECK(paths < 200);  // not one path per number of events
}

TEST_CASE("volume scattering: a branch ends as Cut after 10^6 events", "[nonseq][volume]") {
  // ADR 0062, point 2 (Begrenzung): in a body that is practically infinite and does not absorb, a
  // branch ends as Cut after kMaxVolumeEvents events; they count neither as events nor against
  // max_depth. mu_s = 100 / mm in a block 2000 mm thick: the walk needs about (mu_s d)^2 steps.
  static_assert(kMaxVolumeEvents == 1000000);
  const CompiledSystem system = compiled(slab(2000.0, 1000.0, "CONST:1", 3000.0));
  const Scene scene = Scene::build(system, scattering(system, "P", 100.0, 0.0));
  Source src = beam(1);
  src.pose = Isometry3(Mat3::Identity(), Vec3(0.0, 0.0, 1005.0));  // the middle of the block
  TraceOptions o;
  o.seed = 1;
  o.max_depth = 4;
  const NonseqResult r = run(system, scene, {src}, o);
  const Balance& b = r.balance[0];
  CHECK(b.cut == 1.0);
  CHECK(b.volume_scattered[0] == static_cast<double>(kMaxVolumeEvents));  // power 1 W per event
  CHECK(r.events == 0);
  check_closed(r);
  REQUIRE(r.paths[0].endpoints.size() == 1);
  CHECK(r.paths[0].endpoints[0].end == PathEnd::Cut);
}

TEST_CASE("volume scattering: setup runs the section with volume_scatter", "[nonseq][volume]") {
  // scene_options() passes the entries of bodies and meshes (ADR 0062, point 1) and trace(system,
  // section) no longer refuses them (the transition of PR 1 is over).
  System s = slab(2.0, 20.0, "CONST:1", 40.0);
  rtt::model::Nonsequential n;
  n.seed = 3;
  rtt::model::NonseqSource src;
  src.name = "beam";
  src.kind = rtt::model::SourceKind::Collimated;
  src.pose = Pose::along_z(-1.0);
  src.shape = rtt::model::SourceCircle{1.0};
  src.power = 1.0;
  src.rays = 2000;
  n.sources.push_back(src);
  n.bodies.push_back(
      {"P", rtt::model::RimInteraction::Fresnel, VolumeScatter{0.4, HenyeyGreenstein{0.3}}});
  s.nonsequential = n;
  const CompiledSystem system = compiled(s);
  const SceneOptions options = scene_options(system, n);
  REQUIRE(options.volume_scatters.size() == 1);
  CHECK(options.volume_scatters[0].element == element_index(system, "P"));
  CHECK(options.volume_scatters[0].scatter.mu_s == 0.4);
  const NonseqResult r = rtt::nonseq::trace(system, n);
  check_closed(r);
  CHECK(r.volume_bodies == std::vector<std::string>{"P"});
  CHECK(r.balance[0].volume_scattered[0] > 0.0);
}
