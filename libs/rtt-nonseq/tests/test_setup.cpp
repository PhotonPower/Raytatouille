// From the section "nonsequential" (schema 0.14, ADR 0057, points 9 and 10) to the run: scene
// options, sources and detectors with resolved relative_to, and the reference systems m9/.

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
#include "rtt/material/material.hpp"
#include "rtt/math/units.hpp"
#include "rtt/model/model.hpp"
#include "rtt/nonseq/scene.hpp"
#include "rtt/nonseq/setup.hpp"
#include "rtt/nonseq/source.hpp"
#include "rtt/nonseq/trace.hpp"
#include "test_support.hpp"

using rtt::compile::CompiledSystem;
using rtt::material::MaterialLibrary;
using rtt::math::Isometry3;
using rtt::math::Mat3;
using rtt::math::Vec3;
using rtt::model::CircularAperture;
using rtt::model::Element;
using rtt::model::ElementKind;
using rtt::model::Node;
using rtt::model::Pose;
using rtt::model::RectangularAperture;
using rtt::model::Surface;
using rtt::model::SurfaceId;
using rtt::model::System;
using namespace rtt::nonseq;

namespace {

constexpr double kPi = std::numbers::pi;

CompiledSystem compiled(const System& s) {
  const MaterialLibrary lib;
  return rtt::compile::compile(s, lib);
}

System load(const std::string& relative) {
  return rtt::io::load_system(std::string(RTT_REFERENCE_DIR) + "/" + relative);
}

std::uint32_t face_of(const Scene& scene, FaceKind kind) {
  for (std::uint32_t f = 0; f < scene.faces().size(); ++f) {
    if (scene.faces()[f].kind == kind) return f;
  }
  return kNoFace;
}

/// A stop of aperture radius 1 at z = 0, a detector (half width 10) at z = 20.
System stop_and_detector() {
  System s = rtt::model::test::make_singlet();
  s.root.children.clear();
  Surface sto;
  sto.id = SurfaceId("STO");
  sto.aperture = CircularAperture{1.0, 0.0};
  Surface img;
  img.id = SurfaceId("IMG");
  img.aperture = RectangularAperture{10.0, 10.0};
  s.root.children.push_back({Element{"stop", ElementKind::Stop, {}, std::nullopt, {sto}}});
  s.root.children.push_back(
      {Element{"image", ElementKind::Detector, Pose::along_z(20.0), std::nullopt, {img}}});
  return s;
}

rtt::model::NonseqSource point_source(double max_angle_deg) {
  rtt::model::NonseqSource s;
  s.name = "S";
  s.max_angle_deg = max_angle_deg;
  s.power = 1.0;
  s.rays = 16;
  s.sampling = rtt::model::SourceSampling::Grid;
  return s;
}

rtt::model::IrradianceDetectorSpec screen(bool transparent = false) {
  rtt::model::IrradianceDetectorSpec d;
  d.name = "screen";
  d.surface = SurfaceId("IMG");
  d.pixels = {2, 3};
  d.transparent = transparent;
  return d;
}

}  // namespace

TEST_CASE("the section gives the same run as the C++ structures", "[nonseq][setup]") {
  // m9/point_singlet (case 4): the run through the model equals the run with a Source built by
  // hand, bitwise; the model only renames and converts degree to rad.
  const System sys = load("m9/point_singlet.rtt.json");
  REQUIRE(rtt::model::validate(sys).empty());
  REQUIRE(sys.nonsequential.has_value());
  const rtt::model::Nonsequential& section =
      sys.nonsequential.value_or(rtt::model::Nonsequential{});
  const CompiledSystem system = compiled(sys);
  const NonseqResult a = rtt::nonseq::trace(system, section);

  const Scene scene = Scene::build(system);
  Source s;
  s.emitter = PointEmitter{rtt::math::deg_to_rad(8.0)};
  s.pose = Isometry3(Mat3::Identity(), Vec3(0.0, 0.0, -50.0));
  s.power = 1.0;
  s.rays = 400;
  s.sampling = Sampling::Grid;
  TraceOptions o;
  o.splitting = Splitting::Full;
  const std::uint32_t det = face_of(scene, FaceKind::Detector);
  const NonseqResult b =
      rtt::nonseq::trace(system, scene, std::vector<Source>{s},
                         std::vector<Detector>{IrradianceDetector{det, 4, 4}}, o);
  REQUIRE(a.detectors.size() == 1);
  CHECK(a.detectors[0].value == b.detectors[0].value);
  CHECK(a.detectors[0].hits == b.detectors[0].hits);
  CHECK(a.balance[0].detected == b.balance[0].detected);
  CHECK(a.rays == 400);
  CHECK(a.events == b.events);
  // Content guard: the whole power reaches the detector over several pixels.
  CHECK(std::abs(a.balance[0].detected[det] - 1.0) < 1e-12);
  std::size_t lit = 0;
  for (const std::uint64_t h : a.detectors[0].hits) lit += h > 0 ? 1 : 0;
  CHECK(lit > 4);
}

TEST_CASE("relative_to: the pose is relative to the global frame of the node", "[nonseq][setup]") {
  System sys = stop_and_detector();
  // The detector element at z = 20, turned by 30 deg about x.
  auto& image = rtt::model::test::element(sys, 1);
  image.pose.rotation_deg[0] = 30.0;
  // The detector surface turned by 20 deg about z within the element: a pointer to the surface
  // must use the surface frame, not that of the element.
  image.surfaces[0].pose.rotation_deg[2] = 20.0;
  rtt::model::Nonsequential n;
  rtt::model::NonseqSource src = point_source(10.0);
  src.relative_to = "/root/children/1";
  src.pose.position = {0.0, 1.0, -5.0};
  rtt::model::IntensityDetectorSpec far;
  far.name = "far";
  far.relative_to = "/root/children/1/surfaces/0";
  far.theta_max_deg = 180.0;
  far.bins = {3, 5};
  rtt::model::NonseqSource global = point_source(10.0);
  global.name = "G";
  global.max_angle_deg.reset();  // the default of a point source, 180 deg
  n.sources = {src, global};
  n.detectors = {far};
  sys.nonsequential = n;
  REQUIRE(rtt::model::validate(sys).empty());
  const CompiledSystem system = compiled(sys);
  const Scene scene = Scene::build(system, scene_options(system, n));
  const NonseqInput in = make_input(system, scene, n);
  REQUIRE(in.sources.size() == 2);
  const Mat3 r = rtt::math::rotation_xyz_intrinsic(Vec3(rtt::math::deg_to_rad(30.0), 0.0, 0.0));
  const Isometry3 frame(r, Vec3(0.0, 0.0, 20.0));
  const Vec3 expected = frame.apply_point(Vec3(0.0, 1.0, -5.0));
  CHECK((in.sources[0].pose.translation() - expected).norm() < 1e-14);
  CHECK((in.sources[0].pose.rotation() - r).norm() < 1e-15);
  // Without relative_to the pose is global; 180 deg is exactly pi.
  CHECK(in.sources[1].pose.translation().norm() == 0.0);
  CHECK(std::get<PointEmitter>(in.sources[1].emitter).max_angle == kPi);
  const auto& d = std::get<IntensityDetector>(in.detectors[0]);
  const Mat3 rs =
      r * rtt::math::rotation_xyz_intrinsic(Vec3(0.0, 0.0, rtt::math::deg_to_rad(20.0)));
  CHECK((d.pose.rotation() - rs).norm() < 1e-15);
  CHECK(d.n_theta == 3);
  CHECK(d.n_phi == 5);
  CHECK(d.max_angle == kPi);
  // A pointer without a node frame is an input error.
  rtt::model::Nonsequential bad = n;
  bad.sources[0].relative_to = "/root/children/9";
  CHECK_THROWS_AS(make_input(system, scene, bad), std::invalid_argument);
}

TEST_CASE("options of the section: grid, wavelengths, splitting, seed and limits",
          "[nonseq][setup]") {
  System sys = stop_and_detector();
  rtt::model::Nonsequential n;
  n.splitting = rtt::model::NonseqSplitting::Full;
  n.seed = 99;
  n.max_depth = 7;
  n.min_relative_power = 0.5;
  n.report_min_share = 0.125;
  rtt::model::NonseqSource lambert;
  lambert.name = "L";
  lambert.kind = rtt::model::SourceKind::Lambert;
  lambert.shape = rtt::model::SourceRectangle{0.5, 0.25};
  // max_angle_deg unset: the default of a Lambert source, 90 deg
  lambert.power = 3.0;
  lambert.rays = 81;
  lambert.wavelengths = {0};
  rtt::model::NonseqSource coll;
  coll.name = "C";
  coll.kind = rtt::model::SourceKind::Collimated;
  coll.shape = rtt::model::SourceCircle{0.75};
  coll.power = 1.0;
  coll.rays = 5;
  n.sources = {lambert, coll};
  n.detectors = {screen()};
  sys.nonsequential = n;
  REQUIRE(rtt::model::validate(sys).empty());
  const CompiledSystem system = compiled(sys);
  const Scene scene = Scene::build(system, scene_options(system, n));
  const NonseqInput in = make_input(system, scene, n);
  CHECK(in.options.splitting == Splitting::Full);
  CHECK(in.options.seed == 99);
  CHECK(in.options.max_depth == 7);
  CHECK(in.options.min_relative_power == 0.5);
  CHECK(in.options.report_min_share == 0.125);
  const auto& l = std::get<LambertEmitter>(in.sources[0].emitter);
  CHECK(l.max_angle == kPi / 2.0);  // the default 90 deg
  CHECK(std::get<Rectangle>(l.shape).half_x == 0.5);
  CHECK(std::get<Rectangle>(l.shape).half_y == 0.25);
  CHECK(in.sources[0].power == 3.0);
  CHECK(in.sources[0].rays == 81);
  CHECK(in.sources[0].sampling == Sampling::Random);
  CHECK(in.sources[0].wavelengths == std::vector<std::uint16_t>{0});
  CHECK(std::get<Disc>(std::get<CollimatedEmitter>(in.sources[1].emitter).shape).radius == 0.75);
  const auto& irr = std::get<IrradianceDetector>(in.detectors[0]);
  CHECK(irr.face == face_of(scene, FaceKind::Detector));
  CHECK(irr.nx == 2);
  CHECK(irr.ny == 3);
}

TEST_CASE("scene options: absorbing rims, transparent detectors and stop screens",
          "[nonseq][setup]") {
  System sys = stop_and_detector();
  Surface a;
  a.id = SurfaceId("P.S1");
  a.aperture = CircularAperture{5.0, 0.0};
  Surface b = a;
  b.id = SurfaceId("P.S2");
  b.pose = Pose::along_z(2.0);
  sys.root.children.insert(
      sys.root.children.begin() + 1,
      Node{Element{"P", ElementKind::Plate, Pose::along_z(5.0), std::string("CONST:1.5"), {a, b}}});
  rtt::model::Nonsequential n;
  n.sources = {point_source(10.0)};
  rtt::model::IrradianceDetectorSpec second = screen(true);
  second.name = "second";
  n.detectors = {screen(true), second};
  n.bodies = {{"P", rtt::model::RimInteraction::Absorber}};
  n.stops = {{"stop", 3.0}};
  sys.nonsequential = n;
  REQUIRE(rtt::model::validate(sys).empty());
  const CompiledSystem system = compiled(sys);
  const SceneOptions o = scene_options(system, n);
  CHECK(o.absorbing_rims == std::vector<std::uint32_t>{1});
  CHECK(o.transparent_detectors == std::vector<std::uint32_t>{2});  // listed once
  REQUIRE(o.stop_screens.size() == 1);
  CHECK(o.stop_screens[0].element == 0);
  CHECK(o.stop_screens[0].screen_scale == 3.0);
  // A fresnel rim is the default and adds nothing.
  rtt::model::Nonsequential fresnel = n;
  fresnel.bodies[0].rim = rtt::model::RimInteraction::Fresnel;
  CHECK(scene_options(system, fresnel).absorbing_rims.empty());
  rtt::model::Nonsequential unknown = n;
  unknown.bodies[0].element = "Q";
  CHECK_THROWS_AS(scene_options(system, unknown), std::invalid_argument);
  rtt::model::Nonsequential no_stop = n;
  no_stop.stops[0].element = "Q";
  CHECK_THROWS_AS(scene_options(system, no_stop), std::invalid_argument);
  rtt::model::Nonsequential no_surface = n;
  std::get<rtt::model::IrradianceDetectorSpec>(no_surface.detectors[0]).surface = SurfaceId("X");
  CHECK_THROWS_AS(scene_options(system, no_surface), std::invalid_argument);
  // make_input: an irradiance detector needs the Detector face of its surface
  const Scene scene = Scene::build(system, o);
  rtt::model::Nonsequential on_plate = n;
  std::get<rtt::model::IrradianceDetectorSpec>(on_plate.detectors[0]).surface = SurfaceId("P.S1");
  CHECK_THROWS_AS(make_input(system, scene, on_plate), std::invalid_argument);
}

TEST_CASE("the screen of a stop reaches screen_scale times its aperture", "[nonseq][setup]") {
  // A collimated beam (radius 0.01) at x = 2.5 passes the stop of radius 1 outside the default
  // screen (radius 2) and reaches the detector; with screen_scale 3 the screen absorbs it.
  System sys = stop_and_detector();
  rtt::model::Nonsequential n;
  rtt::model::NonseqSource beam;
  beam.name = "beam";
  beam.kind = rtt::model::SourceKind::Collimated;
  beam.shape = rtt::model::SourceCircle{0.01};
  beam.pose.position = {2.5, 0.0, -1.0};
  beam.power = 1.0;
  beam.rays = 4;
  beam.sampling = rtt::model::SourceSampling::Grid;
  n.sources = {beam};
  n.detectors = {screen()};
  sys.nonsequential = n;
  REQUIRE(rtt::model::validate(sys).empty());
  const CompiledSystem system = compiled(sys);
  const NonseqResult open = rtt::nonseq::trace(system, n);
  n.stops = {{"stop", 3.0}};
  const NonseqResult closed = rtt::nonseq::trace(system, n);
  const Scene scene = Scene::build(system);
  const std::uint32_t det = face_of(scene, FaceKind::Detector);
  const std::uint32_t stop = face_of(scene, FaceKind::Stop);
  CHECK(std::abs(open.balance[0].detected[det] - 1.0) < 1e-12);
  CHECK(std::abs(closed.balance[0].absorbed[stop] - 1.0) < 1e-12);
  CHECK(closed.balance[0].detected[det] == 0.0);
  // Invalid screens: no stop (element 1 is the detector), a scale <= 1, a stop twice.
  SceneOptions bad;
  bad.stop_screens = {{1, 3.0}};
  CHECK_THROWS_AS(Scene::build(system, bad), std::invalid_argument);
  bad.stop_screens = {{0, 1.0}};
  CHECK_THROWS_AS(Scene::build(system, bad), std::invalid_argument);
  bad.stop_screens = {{0, 3.0}, {0, 4.0}};
  CHECK_THROWS_AS(Scene::build(system, bad), std::invalid_argument);
}

TEST_CASE("the reference systems m9/ read, validate and set up", "[nonseq][setup]") {
  struct Expect {
    const char* file;
    std::size_t sources;
    std::size_t detectors;
    std::uint64_t rays;
  };
  for (const Expect& e : {Expect{"m9/plate_full.rtt.json", 1, 1, 16},
                          Expect{"m9/plate_monte_carlo.rtt.json", 1, 1, 20000},
                          Expect{"m9/lambert_detector.rtt.json", 1, 1, 400000},
                          Expect{"m9/point_singlet.rtt.json", 1, 1, 400},
                          Expect{"m9/light_guide.rtt.json", 1, 1, 400},
                          Expect{"m9/point_intensity.rtt.json", 1, 1, 1000000}}) {
    INFO(e.file);
    const System sys = load(e.file);
    CHECK(rtt::model::validate(sys).empty());
    REQUIRE(sys.nonsequential.has_value());
    const rtt::model::Nonsequential& n = sys.nonsequential.value_or(rtt::model::Nonsequential{});
    const CompiledSystem system = compiled(sys);
    const Scene scene = Scene::build(system, scene_options(system, n));
    const NonseqInput in = make_input(system, scene, n);
    CHECK(in.sources.size() == e.sources);
    CHECK(in.detectors.size() == e.detectors);
    CHECK(source_ray_count(in.sources[0]) == e.rays);
  }
}

TEST_CASE("m9/point_intensity: the stop lets the cone pass", "[nonseq][setup]") {
  // A cheap guard for the file until the acceptance in PR 7: with 10^4 grid rays the whole power
  // escapes (the 60 deg cone reaches r = 20 tan 60 deg = 34.6 mm < 50 mm at the stop), none is
  // absorbed on the screen, and the intensity detector counts every ray.
  const System sys = load("m9/point_intensity.rtt.json");
  rtt::model::Nonsequential n = sys.nonsequential.value_or(rtt::model::Nonsequential{});
  REQUIRE(n.sources.size() == 1);
  n.sources[0].rays = 10000;
  const CompiledSystem system = compiled(sys);
  const NonseqResult r = rtt::nonseq::trace(system, n);
  double absorbed = 0.0;
  for (const double x : r.balance[0].absorbed) absorbed += x;
  CHECK(std::abs(r.balance[0].escaped - 1.5) < 1e-12);
  CHECK(absorbed == 0.0);
  std::uint64_t hits = 0;
  for (const std::uint64_t h : r.detectors[0].hits) hits += h;
  CHECK(hits == 10000);
}

TEST_CASE("m9/plate_full and m9/light_guide give their reference values", "[nonseq][setup]") {
  // Case 1 (Whittaker and Gehring, arXiv:1012.3677, Eq. (3)): T = (1 - R)/(1 + R) for normal
  // incidence, R = ((n - n0)/(n + n0))^2 (Byrnes, arXiv:1603.02720v5, Eqs. (1)-(6)); the
  // collimated grid hits the plate at normal incidence only. The full acceptance runs in
  // test_m9_acceptance.cpp (ADR 0057, decision 15 on #450).
  {
    const System sys = load("m9/plate_full.rtt.json");
    const CompiledSystem system = compiled(sys);
    const NonseqResult r =
        rtt::nonseq::trace(system, sys.nonsequential.value_or(rtt::model::Nonsequential{}));
    const double n0 = system.media()[system.environment_medium()].index[0].real();
    const double n = system.media()[system.elements()[0].media[0]].index[0].real();
    const double rr = (n - n0) * (n - n0) / ((n + n0) * (n + n0));
    double detected = 0.0;
    for (const double x : r.balance[0].detected) detected += x;
    CHECK(std::abs(detected - (1.0 - rr) / (1.0 + rr)) < 1e-14);
    CHECK(r.detectors[0].hits[0] > 16);  // guard: the multiple passes reach the detector too
  }
  // Case 5: every ray of the 60 deg cone reaches the end of the rod by TIR (de Greve, Eq. (25)).
  {
    const System sys = load("m9/light_guide.rtt.json");
    const CompiledSystem system = compiled(sys);
    const NonseqResult r =
        rtt::nonseq::trace(system, sys.nonsequential.value_or(rtt::model::Nonsequential{}));
    double detected = 0.0;
    for (const double x : r.balance[0].detected) detected += x;
    CHECK(std::abs(detected - 1.0) < 1e-12);
    CHECK(r.detectors[0].hits[0] == 400);
    CHECK(r.events > 3 * 400);  // guard: reflections at the mantle
  }
}

TEST_CASE("the result names sources, detectors and faces and gives the cell edges",
          "[nonseq][setup]") {
  // ADR 0057, Nachtrag PR 6 (decisions 18 and 20 on #450): the face table follows
  // Scene::faces(), a mantle names the first surface of its segment; the edges of an irradiance
  // field are h (2 k - n) / n in mm, those of an intensity field theta_max (k / n_theta) and
  // 2 pi (k / n_phi) in rad.
  {
    const System sys = load("m9/light_guide.rtt.json");
    const CompiledSystem system = compiled(sys);
    const rtt::model::Nonsequential n = sys.nonsequential.value_or(rtt::model::Nonsequential{});
    const NonseqResult r = rtt::nonseq::trace(system, n);
    CHECK(r.sources == std::vector<std::string>{"point"});
    CHECK(r.wavelengths_um == system.wavelengths_um());
    const Scene scene = Scene::build(system, scene_options(system, n));
    REQUIRE(r.faces.size() == scene.faces().size());
    bool mantle = false;
    for (std::size_t f = 0; f < r.faces.size(); ++f) {
      const Face& face = scene.faces()[f];
      const FaceInfo& info = r.faces[f];
      CHECK(info.kind == face.kind);
      CHECK(info.surface == face.system_surface);
      CHECK(info.surface_id == system.surfaces()[face.system_surface].id.str());
      CHECK(info.element == system.elements()[face.element].name);
      CHECK(info.segment == face.segment);
      if (info.kind == FaceKind::Mantle) {
        mantle = true;
        CHECK(info.surface_id == "R.S1");
        CHECK(info.element == "R");
      }
    }
    CHECK(mantle);
    REQUIRE(r.detectors.size() == 1);
    const DetectorField& d = r.detectors[0];
    CHECK(d.name == "end");
    CHECK(d.kind == DetectorKind::Irradiance);
    CHECK(d.row_edges == std::vector<double>{-2.00001, 2.00001});
    CHECK(d.col_edges == std::vector<double>{-2.00001, 2.00001});
  }
  {
    const System sys = load("m9/point_intensity.rtt.json");
    rtt::model::Nonsequential n = sys.nonsequential.value_or(rtt::model::Nonsequential{});
    n.sources[0].rays = 100;
    const CompiledSystem system = compiled(sys);
    const NonseqResult r = rtt::nonseq::trace(system, n);
    REQUIRE(r.detectors.size() == 1);
    const DetectorField& d = r.detectors[0];
    CHECK(d.name == "far");
    CHECK(d.kind == DetectorKind::Intensity);
    const double theta_max = rtt::math::deg_to_rad(60.0);
    REQUIRE(d.row_edges.size() == 11);
    REQUIRE(d.col_edges.size() == 9);
    for (std::size_t k = 0; k <= 10; ++k) CHECK(d.row_edges[k] == theta_max * (k / 10.0));
    for (std::size_t k = 0; k <= 8; ++k) CHECK(d.col_edges[k] == 2.0 * kPi * (k / 8.0));
    CHECK(d.row_edges.back() == theta_max);
    CHECK(d.col_edges.back() == 2.0 * kPi);
  }
  // A detector passed to trace() directly has no name.
  {
    const CompiledSystem system = compiled(stop_and_detector());
    const Scene scene = Scene::build(system);
    Source source;
    source.power = 1.0;
    source.rays = 4;
    const std::vector<Source> sources{source};
    const std::vector<Detector> detectors{
        IrradianceDetector{face_of(scene, FaceKind::Detector), 4, 2}};
    const NonseqResult r = rtt::nonseq::trace(system, scene, sources, detectors);
    CHECK(r.sources.empty());
    CHECK(r.detectors[0].name.empty());
    CHECK(r.detectors[0].row_edges == std::vector<double>{-10.0, 0.0, 10.0});
    CHECK(r.detectors[0].col_edges == std::vector<double>{-10.0, -5.0, 0.0, 5.0, 10.0});
  }
}

TEST_CASE("the edges of an irradiance field end exactly at the aperture and bound its cells",
          "[nonseq][setup]") {
  // Ends exactly -h and h, also where -h + 2 h n / n would miss h by an ulp (h and n from the
  // review of PR 6); every recorded hit lies between the edges of the cell that counted it.
  System s = stop_and_detector();
  const double h = 55.29042903353358;
  REQUIRE(-h + 2.0 * h * 2832 / 2832 != h);  // the case the old formula got wrong
  std::get<Element>(s.root.children[1].value).surfaces[0].aperture = RectangularAperture{h, h};
  const CompiledSystem system = compiled(s);
  const Scene scene = Scene::build(system);
  Source source;
  source.emitter = PointEmitter{rtt::math::deg_to_rad(60.0)};
  source.power = 1.0;
  source.rays = 2000;
  TraceOptions options;
  options.record_hits = true;
  const std::uint32_t det = face_of(scene, FaceKind::Detector);
  const std::vector<Detector> big{IrradianceDetector{det, 2832, 3}};
  const NonseqResult wide =
      rtt::nonseq::trace(system, scene, std::vector<Source>{source}, big, options);
  REQUIRE(wide.detectors[0].col_edges.size() == 2833);
  CHECK(wide.detectors[0].col_edges.front() == -h);
  CHECK(wide.detectors[0].col_edges.back() == h);
  CHECK(wide.detectors[0].row_edges.front() == -h);
  CHECK(wide.detectors[0].row_edges.back() == h);

  const std::vector<Detector> small{IrradianceDetector{det, 7, 5}};
  const NonseqResult r =
      rtt::nonseq::trace(system, scene, std::vector<Source>{source}, small, options);
  const DetectorField& f = r.detectors[0];
  REQUIRE(r.hits.size() > 1000);  // guard: the cone (60 deg: r = 34.6 mm at z = 20) on it
  std::vector<std::uint64_t> counted(f.hits.size(), 0);
  for (const DetectorHit& hit : r.hits) {
    // The detector frame is the global frame shifted to z = 20: local x, y = global x, y.
    std::size_t col = 0;
    while (col + 1 < f.cols && hit.point.x() >= f.col_edges[col + 1]) ++col;
    std::size_t row = 0;
    while (row + 1 < f.rows && hit.point.y() >= f.row_edges[row + 1]) ++row;
    CHECK(hit.point.x() >= f.col_edges[col]);
    CHECK(hit.point.x() <= f.col_edges[col + 1]);
    ++counted[(row * f.cols) + col];
  }
  CHECK(counted == f.hits);
  std::size_t filled = 0;
  for (const std::uint64_t n : f.hits) filled += n > 0 ? 1 : 0;
  CHECK(filled > 4);  // guard: the hits spread over several cells
}
