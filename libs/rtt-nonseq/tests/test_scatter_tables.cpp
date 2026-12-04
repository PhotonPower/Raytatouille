// Tabulated BSDFs in the non-sequential tracer (ADR 0060, point 6; #459 PR 5): acceptance case 4
// of point 8 (a table made from Lambert or ABg gives the same fields as the model, within the
// discretisation, with a TIS that changes over theta_i), the stochastic mixing of neighbouring
// incidences (exactly the linearly interpolated BSDF), the frame of isotropic and anisotropic
// tables (decision 9 on #459) and the nearest angle outside the table (decision 10).

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "rtt/coating/bsdf.hpp"
#include "rtt/coating/catalog.hpp"
#include "rtt/compile/compiled_system.hpp"
#include "rtt/material/material.hpp"
#include "rtt/model/model.hpp"
#include "rtt/nonseq/scatter.hpp"
#include "rtt/nonseq/scene.hpp"
#include "rtt/nonseq/source.hpp"
#include "rtt/nonseq/trace.hpp"
#include "rtt/trace/apply_event.hpp"
#include "test_support.hpp"

using rtt::coating::BsdfCatalog;
using rtt::coating::BsdfLibrary;
using rtt::coating::BsdfTable;
using rtt::compile::CompiledSystem;
using rtt::math::Isometry3;
using rtt::math::Mat3;
using rtt::math::Vec3;
using rtt::model::CircularAperture;
using rtt::model::Element;
using rtt::model::ElementKind;
using rtt::model::Node;
using rtt::model::Pose;
using rtt::model::Surface;
using rtt::model::SurfaceId;
using rtt::model::SurfaceScatter;
using rtt::model::System;
using namespace rtt::nonseq;

namespace {

constexpr double kPi = std::numbers::pi;

/// An isotropic table over theta_i = 0, 5, ..., 85 deg at 0.5876 um with n x n cells: the value
/// of cell (r, c) is f(alpha, beta, theta_i) at the cell centre, alpha along the plane of
/// incidence (decision 9 on #459).
template <class F>
BsdfTable make_table(const std::string& name, std::uint32_t n, F f) {
  BsdfTable t;
  t.name = name;
  for (int k = 0; k <= 17; ++k) t.theta_i_deg.push_back(5.0 * k);
  t.wavelengths_um = {0.5876};
  t.cells = n;
  const double h = 2.0 / n;
  for (const double th : t.theta_i_deg) {
    for (std::uint32_t r = 0; r < n; ++r) {
      for (std::uint32_t c = 0; c < n; ++c) {
        t.bsdf.push_back(f(-1.0 + (c + 0.5) * h, -1.0 + (r + 0.5) * h, th * kPi / 180.0));
      }
    }
  }
  return t;
}

const BsdfLibrary& library() {
  static const auto lib = [] {
    auto l = std::make_unique<BsdfLibrary>();
    BsdfCatalog c;
    c.name = "T";
    c.bsdfs.push_back(make_table("LAMBERT", 128, [](double, double, double) { return 0.3 / kPi; }));
    // ABg about the specular point (sin theta_i, 0): A = 0.01, B = 0.01, g = 2
    c.bsdfs.push_back(make_table("ABG", 128, [](double a, double b, double th) {
      const double d2 = (a - std::sin(th)) * (a - std::sin(th)) + b * b;
      return 0.01 / (0.01 + d2);
    }));
    // a constant BSDF whose value rises with theta_i: TIS = pi (0.01 + 0.002 theta_i_deg / 5)
    c.bsdfs.push_back(make_table("RISING", 16, [](double, double, double th) {
      return 0.01 + 0.002 * std::round(th * 180.0 / kPi) / 5.0;
    }));
    // anisotropic: constant values 0.02, 0.04, 0.06, 0.08 at phi_i = 0, 90, 180, 270 deg
    BsdfTable an;
    an.name = "ANISO";
    an.theta_i_deg = {0.0, 85.0};
    an.phi_i_deg = {0.0, 90.0, 180.0, 270.0};
    an.wavelengths_um = {0.5876};
    an.cells = 8;
    for (const double v : {0.02, 0.04, 0.06, 0.08}) {
      for (int k = 0; k < 2 * 64; ++k) an.bsdf.push_back(v);
    }
    c.bsdfs.push_back(an);
    // two wavelengths 0.5 and 0.7 um with the values 0.01 and 0.03
    BsdfTable wave;
    wave.name = "WAVE";
    wave.theta_i_deg = {0.0, 85.0};
    wave.wavelengths_um = {0.5, 0.7};
    wave.cells = 2;
    for (int k = 0; k < 2; ++k) {
      for (const double v : {0.01, 0.03}) {
        for (int q = 0; q < 4; ++q) wave.bsdf.push_back(v);
      }
    }
    c.bsdfs.push_back(wave);
    // TIS about 0.31 with a measured specular fraction 0.9: their sum is above 1
    BsdfTable spec;
    spec.name = "SPEC";
    spec.theta_i_deg = {0.0, 85.0};
    spec.wavelengths_um = {0.5876};
    spec.cells = 2;
    spec.bsdf.assign(8, 0.1);
    spec.specular = {0.9, 0.9};
    c.bsdfs.push_back(spec);
    // only 0 ... 60 deg
    BsdfTable short_table = make_table("SHORT", 16, [](double, double, double th) {
      return 0.01 + 0.002 * std::round(th * 180.0 / kPi) / 5.0;
    });
    short_table.theta_i_deg.resize(13);
    short_table.bsdf.resize(std::size_t{13} * 16 * 16);
    c.bsdfs.push_back(short_table);
    l->add(c);
    return l;
  }();
  return *lib;
}

/// The ideal conductor at z = 10 of test_scatter.cpp with `scatter` on its front.
System scattering_mirror(const SurfaceScatter& sc) {
  Surface m;
  m.id = SurfaceId("M");
  m.aperture = CircularAperture{50.0, 0.0};
  m.scatter = sc;
  System s = rtt::model::test::make_singlet();
  s.root.children.clear();
  s.root.children.push_back(
      Node{Element{"M", ElementKind::Mirror, Pose::along_z(10.0), std::nullopt, {m}}});
  return s;
}

CompiledSystem compiled(const System& s) {
  const rtt::material::MaterialLibrary materials;
  const rtt::coating::CoatingLibrary coatings;
  return rtt::compile::compile(s, materials, coatings, library());
}

SurfaceScatter reflect(rtt::model::ScatterModel m) {
  SurfaceScatter sc;
  sc.reflect = std::move(m);
  return sc;
}

/// Collimated beam of radius 1 mm from z = -1 along the unit direction `d`, 1 W.
Source beam_along(std::uint64_t n, const Vec3& d) {
  Source s;
  s.emitter = CollimatedEmitter{Disc{1.0}};
  s.pose = Isometry3(rtt::trace::rotation_between(Vec3::UnitZ(), d), Vec3(0.0, 0.0, -1.0));
  s.power = 1.0;
  s.rays = n;
  return s;
}

/// The beam turned by `deg` about x: direction (0, -sin a, cos a).
Source beam(std::uint64_t n, double deg) {
  const double a = deg * kPi / 180.0;
  Mat3 rx = Mat3::Identity();
  rx(1, 1) = std::cos(a);
  rx(1, 2) = -std::sin(a);
  rx(2, 1) = std::sin(a);
  rx(2, 2) = std::cos(a);
  Source s;
  s.emitter = CollimatedEmitter{Disc{1.0}};
  s.pose = Isometry3(rx, Vec3(0.0, 0.0, -1.0));
  s.power = 1.0;
  s.rays = n;
  return s;
}

/// Far field about -z (the mirror normal), n_theta x n_phi cells.
IntensityDetector backward(std::uint32_t n_theta, std::uint32_t n_phi) {
  Mat3 turn = Mat3::Identity();
  turn(1, 1) = -1.0;
  turn(2, 2) = -1.0;
  return IntensityDetector{Isometry3(turn, Vec3::Zero()), kPi / 2.0, n_theta, n_phi};
}

std::uint32_t mirror_face(const Scene& scene) {
  for (std::uint32_t f = 0; f < scene.faces().size(); ++f) {
    if (scene.faces()[f].kind == FaceKind::Mirror) return f;
  }
  return kNoFace;
}

/// Power per cell of a far field (I Delta Omega) and its binomial variance for N start rays of
/// weight 1 (every ray lands in one cell).
struct Field {
  std::vector<double> power;
  std::vector<double> variance;
};

Field far_field(const CompiledSystem& system, double deg, std::uint64_t n, std::uint64_t seed) {
  const Scene scene = Scene::build(system);
  const std::vector<Source> src{beam(n, deg)};
  const std::vector<Detector> dets{backward(9, 8)};
  TraceOptions o;
  o.seed = seed;
  const NonseqResult r = trace(system, scene, src, dets, o);
  const DetectorField& f = r.detectors[0];
  Field out;
  for (std::size_t k = 0; k < f.value.size(); ++k) {
    const double p = f.value[k] * f.cell_size[k / f.cols];
    out.power.push_back(p);
    out.variance.push_back(p * (1.0 - p) / static_cast<double>(n));
  }
  return out;
}

/// The far fields agree within 4 sigma per cell; guards: every start ray ends in the field of the
/// ideal mirror (sum 1), and the scattered light fills many cells.
void check_fields(const Field& a, const Field& b) {
  double sum_a = 0.0;
  double sum_b = 0.0;
  std::size_t filled = 0;
  for (std::size_t k = 0; k < a.power.size(); ++k) {
    INFO("cell " << k);
    CHECK(std::abs(a.power[k] - b.power[k]) <
          4.0 * std::sqrt(a.variance[k] + b.variance[k]) + 1e-12);
    sum_a += a.power[k];
    sum_b += b.power[k];
    if (a.power[k] > 0.0) ++filled;
  }
  CHECK(std::abs(sum_a - 1.0) < 1e-9);
  CHECK(std::abs(sum_b - 1.0) < 1e-9);
  CHECK(filled >= 30);
}

}  // namespace

TEST_CASE("ADR 0060, case 4: a Lambert table gives the field of the Lambert model",
          "[nonseq][scatter][acceptance]") {
  // TIS of the table: the integral of rho / pi over the unit circle, on 128 x 128 cells with the
  // rim cells on 16 x 16 sub-cells: rho within 1e-4 (measured 2.7e-5: the area of the circle on the
  // sub-cells). The far fields of table and model agree
  // within 4 sigma per cell (Monte Carlo, independent seeds).
  const CompiledSystem table =
      compiled(scattering_mirror(reflect(rtt::model::TableScatter{"T:LAMBERT"})));
  const CompiledSystem model =
      compiled(scattering_mirror(reflect(rtt::model::LambertScatter{0.3})));
  REQUIRE(table.surfaces()[0].reflect_table != nullptr);
  const auto& tis = table.surfaces()[0].reflect_table->tis[0];
  for (const double t : tis) CHECK(std::abs(t - 0.3) < 1e-4 * 0.3);
  const Field a = far_field(table, 20.0, 40000, 1);
  const Field b = far_field(model, 20.0, 40000, 2);
  check_fields(a, b);
}

TEST_CASE("ADR 0060, case 4: an ABg table follows the ABg model, with TIS changing over theta_i",
          "[nonseq][scatter][acceptance]") {
  // The table holds f at the cell centres about the specular point of each grid angle; at 40 deg
  // (a grid angle) with the plane of incidence along y (beam turned about x, so the table turns
  // by 90 deg, decision 9 on #459) the far field of table and model agree within 4 sigma per
  // cell, and the TIS of the table follows the model's TIS(sin theta_i) within the
  // discretisation, 5e-4 relative (measured at most 8.8e-5 at 85 deg; the midpoint value of a cell
  // has an error O(h^2), h = 1/64).
  const auto abg = rtt::model::ScatterModel{rtt::model::AbgScatter{0.01, 0.01, 2.0}};
  const CompiledSystem table =
      compiled(scattering_mirror(reflect(rtt::model::TableScatter{"T:ABG"})));
  const CompiledSystem model = compiled(scattering_mirror(reflect(abg)));
  const auto& t = *table.surfaces()[0].reflect_table;
  double first = 0.0;
  double last = 0.0;
  for (std::size_t k = 0; k < t.theta_i.size(); ++k) {
    const double expected = RadialScatter(abg, std::sin(t.theta_i[k])).tis();
    INFO("theta_i " << t.theta_i[k]);
    CHECK(std::abs(t.tis[0][k] - expected) < 5e-4 * expected);
    if (k == 0) first = t.tis[0][k];
    last = t.tis[0][k];
  }
  CHECK(last < 0.8 * first);  // guard: TIS falls towards grazing incidence
  const Field a = far_field(table, 40.0, 40000, 3);
  const Field b = far_field(model, 40.0, 40000, 4);
  check_fields(a, b);
}

TEST_CASE("BSDF tables: mixing, anisotropy and the nearest angle outside the table",
          "[nonseq][scatter]") {
  // Full splitting scatters exactly w sum_j t_j TIS_j (ADR 0060, point 6: the stochastic mix is
  // the linearly interpolated BSDF). With a constant value v the TIS is v times the area inside
  // the unit circle, close to pi v.
  const auto scattered = [](const std::string& name, double deg) {
    const CompiledSystem system =
        compiled(scattering_mirror(reflect(rtt::model::TableScatter{name})));
    const Scene scene = Scene::build(system);
    const std::vector<Source> src{beam(10, deg)};
    TraceOptions o;
    o.splitting = Splitting::Full;
    const NonseqResult r = trace(system, scene, src, {}, o);
    const auto& t = *system.surfaces()[0].reflect_table;
    return std::pair{r.balance[0].scattered[mirror_face(scene)], t.tis[0]};
  };
  {  // 42.5 deg: halfway between 40 and 45
    const auto [got, tis] = scattered("T:RISING", 42.5);
    CHECK(std::abs(got - 0.5 * (tis[8] + tis[9])) < 1e-12);
    CHECK(tis[9] > tis[8]);  // guard: the two neighbours differ
  }
  {  // decision 10: beyond 60 deg the value of 60 deg
    const auto [got, tis] = scattered("T:SHORT", 75.0);
    CHECK(std::abs(got - tis.back()) < 1e-12);
  }
  {  // anisotropic (decision 9 on #459): phi_i is the azimuth of beta_0 in the local frame of
    // the mirror (t1 = x, t2 = n x t1 = y). The beam turned about x gives beta_0 along -y, the
    // azimuth 270 deg (value 0.08); a beam with beta_0 along (1, -1) gives 315 deg, halfway
    // between 270 and 360 = 0 deg (periodic); at normal incidence the azimuth is 0 (0.02).
    // Incidences [phi][theta] with theta 0 and 85 deg; 30 deg mixes them with t = 30 / 85.
    const auto [tilted, tis] = scattered("T:ANISO", 30.0);
    const double t = 30.0 / 85.0;
    const auto at = [&](std::size_t phi) {
      return (1.0 - t) * tis[2 * phi] + t * tis[2 * phi + 1];
    };
    CHECK(std::abs(tilted - at(3)) < 1e-12);
    const double s30 = std::sin(30.0 * kPi / 180.0);
    const Vec3 d(s30 / std::sqrt(2.0), -s30 / std::sqrt(2.0), std::cos(30.0 * kPi / 180.0));
    const CompiledSystem system =
        compiled(scattering_mirror(reflect(rtt::model::TableScatter{"T:ANISO"})));
    const Scene scene = Scene::build(system);
    const std::vector<Source> src{beam_along(10, d)};
    TraceOptions o;
    o.splitting = Splitting::Full;
    const NonseqResult r = trace(system, scene, src, {}, o);
    CHECK(std::abs(r.balance[0].scattered[mirror_face(scene)] - 0.5 * (at(3) + at(0))) < 1e-12);
    const auto [normal, tis0] = scattered("T:ANISO", 0.0);
    CHECK(std::abs(normal - tis0[0]) < 1e-12);
    CHECK(at(3) > 3.0 * at(0));  // guard: the azimuths differ
  }
  {  // linear in wavelength (ADR 0060, point 6): 0.5876 um between 0.5 and 0.7 um
    const CompiledSystem system =
        compiled(scattering_mirror(reflect(rtt::model::TableScatter{"T:WAVE"})));
    const auto& table = *system.surfaces()[0].reflect_table;
    const double f = (0.5876 - 0.5) / (0.7 - 0.5);
    for (const double v : table.values[0])
      CHECK(std::abs(v - (0.01 * (1.0 - f) + 0.03 * f)) < 1e-15);
  }
  // measured specular fraction + TIS above 1 (ADR 0060, point 9)
  CHECK_THROWS_AS(compiled(scattering_mirror(reflect(rtt::model::TableScatter{"T:SPEC"}))),
                  rtt::compile::CompileError);
  // the compile warning of decision 10
  const CompiledSystem short_system =
      compiled(scattering_mirror(reflect(rtt::model::TableScatter{"T:SHORT"})));
  bool warned = false;
  for (const auto& d : short_system.diagnostics())
    warned = warned || d.code == "scatter.table_range";
  CHECK(warned);
}

TEST_CASE("ADR 0060, case 6: with a table the track target has the mean 0",
          "[nonseq][scatter][acceptance]") {
  // The MIS weight with a table evaluates f = sum t_j f_j at the drawn direction in the turned
  // table frame (trace.cpp): E[nominal - MIS weight] = 0 (PBRT 4ed, Eq. (2.16)), so the mean of
  // Balance::target over 16 independent runs is 0 within 4 sigma; the ABg table at 40 deg with
  // the plane of incidence along y (turned by 90 deg).
  SurfaceScatter sc = reflect(rtt::model::TableScatter{"T:ABG"});
  sc.target = rtt::model::ScatterTargetSphere{{15.0, 0.0, -10.0}, 2.9};
  const CompiledSystem system = compiled(scattering_mirror(sc));
  const Scene scene = Scene::build(system);
  const std::vector<Source> src{beam(2000, 40.0)};
  constexpr int kRuns = 16;
  double m1 = 0.0;
  double m2 = 0.0;
  for (int k = 0; k < kRuns; ++k) {
    TraceOptions o;
    o.seed = 2000 + static_cast<std::uint64_t>(k);
    const NonseqResult r = trace(system, scene, src, {}, o);
    const double t = r.balance[0].target;
    CHECK(std::abs(r.balance[0].sinks() - r.balance[0].source) < 1e-12);
    m1 += t;
    m2 += t * t;
  }
  const double mean = m1 / kRuns;
  const double sd = std::sqrt((m2 / kRuns - mean * mean) / (kRuns - 1));
  CHECK(sd > 0.0);  // guard: the MIS weights vary
  CHECK(std::abs(mean) < 4.0 * sd);
}
