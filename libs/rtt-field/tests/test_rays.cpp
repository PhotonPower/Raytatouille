// Field amplitudes from traced rays (#467; ADR 0059; rays.hpp), after Fieldtracing
// tests/test_rtt_bridge.py and tests/test_rtt_adapter.py.
//
// Independent references:
// - Fresnel amplitudes t_s = 2 n_1 cos theta_1 / (n_1 cos theta_1 + n_2 cos theta_2) and
//   t_p = 2 n_1 cos theta_1 / (n_2 cos theta_1 + n_1 cos theta_2) (Byrnes, arXiv:1603.02720v5,
//   Eq. (6), Convention A), the field operator of an interface T = t_s s s^T + t_p p_out p_in^T
//   with s = k x eta / |k x eta| and p = k x s (docs/quellen.md, rows Byrnes and Lam).
// - Power of a polarized state from the batch, weight |P E|^2 / (||P_T||_F^2 / 2) (ADR 0021,
//   RayBatch::weight), the same as raytatouille.polar.transmission.
// - OPD of rtt-analysis (opd_points), and the angular spectrum of rtt-field (#465, Stamnes
//   Eq. (0.1.5)-(0.1.9)) for the Maslov phase through a line focus and a point focus.

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "field_reference.hpp"
#include "rtt/analysis/opd.hpp"
#include "rtt/compile/compiled_system.hpp"
#include "rtt/field/fourier.hpp"
#include "rtt/field/mesh.hpp"
#include "rtt/field/propagation.hpp"
#include "rtt/field/rays.hpp"
#include "rtt/io/json_io.hpp"
#include "rtt/material/material.hpp"
#include "rtt/model/system.hpp"
#include "rtt/paraxial/paraxial.hpp"
#include "rtt/trace/ray_batch.hpp"
#include "rtt/trace/sequential.hpp"
#include "rtt/trace/sources.hpp"

using rtt::field::absorption_factor;
using rtt::field::CVec3;
using rtt::field::field_from_rays;
using rtt::field::field_operator;
using rtt::field::FieldOperatorInput;
using rtt::field::RayField;
using rtt::field::RayFieldOptions;
using rtt::field::SampleStatus;
using rtt::field::trace_field;
using rtt::field::TraceFieldOptions;
using rtt::field::Vec2;
using rtt::field::test::Array;
using rtt::field::test::decode_array;
using rtt::field::test::decode_float;
using rtt::field::test::load_field_reference;
using rtt::math::CMat3;
using rtt::math::Mat3;
using rtt::math::Vec3;
using rtt::trace::RayBatch;
using rtt::trace::RayStatus;
using C = std::complex<double>;

namespace {

bool close(const C& a, const C& b, double rel, double abs) {
  return std::abs(a - b) <= abs + rel * std::abs(b);
}

double max_abs(const CMat3& m) {
  return m.cwiseAbs().maxCoeff();
}

// Field operator of one interface with normal eta = +z, Byrnes Eq. (6); returns k_out and T.
struct Interface {
  Vec3 k_out;
  CMat3 t;
};

Interface fresnel_operator(const Vec3& k, double n1, double n2) {
  const Vec3 eta = Vec3::UnitZ();
  const double cos1 = k.dot(eta);
  const double ratio = n1 / n2;
  const double cos2 = std::sqrt(1.0 - ratio * ratio * (1.0 - cos1 * cos1));
  const Vec3 k_out = ratio * (k - cos1 * eta) + cos2 * eta;
  const Vec3 cross = k.cross(eta);
  const Vec3 s = cross.norm() > 1e-12 ? Vec3(cross.normalized()) : Vec3(Vec3::UnitX());
  const Vec3 p_in = k.cross(s);
  const Vec3 p_out = k_out.cross(s);
  const double ts = 2.0 * n1 * cos1 / (n1 * cos1 + n2 * cos2);
  const double tp = 2.0 * n1 * cos1 / (n2 * cos1 + n1 * cos2);
  const Mat3 t = ts * s * s.transpose() + tp * p_out * p_in.transpose();
  return {k_out, t.cast<C>()};
}

Vec3 tilted(double theta_rad) {
  return {0.0, std::sin(theta_rad), std::cos(theta_rad)};
}

// Power fraction of the polarized state e (|e| = 1, transverse to k_0) after the trace:
// weight |P e|^2 / (||P_T||_F^2 / 2) (ADR 0021).
double transmission(const RayBatch& rays, std::size_t i, const CVec3& e) {
  const CMat3 p = rays.prt_matrix(i);
  const Vec3 k(rays.dir_x()[i], rays.dir_y()[i], rays.dir_z()[i]);
  const double norm = 0.5 * rtt::field::transverse_prt(p, k).squaredNorm();
  return rays.weight()[i] * (p * e).squaredNorm() / norm;
}

std::string read_text(const std::filesystem::path& file) {
  const std::ifstream in(file);
  REQUIRE(in.good());
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

rtt::compile::CompiledSystem compile_text(const std::string& text) {
  const rtt::material::MaterialLibrary lib;
  return rtt::compile::compile(rtt::io::parse_system(text), lib);
}

rtt::compile::CompiledSystem singlet() {
  return compile_text(read_text(std::string(RTT_REFERENCE_DIR) + "/m1/singlet_const.rtt.json"));
}

rtt::compile::PathId main_path(const rtt::compile::CompiledSystem& system) {
  const auto path = system.find_path("main");
  REQUIRE(path.has_value());
  return path.value_or(rtt::compile::PathId{});
}

constexpr double kZPlane = 60.0;  // between the singlet (back surface z = 9) and its focus

}  // namespace

TEST_CASE("field_operator_plate: against the reference file and sqrt(s) T2 T1",
          "[field][rays][reference]") {
  const auto r = load_field_reference(std::string(RTT_REFERENCE_DIR) +
                                      "/field/field_operator_plate.result.json");
  const Array prt = decode_array(r.inputs.at("prt"), "/inputs/prt");
  const Array weight = decode_array(r.inputs.at("weight"), "/inputs/weight");
  const Array dir = decode_array(r.inputs.at("direction"), "/inputs/direction");
  const Array expected = decode_array(r.expected.at("operator"), "/expected/operator");
  const Array reference = decode_array(r.reference.at("operator"), "/reference/operator");
  const double n_glass = decode_float(r.parameters.at("n_glass"), "/n_glass");
  const double s = decode_float(r.parameters.at("absorption_factor"), "/absorption_factor");
  REQUIRE(prt.shape == std::vector<std::size_t>{4, 3, 3});
  REQUIRE(r.tolerance.rel.has_value());
  REQUIRE(r.tolerance.abs.has_value());
  REQUIRE(r.reference_tolerance.abs.has_value());
  const double rel = r.tolerance.rel.value_or(0.0);
  const double abs = r.tolerance.abs.value_or(0.0);
  const double ref_abs = r.reference_tolerance.abs.value_or(0.0);
  // content guard: four different angles
  REQUIRE(weight.real[0] != weight.real[3]);

  for (std::size_t q = 0; q < 4; ++q) {
    INFO("angle " << q);
    FieldOperatorInput ray;
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        ray.prt(a, b) = prt.complex[q * 9 + static_cast<std::size_t>(3 * a + b)];
      }
    }
    ray.weight = weight.real[q];
    const Vec3 k(dir.real[3 * q], dir.real[3 * q + 1], dir.real[3 * q + 2]);
    ray.direction_in = k;
    ray.direction_out = k;
    CHECK(std::abs(absorption_factor(ray.prt, ray.weight, k) - s) <= 1e-14);
    const CMat3 m = field_operator(ray);
    // the independent reference sqrt(s) T2 T1 from Byrnes Eq. (6)
    const Interface s1 = fresnel_operator(k, 1.0, n_glass);
    const Interface s2 = fresnel_operator(s1.k_out, n_glass, 1.0);
    const CMat3 own = std::sqrt(s) * s2.t * s1.t;
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        const std::size_t e = q * 9 + static_cast<std::size_t>(3 * a + b);
        CHECK(close(m(a, b), expected.complex[e], rel, abs));
        CHECK(std::abs(m(a, b) - reference.complex[e]) <= ref_abs);
        CHECK(std::abs(m(a, b) - own(a, b)) <= 1e-14);
      }
    }
  }
}

TEST_CASE("field_operator: one interface, absorption, area ratio, Maslov phase, input checks",
          "[field][rays]") {
  const double n = 1.5168;
  for (const double theta_deg : {0.0, 20.0, 70.0}) {
    INFO("theta " << theta_deg);
    const Vec3 k0 = tilted(theta_deg * std::numbers::pi / 180.0);
    const Interface s1 = fresnel_operator(k0, 1.0, n);
    // P after one interface: sqrt(c) T + k_1 k_0^T with c = n cos theta_t / cos theta_i
    // (Byrnes Eq. (21), (22)); planes parallel to the interface give U_2 = T U_1.
    const double c = n * s1.k_out.z() / k0.z();
    FieldOperatorInput one;
    one.prt = std::sqrt(c) * s1.t + (s1.k_out * k0.transpose()).cast<C>();
    one.weight = 0.5 * rtt::field::transverse_prt(one.prt, s1.k_out).squaredNorm();
    one.direction_in = k0;
    one.direction_out = s1.k_out;
    one.n_out = n;
    CHECK(max_abs(field_operator(one) - s1.t) <= 1e-14);
    REQUIRE(std::abs(c - 1.0) > 0.05);  // content guard: sqrt(c) matters, M != P_T

    FieldOperatorInput plate = one;
    const Interface s2 = fresnel_operator(s1.k_out, n, 1.0);
    plate.prt = s2.t * s1.t + (k0 * k0.transpose()).cast<C>();  // c_1 c_2 = 1
    plate.weight = 0.7 * 0.5 * rtt::field::transverse_prt(plate.prt, k0).squaredNorm();
    plate.direction_out = k0;
    plate.n_out = 1.0;
    CHECK(std::abs(absorption_factor(plate.prt, plate.weight, k0) - 0.7) <= 1e-15);
    const CMat3 m = field_operator(plate);
    CHECK(max_abs(m - std::sqrt(0.7) * s2.t * s1.t) <= 1e-14);
    // |J| = 4 halves the amplitude; mu = 1, 2, 3, 5, -1 give -i, -1, i, -i, i
    plate.area_ratio = -4.0;
    const std::array<std::pair<int, C>, 5> phases{{{1, C{0.0, -1.0}},
                                                   {2, C{-1.0, 0.0}},
                                                   {3, C{0.0, 1.0}},
                                                   {5, C{0.0, -1.0}},
                                                   {-1, C{0.0, 1.0}}}};
    for (const auto& [mu, phase] : phases) {
      plate.maslov = mu;
      CHECK(max_abs(field_operator(plate) - 0.5 * phase * m) <= 1e-15);
    }
  }
  FieldOperatorInput bad;
  bad.n_in = 0.0;
  CHECK_THROWS_AS(field_operator(bad), std::invalid_argument);
  bad.n_in = 1.0;
  bad.n_out = std::numeric_limits<double>::infinity();
  CHECK_THROWS_AS(field_operator(bad), std::invalid_argument);
  bad.n_out = 1.0;
  bad.area_ratio = std::numeric_limits<double>::quiet_NaN();
  CHECK_THROWS_AS(field_operator(bad), std::invalid_argument);
  // P = 0 (blocked): s = 0, no division by zero
  CHECK(absorption_factor(CMat3::Zero(), 0.0, Vec3::UnitZ()) == 0.0);
}

TEST_CASE("Fresnel plate fresnel_bk7 at 0, 20 deg, Brewster, 70 deg: operator = T2 T1",
          "[field][rays][reference]") {
  // tests/reference/m3/fresnel_bk7.rtt.json (plate CONST:1.5168 in vacuum, object at
  // infinity) with the field angles of Fieldtracing tests/test_rtt_bridge.py.
  const double n_glass = 1.5168;
  const std::array<double, 4> angles{0.0, 20.0, std::atan(n_glass) * 180.0 / std::numbers::pi,
                                     70.0};
  rtt::model::System model =
      rtt::io::load_system(std::string(RTT_REFERENCE_DIR) + "/m3/fresnel_bk7.rtt.json");
  model.fields.points.clear();
  for (const double a : angles) model.fields.points.push_back({0.0, a, 1.0});
  const rtt::material::MaterialLibrary lib;
  const auto system = rtt::compile::compile(model, lib);
  const auto path = main_path(system);
  const std::array<std::uint16_t, 4> fields{0, 1, 2, 3};
  RayBatch rays = rtt::trace::make_rays(system, path, fields, 0, rtt::trace::SinglePupilPoint{});
  const RayBatch start = rays;
  static_cast<void>(rtt::trace::SequentialTracer{}.trace(system, path, rays));
  REQUIRE(rays.size() == 4);
  for (std::size_t i = 0; i < 4; ++i) {
    INFO("angle " << angles[i]);
    REQUIRE(rays.status()[i] == RayStatus::Alive);
    const Vec3 k0 = tilted(angles[i] * std::numbers::pi / 180.0);
    const Vec3 k_start(start.dir_x()[i], start.dir_y()[i], start.dir_z()[i]);
    REQUIRE((k_start - k0).norm() <= 1e-14);
    const Interface s1 = fresnel_operator(k0, 1.0, n_glass);
    const Interface s2 = fresnel_operator(s1.k_out, n_glass, 1.0);
    const CMat3 t21 = s2.t * s1.t;
    FieldOperatorInput ray;
    ray.prt = rays.prt_matrix(i);
    ray.weight = rays.weight()[i];
    ray.direction_in = k0;
    ray.direction_out = Vec3(rays.dir_x()[i], rays.dir_y()[i], rays.dir_z()[i]);
    CHECK(max_abs(field_operator(ray) - t21) <= 1e-13);
    // power of s and p: the batch's transmission equals |T2 T1 E|^2 (same medium and angle)
    const CVec3 s_state(1.0, 0.0, 0.0);
    const CVec3 p_state = k0.cross(Vec3::UnitX()).cast<C>();
    CHECK(std::abs(transmission(rays, i, s_state) - (t21 * s_state).squaredNorm()) <=
          1e-12 * (t21 * s_state).squaredNorm());
    CHECK(std::abs(transmission(rays, i, p_state) - (t21 * p_state).squaredNorm()) <=
          1e-12 * (t21 * p_state).squaredNorm());
    if (i == 2) CHECK(std::abs(transmission(rays, i, p_state) - 1.0) <= 1e-12);  // Brewster
    if (i == 3) REQUIRE(transmission(rays, i, s_state) < 0.8);  // content guard: real losses
  }
}

namespace {

// Rays of a plane wave in a homogeneous medium with index n and direction k: a 9 x 9 grid on the
// wavefront plane through 0 (basis x and k x x), extended in a straight line to z = 5.
struct PlaneWave {
  RayBatch start;
  RayBatch end;
};

PlaneWave plane_wave(const Vec3& k, double n) {
  const std::size_t count = 81;
  PlaneWave w{RayBatch(count), RayBatch(count)};
  const Vec3 e1 = Vec3::UnitX();
  const Vec3 e2 = k.cross(e1);
  for (std::size_t i = 0; i < count; ++i) {
    const std::size_t row = i / 9;
    const double u = -1.0 + 0.25 * static_cast<double>(i - 9 * row);
    const double v = -1.0 + 0.25 * static_cast<double>(row);
    const Vec3 p = u * e1 + v * e2;
    const double t = (5.0 - p.z()) / k.z();
    const Vec3 q = p + t * k;
    for (RayBatch* b : {&w.start, &w.end}) {
      b->dir_x()[i] = k.x();
      b->dir_y()[i] = k.y();
      b->dir_z()[i] = k.z();
    }
    w.start.pos_x()[i] = p.x();
    w.start.pos_y()[i] = p.y();
    w.start.pos_z()[i] = p.z();
    w.end.pos_x()[i] = q.x();
    w.end.pos_y()[i] = q.y();
    w.end.pos_z()[i] = q.z();
    w.end.opl()[i] = n * t;
  }
  return w;
}

}  // namespace

TEST_CASE("field_from_rays: plane wave without surfaces", "[field][rays]") {
  // Straight rays in a medium: J = 1 / cos gamma from the wavefront plane to z = const, which
  // the flux factor cos gamma compensates; phase k_0 n k . r (Fieldtracing
  // test_plane_wave_without_surfaces).
  const double n = 1.33;
  const double lambda = 0.5;
  const Vec3 k = tilted(0.2);
  const PlaneWave w = plane_wave(k, n);
  RayFieldOptions o;
  o.wavelength_um = lambda;
  o.n_in = n;
  o.n_out = n;
  o.z_plane = 7.0;
  o.jones = CVec3(0.0, C{0.0, 1.0}, 0.0);
  const RayField r = field_from_rays(w.start, w.end, o);
  REQUIRE(r.field.size() == 81);
  REQUIRE(r.meshed.size() == 81);
  const double k0 = 2.0 * std::numbers::pi / (lambda * 1e-3);
  const CVec3 expected(0.0, C{0.0, k.z()}, C{0.0, -k.y()});  // (0, i, 0) projected, normalised
  for (std::size_t i = 0; i < 81; ++i) {
    INFO("ray " << i);
    CHECK(r.field.status[i] == SampleStatus::Ok);
    CHECK(std::abs(r.jacobian.determinant[i] - 1.0 / k.z()) <= 1e-12);
    CHECK((r.field.amplitude[i] - expected).cwiseAbs().maxCoeff() <= 1e-12);
    const Vec2 g = k0 * n * Vec2(k.x(), k.y());
    CHECK((r.field.gradient[i] - g).norm() <= 1e-14 * g.norm());
    const Vec2& p = r.field.points[i];
    const double plane = k0 * n * (p.x() * k.x() + p.y() * k.y() + 7.0 * k.z());
    CHECK(std::abs(r.field.phase[i] - plane) <= 1e-8);
    CHECK(r.field.hessian[i].cwiseAbs().maxCoeff() <= 1e-6);
  }
  CHECK(r.field.wavelength_um == lambda);
  CHECK(r.field.refractive_index == n);
  CHECK_NOTHROW(rtt::field::validate(r.field));
}

TEST_CASE("field_from_rays: status of rays that did not arrive (maintainer's decision on #467)",
          "[field][rays]") {
  const Vec3 k = tilted(0.1);
  PlaneWave w = plane_wave(k, 1.0);
  // rays on the rim of the grid, so the mesh of the others has no hole
  const std::array<std::pair<std::size_t, RayStatus>, 7> lost{{{0, RayStatus::Vignetted},
                                                               {1, RayStatus::Absorbed},
                                                               {2, RayStatus::Tir},
                                                               {3, RayStatus::Evanescent},
                                                               {4, RayStatus::Missed},
                                                               {5, RayStatus::NoConvergence},
                                                               {6, RayStatus::EventImpossible}}};
  for (const auto& [i, s] : lost) w.end.status()[i] = s;
  w.end.weight()[7] = 0.0;  // alive but blocked
  w.end.dir_x()[8] = 1.0;   // alive but parallel to the plane
  w.end.dir_y()[8] = 0.0;
  w.end.dir_z()[8] = 0.0;
  RayFieldOptions o;
  o.wavelength_um = 0.5;
  o.z_plane = 7.0;
  const RayField r = field_from_rays(w.start, w.end, o);
  const std::array<SampleStatus, 9> expected{
      SampleStatus::OutsideStop, SampleStatus::OutsideStop, SampleStatus::TotalReflection,
      SampleStatus::Evanescent,  SampleStatus::RayLost,     SampleStatus::RayLost,
      SampleStatus::RayLost,     SampleStatus::OutsideStop, SampleStatus::RayLost};
  for (std::size_t i = 0; i < 9; ++i) {
    INFO("ray " << i);
    CHECK(r.field.status[i] == expected[i]);
    CHECK(std::isnan(r.field.points[i].x()));
    CHECK(std::isnan(r.field.phase[i]));
    CHECK(std::isnan(r.field.amplitude[i](0).real()));
  }
  REQUIRE(r.meshed.size() == 72);
  CHECK(r.meshed.front() == 9);
  CHECK(r.jacobian.determinant.size() == 72);
  for (std::size_t i = 9; i < 81; ++i) CHECK(r.field.status[i] == SampleStatus::Ok);
  CHECK_NOTHROW(rtt::field::validate(r.field));
}

TEST_CASE("field_from_rays: input checks", "[field][rays]") {
  const PlaneWave w = plane_wave(tilted(0.1), 1.0);
  RayFieldOptions o;
  o.wavelength_um = 0.5;
  CHECK_NOTHROW(field_from_rays(w.start, w.end, o));
  RayBatch shorter = w.end;
  shorter.resize(80);
  CHECK_THROWS_AS(field_from_rays(w.start, shorter, o), std::invalid_argument);
  for (const double bad : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN()}) {
    RayFieldOptions b = o;
    b.wavelength_um = bad;
    CHECK_THROWS_AS(field_from_rays(w.start, w.end, b), std::invalid_argument);
    b = o;
    b.n_out = bad;
    CHECK_THROWS_AS(field_from_rays(w.start, w.end, b), std::invalid_argument);
  }
  RayFieldOptions b = o;
  b.z_plane = std::numeric_limits<double>::infinity();
  CHECK_THROWS_AS(field_from_rays(w.start, w.end, b), std::invalid_argument);
  b = o;
  const Vec3 k = tilted(0.1);
  b.jones = k.cast<C>();  // along k_0: nothing transverse
  CHECK_THROWS_AS(field_from_rays(w.start, w.end, b), std::invalid_argument);
  RayBatch skew = w.start;  // not a plane wave
  skew.dir_x()[40] = 1e-6;
  CHECK_THROWS_AS(field_from_rays(skew, w.end, o), std::invalid_argument);
}

TEST_CASE("field_from_rays: Hessian of an astigmatic, rotated converging wave", "[field][rays]") {
  // A plane wave along +z leaves z = 0 with the phase psi_1 = k (c . rho - rho^T A rho / 2): a
  // tilt c = (0.3, 0.2) and a thin astigmatic lens (focal lengths 8 and 12 mm, axes turned by
  // 30 degrees); directions (g, k_z) / k with g = grad psi_1 = k (c - A rho). The tilt makes
  // g g^T / k_z^3 large, so the order of the product below matters. In vacuum g stays constant
  // along the ray, so on z = d the Hessian is H_2 = H_1 (d rho_2 / d rho_1)^-1 with H_1 = -k A and
  // d rho_2 / d rho_1 = I + d (I / k_z + g g^T / k_z^3) H_1 (chain rule; docs/quellen.md, row of
  // the landing point, #466).
  const double lambda = 0.5;
  const double k = 2.0 * std::numbers::pi / (lambda * 1e-3);
  const double d = 2.0;
  const double turn = std::numbers::pi / 6.0;
  rtt::field::Mat2 rot;
  rot << std::cos(turn), -std::sin(turn), std::sin(turn), std::cos(turn);
  const rtt::field::Mat2 a =
      rot * Eigen::Vector2d(1.0 / 8.0, 1.0 / 12.0).asDiagonal() * rot.transpose();
  const std::size_t side = 41;
  RayBatch start(side * side);
  RayBatch end(side * side);
  std::vector<rtt::field::Mat2> analytic(side * side);
  std::vector<rtt::field::Mat2> swapped(side * side);
  for (std::size_t i = 0; i < side * side; ++i) {
    const std::size_t row = i / side;
    const Vec2 rho(-1.0 + 0.05 * static_cast<double>(i - side * row),
                   -1.0 + 0.05 * static_cast<double>(row));
    const Vec2 g = k * (Vec2(0.3, 0.2) - a * rho);
    const double kz = std::sqrt(k * k - g.squaredNorm());
    for (RayBatch* b : {&start, &end}) {
      b->pos_x()[i] = rho.x();
      b->pos_y()[i] = rho.y();
    }
    end.dir_x()[i] = g.x() / k;
    end.dir_y()[i] = g.y() / k;
    end.dir_z()[i] = kz / k;
    const rtt::field::Mat2 h1 = -k * a;
    const rtt::field::Mat2 kk =
        rtt::field::Mat2::Identity() / kz + g * g.transpose() / (kz * kz * kz);
    const rtt::field::Mat2 map = rtt::field::Mat2::Identity() + d * kk * h1;
    const double det = map(0, 0) * map(1, 1) - map(0, 1) * map(1, 0);
    rtt::field::Mat2 inv;
    inv << map(1, 1) / det, -map(0, 1) / det, -map(1, 0) / det, map(0, 0) / det;
    analytic[i] = h1 * inv;
    swapped[i] = inv * h1;
  }
  RayFieldOptions o;
  o.wavelength_um = lambda;
  o.z_plane = d;
  const RayField r = field_from_rays(start, end, o);
  double worst = 0.0;
  double order = 0.0;
  for (std::size_t i = 0; i < side * side; ++i) {
    const Vec2 rho(start.pos_x()[i], start.pos_y()[i]);
    if (rho.norm() > 0.7) continue;  // the two-ring fit is one-sided near the rim
    REQUIRE(r.field.status[i] == SampleStatus::Ok);
    const double scale = analytic[i].norm();
    worst = std::max(worst, (r.field.hessian[i] - analytic[i]).norm() / scale);
    order = std::max(order, (swapped[i] - analytic[i]).norm() / scale);
  }
  // Fit error O(h^2): measured 2.3e-4 at h = 0.1 mm and 5.9e-5 at h = 0.05 mm (relative).
  CHECK(worst <= 2e-4);
  REQUIRE(order >= 2e-3);  // content guard: the product in the other order differs by 4.2e-3
}

namespace {

// Geometric field after a focus from a converging wave u(rho) = exp(-|rho|^2 / (2 sigma^2))
// exp(-i k (R - f)), R = sqrt(|rho|^2 + f^2), in vacuum (k = k_0), propagated by d = 2 f: the ray
// from rho_1 lands at -rho_1 (the full sphere, or a cylinder in x when `line` is set), with path
// length 2 R. Rays on the grid points rho_1 = (i - n/2) step, i = n/2 + stride m; the amplitude
// U(rho_1) e^(i k 2 R) e_out^H M e_in with M = field_operator (P = I, no interface) and J, mu
// from mesh_jacobian of the cloud.
struct FocusCase {
  std::size_t n;  // grid samples per axis
  double step;    // mm
  double sigma;   // mm
  double f;       // focal length in mm
  int stride;     // ray spacing in grid steps
  int half;       // rays per side along x
  bool line;      // line focus (cylinder in x) instead of a point focus
  int expected_maslov;
};

struct GeometricRay {
  std::ptrdiff_t ix;  // landing grid index along x
  std::ptrdiff_t iy;  // landing grid index along y (unused for the line focus)
  C value;            // geometric field
  int maslov;
  double jacobian;
};

std::vector<GeometricRay> geometric_focus(const FocusCase& c, double k) {
  std::vector<Vec2> start;
  std::vector<Vec2> landing;
  std::vector<std::array<std::ptrdiff_t, 2>> index;
  const auto centre = static_cast<std::ptrdiff_t>(c.n / 2);
  for (int my = -c.half; my <= c.half; ++my) {
    for (int mx = -c.half; mx <= c.half; ++mx) {
      const auto dx = static_cast<std::ptrdiff_t>(c.stride) * mx;
      const auto dy = static_cast<std::ptrdiff_t>(c.stride) * my;
      const Vec2 p(static_cast<double>(dx) * c.step, static_cast<double>(dy) * c.step);
      start.push_back(p);
      landing.emplace_back(-p.x(), c.line ? p.y() : -p.y());
      index.push_back({centre - dx, centre - dy});
    }
  }
  const auto cloud = rtt::field::mesh_jacobian(start, landing);
  std::vector<GeometricRay> out;
  for (std::size_t j = 0; j < start.size(); ++j) {
    if (cloud.valid[j] == 0U) continue;
    const Vec2& p = start[j];
    const double r2 = c.line ? p.x() * p.x() : p.squaredNorm();
    const double big_r = std::sqrt(r2 + c.f * c.f);
    const Vec3 dir = c.line ? Vec3(-p.x(), 0.0, c.f) / big_r : Vec3(-p.x(), -p.y(), c.f) / big_r;
    FieldOperatorInput ray;  // P = I: a straight ray in one medium, weight 1, s = 1
    ray.direction_in = dir;
    ray.direction_out = dir;
    ray.area_ratio = cloud.determinant[j];
    ray.maslov = cloud.maslov[j];
    const CMat3 m = field_operator(ray);
    const Vec3 e = (Vec3::UnitY() - dir * dir.y()).normalized();  // transverse to the ray
    const C factor = e.cast<C>().dot(m * e.cast<C>());
    const C u1 = std::exp(-r2 / (2.0 * c.sigma * c.sigma)) * std::exp(C{0.0, -k * (big_r - c.f)});
    out.push_back({index[j][0], index[j][1], u1 * std::exp(C{0.0, 2.0 * k * big_r}) * factor,
                   cloud.maslov[j], cloud.determinant[j]});
  }
  return out;
}

std::vector<C> converging(const FocusCase& c, double k, bool two_d) {
  const std::vector<double> x = rtt::field::centered_grid(c.n, c.step);
  const std::size_t rows = two_d ? c.n : 1;
  std::vector<C> u(rows * c.n);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t col = 0; col < c.n; ++col) {
      const double r2 = x[col] * x[col] + (two_d ? x[r] * x[r] : 0.0);
      const double big_r = std::sqrt(r2 + c.f * c.f);
      u[r * c.n + col] =
          std::exp(-r2 / (2.0 * c.sigma * c.sigma)) * std::exp(C{0.0, -k * (big_r - c.f)});
    }
  }
  return u;
}

}  // namespace

TEST_CASE("Maslov phase exp(-i pi mu / 2) through a line focus and a point focus",
          "[field][rays][maslov]") {
  // The geometric field after the focus (mu from mesh_jacobian, phase factor of field_operator)
  // against the exact angular spectrum. The geometric field is the leading term of the
  // stationary phase; the next term is O(1 / N_F) (Stamnes Eq. (0.8.13)-(0.8.15)), N_F =
  // sigma^2 / (lambda f). Measured with NumPy: 0.013 at N_F = 12.5 and 0.0032 at N_F = 50 (line
  // focus, so about 0.16 / N_F), 0.041 at N_F = 7.8 (point focus, about 0.32 / N_F); the bounds
  // are about twice that. A wrong mu changes the field by sqrt(2) or 2.
  const double k = 2.0 * std::numbers::pi / 0.5e-3;
  SECTION("line focus: mu = 1, J = -1 (1D angular spectrum; the field is uniform in y)") {
    const FocusCase c{1024, 2.0 / 1024.0, 0.25, 10.0, 8, 16, true, 1};
    const std::vector<C> wave =
        rtt::field::angular_spectrum(converging(c, k, false), c.step, k, 2.0 * c.f);
    const auto rays = geometric_focus(c, k);
    REQUIRE(rays.size() > 100);
    double worst = 0.0;
    double worst_without = 0.0;
    for (const auto& r : rays) {
      CHECK(r.maslov == c.expected_maslov);
      CHECK(std::abs(r.jacobian + 1.0) <= 1e-12);
      const C w = wave[static_cast<std::size_t>(r.ix)];
      worst = std::max(worst, std::abs(r.value - w));
      worst_without = std::max(worst_without, std::abs(r.value * C{0.0, 1.0} - w));
    }
    CHECK(worst <= 0.03);
    CHECK(worst_without >= 1.0);  // content guard: mu = 0 would not match
  }
  SECTION("point focus: mu = 2, J = 1 (2D angular spectrum)") {
    const FocusCase c{256, 1.0 / 256.0, 0.125, 4.0, 4, 8, false, 2};
    const std::vector<C> wave =
        rtt::field::angular_spectrum(converging(c, k, true), c.n, c.step, k, 2.0 * c.f);
    const auto rays = geometric_focus(c, k);
    REQUIRE(rays.size() > 100);
    double worst = 0.0;
    double worst_without = 0.0;
    for (const auto& r : rays) {
      CHECK(r.maslov == c.expected_maslov);
      CHECK(std::abs(r.jacobian - 1.0) <= 1e-12);
      const C w = wave[static_cast<std::size_t>(r.iy) * c.n + static_cast<std::size_t>(r.ix)];
      worst = std::max(worst, std::abs(r.value - w));
      worst_without = std::max(worst_without, std::abs(-r.value - w));
    }
    CHECK(worst <= 0.06);
    CHECK(worst_without >= 1.0);  // content guard: mu = 0 would not match
  }
}

TEST_CASE("singlet_const: phase against the OPD of rtt-analysis", "[field][rays][reference]") {
  // Fieldtracing test_phase_matches_raytatouille_opd: each ray is extended from z = 60 mm
  // backwards to the reference sphere; W = OPL(chief) - OPL in waves.
  const auto system = singlet();
  const auto path = main_path(system);
  const rtt::trace::GridPupil pupil{21};
  const RayField r = trace_field(system, path, pupil, kZPlane);
  const std::uint16_t wl = system.reference_wavelength();
  const auto opd = rtt::analysis::opd_points(system, path, 0, wl, pupil);
  REQUIRE(opd.points.size() == r.field.size());
  const double lambda_mm = system.wavelengths_um()[wl] * 1e-3;
  const double k0 = 2.0 * std::numbers::pi / lambda_mm;
  const double n_air = r.field.refractive_index;
  REQUIRE(n_air > 1.0);  // absolute index of air (Ciddor)
  std::vector<double> opl(r.field.size());
  std::size_t chief = 0;
  for (std::size_t i = 0; i < r.field.size(); ++i) {
    REQUIRE(r.field.status[i] == SampleStatus::Ok);
    const Vec2 kp = r.field.gradient[i] / (k0 * n_air);
    const Vec3 dir(kp.x(), kp.y(), std::sqrt(1.0 - kp.squaredNorm()));
    const Vec3 p = Vec3(r.field.points[i].x(), r.field.points[i].y(), kZPlane) - opd.sphere.centre;
    const double b = dir.dot(p);
    const double s =
        -b - std::sqrt(b * b - (p.squaredNorm() - opd.sphere.radius * opd.sphere.radius));
    opl[i] = r.field.phase[i] / k0 + n_air * s;
    const auto& q = opd.points[i];
    if (q.px * q.px + q.py * q.py <
        opd.points[chief].px * opd.points[chief].px + opd.points[chief].py * opd.points[chief].py) {
      chief = i;
    }
  }
  double worst = 0.0;
  double aberration = 0.0;
  for (std::size_t i = 0; i < r.field.size(); ++i) {
    REQUIRE(opd.points[i].status == RayStatus::Alive);
    const double w = (opl[chief] - opl[i]) / lambda_mm;
    worst = std::max(worst, std::abs(w - opd.points[i].w));
    aberration = std::max(aberration, std::abs(opd.points[i].w));
  }
  REQUIRE(aberration > 1.0);  // content guard: several waves of spherical aberration
  CHECK(worst < 1e-8);
}

TEST_CASE("singlet_const: power over the landing triangles equals the transmission",
          "[field][rays][reference]") {
  // Fieldtracing test_power_is_conserved: input power n_in |U_in|^2 dA per triangle in the
  // wavefront plane times the mean transmission of its rays, against the output power
  // n_out k_z |U|^2 dA on the landing triangles (vertex means, O(h^2) on both sides).
  const auto system = singlet();
  const auto path = main_path(system);
  const rtt::trace::GridPupil pupil{41};
  for (const std::uint16_t field : {std::uint16_t{0}, std::uint16_t{2}}) {
    INFO("field " << field);
    TraceFieldOptions options;
    options.field = field;
    const RayField r = trace_field(system, path, pupil, kZPlane, options);
    const std::array<std::uint16_t, 1> fields{field};
    RayBatch rays =
        rtt::trace::make_rays(system, path, fields, system.reference_wavelength(), pupil);
    const RayBatch start = rays;
    static_cast<void>(rtt::trace::SequentialTracer{}.trace(system, path, rays));
    REQUIRE(r.meshed.size() == rays.size());
    const Vec3 k0(start.dir_x()[0], start.dir_y()[0], start.dir_z()[0]);
    const Vec3 x_perp = k0.cross(Vec3::UnitX().cross(k0)).normalized();
    const CVec3 jones = x_perp.cast<C>();
    std::vector<double> t(rays.size());
    for (std::size_t i = 0; i < rays.size(); ++i) {
      REQUIRE(rays.status()[i] == RayStatus::Alive);
      t[i] = transmission(rays, i, jones);
    }
    REQUIRE(*std::min_element(t.begin(), t.end()) < 0.95);  // content guard: Fresnel losses
    const double n = r.field.refractive_index;
    const double n_in =
        rtt::paraxial::first_order(system, path, system.reference_wavelength()).object_index;
    const double k = 2.0 * std::numbers::pi / (r.field.wavelength_um * 1e-3) * n;
    double expected = 0.0;
    double got = 0.0;
    for (const auto& tri : r.jacobian.triangles) {
      std::array<Vec3, 3> a;
      std::array<Vec2, 3> b;
      double mean_t = 0.0;
      double mean_density = 0.0;
      for (std::size_t v = 0; v < 3; ++v) {
        const std::size_t i = r.meshed[tri[v]];
        a[v] = Vec3(start.pos_x()[i], start.pos_y()[i], start.pos_z()[i]);
        b[v] = r.field.points[i];
        mean_t += t[i] / 3.0;
        const double kz = std::sqrt(1.0 - (r.field.gradient[i] / k).squaredNorm());
        mean_density += n * kz * r.field.amplitude[i].squaredNorm() / 3.0;
      }
      const double area_in = 0.5 * (a[1] - a[0]).cross(a[2] - a[0]).norm();
      const Vec2 u = b[1] - b[0];
      const Vec2 v = b[2] - b[0];
      const double area_out = 0.5 * std::abs(u.x() * v.y() - u.y() * v.x());
      expected += n_in * area_in * mean_t;
      got += area_out * mean_density;
    }
    CHECK(std::abs(got - expected) <= 3e-4 * expected);
  }
}

TEST_CASE("singlet_const with a smaller front aperture: vignetted rays are OutsideStop",
          "[field][rays]") {
  // The front surface L1.S1 gets radius 8 mm instead of 12.7 mm, so the outer rays of the
  // 20 mm pupil end Vignetted there.
  std::string text = read_text(std::string(RTT_REFERENCE_DIR) + "/m1/singlet_const.rtt.json");
  const std::string from = R"("aperture": {"type": "circular", "radius": 12.7})";
  const auto at = text.find(from);
  REQUIRE(at != std::string::npos);
  text.replace(at, from.size(), R"("aperture": {"type": "circular", "radius": 8.0})");
  const auto system = compile_text(text);
  const auto path = main_path(system);
  const rtt::trace::GridPupil pupil{21};
  const RayField r = trace_field(system, path, pupil, kZPlane);
  const std::array<std::uint16_t, 1> fields{0};
  RayBatch rays = rtt::trace::make_rays(system, path, fields, system.reference_wavelength(), pupil);
  static_cast<void>(rtt::trace::SequentialTracer{}.trace(system, path, rays));
  REQUIRE(r.field.size() == rays.size());
  std::size_t vignetted = 0;
  std::size_t meshed = 0;
  for (std::size_t i = 0; i < rays.size(); ++i) {
    INFO("ray " << i);
    if (rays.status()[i] == RayStatus::Vignetted) {
      ++vignetted;
      CHECK(r.field.status[i] == SampleStatus::OutsideStop);
      CHECK(std::isnan(r.field.points[i].x()));
      CHECK(std::isnan(r.field.phase[i]));
    } else {
      REQUIRE(rays.status()[i] == RayStatus::Alive);
      REQUIRE(meshed < r.meshed.size());
      CHECK(r.meshed[meshed++] == i);
      CHECK(r.field.status[i] != SampleStatus::OutsideStop);
      CHECK(std::isfinite(r.field.phase[i]));
    }
  }
  REQUIRE(vignetted > 0);  // content guard
  CHECK(meshed == r.meshed.size());
  CHECK(r.jacobian.valid.size() == meshed);
}
