// Geometric propagation (#470; ADR 0059; geometric.hpp).
//
// Reference file geometric_propagation_astigmatic (Fieldtracing): `expected` is the same
// algorithm (rel 1e-12, abs 1e-14), before (d = 10 mm) and between (d = 40 mm) the line foci of
// a tilted astigmatic quadratic phase. Independent: a spherical wave is a pencil of straight
// rays through its centre, so its geometric propagation is known exactly (Stamnes, PHYS 261 Part
// 2, Eq. (0.1.6), (0.1.7): the local wave vector (grad psi, k_z) is the ray direction). A wave
// diverging from a point at distance a behind the plane lands at rho (a + d) / a, J = ((a + d) /
// a)^2, path length r = d R / a (R = sqrt(a^2 + rho^2)), and the new phase is the sphere about
// the same point; a wave converging to the focus at f has J = ((f - d) / f)^2 and mu = 2 behind
// the focus (Gouy phase -pi). And the chain PFT -> angular spectrum -> inverse PFT (Fieldtracing
// tests/test_chain.py) reproduces the propagation as an algebraic identity (Legendre transform).

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "field_reference.hpp"
#include "rtt/field/geometric.hpp"
#include "rtt/field/pft.hpp"

using rtt::field::CVec3;
using rtt::field::Domain;
using rtt::field::GeometricResult;
using rtt::field::GridlessField;
using rtt::field::Mat2;
using rtt::field::SampleStatus;
using rtt::field::Vec2;
using rtt::field::test::Array;
using rtt::field::test::decode_array;
using rtt::field::test::load_field_reference;
using C = std::complex<double>;

namespace {

constexpr double kLambdaUm = 0.5;
const double kK = 2.0 * std::numbers::pi / (kLambdaUm * 1e-3);

bool close(double a, double b, double rel, double abs) {
  return std::abs(a - b) <= abs + rel * std::abs(b);
}

bool close(C a, C b, double rel, double abs) {
  return std::abs(a - b) <= abs + rel * std::abs(b);
}

/// p p^T, written out: GCC 13 at -O3 reports -Wnull-dereference in Eigen's vectorised product of
/// a transpose (#366).
Mat2 outer(const Vec2& p) {
  return Mat2{{p.x() * p.x(), p.x() * p.y()}, {p.y() * p.x(), p.y() * p.y()}};
}

GridlessField empty_field(std::size_t n) {
  GridlessField f;
  f.points.resize(n);
  f.phase.resize(n);
  f.gradient.resize(n);
  f.hessian.resize(n);
  f.amplitude.assign(n, CVec3(C(1.0, 0.0), C(0.0, 0.0), C(0.0, 0.0)));
  f.status.assign(n, SampleStatus::Ok);
  f.wavelength_um = kLambdaUm;
  return f;
}

/// psi = s k (R - a), R = sqrt(a^2 + rho^2): s = +1 diverges from the point (0, 0, -a), s = -1
/// converges to (0, 0, a); gradient s k rho / R, Hessian s k (I / R - rho rho^T / R^3).
GridlessField sphere(const std::vector<Vec2>& points, double a, double s) {
  GridlessField f = empty_field(points.size());
  for (std::size_t i = 0; i < points.size(); ++i) {
    const Vec2& p = points[i];
    const double r = std::sqrt(a * a + p.squaredNorm());
    f.points[i] = p;
    f.phase[i] = s * kK * (r - a);
    f.gradient[i] = s * kK * p / r;
    f.hessian[i] = s * kK * (Mat2::Identity() / r - outer(p) / (r * r * r));
    f.amplitude[i] = CVec3(C(1.0, 0.2), C(-0.3, 0.1), C(0.05, 0.0)) * std::exp(-p.squaredNorm());
  }
  return f;
}

std::vector<Vec2> grid_points(double half, std::size_t n) {
  std::vector<Vec2> out;
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t c = 0; c < n; ++c) {
      const double step = 2.0 * half / static_cast<double>(n - 1);
      out.emplace_back(-half + step * static_cast<double>(c),
                       -half + step * static_cast<double>(r));
    }
  }
  return out;
}

/// The angular spectrum on a frequency cloud (Fieldtracing `chain.angular_spectrum`): F gains
/// exp(i k_z dz) (Stamnes Eq. (0.1.5)), so psi~ += k_z dz, grad psi~ -= dz k / k_z, Hessian -=
/// dz (I / k_z + k k^T / k_z^3); the residual is unchanged.
GridlessField angular_spectrum_cloud(GridlessField f, double dz) {
  for (std::size_t i = 0; i < f.size(); ++i) {
    const Vec2& k = f.points[i];
    const double kz = std::sqrt(kK * kK - k.squaredNorm());
    f.phase[i] += kz * dz;
    f.gradient[i] -= dz * k / kz;
    f.hessian[i] -= dz * (Mat2::Identity() / kz + outer(k) / (kz * kz * kz));
  }
  return f;
}

}  // namespace

TEST_CASE("geometric_propagation_astigmatic: against the reference file", "[field][geometric]") {
  const auto r = load_field_reference(std::string(RTT_REFERENCE_DIR) +
                                      "/field/geometric_propagation_astigmatic.result.json");
  const Array pts = decode_array(r.inputs.at("points_mm"), "/inputs/points_mm");
  const Array c = decode_array(r.inputs.at("c_per_mm2"), "/inputs/c_per_mm2");
  REQUIRE(pts.shape == std::vector<std::size_t>{4, 2});
  const Mat2 curvature{{c.real[0], c.real[1]}, {c.real[2], c.real[3]}};
  GridlessField f = empty_field(4);
  for (std::size_t i = 0; i < 4; ++i) {
    f.points[i] = Vec2(pts.real[2 * i], pts.real[2 * i + 1]);
    f.phase[i] = 0.0;
    f.gradient[i] =
        Vec2(f.points[i].dot(curvature.col(0)), f.points[i].dot(curvature.col(1)));  // pts @ c
    f.hessian[i] = curvature;
  }
  REQUIRE(r.tolerance.rel.has_value());
  REQUIRE(r.tolerance.abs.has_value());
  const double rel = r.tolerance.rel.value_or(0.0);
  const double abs = r.tolerance.abs.value_or(0.0);
  int maslov_seen = 0;
  for (const double d : {10.0, 40.0}) {
    const std::string key = d == 10.0 ? "d10" : "d40";
    const std::string at = "/expected/" + key;
    const nlohmann::json& e = r.expected.at(key);
    const Array points = decode_array(e.at("points_mm"), at + "/points_mm");
    const Array amplitude = decode_array(e.at("amplitude"), at + "/amplitude");
    const Array phase = decode_array(e.at("phase"), at + "/phase");
    const Array jacobian = decode_array(e.at("jacobian"), at + "/jacobian");
    const Array maslov = decode_array(e.at("maslov"), at + "/maslov");
    const Array hessian = decode_array(e.at("hessian_per_mm2"), at + "/hessian_per_mm2");
    const GeometricResult g = rtt::field::propagate(f, d);
    for (std::size_t i = 0; i < 4; ++i) {
      INFO("d = " << d << ", sample " << i);
      CHECK(g.field.status[i] != SampleStatus::Evanescent);
      CHECK(close(g.field.points[i].x(), points.real[2 * i], rel, abs));
      CHECK(close(g.field.points[i].y(), points.real[2 * i + 1], rel, abs));
      CHECK(close(g.field.amplitude[i][0], amplitude.complex[i], rel, abs));
      CHECK(g.field.amplitude[i][1] == C(0.0, 0.0));
      CHECK(close(g.field.phase[i], phase.real[i], rel, abs));
      CHECK(close(g.jacobian[i], jacobian.real[i], rel, abs));
      CHECK(g.maslov[i] == maslov.integer[i]);
      for (std::size_t j = 0; j < 4; ++j) {
        CHECK(close(g.field.hessian[i](static_cast<int>(j / 2), static_cast<int>(j % 2)),
                    hessian.real[4 * i + j], rel, abs));
      }
      CHECK(g.field.gradient[i] == f.gradient[i]);
      maslov_seen = std::max(maslov_seen, g.maslov[i]);
    }
    // content guard: before the line foci no caustic was crossed, between them one
    CHECK(maslov_seen == (d == 10.0 ? 0 : 1));
  }
}

TEST_CASE("propagate: a spherical wave is a pencil of straight rays", "[field][geometric]") {
  const std::vector<Vec2> pts = grid_points(2.0, 7);
  SECTION("diverging from a point 25 mm behind the plane") {
    const double a = 25.0;
    const double d = 15.0;
    const GridlessField f = sphere(pts, a, 1.0);
    const GeometricResult g = rtt::field::propagate(f, d);
    for (std::size_t i = 0; i < pts.size(); ++i) {
      INFO("sample " << i);
      const double big_r = std::sqrt(a * a + pts[i].squaredNorm());
      const Vec2 landing = pts[i] * (a + d) / a;
      CHECK(g.field.status[i] == SampleStatus::Ok);
      CHECK((g.field.points[i] - landing).norm() < 1e-12);
      CHECK(close(g.jacobian[i], (a + d) * (a + d) / (a * a), 1e-12, 0.0));
      CHECK(g.maslov[i] == 0);
      // psi_2 = psi_1 + k r, r = d R / a; equal to the sphere about the same point at landing
      CHECK(close(g.field.phase[i], f.phase[i] + kK * d * big_r / a, 1e-12, 0.0));
      const double r2 = std::sqrt((a + d) * (a + d) + landing.squaredNorm());
      CHECK(close(g.field.phase[i], kK * (r2 - (a + d)) + kK * d, 1e-11, 0.0));
      const Mat2 h_expected = kK * (Mat2::Identity() / r2 - outer(landing) / (r2 * r2 * r2));
      CHECK((g.field.hessian[i] - h_expected).norm() < 1e-10 * h_expected.norm());
      CHECK((g.field.amplitude[i] - f.amplitude[i] * (a / (a + d))).norm() <
            1e-13 * f.amplitude[i].norm());
    }
  }
  SECTION("converging, behind the focus: mu = 2 and the factor -1") {
    const double f_mm = 20.0;
    const double d = 30.0;
    const GridlessField f = sphere(pts, f_mm, -1.0);
    const GeometricResult g = rtt::field::propagate(f, d);
    const double scale = (f_mm - d) / f_mm;  // -1/2: through the focus, inverted
    for (std::size_t i = 0; i < pts.size(); ++i) {
      INFO("sample " << i);
      CHECK(g.field.status[i] == SampleStatus::Ok);
      CHECK((g.field.points[i] - pts[i] * scale).norm() < 1e-12);
      CHECK(close(g.jacobian[i], scale * scale, 1e-12, 0.0));
      CHECK(g.maslov[i] == 2);
      const CVec3 expected = -f.amplitude[i] / std::abs(scale);  // exp(-i pi) / sqrt|J|
      CHECK((g.field.amplitude[i] - expected).norm() < 1e-13 * expected.norm());
    }
  }
}

TEST_CASE("PFT -> angular spectrum -> inverse PFT equals geometric propagation",
          "[field][geometric][pft]") {
  // Fieldtracing test_chain.py: sphere (f = 25 mm) and a tilted astigmatic quadratic phase, in
  // front of and behind the foci (mu = 2 for the sphere, 1 for the astigmatic wave at 40 mm).
  const std::vector<Vec2> pts = grid_points(2.0, 21);
  const Mat2 c{{-400.0, 60.0}, {60.0, -250.0}};
  GridlessField tilted = empty_field(pts.size());
  for (std::size_t i = 0; i < pts.size(); ++i) {
    tilted.points[i] = pts[i];
    tilted.phase[i] = 0.5 * pts[i].dot(c * pts[i]);
    tilted.gradient[i] = c * pts[i];
    tilted.hessian[i] = c;
    tilted.amplitude[i] =
        CVec3(C(0.0, 0.0), C(1.0, 0.0), C(0.1, -0.2)) * std::exp(-pts[i].squaredNorm() / 4.0);
  }
  const GridlessField spherical = sphere(pts, 25.0, -1.0);
  int maslov_max = 0;
  for (const GridlessField* field : std::array<const GridlessField*, 2>{&spherical, &tilted}) {
    for (const double d : {10.0, 40.0}) {
      INFO((field == &spherical ? "sphere" : "tilted") << ", d = " << d);
      const GridlessField spectrum = rtt::field::pft(*field).field;
      const GridlessField back = rtt::field::inverse_pft(angular_spectrum_cloud(spectrum, d)).field;
      const GeometricResult ref = rtt::field::propagate(*field, d);
      double amp = 0.0;
      double pos = 0.0;
      double phase = 0.0;
      double hess = 0.0;
      for (std::size_t i = 0; i < pts.size(); ++i) {
        REQUIRE(back.status[i] == SampleStatus::Ok);
        pos = std::max(pos, (back.points[i] - ref.field.points[i]).norm());
        amp = std::max(amp, (back.amplitude[i] - ref.field.amplitude[i]).norm());
        phase = std::max(
            phase, std::abs(back.phase[i] - ref.field.phase[i]) / std::abs(ref.field.phase[i]));
        hess = std::max(
            hess, (back.hessian[i] - ref.field.hessian[i]).norm() / ref.field.hessian[i].norm());
        maslov_max = std::max(maslov_max, ref.maslov[i]);
      }
      CHECK(pos < 1e-12);
      CHECK(amp < 1e-10);
      CHECK(phase < 1e-12);
      CHECK(hess < 1e-9);
    }
  }
  CHECK(maslov_max == 2);  // content guard: the chain passes through foci
}

TEST_CASE("propagate: status of the samples", "[field][geometric]") {
  GridlessField f = empty_field(4);
  for (std::size_t i = 0; i < 4; ++i) {
    f.points[i] = Vec2(0.1 * static_cast<double>(i), 0.0);
    f.hessian[i] = Mat2::Zero();
  }
  f.gradient[1] = Vec2(1.01 * kK, 0.0);  // beyond k: evanescent
  f.status[2] = SampleStatus::RayLost;
  f.hessian[3] = -Mat2::Identity() * kK / 10.0;  // focus at 10 mm: J = 0.0001 at 9.9 mm
  const GeometricResult g = rtt::field::propagate(f, 9.9);
  CHECK(g.field.status[0] == SampleStatus::Ok);
  CHECK(g.jacobian[0] == 1.0);
  CHECK(g.field.status[1] == SampleStatus::Evanescent);
  CHECK(std::isnan(g.field.points[1].x()));
  CHECK(std::isnan(g.jacobian[1]));
  CHECK(g.field.status[2] == SampleStatus::RayLost);
  CHECK(std::isnan(g.field.phase[2]));
  CHECK(std::isnan(std::real(g.field.amplitude[2][0])));
  CHECK(g.field.status[3] == SampleStatus::Caustic);
  CHECK(std::isfinite(g.jacobian[3]));
  // the threshold decides
  CHECK(rtt::field::propagate(f, 9.9, {.caustic_threshold = 1e-5}).field.status[3] ==
        SampleStatus::Ok);
  // a non-finite gradient is not evanescent: the status is kept, the values are NaN
  GridlessField g_inf = f;
  g_inf.gradient[0] = Vec2(std::numeric_limits<double>::infinity(), 0.0);
  const GeometricResult r_inf = rtt::field::propagate(g_inf, 1.0);
  CHECK(r_inf.field.status[0] == SampleStatus::Ok);
  CHECK(std::isnan(r_inf.field.points[0].x()));
  // a Caustic sample stays Caustic
  f.status[0] = SampleStatus::Caustic;
  CHECK(rtt::field::propagate(f, 1.0).field.status[0] == SampleStatus::Caustic);
}

TEST_CASE("propagate rejects bad input", "[field][geometric]") {
  GridlessField f = empty_field(1);
  CHECK_THROWS_AS(rtt::field::propagate(f, std::numeric_limits<double>::infinity()),
                  std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::propagate(f, 1.0, {.caustic_threshold = -1.0}),
                  std::invalid_argument);
  f.domain = Domain::Frequency;
  CHECK_THROWS_AS(rtt::field::propagate(f, 1.0), std::invalid_argument);
  f.domain = Domain::Space;
  f.phase.clear();
  CHECK_THROWS_AS(rtt::field::propagate(f, 1.0), std::invalid_argument);
}
