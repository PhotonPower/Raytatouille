// Pointwise Fourier transform (#470; ADR 0059; pft.hpp).
//
// Reference file pft_sphere (Fieldtracing): `expected` is the same algorithm (rel 1e-12, abs
// 1e-14); `reference` is the exact Legendre transform of the sphere, psi~ = k f - f k_z, and
// |det H|^(-1/2) / (2 pi) (abs 1e-9). Independently: a Gaussian times a chirp, U exp(i/2 rho^T C
// rho) with diagonal C, has the closed-form spectrum of DLMF Eq. (7.7.6) per axis (x -> -inf:
// \int e^{-(a t^2 + 2 b t)} dt = sqrt(pi / a) e^{b^2 / a}, Re a > 0); the PFT approaches it
// with a relative error O(1/F), F = |c| L_U^2 (Fieldtracing tests/test_pft.py, in 2D here).

#include <algorithm>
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
#include "rtt/field/pft.hpp"

using rtt::field::CVec3;
using rtt::field::Domain;
using rtt::field::GridlessField;
using rtt::field::Mat2;
using rtt::field::PftResult;
using rtt::field::SampleStatus;
using rtt::field::Vec2;
using rtt::field::test::Array;
using rtt::field::test::decode_array;
using rtt::field::test::load_field_reference;
using C = std::complex<double>;

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kLambdaUm = 0.5;
const double kK = 2.0 * kPi / (kLambdaUm * 1e-3);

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

/// 1D Fourier transform (2 pi)^-1 \int exp(-t^2 / (2 s^2) + i c t^2 / 2 - i k t) dt in closed
/// form: DLMF (7.7.6) with a = 1 / (2 s^2) - i c / 2, b = i k / 2, c = 0, x -> -inf.
C gauss_chirp(double s, double c, double k) {
  const C a(1.0 / (2.0 * s * s), -0.5 * c);
  const C b(0.0, 0.5 * k);
  return std::sqrt(kPi / a) * std::exp(b * b / a) / (2.0 * kPi);
}

/// Largest error of the PFT of exp(-|rho|^2 / (2 s^2)) exp(i/2 (c x^2 + 2c y^2)) at 11 x 11
/// stationary points in [-0.5, 0.5]^2, relative to the largest exact value.
double pft_error(double c) {
  const double s = 0.5;  // U = exp(-x^2 / 0.5) as in Fieldtracing
  const Mat2 h{{c, 0.0}, {0.0, 2.0 * c}};
  GridlessField f = empty_field(121);
  for (std::size_t i = 0; i < 121; ++i) {
    const std::size_t row = i / 11;
    const Vec2 p(-0.5 + 0.1 * static_cast<double>(i % 11), -0.5 + 0.1 * static_cast<double>(row));
    f.points[i] = p;
    f.phase[i] = 0.5 * p.dot(h * p);
    f.gradient[i] = h * p;
    f.hessian[i] = h;
    f.amplitude[i][0] = std::exp(-p.squaredNorm() / (2.0 * s * s));
  }
  const PftResult r = rtt::field::pft(f);
  double err = 0.0;
  double peak = 0.0;
  for (std::size_t i = 0; i < 121; ++i) {
    const Vec2& k = r.field.points[i];
    const C exact = gauss_chirp(s, c, k.x()) * gauss_chirp(s, 2.0 * c, k.y());
    const C approx = r.field.amplitude[i][0] * std::exp(C(0.0, r.field.phase[i]));
    err = std::max(err, std::abs(approx - exact));
    peak = std::max(peak, std::abs(exact));
  }
  return err / peak;
}

/// Sphere converging to (0, 0, f): psi = -k (R - f), gradient -k rho / R, Hessian -k (I / R -
/// rho rho^T / R^3).
GridlessField sphere(const std::vector<Vec2>& points, double f_mm) {
  GridlessField f = empty_field(points.size());
  for (std::size_t i = 0; i < points.size(); ++i) {
    const Vec2& p = points[i];
    const double r = std::sqrt(f_mm * f_mm + p.squaredNorm());
    f.points[i] = p;
    f.phase[i] = -kK * (r - f_mm);
    f.gradient[i] = -kK * p / r;
    f.hessian[i] = -kK * (Mat2::Identity() / r - outer(p) / (r * r * r));
    f.amplitude[i] = CVec3(C(1.0, 0.2), C(-0.3, 0.1), C(0.05, 0.4)) * (1.0 + 0.1 * p.x());
  }
  return f;
}

}  // namespace

TEST_CASE("pft_sphere: against the reference file and the exact Legendre transform",
          "[field][pft]") {
  const auto r =
      load_field_reference(std::string(RTT_REFERENCE_DIR) + "/field/pft_sphere.result.json");
  const Array pts = decode_array(r.inputs.at("points_mm"), "/inputs/points_mm");
  const Array phase = decode_array(r.inputs.at("phase"), "/inputs/phase");
  const Array gradient = decode_array(r.inputs.at("gradient"), "/inputs/gradient");
  const Array hessian = decode_array(r.inputs.at("hessian"), "/inputs/hessian");
  const Array k = decode_array(r.expected.at("k_per_mm"), "/expected/k_per_mm");
  const Array residual = decode_array(r.expected.at("residual"), "/expected/residual");
  const Array spectral = decode_array(r.expected.at("phase"), "/expected/phase");
  const Array abs_ref = decode_array(r.reference.at("abs_residual"), "/reference/abs_residual");
  const Array phase_ref = decode_array(r.reference.at("phase"), "/reference/phase");
  const std::size_t n = pts.shape.at(0);
  REQUIRE(n == 4);
  GridlessField f = empty_field(n);
  for (std::size_t i = 0; i < n; ++i) {
    f.points[i] = Vec2(pts.real[2 * i], pts.real[2 * i + 1]);
    f.phase[i] = phase.real[i];
    f.gradient[i] = Vec2(gradient.real[2 * i], gradient.real[2 * i + 1]);
    f.hessian[i] = Mat2{{hessian.real[4 * i], hessian.real[4 * i + 1]},
                        {hessian.real[4 * i + 2], hessian.real[4 * i + 3]}};
  }
  const PftResult out = rtt::field::pft(f);
  CHECK(out.warnings.empty());
  CHECK(out.field.domain == Domain::Frequency);
  REQUIRE(r.tolerance.rel.has_value());
  REQUIRE(r.tolerance.abs.has_value());
  REQUIRE(r.reference_tolerance.abs.has_value());
  const double rel = r.tolerance.rel.value_or(0.0);
  const double abs = r.tolerance.abs.value_or(0.0);
  const double ref_abs = r.reference_tolerance.abs.value_or(0.0);
  for (std::size_t i = 0; i < n; ++i) {
    INFO("sample " << i);
    CHECK(out.field.status[i] == SampleStatus::Ok);
    CHECK(close(out.field.points[i].x(), k.real[2 * i], rel, abs));
    CHECK(close(out.field.points[i].y(), k.real[2 * i + 1], rel, abs));
    CHECK(close(out.field.amplitude[i][0], residual.complex[i], rel, abs));
    CHECK(close(out.field.phase[i], spectral.real[i], rel, abs));
    CHECK(std::abs(std::abs(out.field.amplitude[i][0]) - abs_ref.real[i]) <= ref_abs);
    CHECK(std::abs(out.field.phase[i] - phase_ref.real[i]) <= ref_abs);
    // the Legendre derivatives: grad psi~ = -rho_s, Hessian -H^-1
    CHECK(out.field.gradient[i] == -f.points[i]);
    CHECK((out.field.hessian[i] * f.hessian[i] + Mat2::Identity()).norm() < 1e-12);
  }
  // content guard: a converging sphere has sigma = -2, so the residual is -i times positive
  CHECK(std::abs(std::real(out.field.amplitude[1][0])) < 1e-12 * abs_ref.real[1]);
  CHECK(std::imag(out.field.amplitude[1][0]) < 0.0);
}

TEST_CASE("pft: saddle phase has signature 0", "[field][pft]") {
  GridlessField f = empty_field(1);
  const Mat2 h{{300.0, 0.0}, {0.0, -200.0}};
  f.points[0] = Vec2(0.1, -0.2);
  f.gradient[0] = h * f.points[0];
  f.phase[0] = 0.5 * f.points[0].dot(h * f.points[0]);
  f.hessian[0] = h;
  const PftResult r = rtt::field::pft(f);
  CHECK(r.field.points[0] == f.gradient[0]);
  CHECK(close(r.field.amplitude[0][0], C(1.0 / (2.0 * kPi * std::sqrt(6.0e4)), 0.0), 1e-15, 0.0));
  CHECK(r.field.phase[0] == f.phase[0] - f.gradient[0].dot(f.points[0]));
}

TEST_CASE("pft: error against the closed form falls like 1 / F", "[field][pft]") {
  const double e1 = pft_error(500.0);
  const double e2 = pft_error(2000.0);
  INFO("errors " << e1 << ", " << e2);
  CHECK(e1 < 1e-2);
  CHECK(e1 / e2 > 3.0);
  CHECK(e1 / e2 < 5.0);
}

TEST_CASE("pft and inverse_pft: the round trip is an identity", "[field][pft]") {
  std::vector<Vec2> pts;
  pts.reserve(50);
  for (int i = 0; i < 50; ++i) {
    pts.emplace_back(-5.0 + 0.37 * std::fmod(7.0 * i, 27.0),
                     -4.5 + 0.31 * std::fmod(11.0 * i, 29.0));
  }
  const GridlessField f = sphere(pts, 20.0);
  const PftResult spec = rtt::field::pft(f);
  const PftResult back = rtt::field::inverse_pft(spec.field);
  CHECK(back.field.domain == Domain::Space);
  for (std::size_t i = 0; i < pts.size(); ++i) {
    INFO("sample " << i);
    CHECK((back.field.points[i] - f.points[i]).norm() < 1e-12);
    CHECK(std::abs(back.field.phase[i] - f.phase[i]) < 1e-6);
    CHECK((back.field.amplitude[i] - f.amplitude[i]).norm() < 1e-12);
    CHECK(back.field.gradient[i] == spec.field.points[i]);
    CHECK((back.field.hessian[i] - f.hessian[i]).norm() < 1e-9 * f.hessian[i].norm());
  }
}

TEST_CASE("pft: validity warning and sample status", "[field][pft]") {
  GridlessField f = empty_field(3);
  for (std::size_t i = 0; i < 3; ++i) {
    f.points[i] = Vec2(0.1 * static_cast<double>(i), 0.0);
    f.hessian[i] = 50.0 * Mat2::Identity();
    f.gradient[i] = f.hessian[i] * f.points[i];
  }
  // F = 50 * 0.2^2 = 2 < 10
  const PftResult small = rtt::field::pft(f, {.length_u = 0.2});
  REQUIRE(small.warnings.size() == 1);
  CHECK(small.warnings[0].code == "field.asymptotic_small_fresnel");
  CHECK(small.warnings[0].severity == rtt::model::Severity::Warning);
  CHECK(small.warnings[0].location.empty());
  CHECK(rtt::field::pft(f, {.length_u = 2.0}).warnings.empty());  // F = 200
  CHECK(rtt::field::pft(f).warnings.empty());                     // no check without length_u
  // the inverse checks the spectral Hessian (1/50 mm^2) with length_u in 1/mm
  const PftResult spec = rtt::field::pft(f);
  CHECK(rtt::field::inverse_pft(spec.field, {.length_u = 10.0}).warnings.size() == 1);
  CHECK(rtt::field::inverse_pft(spec.field, {.length_u = 100.0}).warnings.empty());
  // det H = 0: a caustic in k-space; other states are kept
  f.hessian[1] = Mat2{{50.0, 0.0}, {0.0, 0.0}};
  f.status[2] = SampleStatus::OutsideStop;
  const PftResult r = rtt::field::pft(f);
  CHECK(r.field.status[0] == SampleStatus::Ok);
  CHECK(r.field.status[1] == SampleStatus::Caustic);
  CHECK(std::isnan(r.field.points[1].x()));
  CHECK(r.field.status[2] == SampleStatus::OutsideStop);
  CHECK(std::isnan(r.field.phase[2]));
  // a non-finite Hessian is no caustic: the status is kept, the values are NaN
  f.status[2] = SampleStatus::Ok;
  f.hessian[2] = Mat2::Constant(std::numeric_limits<double>::infinity());
  const PftResult inf = rtt::field::pft(f);
  CHECK(inf.field.status[2] == SampleStatus::Ok);
  CHECK(std::isnan(inf.field.points[2].x()));
}

TEST_CASE("pft and inverse_pft reject bad input", "[field][pft]") {
  GridlessField f = empty_field(1);
  f.hessian[0] = Mat2::Identity();
  CHECK_THROWS_AS(rtt::field::inverse_pft(f), std::invalid_argument);  // space domain
  CHECK_THROWS_AS(rtt::field::pft(f, {.length_u = 0.0}), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::pft(f, {.length_u = 1.0, .min_fresnel = -1.0}),
                  std::invalid_argument);
  f.domain = Domain::Frequency;
  CHECK_THROWS_AS(rtt::field::pft(f), std::invalid_argument);
  f.wavelength_um = 0.0;
  CHECK_THROWS_AS(rtt::field::inverse_pft(f), std::invalid_argument);
}
