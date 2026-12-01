// Field construction and evaluation (#485; ADR 0059, points 3 and 4; field.hpp).
//
// After Fieldtracing tests/test_field.py: the spherical constructor against its closed form
// (psi = -k (R - f)), transversality of a field built perpendicular to its rays, the Taylor
// phase to third order and the linear residual to second order in the sample spacing, the
// interpolation rule of ADR 0059, point 4 (interpolating U exp(i psi) itself fails, the hybrid
// form does not), and resampling on a grid with and without carrier. The aplanatic lens obeys
// the sine condition and conserves energy: with h = f sin theta in the pupil and rho = f tan
// theta in the exit plane, dA_pupil / dA_exit = cos^4 theta, so |U|^2 = cos^3 theta |J|^2, and U
// is transverse to the converging ray.

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "rtt/field/field.hpp"
#include "rtt/field/fourier.hpp"

using rtt::field::CVec3;
using rtt::field::GriddedField;
using rtt::field::GridlessField;
using rtt::field::Mat2;
using rtt::field::Outside;
using rtt::field::SampleStatus;
using rtt::field::Vec2;
using C = std::complex<double>;

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kLambdaUm = 0.5;
const double kK = 2.0 * kPi / (kLambdaUm * 1e-3);
constexpr double kF = 25.0;

std::vector<Vec2> grid_points(double half, std::size_t n) {
  std::vector<Vec2> out;
  out.reserve(n * n);
  const double h = 2.0 * half / static_cast<double>(n - 1);
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t c = 0; c < n; ++c) {
      out.emplace_back(-half + h * static_cast<double>(c), -half + h * static_cast<double>(r));
    }
  }
  return out;
}

std::vector<Vec2> cell_centres(double half, std::size_t n) {
  const double h = 2.0 * half / static_cast<double>(n - 1);
  std::vector<Vec2> out;
  for (std::size_t r = 0; r + 1 < n; ++r) {
    for (std::size_t c = 0; c + 1 < n; ++c) {
      out.emplace_back(-half + h * (static_cast<double>(c) + 0.5),
                       -half + h * (static_cast<double>(r) + 0.5));
    }
  }
  return out;
}

/// Gradient of the converging sphere at p.
Vec2 sphere_gradient(const Vec2& p) {
  return -kK * p / std::sqrt(kF * kF + p.squaredNorm());
}

/// Gaussian envelope times a unit vector perpendicular to the local k (k_hat x x_hat).
CVec3 transversal(const Vec2& p) {
  const Vec2 g = sphere_gradient(p);
  const double kz = std::sqrt(kK * kK - g.squaredNorm());
  const Eigen::Vector3d k_hat(g.x() / kK, g.y() / kK, kz / kK);
  // k_hat x x_hat = (0, k_z, -k_y) / k, written out
  const Eigen::Vector3d pol = Eigen::Vector3d(0.0, k_hat[2], -k_hat[1]).normalized();
  return std::exp(-p.squaredNorm() / 4.0) * pol.cast<C>();
}

GridlessField sphere(std::size_t n) {
  const std::vector<Vec2> pts = grid_points(2.0, n);
  std::vector<CVec3> amp;
  amp.reserve(pts.size());
  for (const Vec2& p : pts) amp.push_back(transversal(p));
  return rtt::field::spherical_field(pts, amp, kF, kLambdaUm);
}

/// Deterministic points in [-1.5, 1.5]^2 (a Halton sequence, bases 2 and 3).
std::vector<Vec2> query_points(std::size_t n) {
  const auto halton = [](std::size_t i, std::size_t base) {
    double f = 1.0;
    double r = 0.0;
    for (std::size_t j = i; j > 0; j /= base) {
      f /= static_cast<double>(base);
      r += f * static_cast<double>(j % base);
    }
    return r;
  };
  std::vector<Vec2> out;
  for (std::size_t i = 1; i <= n; ++i)
    out.emplace_back(3.0 * halton(i, 2) - 1.5, 3.0 * halton(i, 3) - 1.5);
  return out;
}

}  // namespace

TEST_CASE("spherical_field and quadratic_field: closed forms, transversality", "[field][helpers]") {
  const GridlessField f = sphere(21);
  for (std::size_t i = 0; i < f.size(); ++i) {
    const double r = std::sqrt(kF * kF + f.points[i].squaredNorm());
    CHECK(std::abs(f.phase[i] + kK * (r - kF)) <= 1e-9 * kK * (r - kF) + 1e-12);
    CHECK((f.gradient[i] + kK * f.points[i] / r).norm() < 1e-9);
    CHECK(f.status[i] == SampleStatus::Ok);
  }
  CHECK(rtt::field::transversality_error(f) < 1e-12);
  GridlessField bad = f;
  for (CVec3& u : bad.amplitude) u = CVec3(C(0.0), C(0.0), C(1.0));
  CHECK(rtt::field::transversality_error(bad) > 0.99);
  // diverging: the opposite sign
  const GridlessField div = rtt::field::spherical_field(f.points, f.amplitude, -kF, kLambdaUm);
  CHECK(div.phase[0] == -f.phase[0]);
  const Mat2 c{{300.0, 50.0}, {50.0, -200.0}};
  const GridlessField quad = rtt::field::quadratic_field(f.points, f.amplitude, c, kLambdaUm);
  for (std::size_t i = 0; i < f.size(); ++i) {
    CHECK((quad.gradient[i] - c * f.points[i]).norm() < 1e-12);
    CHECK(quad.hessian[i] == c);
  }
}

TEST_CASE("aplanatic_field: sine condition, energy and transversality", "[field][helpers]") {
  const std::vector<Vec2> pts = grid_points(5.0, 11);
  for (const CVec3& jones : {CVec3(C(1.0), C(0.0), C(0.0)), CVec3(C(0.6), C(0.0, 0.8), C(0.3))}) {
    const GridlessField f = rtt::field::aplanatic_field(pts, kF, kLambdaUm, jones, 1.0, 2.0);
    CHECK(rtt::field::transversality_error(f) < 1e-12);
    for (std::size_t i = 0; i < pts.size(); ++i) {
      const double cos_t = kF / std::sqrt(kF * kF + pts[i].squaredNorm());
      // |U|^2 = cos^3 theta |J|^2, |J| = 2
      CHECK(std::abs(f.amplitude[i].squaredNorm() - 4.0 * std::pow(cos_t, 3.0)) < 1e-12);
    }
  }
  // the split into radial and azimuthal parts: at rho = (a, 0) radial (x) input stays in the
  // meridional plane, U = cos^(3/2) theta (cos theta, 0, sin theta); azimuthal (y) input stays
  // azimuthal, U = cos^(3/2) theta (0, 1, 0)
  const std::vector<Vec2> on_x{Vec2(3.0, 0.0)};
  const double cos_x = kF / std::sqrt(kF * kF + 9.0);
  const double sin_x = 3.0 / std::sqrt(kF * kF + 9.0);
  const double scale = std::pow(cos_x, 1.5);
  const GridlessField radial = rtt::field::aplanatic_field(on_x, kF, kLambdaUm);
  CHECK((radial.amplitude[0] - scale * CVec3(C(cos_x), C(0.0), C(sin_x))).norm() < 1e-15);
  const GridlessField azimuthal =
      rtt::field::aplanatic_field(on_x, kF, kLambdaUm, CVec3(C(0.0), C(1.0), C(0.0)));
  CHECK((azimuthal.amplitude[0] - scale * CVec3(C(0.0), C(1.0), C(0.0))).norm() < 1e-15);
  // on the axis the field is the input polarisation
  const GridlessField axis =
      rtt::field::aplanatic_field(std::vector<Vec2>{Vec2::Zero()}, kF, kLambdaUm);
  CHECK((axis.amplitude[0] - CVec3(C(1.0), C(0.0), C(0.0))).norm() < 1e-15);
  CHECK_THROWS_AS(rtt::field::aplanatic_field(pts, -1.0, kLambdaUm), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::aplanatic_field(pts, kF, kLambdaUm, CVec3(C(0.0), C(0.0), C(1.0))),
                  std::invalid_argument);
}

TEST_CASE("phase_at: the Taylor phase is third order", "[field][helpers]") {
  std::vector<double> errors;
  for (const std::size_t n : {std::size_t{21}, std::size_t{41}}) {
    const GridlessField f = sphere(n);
    const std::vector<Vec2> q = cell_centres(2.0, n);  // farthest from the samples
    const std::vector<double> psi = rtt::field::phase_at(f, q);
    double worst = 0.0;
    for (std::size_t i = 0; i < q.size(); ++i) {
      const double r = std::sqrt(kF * kF + q[i].squaredNorm());
      worst = std::max(worst, std::abs(psi[i] + kK * (r - kF)));
    }
    errors.push_back(worst);
  }
  INFO("errors " << errors[0] << ", " << errors[1]);
  CHECK(errors[0] < 0.05);
  CHECK(errors[0] / errors[1] > 6.0);
  CHECK(errors[0] / errors[1] < 10.0);
}

TEST_CASE("residual_at: linear interpolation is second order", "[field][helpers]") {
  const std::vector<Vec2> q = query_points(400);
  std::vector<double> errors;
  for (const std::size_t n : {std::size_t{21}, std::size_t{41}}) {
    const std::vector<CVec3> u = rtt::field::residual_at(sphere(n), q);
    double worst = 0.0;
    for (std::size_t i = 0; i < q.size(); ++i) {
      worst = std::max(worst, (u[i] - transversal(q[i])).norm());
    }
    errors.push_back(worst);
  }
  INFO("errors " << errors[0] << ", " << errors[1]);
  CHECK(errors[0] / errors[1] > 3.0);
  CHECK(errors[0] / errors[1] < 5.0);
  // outside the samples: zero or the nearest sample
  const GridlessField f = sphere(5);
  const std::vector<Vec2> far{Vec2(10.0, 0.0)};
  CHECK(rtt::field::residual_at(f, far)[0] == CVec3::Zero());
  CHECK(rtt::field::residual_at(f, far, Outside::Nearest)[0] == f.amplitude[14]);
}

TEST_CASE("interpolating the full field fails, the hybrid form does not (ADR 0059, point 4)",
          "[field][helpers]") {
  // curvature of the paper's example (f = 21.65 mm): psi changes by far more than pi between
  // samples, so U exp(i psi) cannot be interpolated, U and the Taylor phase can
  const double f_mm = 12.5 / std::tan(std::asin(0.5));
  const std::vector<Vec2> pts = grid_points(2.0, 81);
  const std::vector<CVec3> ones(pts.size(), CVec3(C(1.0), C(1.0), C(1.0)));
  const GridlessField field = rtt::field::spherical_field(pts, ones, f_mm, kLambdaUm);
  std::vector<Vec2> q = cell_centres(2.0, 81);
  q.resize(200);
  const std::vector<CVec3> u = rtt::field::residual_at(field, q);
  const std::vector<double> psi = rtt::field::phase_at(field, q);
  GridlessField full = field;
  for (std::size_t i = 0; i < full.size(); ++i) {
    full.amplitude[i] = field.amplitude[i] * std::exp(C(0.0, field.phase[i]));
    full.phase[i] = 0.0;
    full.gradient[i] = Vec2::Zero();
    full.hessian[i] = Mat2::Zero();
  }
  const std::vector<CVec3> naive = rtt::field::residual_at(full, q);
  double hybrid_err = 0.0;
  double naive_err = 0.0;
  for (std::size_t i = 0; i < q.size(); ++i) {
    const double r = std::sqrt(f_mm * f_mm + q[i].squaredNorm());
    const C truth = std::exp(C(0.0, -kK * (r - f_mm)));
    hybrid_err = std::max(hybrid_err, std::abs(u[i][0] * std::exp(C(0.0, psi[i])) - truth));
    naive_err = std::max(naive_err, std::abs(naive[i][0] - truth));
  }
  CHECK(hybrid_err < 1e-3);
  CHECK(naive_err > 0.5);
}

TEST_CASE("to_grid with and without carrier, physical", "[field][helpers]") {
  const GridlessField f = sphere(81);
  // |grad psi| = k rho / R up to about 1000/mm at the corners: 50 rad per step of 0.05 mm
  // without a carrier
  CHECK_THROWS_AS(rtt::field::to_grid(f, 64, 0.05), std::invalid_argument);
  const Mat2 c = -kK / kF * Mat2::Identity();
  const GriddedField g = rtt::field::to_grid(f, 64, 0.05, c);
  CHECK(g.curvature == c);
  const std::vector<double> x = rtt::field::centered_grid(64, 0.05);
  double worst = 0.0;
  for (std::size_t r = 0; r < 64; ++r) {
    for (std::size_t col = 0; col < 64; ++col) {
      const Vec2 p(x[col], x[r]);
      const double rr = std::sqrt(kF * kF + p.squaredNorm());
      const double rest = -kK * (rr - kF) - 0.5 * p.dot(c * p);
      worst = std::max(worst,
                       (g.values[r * 64 + col] - transversal(p) * std::exp(C(0.0, rest))).norm());
    }
  }
  // linear interpolation of U (spacing 0.05 mm, |U''| about 1 / mm^2: about h^2 / 8 = 3e-4) and
  // the Taylor phase (third order: k rho h^3 / R^3 scale, below 1e-4 rad); the grid lies inside
  // the samples (|x| <= 1.6 mm < 2 mm)
  INFO("largest deviation " << worst);
  CHECK(worst < 2e-3);
  CHECK_THROWS_AS(rtt::field::physical(g), std::invalid_argument);  // carrier not resolved
  // carrier, sample points and physical values of a small plain grid
  GriddedField plain;
  plain.n = 8;
  plain.step = 0.001;
  plain.values.assign(64, CVec3(C(1.0, 0.5), C(0.0), C(0.0)));
  plain.wavelength_um = kLambdaUm;
  CHECK(rtt::field::physical(plain) == plain.values);
  plain.curvature = 100.0 * Mat2::Identity();
  plain.lattice = 2.0 * Mat2::Identity();
  const std::vector<Vec2> p = rtt::field::sample_points(plain);
  CHECK(p[0] == Vec2(-0.008, -0.008));
  const std::vector<double> phi = rtt::field::carrier(plain);
  CHECK(std::abs(phi[0] - 0.5 * 100.0 * 2.0 * 0.008 * 0.008) < 1e-15);
  const std::vector<CVec3> phys = rtt::field::physical(plain);
  CHECK(std::abs(phys[0][0] - plain.values[0][0] * std::exp(C(0.0, phi[0]))) < 1e-15);
}

TEST_CASE("field helpers skip lost samples and reject bad input", "[field][helpers]") {
  GridlessField f = sphere(5);
  f.status[12] = SampleStatus::RayLost;  // the centre
  f.phase[12] = std::nan("");
  const std::vector<Vec2> centre{Vec2::Zero()};
  CHECK(std::isfinite(rtt::field::phase_at(f, centre)[0]));
  CHECK(std::isfinite(rtt::field::residual_at(f, centre)[0][0].real()));
  CHECK_THROWS_AS(rtt::field::spherical_field(f.points, f.amplitude, 0.0, kLambdaUm),
                  std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::spherical_field(f.points, std::vector<CVec3>(3), kF, kLambdaUm),
                  std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::to_grid(f, 0, 0.1), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::to_grid(f, 8, 0.0), std::invalid_argument);
  GridlessField freq = f;
  freq.domain = rtt::field::Domain::Frequency;
  CHECK_THROWS_AS(rtt::field::to_grid(freq, 8, 0.1), std::invalid_argument);
  GridlessField two = sphere(5);
  for (std::size_t i = 2; i < two.size(); ++i) two.status[i] = SampleStatus::OutsideStop;
  CHECK_THROWS_AS(rtt::field::residual_at(two, centre), std::invalid_argument);
  const Mat2 skew{{1.0, 2.0}, {0.0, 1.0}};
  CHECK_THROWS_AS(rtt::field::quadratic_field(f.points, f.amplitude, skew, kLambdaUm),
                  std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::to_grid(sphere(5), 8, 0.1, skew), std::invalid_argument);
  for (SampleStatus& s : two.status) s = SampleStatus::RayLost;
  CHECK_THROWS_AS(rtt::field::phase_at(two, centre), std::invalid_argument);
}
