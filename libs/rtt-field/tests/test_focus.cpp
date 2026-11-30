// Focal fields: Debye integral by FFT, Richards-Wolf, Airy integral, periodic copies (#468;
// ADR 0059; focus.hpp).
//
// Reference files (Fieldtracing):
// - debye_airy: U = cos^2 theta makes the integrand of the Debye integral constant on the
//   k-disc, so the field is -(i f / (2 pi k)) times the Airy integral; `expected` is the same
//   algorithm (rel 1e-12), `reference` the Airy integral (abs 3e-4 of the peak).
// - richards_wolf_focus: aplanatic lens, NA 0.9, x-polarised; Richards-Wolf quadrature (rel
//   1e-9), the Debye FFT at lattice points (same algorithm, rel 1e-9) and the Debye FFT against
//   Richards-Wolf (abs 1e-4 of the peak).
// Independently: the on-axis defocus of U = cos^2 theta in closed form. With u = k_z,
// d^2 k_perp = 2 pi u du on the axis, the Debye integral is
//   E(0, dz) = -(i f / k) \int_{k cos theta_max}^{k} u exp(i u dz) du,
// and the antiderivative of u exp(i a u) is exp(i a u) (u / (i a) + 1 / a^2).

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
#include "rtt/field/focus.hpp"
#include "rtt/field/fourier.hpp"
#include "rtt/math/bessel.hpp"

using rtt::field::airy_alias_error;
using rtt::field::airy_integral;
using rtt::field::centered_grid;
using rtt::field::CVec3;
using rtt::field::debye_focus;
using rtt::field::debye_focus_scalar;
using rtt::field::DebyeFocusOptions;
using rtt::field::FocalField;
using rtt::field::richards_wolf;
using rtt::field::Vec2;
using rtt::field::VectorFocalField;
using rtt::field::test::Array;
using rtt::field::test::decode_array;
using rtt::field::test::decode_float;
using rtt::field::test::load_field_reference;
using C = std::complex<double>;

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kK = 2.0 * kPi / 0.5e-3;  // lambda = 0.5 µm in vacuum, 1/mm

bool close(C a, C b, double rel, double abs) {
  return std::abs(a - b) <= abs + rel * std::abs(b);
}

// cos^2 theta of the ray through the exit-plane point (x, y) of a wave converging at distance f.
C cos_squared(double x, double y, double f) {
  const double c = f / std::sqrt(f * f + x * x + y * y);
  return {c * c, 0.0};
}

// Exit-plane residual of an aplanatic lens for x-polarised input of unit amplitude
// (Fieldtracing `GridlessField.aplanatic`): U = cos^(3/2) theta ((J . e_rho)(cos theta e_rho +
// sin theta e_z) + (J . e_phi) e_phi), tan theta = |rho| / f, J = x.
CVec3 aplanatic_x(double x, double y, double f) {
  const double rho = std::hypot(x, y);
  const double er_x = rho > 0.0 ? x / rho : 1.0;
  const double er_y = rho > 0.0 ? y / rho : 0.0;
  const double r = std::sqrt(f * f + rho * rho);
  const double c = f / r;
  const double s = rho / r;
  const double radial = er_x;      // J . e_rho
  const double azimuthal = -er_y;  // J . e_phi, e_phi = (-er_y, er_x)
  const double a = c * std::sqrt(c);
  return CVec3(a * (radial * c * er_x - azimuthal * er_y),
               a * (radial * c * er_y + azimuthal * er_x), a * radial * s);
}

}  // namespace

TEST_CASE("debye_airy: Debye FFT of a constant integrand against the file and the Airy integral",
          "[field][focus][reference]") {
  const auto r =
      load_field_reference(std::string(RTT_REFERENCE_DIR) + "/field/debye_airy.result.json");
  const double f = decode_float(r.parameters.at("f_mm"), "/f_mm");
  const double sin_max = decode_float(r.parameters.at("sin_max"), "/sin_max");
  const double k = decode_float(r.parameters.at("k_per_mm"), "/k_per_mm");
  DebyeFocusOptions options;
  options.n = r.parameters.at("n").get<std::size_t>();
  options.pad = r.parameters.at("pad").get<std::size_t>();
  options.oversample = r.parameters.at("oversample").get<std::size_t>();
  const Array x_mm = decode_array(r.inputs.at("x_mm"), "/inputs/x_mm");
  const Array expected = decode_array(r.expected.at("field"), "/expected/field");
  const Array airy = decode_array(r.reference.at("field"), "/reference/field");
  REQUIRE(r.tolerance.rel.has_value());
  REQUIRE(r.tolerance.abs.has_value());
  REQUIRE(r.reference_tolerance.abs.has_value());
  const double rel = r.tolerance.rel.value_or(0.0);
  const double abs = r.tolerance.abs.value_or(0.0);
  const double ref_abs = r.reference_tolerance.abs.value_or(0.0);

  const FocalField out = debye_focus_scalar(
      [f](double x, double y) { return cos_squared(x, y, f); }, f, k, sin_max, options);
  REQUIRE(out.n == options.n * options.pad);
  REQUIRE(out.values.size() == out.n * out.n);
  CHECK(out.phase_offset == k * f);
  const std::vector<double> grid = centered_grid(out.n, out.step);
  const std::size_t m = out.n / 2;
  REQUIRE(x_mm.size() == expected.size());
  // Content guard: the row holds the Airy pattern, a peak and a ring of the opposite sign.
  REQUIRE(expected.complex[0].imag() < -3000.0);
  REQUIRE(expected.complex[2].imag() > 300.0);
  for (std::size_t j = 0; j < x_mm.size(); ++j) {
    const std::size_t col = m + 3 * j;
    INFO("j = " << j);
    CHECK(std::abs(grid[col] - x_mm.real[j]) <= 1e-14 * std::abs(x_mm.real[j]) + 1e-18);
    const C v = out.values[m * out.n + col];
    CHECK(close(v, expected.complex[j], rel, abs));
    CHECK(std::abs(v - airy.complex[j]) <= ref_abs);
    // the Airy integral of focus.hpp gives the reference values of the file
    const C closed = C(0.0, -f / (2.0 * kPi * k)) * airy_integral(x_mm.real[j], k * sin_max);
    CHECK(std::abs(closed - airy.complex[j]) <= 1e-12 * std::abs(airy.complex[0]));
  }
}

TEST_CASE("richards_wolf_focus: quadrature and the vector Debye FFT of an aplanatic lens",
          "[field][focus][reference]") {
  const auto r = load_field_reference(std::string(RTT_REFERENCE_DIR) +
                                      "/field/richards_wolf_focus.result.json");
  const double f = decode_float(r.parameters.at("f_mm"), "/f_mm");
  const double sin_max = decode_float(r.parameters.at("sin_max"), "/sin_max");
  const double k = decode_float(r.parameters.at("k_per_mm"), "/k_per_mm");
  const double step = decode_float(r.parameters.at("step_mm"), "/step_mm");
  DebyeFocusOptions options;
  options.n = r.parameters.at("n").get<std::size_t>();
  options.pad = r.parameters.at("pad").get<std::size_t>();
  const Array points = decode_array(r.inputs.at("points_mm"), "/inputs/points_mm");
  const Array lattice = decode_array(r.inputs.at("lattice_points_mm"), "/inputs/lattice_points_mm");
  const Array rw = decode_array(r.expected.at("richards_wolf"), "/expected/richards_wolf");
  const Array debye =
      decode_array(r.expected.at("debye_at_lattice_points"), "/expected/debye_at_lattice_points");
  const Array rw_lattice =
      decode_array(r.reference.at("debye_at_lattice_points"), "/reference/debye_at_lattice_points");
  REQUIRE(r.tolerance.rel.has_value());
  REQUIRE(r.tolerance.abs.has_value());
  REQUIRE(r.reference_tolerance.abs.has_value());
  const double rel = r.tolerance.rel.value_or(0.0);
  const double abs = r.tolerance.abs.value_or(0.0);
  const double ref_abs = r.reference_tolerance.abs.value_or(0.0);
  REQUIRE(points.shape == std::vector<std::size_t>{5, 2});
  REQUIRE(lattice.shape == std::vector<std::size_t>{5, 2});
  // Content guard: a strong E_x on the axis and E_z off the x = 0 line.
  REQUIRE(std::abs(rw.complex[0]) > 1e4);
  REQUIRE(std::abs(rw.complex[5]) > 1e3);

  std::vector<Vec2> pts;
  std::vector<Vec2> lat;
  for (std::size_t i = 0; i < 5; ++i) {
    pts.emplace_back(points.real[2 * i], points.real[2 * i + 1]);
    lat.emplace_back(lattice.real[2 * i], lattice.real[2 * i + 1]);
  }
  const std::vector<CVec3> quad = richards_wolf(pts, f, k, sin_max);
  const std::vector<CVec3> quad_lattice = richards_wolf(lat, f, k, sin_max);
  REQUIRE(quad.size() == 5);

  const VectorFocalField out =
      debye_focus([f](double x, double y) { return aplanatic_x(x, y, f); }, f, k, sin_max, options);
  REQUIRE(out.n == options.n * options.pad);
  CHECK(std::abs(out.step - step) <= 1e-12 * step);  // the file has x[1] - x[0]
  const auto m = static_cast<long>(out.n / 2);
  for (std::size_t i = 0; i < 5; ++i) {
    // lattice point (x, y) = (col - m, row - m) step
    const long col = m + std::lround(lat[i].x() / out.step);
    const long row = m + std::lround(lat[i].y() / out.step);
    const CVec3& v =
        out.values[static_cast<std::size_t>(row) * out.n + static_cast<std::size_t>(col)];
    for (std::size_t c = 0; c < 3; ++c) {
      INFO("point " << i << ", component " << c);
      CHECK(close(quad[i](static_cast<long>(c)), rw.complex[3 * i + c], rel, abs));
      CHECK(close(v(static_cast<long>(c)), debye.complex[3 * i + c], rel, abs));
      CHECK(close(quad_lattice[i](static_cast<long>(c)), rw_lattice.complex[3 * i + c], rel, abs));
      CHECK(std::abs(v(static_cast<long>(c)) - quad_lattice[i](static_cast<long>(c))) <= ref_abs);
    }
  }
}

TEST_CASE("debye_focus: on-axis defocus of a constant integrand against the closed form",
          "[field][focus]") {
  const double f = 2.0;
  const double sin_max = 0.5;
  const double k_c = kK * std::sqrt(1.0 - sin_max * sin_max);
  for (const double dz : {-5e-3, -2e-3, 1e-3, 2e-3, 5e-3}) {
    DebyeFocusOptions options;
    options.pad = 1;
    options.defocus_mm = dz;
    const FocalField out = debye_focus_scalar(
        [f](double x, double y) { return cos_squared(x, y, f); }, f, kK, sin_max, options);
    const auto antiderivative = [dz](double u) {
      // u / (i dz) + 1 / dz^2 without a complex division (MSVC C4723 on <complex>)
      return std::exp(C(0.0, dz * u)) * C(1.0 / (dz * dz), -u / dz);
    };
    const C ref = C(0.0, -f / kK) * (antiderivative(kK) - antiderivative(k_c));
    const C v = out.values[(out.n / 2) * out.n + out.n / 2];
    INFO("dz = " << dz << ", value " << v << ", reference " << ref);
    // 5e-4: measured 4.616e-4 at |dz| = 5e-3, the same value as Fieldtracing (maintainer's
    // decision on #468; the issue text had the rounded measurement 4.6e-4).
    CHECK(std::abs(v - ref) / std::abs(ref) < 5e-4);
  }
}

TEST_CASE("debye_focus: subpixel weights of the k-disc beat the hard boundary", "[field][focus]") {
  const double f = 2.0;
  const double sin_max = 0.9;
  const auto error = [&](bool subpixel) {
    DebyeFocusOptions options;
    options.subpixel = subpixel;
    const FocalField out = debye_focus_scalar(
        [f](double x, double y) { return cos_squared(x, y, f); }, f, kK, sin_max, options);
    const std::vector<double> x = centered_grid(out.n, out.step);
    const std::size_t m = out.n / 2;
    double worst = 0.0;
    double peak = 0.0;
    for (std::size_t c = 0; c < out.n; ++c) {
      if (std::abs(x[c]) >= 3.0 * 0.61 * 0.5e-3 / sin_max) continue;
      const C ref = C(0.0, -f / (2.0 * kPi * kK)) * airy_integral(x[c], kK * sin_max);
      worst = std::max(worst, std::abs(out.values[m * out.n + c] - ref));
      peak = std::max(peak, std::abs(ref));
    }
    return worst / peak;
  };
  const double soft = error(true);
  const double hard = error(false);
  INFO("subpixel " << soft << ", hard " << hard);
  CHECK(soft < 5e-4);
  CHECK(soft < hard / 20.0);
}

TEST_CASE("debye_focus: an exit-plane support maps to the k-domain through the ray map",
          "[field][focus]") {
  const double f = 2.0;
  const auto residual = [f](double x, double y) { return cos_squared(x, y, f); };
  DebyeFocusOptions plain;
  plain.n = 64;
  const FocalField disc = debye_focus_scalar(residual, f, kK, 0.5, plain);

  // A support that admits everything leaves the disc unchanged.
  DebyeFocusOptions all = plain;
  all.support = [](double, double) { return true; };
  const FocalField same = debye_focus_scalar(residual, f, kK, 0.5, all);
  CHECK(same.values == disc.values);

  // A smaller exit-plane disc |rho| <= f tan theta' is the k-disc |k_perp| <= k sin theta': the
  // field is the Airy pattern of sin theta' = 0.3.
  const double s = 0.3;
  const double a = f * s / std::sqrt(1.0 - s * s);
  DebyeFocusOptions small = plain;
  small.n = 256;
  small.support = [a](double x, double y) { return x * x + y * y <= a * a; };
  const FocalField out = debye_focus_scalar(residual, f, kK, 0.5, small);
  const std::vector<double> x = centered_grid(out.n, out.step);
  const std::size_t m = out.n / 2;
  double worst = 0.0;
  double peak = 0.0;
  for (std::size_t c = 0; c < out.n; ++c) {
    if (std::abs(x[c]) >= 3.0 * 0.61 * 0.5e-3 / s) continue;
    const C ref = C(0.0, -f / (2.0 * kPi * kK)) * airy_integral(x[c], kK * s);
    worst = std::max(worst, std::abs(out.values[m * out.n + c] - ref));
    peak = std::max(peak, std::abs(ref));
  }
  INFO("relative deviation " << worst / peak);
  CHECK(worst / peak < 2e-4);
}

TEST_CASE("debye_focus: vector field matches Richards-Wolf with defocus", "[field][focus]") {
  const double f = 2.0;
  const double sin_max = 0.5;
  // Tolerance relative to the peak of the in-focus field, as in richards_wolf_focus.
  const double peak = richards_wolf(std::vector<Vec2>{Vec2(0.0, 0.0)}, f, kK, sin_max)[0].norm();
  REQUIRE(peak > 0.0);
  for (const double dz : {-2e-3, 3e-3}) {
    DebyeFocusOptions options;
    options.defocus_mm = dz;
    const VectorFocalField out = debye_focus(
        [f](double x, double y) { return aplanatic_x(x, y, f); }, f, kK, sin_max, options);
    const std::size_t m = out.n / 2;
    const std::vector<Vec2> pts = {Vec2(0.0, 0.0), Vec2(3.0 * out.step, 2.0 * out.step),
                                   Vec2(-5.0 * out.step, 1.0 * out.step)};
    const std::vector<CVec3> rw = richards_wolf(pts, f, kK, sin_max, dz);
    REQUIRE(rw[0].norm() > 0.05 * peak);  // content guard: still a strong field on the axis
    const std::size_t idx[3] = {m * out.n + m, (m + 2) * out.n + m + 3, (m + 1) * out.n + m - 5};
    for (std::size_t i = 0; i < 3; ++i) {
      INFO("dz = " << dz << ", point " << i);
      CHECK((out.values[idx[i]] - rw[i]).cwiseAbs().maxCoeff() < 1e-4 * peak);
    }
  }
}

TEST_CASE("richards_wolf: panels of the quadrature agree with one panel", "[field][focus]") {
  const std::vector<Vec2> pts = {Vec2(0.0, 0.0), Vec2(2e-4, -1e-4), Vec2(-4e-4, 3e-4)};
  const std::vector<CVec3> one = richards_wolf(pts, 2.0, kK, 0.9, 1e-3, 400);
  const std::vector<CVec3> three = richards_wolf(pts, 2.0, kK, 0.9, 1e-3, 1400);
  const double peak = one[0].norm();
  for (std::size_t i = 0; i < pts.size(); ++i) {
    INFO("point " << i);
    CHECK((one[i] - three[i]).cwiseAbs().maxCoeff() < 1e-11 * peak);
  }
  // By symmetry: E_y vanishes on the axes, E_z on the line x = 0.
  const std::vector<CVec3> axes =
      richards_wolf(std::vector<Vec2>{Vec2(3e-4, 0.0), Vec2(0.0, 3e-4)}, 2.0, kK, 0.9);
  CHECK(std::abs(axes[0](1)) < 1e-12 * peak);
  CHECK(std::abs(axes[1](2)) < 1e-12 * peak);
}

TEST_CASE("airy_integral: closed form and limits", "[field][focus]") {
  const double k_max = 0.5 * kK;
  CHECK(airy_integral(0.0, k_max) == kPi * k_max * k_max);
  const double rho = 1e-3;
  const double x = k_max * rho;
  const double closed = 2.0 * kPi * k_max * k_max * rtt::math::bessel_j1(x) / x;
  CHECK(std::abs(airy_integral(rho, k_max) - closed) <= 1e-14 * std::abs(closed));
  CHECK(airy_integral(-rho, k_max) == airy_integral(rho, k_max));
  CHECK(airy_integral(rho, 0.0) == 0.0);
  CHECK_THROWS_AS(airy_integral(std::nan(""), k_max), std::invalid_argument);
  CHECK_THROWS_AS(airy_integral(rho, -1.0), std::invalid_argument);
  CHECK_THROWS_AS(airy_integral(rho, std::numeric_limits<double>::infinity()),
                  std::invalid_argument);
}

TEST_CASE("airy_alias_error: envelope of the neighbouring copy", "[field][focus]") {
  const double k = kK;
  const double s = 0.5;
  const double r = 0.03 - 0.5 * 0.02;
  const double expected = std::sqrt(8.0 / kPi) * std::pow(k * s * r, -1.5);
  CHECK(std::abs(airy_alias_error(0.03, 0.02, k, s) - expected) <= 1e-14 * expected);
  CHECK(airy_alias_error(0.01, 0.02, k, s) == std::numeric_limits<double>::infinity());
  CHECK(airy_alias_error(0.01, 0.03, k, s) == std::numeric_limits<double>::infinity());
  CHECK_THROWS_AS(airy_alias_error(0.0, 0.01, k, s), std::invalid_argument);
  CHECK_THROWS_AS(airy_alias_error(0.03, -0.01, k, s), std::invalid_argument);
  CHECK_THROWS_AS(airy_alias_error(0.03, 0.01, 0.0, s), std::invalid_argument);
  CHECK_THROWS_AS(airy_alias_error(0.03, 0.01, k, 1.0), std::invalid_argument);

  // The bound covers the copies seen in the FFT of a constant integrand: n = 16 samples across the
  // k-disc give a short period; the deviation from the Airy integral within the window stays
  // below the bound (measured 5.2e-3 against 8.4e-3).
  const double f = 2.0;
  DebyeFocusOptions options;
  options.n = 16;
  options.pad = 1;
  const FocalField out = debye_focus_scalar(
      [f](double x, double y) { return cos_squared(x, y, f); }, f, k, s, options);
  const double period = static_cast<double>(out.n) * out.step;
  const double window = 0.5 * period;
  const double bound = airy_alias_error(period, window, k, s);
  const std::vector<double> x = centered_grid(out.n, out.step);
  const std::size_t m = out.n / 2;
  const C peak = C(0.0, -f / (2.0 * kPi * k)) * airy_integral(0.0, k * s);
  double worst = 0.0;
  for (std::size_t c = 0; c < out.n; ++c) {
    if (std::abs(x[c]) > 0.5 * window) continue;
    const C ref = C(0.0, -f / (2.0 * kPi * k)) * airy_integral(x[c], k * s);
    worst = std::max(worst, std::abs(out.values[m * out.n + c] - ref) / std::abs(peak));
  }
  INFO("deviation " << worst << ", bound " << bound);
  CHECK(worst < bound);
}

TEST_CASE("focus: input checks", "[field][focus]") {
  const auto one = [](double, double) { return C(1.0, 0.0); };
  const double inf = std::numeric_limits<double>::infinity();
  CHECK_THROWS_AS(debye_focus_scalar(one, 0.0, kK, 0.5), std::invalid_argument);
  CHECK_THROWS_AS(debye_focus_scalar(one, inf, kK, 0.5), std::invalid_argument);
  CHECK_THROWS_AS(debye_focus_scalar(one, 2.0, 0.0, 0.5), std::invalid_argument);
  CHECK_THROWS_AS(debye_focus_scalar(one, 2.0, kK, 0.0), std::invalid_argument);
  CHECK_THROWS_AS(debye_focus_scalar(one, 2.0, kK, 1.0), std::invalid_argument);
  DebyeFocusOptions bad;
  bad.n = 7;
  CHECK_THROWS_AS(debye_focus_scalar(one, 2.0, kK, 0.5, bad), std::invalid_argument);
  bad = {};
  bad.pad = 0;
  CHECK_THROWS_AS(debye_focus_scalar(one, 2.0, kK, 0.5, bad), std::invalid_argument);
  bad = {};
  bad.oversample = 0;
  CHECK_THROWS_AS(debye_focus_scalar(one, 2.0, kK, 0.5, bad), std::invalid_argument);
  bad = {};
  bad.defocus_mm = std::nan("");
  CHECK_THROWS_AS(
      debye_focus([](double, double) { return CVec3(C(1.0, 0.0), C(0.0, 0.0), C(0.0, 0.0)); }, 2.0,
                  kK, 0.5, bad),
      std::invalid_argument);
  const std::vector<Vec2> pts = {Vec2(0.0, 0.0)};
  CHECK_THROWS_AS(richards_wolf(pts, -1.0, kK, 0.5), std::invalid_argument);
  CHECK_THROWS_AS(richards_wolf(pts, 2.0, kK, 1.5), std::invalid_argument);
  CHECK_THROWS_AS(richards_wolf(pts, 2.0, kK, 0.5, inf), std::invalid_argument);
  CHECK_THROWS_AS(richards_wolf(std::vector<Vec2>{Vec2(std::nan(""), 0.0)}, 2.0, kK, 0.5),
                  std::invalid_argument);
  // too many nodes: given, from a large phase, and from a phase that overflows to inf
  CHECK_THROWS_AS(richards_wolf(pts, 2.0, kK, 0.5, 0.0, rtt::field::kRichardsWolfMaxNodes + 1),
                  std::invalid_argument);
  CHECK_THROWS_AS(richards_wolf(std::vector<Vec2>{Vec2(100.0, 0.0)}, 2.0, kK, 0.5),
                  std::invalid_argument);
  CHECK_THROWS_AS(richards_wolf(std::vector<Vec2>{Vec2(1e308, 1e308)}, 2.0, kK, 0.5),
                  std::invalid_argument);
}
