// Semi-analytical Fourier transform (#470; ADR 0059; sft.hpp).
//
// Reference file sft_gauss_chirp (Fieldtracing): `expected` is the same algorithm (rel 1e-10),
// `reference` the closed form (2 pi)^-2 \int exp(-1/2 rho^T (A - iC) rho - i k.rho) d^2 rho =
// exp(-1/2 k^T M^-1 k) / (2 pi sqrt det M), M = A - iC (abs 1e-6 of the maximum). Independently
// (Fieldtracing tests/test_sft_2d.py): a rectangle rotated with the eigenvectors of C separates
// into two slits along the eigenvectors, each \int_{-a}^{a} exp(i c u^2 / 2 - i q u) du, here
// by Simpson quadrature on a fine grid; the SFT approaches it to first order in the step. For a
// wide smooth field the SFT approaches the PFT (stationary phase, pft.hpp). The round trip SFT
// -> inverse SFT is exact to rounding.

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "field_reference.hpp"
#include "rtt/field/fourier.hpp"
#include "rtt/field/sft.hpp"

using rtt::field::centered_grid;
using rtt::field::CVec3;
using rtt::field::Domain;
using rtt::field::GriddedField;
using rtt::field::Mat2;
using rtt::field::SftResult;
using rtt::field::Vec2;
using rtt::field::test::Array;
using rtt::field::test::decode_array;
using rtt::field::test::load_field_reference;
using C = std::complex<double>;

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kLength = 3.0;  // window in mm

Mat2 rotation(double deg) {
  const double a = deg * kPi / 180.0;
  return Mat2{{std::cos(a), -std::sin(a)}, {std::sin(a), std::cos(a)}};
}

// C with the eigenvalues 8000 and -5000 1/mm^2 (a saddle), eigenvectors rotated by 30 degrees
const Mat2 kRot = rotation(30.0);
const Mat2 kC = kRot * Mat2{{8000.0, 0.0}, {0.0, -5000.0}} * kRot.transpose();

GriddedField grid(std::size_t n, double step, const Mat2& curvature) {
  GriddedField g;
  g.n = n;
  g.step = step;
  g.values.assign(n * n, CVec3::Zero());
  g.curvature = curvature;
  g.wavelength_um = 0.5;
  return g;
}

/// V = exp(-1/2 rho^T A rho) in component 0.
void fill_gaussian(GriddedField& g, const Mat2& a) {
  const std::vector<double> x = centered_grid(g.n, g.step);
  for (std::size_t r = 0; r < g.n; ++r) {
    for (std::size_t c = 0; c < g.n; ++c) {
      const Vec2 p(x[c], x[r]);
      g.values[r * g.n + c][0] = std::exp(-0.5 * p.dot(a * p));
    }
  }
}

/// \int_{-a}^{a} exp(i c u^2 / 2 - i q u) du by Simpson's rule on 400001 nodes.
C slit(double c, double a, double q) {
  constexpr std::size_t kN = 400'000;
  const double h = 2.0 * a / static_cast<double>(kN);
  C sum(0.0, 0.0);
  for (std::size_t j = 0; j <= kN; ++j) {
    const double u = -a + h * static_cast<double>(j);
    const double w = (j == 0 || j == kN) ? 1.0 : (j % 2 == 1 ? 4.0 : 2.0);
    sum += w * std::exp(C(0.0, 0.5 * c * u * u - q * u));
  }
  return sum * h / 3.0;
}

/// Largest deviation of the SFT of a rotated rectangle (half widths 0.6 and 0.4 mm along the
/// eigenvectors of C) from the separated slit integrals, relative to the largest reference.
double rotated_rect_error(std::size_t n) {
  constexpr double kA1 = 0.6;
  constexpr double kA2 = 0.4;
  const double step = kLength / static_cast<double>(n);
  GriddedField g = grid(n, step, kC);
  const std::vector<double> w = rtt::field::region_weights(
      n, step,
      [](double px, double py) {
        const double u = kRot(0, 0) * px + kRot(1, 0) * py;
        const double v = kRot(0, 1) * px + kRot(1, 1) * py;
        return std::abs(u) <= kA1 && std::abs(v) <= kA2;
      },
      2);
  for (std::size_t i = 0; i < n * n; ++i) g.values[i][0] = w[i];
  const SftResult s = rtt::field::sft(g);
  const std::array<Vec2, 6> probes = {Vec2(0.0, 0.0),   Vec2(0.2, 0.1),   Vec2(0.5, 0.2),
                                      Vec2(0.45, 0.45), Vec2(-0.3, 0.25), Vec2(0.7, 0.0)};
  const std::vector<double> x = centered_grid(n, step);
  double err = 0.0;
  double peak = 0.0;
  for (const Vec2& p : probes) {
    const auto c = static_cast<std::size_t>(std::lround(p.x() / step) + static_cast<long>(n / 2));
    const auto r = static_cast<std::size_t>(std::lround(p.y() / step) + static_cast<long>(n / 2));
    const Vec2 k = s.field.lattice * Vec2(x[c], x[r]);
    const double phase = 0.5 * k.dot(s.field.curvature * k);
    const C value = s.field.values[r * n + c][0] * std::exp(C(0.0, phase));
    const Vec2 q = kRot.transpose() * k;  // components along the eigenvectors
    const C ref = slit(8000.0, kA1, q.x()) * slit(-5000.0, kA2, q.y()) / (4.0 * kPi * kPi);
    err = std::max(err, std::abs(value - ref));
    peak = std::max(peak, std::abs(ref));
  }
  return err / peak;
}

}  // namespace

TEST_CASE("sft_gauss_chirp: against the reference file and the closed form", "[field][sft]") {
  const auto r =
      load_field_reference(std::string(RTT_REFERENCE_DIR) + "/field/sft_gauss_chirp.result.json");
  const auto n = static_cast<std::size_t>(r.parameters.at("n").get<int>());
  const double step = r.parameters.at("step_mm").get<double>();
  const Array c = decode_array(r.inputs.at("c_per_mm2"), "/inputs/c_per_mm2");
  const Array a = decode_array(r.inputs.at("a_per_mm2"), "/inputs/a_per_mm2");
  const Array k = decode_array(r.expected.at("k_per_mm"), "/expected/k_per_mm");
  const Array residual = decode_array(r.expected.at("residual"), "/expected/residual");
  const Array phase = decode_array(r.expected.at("phase"), "/expected/phase");
  const Array spectrum = decode_array(r.reference.at("spectrum"), "/reference/spectrum");
  REQUIRE(n == 512);
  REQUIRE(k.shape == std::vector<std::size_t>{9, 9, 2});
  const Mat2 cm{{c.real[0], c.real[1]}, {c.real[2], c.real[3]}};
  const Mat2 am{{a.real[0], a.real[1]}, {a.real[2], a.real[3]}};
  GriddedField g = grid(n, step, cm);
  fill_gaussian(g, am);
  const SftResult s = rtt::field::sft(g);
  CHECK(s.field.domain == Domain::Frequency);
  CHECK(s.field.lattice == cm);
  CHECK((s.field.curvature * cm + Mat2::Identity()).norm() < 1e-15);
  const std::vector<double> x = centered_grid(n, step);
  REQUIRE(r.tolerance.rel.has_value());
  REQUIRE(r.tolerance.abs.has_value());
  REQUIRE(r.reference_tolerance.abs.has_value());
  const double rel = r.tolerance.rel.value_or(0.0);
  const double abs = r.tolerance.abs.value_or(0.0);
  const double ref_abs = r.reference_tolerance.abs.value_or(0.0);
  for (std::size_t i = 0; i < 9; ++i) {
    for (std::size_t j = 0; j < 9; ++j) {
      INFO("subset " << i << ", " << j);
      const std::size_t row = n / 2 - 64 + 16 * i;
      const std::size_t col = n / 2 - 64 + 16 * j;
      const std::size_t e = 9 * i + j;
      const Vec2 kk = s.field.lattice * Vec2(x[col], x[row]);
      CHECK(std::abs(kk.x() - k.real[2 * e]) <= 1e-12 * std::abs(k.real[2 * e]) + 1e-12);
      CHECK(std::abs(kk.y() - k.real[2 * e + 1]) <= 1e-12 * std::abs(k.real[2 * e + 1]) + 1e-12);
      const C v = s.field.values[row * n + col][0];
      CHECK(std::abs(v - residual.complex[e]) <= abs + rel * std::abs(residual.complex[e]));
      const double ph = 0.5 * kk.dot(s.field.curvature * kk);
      CHECK(std::abs(ph - phase.real[e]) <= 1e-12 + rel * std::abs(phase.real[e]));
      CHECK(std::abs(v * std::exp(C(0.0, ph)) - spectrum.complex[e]) <= ref_abs);
      CHECK(s.field.values[row * n + col][1] == C(0.0, 0.0));
    }
  }
  // content guard: the subset reaches phases of hundreds of rad and values well above the bound
  CHECK(std::abs(phase.real[0]) > 100.0);
  CHECK(std::abs(spectrum.complex[40]) > 1e4 * ref_abs);
}

TEST_CASE("sft: a wide smooth field approaches the PFT", "[field][sft]") {
  // without edge the residual approaches V(C^-1 k) exp(i pi sigma / 4) / (2 pi sqrt|det C|);
  // sigma = 0 for the saddle
  const Mat2 rot_a = rotation(50.0);
  const Mat2 a = rot_a * Mat2{{1.0 / 0.09, 0.0}, {0.0, 1.0 / 0.04}} * rot_a.transpose();
  constexpr std::size_t kN = 1024;
  GriddedField g = grid(kN, kLength / kN, kC);
  fill_gaussian(g, a);
  const SftResult s = rtt::field::sft(g);
  CHECK(s.warnings.empty());
  const double scale =
      1.0 / (2.0 * kPi * std::sqrt(std::abs(kC(0, 0) * kC(1, 1) - kC(0, 1) * kC(1, 0))));
  double err = 0.0;
  double peak = 0.0;
  for (std::size_t i = 0; i < kN * kN; ++i) {
    const C pft = g.values[i][0] * scale;
    err = std::max(err, std::abs(s.field.values[i][0] - pft));
    peak = std::max(peak, std::abs(pft));
  }
  INFO("error " << err / peak);
  CHECK(err < 2e-3 * peak);
}

TEST_CASE("sft and inverse_sft: the round trip is exact", "[field][sft]") {
  // even and odd n (the index shifts differ, as numpy's ifftshift / fftshift)
  for (const std::size_t n : {std::size_t{512}, std::size_t{243}}) {
    INFO("n = " << n);
    const double step = kLength / static_cast<double>(n);
    GriddedField g = grid(n, step, kC);
    const Mat2 rot_a = rotation(50.0);
    fill_gaussian(g, rot_a * Mat2{{1.0 / 0.09, 0.0}, {0.0, 1.0 / 0.04}} * rot_a.transpose());
    // not band-limited on purpose: a deterministic rough modulation, and all three components
    for (std::size_t i = 0; i < n * n; ++i) {
      const double rough = 0.1 * std::sin(12.9898 * static_cast<double>(i % 977) +
                                          78.233 * static_cast<double>(i % 1013));
      g.values[i][0] *= 1.0 + rough;
      g.values[i][1] = C(0.0, 0.5) * g.values[i][0];
      g.values[i][2] = C(rough, -rough);
    }
    const SftResult s = rtt::field::sft(g);
    const SftResult back = rtt::field::inverse_sft(s.field);
    CHECK(back.field.domain == Domain::Space);
    CHECK((back.field.lattice - Mat2::Identity()).norm() < 1e-12);
    CHECK((back.field.curvature - kC).norm() < 1e-12 * kC.norm());
    CHECK(back.warnings.empty());
    double err = 0.0;
    for (std::size_t i = 0; i < n * n; ++i) {
      err = std::max(err, (back.field.values[i] - g.values[i]).norm());
    }
    INFO("round trip " << err);
    CHECK(err < 1e-10);
    // the lattice C^-1 C is I only to rounding; the grid is plain again for the next SFT
    const SftResult again = rtt::field::sft(back.field);
    double diff = 0.0;
    for (std::size_t i = 0; i < n * n; ++i) {
      diff = std::max(diff, (again.field.values[i] - s.field.values[i]).norm());
    }
    CHECK(diff < 1e-12);
  }
}

TEST_CASE("sft: rotated rectangle against the slit integrals", "[field][sft]") {
  // The error at a hard edge is first order in the step on average, but it oscillates from probe
  // to probe (Fieldtracing measured 1024 -> 2048 -> 4096: 3.7 %, 2.1 %, 1.2 %); 512 -> 1024 does
  // not halve it, so the pair starts at 1024 (Fieldtracing tests/test_sft_2d.py). Subpixel
  // weights with 2 x 2 sub-samples (Fieldtracing: 8 x 8) keep the test short under the
  // sanitizers; measured with Fieldtracing's sft_2d: 3.75 % and 2.00 % (8 x 8: 3.70 %, 2.06 %).
  const double e1024 = rotated_rect_error(1024);
  const double e2048 = rotated_rect_error(2048);
  INFO("errors " << e1024 << ", " << e2048);
  CHECK(e1024 < 5e-2);
  CHECK(e2048 < 2.5e-2);
  CHECK(e1024 / e2048 > 1.4);
  CHECK(e1024 / e2048 < 2.6);
}

TEST_CASE("check_sft_sampling and the warnings of sft", "[field][sft]") {
  CHECK(rtt::field::check_sft_sampling(1024, kLength / 1024, kC).empty());
  const auto coarse = rtt::field::check_sft_sampling(256, kLength / 256, kC);  // 11.7 um > w_c/4
  REQUIRE_FALSE(coarse.empty());
  CHECK(coarse[0].code == "field.sft_sampling");
  CHECK(coarse[0].message.find("edge resolution") != std::string::npos);
  const auto small = rtt::field::check_sft_sampling(4096, 0.5 / 4096, kC);
  REQUIRE_FALSE(small.empty());
  CHECK(std::ranges::any_of(small, [](const rtt::model::Diagnostic& d) {
    return d.message.find("transfer chirp") != std::string::npos;
  }));
  GriddedField g = grid(256, kLength / 256, kC);
  for (CVec3& v : g.values) v[0] = 1.0;
  const SftResult s = rtt::field::sft(g);
  CHECK(s.warnings.size() == coarse.size());
  CHECK(s.warnings[0].severity == rtt::model::Severity::Warning);
  CHECK(s.warnings[0].location.empty());
  CHECK(rtt::field::sft(g, {.q_min = 0.5}).warnings.empty());
}

TEST_CASE("circular_aperture_weights: the covered area", "[field][sft]") {
  const std::vector<double> w = rtt::field::circular_aperture_weights(200, 0.01, 0.7, 16);
  double sum = 0.0;
  for (const double v : w) sum += v;
  CHECK(std::abs(sum * 1e-4 - kPi * 0.49) < 1e-3 * kPi * 0.49);
  CHECK(w[100 * 200 + 100] == 1.0);  // centre
  CHECK(w[0] == 0.0);                // corner
  const auto edge = std::ranges::count_if(w, [](double v) { return v > 0.0 && v < 1.0; });
  CHECK(edge > 100);  // subpixel weights on the rim
}

TEST_CASE("sft, inverse_sft and the weights reject bad input", "[field][sft]") {
  GriddedField g = grid(8, 0.1, Mat2::Zero());
  CHECK_THROWS_AS(rtt::field::sft(g), std::invalid_argument);  // C singular
  g.curvature = kC;
  CHECK_THROWS_AS(rtt::field::sft(g, {.q_min = 0.0}), std::invalid_argument);
  g.lattice = 2.0 * Mat2::Identity();
  CHECK_THROWS_AS(rtt::field::sft(g), std::invalid_argument);  // not a plain grid
  g.lattice = Mat2::Identity();
  CHECK_THROWS_AS(rtt::field::inverse_sft(g), std::invalid_argument);  // space domain
  g.domain = Domain::Frequency;
  CHECK_THROWS_AS(rtt::field::sft(g), std::invalid_argument);
  g.curvature = Mat2::Zero();
  CHECK_THROWS_AS(rtt::field::inverse_sft(g), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::check_sft_sampling(0, 0.1, kC), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::check_sft_sampling(8, 0.0, kC), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::check_sft_sampling(8, 0.1, Mat2::Zero()), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::region_weights(8, 0.1, {}), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::region_weights(
                      8, 0.1, [](double, double) { return true; }, 0),
                  std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::circular_aperture_weights(8, 0.1, 0.0), std::invalid_argument);
}
