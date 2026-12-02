// Edge diffraction (#472; ADR 0059; edge.hpp). Port of Fieldtracing tests/test_edge.py,
// tests/test_edge_2d.py and tests/test_edge_uniform.py (Stand 26be0ed) without the slow cases.
//
// References, all independent of edge.cpp:
// - erfc on the diagonal: the Fresnel integrals C(x), S(x) (DLMF Eqs. (7.2.7), (7.2.8)) by
//   Gauss-Legendre quadrature with DLMF Eq. (7.5.8), and the asymptotic expansion DLMF Eq.
//   (7.12.1) for large |z| (remainder bounded by the first neglected term for |ph z| <= pi/4);
// - 1D edge integral: Gauss-Legendre quadrature;
// - rectangle with a separable quadratic phase: the product of two slit integrals
//   \int_{-a}^{a} exp(i (c x^2/2 - q x)) dx, each by Gauss-Legendre quadrature;
// - disc with an isotropic phase and U = 1: Hankel integral \int_0^R 2 pi r J0(k r)
//   exp(i c r^2/2) dr by Gauss-Legendre quadrature (for the 1e-12 case J0 by Bessel's integral,
//   DLMF Eq. (10.9.1), trapezoidal rule);
// - disc and triangle with a rotated anisotropic H and a Gaussian amplitude: direct 2D Gauss
//   quadrature (polar coordinates resp. the Duffy map), as in Fieldtracing.
// Scaling psi -> s psi, k -> s k keeps the rays and multiplies the wavenumber by s.

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "erfc_diagonal.hpp"
#include "field_reference.hpp"
#include "rtt/field/edge.hpp"
#include "rtt/math/bessel.hpp"
#include "rtt/math/quadrature.hpp"

using rtt::field::ApertureIntegrand;
using rtt::field::BoundaryNodes;
using rtt::field::EdgeTerms;
using rtt::field::Mat2;
using rtt::field::Vec2;
using rtt::field::detail::erfc_diagonal;
using rtt::field::test::Array;
using rtt::field::test::decode_array;
using rtt::field::test::load_field_reference;
using C = std::complex<double>;

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

double rel(C exact, C approx) {
  return std::abs(approx - exact) / std::abs(exact);
}

/// \int_lo^hi f by Gauss-Legendre with `panels` equal panels of `nodes` nodes.
C integrate(const std::function<C(double)>& f, double lo, double hi, int panels, int nodes) {
  const rtt::math::GaussLegendre gl = rtt::math::gauss_legendre(nodes);
  const double half = 0.5 * (hi - lo) / panels;
  C sum = 0.0;
  for (int p = 0; p < panels; ++p) {
    const double a = lo + 2.0 * half * p;
    for (std::size_t j = 0; j < gl.x.size(); ++j) {
      sum += half * gl.w[j] * f(a + half * (gl.x[j] + 1.0));
    }
  }
  return sum;
}

/// The integrand of a quadratic phase psi = rho^T H rho / 2 with amplitude `u`.
ApertureIntegrand quadratic(const Mat2& h, std::function<C(const Vec2&)> u) {
  return {std::move(u),
          [h](const Vec2& p) {
            return 0.5 * (p.x() * (h(0, 0) * p.x() + h(0, 1) * p.y()) +
                          p.y() * (h(1, 0) * p.x() + h(1, 1) * p.y()));
          },
          [h](const Vec2& p) {
            return Vec2(h(0, 0) * p.x() + h(0, 1) * p.y(), h(1, 0) * p.x() + h(1, 1) * p.y());
          }};
}

C ones(const Vec2&) {
  return 1.0;
}

/// Gaussian amplitude (sigma = 0.3 mm) with a linear slope, so that U(rho_b) != U(rho_s).
C gauss(const Vec2& p) {
  return std::exp(-(p.x() * p.x() + p.y() * p.y()) / (2.0 * 0.09)) * (1.0 + 0.3 * p.x());
}

// --- rectangle ---------------------------------------------------------------------------------

constexpr double kA = 0.5;  // rectangle half widths (mm)
constexpr double kB = 0.3;
const std::vector<Vec2> kRect{{-kA, -kB}, {kA, -kB}, {kA, kB}, {-kA, kB}};

/// \int_{-a}^{a} exp(i (c x^2/2 - q x)) dx by quadrature (about 0.1 to 0.25 rad per node).
C slit(double c, double a, double q) {
  const int panels = 40 + static_cast<int>(std::abs(c) * a * a / 10.0 + std::abs(q) * a / 10.0);
  return integrate([&](double x) { return std::polar(1.0, 0.5 * c * x * x - q * x); }, -a, a,
                   panels, 40);
}

struct Case {
  C exact;
  C approx;
};

/// Saddle phase c_x = 2000 s, c_y = -1500 s; k relative to the edge rays.
Case rect(double s, double kx_rel, double ky_rel, bool uniform) {
  const double cx = 2000.0 * s;
  const double cy = -1500.0 * s;
  const Vec2 k(kx_rel * cx * kA, ky_rel * cy * kB);
  const Mat2 h{{cx, 0.0}, {0.0, cy}};
  const C exact = slit(cx, kA, k.x()) * slit(cy, kB, k.y());
  return {exact, rtt::field::polygon_asymptotics(kRect, quadratic(h, ones), h, k, uniform).sum()};
}

// --- disc --------------------------------------------------------------------------------------

constexpr double kR = 0.5;  // disc radius (mm)

/// Isotropic phase c = 3000 s, U = 1, |k| = k_rel c R at the angle 0.3.
struct Disc {
  double c;
  Vec2 k;
  C exact;
};

/// J0(x) by Bessel's integral, NIST DLMF Eq. (10.9.1), J0(x) = (1/pi) \int_0^pi cos(x cos theta)
/// dtheta, with the trapezoidal rule over the full period (exponentially convergent; aliasing
/// J_N(x) negligible for N > 1.5 |x| + 64). Independent of the platform's libm Bessel function,
/// whose accuracy at x ~ 1e3 differs between libstdc++, libc++ and MSVC (#472, CI).
double j0_trapezoid(double x) {
  const int n = static_cast<int>(1.5 * std::abs(x)) + 64;
  double sum = 0.0;
  for (int j = 0; j < n; ++j) sum += std::cos(x * std::cos(2.0 * kPi * j / n));
  return sum / n;
}

Disc disc_isotropic(double s, double k_rel, double angle = 0.3, bool exact_j0 = false) {
  const double c = 3000.0 * s;
  const double kr = k_rel * c * kR;
  const Vec2 k = kr * Vec2(std::cos(angle), std::sin(angle));
  const int panels = 100 + static_cast<int>((kr * kR + c * kR * kR) / 5.0);
  const C exact = integrate(
      [&](double r) {
        const double j0 = exact_j0 ? j0_trapezoid(kr * r) : rtt::math::bessel_j0(kr * r);
        return 2.0 * kPi * r * j0 * std::polar(1.0, 0.5 * c * r * r);
      },
      0.0, kR, panels, 40);
  return {c, k, exact};
}

// --- general phase and amplitude ---------------------------------------------------------------

const std::vector<Vec2> kTriangle{{-0.4, -0.3}, {0.5, -0.2}, {0.0, 0.45}};  // counter-clockwise

Mat2 rotated_hessian(double s) {
  const double c = std::cos(0.4);
  const double sn = std::sin(0.4);
  // Q diag(3000, 2000) Q^T, written out
  const double a = 3000.0 * s;
  const double b = 2000.0 * s;
  const double off = (a - b) * c * sn;
  return Mat2{{a * c * c + b * sn * sn, off}, {off, a * sn * sn + b * c * c}};
}

C phase_term(const Mat2& h, const Vec2& k, const Vec2& p) {
  const double psi = 0.5 * (p.x() * (h(0, 0) * p.x() + h(0, 1) * p.y()) +
                            p.y() * (h(1, 0) * p.x() + h(1, 1) * p.y()));
  return gauss(p) * std::polar(1.0, psi - (p.x() * k.x() + p.y() * k.y()));
}

/// Gauss-Legendre rule of n nodes on [0, 1] in panels of at most 500 nodes.
std::pair<std::vector<double>, std::vector<double>> unit_rule(int n) {
  const int panels = (n + 499) / 500;
  const rtt::math::GaussLegendre gl = rtt::math::gauss_legendre(n / panels);
  std::vector<double> x;
  std::vector<double> w;
  const double half = 0.5 / panels;
  for (int p = 0; p < panels; ++p) {
    for (std::size_t j = 0; j < gl.x.size(); ++j) {
      x.push_back(2.0 * half * p + half * (gl.x[j] + 1.0));
      w.push_back(half * gl.w[j]);
    }
  }
  return {x, w};
}

C reference_disc(const Mat2& h, const Vec2& k, int n_r, int n_phi) {
  const auto [x, w] = unit_rule(n_r);
  C total = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double r = kR * x[i];
    C ring = 0.0;
    for (int j = 0; j < n_phi; ++j) {
      const double phi = 2.0 * kPi * j / n_phi;
      ring += phase_term(h, k, Vec2(r * std::cos(phi), r * std::sin(phi)));
    }
    total += kR * w[i] * r * (2.0 * kPi / n_phi) * ring;
  }
  return total;
}

C reference_triangle(const Mat2& h, const Vec2& k, int n) {
  // Duffy map p = v0 + u (v1 - v0) + u v (v2 - v1), Jacobian u |det|
  const auto [x, w] = unit_rule(n);
  const Vec2 e1 = kTriangle[1] - kTriangle[0];
  const Vec2 e2 = kTriangle[2] - kTriangle[1];
  const double det = std::abs(e1.x() * e2.y() - e1.y() * e2.x());
  C total = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    for (std::size_t j = 0; j < x.size(); ++j) {
      const Vec2 p = kTriangle[0] + x[i] * e1 + x[i] * x[j] * e2;
      total += w[i] * w[j] * x[i] * phase_term(h, k, p);
    }
  }
  return det * total;
}

}  // namespace

// --- erfc on the diagonal ----------------------------------------------------------------------

TEST_CASE("erfc at z = exp(-+i pi/4) u against the Fresnel integrals", "[field][edge]") {
  // Decision on #472: erfc is only needed on the diagonals; erfc_diagonal takes the real u and
  // forms z itself, so its argument lies on the diagonal by construction. This test checks the
  // value at exactly that complex z against an independent computation.
  // DLMF (7.5.7), (7.5.8): C(x) +- i S(x) = (1/2)(1 +- i) erf(zeta), zeta = (1/2) sqrt(pi)
  // (1 -+ i) x = exp(-+i pi/4) u with u = x sqrt(pi/2); C, S by quadrature of (7.2.7), (7.2.8).
  CHECK(erfc_diagonal(0.0, 1.0) == C(1.0, 0.0));
  for (const double x : {0.05, 0.5, 1.0, 1.5, 1.6, 1.7, 2.5, 4.0, 6.0}) {
    INFO("x = " << x);
    const int panels = 10 + static_cast<int>(x * x * 5.0);
    const C fresnel = integrate([](double t) { return std::polar(1.0, 0.5 * kPi * t * t); }, 0.0, x,
                                panels, 30);  // C + i S
    const double u = x * std::sqrt(kPi / 2.0);
    const C upper = 0.5 * C(1.0, 1.0) * (1.0 - erfc_diagonal(u, 1.0));
    const C lower = 0.5 * C(1.0, -1.0) * (1.0 - erfc_diagonal(u, -1.0));
    CHECK(std::abs(upper - fresnel) < 1e-13);
    CHECK(std::abs(lower - std::conj(fresnel)) < 1e-13);
    // the odd Fresnel integrals give the negative diagonal (DLMF (7.4.5))
    CHECK(std::abs(0.5 * C(1.0, 1.0) * (1.0 - erfc_diagonal(-u, 1.0)) + fresnel) < 1e-13);
  }
}

TEST_CASE("erfc on the diagonal: asymptotics, continuity and symmetry", "[field][edge]") {
  // DLMF (7.12.1): erfc z ~ e^{-z^2} / (sqrt(pi) z) (1 - 1/(2 z^2) + 3/(4 z^4)), remainder below
  // the next term 15/(8 z^6) (|ph z| = pi/4); at u = 100 that is 2e-12 relative.
  for (const double sign : {1.0, -1.0}) {
    const double u = 100.0;
    const C z = u / std::numbers::sqrt2 * C(1.0, -sign);
    const C z2 = z * z;
    const C expected =
        std::exp(-z2) / (std::sqrt(kPi) * z) * (1.0 - 1.0 / (2.0 * z2) + 3.0 / (4.0 * z2 * z2));
    CHECK(rel(expected, erfc_diagonal(u, sign)) < 1e-11);
    // series (|u| <= 2) and continued fraction (|u| > 2) meet continuously
    CHECK(std::abs(erfc_diagonal(2.0, sign) - erfc_diagonal(std::nextafter(2.0, 3.0), sign)) <
          1e-13);
    CHECK(std::abs(erfc_diagonal(-2.0, sign) - erfc_diagonal(std::nextafter(-2.0, -3.0), sign)) <
          1e-13);
  }
  for (const double u : {-7.0, -1.0, 0.3, 2.5, 40.0}) {
    // real Taylor coefficients: erfc(conj z) = conj(erfc z)
    CHECK(std::abs(erfc_diagonal(u, -1.0) - std::conj(erfc_diagonal(u, 1.0))) < 1e-15);
  }
  CHECK(std::isnan(erfc_diagonal(kNaN, 1.0).real()));
  CHECK(std::isnan(erfc_diagonal(kInf, 1.0).real()));
  CHECK(std::isnan(erfc_diagonal(1.0, 0.0).real()));
}

// --- one dimension (Fieldtracing test_edge.py, paper T5) ---------------------------------------

namespace {

constexpr double kC1 = 2000.0;  // psi = C x^2/2 (1/mm^2)
constexpr double kXe = 0.3;     // field kept for x <= XE (mm)

double amp1(double x) {
  return std::exp(-x * x / 4.0);
}

C pft1(double k) {
  const double xs = k / kC1;
  return std::sqrt(2.0 * kPi / kC1) * std::polar(1.0, 0.25 * kPi) * amp1(xs) *
         std::polar(1.0, kC1 * xs * xs / 2.0 - k * xs) / (2.0 * kPi);
}

}  // namespace

TEST_CASE("edge 1D: the uniform formula matches quadrature", "[field][edge]") {
  for (const double offset : {-0.05, -0.01, 0.0, 0.01, 0.05}) {
    INFO("offset " << offset);
    const double k = kC1 * (kXe + offset);
    // Fieldtracing integrates from -3 mm (trapezoid, 2e6 points); here Gauss-Legendre
    const C exact =
        integrate([&](double x) { return amp1(x) * std::polar(1.0, kC1 * x * x / 2.0 - k * x); },
                  -3.0, kXe, 4000, 20) /
        (2.0 * kPi);
    const C uniform = pft1(k) * rtt::field::uniform_edge_factor(k / kC1, kXe, kC1);
    CHECK(rel(exact, uniform) < 1e-2);  // paper: 0.1-0.9 %
  }
}

TEST_CASE("edge 1D: the shadow boundary halves the amplitude", "[field][edge]") {
  CHECK(std::abs(rtt::field::uniform_edge_factor(kXe, kXe, kC1) - 0.5) < 1e-15);
  CHECK(std::abs(rtt::field::uniform_edge_factor(kXe, kXe, -kC1) - 0.5) < 1e-15);
  CHECK_THROWS_AS(rtt::field::uniform_edge_factor(0.0, kXe, 0.0), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::uniform_edge_factor(kNaN, kXe, kC1), std::invalid_argument);
}

TEST_CASE("edge 1D: the uniform formula tends to the edge wave in the shadow", "[field][edge]") {
  const double k = kC1 * (kXe + 0.5);  // deep shadow, |z| = sqrt(C/2) 0.5 ~ 16
  const double xs = k / kC1;
  const C uniform = pft1(k) * rtt::field::uniform_edge_factor(xs, kXe, kC1);
  // same amplitude at the edge as the PFT uses at x_s (asymptotic statement for U ~ const)
  const C wave = rtt::field::edge_wave_1d(amp1(xs), kC1 * kXe * kXe / 2.0, kC1 * kXe, kXe, k);
  CHECK(rel(wave, uniform) < 5e-3);
}

// --- boundary nodes ----------------------------------------------------------------------------

TEST_CASE("edge: boundary nodes integrate length, normals and area", "[field][edge]") {
  // divergence theorem: \oint nu dl = 0, \oint x nu_x dl = area
  const BoundaryNodes poly = rtt::field::polygon_nodes(kRect, 2000);
  REQUIRE(poly.points.size() == 4 * 2000);  // 4 panels of 500 per edge
  double length = 0.0;
  Vec2 normal_sum = Vec2::Zero();
  double area = 0.0;
  for (std::size_t i = 0; i < poly.points.size(); ++i) {
    length += poly.weights[i];
    normal_sum += poly.weights[i] * poly.normals[i];
    area += poly.weights[i] * poly.points[i].x() * poly.normals[i].x();
  }
  CHECK(std::abs(length - 4.0 * (kA + kB)) < 1e-13);
  CHECK(normal_sum.norm() < 1e-13);
  CHECK(std::abs(area - 4.0 * kA * kB) < 1e-13);
  CHECK(rtt::field::polygon_nodes(kRect, 1001).points.size() == 4 * 3 * 334);

  const BoundaryNodes circle = rtt::field::circle_nodes(kR, 1000);
  double c_length = 0.0;
  double c_area = 0.0;
  for (std::size_t i = 0; i < circle.points.size(); ++i) {
    c_length += circle.weights[i];
    c_area += circle.weights[i] * circle.points[i].x() * circle.normals[i].x();
    CHECK(std::abs(circle.points[i].norm() - kR) < 1e-15);
  }
  CHECK(std::abs(c_length - 2.0 * kPi * kR) < 1e-13);
  CHECK(std::abs(c_area - kPi * kR * kR) < 1e-13);
}

// --- two dimensions (Fieldtracing test_edge_2d.py) ---------------------------------------------

TEST_CASE("edge 2D: PFT plus boundary integral is exact for an isotropic phase on a disc",
          "[field][edge]") {
  // For U = 1 and H = c I the field grad Phi / |grad Phi|^2 is divergence-free in 2D, so the PFT
  // term plus the boundary integral is exact (lit, near-boundary and shadow frequencies).
  for (const double k_rel : {0.5, 0.9, 1.2}) {
    INFO("k_rel " << k_rel);
    // J0 by Bessel's integral: the libm J0 of libstdc++ alone is off by 4e-12 here
    const Disc d = disc_isotropic(1.0, k_rel, 0.3, true);
    const Mat2 h = d.c * Mat2::Identity();
    const ApertureIntegrand f = quadratic(h, ones);
    const EdgeTerms terms = rtt::field::circle_asymptotics(kR, f, h, d.k);
    const C numeric =
        terms.first + rtt::field::boundary_integral(rtt::field::circle_nodes(kR, 40000), f, d.k);
    CHECK(rel(d.exact, numeric) < 1e-12);  // #472 (Fieldtracing: 1e-10 against scipy quad)
  }
}

TEST_CASE("edge 2D: the critical points on a disc converge like k^(-1/2)", "[field][edge]") {
  for (const auto& [k_rel, tol] :
       std::array<std::pair<double, double>, 3>{{{0.5, 5e-4}, {0.9, 3e-2}, {1.2, 5e-2}}}) {
    INFO("k_rel " << k_rel);
    std::array<double, 2> errors{};
    for (std::size_t i = 0; i < 2; ++i) {
      const Disc d = disc_isotropic(i == 0 ? 1.0 : 4.0, k_rel);
      const Mat2 h = d.c * Mat2::Identity();
      const EdgeTerms terms = rtt::field::circle_asymptotics(kR, quadratic(h, ones), h, d.k);
      CHECK(terms.third == C(0.0, 0.0));
      errors.at(i) = rel(d.exact, terms.first + terms.second);
    }
    CHECK(errors[0] < tol);
    CHECK(errors[0] / errors[1] > 3.5);  // four times the wavenumber
  }
}

TEST_CASE("edge 2D: critical points of the disc on the grid angles", "[field][edge]") {
  // Decision on #472: with k along an axis and an isotropic phase the second-kind points lie
  // exactly on grid angles of the search (tangential component 0 there); they must not be lost
  // (Fieldtracing loses them). Tolerances as for the angle 0.3.
  // with the angle exactly 0 the tangential component vanishes on the grid node 0
  REQUIRE(disc_isotropic(1.0, 0.5, 0.0).k.y() == 0.0);
  for (const double angle : {0.0, 0.5 * kPi, kPi, 1.5 * kPi}) {
    INFO("angle " << angle);
    const Disc lit = disc_isotropic(1.0, 0.5, angle);
    const Mat2 h = lit.c * Mat2::Identity();
    const ApertureIntegrand f = quadratic(h, ones);
    CHECK(rel(lit.exact, rtt::field::circle_asymptotics(kR, f, h, lit.k).sum()) < 5e-4);
    const Disc boundary = disc_isotropic(1.0, 1.0, angle);
    CHECK(rel(boundary.exact, rtt::field::circle_asymptotics(kR, f, h, boundary.k, true).sum()) <
          3e-5);
  }
}

TEST_CASE("edge 2D: rectangle in the lit region", "[field][edge]") {
  // stationary point inside: PFT + edges (2nd kind) + corners (3rd kind)
  std::array<double, 2> err_num{};
  std::array<double, 2> err_asym{};
  for (std::size_t i = 0; i < 2; ++i) {
    const double s = i == 0 ? 1.0 : 4.0;
    const double cx = 2000.0 * s;
    const double cy = -1500.0 * s;
    const Vec2 k(0.2 * cx * kA, 0.3 * cy * kB);
    const Mat2 h{{cx, 0.0}, {0.0, cy}};
    const ApertureIntegrand f = quadratic(h, ones);
    const C exact = slit(cx, kA, k.x()) * slit(cy, kB, k.y());
    const EdgeTerms t = rtt::field::polygon_asymptotics(kRect, f, h, k);
    const C numeric =
        t.first + rtt::field::boundary_integral(rtt::field::polygon_nodes(kRect, 4000), f, k);
    err_num.at(i) = rel(exact, numeric);
    err_asym.at(i) = rel(exact, t.sum());
    CHECK(std::abs(t.first - exact) > 10.0 * std::abs(t.sum() - exact));  // edges matter
  }
  CHECK(err_asym[0] < 2e-3);
  CHECK(err_num[0] < 3e-3);
  CHECK(err_asym[0] / err_asym[1] > 5.0);
  CHECK(err_num[0] / err_num[1] > 5.0);
}

TEST_CASE("edge 2D: rectangle in the shadow regions", "[field][edge]") {
  // (1.3, 0.2): only 2nd-kind points on the y edges and corners; (1.4, 1.5): corners only
  for (const auto& [kx, ky, tol] :
       std::array<std::array<double, 3>, 2>{{{1.3, 0.2, 3e-2}, {1.4, 1.5, 2e-2}}}) {
    INFO("k_rel " << kx << ", " << ky);
    std::array<double, 2> errors{};
    for (std::size_t i = 0; i < 2; ++i) {
      const double s = i == 0 ? 1.0 : 4.0;
      const double cx = 2000.0 * s;
      const double cy = -1500.0 * s;
      const Vec2 k(kx * cx * kA, ky * cy * kB);
      const Mat2 h{{cx, 0.0}, {0.0, cy}};
      const C exact = slit(cx, kA, k.x()) * slit(cy, kB, k.y());
      const EdgeTerms t = rtt::field::polygon_asymptotics(kRect, quadratic(h, ones), h, k);
      CHECK(t.first == C(0.0, 0.0));
      errors.at(i) = rel(exact, t.second + t.third);
      if (i == 0 && kx == 1.4) {
        CHECK(std::abs(t.second - exact) > 0.9 * std::abs(exact));  // without corners: nothing
      }
    }
    CHECK(errors[0] < tol);
    CHECK(errors[1] < errors[0]);
  }
}

// --- uniform solution (Fieldtracing test_edge_uniform.py) --------------------------------------

TEST_CASE("edge uniform: rectangle across the shadow boundary of an edge", "[field][edge]") {
  // stationary point near the edge y = B (shadow side for ky > 1)
  for (const double ky : {0.9, 0.95, 1.05, 1.1}) {
    INFO("ky " << ky);
    const Case c1 = rect(1.0, 0.5, ky, true);
    const Case c4 = rect(4.0, 0.5, ky, true);
    const double e1 = rel(c1.exact, c1.approx);
    CHECK(e1 < 5e-4);
    CHECK(e1 / rel(c4.exact, c4.approx) > 7.0);  // better than O(1/k) here
    const Case plain = rect(1.0, 0.5, ky, false);
    CHECK(rel(plain.exact, plain.approx) > 100.0 * e1);
  }
}

TEST_CASE("edge uniform: rectangle at the double transition", "[field][edge]") {
  // ky = 1: the stationary point lies on the edge y = B while the second-kind points of the edges
  // x = +-A sit on the corners (H diagonal in the edge axes). Here the error is O(1/k) and the
  // result has a small jump across the shadow line; the plain formula divides by zero.
  for (const double ky : {1.0 - 1e-6, 1.0, 1.0 + 1e-6}) {
    INFO("ky " << ky);
    std::array<double, 3> e{};
    for (std::size_t i = 0; i < 3; ++i) {
      const Case c = rect(std::array{1.0, 4.0, 16.0}.at(i), 0.5, ky, true);
      e.at(i) = rel(c.exact, c.approx);
    }
    CHECK(e[0] < 4e-3);
    CHECK(e[0] / e[1] > 3.5);
    CHECK(e[1] / e[2] > 3.5);
  }
  const C below = rect(1.0, 0.5, 1.0 - 1e-12, true).approx;
  const C above = rect(1.0, 0.5, 1.0 + 1e-12, true).approx;
  CHECK(std::abs(above - below) < 1e-3 * std::abs(above));
}

TEST_CASE("edge uniform: rectangle at a corner transition", "[field][edge]") {
  // double shadow (kx = 1.3): only a second-kind point on x = A, passing the corner (A, B); the
  // field there is small, errors are relative to it
  for (const auto& [ky, tol] : std::array<std::pair<double, double>, 4>{
           {{0.97, 5e-2}, {0.99, 0.2}, {1.01, 0.2}, {1.03, 7e-2}}}) {
    INFO("ky " << ky);
    std::array<double, 3> e{};
    for (std::size_t i = 0; i < 3; ++i) {
      const Case c = rect(std::array{1.0, 4.0, 16.0}.at(i), 1.3, ky, true);
      e.at(i) = rel(c.exact, c.approx);
    }
    CHECK(e[0] < tol);
    CHECK(e[0] / e[1] > 7.0);
    CHECK(e[1] / e[2] > 7.0);
    const Case plain = rect(1.0, 1.3, ky, false);
    CHECK(rel(plain.exact, plain.approx) > 10.0 * e[0]);
  }
}

TEST_CASE("edge uniform: rectangle far from the transitions is not worse", "[field][edge]") {
  for (const auto& [kx, ky] :
       std::array<std::pair<double, double>, 4>{{{0.2, 0.3}, {1.3, 0.2}, {1.4, 1.5}, {0.5, 0.6}}}) {
    for (const double s : {1.0, 4.0}) {
      INFO("k_rel " << kx << ", " << ky << ", s " << s);
      const Case u = rect(s, kx, ky, true);
      const Case p = rect(s, kx, ky, false);
      CHECK(rel(u.exact, u.approx) <= rel(p.exact, p.approx));
    }
  }
}

TEST_CASE("edge uniform: disc across the shadow boundary", "[field][edge]") {
  // non-uniform: 30 % (0.97) up to a division by zero (1.0); uniform: < 3e-5 everywhere
  for (const double k_rel : {0.9, 0.97, 1.0, 1.03, 1.1}) {
    INFO("k_rel " << k_rel);
    std::array<double, 2> errors{};
    for (std::size_t i = 0; i < 2; ++i) {
      const Disc d = disc_isotropic(i == 0 ? 1.0 : 4.0, k_rel);
      const Mat2 h = d.c * Mat2::Identity();
      errors.at(i) =
          rel(d.exact, rtt::field::circle_asymptotics(kR, quadratic(h, ones), h, d.k, true).sum());
    }
    CHECK(errors[0] < 3e-5);
    CHECK(errors[0] / errors[1] > 2.0);  // O(1/k) or better (the curvature term limits it)
  }
}

TEST_CASE("edge uniform: disc continuous on the shadow boundary", "[field][edge]") {
  // the remainder S - PFT tail is regularised for |z| < 1e-3: no jump at Delta = 0 (Delta = 0 at
  // k_rel = 1, |z| ~ 2e-4 at k_rel = 1 +- 1e-7): the second difference is far below the first
  std::array<C, 3> v{};
  for (std::size_t i = 0; i < 3; ++i) {
    const double d = std::array{-1e-7, 0.0, 1e-7}.at(i);
    const double c = 3000.0;
    const Vec2 k = (1.0 + d) * c * kR * Vec2(std::cos(0.3), std::sin(0.3));
    const Mat2 h = c * Mat2::Identity();
    v.at(i) = rtt::field::circle_asymptotics(kR, quadratic(h, ones), h, k, true).sum();
  }
  CHECK(std::abs(v[2] - 2.0 * v[1] + v[0]) < 1e-3 * std::abs(v[2] - v[0]));
}

TEST_CASE("edge uniform: disc with a general phase and amplitude", "[field][edge]") {
  const Mat2 h = rotated_hessian(1.0);
  for (const double kappa : {0.97, 1.0, 1.03}) {
    INFO("kappa " << kappa);
    const Vec2 rho = kappa * kR * Vec2(std::cos(0.3), std::sin(0.3));
    const Vec2 k(h(0, 0) * rho.x() + h(0, 1) * rho.y(), h(1, 0) * rho.x() + h(1, 1) * rho.y());
    const C approx = rtt::field::circle_asymptotics(kR, quadratic(h, gauss), h, k, true).sum();
    CHECK(rel(reference_disc(h, k, 800, 1600), approx) < 4e-4);
  }
}

TEST_CASE("edge uniform: triangle with a general phase and amplitude", "[field][edge]") {
  const Mat2 h = rotated_hessian(1.0);
  const Vec2 a = kTriangle[0];
  const Vec2 b = kTriangle[1];
  const Vec2 t = (b - a) / (b - a).norm();
  for (const double offset : {-0.02, 0.0, 0.02}) {
    INFO("offset " << offset);
    const Vec2 rho = a + 0.45 * (b - a) + offset * Vec2(t.y(), -t.x());  // near edge 0
    const Vec2 k(h(0, 0) * rho.x() + h(0, 1) * rho.y(), h(1, 0) * rho.x() + h(1, 1) * rho.y());
    const ApertureIntegrand f = quadratic(h, gauss);
    const C exact = reference_triangle(h, k, 1200);
    const C approx = rtt::field::polygon_asymptotics(kTriangle, f, h, k, true).sum();
    const C plain = rtt::field::polygon_asymptotics(kTriangle, f, h, k).sum();
    CHECK(rel(exact, approx) < 4e-3);
    CHECK_FALSE(std::abs(plain - exact) < 30.0 * std::abs(approx - exact));  // NaN at 0 passes
  }
}

TEST_CASE("edge_uniform_rectangle: against the reference file", "[field][edge]") {
  const auto r = load_field_reference(std::string(RTT_REFERENCE_DIR) +
                                      "/field/edge_uniform_rectangle.result.json");
  const Array vertices = decode_array(r.inputs.at("vertices_mm"), "/inputs/vertices_mm");
  const Array hessian = decode_array(r.inputs.at("hessian_per_mm2"), "/inputs/hessian_per_mm2");
  const Array ks = decode_array(r.inputs.at("k_per_mm"), "/inputs/k_per_mm");
  const Array first = decode_array(r.expected.at("first"), "/expected/first");
  const Array second = decode_array(r.expected.at("second"), "/expected/second");
  const Array third = decode_array(r.expected.at("third"), "/expected/third");
  const Array integral = decode_array(r.expected.at("integral"), "/expected/integral");
  const Array reference = decode_array(r.reference.at("integral"), "/reference/integral");
  REQUIRE(vertices.shape == std::vector<std::size_t>{4, 2});
  REQUIRE(ks.shape.at(0) == 4);
  REQUIRE(r.tolerance.rel.has_value());
  REQUIRE(r.tolerance.abs.has_value());
  REQUIRE(r.reference_tolerance.rel.has_value());
  const double tol_rel = r.tolerance.rel.value_or(0.0);
  const double tol_abs = r.tolerance.abs.value_or(0.0);
  const double ref_rel = r.reference_tolerance.rel.value_or(0.0);
  std::vector<Vec2> poly;
  for (std::size_t i = 0; i < 4; ++i) {
    poly.emplace_back(vertices.real[2 * i], vertices.real[2 * i + 1]);
  }
  const Mat2 h{{hessian.real[0], hessian.real[1]}, {hessian.real[2], hessian.real[3]}};
  const auto close = [&](C a, C b) { return std::abs(a - b) <= tol_abs + tol_rel * std::abs(b); };
  for (std::size_t i = 0; i < 4; ++i) {
    INFO("case " << i);
    const Vec2 k(ks.real[2 * i], ks.real[2 * i + 1]);
    const EdgeTerms t = rtt::field::polygon_asymptotics(poly, quadratic(h, ones), h, k, true);
    CHECK(close(t.first, first.complex[i]));
    CHECK(close(t.second, second.complex[i]));
    CHECK(close(t.third, third.complex[i]));
    CHECK(close(t.sum(), integral.complex[i]));
    CHECK(rel(reference.complex[i], t.sum()) < ref_rel);
    // the reference itself against the slit integrals of this file
    CHECK(rel(slit(h(0, 0), kA, k.x()) * slit(h(1, 1), kB, k.y()), reference.complex[i]) < 1e-9);
  }
  // content guard: the edge terms matter, the first term alone is off
  CHECK(rel(reference.complex[3], first.complex[3]) > 1e-2);
}

TEST_CASE("edge: input checks", "[field][edge]") {
  const Mat2 h{{2000.0, 0.0}, {0.0, -1500.0}};
  const ApertureIntegrand f = quadratic(h, ones);
  const Vec2 k(100.0, 50.0);
  const std::vector<Vec2> clockwise{kRect[3], kRect[2], kRect[1], kRect[0]};
  const std::vector<Vec2> two{kRect[0], kRect[1]};
  const std::vector<Vec2> repeated{kRect[0], kRect[0], kRect[1], kRect[2]};
  const std::vector<Vec2> nan_vertex{kRect[0], Vec2(kNaN, 0.0), kRect[2]};
  for (const auto* v : {&clockwise, &two, &repeated, &nan_vertex}) {
    CHECK_THROWS_AS(rtt::field::polygon_nodes(*v), std::invalid_argument);
    CHECK_THROWS_AS(rtt::field::polygon_asymptotics(*v, f, h, k), std::invalid_argument);
  }
  CHECK_THROWS_AS(rtt::field::polygon_nodes(kRect, 0), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::circle_nodes(0.0), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::circle_nodes(kInf), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::circle_nodes(1.0, 2), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::circle_asymptotics(-1.0, f, h, k), std::invalid_argument);
  const Mat2 singular{{1.0, 0.0}, {0.0, 0.0}};
  const Mat2 unsymmetric{{1.0, 2.0}, {0.0, 1.0}};
  const Mat2 non_finite{{kNaN, 0.0}, {0.0, 1.0}};
  for (const Mat2& bad : {singular, unsymmetric, non_finite}) {
    CHECK_THROWS_AS(rtt::field::polygon_asymptotics(kRect, f, bad, k), std::invalid_argument);
    CHECK_THROWS_AS(rtt::field::circle_asymptotics(kR, f, bad, k), std::invalid_argument);
  }
  CHECK_THROWS_AS(rtt::field::circle_asymptotics(kR, f, h, Vec2(kInf, 0.0)), std::invalid_argument);
  ApertureIntegrand empty = f;
  empty.gradient = nullptr;
  CHECK_THROWS_AS(rtt::field::polygon_asymptotics(kRect, empty, h, k), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::boundary_integral(rtt::field::circle_nodes(kR, 10), empty, k),
                  std::invalid_argument);
  BoundaryNodes short_weights = rtt::field::circle_nodes(kR, 10);
  short_weights.weights.pop_back();
  CHECK_THROWS_AS(rtt::field::boundary_integral(short_weights, f, k), std::invalid_argument);
  BoundaryNodes short_normals = rtt::field::circle_nodes(kR, 10);
  short_normals.normals.pop_back();
  CHECK_THROWS_AS(rtt::field::boundary_integral(short_normals, f, k), std::invalid_argument);
}
