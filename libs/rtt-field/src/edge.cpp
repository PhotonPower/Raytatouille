#include "rtt/field/edge.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "erfc_diagonal.hpp"
#include "rtt/math/quadrature.hpp"

// Port of Fieldtracing `edge.py` (Stand 26be0ed); paper section 6 (eqs. edge_integral,
// keller_gtd, fresnel_edge, bdw, fresnel_edge_2d), docs/quellen.md, row "Kantenbeugung".

namespace rtt::field {

namespace {

constexpr double kPi = std::numbers::pi;
constexpr Complex kI{0.0, 1.0};
// Below |z| the remainder of the uniform solution is taken as the mean of two points at
// |z| = 2 kZMin (Fieldtracing `_Z_MIN`): avoids the cancellation 1/z - 1/z.
constexpr double kZMin = 1e-3;
constexpr int kCircleArcs = 4096;  // equal arcs searched for sign changes (Fieldtracing: 4097 pts)

/// numpy.sign: -1, 0 or +1.
double sgn(double x) noexcept {
  return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0);
}

double dot(const Vec2& a, const Vec2& b) noexcept {
  return a.x() * b.x() + a.y() * b.y();
}

double cross(const Vec2& a, const Vec2& b) noexcept {
  return a.x() * b.y() - a.y() * b.x();
}

/// H v, written out (GCC 13 -Wnull-dereference in Eigen products, #366).
Vec2 apply(const Mat2& h, const Vec2& v) noexcept {
  return {h(0, 0) * v.x() + h(0, 1) * v.y(), h(1, 0) * v.x() + h(1, 1) * v.y()};
}

double quadratic(const Mat2& h, const Vec2& a, const Vec2& b) noexcept {
  return dot(a, apply(h, b));
}

double det2(const Mat2& h) noexcept {
  return h(0, 0) * h(1, 1) - h(0, 1) * h(1, 0);
}

/// H^-1 v for a regular 2x2 H (Cramer's rule).
Vec2 solve(const Mat2& h, const Vec2& v) noexcept {
  const double det = det2(h);
  return {(h(1, 1) * v.x() - h(0, 1) * v.y()) / det, (h(0, 0) * v.y() - h(1, 0) * v.x()) / det};
}

/// e^{i x}.
Complex expi(double x) noexcept {
  return std::polar(1.0, x);
}

/// (1/2) erfc(z) for z = exp(-i pi/4 sgn) u.
Complex half_erfc(double u, double sign) noexcept {
  return 0.5 * detail::erfc_diagonal(u, sign);
}

/// The argument z = exp(-i pi/4 sgn) u of a uniform factor, kept with its real coordinate u.
struct Fresnel {
  double u = 0.0;
  double sign = 1.0;
  [[nodiscard]] Complex z() const noexcept { return u / std::numbers::sqrt2 * Complex(1.0, -sign); }
};

/// Leading term exp(-z^2) / (2 sqrt(pi) z) of (1/2) erfc(z) - step, step = 1 for Re z < 0
/// (paper section 6.1, DLMF Eq. (7.12.1); valid for |arg z| < 3 pi/4 resp. |arg(-z)| < 3 pi/4).
/// On the diagonal exp(-z^2) = exp(i sign u^2).
Complex fresnel_tail(const Fresnel& f) noexcept {
  return expi(f.sign * f.u * f.u) / (2.0 * std::sqrt(kPi) * f.z());
}

void check_integrand(const ApertureIntegrand& f, const char* where) {
  if (!f.amplitude || !f.phase || !f.gradient) {
    throw std::invalid_argument(std::string(where) + ": amplitude, phase and gradient are needed");
  }
}

void check_polygon(std::span<const Vec2> v, const char* where) {
  if (v.size() < 3) throw std::invalid_argument(std::string(where) + ": at least 3 vertices");
  double area2 = 0.0;
  for (std::size_t i = 0; i < v.size(); ++i) {
    const Vec2& a = v[i];
    const Vec2& b = v[(i + 1) % v.size()];
    if (!a.allFinite()) throw std::invalid_argument(std::string(where) + ": non-finite vertex");
    if (a == b) throw std::invalid_argument(std::string(where) + ": degenerate edge");
    area2 += cross(a, b);
  }
  if (!(area2 > 0.0)) {
    throw std::invalid_argument(std::string(where) + ": the polygon must be counter-clockwise");
  }
}

void check_quadratic(const Mat2& h, const Vec2& k, const char* where) {
  if (!h.allFinite() || !k.allFinite()) {
    throw std::invalid_argument(std::string(where) + ": non-finite Hessian or k");
  }
  if (h(0, 1) != h(1, 0)) {
    throw std::invalid_argument(std::string(where) + ": the Hessian must be symmetric");
  }
  if (det2(h) == 0.0) {
    throw std::invalid_argument(std::string(where) + ": the Hessian must be regular");
  }
}

/// The quadratic aperture problem: U, psi, grad psi, the constant H and k.
struct Problem {
  const ApertureIntegrand& f;
  const Mat2& h;
  Vec2 k;

  /// Phi = psi - k.rho
  [[nodiscard]] double big_phi(const Vec2& p) const { return f.phase(p) - dot(p, k); }

  /// grad Phi
  [[nodiscard]] Vec2 grad_phi(const Vec2& p) const { return f.gradient(p) - k; }

  /// Stationary point H^-1 (k - grad psi(0)) (exact for a quadratic psi).
  [[nodiscard]] Vec2 stationary() const { return solve(h, k - f.gradient(Vec2::Zero())); }

  /// PFT term 2 pi U e^{i Phi} e^{i pi sigma/4} / sqrt|det H| at `p` (Fieldtracing
  /// `_stationary_area_term`; paper section 4). sigma = sum of the signs of the eigenvalues: 0
  /// for det H < 0, else 2 sgn tr H.
  [[nodiscard]] Complex area_term(const Vec2& p) const {
    const double det = det2(h);
    const double sigma = det < 0.0 ? 0.0 : 2.0 * sgn(h.trace());
    return 2.0 * kPi * f.amplitude(p) / std::sqrt(std::abs(det)) *
           expi(big_phi(p) + 0.25 * kPi * sigma);
  }

  /// A = U (nu.grad Phi) / (i |grad Phi|^2), the amplitude of eq. bdw.
  [[nodiscard]] Complex a_factor(const Vec2& p, const Vec2& normal) const {
    const Vec2 g = grad_phi(p);
    return f.amplitude(p) * dot(g, normal) / (kI * dot(g, g));
  }
};

/// Phi_ll as a function of d = rho_b - rho_s.
using PhiLl = std::function<double(const Vec2&)>;

/// PFT term at rho_s and the Fresnel argument z of `uniform_terms` (Fieldtracing `_pft_and_z`):
/// h = det H / Phi_ll(d), |Delta| from (1/2) h Delta^2 = (1/2) d^T H d, the sign of Delta from
/// nu.H d ~ -h Delta (Delta > 0 in the shadow), z = exp(-i pi/4 sgn h) sqrt(|h| / 2) Delta.
std::pair<Complex, Fresnel> pft_and_z(const Problem& pr,
                                      const Vec2& rho_b,
                                      const Vec2& rho_s,
                                      const Vec2& normal,
                                      const PhiLl& phi_ll) {
  const Complex pft = pr.area_term(rho_s);
  const Vec2 d = rho_b - rho_s;
  const Vec2 hd = apply(pr.h, d);
  const double h = det2(pr.h) / phi_ll(d);
  const double delta = sgn(-dot(normal, hd) / h) * std::sqrt(std::abs(dot(d, hd) / h));
  return {pft, Fresnel{std::sqrt(std::abs(h) / 2.0) * delta, sgn(h)}};
}

/// S - PFT(rho_s) exp(-z^2) / (2 sqrt(pi) z) for |z| > 0 (Fieldtracing `_remainder`): S is the
/// non-uniform second-kind term at rho_b with Phi_b = Phi_s + (1/2) d^T H d.
Complex remainder(const Problem& pr,
                  const Vec2& rho_b,
                  const Vec2& rho_s,
                  const Vec2& normal,
                  const PhiLl& phi_ll) {
  const auto [pft, z] = pft_and_z(pr, rho_b, rho_s, normal, phi_ll);
  const Vec2 d = rho_b - rho_s;
  const Vec2 hd = apply(pr.h, d);
  const double ll = phi_ll(d);
  const double phi_b = pr.big_phi(rho_s) + 0.5 * dot(d, hd);
  const Complex second = pr.f.amplitude(rho_b) / (kI * dot(normal, hd)) *
                         std::sqrt(2.0 * kPi / std::abs(ll)) * expi(phi_b + 0.25 * kPi * sgn(ll));
  return second - pft * fresnel_tail(z);
}

/// Uniform replacement for one critical point of the second kind near a shadow boundary
/// (Fieldtracing `_uniform_terms`; paper eq. fresnel_edge_2d): (smoothing, remainder) with
/// smoothing = PFT(rho_s) ((1/2) erfc(z) - step), step = 1 on the lit side (Re z < 0; for
/// |z| < kZMin the caller's indicator `inside`), and the bounded remainder; for |z| < kZMin the
/// remainder is the mean of its values at rho_s +- eps H^-1 nu (rho_b stays critical).
std::pair<Complex, Complex> uniform_terms(const Problem& pr,
                                          const Vec2& rho_b,
                                          const Vec2& rho_s,
                                          const Vec2& normal,
                                          const PhiLl& phi_ll,
                                          bool inside) {
  const auto [pft, z] = pft_and_z(pr, rho_b, rho_s, normal, phi_ll);
  const double abs_z = std::abs(z.u);
  // on the shadow boundary the side comes from the caller's indicator, so that indicator and
  // step cancel exactly whatever the rounding of Delta
  const bool lit = abs_z < kZMin ? inside : z.z().real() < 0.0;
  const Complex smoothing = pft * (half_erfc(z.u, z.sign) - (lit ? 1.0 : 0.0));
  if (abs_z >= kZMin) return {smoothing, remainder(pr, rho_b, rho_s, normal, phi_ll)};
  Vec2 shift = solve(pr.h, normal);
  const Fresnel z_unit = pft_and_z(pr, rho_b, rho_s + shift, normal, phi_ll).second;
  shift *= 2.0 * kZMin / std::max(std::abs(z_unit.z() - z.z()), 1e-300);
  const Complex rem = 0.5 * (remainder(pr, rho_b, rho_s + shift, normal, phi_ll) +
                             remainder(pr, rho_b, rho_s - shift, normal, phi_ll));
  return {smoothing, rem};
}

/// Terms of one polygon edge a -> a + length t for `uniform_edge` (Fieldtracing `_edge_terms`).
struct EdgeParts {
  Complex v;          // (1/2) (erfc z_L - erfc z_0)
  Complex smoothing;  // of the second-kind point (continued beyond the edge if necessary)
  Complex correction;
  std::array<Complex, 2> brackets;  // corner brackets at l = 0 and l = length
  std::array<Fresnel, 2> z;         // z_0, z_L
};

EdgeParts edge_terms(const Problem& pr,
                     const Vec2& a,
                     const Vec2& t,
                     const Vec2& normal,
                     double length,
                     double slope,
                     bool inside) {
  const Vec2 rho_s = pr.stationary();
  const double phi_l0 = dot(t, pr.grad_phi(a));
  const double l_s = -phi_l0 / slope;
  const PhiLl constant = [slope](const Vec2&) { return slope; };
  const auto [smoothing, correction] =
      uniform_terms(pr, a + l_s * t, rho_s, normal, constant, inside);
  const Complex amplitude_x = smoothing + correction;
  const double scale = std::sqrt(std::abs(slope) / 2.0);
  const std::array<Fresnel, 2> z{Fresnel{scale * l_s, sgn(slope)},
                                 Fresnel{scale * (l_s - length), sgn(slope)}};
  const std::array<Vec2, 2> ends{a, a + length * t};
  const std::array<double, 2> phi_l{phi_l0, phi_l0 + slope * length};
  std::array<Complex, 2> brackets{};
  for (std::size_t e = 0; e < 2; ++e) {
    if (z[e].u != 0.0) {
      const Complex corner =
          pr.a_factor(ends[e], normal) * expi(pr.big_phi(ends[e])) / (kI * phi_l[e]);
      brackets[e] = corner - amplitude_x * fresnel_tail(z[e]);
    }
  }
  const Complex v = half_erfc(z[1].u, z[1].sign) - half_erfc(z[0].u, z[0].sign);
  return {v, smoothing, correction, brackets, z};
}

/// Uniform contributions of one polygon edge (quadratic phase, t^T H t != 0; Fieldtracing
/// `_uniform_edge`): along the edge Phi(l) is quadratic, so eq. fresnel_edge applies to each end
/// point, V = (1/2) erfc(z_L) - (1/2) erfc(z_0); per corner the bracket +-(A e^{i Phi}/(i Phi_l) -
/// X exp(-z_e^2) / (2 sqrt(pi) z_e)) with X the amplitude of the second-kind point. A bracket with
/// |z_e| < kZMin is the mean of its values with l_s shifted to z_e = +-2 kZMin (k shifted by
/// +-H t dl). Returns (first, second, third) contributions.
std::array<Complex, 3> uniform_edge(
    const Problem& pr, const Vec2& a, const Vec2& t, double length, bool inside) {
  const double slope = quadratic(pr.h, t, t);
  const Vec2 normal(t.y(), -t.x());
  EdgeParts parts = edge_terms(pr, a, t, normal, length, slope, inside);
  const double shift = 2.0 * kZMin / std::sqrt(std::abs(slope) / 2.0);  // dl with |dz| = 2 kZMin
  for (std::size_t e = 0; e < 2; ++e) {
    if (std::abs(parts.z[e].u) < kZMin) {
      Complex mean = 0.0;
      for (const double sign : {-1.0, 1.0}) {
        const Problem shifted{pr.f, pr.h, pr.k + sign * shift * apply(pr.h, t)};
        mean += edge_terms(shifted, a, t, normal, length, slope, inside).brackets.at(e);
      }
      parts.brackets.at(e) = 0.5 * mean;
    }
  }
  return {parts.v * parts.smoothing, parts.v * parts.correction,
          parts.brackets[1] - parts.brackets[0]};
}

/// Point-in-polygon test by ray casting (Fieldtracing `_inside`).
bool inside_polygon(std::span<const Vec2> v, const Vec2& p) {
  bool inside = false;
  for (std::size_t i = 0; i < v.size(); ++i) {
    const Vec2& a = v[i];
    const Vec2& b = v[(i + 1) % v.size()];
    if ((a.y() > p.y()) != (b.y() > p.y())) {
      const double x_cross = a.x() + (p.y() - a.y()) * (b.x() - a.x()) / (b.y() - a.y());
      if (p.x() < x_cross) inside = !inside;
    }
  }
  return inside;
}

}  // namespace

Complex uniform_edge_factor(double x_s, double x_e, double curvature) {
  if (!std::isfinite(x_s) || !std::isfinite(x_e) || !std::isfinite(curvature) || curvature == 0.0) {
    throw std::invalid_argument("uniform_edge_factor: finite arguments and curvature != 0");
  }
  return half_erfc(std::sqrt(std::abs(curvature) / 2.0) * (x_s - x_e), sgn(curvature));
}

Complex edge_wave_1d(
    Complex amplitude_e, double phase_e, double gradient_e, double x_e, double k) noexcept {
  return amplitude_e / (2.0 * kPi * kI * (gradient_e - k)) * expi(phase_e - k * x_e);
}

BoundaryNodes polygon_nodes(std::span<const Vec2> vertices, int per_edge) {
  check_polygon(vertices, "polygon_nodes");
  if (per_edge < 1) throw std::invalid_argument("polygon_nodes: per_edge must be >= 1");
  // equal panels of at most kGaussLegendreMaxNodes nodes (as focus.cpp)
  // in 64 bits: per_edge + kGaussLegendreMaxNodes - 1 must not overflow an int
  const std::int64_t n = per_edge;
  const std::int64_t max_nodes = math::kGaussLegendreMaxNodes;
  const auto panels = static_cast<int>((n + max_nodes - 1) / max_nodes);
  const auto per_panel = static_cast<int>((n + panels - 1) / panels);
  const math::GaussLegendre gl = math::gauss_legendre(per_panel);
  BoundaryNodes out;
  const std::size_t total =
      vertices.size() * static_cast<std::size_t>(panels) * static_cast<std::size_t>(per_panel);
  out.points.reserve(total);
  out.normals.reserve(total);
  out.weights.reserve(total);
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    const Vec2& a = vertices[i];
    const Vec2 edge = vertices[(i + 1) % vertices.size()] - a;
    const double length = std::hypot(edge.x(), edge.y());
    const Vec2 normal(edge.y() / length, -edge.x() / length);
    for (int p = 0; p < panels; ++p) {
      const double lo = static_cast<double>(p) / static_cast<double>(panels);
      const double half = 0.5 / static_cast<double>(panels);
      for (std::size_t j = 0; j < gl.x.size(); ++j) {
        out.points.push_back(a + (lo + half * (gl.x[j] + 1.0)) * edge);
        out.normals.push_back(normal);
        out.weights.push_back(half * length * gl.w[j]);
      }
    }
  }
  return out;
}

BoundaryNodes circle_nodes(double radius, int count) {
  if (!std::isfinite(radius) || !(radius > 0.0)) {
    throw std::invalid_argument("circle_nodes: radius must be finite and > 0");
  }
  if (count < 3) throw std::invalid_argument("circle_nodes: count must be >= 3");
  BoundaryNodes out;
  const auto n = static_cast<std::size_t>(count);
  out.points.reserve(n);
  out.normals.reserve(n);
  const double weight = 2.0 * kPi * radius / static_cast<double>(count);
  for (std::size_t i = 0; i < n; ++i) {
    const double theta = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(count);
    const Vec2 nu(std::cos(theta), std::sin(theta));
    out.points.emplace_back(radius * nu);
    out.normals.push_back(nu);
  }
  out.weights.assign(n, weight);
  return out;
}

Complex boundary_integral(const BoundaryNodes& nodes,
                          const ApertureIntegrand& integrand,
                          const Vec2& k) {
  check_integrand(integrand, "boundary_integral");
  if (nodes.normals.size() != nodes.points.size() || nodes.weights.size() != nodes.points.size()) {
    throw std::invalid_argument("boundary_integral: points, normals and weights differ in length");
  }
  Complex sum = 0.0;
  for (std::size_t i = 0; i < nodes.points.size(); ++i) {
    const Vec2& p = nodes.points[i];
    const Vec2 g = integrand.gradient(p) - k;
    sum += nodes.weights[i] * integrand.amplitude(p) * dot(nodes.normals[i], g) / (kI * dot(g, g)) *
           expi(integrand.phase(p) - dot(p, k));
  }
  return sum;
}

EdgeTerms polygon_asymptotics(std::span<const Vec2> vertices,
                              const ApertureIntegrand& integrand,
                              const Mat2& hessian,
                              const Vec2& k,
                              bool uniform) {
  check_polygon(vertices, "polygon_asymptotics");
  check_integrand(integrand, "polygon_asymptotics");
  check_quadratic(hessian, k, "polygon_asymptotics");
  const Problem pr{integrand, hessian, k};
  const Vec2 rho_s = pr.stationary();
  const bool inside = inside_polygon(vertices, rho_s);
  EdgeTerms out;
  if (inside) out.first = pr.area_term(rho_s);
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    const Vec2& a = vertices[i];
    const Vec2& b = vertices[(i + 1) % vertices.size()];
    const Vec2 edge = b - a;
    const double length = std::hypot(edge.x(), edge.y());
    const Vec2 t = edge / length;
    const Vec2 normal(t.y(), -t.x());
    // Phi_l(l) = t.(grad psi(a + l t) - k) is affine in l with slope t^T H t
    const double slope = quadratic(hessian, t, t);
    if (uniform && slope != 0.0) {
      const auto [s1, s2, s3] = uniform_edge(pr, a, t, length, inside);
      out.first += s1;
      out.second += s2;
      out.third += s3;
      continue;
    }
    const double phi_l0 = dot(t, pr.grad_phi(a));
    const std::array<Vec2, 2> ends{a, b};
    const std::array<double, 2> phi_l{phi_l0, phi_l0 + slope * length};
    std::array<Complex, 2> terms{};
    for (std::size_t e = 0; e < 2; ++e) {
      terms.at(e) =
          pr.a_factor(ends.at(e), normal) * expi(pr.big_phi(ends.at(e))) / (kI * phi_l.at(e));
    }
    out.third += terms[1] - terms[0];
    if (slope != 0.0) {
      const double l_s = -phi_l0 / slope;
      if (0.0 < l_s && l_s < length) {
        const Vec2 p = a + l_s * t;
        out.second += pr.a_factor(p, normal) * std::sqrt(2.0 * kPi / std::abs(slope)) *
                      expi(pr.big_phi(p) + 0.25 * kPi * sgn(slope));
      }
    }
  }
  return out;
}

EdgeTerms circle_asymptotics(double radius,
                             const ApertureIntegrand& integrand,
                             const Mat2& hessian,
                             const Vec2& k,
                             bool uniform) {
  if (!std::isfinite(radius) || !(radius > 0.0)) {
    throw std::invalid_argument("circle_asymptotics: radius must be finite and > 0");
  }
  check_integrand(integrand, "circle_asymptotics");
  check_quadratic(hessian, k, "circle_asymptotics");
  const Problem pr{integrand, hessian, k};
  const Vec2 rho_s = pr.stationary();
  const bool inside = dot(rho_s, rho_s) < radius * radius;
  EdgeTerms out;
  if (inside) out.first = pr.area_term(rho_s);

  const auto tangential = [&](double theta) {
    const Vec2 p(radius * std::cos(theta), radius * std::sin(theta));
    return dot(Vec2(-std::sin(theta), std::cos(theta)), pr.grad_phi(p));
  };
  const auto angle = [](int j) {
    return 2.0 * kPi * static_cast<double>(j) / static_cast<double>(kCircleArcs);
  };
  // The arcs close the circle: the last one ends at node 0 and uses its value, so that no root
  // near theta = 0 falls into the gap between the rounded 2 pi and 0 (#472).
  const double v_first = tangential(angle(0));
  double v_lo = v_first;
  for (int j = 0; j < kCircleArcs; ++j) {
    const double v_hi = j + 1 == kCircleArcs ? v_first : tangential(angle(j + 1));
    double lo = angle(j);
    double hi = angle(j + 1);
    if (v_lo == 0.0) {
      // a critical point exactly on the grid node j (decision on #472; Fieldtracing loses it);
      // the node 2 pi is the node 0 and is not counted again
      hi = lo;
    } else if (sgn(v_lo) * sgn(v_hi) < 0.0) {
      // bisection to machine precision (decision on #472)
      const double s_lo = sgn(v_lo);
      for (int it = 0; it < 200; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (mid <= lo || mid >= hi) break;
        const double v_mid = tangential(mid);
        if (v_mid == 0.0) {
          lo = hi = mid;
          break;
        }
        (sgn(v_mid) == s_lo ? lo : hi) = mid;
      }
    } else {
      v_lo = v_hi;
      continue;
    }
    v_lo = v_hi;
    const double theta = 0.5 * (lo + hi);
    const Vec2 nu(std::cos(theta), std::sin(theta));
    const Vec2 t(-std::sin(theta), std::cos(theta));
    const Vec2 p = radius * nu;
    const Vec2 gp = pr.grad_phi(p);
    const double tht = quadratic(hessian, t, t);
    if (uniform) {
      // Phi_ll = t^T H t - nu.grad Phi / R with grad Phi = H d, d = rho_b - rho_s
      const PhiLl phi_ll = [&hessian, nu, tht, radius](const Vec2& d) {
        return tht - quadratic(hessian, nu, d) / radius;
      };
      const auto [smoothing, correction] = uniform_terms(pr, p, rho_s, nu, phi_ll, inside);
      out.first += smoothing;
      out.second += correction;
      continue;
    }
    const double phi_ll = tht - dot(nu, gp) / radius;
    const Complex a = integrand.amplitude(p) * dot(nu, gp) / (kI * dot(gp, gp));
    out.second += a * std::sqrt(2.0 * kPi / std::abs(phi_ll)) *
                  expi(pr.big_phi(p) + 0.25 * kPi * sgn(phi_ll));
  }
  return out;
}

}  // namespace rtt::field
