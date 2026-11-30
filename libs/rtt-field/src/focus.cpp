#include "rtt/field/focus.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cloud.hpp"
#include "rtt/diagnostics/codes.hpp"
#include "rtt/field/fourier.hpp"
#include "rtt/field/mesh.hpp"
#include "rtt/math/bessel.hpp"
#include "rtt/math/quadrature.hpp"

namespace rtt::field {

namespace {

constexpr double kPi = std::numbers::pi;

void check_focus(double f_mm, double k_per_mm, double sin_max, const char* what) {
  if (!std::isfinite(f_mm) || f_mm <= 0.0) {
    throw std::invalid_argument(std::string(what) + ": f_mm must be finite and > 0");
  }
  if (!std::isfinite(k_per_mm) || k_per_mm <= 0.0) {
    throw std::invalid_argument(std::string(what) + ": k_per_mm must be finite and > 0");
  }
  if (!(sin_max > 0.0 && sin_max < 1.0)) {
    throw std::invalid_argument(std::string(what) + ": sin_max must lie in (0, 1)");
  }
}

// Weight of each cell of the n x n k grid (row-major, rows k_y, columns k_x): the covered
// fraction of the k-domain with oversample^2 sub-samples per cell (Fieldtracing
// `sft.region_weights`), or 1 / 0 for the cell centre. The k-domain is the disc |k_perp| <=
// k_max, intersected with the exit-plane support through the ray map rho_s = -f k_perp / k_z.
std::vector<double> k_domain_weights(const std::vector<double>& kx,
                                     double f,
                                     double k,
                                     double k_max,
                                     const DebyeFocusOptions& options) {
  const std::size_t n = kx.size();
  const double k_max_sq = k_max * k_max;
  const auto inside = [&](double px, double py) {
    const double rr = px * px + py * py;
    if (!(rr <= k_max_sq)) return false;
    if (!options.support) return true;
    const double kz = std::sqrt(k * k - std::min(rr, k_max_sq));
    return options.support(-f * px / kz, -f * py / kz);
  };
  std::vector<double> weights(n * n, 0.0);
  if (!options.subpixel) {
    for (std::size_t r = 0; r < n; ++r) {
      for (std::size_t c = 0; c < n; ++c) weights[r * n + c] = inside(kx[c], kx[r]) ? 1.0 : 0.0;
    }
    return weights;
  }
  const std::size_t os = options.oversample;
  const double h = kx[1] - kx[0];
  std::vector<double> offsets(os);
  for (std::size_t i = 0; i < os; ++i) {
    offsets[i] = (static_cast<double>(i) + 0.5) / static_cast<double>(os) - 0.5;
  }
  const double samples = static_cast<double>(os * os);
  // A cell whose centre lies more than one cell diagonal outside the disc has no sub-sample in
  // the k-domain; skip it (the support only removes points of the disc).
  const double reach = k_max + h;
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t c = 0; c < n; ++c) {
      if (kx[c] * kx[c] + kx[r] * kx[r] > reach * reach) continue;
      std::size_t count = 0;
      for (const double dy : offsets) {
        for (const double dx : offsets) {
          if (inside(kx[c] + h * dx, kx[r] + h * dy)) ++count;
        }
      }
      weights[r * n + c] = static_cast<double>(count) / samples;
    }
  }
  return weights;
}

// Linear interpolation of the amplitude on a triangle with barycentric weights.
CVec3 interpolate(const std::vector<CVec3>& amplitude,
                  const std::array<std::size_t, 3>& t,
                  const std::array<double, 3>& w) {
  return w[0] * amplitude[t[0]] + w[1] * amplitude[t[1]] + w[2] * amplitude[t[2]];
}

// Debye integral by FFT for `components` field components; `residual(x, y, out)` writes U at the
// exit-plane point (x, y) into out[0 .. components - 1]. Result: per component the n pad x n pad
// field, row-major, and the output step.
template <class Residual>
std::vector<std::vector<Complex>> debye_components(const Residual& residual,
                                                   std::size_t components,
                                                   double f,
                                                   double k,
                                                   double sin_max,
                                                   const DebyeFocusOptions& options,
                                                   double& step) {
  check_focus(f, k, sin_max, "debye_focus");
  if (options.n < 8) throw std::invalid_argument("debye_focus: n must be >= 8");
  if (options.pad == 0) throw std::invalid_argument("debye_focus: pad must be >= 1");
  if (options.oversample == 0) throw std::invalid_argument("debye_focus: oversample must be >= 1");
  if (!std::isfinite(options.defocus_mm)) {
    throw std::invalid_argument("debye_focus: defocus_mm must be finite");
  }
  const std::size_t n = options.n;
  const double k_max = k * sin_max;
  const double dk = 2.0 * k_max / static_cast<double>(n - 2);
  const std::vector<double> kx = centered_grid(n, dk);
  const std::vector<double> weights = k_domain_weights(kx, f, k, k_max, options);

  // Integrand U(rho_s) w / cos^2 theta exp(i k_z dz) on the k grid, placed in the centre of the
  // zero-padded m x m array (index lo + r of the padded array is k grid index r).
  const std::size_t m = n * options.pad;
  const std::size_t lo = m / 2 - n / 2;
  const double cap = k * (1.0 + sin_max) / 2.0;
  const double cap_sq = cap * cap;
  std::vector<std::vector<Complex>> padded(components, std::vector<Complex>(m * m));
  std::vector<Complex> u(components);
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t c = 0; c < n; ++c) {
      const double w = weights[r * n + c];
      if (w == 0.0) continue;  // outside the k-domain: U is not evaluated there
      const double k_perp_sq = std::min(kx[c] * kx[c] + kx[r] * kx[r], cap_sq);
      const double kz = std::sqrt(k * k - k_perp_sq);
      const double cos_t = kz / k;
      const double cos_sq = cos_t * cos_t;
      residual(-f * kx[c] / kz, -f * kx[r] / kz, u.data());
      const Complex factor = (w / cos_sq) * std::exp(Complex(0.0, kz * options.defocus_mm));
      const std::size_t at = (lo + r) * m + lo + c;
      for (std::size_t q = 0; q < components; ++q) padded[q][at] = u[q] * factor;
    }
  }
  // E = -(i f / (2 pi k)) \int ... d^2 k_perp; the 2D ift is \int F exp(i k . x) d^2 k.
  const double denom = 2.0 * kPi * k;
  // -0.0 as in Fieldtracing's -1j * f / (2 pi k): the same signed zeros as the reference values.
  const Complex scale(-0.0 / denom, -f / denom);
  for (auto& comp : padded) {
    comp = ift(comp, m, m, dk);
    for (Complex& v : comp) v = scale * v;
  }
  step = 2.0 * kPi / (static_cast<double>(m) * dk);
  return padded;
}

}  // namespace

VectorFocalField debye_focus(const VectorResidual& residual,
                             double f_mm,
                             double k_per_mm,
                             double sin_max,
                             const DebyeFocusOptions& options) {
  VectorFocalField out;
  const auto comps = debye_components(
      [&residual](double x, double y, Complex* u) {
        const CVec3 v = residual(x, y);
        u[0] = v(0);
        u[1] = v(1);
        u[2] = v(2);
      },
      3, f_mm, k_per_mm, sin_max, options, out.step);
  out.n = options.n * options.pad;
  out.values.resize(out.n * out.n);
  for (std::size_t i = 0; i < out.values.size(); ++i) {
    out.values[i] = CVec3(comps[0][i], comps[1][i], comps[2][i]);
  }
  out.phase_offset = k_per_mm * f_mm;
  return out;
}

FocalField debye_focus_scalar(const ScalarResidual& residual,
                              double f_mm,
                              double k_per_mm,
                              double sin_max,
                              const DebyeFocusOptions& options) {
  FocalField out;
  auto comps =
      debye_components([&residual](double x, double y, Complex* u) { u[0] = residual(x, y); }, 1,
                       f_mm, k_per_mm, sin_max, options, out.step);
  out.n = options.n * options.pad;
  out.values = std::move(comps[0]);
  out.phase_offset = k_per_mm * f_mm;
  return out;
}

std::vector<CVec3> richards_wolf(std::span<const Vec2> points,
                                 double f_mm,
                                 double k_per_mm,
                                 double sin_max,
                                 double defocus_mm,
                                 std::size_t nodes) {
  check_focus(f_mm, k_per_mm, sin_max, "richards_wolf");
  if (!std::isfinite(defocus_mm)) {
    throw std::invalid_argument("richards_wolf: defocus_mm must be finite");
  }
  double rho_max = 0.0;
  for (const Vec2& p : points) {
    if (!p.allFinite()) throw std::invalid_argument("richards_wolf: points must be finite");
    rho_max = std::max(rho_max, std::hypot(p.x(), p.y()));
  }
  const double t_max = std::asin(sin_max);
  if (nodes == 0) {
    const double phase =
        k_per_mm * (rho_max * sin_max + std::abs(defocus_mm) * (1.0 - std::cos(t_max)));
    // Compare before the conversion: 8 phase may exceed the range of std::size_t or be inf.
    if (!(8.0 * phase <= static_cast<double>(kRichardsWolfMaxNodes))) {
      throw std::invalid_argument("richards_wolf: the phase needs more than " +
                                  std::to_string(kRichardsWolfMaxNodes) + " nodes");
    }
    nodes = std::max<std::size_t>(200, static_cast<std::size_t>(8.0 * phase));
  }
  if (nodes > kRichardsWolfMaxNodes) {
    throw std::invalid_argument("richards_wolf: nodes must be <= " +
                                std::to_string(kRichardsWolfMaxNodes));
  }
  // Equal panels of at most kGaussLegendreMaxNodes nodes each.
  const auto max_nodes = static_cast<std::size_t>(math::kGaussLegendreMaxNodes);
  const std::size_t panels = (nodes + max_nodes - 1) / max_nodes;
  const std::size_t per_panel = (nodes + panels - 1) / panels;
  const math::GaussLegendre gl = math::gauss_legendre(static_cast<int>(per_panel));

  // Nodes t, and per node the weight sqrt(cos t) exp(i k dz cos t) dt and sin t, cos t.
  std::vector<double> sin_t;
  std::vector<double> cos_t;
  std::vector<Complex> common;
  const double half = 0.5 * t_max / static_cast<double>(panels);
  for (std::size_t p = 0; p < panels; ++p) {
    const double a = t_max * static_cast<double>(p) / static_cast<double>(panels);
    for (std::size_t j = 0; j < per_panel; ++j) {
      const double t = a + half * (gl.x[j] + 1.0);
      const double c = std::cos(t);
      sin_t.push_back(std::sin(t));
      cos_t.push_back(c);
      common.push_back(half * gl.w[j] * std::sqrt(c) *
                       std::exp(Complex(0.0, k_per_mm * defocus_mm * c)));
    }
  }

  std::vector<CVec3> out;
  out.reserve(points.size());
  for (const Vec2& p : points) {
    const double rho = std::hypot(p.x(), p.y());
    const double phi = std::atan2(p.y(), p.x());
    Complex i0;
    Complex i1;
    Complex i2;
    for (std::size_t j = 0; j < sin_t.size(); ++j) {
      const double s = sin_t[j];
      const double c = cos_t[j];
      const double x = k_per_mm * rho * s;
      i0 += math::bessel_j0(x) * (common[j] * (s * (1.0 + c)));
      i1 += math::bessel_j1(x) * (common[j] * (s * s));
      i2 += math::bessel_j2(x) * (common[j] * (s * (1.0 - c)));
    }
    const Complex a(0.0, -0.5 * k_per_mm * f_mm);
    out.emplace_back(a * (i0 + i2 * std::cos(2.0 * phi)), a * i2 * std::sin(2.0 * phi),
                     -k_per_mm * f_mm * i1 * std::cos(phi));
  }
  return out;
}

double airy_integral(double rho_mm, double k_max_per_mm) {
  if (!std::isfinite(rho_mm)) throw std::invalid_argument("airy_integral: rho_mm must be finite");
  if (!std::isfinite(k_max_per_mm) || k_max_per_mm < 0.0) {
    throw std::invalid_argument("airy_integral: k_max_per_mm must be finite and >= 0");
  }
  const double x = k_max_per_mm * std::abs(rho_mm);
  if (x < 1e-12) return kPi * k_max_per_mm * k_max_per_mm;
  return 2.0 * kPi * k_max_per_mm * k_max_per_mm * math::bessel_j1(x) / x;
}

double airy_alias_error(double period_mm, double window_mm, double k_per_mm, double sin_max) {
  if (!std::isfinite(period_mm) || period_mm <= 0.0) {
    throw std::invalid_argument("airy_alias_error: period_mm must be finite and > 0");
  }
  if (!std::isfinite(window_mm) || window_mm < 0.0) {
    throw std::invalid_argument("airy_alias_error: window_mm must be finite and >= 0");
  }
  if (!std::isfinite(k_per_mm) || k_per_mm <= 0.0) {
    throw std::invalid_argument("airy_alias_error: k_per_mm must be finite and > 0");
  }
  if (!(sin_max > 0.0 && sin_max < 1.0)) {
    throw std::invalid_argument("airy_alias_error: sin_max must lie in (0, 1)");
  }
  const double r = period_mm - 0.5 * window_mm;
  if (r <= 0.0) return std::numeric_limits<double>::infinity();
  // |J_1(x)| <= sqrt(2 / (pi x)) to leading order (DLMF 10.17.3), so |2 J_1(x) / x| <=
  // sqrt(8 / pi) x^(-3/2).
  return std::sqrt(8.0 / kPi) * std::pow(k_per_mm * sin_max * r, -1.5);
}

DebyeField debye(const GridlessField& field,
                 double distance_mm,
                 double sin_max,
                 const DebyeOptions& options) {
  validate(field);
  if (field.domain != Domain::Space) {
    throw std::invalid_argument("debye: the field must be in the space domain");
  }
  if (!std::isfinite(distance_mm) || distance_mm <= 0.0) {
    throw std::invalid_argument("debye: distance_mm must be finite and > 0");
  }
  check_focus(distance_mm, 1.0, sin_max, "debye");
  // samples that carry a field: status Ok or Caustic and every column finite
  std::vector<Vec2> pts;
  std::vector<double> phase;
  std::vector<Vec2> gradient;
  std::vector<Mat2> hessian;
  std::vector<CVec3> amplitude;
  for (std::size_t i = 0; i < field.size(); ++i) {
    const SampleStatus st = field.status[i];
    if (st != SampleStatus::Ok && st != SampleStatus::Caustic) continue;
    if (!field.points[i].allFinite() || !std::isfinite(field.phase[i]) ||
        !field.gradient[i].allFinite() || !field.hessian[i].allFinite()) {
      continue;
    }
    const CVec3& u = field.amplitude[i];
    if (!(u.real().allFinite() && u.imag().allFinite())) continue;
    pts.push_back(field.points[i]);
    phase.push_back(field.phase[i]);
    gradient.push_back(field.gradient[i]);
    hessian.push_back(field.hessian[i]);
    amplitude.push_back(u);
  }
  if (pts.size() < 3) throw std::invalid_argument("debye: fewer than 3 usable samples");
  // the full Delaunay triangulation, as scipy's Delaunay (throws for collinear samples)
  MeshOptions mesh;
  mesh.min_quality = 0.0;
  const detail::CloudIndex index(pts, triangulate(pts, mesh));
  const detail::PupilSupport support(index);

  const double k = 2.0 * kPi * field.refractive_index / (field.wavelength_um * 1e-3);
  const double f = distance_mm;
  // U exp(i (psi - psi_s)) at an exit-plane point: U linear on the triangles (outside them the
  // nearest sample), psi from the Taylor expansion about the nearest sample (ADR 0059, point 4)
  const VectorResidual residual = [&](double x, double y) -> CVec3 {
    const Vec2 q(x, y);
    const std::size_t near = index.nearest(q);
    const std::optional<detail::Location> loc = index.locate(q);
    const CVec3 u = loc ? interpolate(amplitude, index.triangles()[loc->triangle], loc->weights)
                        : amplitude[near];
    const Vec2 d = q - pts[near];
    const double psi = phase[near] + gradient[near].dot(d) + 0.5 * d.dot(hessian[near] * d);
    const double sphere = -k * (std::sqrt(f * f + q.squaredNorm()) - f);
    return u * std::exp(Complex(0.0, psi - sphere));
  };
  DebyeFocusOptions focus;
  focus.n = options.n;
  focus.pad = options.pad;
  focus.support = [&support](double x, double y) { return support.inside(x, y); };
  const VectorFocalField focal = debye_focus(residual, f, k, sin_max, focus);

  DebyeField out;
  out.field.step = focal.step;
  out.field.n = focal.n;
  out.field.values = focal.values;
  const Complex carrier = std::exp(Complex(0.0, focal.phase_offset));
  for (CVec3& v : out.field.values) v *= carrier;
  out.field.wavelength_um = field.wavelength_um;
  out.field.refractive_index = field.refractive_index;
  out.field.domain = Domain::Space;
  // N_F = a^2 / (lambda f), a = f tan theta_max, lambda = 2 pi / k in the medium
  const double tan_sq = sin_max * sin_max / (1.0 - sin_max * sin_max);
  out.fresnel_number = f * f * tan_sq * k / (2.0 * kPi * f);
  // relative error of the Debye integral about 1.5 / N_F (Fieldtracing, table tab:errors;
  // measured in test_debye_cloud.cpp against Rayleigh-Sommerfeld)
  if (1.5 / out.fresnel_number > 0.1) {
    constexpr diagnostics::DiagnosticCode kCode = "field.debye_small_fresnel";
    out.warnings.push_back(
        {kCode.severity(), "",
         "Debye integral at the Fresnel number N_F = " + std::to_string(out.fresnel_number) +
             ": relative error about 1.5 / N_F = " + std::to_string(1.5 / out.fresnel_number) +
             " (above 0.1)",
         std::string(kCode.str())});
  }
  return out;
}

}  // namespace rtt::field
