// Planner of field tracing (#471 part B; selection.hpp; Fieldtracing `chain.plan_interface`,
// `chain.plan_propagation`, paper section 7).

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numbers>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cloud.hpp"
#include "rtt/diagnostics/codes.hpp"
#include "rtt/field/focus.hpp"
#include "rtt/field/mesh.hpp"
#include "rtt/field/selection.hpp"

namespace rtt::field {

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kInf = std::numeric_limits<double>::infinity();

std::string number(double value) {
  std::ostringstream s;
  s << std::setprecision(3) << value;
  return s.str();
}

model::Diagnostic warning(diagnostics::DiagnosticCode code, std::string message) {
  return {code.severity(), "", std::move(message), std::string(code.str())};
}

double wavenumber(const GridlessField& g) {
  return 2.0 * kPi * g.refractive_index / (g.wavelength_um * 1e-3);
}

bool usable(const GridlessField& g, std::size_t i) {
  const SampleStatus s = g.status[i];
  return (s == SampleStatus::Ok || s == SampleStatus::Caustic) && g.points[i].allFinite() &&
         std::isfinite(g.phase[i]) && g.gradient[i].allFinite() && g.hessian[i].allFinite() &&
         g.amplitude[i].allFinite();
}

/// Eigenvalues of the symmetric part of a 2x2 matrix, ascending.
std::array<double, 2> eigenvalues(const Mat2& m) {
  const double b = 0.5 * (m(0, 1) + m(1, 0));
  const double mean = 0.5 * (m(0, 0) + m(1, 1));
  const double radius = std::hypot(0.5 * (m(0, 0) - m(1, 1)), b);
  return {mean - radius, mean + radius};
}

std::array<double, 2> abs_eigenvalues(const Mat2& m) {
  const std::array<double, 2> e = eigenvalues(m);
  return {std::min(std::abs(e[0]), std::abs(e[1])), std::max(std::abs(e[0]), std::abs(e[1]))};
}

/// The smallest even integer >= n (Fieldtracing `_even`).
double even(double n) {
  const double m = std::ceil(n);
  return std::fmod(m, 2.0) == 0.0 ? m : m + 1.0;
}

/// The usable samples of a cloud.
struct Samples {
  std::vector<Vec2> points;
  std::vector<double> phase;
  std::vector<Vec2> gradient;
  std::vector<Mat2> hessian;
  std::vector<CVec3> amplitude;
  std::vector<std::uint8_t> lit;  ///< inside the stop
};

Samples usable_samples(const GridlessField& g, const std::optional<chain::Aperture>& stop) {
  Samples s;
  for (std::size_t i = 0; i < g.size(); ++i) {
    if (!usable(g, i)) continue;
    s.points.push_back(g.points[i]);
    s.phase.push_back(g.phase[i]);
    s.gradient.push_back(g.gradient[i]);
    s.hessian.push_back(g.hessian[i]);
    s.amplitude.push_back(g.amplitude[i]);
    const Vec2& p = g.points[i];
    s.lit.push_back(!stop || stop->inside(p.x(), p.y()) ? 1 : 0);
  }
  return s;
}

/// Smallest local Fresnel number |h_2| L_U^2 |J| in the target plane (Fieldtracing
/// `_target_fresnel`): with M = I + d (I / k_z + g g^T / k_z^3) H_1, H_2 = H_1 M^-1, so H_2 det M =
/// H_1 adj M stays finite at a focus; its smallest singular value times L_U^2.
double target_fresnel(const Samples& s, double k, double distance, double l_u) {
  double smallest = kInf;
  for (std::size_t i = 0; i < s.points.size(); ++i) {
    if (s.lit[i] == 0U) continue;
    const Vec2& g = s.gradient[i];
    const double kz = std::sqrt(k * k - g.squaredNorm());
    const Mat2 outer{{g.x() * g.x(), g.x() * g.y()}, {g.y() * g.x(), g.y() * g.y()}};
    const Mat2 dir = Mat2::Identity() / kz + outer / (kz * kz * kz);
    const Mat2 m = Mat2::Identity() + distance * (dir * s.hessian[i]);
    const Mat2 adj{{m(1, 1), -m(0, 1)}, {-m(1, 0), m(0, 0)}};
    const Mat2 p = s.hessian[i] * adj;
    // singular values of a 2x2 matrix: sqrt of the eigenvalues of p^T p
    const Mat2 ptp = p.transpose() * p;
    const std::array<double, 2> e = eigenvalues(ptp);
    smallest = std::min(smallest, std::sqrt(std::max(e[0], 0.0)));
  }
  return smallest * l_u * l_u;
}

/// Error of the linear interpolation of U relative to max |U| (Fieldtracing
/// `_interpolation_error`): along the edge e from each lit sample to its nearest neighbour the
/// interpolation misses e^T Q e / 8 at the midpoint, Q the second derivatives of the mesh fit.
double interpolation_error(const Samples& s, const detail::CloudIndex& index) {
  double scale = 0.0;
  std::size_t lit = 0;
  for (std::size_t i = 0; i < s.points.size(); ++i) {
    if (s.lit[i] == 0U) continue;
    ++lit;
    scale = std::max(scale, s.amplitude[i].cwiseAbs().maxCoeff());
  }
  if (lit < 4 || scale == 0.0) return 0.0;
  const Triangles tri = triangulate(s.points);
  std::vector<double> parts;
  parts.reserve(6 * s.points.size());
  for (const CVec3& u : s.amplitude) {
    for (int c = 0; c < 3; ++c) parts.push_back(u[c].real());
    for (int c = 0; c < 3; ++c) parts.push_back(u[c].imag());
  }
  const Derivatives d = fit_derivatives(s.points, parts, 6, tri);
  double worst = 0.0;
  bool any = false;
  for (std::size_t i = 0; i < s.points.size(); ++i) {
    if (s.lit[i] == 0U || d.valid[i] == 0U) continue;
    const std::optional<std::size_t> j = index.nearest_other(i);
    if (!j) continue;
    const Vec2 e = s.points[*j] - s.points[i];
    std::array<double, 6> miss{};
    for (std::size_t c = 0; c < 6; ++c) {
      const double* q = &d.hessian[(i * 6 + c) * 4];
      miss[c] =
          (e.x() * (q[0] * e.x() + q[1] * e.y()) + e.y() * (q[2] * e.x() + q[3] * e.y())) / 8.0;
    }
    double norm = 0.0;
    for (std::size_t c = 0; c < 3; ++c) norm += miss[c] * miss[c] + miss[c + 3] * miss[c + 3];
    worst = std::max(worst, std::sqrt(norm));
    any = true;
  }
  return any ? worst / scale : 0.0;
}

/// Error of the second-order Taylor phase in rad (Fieldtracing `_phase_taylor_error`): at the
/// midpoint of each lit sample and its nearest neighbour the expansions about both are compared.
double phase_taylor_error(const Samples& s, const detail::CloudIndex& index) {
  double worst = 0.0;
  const auto taylor = [&](std::size_t n, const Vec2& q) {
    const Vec2 d = q - s.points[n];
    return s.phase[n] + s.gradient[n].dot(d) + 0.5 * d.dot(s.hessian[n] * d);
  };
  for (std::size_t i = 0; i < s.points.size(); ++i) {
    if (s.lit[i] == 0U) continue;
    const std::optional<std::size_t> j = index.nearest_other(i);
    if (!j) continue;
    const Vec2 q = 0.5 * (s.points[i] + s.points[*j]);
    worst = std::max(worst, std::abs(taylor(i, q) - taylor(*j, q)));
  }
  return worst;
}

using Parameters = std::map<std::string, double>;

/// Step and size of the direct FFT chain (Fieldtracing `_fft_grid`): q samples per Fresnel width
/// sqrt(2 d / k) and twice the Nyquist rate of the full phase; window twice the illuminated width.
Parameters fft_grid(double k, double distance, double max_grad, double window, double q) {
  const double w = std::sqrt(2.0 * distance / k);
  const double step = std::min(w / q, kPi / std::max(max_grad, 1e-300) / 2.0);
  return {{"samples", even(2.0 * window / step)}, {"step_mm", step}, {"q", w / step}};
}

/// Step and size of the SFT chain (Fieldtracing `_sft_grid`, paper 7.5 step 3b): step
/// min(w_c / q, pi / max |grad psi_res|); window at least 1.3 times the illuminated width and 1.1
/// times 2 pi / (|c| step) for the chirps of the forward SFT (C) and of the inverse SFT
/// (Q = C^T (-C^-1 - d / k I) C), so the same grid serves both.
Parameters sft_grid(double k, double distance, const CurvatureFit& fit, double window, double q) {
  const Mat2& c = fit.curvature;
  const std::array<double, 2> c_abs = abs_eigenvalues(c);
  const double step = sft_step(c_abs[1], q, fit.residual);
  const double det = c(0, 0) * c(1, 1) - c(0, 1) * c(1, 0);
  const Mat2 c_inv = Mat2{{c(1, 1), -c(0, 1)}, {-c(1, 0), c(0, 0)}} / det;
  const Mat2 b = -c_inv - distance / k * Mat2::Identity();
  const Mat2 q_inv = c.transpose() * b * c;
  const std::array<double, 2> q_abs = abs_eigenvalues(q_inv);
  const double chirp = 2.0 * kPi / (std::min(c_abs[0], q_abs[0]) * step);
  const double n = even(std::max(1.3 * window, 1.1 * chirp) / step);
  const std::array<double, 2> e = eigenvalues(c);
  return {{"samples", n},
          {"step_mm", step},
          {"q", q},
          {"curvature_min_per_mm2", e[0]},
          {"curvature_max_per_mm2", e[1]},
          {"residual_gradient_per_mm", fit.residual},
          {"memory_gb", 3.0 * 16.0 * n * n / 1e9}};  // one (n, n, 3) complex array
}

void check_tolerance(double tolerance, const char* what) {
  if (!std::isfinite(tolerance) || tolerance <= 0.0) {
    throw std::invalid_argument(std::string(what) + ": tolerance must be finite and > 0");
  }
}

}  // namespace

double Plan::predicted_error() const {
  double sum = 0.0;
  for (const auto& [name, value] : budget) sum += value;
  return sum;
}

chain::ChainResult Plan::run(const chain::Field& start) const {
  if (operators.empty()) {
    throw std::invalid_argument("Plan::run: no operators for method " +
                                std::string(method_name(method)) + " (not implemented)");
  }
  return chain::run_chain(start, operators);
}

Plan plan_interface(const GridlessField& f,
                    double n2,
                    const Sag& sag,
                    const SagGradient& sag_gradient,
                    double z_out,
                    double surface_radius,
                    double tolerance) {
  validate(f);
  if (f.domain != Domain::Space) {
    throw std::invalid_argument("plan_interface needs a GridlessField in the space domain");
  }
  check_tolerance(tolerance, "plan_interface");
  if (std::isnan(surface_radius) || surface_radius == 0.0) {
    throw std::invalid_argument("plan_interface: surface_radius must be != 0 (inf for a plane)");
  }
  if (!std::isfinite(n2) || n2 <= 0.0) {
    throw std::invalid_argument("plan_interface: n2 must be finite and > 0");
  }
  const double k = wavenumber(f);
  double h_max = 0.0;
  bool any = false;
  for (std::size_t i = 0; i < f.size(); ++i) {
    if (!usable(f, i)) continue;
    any = true;
    h_max = std::max(h_max, abs_eigenvalues(f.hessian[i])[1]);
  }
  if (!any) throw std::invalid_argument("plan_interface: no usable sample");
  const double wavefront = h_max > 0.0 ? k / h_max : kInf;
  const double radius = std::min(std::abs(surface_radius), wavefront);
  // the shorter wavelength of the two media (Fieldtracing)
  const double lambda = 2.0 * kPi / std::max(k, n2 * k / f.refractive_index);
  Plan plan;
  plan.situation.interface = true;
  plan.situation.curvature_radius_mm = radius;
  plan.situation.wavelength_mm = lambda;
  Selection sel = select_method(plan.situation, tolerance);
  plan.method = sel.method;
  plan.reason = std::move(sel.reason);
  plan.budget["lpia"] = lambda / radius;
  if (plan.method == Method::Lpia) {
    plan.operators.emplace_back([n2, sag, sag_gradient, z_out](const chain::Field& g) {
      return chain::lpia_surface(g, n2, sag, sag_gradient, z_out);
    });
  } else {
    plan.warnings.push_back(
        warning("field.no_chain", "method " + std::string(method_name(plan.method)) +
                                      " has no operator chain yet (a locally rigorous solver)"));
  }
  return plan;
}

Plan plan_propagation(const GridlessField& f, double distance_mm, const PlanOptions& options) {
  validate(f);
  if (f.domain != Domain::Space) {
    throw std::invalid_argument("plan_propagation needs a GridlessField in the space domain");
  }
  if (!std::isfinite(distance_mm) || distance_mm <= 0.0) {
    throw std::invalid_argument("plan_propagation: distance_mm must be finite and > 0");
  }
  const double tolerance = options.tolerance;
  check_tolerance(tolerance, "plan_propagation");
  if (options.length_u && (!std::isfinite(*options.length_u) || *options.length_u <= 0.0)) {
    throw std::invalid_argument("plan_propagation: length_u must be finite and > 0");
  }
  if (options.focus_window &&
      (!std::isfinite(*options.focus_window) || *options.focus_window <= 0.0)) {
    throw std::invalid_argument("plan_propagation: focus_window must be finite and > 0");
  }
  if (options.focus_samples && *options.focus_samples < 8) {
    throw std::invalid_argument("plan_propagation: focus_samples must be >= 8");
  }
  if (options.stop && (!options.stop->inside || !options.stop->edge_distance)) {
    throw std::invalid_argument("plan_propagation: the stop needs inside and edge_distance");
  }
  const std::optional<chain::Aperture>& stop = options.stop;
  const Samples s = usable_samples(f, stop);
  double r_max = 0.0;
  double max_grad = 0.0;
  double h_min = kInf;
  double h_max = 0.0;
  std::vector<Vec2> lit_points;
  std::vector<Vec2> lit_gradient;
  for (std::size_t i = 0; i < s.points.size(); ++i) {
    if (s.lit[i] == 0U) continue;
    lit_points.push_back(s.points[i]);
    lit_gradient.push_back(s.gradient[i]);
    r_max = std::max(r_max, s.points[i].norm());
    max_grad = std::max(max_grad, s.gradient[i].cwiseAbs().maxCoeff());
    const std::array<double, 2> e = abs_eigenvalues(s.hessian[i]);
    h_min = std::min(h_min, e[0]);
    h_max = std::max(h_max, e[1]);
  }
  if (lit_points.empty())
    throw std::invalid_argument("plan_propagation: no sample inside the stop");
  const double k = wavenumber(f);
  double a = r_max;
  if (stop) {
    const chain::Aperture& s_ref = *stop;
    if (s_ref.shape != chain::Aperture::Shape::Custom) a = s_ref.size_mm;
  }
  if (!std::isfinite(a) || a <= 0.0) {
    throw std::invalid_argument(
        "plan_propagation: the stop size or the radius of the samples inside it must be > 0");
  }
  const double l_u = options.length_u.value_or(a);
  const double f_min = h_min * l_u * l_u;
  const double f_max = h_max * l_u * l_u;
  double edge = 0.0;
  if (stop) {
    for (std::size_t i = 0; i < s.points.size(); ++i) {
      if (s.lit[i] == 0U) continue;
      const double d_e = stop->edge_distance(s.points[i].x(), s.points[i].y());
      const double w = fresnel_width(abs_eigenvalues(s.hessian[i])[0]);
      edge = std::max(edge, w / (std::sqrt(2.0 * kPi) * std::max(d_e, 1e-300)));
    }
  }
  const double window = 2.0 * r_max;
  const double q = q_for_tolerance(tolerance);
  const Parameters fft = fft_grid(k, distance_mm, max_grad, window, q);
  Parameters sft{{"samples", kInf}};
  CurvatureFit c_fit;
  if (f_max > 1.0 && lit_points.size() >= 3) {
    c_fit = fit_curvature(lit_points, lit_gradient);
    if (abs_eigenvalues(c_fit.curvature)[0] > 0.0) sft = sft_grid(k, distance_mm, c_fit, window, q);
  }
  Plan plan;
  Situation& sit = plan.situation;
  sit.fresnel_min = f_min;
  sit.fresnel_max = f_max;
  sit.edge_ratio = edge;
  sit.target_fresnel = target_fresnel(s, k, distance_mm, l_u);
  sit.fresnel_number = f_max / (2.0 * kPi);
  sit.fft_samples = fft.at("samples");
  sit.sft_samples = sft.at("samples");
  Selection sel = select_method(sit, tolerance);
  if (options.method) {
    sel = {*options.method,
           "forced (rules: " + std::string(method_name(sel.method)) + "; " + sel.reason + ")"};
  }
  plan.method = sel.method;
  plan.reason = std::move(sel.reason);
  const detail::CloudIndex index(s.points, Triangles{});
  const double interp = interpolation_error(s, index);
  const double taylor = phase_taylor_error(s, index);
  std::vector<chain::Operator> stop_ops;
  if (stop) {
    stop_ops.emplace_back(
        [stop = *stop](const chain::Field& g) { return chain::aperture(g, stop); });
  }
  const double edge_term = stop ? grid_edge_error(q) : 0.0;
  plan.parameters = {{"length_u_mm", l_u}, {"tolerance", tolerance}};
  plan.budget = {{"interpolation", interp}, {"phase_taylor", taylor}};
  std::vector<chain::Operator>& ops = plan.operators;
  const double d = distance_mm;
  const double sin_max = a / std::hypot(a, d);
  const double lambda = 2.0 * kPi / k;
  switch (plan.method) {
    case Method::Geometric:
      plan.budget = {{"stationary_phase", 1.0 / f_min}, {"edge_wave", edge}};
      ops = stop_ops;
      ops.emplace_back([d](const chain::Field& g) { return chain::geometric_propagation(g, d); });
      break;
    case Method::Sft:
    case Method::Fft: {
      const bool is_sft = plan.method == Method::Sft;
      const Parameters& grid = is_sft ? sft : fft;
      if (!std::isfinite(grid.at("samples"))) {  // a forced SFT without a minimax curvature
        throw std::invalid_argument(
            "plan_propagation: SFT grid undetermined (F_max <= 1, fewer than 3 samples or a "
            "singular minimax curvature); use the FFT");
      }
      for (const auto& [name, value] : grid) plan.parameters[name] = value;
      const auto n = static_cast<std::size_t>(grid.at("samples"));
      const double step = grid.at("step_mm");
      const Mat2 c = is_sft ? c_fit.curvature : Mat2::Zero().eval();
      ops.emplace_back(
          [n, step, c](const chain::Field& g) { return chain::resample(g, n, step, c); });
      ops.insert(ops.end(), stop_ops.begin(), stop_ops.end());
      if (is_sft) {
        ops.emplace_back([](const chain::Field& g) { return chain::sft(g); });
        ops.emplace_back([d](const chain::Field& g) { return chain::angular_spectrum(g, d); });
        ops.emplace_back([](const chain::Field& g) { return chain::inverse_sft(g); });
      } else {
        ops.emplace_back([](const chain::Field& g) { return chain::fft(g); });
        ops.emplace_back([d](const chain::Field& g) { return chain::angular_spectrum(g, d); });
        ops.emplace_back([](const chain::Field& g) { return chain::inverse_fft(g); });
      }
      plan.budget["hard_edge_grid"] = edge_term;
      break;
    }
    case Method::Debye: {
      const double focus_window = options.focus_window.value_or(12.2 * lambda / sin_max);
      std::size_t n_debye = 0;
      if (options.focus_samples) {
        n_debye = *options.focus_samples;
      } else {
        // period n lambda / (2 sin theta) (debye_focus) large enough for copies below eps / 10
        double period = 0.5 * focus_window;
        while (airy_alias_error(period, focus_window, k, sin_max) > 0.1 * tolerance) {
          period *= 1.25;
        }
        n_debye = static_cast<std::size_t>(std::max(32.0, even(2.0 * sin_max * period / lambda)));
      }
      const double period = static_cast<double>(n_debye) * lambda / (2.0 * sin_max);
      DebyeOptions debye;
      debye.n = n_debye;
      ops.emplace_back([d, sin_max, debye](const chain::Field& g) {
        return chain::debye(g, d, sin_max, debye);
      });
      plan.budget["debye"] = debye_error(sit.fresnel_number);
      plan.budget["k_boundary"] = 0.02 / static_cast<double>(n_debye);
      plan.budget["aliasing"] = airy_alias_error(period, focus_window, k, sin_max);
      plan.parameters["samples"] = static_cast<double>(n_debye);
      plan.parameters["period_mm"] = period;
      plan.parameters["window_mm"] = focus_window;
      break;
    }
    case Method::RayleighSommerfeld: {
      const double step = fft.at("step_mm");
      const auto n = static_cast<std::size_t>(even(1.1 * window / step));
      const double step_out = lambda / sin_max / 8.0;  // about 4 samples per Airy radius
      const std::size_t n_out = options.focus_samples.value_or(64);
      ops.emplace_back([n, step](const chain::Field& g) { return chain::resample(g, n, step); });
      ops.insert(ops.end(), stop_ops.begin(), stop_ops.end());
      ops.emplace_back([d, n_out, step_out](const chain::Field& g) {
        return chain::rayleigh_sommerfeld(g, d, n_out, step_out);
      });
      plan.parameters["step_mm"] = step;
      plan.parameters["samples"] = static_cast<double>(n);
      plan.parameters["step_out_mm"] = step_out;
      plan.budget["hard_edge_grid"] = edge_term;
      break;
    }
    case Method::Lpia:
    case Method::Rigorous:
    case Method::Mixed:
      plan.warnings.push_back(warning(
          "field.no_chain",
          "method " + std::string(method_name(plan.method)) + " has no operator chain yet"));
      break;
  }
  if ((plan.method == Method::Sft || plan.method == Method::Fft) && stop &&
      stop->shape == chain::Aperture::Shape::Circular) {
    // Fresnel rings in the target plane are about sqrt(2 |C'|) wide with the paraxial spectral
    // curvature C' = 1 / |h| - d / k after the propagation (paper section 7.5)
    const double ring =
        h_max > 0.0 ? std::sqrt(2.0 * std::abs(1.0 / h_max - d / k)) : std::sqrt(2.0 * d / k);
    plan.parameters["axis_zone_mm"] = 3.0 * ring;
    plan.warnings.push_back(
        warning("field.axis_zone",
                "circular stop: the edge wave has a caustic on the axis (Poisson spot); within " +
                    number(3.0 * ring) + " mm of the axis the grid edge error exceeds the budget"));
  }
  return plan;
}

}  // namespace rtt::field
