#include "rtt/field/chain.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <iomanip>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "rtt/diagnostics/codes.hpp"
#include "rtt/field/field.hpp"
#include "rtt/field/fourier.hpp"
#include "rtt/field/geometric.hpp"
#include "rtt/field/propagation.hpp"
#include "rtt/field/selection.hpp"

namespace rtt::field::chain {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kPi = std::numbers::pi;

double wavenumber(double wavelength_um, double refractive_index) {
  return 2.0 * kPi * refractive_index / (wavelength_um * 1e-3);
}

/// A number with three significant digits for the diagnostics (printf %.3g).
std::string number(double value) {
  std::ostringstream s;
  s << std::setprecision(3) << value;
  return s.str();
}

model::Diagnostic warning(diagnostics::DiagnosticCode code, std::string message) {
  return {code.severity(), "", std::move(message), std::string(code.str())};
}

const char* domain_name(Domain d) {
  return d == Domain::Space ? "space" : "frequency";
}

const GridlessField& cloud(const Field& f, Domain domain, const char* what) {
  const auto* g = std::get_if<GridlessField>(&f);
  if (g == nullptr || g->domain != domain) {
    throw std::invalid_argument(std::string(what) + " needs a GridlessField in the " +
                                domain_name(domain) + " domain");
  }
  return *g;
}

const GriddedField& grid(const Field& f, Domain domain, const char* what) {
  const auto* g = std::get_if<GriddedField>(&f);
  if (g == nullptr || g->domain != domain) {
    throw std::invalid_argument(std::string(what) + " needs a GriddedField in the " +
                                domain_name(domain) + " domain");
  }
  return *g;
}

/// Lattice I within 1e-12 per entry (Fieldtracing `GriddedField.plain`, as `sft`).
bool plain(const GriddedField& g) {
  return ((g.lattice - Mat2::Identity()).cwiseAbs().array() <= 1e-12).all();
}

bool usable(const GridlessField& g, std::size_t i) {
  const SampleStatus s = g.status[i];
  return (s == SampleStatus::Ok || s == SampleStatus::Caustic) && g.points[i].allFinite() &&
         std::isfinite(g.phase[i]) && g.gradient[i].allFinite() && g.hessian[i].allFinite() &&
         g.amplitude[i].allFinite();
}

/// |eigenvalues| of the symmetric part of a 2x2 matrix, ascending.
std::array<double, 2> abs_eigenvalues(const Mat2& m) {
  const double a = m(0, 0);
  const double c = m(1, 1);
  const double b = 0.5 * (m(0, 1) + m(1, 0));
  const double mean = 0.5 * (a + c);
  const double radius = std::hypot(0.5 * (a - c), b);
  const double e1 = std::abs(mean - radius);
  const double e2 = std::abs(mean + radius);
  return {std::min(e1, e2), std::max(e1, e2)};
}

/// Fresnel widths w = |h|^(-1/2) and the local Fresnel number |h| L_U^2 of a set of Hessians
/// (Fieldtracing `chain._curvature_metrics`); only finite Hessians of usable samples count.
void curvature_metrics(const GridlessField& g,
                       const std::optional<double>& length_u,
                       double min_fresnel,
                       const std::string& unit,
                       LogEntry& entry,
                       bool warn) {
  double h_min = kInf;
  double h_max = 0.0;
  for (std::size_t i = 0; i < g.size(); ++i) {
    if (!usable(g, i)) continue;
    const std::array<double, 2> e = abs_eigenvalues(g.hessian[i]);
    h_min = std::min(h_min, e[0]);
    h_max = std::max(h_max, e[1]);
  }
  if (h_min == kInf) return;
  entry.metrics["fresnel_width_min_" + unit] = fresnel_width(h_max);
  entry.metrics["fresnel_width_max_" + unit] = fresnel_width(h_min);
  if (length_u) {
    const double f_min = local_fresnel_number(h_min, *length_u);
    entry.metrics["fresnel_number_min"] = f_min;
    if (warn && f_min < min_fresnel) {
      entry.warnings.push_back(
          warning("field.asymptotic_small_fresnel",
                  "local Fresnel number " + number(f_min) + " < " + number(min_fresnel) +
                      ": stationary phase error O(1/F) is large (use the SFT or an FFT)"));
    }
  }
}

/// Smallest |J| and largest Maslov index over the samples in `used`; field.caustic below the
/// threshold; field.mesh_undetermined for used samples without a finite J (Fieldtracing
/// `chain._jacobian_metrics`).
void jacobian_metrics(const std::vector<double>& det,
                      const std::vector<int>& maslov,
                      const std::vector<std::uint8_t>& used,
                      double threshold,
                      bool from_mesh,
                      LogEntry& entry) {
  double small = kInf;
  int mu_max = 0;
  std::size_t isolated = 0;
  for (std::size_t i = 0; i < det.size(); ++i) {
    if (used[i] == 0U) continue;
    if (!std::isfinite(det[i])) {
      ++isolated;
      continue;
    }
    small = std::min(small, std::abs(det[i]));
    mu_max = std::max(mu_max, maslov[i]);
  }
  entry.metrics["jacobian_min_abs"] = small == kInf ? kNaN : small;
  entry.metrics["maslov_max"] = static_cast<double>(mu_max);
  if (small < threshold) {
    entry.warnings.push_back(warning(
        "field.caustic", "|J| = " + number(small) + " < " + number(threshold) +
                             ": target plane near a caustic, U / sqrt|J| unreliable (use the angle "
                             "chart and an FFT)"));
  }
  if (from_mesh && isolated > 0) {
    entry.warnings.push_back(
        warning("field.mesh_undetermined",
                std::to_string(isolated) + " rays without a mesh Jacobian (isolated)"));
  }
}

/// m^-1, or NaN if m is not finite or singular (Fieldtracing `chain._safe_inverse`).
Mat2 safe_inverse(const Mat2& m) {
  const double det = m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0);
  if (!m.allFinite() || det == 0.0 || !std::isfinite(det)) return Mat2::Constant(kNaN);
  return Mat2{{m(1, 1), -m(0, 1)}, {-m(1, 0), m(0, 0)}} / det;
}

/// The mesh Jacobian of the rays `index` (start and landing finite) and the derivatives of
/// `values` (2 per ray) on the same mesh, as full-size columns (NaN elsewhere).
struct MeshFit {
  std::vector<Mat2> matrix;  ///< d rho_2 / d rho_1
  std::vector<double> det;   ///< J
  std::vector<int> maslov;   ///< mu
  std::vector<std::uint8_t> caustic;
  std::vector<Mat2> derivative;  ///< d values / d rho_1 (rows: components)
};

MeshFit mesh_fit(std::span<const Vec2> start,
                 std::span<const Vec2> landing,
                 std::span<const Vec2> values,
                 const std::vector<std::size_t>& index,
                 std::size_t n,
                 const MeshOptions& mesh) {
  std::vector<Vec2> s;
  std::vector<Vec2> l;
  std::vector<double> v;
  for (const std::size_t i : index) {
    s.push_back(start[i]);
    l.push_back(landing[i]);
    v.push_back(values[i].x());
    v.push_back(values[i].y());
  }
  if (s.size() < 3) {
    throw std::invalid_argument("mesh Jacobian: fewer than 3 usable samples");
  }
  const CloudJacobian cj = mesh_jacobian(s, l, mesh);
  const Derivatives d = fit_derivatives(s, v, 2, cj.triangles);
  MeshFit out;
  out.matrix.assign(n, Mat2::Constant(kNaN));
  out.det.assign(n, kNaN);
  out.maslov.assign(n, 0);
  out.caustic.assign(n, 0);
  out.derivative.assign(n, Mat2::Constant(kNaN));
  for (std::size_t j = 0; j < index.size(); ++j) {
    const std::size_t i = index[j];
    out.matrix[i] = cj.matrix[j];
    out.det[i] = cj.determinant[j];
    out.maslov[i] = cj.maslov[j];
    out.caustic[i] = cj.caustic[j];
    Mat2 m;
    for (std::size_t c = 0; c < 2; ++c) {
      for (std::size_t k = 0; k < 2; ++k) {
        m(static_cast<int>(c), static_cast<int>(k)) = d.gradient[(j * 2 + c) * 2 + k];
      }
    }
    out.derivative[i] = m;
  }
  return out;
}

double sum_caustic(const std::vector<std::uint8_t>& caustic) {
  double s = 0.0;
  for (const std::uint8_t c : caustic) s += c != 0U ? 1.0 : 0.0;
  return s;
}

GriddedField with_values(const GriddedField& g, std::vector<CVec3> values) {
  GriddedField out;
  out.step = g.step;
  out.n = g.n;
  out.values = std::move(values);
  out.curvature = g.curvature;
  out.lattice = g.lattice;
  out.wavelength_um = g.wavelength_um;
  out.refractive_index = g.refractive_index;
  out.domain = g.domain;
  return out;
}

/// The three components of a grid, transformed one after another by `transform`.
template <class Transform>
std::vector<CVec3> per_component(const std::vector<CVec3>& values, Transform transform) {
  std::vector<CVec3> out(values.size());
  std::vector<Complex> component(values.size());
  for (int j = 0; j < 3; ++j) {
    for (std::size_t i = 0; i < values.size(); ++i) component[i] = values[i][j];
    const std::vector<Complex> t = transform(component);
    for (std::size_t i = 0; i < values.size(); ++i) out[i][j] = t[i];
  }
  return out;
}

}  // namespace

ChainResult run_chain(const Field& start, std::span<const Operator> operators) {
  for (const Operator& op : operators) {
    if (!op) throw std::invalid_argument("run_chain: an operator is empty");
  }
  ChainResult out{start, {}};
  for (const Operator& op : operators) {
    Step s = op(out.field);
    out.field = std::move(s.field);
    out.log.push_back(std::move(s.entry));
  }
  return out;
}

Step geometric_propagation(const Field& f,
                           double distance_mm,
                           const GeometricStepOptions& options) {
  const GridlessField& g = cloud(f, Domain::Space, "geometric_propagation");
  if (options.length_u && (!std::isfinite(*options.length_u) || *options.length_u <= 0.0)) {
    throw std::invalid_argument("geometric_propagation: length_u must be finite and > 0");
  }
  if (!std::isfinite(options.min_fresnel) || options.min_fresnel <= 0.0) {
    throw std::invalid_argument("geometric_propagation: min_fresnel must be finite and > 0");
  }
  const double threshold = options.mesh.caustic_threshold;
  GeometricResult res = propagate(g, distance_mm, {.caustic_threshold = threshold});
  LogEntry entry{"geometric_propagation", {{"distance_mm", distance_mm}}, {}};
  curvature_metrics(g, options.length_u, options.min_fresnel, "mm", entry, true);
  const std::size_t n = g.size();
  std::vector<std::uint8_t> used(n, 0);
  std::vector<std::size_t> index;
  for (std::size_t i = 0; i < n; ++i) {
    const SampleStatus s = res.field.status[i];
    if ((s == SampleStatus::Ok || s == SampleStatus::Caustic) && res.field.points[i].allFinite() &&
        g.points[i].allFinite() && g.gradient[i].allFinite()) {
      used[i] = 1;
      index.push_back(i);
    }
  }
  std::vector<double> det = res.jacobian;
  std::vector<int> maslov = res.maslov;
  if (options.jacobian == JacobianSource::Mesh) {
    const MeshFit fit = mesh_fit(g.points, res.field.points, g.gradient, index, n, options.mesh);
    det = fit.det;
    maslov = fit.maslov;
    for (const std::size_t i : index) {
      // U_2 = U_1 exp(-i pi mu / 2) / sqrt|J| (docs/quellen.md, row "Maslov-Index"), H_2 =
      // (d grad psi / d rho_1)(d rho_2 / d rho_1)^-1
      const Complex factor =
          std::exp(Complex(0.0, -0.5 * kPi * fit.maslov[i])) / std::sqrt(std::abs(fit.det[i]));
      res.field.amplitude[i] = g.amplitude[i] * factor;
      res.field.hessian[i] = fit.derivative[i] * safe_inverse(fit.matrix[i]);
      // the status follows from the input and the mesh alone (propagate judged J from the
      // Hessian, which may be missing: field_from_rays leaves it NaN where its fit fails)
      SampleStatus& s = res.field.status[i];
      s = g.status[i];
      if (!std::isfinite(fit.det[i])) {
        s = SampleStatus::MeshUndetermined;
      } else if (s == SampleStatus::Ok &&
                 (fit.caustic[i] != 0U || !(std::abs(fit.det[i]) >= threshold))) {
        s = SampleStatus::Caustic;
      }
    }
    entry.metrics["caustic_nodes"] = sum_caustic(fit.caustic);
  }
  jacobian_metrics(det, maslov, used, threshold, options.jacobian == JacobianSource::Mesh, entry);
  return {std::move(res.field), std::move(entry)};
}

Step lpia_surface(const Field& f,
                  double n2,
                  const Sag& sag,
                  const SagGradient& sag_gradient,
                  double z_out,
                  const MeshOptions& mesh) {
  const GridlessField& g = cloud(f, Domain::Space, "lpia_surface");
  const SurfaceTrace trace = trace_surface(g, n2, sag, sag_gradient, z_out);
  const std::size_t n = g.size();
  const double k0 = wavenumber(g.wavelength_um, 1.0);
  std::vector<std::uint8_t> used(n, 0);
  std::vector<std::size_t> index;
  std::vector<Vec2> k_perp(n, Vec2::Constant(kNaN));
  for (std::size_t i = 0; i < n; ++i) {
    const SampleStatus s = trace.status[i];
    if ((s == SampleStatus::Ok || s == SampleStatus::Caustic) && trace.points[i].allFinite()) {
      used[i] = 1;
      index.push_back(i);
      // the transverse wave vector behind the surface, conserved up to the output plane
      k_perp[i] = n2 * k0 * Vec2(trace.direction_out[i][0], trace.direction_out[i][1]);
    }
  }
  const MeshFit fit = mesh_fit(g.points, trace.points, k_perp, index, n, mesh);
  GridlessField out;
  out.points = trace.points;
  out.phase = trace.phase;
  out.gradient = k_perp;
  out.amplitude = interface_amplitude(trace, fit.matrix);
  out.status = trace.status;
  out.hessian.assign(n, Mat2::Constant(kNaN));
  out.wavelength_um = g.wavelength_um;
  out.refractive_index = n2;
  out.domain = Domain::Space;
  double h_max = 0.0;
  double cos_min = kInf;
  for (const std::size_t i : index) {
    out.hessian[i] = fit.derivative[i] * safe_inverse(fit.matrix[i]);
    if (!std::isfinite(fit.det[i])) {
      out.status[i] = SampleStatus::MeshUndetermined;
    } else if (out.status[i] == SampleStatus::Ok &&
               (fit.caustic[i] != 0U || !(std::abs(fit.det[i]) >= mesh.caustic_threshold))) {
      out.status[i] = SampleStatus::Caustic;
    }
    if (out.hessian[i].allFinite()) h_max = std::max(h_max, abs_eigenvalues(out.hessian[i])[1]);
    cos_min = std::min(cos_min, trace.cos_in[i]);
  }
  LogEntry entry{"lpia_surface", {{"z_out_mm", z_out}}, {}};
  jacobian_metrics(fit.det, fit.maslov, used, mesh.caustic_threshold, true, entry);
  // wavefront radius k / |h|; the LPIA needs it much larger than the wavelength (tab:selection)
  entry.metrics["wavefront_radius_min_mm"] = h_max > 0.0 ? n2 * k0 / h_max : kInf;
  entry.metrics["caustic_nodes"] = sum_caustic(fit.caustic);
  entry.metrics["cos_incidence_min"] = cos_min == kInf ? kNaN : cos_min;
  return {std::move(out), std::move(entry)};
}

Aperture circular_aperture(double radius, double inner_radius) {
  if (!std::isfinite(radius) || !std::isfinite(inner_radius) || inner_radius < 0.0 ||
      !(inner_radius < radius)) {
    throw std::invalid_argument("circular_aperture: 0 <= inner_radius < radius, both finite");
  }
  return {[radius, inner_radius](double x, double y) {
            const double r = std::hypot(x, y);
            return r <= radius && r >= inner_radius;
          },
          [radius, inner_radius](double x, double y) {
            const double r = std::hypot(x, y);
            const double outer = std::abs(radius - r);
            return inner_radius <= 0.0 ? outer : std::min(outer, std::abs(r - inner_radius));
          },
          Aperture::Shape::Circular, radius};
}

Aperture rectangular_aperture(double half_x, double half_y) {
  if (!std::isfinite(half_x) || !std::isfinite(half_y) || half_x <= 0.0 || half_y <= 0.0) {
    throw std::invalid_argument("rectangular_aperture: half widths must be finite and > 0");
  }
  return {[half_x, half_y](double x, double y) {
            return std::abs(x) <= half_x && std::abs(y) <= half_y;
          },
          [half_x, half_y](double x, double y) {
            const double dx = half_x - std::abs(x);
            const double dy = half_y - std::abs(y);
            if (std::min(dx, dy) >= 0.0) return std::min(dx, dy);
            return std::hypot(std::min(dx, 0.0), std::min(dy, 0.0));
          },
          Aperture::Shape::Rectangular, std::min(half_x, half_y)};
}

Step aperture(const Field& f, const Aperture& stop, double tolerance, std::size_t oversample) {
  if (!stop.inside || !stop.edge_distance) {
    throw std::invalid_argument("aperture: the stop needs inside and edge_distance");
  }
  if (!std::isfinite(tolerance) || tolerance <= 0.0) {
    throw std::invalid_argument("aperture: tolerance must be finite and > 0");
  }
  if (std::holds_alternative<GridlessField>(f)) {
    const GridlessField& g = cloud(f, Domain::Space, "aperture");
    GridlessField out = g;
    double transmitted = 0.0;
    double d_min = kInf;
    double worst = -kInf;
    for (std::size_t i = 0; i < g.size(); ++i) {
      const Vec2& p = g.points[i];
      if (!stop.inside(p.x(), p.y())) {
        out.amplitude[i] = CVec3::Zero();
        continue;
      }
      transmitted += 1.0;
      if (!usable(g, i)) continue;
      const double d_e = stop.edge_distance(p.x(), p.y());
      const double w = fresnel_width(abs_eigenvalues(g.hessian[i])[0]);
      d_min = std::min(d_min, d_e);
      worst = std::max(worst, d_e > 0.0 ? edge_wave_ratio(w, d_e) : kInf);
    }
    LogEntry entry{"aperture", {{"transmitted_samples", transmitted}}, {}};
    if (d_min != kInf) {
      entry.metrics["edge_distance_min_mm"] = d_min;
      entry.metrics["edge_wave_ratio_max"] = worst;
      if (worst > tolerance) {
        entry.warnings.push_back(warning(
            "field.edge_wave", "edge wave ratio " + number(worst) + " > " + number(tolerance) +
                                   ": edge diffraction not negligible (SFT or erfc correction)"));
      }
    }
    return {std::move(out), std::move(entry)};
  }
  const GriddedField& g = grid(f, Domain::Space, "aperture");
  if (!plain(g)) throw std::invalid_argument("aperture needs a plain grid (identity lattice)");
  const std::vector<double> w = region_weights(g.n, g.step, stop.inside, oversample);
  std::vector<CVec3> values = g.values;
  double area = 0.0;
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] *= w[i];
    area += w[i];
  }
  GriddedField out = with_values(g, std::move(values));
  out.lattice = Mat2::Identity();
  return {std::move(out), {"aperture", {{"transmitted_area_mm2", area * g.step * g.step}}, {}}};
}

Step pft(const Field& f, const PftOptions& options) {
  const GridlessField& g = cloud(f, Domain::Space, "pft");
  PftResult r = rtt::field::pft(g, options);
  LogEntry entry{"pft", {}, std::move(r.warnings)};
  curvature_metrics(g, options.length_u, options.min_fresnel, "mm", entry, false);
  return {std::move(r.field), std::move(entry)};
}

Step inverse_pft(const Field& f, const PftOptions& options) {
  const GridlessField& g = cloud(f, Domain::Frequency, "inverse_pft");
  PftResult r = rtt::field::inverse_pft(g, options);
  LogEntry entry{"inverse_pft", {}, std::move(r.warnings)};
  curvature_metrics(g, options.length_u, options.min_fresnel, "per_mm", entry, false);
  return {std::move(r.field), std::move(entry)};
}

Step angular_spectrum(const Field& f, double dz) {
  if (!std::isfinite(dz)) throw std::invalid_argument("angular_spectrum: dz must be finite");
  if (std::holds_alternative<GridlessField>(f)) {
    const GridlessField& g =
        cloud(f, Domain::Frequency, "angular_spectrum on a point cloud (transform first)");
    const double k = wavenumber(g.wavelength_um, g.refractive_index);
    GridlessField out = g;
    double k_sq_max = 0.0;
    for (std::size_t i = 0; i < g.size(); ++i) {
      if (!usable(g, i)) continue;
      const Vec2& kp = g.points[i];
      const double k_sq = kp.squaredNorm();
      if (!(k_sq < k * k)) {  // no propagating wave (rule 3: a status, not an exception)
        out.status[i] = SampleStatus::Evanescent;
        out.points[i] = Vec2::Constant(kNaN);
        out.phase[i] = kNaN;
        out.gradient[i] = Vec2::Constant(kNaN);
        out.hessian[i] = Mat2::Constant(kNaN);
        out.amplitude[i] = CVec3::Constant(Complex(kNaN, kNaN));
        continue;
      }
      k_sq_max = std::max(k_sq_max, k_sq);
      // Stamnes, PHYS 261 Part 2, Eq. (0.1.5): F exp(i k_z dz); k_z = sqrt(k^2 - |k|^2), its
      // gradient -k / k_z and Hessian -(I / k_z + k k^T / k_z^3)
      const double kz = std::sqrt(k * k - k_sq);
      const Mat2 d_kz = Mat2::Identity() / kz + Mat2{{kp.x() * kp.x(), kp.x() * kp.y()},
                                                     {kp.y() * kp.x(), kp.y() * kp.y()}} /
                                                    (kz * kz * kz);
      out.phase[i] = g.phase[i] + kz * dz;
      out.gradient[i] = g.gradient[i] - dz * kp / kz;
      out.hessian[i] = g.hessian[i] - dz * d_kz;
    }
    return {std::move(out),
            {"angular_spectrum", {{"dz_mm", dz}, {"sin_theta_max", std::sqrt(k_sq_max) / k}}, {}}};
  }
  const auto& gf = std::get<GriddedField>(f);
  const double k = wavenumber(gf.wavelength_um, gf.refractive_index);
  if (gf.domain == Domain::Space) {
    if (!plain(gf)) {
      throw std::invalid_argument("angular_spectrum on a space grid needs a plain grid");
    }
    const std::vector<CVec3> phys = physical(gf);
    GriddedField out = with_values(gf, per_component(phys, [&](const std::vector<Complex>& v) {
                                     return rtt::field::angular_spectrum(v, gf.n, gf.step, k, dz);
                                   }));
    out.curvature = Mat2::Zero();
    out.lattice = Mat2::Identity();
    return {std::move(out), {"angular_spectrum", {{"dz_mm", dz}, {"grid", 1.0}}, {}}};
  }
  const std::vector<Vec2> p = sample_points(gf);
  const bool carrier = gf.curvature != Mat2::Zero();
  std::vector<CVec3> values = gf.values;
  double evanescent = 0.0;
  for (std::size_t i = 0; i < p.size(); ++i) {
    const double k_sq = p[i].squaredNorm();
    if (k_sq > k * k) evanescent += 1.0;
    const Complex kz = longitudinal_wavenumber(k_sq, k);
    // with a carrier the paraxial part -dz |k|^2 / (2 k) goes into B - dz / k I
    const Complex phase = carrier ? (kz + 0.5 * k_sq / k) * dz : kz * dz;
    values[i] *= std::exp(Complex(0.0, 1.0) * phase);
  }
  GriddedField out = with_values(gf, std::move(values));
  if (carrier) out.curvature = gf.curvature - dz / k * Mat2::Identity();
  return {std::move(out),
          {"angular_spectrum",
           {{"dz_mm", dz}, {"evanescent_fraction", evanescent / static_cast<double>(p.size())}},
           {}}};
}

Step sft(const Field& f, const SftOptions& options) {
  const GriddedField& g = grid(f, Domain::Space, "sft");
  if (!plain(g)) throw std::invalid_argument("sft needs a plain space grid (identity lattice)");
  const Mat2 c = 0.5 * (g.curvature + g.curvature.transpose());
  if (c(0, 0) * c(1, 1) - c(0, 1) * c(1, 0) == 0.0) {
    throw std::invalid_argument("sft needs an invertible carrier C (zero curvature: use fft)");
  }
  SftResult r = rtt::field::sft(g, options);
  const std::array<double, 2> e = abs_eigenvalues(c);
  const double w_c = std::sqrt(2.0 / e[1]);
  const double window = static_cast<double>(g.n) * g.step;
  LogEntry entry{"sft",
                 {{"fresnel_width_min_mm", fresnel_width(e[1])},
                  {"samples_per_w_c", w_c / g.step},
                  {"window_mm", window},
                  {"sft_gain", sft_gain(e[0] * (window / 2.0) * (window / 2.0), w_c / g.step)}},
                 std::move(r.warnings)};
  return {std::move(r.field), std::move(entry)};
}

Step inverse_sft(const Field& f) {
  const GriddedField& g = grid(f, Domain::Frequency, "inverse_sft");
  const Mat2 b = 0.5 * (g.curvature + g.curvature.transpose());
  if (b(0, 0) * b(1, 1) - b(0, 1) * b(1, 0) == 0.0) {
    throw std::invalid_argument(
        "inverse_sft needs an invertible carrier (zero carrier: use inverse_fft)");
  }
  SftResult r = rtt::field::inverse_sft(g);
  const Mat2 q = g.lattice.transpose() * b * g.lattice;
  const double w_c = std::sqrt(2.0 / abs_eigenvalues(q)[1]);
  return {std::move(r.field), {"inverse_sft", {{"samples_per_w_c", w_c / g.step}}, {}}};
}

Step fft(const Field& f) {
  const GriddedField& g = grid(f, Domain::Space, "fft");
  if (!plain(g)) throw std::invalid_argument("fft needs a plain grid (identity lattice)");
  const std::vector<CVec3> phys = physical(g);
  GriddedField out = with_values(g, per_component(phys, [&](const std::vector<Complex>& v) {
                                   return ft(v, g.n, g.n, g.step);
                                 }));
  out.step = frequency_step(g.n, g.step);
  out.curvature = Mat2::Zero();
  out.lattice = Mat2::Identity();
  out.domain = Domain::Frequency;
  const double k = wavenumber(g.wavelength_um, g.refractive_index);
  return {std::move(out),
          {"fft",
           {{"window_mm", static_cast<double>(g.n) * g.step}, {"k_max_over_k", kPi / g.step / k}},
           {}}};
}

Step inverse_fft(const Field& f) {
  const GriddedField& g = grid(f, Domain::Frequency, "inverse_fft");
  if (!plain(g)) throw std::invalid_argument("inverse_fft needs a plain grid (identity lattice)");
  const std::vector<CVec3> phys = physical(g);
  GriddedField out = with_values(g, per_component(phys, [&](const std::vector<Complex>& v) {
                                   return ift(v, g.n, g.n, g.step);
                                 }));
  out.step = frequency_step(g.n, g.step);
  out.curvature = Mat2::Zero();
  out.lattice = Mat2::Identity();
  out.domain = Domain::Space;
  return {std::move(out),
          {"inverse_fft", {{"window_per_mm", static_cast<double>(g.n) * g.step}}, {}}};
}

Step resample(const Field& f, std::size_t n, double step, const Mat2& curvature) {
  const GridlessField& g = cloud(f, Domain::Space, "resample");
  GriddedField out = to_grid(g, n, step, curvature);
  double rest = 0.0;
  for (std::size_t i = 0; i < g.size(); ++i) {
    if (!usable(g, i)) continue;
    const Vec2& p = g.points[i];
    const Vec2 r = g.gradient[i] - Vec2(p.dot(curvature.col(0)), p.dot(curvature.col(1)));
    rest = std::max(rest, r.cwiseAbs().maxCoeff());
  }
  return {std::move(out),
          {"resample",
           {{"residual_phase_per_step", rest * step}, {"window_mm", static_cast<double>(n) * step}},
           {}}};
}

Step debye(const Field& f, double distance_mm, double sin_max, const DebyeOptions& options) {
  const GridlessField& g = cloud(f, Domain::Space, "debye");
  DebyeField r = rtt::field::debye(g, distance_mm, sin_max, options);
  return {
      std::move(r.field),
      {"debye",
       {{"distance_mm", distance_mm}, {"sin_max", sin_max}, {"fresnel_number", r.fresnel_number}},
       std::move(r.warnings)}};
}

Step rayleigh_sommerfeld(const Field& f, double distance_mm, std::size_t n_out, double step_out) {
  const GriddedField& g = grid(f, Domain::Space, "rayleigh_sommerfeld");
  if (!plain(g)) throw std::invalid_argument("rayleigh_sommerfeld needs a plain grid");
  if (!std::isfinite(distance_mm) || distance_mm <= 0.0) {
    throw std::invalid_argument("rayleigh_sommerfeld: distance_mm must be finite and > 0");
  }
  if (n_out == 0 || !std::isfinite(step_out) || step_out <= 0.0) {
    throw std::invalid_argument("rayleigh_sommerfeld: n_out > 0 and a finite step_out > 0");
  }
  const std::vector<CVec3> phys = physical(g);
  const std::vector<double> x = centered_grid(g.n, g.step);
  std::vector<Vec2> src;
  std::vector<CVec3> weight;
  for (std::size_t r = 0; r < g.n; ++r) {
    for (std::size_t c = 0; c < g.n; ++c) {
      const CVec3& v = phys[r * g.n + c];
      if (v == CVec3::Zero()) continue;
      src.emplace_back(x[c], x[r]);
      weight.push_back(v * (g.step * g.step));  // rectangle rule
    }
  }
  const double k = wavenumber(g.wavelength_um, g.refractive_index);
  const std::vector<double> xo = centered_grid(n_out, step_out);
  GriddedField out;
  out.step = step_out;
  out.n = n_out;
  out.values.assign(n_out * n_out, CVec3::Zero());
  out.wavelength_um = g.wavelength_um;
  out.refractive_index = g.refractive_index;
  out.domain = Domain::Space;
  for (std::size_t r = 0; r < n_out; ++r) {
    for (std::size_t c = 0; c < n_out; ++c) {
      CVec3 sum = CVec3::Zero();
      for (std::size_t s = 0; s < src.size(); ++s) {
        const Complex kern =
            rayleigh_sommerfeld_kernel(xo[c] - src[s].x(), xo[r] - src[s].y(), distance_mm, k);
        sum += kern * weight[s];
      }
      out.values[r * n_out + c] = sum;
    }
  }
  return {std::move(out),
          {"rayleigh_sommerfeld",
           {{"distance_mm", distance_mm}, {"sources", static_cast<double>(src.size())}},
           {}}};
}

}  // namespace rtt::field::chain
