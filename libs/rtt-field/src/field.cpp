#include "rtt/field/field.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>

#include "cloud.hpp"
#include "rtt/field/fourier.hpp"
#include "rtt/field/mesh.hpp"

namespace rtt::field {

namespace {

/// Throws unless C is finite and symmetric within 8 u max|C_ij| (as validate(GriddedField)).
void check_symmetric(const Mat2& c, const char* what) {
  if (!c.allFinite()) throw std::invalid_argument(std::string(what) + ": C must be finite");
  const double scale = c.cwiseAbs().maxCoeff();
  if (std::abs(c(0, 1) - c(1, 0)) > 8.0 * std::numeric_limits<double>::epsilon() * scale) {
    throw std::invalid_argument(std::string(what) + ": C must be symmetric");
  }
}

double wavenumber(double wavelength_um, double refractive_index) {
  return 2.0 * std::numbers::pi * refractive_index / (wavelength_um * 1e-3);
}

/// p p^T, written out (GCC 13 -Wnull-dereference in Eigen's product of a transpose, #366).
Mat2 outer(const Vec2& p) {
  return Mat2{{p.x() * p.x(), p.x() * p.y()}, {p.y() * p.x(), p.y() * p.y()}};
}

/// The usable samples of a cloud (status Ok or Caustic, finite columns), as `debye`.
struct Usable {
  std::vector<Vec2> points;
  std::vector<double> phase;
  std::vector<Vec2> gradient;
  std::vector<Mat2> hessian;
  std::vector<CVec3> amplitude;
};

Usable usable(const GridlessField& field) {
  Usable u;
  for (std::size_t i = 0; i < field.size(); ++i) {
    if (!detail::usable_sample(field, i)) continue;
    u.points.push_back(field.points[i]);
    u.phase.push_back(field.phase[i]);
    u.gradient.push_back(field.gradient[i]);
    u.hessian.push_back(field.hessian[i]);
    u.amplitude.push_back(field.amplitude[i]);
  }
  return u;
}

detail::CloudIndex index_without_triangles(const std::vector<Vec2>& points) {
  return {points, Triangles{}};
}

/// The full Delaunay triangulation, as scipy's Delaunay (throws for collinear samples).
detail::CloudIndex index_with_triangles(const std::vector<Vec2>& points) {
  MeshOptions mesh;
  mesh.min_quality = 0.0;
  return {points, triangulate(points, mesh)};
}

std::vector<double> taylor_phase(const Usable& u,
                                 const detail::CloudIndex& index,
                                 std::span<const Vec2> query) {
  std::vector<double> out(query.size());
  for (std::size_t i = 0; i < query.size(); ++i) {
    const std::size_t near = index.nearest(query[i]);
    const Vec2 d = query[i] - u.points[near];
    out[i] = u.phase[near] + u.gradient[near].dot(d) + 0.5 * d.dot(u.hessian[near] * d);
  }
  return out;
}

std::vector<CVec3> interpolate(const Usable& u,
                               const detail::CloudIndex& index,
                               std::span<const Vec2> query,
                               Outside outside,
                               std::vector<std::uint8_t>* located = nullptr) {
  std::vector<CVec3> out(query.size());
  if (located != nullptr) located->assign(query.size(), 0);
  std::size_t hint = 0;  // consecutive queries are close; the hint does not change results
  for (std::size_t i = 0; i < query.size(); ++i) {
    const std::optional<detail::Location> loc = index.locate(query[i], hint);
    if (located != nullptr) (*located)[i] = loc ? 1 : 0;
    if (loc) {
      const auto& t = index.triangles()[loc->triangle];
      const auto& w = loc->weights;
      out[i] = w[0] * u.amplitude[t[0]] + w[1] * u.amplitude[t[1]] + w[2] * u.amplitude[t[2]];
    } else {
      out[i] =
          outside == Outside::Nearest ? u.amplitude[index.nearest(query[i])] : CVec3::Zero().eval();
    }
  }
  return out;
}

}  // namespace

GridlessField from_phase(std::span<const Vec2> points,
                         std::span<const CVec3> amplitude,
                         const std::function<double(const Vec2&)>& phase,
                         const std::function<Vec2(const Vec2&)>& gradient,
                         const std::function<Mat2(const Vec2&)>& hessian,
                         double wavelength_um,
                         double refractive_index) {
  if (amplitude.size() != points.size()) {
    throw std::invalid_argument("from_phase: one amplitude per point is needed");
  }
  if (!phase || !gradient || !hessian) {
    throw std::invalid_argument("from_phase: phase, gradient and hessian must not be empty");
  }
  GridlessField f;
  f.points.assign(points.begin(), points.end());
  f.amplitude.assign(amplitude.begin(), amplitude.end());
  f.status.assign(points.size(), SampleStatus::Ok);
  f.wavelength_um = wavelength_um;
  f.refractive_index = refractive_index;
  f.phase.reserve(points.size());
  f.gradient.reserve(points.size());
  f.hessian.reserve(points.size());
  for (const Vec2& p : points) {
    f.phase.push_back(phase(p));
    f.gradient.push_back(gradient(p));
    f.hessian.push_back(hessian(p));
  }
  validate(f);
  return f;
}

GridlessField spherical_field(std::span<const Vec2> points,
                              std::span<const CVec3> amplitude,
                              double f_mm,
                              double wavelength_um,
                              double refractive_index) {
  if (!std::isfinite(f_mm) || f_mm == 0.0) {
    throw std::invalid_argument("spherical_field: f_mm must be finite and != 0");
  }
  if (!std::isfinite(wavelength_um) || wavelength_um <= 0.0 || !std::isfinite(refractive_index) ||
      refractive_index <= 0.0) {
    throw std::invalid_argument("spherical_field: wavelength and index must be finite and > 0");
  }
  const double k = wavenumber(wavelength_um, refractive_index);
  const double s = f_mm > 0.0 ? -1.0 : 1.0;
  const double a = std::abs(f_mm);
  const auto radius = [a](const Vec2& p) { return std::sqrt(a * a + p.squaredNorm()); };
  return from_phase(
      points, amplitude, [&](const Vec2& p) { return s * k * (radius(p) - a); },
      [&](const Vec2& p) -> Vec2 { return s * k * p / radius(p); },
      [&](const Vec2& p) -> Mat2 {
        const double r = radius(p);
        return s * k * (Mat2::Identity() / r - outer(p) / (r * r * r));
      },
      wavelength_um, refractive_index);
}

GridlessField aplanatic_field(std::span<const Vec2> points,
                              double f_mm,
                              double wavelength_um,
                              const CVec3& jones,
                              double refractive_index,
                              double amplitude) {
  if (!std::isfinite(f_mm) || f_mm <= 0.0) {
    throw std::invalid_argument("aplanatic_field: f_mm must be finite and > 0");
  }
  if (!std::isfinite(amplitude)) {
    throw std::invalid_argument("aplanatic_field: amplitude must be finite");
  }
  CVec3 pol(jones[0], jones[1], Complex(0.0, 0.0));
  const double norm = pol.norm();
  if (!std::isfinite(norm) || norm == 0.0) {
    throw std::invalid_argument(
        "aplanatic_field: the transverse part of jones must be finite "
        "and not zero");
  }
  pol *= amplitude / norm;
  std::vector<CVec3> u(points.size());
  for (std::size_t i = 0; i < points.size(); ++i) {
    const Vec2& p = points[i];
    const double rho = std::hypot(p.x(), p.y());
    const Vec2 e_r = rho > 0.0 ? Vec2(p / rho) : Vec2(1.0, 0.0);
    const Vec2 e_phi(-e_r.y(), e_r.x());
    const double r = std::sqrt(f_mm * f_mm + rho * rho);
    const double cos_t = f_mm / r;
    const double sin_t = rho / r;
    const Complex radial = e_r.x() * pol[0] + e_r.y() * pol[1];
    const Complex azimuthal = e_phi.x() * pol[0] + e_phi.y() * pol[1];
    const double scale = std::pow(cos_t, 1.5);
    u[i] = scale * CVec3(radial * cos_t * e_r.x() + azimuthal * e_phi.x(),
                         radial * cos_t * e_r.y() + azimuthal * e_phi.y(), radial * sin_t);
  }
  return spherical_field(points, u, f_mm, wavelength_um, refractive_index);
}

GridlessField quadratic_field(std::span<const Vec2> points,
                              std::span<const CVec3> amplitude,
                              const Mat2& curvature,
                              double wavelength_um,
                              double refractive_index) {
  check_symmetric(curvature, "quadratic_field");
  const Mat2 c = curvature;
  return from_phase(
      points, amplitude, [&](const Vec2& p) { return 0.5 * p.dot(c * p); },
      [&](const Vec2& p) -> Vec2 { return Vec2(p.dot(c.col(0)), p.dot(c.col(1))); },
      [&](const Vec2&) -> Mat2 { return c; }, wavelength_um, refractive_index);
}

double transversality_error(const GridlessField& field) {
  validate(field);
  const double k = wavenumber(field.wavelength_um, field.refractive_index);
  double dot = 0.0;
  double scale = 0.0;
  for (std::size_t i = 0; i < field.size(); ++i) {
    if (!detail::usable_sample(field, i)) continue;
    const Vec2& k_perp = field.domain == Domain::Space ? field.gradient[i] : field.points[i];
    if (!(k_perp.squaredNorm() < k * k)) continue;  // evanescent: no real local wave vector
    const double kz = std::sqrt(k * k - k_perp.squaredNorm());
    const CVec3& u = field.amplitude[i];
    dot = std::max(dot, std::abs((k_perp.x() * u[0] + k_perp.y() * u[1] + kz * u[2]) / k));
    scale = std::max(scale, u.norm());
  }
  return scale > 0.0 ? dot / scale : 0.0;
}

std::vector<double> phase_at(const GridlessField& field, std::span<const Vec2> query) {
  validate(field);
  const Usable u = usable(field);
  if (u.points.empty()) throw std::invalid_argument("phase_at: no usable sample");
  return taylor_phase(u, index_without_triangles(u.points), query);
}

std::vector<CVec3> residual_at(const GridlessField& field,
                               std::span<const Vec2> query,
                               Outside outside) {
  validate(field);
  const Usable u = usable(field);
  if (u.points.size() < 3) throw std::invalid_argument("residual_at: fewer than 3 usable samples");
  return interpolate(u, index_with_triangles(u.points), query, outside);
}

GriddedField to_grid(const GridlessField& field,
                     std::size_t n,
                     double step,
                     const Mat2& curvature) {
  validate(field);
  if (field.domain != Domain::Space) {
    throw std::invalid_argument("to_grid: the field must be in the space domain");
  }
  if (n == 0) throw std::invalid_argument("to_grid: n must be > 0");
  if (!std::isfinite(step) || step <= 0.0) {
    throw std::invalid_argument("to_grid: step must be finite and > 0");
  }
  check_symmetric(curvature, "to_grid");
  const Usable u = usable(field);
  if (u.points.size() < 3) throw std::invalid_argument("to_grid: fewer than 3 usable samples");
  // the rest of the phase psi - 1/2 rho^T C rho must change by at most pi per step
  double worst = 0.0;
  for (std::size_t i = 0; i < u.points.size(); ++i) {
    const Vec2& p = u.points[i];
    const Vec2 rest = u.gradient[i] - Vec2(p.dot(curvature.col(0)), p.dot(curvature.col(1)));
    worst = std::max(worst, rest.cwiseAbs().maxCoeff());
  }
  if (worst * step > std::numbers::pi) {
    throw std::invalid_argument(
        "to_grid: phase not resolved: max |d(psi - 1/2 rho^T C rho)| step = " +
        std::to_string(worst * step) + " > pi; use a smaller step or a curvature carrier (SFT)");
  }
  const std::vector<double> x = centered_grid(n, step);
  std::vector<Vec2> grid;
  grid.reserve(n * n);
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t c = 0; c < n; ++c) grid.emplace_back(x[c], x[r]);
  }
  const detail::CloudIndex index = index_with_triangles(u.points);
  std::vector<std::uint8_t> located;
  const std::vector<CVec3> residual = interpolate(u, index, grid, Outside::Zero, &located);
  // the phase only where U is not zero: outside the triangles the value is 0 whatever the phase
  // (and the nearest-sample search is slow far outside the cloud)
  std::vector<Vec2> inside;
  for (std::size_t i = 0; i < grid.size(); ++i) {
    if (located[i] != 0U) inside.push_back(grid[i]);
  }
  const std::vector<double> psi_inside = taylor_phase(u, index, inside);
  std::vector<double> psi(grid.size(), 0.0);
  for (std::size_t i = 0, j = 0; i < grid.size(); ++i) {
    if (located[i] != 0U) psi[i] = psi_inside[j++];
  }
  GriddedField out;
  out.step = step;
  out.n = n;
  out.curvature = curvature;
  out.wavelength_um = field.wavelength_um;
  out.refractive_index = field.refractive_index;
  out.domain = Domain::Space;
  out.values.resize(n * n);
  for (std::size_t i = 0; i < n * n; ++i) {
    const double carrier_phase = 0.5 * grid[i].dot(curvature * grid[i]);
    out.values[i] = residual[i] * std::exp(Complex(0.0, psi[i] - carrier_phase));
  }
  return out;
}

std::vector<Vec2> sample_points(const GriddedField& field) {
  validate(field);
  const std::vector<double> x = centered_grid(field.n, field.step);
  std::vector<Vec2> p;
  p.reserve(field.n * field.n);
  for (std::size_t r = 0; r < field.n; ++r) {
    for (std::size_t c = 0; c < field.n; ++c) p.emplace_back(field.lattice * Vec2(x[c], x[r]));
  }
  return p;
}

std::vector<double> carrier(const GriddedField& field) {
  const std::vector<Vec2> p = sample_points(field);
  std::vector<double> out(p.size());
  for (std::size_t i = 0; i < p.size(); ++i) out[i] = 0.5 * p[i].dot(field.curvature * p[i]);
  return out;
}

std::vector<CVec3> physical(const GriddedField& field) {
  const std::vector<Vec2> p = sample_points(field);
  // resolution: the carrier changes by at most pi per grid step, max |L^T C p| step <= pi
  double worst = 0.0;
  for (const Vec2& q : p) {
    const Vec2 slope = field.lattice.transpose() * (field.curvature * q);
    worst = std::max(worst, slope.cwiseAbs().maxCoeff());
  }
  if (worst * field.step > std::numbers::pi) {
    throw std::invalid_argument("physical: carrier phase not resolved on this grid (" +
                                std::to_string(worst * field.step) + " > pi per step)");
  }
  std::vector<CVec3> out(p.size());
  for (std::size_t i = 0; i < p.size(); ++i) {
    out[i] = field.values[i] * std::exp(Complex(0.0, 0.5 * p[i].dot(field.curvature * p[i])));
  }
  return out;
}

}  // namespace rtt::field
