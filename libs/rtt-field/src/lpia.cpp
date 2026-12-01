#include "rtt/field/lpia.hpp"

#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <stdexcept>

#include "rtt/math/complex.hpp"

namespace rtt::field {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/// a b^T, written out: GCC 13 at -O3 reports -Wnull-dereference in Eigen's vectorised product of
/// a vector and a transpose (#366).
math::CMat3 outer(const math::Vec3& a, const math::Vec3& b) {
  math::CMat3 m;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) m(r, c) = a[r] * b[c];
  }
  return m;
}

math::Vec3 cross(const math::Vec3& a, const math::Vec3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

/// Number of eigenvalues of a real 2x2 matrix with negative real part (as `mesh_jacobian`).
int negative_eigenvalues(const Mat2& m) {
  const double half_trace = 0.5 * (m(0, 0) + m(1, 1));
  const double det = m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0);
  const double disc = half_trace * half_trace - det;
  if (disc < 0.0) return half_trace < 0.0 ? 2 : 0;
  const double root = std::sqrt(disc);
  return static_cast<int>(half_trace - root < 0.0) + static_cast<int>(half_trace + root < 0.0);
}

/// numpy.gradient with edge_order 2 of f at index i of n samples with stride `stride`, spacing h.
double derivative(std::span<const Vec2> f,
                  int comp,
                  std::size_t base,
                  std::size_t stride,
                  std::size_t i,
                  std::size_t n,
                  double h) {
  const auto at = [&](std::size_t j) { return f[base + j * stride][comp]; };
  if (i == 0) return (-1.5 / h) * at(0) + (2.0 / h) * at(1) + (-0.5 / h) * at(2);
  if (i == n - 1) return (0.5 / h) * at(n - 3) + (-2.0 / h) * at(n - 2) + (1.5 / h) * at(n - 1);
  return (at(i + 1) - at(i - 1)) / (2.0 * h);
}

}  // namespace

FresnelCoefficients fresnel(double n1, double n2, double cos_i) noexcept {
  // Byrnes, arXiv:1603.02720v5, Eq. (6), Convention A; cos t from Snell's law (Eq. (3))
  const double ratio = n1 / n2;
  const double sin_t_sq = ratio * ratio * (1.0 - cos_i * cos_i);
  const Complex cos_t = math::principal_sqrt(Complex(1.0 - sin_t_sq, 0.0));
  const Complex a(n1 * cos_i, 0.0);
  const Complex b = n2 * cos_t;
  const Complex c(n2 * cos_i, 0.0);
  const Complex d = n1 * cos_t;
  return {(a - b) / (a + b), (c - d) / (c + d), 2.0 * a / (a + b), 2.0 * a / (c + d), cos_t};
}

Refraction refract(const math::Vec3& k_in, const math::Vec3& normal, double k2) noexcept {
  math::Vec3 n = normal / normal.norm();
  if (k_in.dot(n) < 0.0) n = -n;
  const double kn = k_in.dot(n);
  const double disc = k2 * k2 - k_in.dot(k_in) + kn * kn;
  if (disc < 0.0) return {math::Vec3::Constant(kNaN), true};
  return {k_in + (std::sqrt(disc) - kn) * n, false};
}

FresnelOperator fresnel_operator(const math::Vec3& k_in,
                                 const math::Vec3& normal,
                                 double n1,
                                 double n2) noexcept {
  const math::Vec3 k_hat = k_in / k_in.norm();
  math::Vec3 n = normal / normal.norm();
  if (k_hat.dot(n) < 0.0) n = -n;
  const Refraction refracted = refract(n1 * k_hat, n, n2);
  if (refracted.total_reflection) {
    return {math::Vec3::Constant(kNaN), math::CMat3::Zero(), true};
  }
  const math::Vec3 out_hat = refracted.k_out / refracted.k_out.norm();
  math::Vec3 s = cross(k_hat, n);
  if (s.norm() < 1e-12) {  // normal incidence: any s perpendicular to N (Fieldtracing's choice)
    const math::Vec3 helper =
        std::abs(n[0]) < 0.9 ? math::Vec3(1.0, 0.0, 0.0) : math::Vec3(0.0, 1.0, 0.0);
    s = cross(helper, n);
  }
  s /= s.norm();
  const math::Vec3 p_in = cross(k_hat, s);
  const math::Vec3 p_out = cross(out_hat, s);
  const FresnelCoefficients co = fresnel(n1, n2, k_hat.dot(n));
  return {out_hat, co.t_s * outer(s, s) + co.t_p * outer(p_out, p_in), false};
}

SurfaceTrace trace_surface(const GridlessField& field,
                           double n2,
                           const Sag& sag,
                           const SagGradient& sag_gradient,
                           double z_out,
                           std::size_t newton_steps) {
  validate(field);
  if (field.domain != Domain::Space) {
    throw std::invalid_argument("trace_surface: the field must be in the space domain");
  }
  if (!std::isfinite(n2) || n2 <= 0.0) {
    throw std::invalid_argument("trace_surface: n2 must be finite and > 0");
  }
  if (!std::isfinite(z_out)) throw std::invalid_argument("trace_surface: z_out must be finite");
  if (!sag || !sag_gradient) {
    throw std::invalid_argument("trace_surface: sag and sag_gradient must not be empty");
  }
  if (newton_steps == 0) throw std::invalid_argument("trace_surface: newton_steps must be > 0");
  const double n1 = field.refractive_index;
  const double k0 = 2.0 * std::numbers::pi / (field.wavelength_um * 1e-3);
  const double k1 = n1 * k0;
  const std::size_t n = field.size();
  SurfaceTrace out;
  out.points.assign(n, Vec2::Constant(kNaN));
  out.phase.assign(n, kNaN);
  out.transmitted.assign(n, CVec3::Zero());
  out.direction_in.assign(n, math::Vec3::Constant(kNaN));
  out.direction_out.assign(n, math::Vec3::Constant(kNaN));
  out.cos_in.assign(n, kNaN);
  out.cos_out.assign(n, kNaN);
  out.status = field.status;
  for (std::size_t i = 0; i < n; ++i) {
    const SampleStatus status = field.status[i];
    if (status != SampleStatus::Ok && status != SampleStatus::Caustic) continue;
    const Vec2& g = field.gradient[i];
    const double p_sq = g.squaredNorm();
    if (!(p_sq < k1 * k1)) {
      out.status[i] = std::isfinite(p_sq) ? SampleStatus::Evanescent : SampleStatus::RayLost;
      continue;
    }
    // local plane wave (grad psi, k_z) / k1 (Stamnes, PHYS 261 Part 2, Eq. (0.1.6), (0.1.7))
    const double kz = std::sqrt(k1 * k1 - p_sq);
    const math::Vec3 s_in(g.x() / k1, g.y() / k1, kz / k1);
    const Vec2& rho = field.points[i];
    // intersection t s_z = h(rho + t s_perp) by Newton's method from t_0 = h(rho) / s_z
    double t = sag(rho.x(), rho.y()) / s_in[2];
    for (std::size_t step = 0; step < newton_steps; ++step) {
      const double px = rho.x() + t * s_in[0];
      const double py = rho.y() + t * s_in[1];
      const Vec2 h = sag_gradient(px, py);
      const double f = t * s_in[2] - sag(px, py);
      t -= f / (s_in[2] - h.x() * s_in[0] - h.y() * s_in[1]);
    }
    const double px = rho.x() + t * s_in[0];
    const double py = rho.y() + t * s_in[1];
    const Vec2 h = sag_gradient(px, py);
    if (!std::isfinite(t) || !std::isfinite(px) || !std::isfinite(py) || !h.allFinite()) {
      out.status[i] = SampleStatus::RayLost;  // the surface was missed (no finite intersection)
      continue;
    }
    math::Vec3 normal(-h.x(), -h.y(), 1.0);
    normal /= normal.norm();
    const FresnelOperator op = fresnel_operator(s_in, normal, n1, n2);
    out.direction_in[i] = s_in;
    out.cos_in[i] = s_in.dot(normal);
    if (op.total_reflection) {
      out.status[i] = SampleStatus::TotalReflection;
      continue;
    }
    const math::Vec3& s_out = op.direction;
    const double length_out = (z_out - sag(px, py)) / s_out[2];
    const Vec2 landing(px + length_out * s_out[0], py + length_out * s_out[1]);
    if (!landing.allFinite()) {  // e.g. a ray parallel to the output plane
      out.status[i] = SampleStatus::RayLost;
      out.direction_out[i] = math::Vec3::Constant(kNaN);
      continue;
    }
    out.points[i] = landing;
    out.transmitted[i] = op.t * field.amplitude[i];
    out.phase[i] = field.phase[i] + k0 * (n1 * t + n2 * length_out);
    out.direction_out[i] = s_out;
    out.cos_out[i] = s_out.dot(normal);
  }
  return out;
}

std::vector<Mat2> grid_jacobian(std::span<const Vec2> start,
                                std::span<const Vec2> landing,
                                std::size_t rows,
                                std::size_t cols) {
  if (rows < 3 || cols < 3) {
    throw std::invalid_argument("grid_jacobian: rows and cols must be >= 3");
  }
  if (start.size() != rows * cols || landing.size() != rows * cols) {
    throw std::invalid_argument("grid_jacobian: start and landing must hold rows * cols points");
  }
  const double dx = start[1].x() - start[0].x();
  const double dy = start[cols].y() - start[0].y();
  if (!std::isfinite(dx) || !std::isfinite(dy) || dx == 0.0 || dy == 0.0) {
    throw std::invalid_argument("grid_jacobian: the grid steps must be finite and != 0");
  }
  std::vector<Mat2> jac(rows * cols);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t c = 0; c < cols; ++c) {
      Mat2& m = jac[r * cols + c];
      for (int comp = 0; comp < 2; ++comp) {
        m(comp, 0) = derivative(landing, comp, r * cols, 1, c, cols, dx);
        m(comp, 1) = derivative(landing, comp, c, cols, r, rows, dy);
      }
    }
  }
  return jac;
}

std::vector<CVec3> interface_amplitude(const SurfaceTrace& trace, std::span<const Mat2> jacobian) {
  const std::size_t n = trace.points.size();
  if (jacobian.size() != n) {
    throw std::invalid_argument("interface_amplitude: one Jacobian per ray is needed");
  }
  std::vector<CVec3> out(n, CVec3::Constant(Complex(kNaN, kNaN)));
  for (std::size_t i = 0; i < n; ++i) {
    if (trace.status[i] != SampleStatus::Ok && trace.status[i] != SampleStatus::Caustic) continue;
    const Mat2& m = jacobian[i];
    const double det = m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0);
    const int mu = negative_eigenvalues(m);
    // power n cos gamma |U|^2 dA through the planes and n cos theta |T U|^2 dS through the
    // surface (Byrnes Eq. (17)-(22)); dS = cos gamma_1 dA_1 / cos theta_e, dA_2 = |J| dA_1
    // (docs/quellen.md, row "LPIA an einer Fläche")
    const double ratio = trace.cos_out[i] * trace.direction_in[i][2] /
                         (trace.cos_in[i] * trace.direction_out[i][2] * std::abs(det));
    const Complex factor = std::sqrt(ratio) * std::exp(Complex(0.0, -0.5 * std::numbers::pi * mu));
    out[i] = factor * trace.transmitted[i];
  }
  return out;
}

}  // namespace rtt::field
