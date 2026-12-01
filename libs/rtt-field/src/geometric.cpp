#include "rtt/field/geometric.hpp"

#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace rtt::field {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/// p p^T, written out: GCC 13 at -O3 reports -Wnull-dereference in Eigen's vectorised product of
/// a transpose (#366).
Mat2 outer(const Vec2& p) {
  return Mat2{{p.x() * p.x(), p.x() * p.y()}, {p.y() * p.x(), p.y() * p.y()}};
}

/// Number of eigenvalues of a real 2x2 matrix with negative real part (as `mesh_jacobian`).
int negative_eigenvalues(const Mat2& m) {
  const double half_trace = 0.5 * (m(0, 0) + m(1, 1));
  const double det = m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0);
  const double disc = half_trace * half_trace - det;
  if (disc < 0.0) return half_trace < 0.0 ? 2 : 0;  // complex pair, real part half_trace
  const double root = std::sqrt(disc);
  return static_cast<int>(half_trace - root < 0.0) + static_cast<int>(half_trace + root < 0.0);
}

void clear_sample(GridlessField& f, std::size_t i) {
  f.points[i] = Vec2::Constant(kNaN);
  f.phase[i] = kNaN;
  f.gradient[i] = Vec2::Constant(kNaN);
  f.hessian[i] = Mat2::Constant(kNaN);
  f.amplitude[i] = CVec3::Constant(Complex(kNaN, kNaN));
}

}  // namespace

GeometricResult propagate(const GridlessField& field,
                          double distance_mm,
                          const GeometricOptions& options) {
  validate(field);
  if (field.domain != Domain::Space) {
    throw std::invalid_argument("propagate: the field must be in the space domain");
  }
  if (!std::isfinite(distance_mm)) {
    throw std::invalid_argument("propagate: distance_mm must be finite");
  }
  if (!std::isfinite(options.caustic_threshold) || options.caustic_threshold < 0.0) {
    throw std::invalid_argument("propagate: caustic_threshold must be finite and >= 0");
  }
  const double k = 2.0 * std::numbers::pi * field.refractive_index / (field.wavelength_um * 1e-3);
  const double d = distance_mm;
  const std::size_t n = field.size();
  GeometricResult out;
  out.field = field;
  out.jacobian.assign(n, kNaN);
  out.maslov.assign(n, 0);
  for (std::size_t i = 0; i < n; ++i) {
    const SampleStatus status = field.status[i];
    if (status != SampleStatus::Ok && status != SampleStatus::Caustic) {
      clear_sample(out.field, i);
      continue;
    }
    const Vec2& g = field.gradient[i];
    const double p_sq = g.squaredNorm();
    if (!(p_sq < k * k)) {  // also NaN and inf
      out.field.status[i] = std::isfinite(p_sq) ? SampleStatus::Evanescent : status;
      clear_sample(out.field, i);
      continue;
    }
    // docs/quellen.md, row "Landepunkt und Jacobi-Matrix": rho_2 = rho_1 + d g / k_z,
    // M = I + d (I / k_z + g g^T / k_z^3) H
    const double kz = std::sqrt(k * k - p_sq);
    const Mat2 dir_jac = Mat2::Identity() / kz + outer(g) / (kz * kz * kz);
    const Mat2 mapping = Mat2::Identity() + d * (dir_jac * field.hessian[i]);
    const double jac = mapping(0, 0) * mapping(1, 1) - mapping(0, 1) * mapping(1, 0);
    const int mu = negative_eigenvalues(mapping);
    out.field.points[i] = field.points[i] + d * g / kz;
    // k r with r = d k / k_z the path length along the ray
    out.field.phase[i] = field.phase[i] + k * k * d / kz;
    // U_2 = U_1 / sqrt|J| exp(-i pi mu / 2) (docs/quellen.md, row "Maslov-Index und
    // Phasenfaktor")
    const Complex factor =
        std::exp(Complex(0.0, -0.5 * std::numbers::pi * mu)) / std::sqrt(std::abs(jac));
    out.field.amplitude[i] = field.amplitude[i] * factor;
    // grad psi is conserved along the ray, so H_2 = H_1 M^-1
    const Mat2 inverse =
        Mat2{{mapping(1, 1), -mapping(0, 1)}, {-mapping(1, 0), mapping(0, 0)}} / jac;
    out.field.hessian[i] = field.hessian[i] * inverse;
    out.jacobian[i] = jac;
    out.maslov[i] = mu;
    if (status == SampleStatus::Ok && !(std::abs(jac) >= options.caustic_threshold)) {
      out.field.status[i] = SampleStatus::Caustic;
    }
  }
  return out;
}

}  // namespace rtt::field
