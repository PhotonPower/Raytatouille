#include "rtt/field/rays.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cloud.hpp"
#include "rtt/diagnostics/codes.hpp"
#include "rtt/field/focus.hpp"
#include "rtt/paraxial/paraxial.hpp"
#include "rtt/trace/sequential.hpp"

namespace rtt::field {

namespace {

using math::CMat3;
using math::Complex;
using math::Vec3;
using trace::RayStatus;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kPlaneWaveTolerance = 1e-9;  // |k_in - k_0| of a plane input wave
constexpr double kTransverseFloor = 1e-12;    // |jones_perp| / |jones| below: none

bool positive_finite(double x) noexcept {
  return std::isfinite(x) && x > 0.0;
}

Vec3 position(const trace::RayBatch& rays, std::size_t i) {
  return {rays.pos_x()[i], rays.pos_y()[i], rays.pos_z()[i]};
}

Vec3 direction(const trace::RayBatch& rays, std::size_t i) {
  return {rays.dir_x()[i], rays.dir_y()[i], rays.dir_z()[i]};
}

// exp(-i pi mu / 2) exactly: 1, -i, -1, i for mu mod 4 = 0, 1, 2, 3.
Complex maslov_phase(int mu) noexcept {
  static constexpr std::array<Complex, 4> kPhase{Complex{1.0, 0.0}, Complex{0.0, -1.0},
                                                 Complex{-1.0, 0.0}, Complex{0.0, 1.0}};
  return kPhase[static_cast<std::size_t>(((mu % 4) + 4) % 4)];
}

// Status of a ray that did not arrive (maintainer's decision on #467).
SampleStatus lost_status(RayStatus s) noexcept {
  switch (s) {
    case RayStatus::Vignetted:
    case RayStatus::Absorbed:
      return SampleStatus::OutsideStop;
    case RayStatus::Tir:
      return SampleStatus::TotalReflection;
    case RayStatus::Evanescent:
      return SampleStatus::Evanescent;
    case RayStatus::Alive:
    case RayStatus::Missed:
    case RayStatus::NoConvergence:
    case RayStatus::EventImpossible:
      break;
  }
  return SampleStatus::RayLost;
}

// Orthonormal (e_1, e_2) of the plane perpendicular to the unit normal: e_1 = x projected (y if
// the normal is within 0.9 of x), e_2 = normal x e_1 (Fieldtracing rtt_bridge._plane_basis).
std::array<Vec3, 2> plane_basis(const Vec3& normal) {
  const Vec3 seed = std::abs(normal.x()) < 0.9 ? Vec3::UnitX() : Vec3::UnitY();
  const Vec3 e1 = (seed - normal * seed.dot(normal)).normalized();
  return {e1, normal.cross(e1)};
}

// Inverse of a 2x2 matrix by the adjugate (Eigen's inverse trips GCC 13 -Wnull-dereference).
Mat2 inverse2(const Mat2& m, double det) {
  Mat2 inv;
  inv << m(1, 1) / det, -m(0, 1) / det, -m(1, 0) / det, m(0, 0) / det;
  return inv;
}

}  // namespace

CMat3 transverse_prt(const CMat3& prt, const Vec3& direction_out) noexcept {
  const math::Mat3 projector = math::Mat3::Identity() - direction_out * direction_out.transpose();
  return projector.cast<Complex>() * prt;
}

double absorption_factor(const CMat3& prt, double weight, const Vec3& direction_out) noexcept {
  const double norm = 0.5 * transverse_prt(prt, direction_out).squaredNorm();
  return norm > 0.0 ? weight / norm : 0.0;
}

CMat3 field_operator(const FieldOperatorInput& ray) {
  if (!positive_finite(ray.n_in) || !positive_finite(ray.n_out)) {
    throw std::invalid_argument("field_operator: n_in and n_out must be finite and > 0");
  }
  if (std::isnan(ray.area_ratio)) {
    throw std::invalid_argument("field_operator: area_ratio is NaN");
  }
  const CMat3 p_t = transverse_prt(ray.prt, ray.direction_out);
  const double s = absorption_factor(ray.prt, ray.weight, ray.direction_out);
  const double cos_in = std::abs(ray.direction_in.dot(ray.normal_in));
  const double cos_out = std::abs(ray.direction_out.dot(ray.normal_out));
  const double scale =
      std::sqrt(s * ray.n_in * cos_in / (ray.n_out * cos_out * std::abs(ray.area_ratio)));
  return (scale * maslov_phase(ray.maslov)) * p_t;
}

RayField field_from_rays(const trace::RayBatch& start,
                         const trace::RayBatch& end,
                         const RayFieldOptions& options) {
  const std::size_t n = end.size();
  if (start.size() != n) {
    throw std::invalid_argument("field_from_rays: start and end batches differ in size");
  }
  if (!positive_finite(options.wavelength_um) || !positive_finite(options.n_in) ||
      !positive_finite(options.n_out)) {
    throw std::invalid_argument(
        "field_from_rays: wavelength_um, n_in and n_out must be finite and > 0");
  }
  if (!std::isfinite(options.z_plane) || !std::isfinite(options.amplitude_in)) {
    throw std::invalid_argument("field_from_rays: z_plane and amplitude_in must be finite");
  }

  RayField out;
  GridlessField& f = out.field;
  f.wavelength_um = options.wavelength_um;
  f.refractive_index = options.n_out;
  f.domain = Domain::Space;
  f.points.assign(n, Vec2::Constant(kNaN));
  f.phase.assign(n, kNaN);
  f.gradient.assign(n, Vec2::Constant(kNaN));
  f.hessian.assign(n, Mat2::Constant(kNaN));
  f.amplitude.assign(n, CVec3::Constant(Complex{kNaN, kNaN}));
  f.status.assign(n, SampleStatus::Ok);

  // Rays that arrive: alive, weight > 0 and not parallel to the plane.
  std::vector<double> extension;  // t in mm, per meshed ray
  for (std::size_t i = 0; i < n; ++i) {
    const RayStatus s = end.status()[i];
    if (s != RayStatus::Alive) {
      f.status[i] = lost_status(s);
      continue;
    }
    if (!(end.weight()[i] > 0.0)) {
      f.status[i] = SampleStatus::OutsideStop;
      continue;
    }
    const double kz = end.dir_z()[i];
    const double t = (options.z_plane - end.pos_z()[i]) / kz;
    if (!std::isfinite(t)) {
      f.status[i] = SampleStatus::RayLost;
      continue;
    }
    out.meshed.push_back(i);
    extension.push_back(t);
  }
  const std::size_t m = out.meshed.size();

  // Plane input wave: the common start direction is the normal of the wavefront plane.
  Vec3 normal = Vec3::Zero();
  for (const std::size_t i : out.meshed) normal += direction(start, i);
  normal.normalize();
  for (const std::size_t i : out.meshed) {
    if ((direction(start, i) - normal).norm() > kPlaneWaveTolerance) {
      throw std::invalid_argument(
          "field_from_rays: the start directions differ (not a plane input wave)");
    }
  }
  CVec3 pol = options.jones - normal.cast<Complex>() * normal.cast<Complex>().dot(options.jones);
  const double pol_norm = pol.norm();
  if (!(pol_norm > kTransverseFloor * options.jones.norm()) || !std::isfinite(pol_norm)) {
    throw std::invalid_argument("field_from_rays: jones has no part perpendicular to k_0");
  }
  pol /= pol_norm;

  // Start points in the wavefront plane, landing points on z = z_plane.
  const std::array<Vec3, 2> basis = plane_basis(normal);
  std::vector<Vec2> start_2d(m);
  std::vector<Vec2> landing(m);
  for (std::size_t j = 0; j < m; ++j) {
    const std::size_t i = out.meshed[j];
    const Vec3 p = position(start, i);
    start_2d[j] = Vec2(p.dot(basis[0]), p.dot(basis[1]));
    const Vec3 q = position(end, i) + extension[j] * direction(end, i);
    landing[j] = Vec2(q.x(), q.y());
  }
  out.jacobian = mesh_jacobian(start_2d, landing, options.mesh);
  const CloudJacobian& cloud = out.jacobian;

  const double k0 = 2.0 * std::numbers::pi / (options.wavelength_um * 1e-3);
  std::vector<double> gradient(2 * m);
  for (std::size_t j = 0; j < m; ++j) {
    const std::size_t i = out.meshed[j];
    gradient[2 * j] = k0 * options.n_out * end.dir_x()[i];
    gradient[2 * j + 1] = k0 * options.n_out * end.dir_y()[i];
  }
  const Derivatives d_grad = fit_derivatives(start_2d, gradient, 2, cloud.triangles);

  for (std::size_t j = 0; j < m; ++j) {
    const std::size_t i = out.meshed[j];
    const Vec3 k_out = direction(end, i);
    f.points[i] = landing[j];
    f.phase[i] = k0 * (end.opl()[i] + options.n_out * extension[j]);
    f.gradient[i] = Vec2(gradient[2 * j], gradient[2 * j + 1]);
    if (cloud.valid[j] == 0U) {
      f.status[i] = SampleStatus::MeshUndetermined;
      continue;
    }
    if (cloud.caustic[j] != 0U) f.status[i] = SampleStatus::Caustic;
    FieldOperatorInput ray;
    ray.prt = end.prt_matrix(i);
    ray.weight = end.weight()[i];
    ray.direction_in = direction(start, i);
    ray.direction_out = k_out;
    ray.n_in = options.n_in;
    ray.n_out = options.n_out;
    ray.area_ratio = cloud.determinant[j];
    ray.maslov = cloud.maslov[j];
    ray.normal_in = normal;
    f.amplitude[i] = options.amplitude_in * (field_operator(ray) * pol);
    const double det = cloud.determinant[j];
    if (d_grad.valid[j] != 0U && det != 0.0) {
      Mat2 dg;  // d grad psi / d rho_1, rows: component, columns: derivative
      for (std::size_t c = 0; c < 2; ++c) {
        for (std::size_t r = 0; r < 2; ++r) {
          dg(static_cast<Eigen::Index>(c), static_cast<Eigen::Index>(r)) =
              d_grad.gradient[(j * 2 + c) * 2 + r];
        }
      }
      f.hessian[i] = dg * inverse2(cloud.matrix[j], det);
    }
  }
  return out;
}

namespace {

// p p^T, written out: GCC 13 with Eigen 5.0.1 and -O3 reports -Wnull-dereference in the
// product of a vector and its transpose (#366).
Mat2 outer(const Vec2& p) {
  Mat2 m;
  m << p.x() * p.x(), p.x() * p.y(), p.x() * p.y(), p.y() * p.y();
  return m;
}

std::string path_pointer(compile::PathId path) {
  return "/paths/" + std::to_string(path.index);
}

}  // namespace

RayField trace_field(const compile::CompiledSystem& system,
                     compile::PathId path,
                     const trace::PupilSampling& sampling,
                     double z_plane,
                     const TraceFieldOptions& options) {
  const std::uint16_t wl = system.reference_wavelength();
  const std::array<std::uint16_t, 1> fields{options.field};
  trace::RayBatch rays = trace::make_rays(system, path, fields, wl, sampling);
  const trace::RayBatch start = rays;
  static_cast<void>(trace::SequentialTracer{}.trace(system, path, rays));
  const paraxial::FirstOrder first = paraxial::first_order(system, path, wl);
  RayFieldOptions o;
  o.wavelength_um = system.wavelengths_um()[wl];
  o.n_in = first.object_index;
  o.n_out = first.image_index;
  o.z_plane = z_plane;
  if (options.jones) o.jones = *options.jones;
  o.mesh = options.mesh;
  RayField out = field_from_rays(start, rays, o);
  // A reflection may flip the image or turn it by 180 degrees without a caustic; the Maslov count
  // takes that for caustics (decision on #467): mark the path.
  const auto& events = system.path(path).events;
  std::size_t reflections = 0;
  for (const compile::CompiledEvent& e : events) {
    if (e.kind == model::EventKind::Reflect) ++reflections;
  }
  if (reflections > 0) {
    constexpr diagnostics::DiagnosticCode kCode = "field.maslov_mirrors";
    out.warnings.push_back(
        {kCode.severity(), path_pointer(path),
         std::to_string(reflections) +
             " reflection(s) on the path: the Maslov count may give the field a constant wrong "
             "phase factor (-i, -1 or i); intensities are right",
         std::string(kCode.str())});
  }
  return out;
}

DebyePsf debye_psf(const compile::CompiledSystem& system,
                   compile::PathId path,
                   double exit_z,
                   const DebyePsfOptions& options) {
  if (options.rings < 1) throw std::invalid_argument("debye_psf: rings must be >= 1");
  if (!std::isfinite(exit_z)) throw std::invalid_argument("debye_psf: exit_z must be finite");
  const std::uint16_t wl = system.reference_wavelength();
  const std::array<std::uint16_t, 1> fields{0};
  // image plane: where the chief ray meets the image surface
  trace::RayBatch chief = trace::make_rays(system, path, fields, wl, trace::SinglePupilPoint{});
  static_cast<void>(trace::SequentialTracer{}.trace(system, path, chief));
  if (chief.size() != 1 || chief.status()[0] != trace::RayStatus::Alive) {
    throw std::invalid_argument("debye_psf: the chief ray does not arrive");
  }
  DebyePsf out;
  out.z_image = chief.pos_z()[0];
  out.exit_z = exit_z;
  const double f = out.z_image - exit_z;
  if (!(f > 0.0)) {
    throw std::invalid_argument(
        "debye_psf: the exit plane must lie before the image plane (z_image - exit_z > 0; image "
        "space must run towards +z)");
  }
  TraceFieldOptions t;
  t.field = 0;
  t.jones = options.jones;
  t.mesh = options.mesh;
  const RayField exit = trace_field(system, path, trace::HexapolarPupil{options.rings}, exit_z, t);
  const GridlessField& g = exit.field;
  // the rim of the samples that carry a field sets the k-disc
  double a = 0.0;
  for (std::size_t i = 0; i < g.size(); ++i) {
    if (detail::usable_sample(g, i)) a = std::max(a, g.points[i].norm());
  }
  out.sin_max = a / std::hypot(a, f);
  DebyeOptions d;
  d.n = options.n;
  d.pad = options.pad;
  DebyeField focal = debye(g, f, out.sin_max, d);
  // the same samples with the exact spherical phase: the PSF without aberration
  GridlessField sphere = g;
  const double k = 2.0 * std::numbers::pi * g.refractive_index / (g.wavelength_um * 1e-3);
  for (std::size_t i = 0; i < sphere.size(); ++i) {
    const Vec2& p = sphere.points[i];
    const double r = std::sqrt(f * f + p.squaredNorm());
    sphere.phase[i] = -k * (r - f);
    sphere.gradient[i] = -k * p / r;
    sphere.hessian[i] = -k * (Mat2::Identity() / r - outer(p) / (r * r * r));
  }
  const DebyeField perfect = debye(sphere, f, out.sin_max, d);
  const std::size_t c = focal.field.n / 2;
  const double ideal = perfect.field.values[c * perfect.field.n + c].squaredNorm();
  out.strehl = focal.field.values[c * focal.field.n + c].squaredNorm() / ideal;
  out.fresnel_number = focal.fresnel_number;
  out.field = std::move(focal.field);
  out.warnings = exit.warnings;
  for (const model::Diagnostic& w : focal.warnings) {
    out.warnings.push_back(w);
    out.warnings.back().location = path_pointer(path);
  }
  return out;
}

}  // namespace rtt::field
