// LPIA at one surface (#485; ADR 0059; lpia.hpp).
//
// Reference files (Fieldtracing 26be0ed): fresnel_convention_a (`expected` rel 1e-12, abs 1e-14;
// `reference` R + T = 1 to 1e-14, Byrnes Eq. (21)-(23)) and lpia_sphere_about_focus (`expected`
// rel 1e-11, abs 1e-12 on a 9 x 9 grid with the grid Jacobian; `reference` |U_2| = |t| r_1 / r_2,
// rel 1e-12). Independently (Fieldtracing tests/test_lpia.py, test_lpia_surface.py,
// test_lpia_batch.py): energy, Brewster angle and r_p = -r_s at normal incidence (Byrnes,
// Convention A); a tilted plane wave through a plane is the plane Fresnel operator; a wave
// converging to the centre of a sphere hits it normally, so |U_2| = |t| |U_1| r_1 / r_2 and the
// phase is k0 times the optical path; the grid Jacobian of a diverging wave refracted at a plane
// converges to second order against the closed-form radial map; a plane wave through a sphere on
// the axis has J = (1 - d/f')^2 and mu = 2 behind the focus (Gouy phase -pi).

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "field_reference.hpp"
#include "rtt/field/lpia.hpp"
#include "rtt/field/mesh.hpp"

using rtt::field::CVec3;
using rtt::field::FresnelCoefficients;
using rtt::field::GridlessField;
using rtt::field::Mat2;
using rtt::field::SampleStatus;
using rtt::field::SurfaceTrace;
using rtt::field::Vec2;
using rtt::field::test::Array;
using rtt::field::test::decode_array;
using rtt::field::test::load_field_reference;
using rtt::math::CMat3;
using rtt::math::Vec3;
using C = std::complex<double>;

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kLambdaUm = 0.5;
const double kK0 = 2.0 * kPi / (kLambdaUm * 1e-3);
constexpr double kN1 = 1.0;
constexpr double kN2 = 1.5;

bool close(C a, C b, double rel, double abs) {
  return std::abs(a - b) <= abs + rel * std::abs(b);
}

bool close(double a, double b, double rel, double abs) {
  return std::abs(a - b) <= abs + rel * std::abs(b);
}

Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

/// Regular grid of n x n points in [-half, half]^2, rows y, columns x (numpy meshgrid).
std::vector<Vec2> grid(double half, std::size_t n) {
  std::vector<Vec2> out;
  out.reserve(n * n);
  const double h = 2.0 * half / static_cast<double>(n - 1);
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t c = 0; c < n; ++c) {
      out.emplace_back(-half + h * static_cast<double>(c), -half + h * static_cast<double>(r));
    }
  }
  return out;
}

/// A cloud on z = 0 in medium n1 with the given gradient and phase; amplitude transverse to the
/// rays (k_hat x x_hat, normalised).
GridlessField cloud(const std::vector<Vec2>& pts,
                    const std::vector<Vec2>& gradient,
                    const std::vector<double>& phase,
                    double n1) {
  GridlessField f;
  f.points = pts;
  f.phase = phase;
  f.gradient = gradient;
  f.hessian.assign(pts.size(), Mat2::Zero());
  f.status.assign(pts.size(), SampleStatus::Ok);
  f.wavelength_um = kLambdaUm;
  f.refractive_index = n1;
  const double k1 = n1 * kK0;
  for (const Vec2& g : gradient) {
    const Vec3 s(g.x() / k1, g.y() / k1, std::sqrt(k1 * k1 - g.squaredNorm()) / k1);
    const Vec3 pol = cross(s, Vec3(1.0, 0.0, 0.0)).normalized();
    f.amplitude.emplace_back(C(pol[0]), C(pol[1]), C(pol[2]));
  }
  return f;
}

/// Sphere about (0, 0, z_c) with radius R; sign -1: the part facing the incoming light.
struct Sphere {
  double z_c;
  double radius;
  double sign;
  [[nodiscard]] double sag(double x, double y) const {
    return z_c + sign * std::sqrt(radius * radius - x * x - y * y);
  }
  [[nodiscard]] Vec2 gradient(double x, double y) const {
    const double root = std::sqrt(radius * radius - x * x - y * y);
    return {-sign * x / root, -sign * y / root};
  }
};

SurfaceTrace trace_sphere(const GridlessField& f, const Sphere& s, double z_out) {
  return rtt::field::trace_surface(
      f, kN2, [&s](double x, double y) { return s.sag(x, y); },
      [&s](double x, double y) { return s.gradient(x, y); }, z_out);
}

double det(const Mat2& m) {
  return m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0);
}

/// Largest relative error of the grid Jacobian against the closed-form radial map for a wave
/// diverging from 30 mm before z = 0, refracted at the plane z = 5 into n2, landing on z = 25.
double plane_interface_jacobian_error(std::size_t n) {
  const double r0 = 30.0;
  const double z_s = 5.0;
  const double z_out = 25.0;
  const double k1 = kN1 * kK0;
  const std::vector<Vec2> pts = grid(4.0, n);
  std::vector<Vec2> gradient;
  std::vector<double> phase;
  for (const Vec2& p : pts) {
    const double rr = std::sqrt(p.squaredNorm() + r0 * r0);
    gradient.emplace_back(k1 * p / rr);
    phase.push_back(k1 * (rr - r0));
  }
  const GridlessField f = cloud(pts, gradient, phase, kN1);
  const SurfaceTrace t = rtt::field::trace_surface(
      f, kN2, [z_s](double, double) { return z_s; }, [](double, double) { return Vec2(0, 0); },
      z_out);
  const std::vector<Mat2> jac = rtt::field::grid_jacobian(pts, t.points, n, n);
  double worst = 0.0;
  for (std::size_t i = 0; i < pts.size(); ++i) {
    const double rho = pts[i].norm();
    const double rr = std::sqrt(rho * rho + r0 * r0);
    const double s1 = rho / rr;
    const double c1 = std::sqrt(1.0 - s1 * s1);
    const double s2 = kN1 / kN2 * s1;
    const double c2 = std::sqrt(1.0 - s2 * s2);
    // radial landing point and its derivative (Snell at the plane; Fieldtracing's closed form)
    const double rho2 = rho + z_s * s1 / c1 + (z_out - z_s) * s2 / c2;
    const double d_rho2 =
        1.0 + (z_s / (c1 * c1 * c1) + (z_out - z_s) * (kN1 / kN2) / (c2 * c2 * c2)) * r0 * r0 /
                  (rr * rr * rr);
    const double analytic = rho > 0.0 ? rho2 / rho * d_rho2 : d_rho2 * d_rho2;
    REQUIRE(std::abs(t.points[i].norm() - rho2) < 1e-12);
    worst = std::max(worst, std::abs(det(jac[i]) - analytic) / analytic);
  }
  return worst;
}

}  // namespace

TEST_CASE("fresnel_convention_a: against the reference file and R + T = 1", "[field][lpia]") {
  const auto r = load_field_reference(std::string(RTT_REFERENCE_DIR) +
                                      "/field/fresnel_convention_a.result.json");
  const Array cos_i = decode_array(r.inputs.at("cos_i"), "/inputs/cos_i");
  const auto get = [&](const char* name) {
    return decode_array(r.expected.at(name), std::string("/expected/") + name);
  };
  const Array r_s = get("r_s");
  const Array r_p = get("r_p");
  const Array t_s = get("t_s");
  const Array t_p = get("t_p");
  const Array cos_t = get("cos_t");
  REQUIRE(r.tolerance.rel.has_value());
  REQUIRE(r.tolerance.abs.has_value());
  REQUIRE(r.reference_tolerance.abs.has_value());
  const double rel = r.tolerance.rel.value_or(0.0);
  const double abs = r.tolerance.abs.value_or(0.0);
  const double ref_abs = r.reference_tolerance.abs.value_or(0.0);
  REQUIRE(cos_i.size() == 5);
  for (std::size_t i = 0; i < cos_i.size(); ++i) {
    INFO("cos_i = " << cos_i.real[i]);
    const FresnelCoefficients co = rtt::field::fresnel(kN1, kN2, cos_i.real[i]);
    CHECK(close(co.r_s, r_s.complex[i], rel, abs));
    CHECK(close(co.r_p, r_p.complex[i], rel, abs));
    CHECK(close(co.t_s, t_s.complex[i], rel, abs));
    CHECK(close(co.t_p, t_p.complex[i], rel, abs));
    CHECK(close(co.cos_t, cos_t.complex[i], rel, abs));
    // Byrnes Eq. (21)-(23): T = n2 Re(cos t) / (n1 cos i) |t|^2, R = |r|^2
    const double factor = kN2 * co.cos_t.real() / (kN1 * cos_i.real[i]);
    CHECK(std::abs(std::norm(co.r_s) + factor * std::norm(co.t_s) - 1.0) <= ref_abs);
    CHECK(std::abs(std::norm(co.r_p) + factor * std::norm(co.t_p) - 1.0) <= ref_abs);
  }
  // content guard: 56.31 degrees is close to Brewster's angle atan 1.5 = 56.31 degrees
  CHECK(std::abs(r_p.complex[2]) < 1e-4);
  CHECK(std::abs(r_s.complex[2]) > 0.3);
}

TEST_CASE("fresnel: normal incidence, Brewster and total reflection", "[field][lpia]") {
  const FresnelCoefficients normal = rtt::field::fresnel(kN1, kN2, 1.0);
  CHECK(close(normal.t_s, C(2.0 * kN1 / (kN1 + kN2)), 1e-15, 0.0));
  CHECK(close(normal.t_p, normal.t_s, 1e-15, 0.0));
  CHECK(close(normal.r_p, -normal.r_s, 1e-15, 0.0));  // Convention A
  const double brewster = std::atan(kN2 / kN1);
  CHECK(std::abs(rtt::field::fresnel(kN1, kN2, std::cos(brewster)).r_p) < 1e-12);
  // beyond the critical angle (glass to air): |r| = 1, cos t imaginary
  for (const double ci : {0.3, 0.5}) {
    const FresnelCoefficients co = rtt::field::fresnel(kN2, kN1, ci);
    CHECK(std::abs(std::abs(co.r_s) - 1.0) < 1e-14);
    CHECK(std::abs(std::abs(co.r_p) - 1.0) < 1e-14);
    CHECK(co.cos_t.real() == 0.0);
    CHECK(co.cos_t.imag() > 0.0);
  }
}

TEST_CASE("fresnel_operator: transverse output and Snell's law", "[field][lpia]") {
  const Vec3 k_in(0.0, std::sin(0.6), std::cos(0.6));
  const Vec3 normal(0.1, -0.2, 1.0);
  for (const double flip : {1.0, -2.0}) {  // orientation and length of the normal do not matter
    const rtt::field::FresnelOperator op =
        rtt::field::fresnel_operator(k_in, flip * normal, kN1, kN2);
    REQUIRE_FALSE(op.total_reflection);
    const Vec3 n_hat = normal.normalized();
    for (const Vec3& e0 : {Vec3(1.0, 0.0, 0.0), cross(k_in, Vec3(1.0, 0.0, 0.0))}) {
      const Vec3 e = e0 - k_in * k_in.dot(e0);  // transverse input field
      const CVec3 out = op.t * e.cast<C>();
      CHECK(std::abs(op.direction.cast<C>().dot(out)) < 1e-12);  // transverse output
    }
    CHECK((cross(kN2 * op.direction, n_hat) - cross(kN1 * k_in, n_hat)).norm() < 1e-12);
    CHECK(std::abs(op.direction.norm() - 1.0) < 1e-15);
  }
  // total reflection: NaN direction, zero operator
  const Vec3 steep(0.0, std::sin(1.2), std::cos(1.2));
  const rtt::field::FresnelOperator tir =
      rtt::field::fresnel_operator(steep, Vec3(0.0, 0.0, 1.0), kN2, kN1);
  CHECK(tir.total_reflection);
  CHECK(std::isnan(tir.direction[0]));
  CHECK(tir.t == CMat3::Zero());
  const rtt::field::Refraction refracted =
      rtt::field::refract(kN2 * steep, Vec3(0.0, 0.0, 1.0), kN1);
  CHECK(refracted.total_reflection);
  CHECK(std::isnan(refracted.k_out[2]));
  // normal incidence: s is x_hat x N, so an x-polarised field stays along x with t_s
  const rtt::field::FresnelOperator straight =
      rtt::field::fresnel_operator(Vec3(0.0, 0.0, 1.0), Vec3(0.0, 0.0, -1.0), kN1, kN2);
  const CVec3 ex = straight.t * CVec3(1.0, 0.0, 0.0);
  CHECK(close(ex[0], C(2.0 / 2.5), 1e-15, 0.0));
  CHECK(std::abs(ex[1]) < 1e-15);
  CHECK(std::abs(ex[2]) < 1e-15);
}

TEST_CASE("lpia_sphere_about_focus: against the reference file", "[field][lpia]") {
  const auto r = load_field_reference(std::string(RTT_REFERENCE_DIR) +
                                      "/field/lpia_sphere_about_focus.result.json");
  const Array start = decode_array(r.inputs.at("start_mm"), "/inputs/start_mm");
  const Array amplitude = decode_array(r.inputs.at("amplitude"), "/inputs/amplitude");
  const Array phase = decode_array(r.inputs.at("phase"), "/inputs/phase");
  const Array gradient = decode_array(r.inputs.at("gradient_per_mm"), "/inputs/gradient_per_mm");
  const Array landing = decode_array(r.expected.at("landing_mm"), "/expected/landing_mm");
  const Array out_phase = decode_array(r.expected.at("phase"), "/expected/phase");
  const Array out_amp = decode_array(r.expected.at("amplitude"), "/expected/amplitude");
  const Array abs_amp = decode_array(r.reference.at("abs_amplitude"), "/reference/abs_amplitude");
  REQUIRE(start.shape == std::vector<std::size_t>{9, 9, 2});
  const double z_c = r.parameters.at("z_c_mm").get<double>();
  const double radius = r.parameters.at("radius_mm").get<double>();
  const double z_out = r.parameters.at("z_out_mm").get<double>();
  // the indices of the file; the wavelength 0.5 um is not in it (Fieldtracing
  // tools/reference_cases.py: K = wavenumber(0.5))
  REQUIRE(r.parameters.at("n1").get<double>() == kN1);
  REQUIRE(r.parameters.at("n2").get<double>() == kN2);
  REQUIRE(r.tolerance.rel.has_value());
  REQUIRE(r.tolerance.abs.has_value());
  REQUIRE(r.reference_tolerance.rel.has_value());
  const double rel = r.tolerance.rel.value_or(0.0);
  const double abs = r.tolerance.abs.value_or(0.0);
  const double ref_rel = r.reference_tolerance.rel.value_or(0.0);
  GridlessField f;
  f.wavelength_um = kLambdaUm;
  f.refractive_index = kN1;
  for (std::size_t i = 0; i < 81; ++i) {
    f.points.emplace_back(start.real[2 * i], start.real[2 * i + 1]);
    f.gradient.emplace_back(gradient.real[2 * i], gradient.real[2 * i + 1]);
    f.phase.push_back(phase.real[i]);
    f.hessian.emplace_back(Mat2::Zero());
    f.amplitude.emplace_back(amplitude.complex[3 * i], amplitude.complex[3 * i + 1],
                             amplitude.complex[3 * i + 2]);
    f.status.push_back(SampleStatus::Ok);
  }
  const SurfaceTrace t = trace_sphere(f, {z_c, radius, -1.0}, z_out);
  const std::vector<CVec3> u =
      rtt::field::interface_amplitude(t, rtt::field::grid_jacobian(f.points, t.points, 9, 9));
  for (std::size_t i = 0; i < 81; ++i) {
    INFO("ray " << i);
    CHECK(t.status[i] == SampleStatus::Ok);
    CHECK(close(t.points[i].x(), landing.real[2 * i], rel, abs));
    CHECK(close(t.points[i].y(), landing.real[2 * i + 1], rel, abs));
    CHECK(close(t.phase[i], out_phase.real[i], rel, abs));
    for (int c = 0; c < 3; ++c) {
      CHECK(close(u[i][c], out_amp.complex[3 * i + static_cast<std::size_t>(c)], rel, abs));
    }
    CHECK(std::abs(u[i].norm() - abs_amp.real[i]) <= ref_rel * abs_amp.real[i]);
  }
  // content guard: the rays converge (the landing grid is smaller) and the amplitude grows
  CHECK(std::abs(landing.real[0]) < 3.0);
  CHECK(abs_amp.real[0] > abs_amp.real[40]);
}

TEST_CASE("trace_surface: a tilted plane wave through a plane is the Fresnel operator",
          "[field][lpia]") {
  const std::vector<Vec2> pts = grid(1.0, 21);
  const double alpha = 0.4;
  const double beta = 0.7;
  const Vec3 dir(std::sin(alpha) * std::cos(beta), std::sin(alpha) * std::sin(beta),
                 std::cos(alpha));
  const double k1 = kN1 * kK0;
  const Vec2 g(k1 * dir[0], k1 * dir[1]);
  const Vec3 u = cross(dir, Vec3(0.0, 0.0, 1.0)).normalized();
  GridlessField f =
      cloud(pts, std::vector<Vec2>(pts.size(), g), std::vector<double>(pts.size()), kN1);
  for (std::size_t i = 0; i < pts.size(); ++i) {
    f.phase[i] = pts[i].dot(g);
    f.amplitude[i] = u.cast<C>();
  }
  const SurfaceTrace t = rtt::field::trace_surface(
      f, kN2, [](double, double) { return 5.0; }, [](double, double) { return Vec2(0, 0); }, 12.0);
  const std::vector<Mat2> jac = rtt::field::grid_jacobian(pts, t.points, 21, 21);
  const std::vector<CVec3> out = rtt::field::interface_amplitude(t, jac);
  const rtt::field::FresnelOperator op =
      rtt::field::fresnel_operator(dir, Vec3(0.0, 0.0, 1.0), kN1, kN2);
  const CVec3 expected = op.t * u.cast<C>();
  for (std::size_t i = 0; i < pts.size(); ++i) {
    INFO("ray " << i);
    CHECK(std::abs(det(jac[i]) - 1.0) < 1e-12);
    CHECK((out[i] - expected).norm() < 1e-12);
    CHECK(std::abs(t.direction_out[i].cast<C>().dot(out[i])) < 1e-12);  // transverse
  }
}

TEST_CASE("trace_surface: a sphere about the focus is hit normally", "[field][lpia]") {
  const double z_c = 30.0;
  const double radius = 20.0;
  const double z_out = 20.0;
  const double k1 = kN1 * kK0;
  const std::vector<Vec2> pts = grid(3.0, 41);
  std::vector<Vec2> gradient;
  std::vector<double> phase;
  for (const Vec2& p : pts) {
    const double r1 = std::sqrt(p.squaredNorm() + z_c * z_c);
    gradient.emplace_back(-k1 * p / r1);
    phase.push_back(-k1 * (r1 - z_c));
  }
  const GridlessField f = cloud(pts, gradient, phase, kN1);
  const SurfaceTrace t = trace_sphere(f, {z_c, radius, -1.0}, z_out);
  const std::vector<CVec3> out =
      rtt::field::interface_amplitude(t, rtt::field::grid_jacobian(pts, t.points, 41, 41));
  const double t_normal = 2.0 * kN1 / (kN1 + kN2);
  double amp_err = 0.0;
  double phase_err = 0.0;
  double phase_max = 0.0;
  for (std::size_t i = 0; i < pts.size(); ++i) {
    const double r1 = std::sqrt(pts[i].squaredNorm() + z_c * z_c);
    const double r2 = std::sqrt(t.points[i].squaredNorm() + (z_c - z_out) * (z_c - z_out));
    const double expected = t_normal * r1 / r2;
    amp_err = std::max(amp_err, std::abs(out[i].norm() - expected) / expected);
    const double path = phase[i] + kK0 * (kN1 * (r1 - radius) + kN2 * (radius - r2));
    phase_err = std::max(phase_err, std::abs(t.phase[i] - path));
    phase_max = std::max(phase_max, std::abs(path));
  }
  CHECK(amp_err < 1e-12);
  CHECK(phase_err < 1e-8 * phase_max);
  // the same with the Jacobian of mesh.hpp on the cloud (any arrangement; O(h^2) fit)
  const rtt::field::CloudJacobian cloud_jac = rtt::field::mesh_jacobian(pts, t.points);
  const std::vector<CVec3> from_mesh = rtt::field::interface_amplitude(t, cloud_jac.matrix);
  double mesh_err = 0.0;
  for (std::size_t i = 0; i < pts.size(); ++i) {
    mesh_err = std::max(mesh_err, (from_mesh[i] - out[i]).norm() / out[i].norm());
  }
  INFO("mesh against grid Jacobian " << mesh_err);
  CHECK(mesh_err < 1e-6);
}

TEST_CASE("grid_jacobian converges to second order", "[field][lpia]") {
  const double coarse = plane_interface_jacobian_error(41);
  const double fine = plane_interface_jacobian_error(81);
  INFO("errors " << coarse << ", " << fine);
  CHECK(coarse < 1e-3);
  CHECK(coarse / fine > 3.0);
  CHECK(coarse / fine < 5.0);
}

TEST_CASE("interface_amplitude: plane wave through a sphere on the axis", "[field][lpia]") {
  // paraxial image focal length f' = n2 R / (n2 - n1) behind the vertex; on the axis U_2 = t
  // exp(-i pi mu / 2) / |1 - d / f'|, J = (1 - d / f')^2, mu = 2 behind the focus
  const double radius = 20.0;
  const double z_v = 5.0;
  const double f_image = kN2 * radius / (kN2 - kN1);
  const std::vector<Vec2> pts = grid(0.2, 21);
  GridlessField f = cloud(pts, std::vector<Vec2>(pts.size(), Vec2::Zero()),
                          std::vector<double>(pts.size(), 0.0), kN1);
  for (CVec3& u : f.amplitude) u = CVec3(C(1.0), C(0.0), C(0.0));
  const C t_normal(2.0 * kN1 / (kN1 + kN2), 0.0);
  for (const auto& [d, mu] :
       {std::pair{10.0, 0}, std::pair{30.0, 0}, std::pair{50.0, 0}, std::pair{90.0, 2}}) {
    INFO("d = " << d);
    const SurfaceTrace t = trace_sphere(f, {z_v + radius, radius, -1.0}, z_v + d);
    const std::vector<Mat2> jac = rtt::field::grid_jacobian(pts, t.points, 21, 21);
    const std::vector<CVec3> out = rtt::field::interface_amplitude(t, jac);
    const double scale = 1.0 - d / f_image;
    const C expected = t_normal * std::exp(C(0.0, -0.5 * kPi * mu)) / std::abs(scale);
    const std::size_t centre = 10 * 21 + 10;
    CHECK(std::abs(det(jac[centre]) - scale * scale) < 1e-5);
    CHECK(std::abs(out[centre][0] - expected) < 1e-5 * std::abs(expected));
  }
}

TEST_CASE("trace_surface: totally reflected rays are a status", "[field][lpia]") {
  // tilted plane wave in glass hitting a plane: 50 degrees > critical angle 41.8 degrees
  const double k1 = kN2 * kK0;
  const std::vector<Vec2> pts = grid(1.0, 5);
  std::vector<Vec2> gradient;
  for (std::size_t i = 0; i < pts.size(); ++i) {
    const double angle = i < 15 ? 50.0 : 20.0;  // first three rows totally reflected
    gradient.emplace_back(k1 * std::sin(angle * kPi / 180.0), 0.0);
  }
  GridlessField f = cloud(pts, gradient, std::vector<double>(pts.size(), 0.0), kN2);
  for (CVec3& u : f.amplitude) u = CVec3(C(0.0), C(1.0), C(0.0));  // s-polarised
  f.status[24] = SampleStatus::RayLost;
  const SurfaceTrace t = rtt::field::trace_surface(
      f, kN1, [](double, double) { return 2.0; }, [](double, double) { return Vec2(0, 0); }, 5.0);
  const C t_s = rtt::field::fresnel(kN2, kN1, std::cos(20.0 * kPi / 180.0)).t_s;
  for (std::size_t i = 0; i < 24; ++i) {
    INFO("ray " << i);
    if (i < 15) {
      CHECK(t.status[i] == SampleStatus::TotalReflection);
      CHECK(t.transmitted[i] == CVec3::Zero());
      CHECK(std::isnan(t.points[i].x()));
    } else {
      CHECK(t.status[i] == SampleStatus::Ok);
      CHECK(close(t.transmitted[i][1], t_s, 1e-12, 0.0));
    }
  }
  CHECK(t.status[24] == SampleStatus::RayLost);
  CHECK(std::isnan(t.phase[24]));
  // a ray that misses the surface (a sphere of radius 1 under a cloud reaching 1.5 mm) is lost
  GridlessField wide =
      cloud(grid(1.5, 3), std::vector<Vec2>(9, Vec2::Zero()), std::vector<double>(9, 0.0), kN1);
  wide.gradient[0] = Vec2(std::numeric_limits<double>::infinity(), 0.0);
  const Sphere small{3.0, 1.0, -1.0};
  const SurfaceTrace missed = trace_sphere(wide, small, 5.0);
  CHECK(missed.status[0] == SampleStatus::RayLost);  // gradient not finite
  CHECK(missed.status[1] == SampleStatus::RayLost);  // (0, -1.5): outside the sphere
  CHECK(std::isnan(missed.points[1].x()));
  CHECK(missed.transmitted[1] == CVec3::Zero());
  CHECK(missed.status[4] == SampleStatus::Ok);  // the centre hits
  const std::vector<CVec3> out =
      rtt::field::interface_amplitude(t, std::vector<Mat2>(pts.size(), Mat2::Identity()));
  CHECK(std::isnan(out[0][0].real()));
  CHECK(std::isfinite(out[20][1].real()));
}

TEST_CASE("lpia functions reject bad input", "[field][lpia]") {
  const std::vector<Vec2> pts = grid(1.0, 3);
  const GridlessField f =
      cloud(pts, std::vector<Vec2>(9, Vec2::Zero()), std::vector<double>(9, 0.0), kN1);
  const rtt::field::Sag plane = [](double, double) { return 1.0; };
  const rtt::field::SagGradient flat = [](double, double) { return Vec2(0, 0); };
  CHECK_THROWS_AS(rtt::field::trace_surface(f, 0.0, plane, flat, 2.0), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::trace_surface(f, kN2, {}, flat, 2.0), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::trace_surface(f, kN2, plane, flat, 2.0, 0), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::trace_surface(f, kN2, plane, flat, std::nan("")),
                  std::invalid_argument);
  GridlessField freq = f;
  freq.domain = rtt::field::Domain::Frequency;
  CHECK_THROWS_AS(rtt::field::trace_surface(freq, kN2, plane, flat, 2.0), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::grid_jacobian(pts, pts, 3, 2), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::grid_jacobian(pts, std::vector<Vec2>(8), 3, 3),
                  std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::grid_jacobian(std::vector<Vec2>(9, Vec2::Zero()), pts, 3, 3),
                  std::invalid_argument);
  const SurfaceTrace t = rtt::field::trace_surface(f, kN2, plane, flat, 2.0);
  CHECK_THROWS_AS(rtt::field::interface_amplitude(t, std::vector<Mat2>(8)), std::invalid_argument);
}
