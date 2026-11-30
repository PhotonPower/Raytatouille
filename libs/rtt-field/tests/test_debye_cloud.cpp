// Debye integral from a cloud on the exit plane (#468; focus.hpp `debye`; Fieldtracing
// `chain.debye`, tests test_aplanatic.py and test_debye.py, issues #79 and #85 there).
//
// References independent of the cloud path:
// - Richards-Wolf (`richards_wolf`, itself checked against richards_wolf_focus) for the cloud of
//   an aplanatic lens;
// - the power through the pupil, midpoint quadrature of cos theta over the exact pupil shape
//   (|E|^2 integrated over the focal plane equals \int |U|^2 cos theta dA for the Debye integral);
// - the Rayleigh-Sommerfeld integral at the focus (rayleigh_sommerfeld_kernel, #465);
// - on the axis, Debye against Rayleigh-Sommerfeld deviates like c / N_F with c between 1.2 and
//   2 (Fieldtracing T4): the constant 1.5 of the warning field.debye_small_fresnel.

#include <algorithm>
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

#include "rtt/field/focus.hpp"
#include "rtt/field/fourier.hpp"
#include "rtt/field/propagation.hpp"
#include "rtt/field/types.hpp"
#include "rtt/math/quadrature.hpp"

using rtt::field::CVec3;
using rtt::field::debye;
using rtt::field::debye_focus_scalar;
using rtt::field::DebyeField;
using rtt::field::DebyeFocusOptions;
using rtt::field::DebyeOptions;
using rtt::field::Domain;
using rtt::field::GridlessField;
using rtt::field::Mat2;
using rtt::field::rayleigh_sommerfeld_kernel;
using rtt::field::richards_wolf;
using rtt::field::SampleStatus;
using rtt::field::Vec2;
using C = std::complex<double>;

namespace {

constexpr double kPi = std::numbers::pi;

// p p^T, written out: GCC 13 with Eigen 5.0.1 and -O3 reports -Wnull-dereference in the
// product of a vector and its transpose (#366).
Mat2 outer(const Vec2& p) {
  Mat2 m;
  m << p.x() * p.x(), p.x() * p.y(), p.x() * p.y(), p.y() * p.y();
  return m;
}

double wavenumber(double lambda_um) {
  return 2.0 * kPi / (lambda_um * 1e-3);
}

// Cloud of a wave converging to (0, 0, f): psi = -k (sqrt(f^2 + rho^2) - f), its gradient and
// Hessian, amplitude u(x, y), status Ok.
GridlessField spherical_cloud(const std::vector<Vec2>& pts,
                              double f,
                              double lambda_um,
                              const std::function<CVec3(double, double)>& u) {
  const double k = wavenumber(lambda_um);
  GridlessField g;
  g.points = pts;
  g.wavelength_um = lambda_um;
  for (const Vec2& p : pts) {
    const double r = std::sqrt(f * f + p.squaredNorm());
    g.phase.push_back(-k * (r - f));
    g.gradient.push_back(-k * p / r);
    g.hessian.push_back(-k * (Mat2::Identity() / r - outer(p) / (r * r * r)));
    g.amplitude.push_back(u(p.x(), p.y()));
    g.status.push_back(SampleStatus::Ok);
  }
  return g;
}

// Exit-plane residual of an aplanatic lens, x-polarised input (as test_focus.cpp).
CVec3 aplanatic_x(double x, double y, double f) {
  const double rho = std::hypot(x, y);
  const double er_x = rho > 0.0 ? x / rho : 1.0;
  const double er_y = rho > 0.0 ? y / rho : 0.0;
  const double r = std::sqrt(f * f + rho * rho);
  const double c = f / r;
  const double s = rho / r;
  const double radial = er_x;
  const double azimuthal = -er_y;
  const double a = c * std::sqrt(c);
  return CVec3(a * (radial * c * er_x - azimuthal * er_y),
               a * (radial * c * er_y + azimuthal * er_x), a * radial * s);
}

// Centre plus rings k = 1..rings with 6k samples on radius k / rings of `radius`, about `centre`.
std::vector<Vec2> ring_cloud(double radius, int rings, Vec2 centre = Vec2::Zero()) {
  std::vector<Vec2> pts = {centre};
  for (int k = 1; k <= rings; ++k) {
    for (int j = 0; j < 6 * k; ++j) {
      const double a = 2.0 * kPi * j / (6 * k);
      pts.push_back(centre + radius * k / rings * Vec2(std::cos(a), std::sin(a)));
    }
  }
  return pts;
}

// Grid of `samples` per axis over [-r, r]^2, only points inside `pupil`.
std::vector<Vec2> grid_cloud(double r,
                             int samples,
                             const std::function<bool(double, double)>& pupil) {
  std::vector<Vec2> pts;
  for (int j = 0; j < samples; ++j) {
    for (int i = 0; i < samples; ++i) {
      const double x = -r + 2.0 * r * i / (samples - 1);
      const double y = -r + 2.0 * r * j / (samples - 1);
      if (pupil(x, y)) pts.emplace_back(x, y);
    }
  }
  return pts;
}

double power(const DebyeField& out) {
  double sum = 0.0;
  for (const CVec3& v : out.field.values) sum += v.squaredNorm();
  return sum * out.field.step * out.field.step;
}

// Midpoint quadrature of cos theta (|U| = 1) over the pupil, step h.
double pupil_power(double r,
                   double dist,
                   double h,
                   const std::function<bool(double, double)>& pupil) {
  double sum = 0.0;
  for (double y = -r + 0.5 * h; y < r; y += h) {
    for (double x = -r + 0.5 * h; x < r; x += h) {
      if (pupil(x, y)) sum += dist / std::sqrt(dist * dist + x * x + y * y);
    }
  }
  return sum * h * h;
}

const CVec3 kX(C(1.0, 0.0), C(0.0, 0.0), C(0.0, 0.0));
const CVec3 kY(C(0.0, 0.0), C(1.0, 0.0), C(0.0, 0.0));

}  // namespace

TEST_CASE("debye: the cloud of an aplanatic lens gives the Richards-Wolf focus",
          "[field][focus][debye]") {
  const double f = 2.0;
  const double lambda = 0.5;
  const double k = wavenumber(lambda);
  struct Case {
    double na;
    double defocus;
    double tolerance;
  };
  // defocused: debye centres the reference sphere on the target plane, Richards-Wolf on the
  // focus; the two Debye integrals differ slightly (Fieldtracing measured 1.8e-4 at 1.2 lambda).
  // pad = 1 (Fieldtracing: 4) and lattice points within two steps of the centre, about the same
  // region: the zero padding only interpolates the focal grid, and the test runs in reasonable
  // time under the sanitizers (review of #468).
  const auto make = [f, lambda](double na) {
    const double a = f * std::tan(std::asin(na));
    return spherical_cloud(ring_cloud(1.02 * a, 120), f, lambda,
                           [f](double x, double y) { return aplanatic_x(x, y, f); });
  };
  const GridlessField cloud_05 = make(0.5);
  const GridlessField cloud_09 = make(0.9);  // shared by both NA 0.9 cases
  for (const Case& c : {Case{0.5, 0.0, 1e-4}, Case{0.9, 0.0, 1e-4}, Case{0.9, 6e-4, 3e-4}}) {
    const double a = f * std::tan(std::asin(c.na));
    const GridlessField& cloud = c.na == 0.5 ? cloud_05 : cloud_09;
    DebyeOptions options;
    options.n = 256;
    options.pad = 1;
    const double d = f + c.defocus;
    const DebyeField out = debye(cloud, d, a / std::hypot(a, d), options);
    REQUIRE(out.field.domain == Domain::Space);
    REQUIRE(out.field.n == 256);
    CHECK(out.field.wavelength_um == lambda);
    CHECK(out.warnings.empty());
    const std::vector<double> x = rtt::field::centered_grid(out.field.n, out.field.step);
    const auto m = static_cast<long>(out.field.n / 2);
    const long idx[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {2, -1}, {-1, 2}};
    std::vector<Vec2> pts;
    std::vector<CVec3> got;
    for (const auto& ij : idx) {
      const auto row = static_cast<std::size_t>(m + ij[0]);
      const auto col = static_cast<std::size_t>(m + ij[1]);
      pts.emplace_back(x[col], x[row]);
      got.push_back(out.field.values[row * out.field.n + col] * std::exp(C(0.0, -k * f)));
    }
    const std::vector<CVec3> ref = richards_wolf(pts, f, k, c.na, c.defocus);
    double peak = 0.0;
    for (const CVec3& v : ref) peak = std::max(peak, v.cwiseAbs().maxCoeff());
    REQUIRE(peak > 1e3);  // content guard
    for (std::size_t i = 0; i < pts.size(); ++i) {
      INFO("NA " << c.na << ", dz " << c.defocus << ", point " << i);
      CHECK((got[i] - ref[i]).cwiseAbs().maxCoeff() < c.tolerance * peak);
    }
  }
}

TEST_CASE("debye: pupils that are not a centred disc keep their shape and power",
          "[field][focus][debye]") {
  // Fieldtracing issue #79: a half disc gave twice the power, a vignetted pupil 25 % more, the
  // obstruction was filled. Reference: the power through the exact pupil.
  const double lambda = 0.546;
  const double dist = 164.5;
  const double radius = 4.4;
  const std::vector<std::function<bool(double, double)>> pupils = {
      [radius](double x, double y) { return std::hypot(x, y) <= radius && y >= 0.0; },
      [radius](double x, double y) {
        return std::hypot(x, y - 0.8) <= radius && std::hypot(x, y + 0.8) <= radius;
      },
      [radius](double x, double y) {
        return std::hypot(x, y) <= radius && std::hypot(x, y) >= 1.5;
      }};
  const char* names[] = {"half disc", "two offset circles", "central obstruction"};
  for (std::size_t s = 0; s < pupils.size(); ++s) {
    const GridlessField cloud = spherical_cloud(grid_cloud(radius, 121, pupils[s]), dist, lambda,
                                                [](double, double) { return kX; });
    DebyeOptions options;
    options.n = 128;
    options.pad = 1;  // the power does not depend on the zero padding (Parseval)
    const DebyeField out = debye(cloud, dist, radius / std::hypot(radius, dist), options);
    const double before = pupil_power(radius, dist, 5e-3, pupils[s]);
    INFO(names[s] << ": power " << power(out) << ", through the pupil " << before);
    CHECK(std::abs(power(out) / before - 1.0) < 2e-2);
  }
}

TEST_CASE("debye: a concave outline is not filled to its hull", "[field][focus][debye]") {
  const double lambda = 0.546;
  const double dist = 164.5;
  const double radius = 4.4;
  const auto pupil = [radius](double x, double y) {
    const double r = std::hypot(x, y + 3.0);
    return r <= 7.0 && r >= 4.5 && std::hypot(x, y) <= radius;
  };
  const double before = pupil_power(radius, dist, 5e-3, pupil);
  for (const int samples : {61, 121}) {
    const GridlessField cloud = spherical_cloud(grid_cloud(radius, samples, pupil), dist, lambda,
                                                [](double, double) { return kX; });
    std::vector<double> errors;
    for (const std::size_t n : {std::size_t{128}, std::size_t{256}}) {
      DebyeOptions options;
      options.n = n;
      options.pad = 1;  // the power does not depend on the zero padding (Parseval)
      const DebyeField out = debye(cloud, dist, radius / std::hypot(radius, dist), options);
      errors.push_back(power(out) / before - 1.0);
    }
    // Fieldtracing: +4 % and +41 % when filled; now the edge error, first order: -3.1 % and
    // -2.4 % at n = 128 for 61 and 121 samples
    INFO(samples << " samples: errors " << errors[0] << ", " << errors[1]);
    CHECK(errors[0] > -3.5e-2);
    CHECK(errors[0] < 0.0);
    CHECK(std::abs(errors[1]) < std::abs(errors[0]));
  }
}

TEST_CASE("debye: a pupil beside the axis against Rayleigh-Sommerfeld at the focus",
          "[field][focus][debye]") {
  // Fieldtracing issue #85: the rim samples lie on the edge and must not be widened.
  const double lambda = 0.546;
  const double k = wavenumber(lambda);
  const double dist = 58.0;
  const double radius = 1.2;
  for (const double shift : {0.6, 1.2}) {
    const GridlessField cloud = spherical_cloud(ring_cloud(radius, 24, Vec2(shift, 0.0)), dist,
                                                lambda, [](double, double) { return kY; });
    double a = 0.0;
    for (const Vec2& p : cloud.points) a = std::max(a, p.norm());
    // |E|^2 at the focus by the Rayleigh-Sommerfeld integral of the unit spherical wave over the
    // disc. At the focus the phase of the spherical wave cancels the propagation phase, so the
    // integrand is smooth: Gauss-Legendre in the radius about the disc centre, trapezoid in the
    // angle (periodic, spectral). Fieldtracing used a 1400 x 1400 midpoint rule; this one agrees
    // with a doubled node count to 1e-12 and runs in time under the sanitizers.
    const rtt::math::GaussLegendre gl = rtt::math::gauss_legendre(64);
    const int n_phi = 128;
    C sum(0.0, 0.0);
    for (std::size_t j = 0; j < gl.x.size(); ++j) {
      const double rr = 0.5 * radius * (gl.x[j] + 1.0);
      const double wr = 0.5 * radius * gl.w[j] * rr * (2.0 * kPi / n_phi);
      for (int i = 0; i < n_phi; ++i) {
        const double phi = 2.0 * kPi * i / n_phi;
        const double x = shift + rr * std::cos(phi);
        const double y = rr * std::sin(phi);
        const double r = std::sqrt(x * x + y * y + dist * dist);
        sum += wr * std::exp(C(0.0, -k * (r - dist))) * rayleigh_sommerfeld_kernel(-x, -y, dist, k);
      }
    }
    const double rs_peak = std::norm(sum);
    std::vector<double> errors;
    for (const std::size_t n : {std::size_t{128}, std::size_t{256}}) {
      DebyeOptions options;
      options.n = n;
      options.pad = 1;  // peak at the centre and power do not depend on the zero padding
      const DebyeField out = debye(cloud, dist, a / std::hypot(a, dist), options);
      double peak = 0.0;
      for (const CVec3& v : out.field.values) peak = std::max(peak, v.squaredNorm());
      INFO("shift " << shift << ", n " << n << ": peak " << peak << ", Rayleigh-Sommerfeld "
                    << rs_peak);
      CHECK(std::abs(peak / rs_peak - 1.0) < 2e-3);
      errors.push_back(std::abs(power(out) / (kPi * radius * radius) - 1.0));
    }
    INFO("power errors " << errors[0] << ", " << errors[1]);
    CHECK(errors[0] < 1.5e-2);
    CHECK(errors[1] < 0.6 * errors[0]);
  }
}

TEST_CASE("Debye against Rayleigh-Sommerfeld on the axis: error about 1.5 / N_F",
          "[field][focus][debye]") {
  // Fieldtracing T4: NA 0.1, U = 1 on the exit plane, N_F = a^2 / (lambda f) with a = f tan
  // theta; the largest deviation on the axis over dz in [-1.5, 1.5] lambda / NA^2, relative to the
  // largest Debye value, times N_F lies in (1.2, 2): the constant 1.5 of the warning.
  const double lambda = 0.5;
  const double k = wavenumber(lambda);
  const double na = 0.1;
  const double tan_t = std::tan(std::asin(na));
  for (const double nf : {10.0, 100.0}) {
    const double f = nf * lambda * 1e-3 / (tan_t * tan_t);
    const double a = f * tan_t;
    const double depth = lambda * 1e-3 / (na * na);
    double worst = 0.0;
    double largest = 0.0;
    for (int s = 0; s < 41; ++s) {
      const double dz = -1.5 * depth + 3.0 * depth * s / 40.0;
      DebyeFocusOptions options;
      options.n = 128;
      options.pad = 1;
      options.defocus_mm = dz;
      const auto out =
          debye_focus_scalar([](double, double) { return C(1.0, 0.0); }, f, k, na, options);
      const C deb =
          out.values[(out.n / 2) * out.n + out.n / 2] * std::exp(C(0.0, out.phase_offset));
      // exact Rayleigh-Sommerfeld on the axis, U = 1 and spherical phase in |rho| <= a,
      // trapezoid over rho with 200001 samples
      const int samples = 200001;
      const double dr = a / (samples - 1);
      C rs(0.0, 0.0);
      for (int i = 0; i < samples; ++i) {
        const double rho = dr * i;
        const double w = (i == 0 || i == samples - 1) ? 0.5 : 1.0;
        const C exit_field = std::exp(C(0.0, -k * (std::sqrt(f * f + rho * rho) - f)));
        rs += w * 2.0 * kPi * rho * rayleigh_sommerfeld_kernel(rho, 0.0, f + dz, k) * exit_field;
      }
      rs *= dr;
      worst = std::max(worst, std::abs(rs - deb));
      largest = std::max(largest, std::abs(deb));
    }
    const double deviation = worst / largest;
    INFO("N_F " << nf << ": deviation " << deviation << ", times N_F " << deviation * nf);
    CHECK(deviation * nf > 1.2);
    CHECK(deviation * nf < 2.0);
  }
}

TEST_CASE("debye: Fresnel number and the warning field.debye_small_fresnel",
          "[field][focus][debye]") {
  const double lambda = 0.5;
  const double dist = 2.0;
  const double radius = 0.05;
  const GridlessField cloud =
      spherical_cloud(ring_cloud(radius, 8), dist, lambda, [](double, double) { return kX; });
  const double sin_max = radius / std::hypot(radius, dist);
  DebyeOptions options;
  options.n = 32;
  options.pad = 1;
  const DebyeField out = debye(cloud, dist, sin_max, options);
  // N_F = a^2 / (lambda f), a = f tan theta = radius: 0.0025 / (0.5e-3 * 2) = 2.5
  CHECK(std::abs(out.fresnel_number - radius * radius / (lambda * 1e-3 * dist)) <
        1e-12 * out.fresnel_number);
  REQUIRE(out.warnings.size() == 1);
  CHECK(out.warnings[0].code == "field.debye_small_fresnel");
  CHECK(out.warnings[0].severity == rtt::model::Severity::Warning);
  CHECK(out.warnings[0].location.empty());

  // 1.5 / N_F = 0.1 at N_F = 15: just above it no warning
  const double a_ok = std::sqrt(15.5 * lambda * 1e-3 * dist);
  const GridlessField wide =
      spherical_cloud(ring_cloud(a_ok, 8), dist, lambda, [](double, double) { return kX; });
  const DebyeField quiet = debye(wide, dist, a_ok / std::hypot(a_ok, dist), options);
  CHECK(quiet.fresnel_number > 15.0);
  CHECK(quiet.warnings.empty());
}

TEST_CASE("debye: unusable samples are left out", "[field][focus][debye]") {
  const double lambda = 0.5;
  const double dist = 2.0;
  const double a = 0.5;
  const GridlessField cloud =
      spherical_cloud(ring_cloud(a, 12), dist, lambda, [](double, double) { return kX; });
  DebyeOptions options;
  options.n = 32;
  options.pad = 2;
  const double sin_max = a / std::hypot(a, dist);
  const DebyeField clean = debye(cloud, dist, sin_max, options);
  // a lost ray (NaN columns, status RayLost) and a sample with NaN amplitude: same result
  GridlessField with_lost = cloud;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  with_lost.points.emplace_back(nan, nan);
  with_lost.phase.push_back(nan);
  with_lost.gradient.emplace_back(nan, nan);
  with_lost.hessian.push_back(Mat2::Constant(nan));
  with_lost.amplitude.push_back(CVec3::Constant(C(nan, nan)));
  with_lost.status.push_back(SampleStatus::RayLost);
  with_lost.points.emplace_back(0.01, 0.02);
  with_lost.phase.push_back(0.0);
  with_lost.gradient.emplace_back(0.0, 0.0);
  with_lost.hessian.push_back(Mat2::Zero());
  with_lost.amplitude.push_back(CVec3::Constant(C(nan, 0.0)));
  with_lost.status.push_back(SampleStatus::MeshUndetermined);
  with_lost.points.emplace_back(0.03, -0.01);  // status Ok, but the amplitude is not finite
  with_lost.phase.push_back(0.0);
  with_lost.gradient.emplace_back(0.0, 0.0);
  with_lost.hessian.push_back(Mat2::Zero());
  with_lost.amplitude.push_back(CVec3(C(0.0, nan), C(0.0, 0.0), C(0.0, 0.0)));
  with_lost.status.push_back(SampleStatus::Ok);
  const DebyeField same = debye(with_lost, dist, sin_max, options);
  CHECK(same.field.values == clean.field.values);

  CHECK_THROWS_AS(debye(cloud, 0.0, sin_max, options), std::invalid_argument);
  CHECK_THROWS_AS(debye(cloud, dist, 1.0, options), std::invalid_argument);
  GridlessField freq = cloud;
  freq.domain = Domain::Frequency;
  CHECK_THROWS_AS(debye(freq, dist, sin_max, options), std::invalid_argument);
  const GridlessField two = spherical_cloud({Vec2(0.0, 0.0), Vec2(0.1, 0.0)}, dist, lambda,
                                            [](double, double) { return kX; });
  CHECK_THROWS_AS(debye(two, dist, sin_max, options), std::invalid_argument);
  GridlessField broken = cloud;
  broken.phase.pop_back();
  CHECK_THROWS_AS(debye(broken, dist, sin_max, options), std::invalid_argument);
}
