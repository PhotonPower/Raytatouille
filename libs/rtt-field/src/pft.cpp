#include "rtt/field/pft.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>

#include "rtt/diagnostics/codes.hpp"

namespace rtt::field {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kPi = std::numbers::pi;

/// Signature of a symmetric 2x2 matrix with determinant det != 0 and trace tr: both eigenvalues
/// have the sign of tr if det > 0, opposite signs if det < 0.
double signature(double det, double trace) {
  if (det < 0.0) return 0.0;
  return trace > 0.0 ? 2.0 : -2.0;
}

/// Smallest eigenvalue magnitude of the symmetric part of h.
double smallest_curvature(const Mat2& h) {
  const double a = h(0, 0);
  const double c = h(1, 1);
  const double b = 0.5 * (h(0, 1) + h(1, 0));
  const double mean = 0.5 * (a + c);
  const double radius = std::hypot(0.5 * (a - c), b);
  return std::min(std::abs(mean - radius), std::abs(mean + radius));
}

/// A number with three significant digits for the diagnostics (printf %.3g).
std::string number(double value) {
  std::ostringstream s;
  s << std::setprecision(3) << value;
  return s.str();
}

void check(const GridlessField& field, const PftOptions& options, Domain domain, const char* what) {
  validate(field);
  if (field.domain != domain) {
    throw std::invalid_argument(std::string(what) + ": the field must be in the " +
                                (domain == Domain::Space ? "space" : "frequency") + " domain");
  }
  if (options.length_u && (!std::isfinite(*options.length_u) || *options.length_u <= 0.0)) {
    throw std::invalid_argument(std::string(what) + ": length_u must be finite and > 0");
  }
  if (!std::isfinite(options.min_fresnel) || options.min_fresnel <= 0.0) {
    throw std::invalid_argument(std::string(what) + ": min_fresnel must be finite and > 0");
  }
}

/// The common stationary-phase step of `pft` and `inverse_pft` (pft.hpp). Forward: the new
/// points are grad psi, the new gradient -rho_s, factor exp(i pi sigma / 4) / (2 pi sqrt|det|),
/// phase psi - k.rho. Inverse: new points -grad psi~, new gradient k, factor 2 pi exp(i pi
/// sigma / 4) / sqrt|det|, phase psi~ + k.rho. Both: new Hessian -H^-1.
PftResult transform(const GridlessField& field,
                    const PftOptions& options,
                    bool forward,
                    const char* what) {
  const std::size_t n = field.size();
  PftResult out;
  out.field = field;
  out.field.domain = forward ? Domain::Frequency : Domain::Space;
  double smallest = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < n; ++i) {
    const SampleStatus status = field.status[i];
    GridlessField& f = out.field;
    const Mat2& h = field.hessian[i];
    const double det = h(0, 0) * h(1, 1) - h(0, 1) * h(1, 0);
    const bool used = status == SampleStatus::Ok || status == SampleStatus::Caustic;
    if (!used || det == 0.0 || !std::isfinite(det)) {
      if (used && det == 0.0) f.status[i] = SampleStatus::Caustic;
      f.points[i] = Vec2::Constant(kNaN);
      f.phase[i] = kNaN;
      f.gradient[i] = Vec2::Constant(kNaN);
      f.hessian[i] = Mat2::Constant(kNaN);
      f.amplitude[i] = CVec3::Constant(Complex(kNaN, kNaN));
      continue;
    }
    const double sigma = signature(det, h(0, 0) + h(1, 1));
    const Complex phase_factor = std::exp(Complex(0.0, 0.25 * kPi * sigma));
    const Vec2 rho = forward ? field.points[i] : Vec2(-field.gradient[i]);
    const Vec2 k = forward ? field.gradient[i] : field.points[i];
    // Stamnes, PHYS 261 Part 2, Eq. (0.8.12) per principal axis: 2 pi |det H|^-1/2 exp(i pi
    // sigma / 4); the forward transform carries (2 pi)^-2 (fourier.hpp), the inverse none.
    const Complex factor = forward ? phase_factor / (2.0 * kPi * std::sqrt(std::abs(det)))
                                   : 2.0 * kPi * phase_factor / std::sqrt(std::abs(det));
    f.points[i] = forward ? k : rho;
    f.phase[i] = forward ? field.phase[i] - k.dot(rho) : field.phase[i] + k.dot(rho);
    f.gradient[i] = forward ? Vec2(-rho) : k;
    // Legendre transform: the Hessian of the transformed phase is -H^-1
    f.hessian[i] = -Mat2{{h(1, 1), -h(0, 1)}, {-h(1, 0), h(0, 0)}} / det;
    f.amplitude[i] = field.amplitude[i] * factor;
    smallest = std::min(smallest, smallest_curvature(h));
  }
  if (options.length_u) {
    const double l_u = *options.length_u;
    const double fresnel = smallest * l_u * l_u;
    if (fresnel < options.min_fresnel) {
      constexpr diagnostics::DiagnosticCode kCode = "field.asymptotic_small_fresnel";
      out.warnings.push_back(
          {kCode.severity(), "",
           std::string(what) + ": local Fresnel number " + number(fresnel) + " < " +
               number(options.min_fresnel) +
               ": the relative error O(1/F) of the stationary phase is large (use the SFT or "
               "an FFT)",
           std::string(kCode.str())});
    }
  }
  return out;
}

}  // namespace

PftResult pft(const GridlessField& field, const PftOptions& options) {
  check(field, options, Domain::Space, "pft");
  return transform(field, options, true, "pft");
}

PftResult inverse_pft(const GridlessField& field, const PftOptions& options) {
  check(field, options, Domain::Frequency, "inverse_pft");
  return transform(field, options, false, "inverse_pft");
}

}  // namespace rtt::field
