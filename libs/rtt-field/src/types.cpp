#include "rtt/field/types.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace rtt::field {

namespace {

void check_medium(double wavelength_um, double refractive_index, const char* what) {
  if (!std::isfinite(wavelength_um) || wavelength_um <= 0.0) {
    throw std::invalid_argument(std::string(what) + ": wavelength_um must be finite and > 0");
  }
  if (!std::isfinite(refractive_index) || refractive_index <= 0.0) {
    throw std::invalid_argument(std::string(what) + ": refractive_index must be finite and > 0");
  }
}

}  // namespace

void validate(const GridlessField& field) {
  const std::size_t n = field.points.size();
  if (field.phase.size() != n || field.gradient.size() != n || field.hessian.size() != n ||
      field.amplitude.size() != n || field.status.size() != n) {
    throw std::invalid_argument(
        "GridlessField: phase, gradient, hessian, amplitude and status must have one entry per "
        "point");
  }
  check_medium(field.wavelength_um, field.refractive_index, "GridlessField");
}

void validate(const GriddedField& field) {
  if (field.n == 0) throw std::invalid_argument("GriddedField: n must be > 0");
  if (field.values.size() != field.n * field.n) {
    throw std::invalid_argument("GriddedField: values must hold n * n samples");
  }
  if (!std::isfinite(field.step) || field.step <= 0.0) {
    throw std::invalid_argument("GriddedField: step must be finite and > 0");
  }
  const Mat2& l = field.lattice;
  const double det = l(0, 0) * l(1, 1) - l(0, 1) * l(1, 0);
  if (!field.lattice.allFinite() || !std::isfinite(det) || det == 0.0) {
    throw std::invalid_argument("GriddedField: lattice must be finite and regular");
  }
  const Mat2& c = field.curvature;
  const double c_max = c.cwiseAbs().maxCoeff();
  if (!c.allFinite() || std::abs(c(0, 1) - c(1, 0)) > 8.0 * 0x1p-53 * c_max) {
    throw std::invalid_argument("GriddedField: curvature must be finite and symmetric");
  }
  check_medium(field.wavelength_um, field.refractive_index, "GriddedField");
}

}  // namespace rtt::field
