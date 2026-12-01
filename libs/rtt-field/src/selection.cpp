#include "rtt/field/selection.hpp"

#include <cmath>
#include <limits>
#include <numbers>

namespace rtt::field {

double fresnel_width(double h) noexcept {
  // paper section 7.1: w = |h|^(-1/2)
  if (h == 0.0) return std::numeric_limits<double>::infinity();
  return 1.0 / std::sqrt(std::abs(h));
}

double local_fresnel_number(double h, double length_u) noexcept {
  return std::abs(h) * length_u * length_u;  // paper section 7.1: F = |h| L_U^2
}

double edge_wave_ratio(double w, double edge_distance) noexcept {
  // paper eq. edge_ratio: 1 / (2 sqrt(pi) |z|) with |z| = d_e / (sqrt(2) w)
  return w / (std::sqrt(2.0 * std::numbers::pi) * edge_distance);
}

double sft_gain(double fresnel_aperture, double q) noexcept {
  return std::sqrt(2.0 * fresnel_aperture) / (std::numbers::pi * q);  // paper eq. sft_gain
}

double debye_error(double fresnel_number) noexcept {
  if (!(fresnel_number > 0.0)) return std::numeric_limits<double>::infinity();
  return kDebyeErrorConstant / fresnel_number;
}

}  // namespace rtt::field
