#include "rtt/nonseq/volume.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>

namespace rtt::nonseq {

double free_path(double mu_s, double xi) noexcept {
  return -std::log1p(-xi) / mu_s;
}

double henyey_greenstein_cosine(double g, double xi) noexcept {
  const double a = 2.0 * xi - 1.0;
  const double d = 1.0 + g * a;
  const double g2 = g * g;
  const double numerator = a * (1.0 + g2) + 0.5 * g * ((a * a + 3.0) + g2 * (a * a - 1.0));
  return std::clamp(numerator / (d * d), -1.0, 1.0);
}

double henyey_greenstein_cosine_mcml(double g, double xi) noexcept {
  if (g == 0.0) return 2.0 * xi - 1.0;
  const double q = (1.0 - g * g) / (1.0 - g + 2.0 * g * xi);
  return std::clamp((1.0 + g * g - q * q) / (2.0 * g), -1.0, 1.0);
}

math::Vec3 deflect(const math::Vec3& k, double cos_theta, double psi) noexcept {
  const math::Vec3 helper = std::abs(k.x()) < 0.9 ? math::Vec3::UnitX() : math::Vec3::UnitY();
  const math::Vec3 e1 = k.cross(helper).normalized();
  const math::Vec3 e2 = k.cross(e1);
  const double sin_theta = std::sqrt(std::max(0.0, (1.0 - cos_theta) * (1.0 + cos_theta)));
  return (cos_theta * k + sin_theta * (std::cos(psi) * e1 + std::sin(psi) * e2)).normalized();
}

}  // namespace rtt::nonseq
