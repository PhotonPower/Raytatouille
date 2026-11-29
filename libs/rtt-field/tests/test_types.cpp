// Common types of rtt-field (ADR 0059, point 3): size and value checks at the API boundary.

#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include "rtt/field/types.hpp"

using rtt::field::CVec3;
using rtt::field::GriddedField;
using rtt::field::GridlessField;
using rtt::field::Mat2;
using rtt::field::SampleStatus;
using rtt::field::Vec2;

namespace {

GridlessField cloud(std::size_t n) {
  GridlessField f;
  f.points.assign(n, Vec2::Zero());
  f.phase.assign(n, 0.0);
  f.gradient.assign(n, Vec2::Zero());
  f.hessian.assign(n, Mat2::Zero());
  f.amplitude.assign(n, CVec3::Zero());
  f.status.assign(n, SampleStatus::Ok);
  f.wavelength_um = 0.5876;
  return f;
}

GriddedField grid(std::size_t n) {
  GriddedField g;
  g.n = n;
  g.step = 0.01;
  g.values.assign(n * n, CVec3::Zero());
  g.wavelength_um = 0.5876;
  return g;
}

}  // namespace

TEST_CASE("GridlessField: consistent columns pass, every column is checked", "[field][types]") {
  const GridlessField ok = cloud(4);
  CHECK(ok.size() == 4);
  CHECK_NOTHROW(rtt::field::validate(ok));
  CHECK_NOTHROW(rtt::field::validate(cloud(0)));

  GridlessField f = ok;
  f.phase.pop_back();
  CHECK_THROWS_AS(rtt::field::validate(f), std::invalid_argument);
  f = ok;
  f.gradient.pop_back();
  CHECK_THROWS_AS(rtt::field::validate(f), std::invalid_argument);
  f = ok;
  f.hessian.pop_back();
  CHECK_THROWS_AS(rtt::field::validate(f), std::invalid_argument);
  f = ok;
  f.amplitude.pop_back();
  CHECK_THROWS_AS(rtt::field::validate(f), std::invalid_argument);
  f = ok;
  f.status.pop_back();
  CHECK_THROWS_AS(rtt::field::validate(f), std::invalid_argument);
}

TEST_CASE("GridlessField: wavelength and index must be finite and positive", "[field][types]") {
  const double bad[] = {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(),
                        std::numeric_limits<double>::infinity()};
  for (const double v : bad) {
    GridlessField f = cloud(2);
    f.wavelength_um = v;
    CHECK_THROWS_AS(rtt::field::validate(f), std::invalid_argument);
    f = cloud(2);
    f.refractive_index = v;
    CHECK_THROWS_AS(rtt::field::validate(f), std::invalid_argument);
  }
}

TEST_CASE("GriddedField: n, values, step, lattice, curvature and medium are checked",
          "[field][types]") {
  const GriddedField ok = grid(3);
  CHECK_NOTHROW(rtt::field::validate(ok));

  GriddedField g = ok;
  g.n = 0;
  g.values.clear();
  CHECK_THROWS_AS(rtt::field::validate(g), std::invalid_argument);
  g = ok;
  g.values.pop_back();
  CHECK_THROWS_AS(rtt::field::validate(g), std::invalid_argument);
  g = ok;
  g.step = 0.0;
  CHECK_THROWS_AS(rtt::field::validate(g), std::invalid_argument);
  g = ok;
  g.step = std::numeric_limits<double>::infinity();
  CHECK_THROWS_AS(rtt::field::validate(g), std::invalid_argument);
  g = ok;
  g.lattice << 1.0, 2.0, 0.5, 1.0;  // determinant 0
  CHECK_THROWS_AS(rtt::field::validate(g), std::invalid_argument);
  g = ok;
  g.curvature << 1.0, 0.5, 0.25, 1.0;  // not symmetric
  CHECK_THROWS_AS(rtt::field::validate(g), std::invalid_argument);
  g = ok;
  g.curvature << 1.0, 0.5, 0.5, -2.0;  // symmetric, indefinite: allowed (astigmatic carrier)
  CHECK_NOTHROW(rtt::field::validate(g));
  g = ok;
  g.curvature << 2.0, 0.5, std::nextafter(0.5, 1.0), 1.0;  // 1 ulp from symmetric: rounding
  CHECK_NOTHROW(rtt::field::validate(g));
  g = ok;
  g.curvature << 2.0, 0.5, 0.5 + 1e-12, 1.0;  // beyond 8 u max|C_ij|
  CHECK_THROWS_AS(rtt::field::validate(g), std::invalid_argument);
  g = ok;
  g.wavelength_um = std::numeric_limits<double>::quiet_NaN();
  CHECK_THROWS_AS(rtt::field::validate(g), std::invalid_argument);
  g = ok;
  g.refractive_index = -1.0;
  CHECK_THROWS_AS(rtt::field::validate(g), std::invalid_argument);
}
