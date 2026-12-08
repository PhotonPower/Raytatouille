// The difference step of variables that start at 0 (ADR 0030, addendum #493; decision on #493):
// a coefficient of r^p of an even or odd asphere, toroid or cylinder gets the scale
// s = 1 mm / r_max^p, r_max the half diameter of the aperture of its surface, so that the step
// changes the sag at the rim by about cbrt(eps_f) mm, as for lengths.

#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include "rtt/io/json_io.hpp"
#include "rtt/material/material.hpp"
#include "rtt/model/system.hpp"
#include "rtt/optim/optimize.hpp"
#include "rtt/optim/variables.hpp"

using rtt::model::System;

namespace {

/// A spherical mirror R = -200 mm at F/2 (EPD 50 mm, aperture radius 30 mm) as an even asphere
/// with conic 0 and the variables A4 and A6 at 0; the detector at the paraxial focus z = -100;
/// merit: the RMS spot on axis (the spherical aberration of the sphere).
System mirror(const std::string& coefficients, const std::string& radius = "-200.0") {
  const std::string text = R"({
  "schema_version": "0.18.0",
  "units": {"length": "mm", "wavelength": "um"},
  "wavelengths": [{"um": 0.5876, "reference": true}],
  "aperture": {"type": "epd", "value": 50.0},
  "fields": {"points": [{}]},
  "root": {"type": "assembly", "name": "system", "children": [
    {"type": "stop", "name": "stop", "pose": {"position": [0.0, 0.0, -50.0]},
     "surfaces": [{"id": "STO", "aperture": {"type": "circular", "radius": 31.0}}]},
    {"type": "mirror", "name": "M", "surfaces": [{"id": "M",
      "shape": {"base": {"type": "even_asphere", "radius": )" +
                           radius + R"(, "conic": 0.0,
                         "coefficients": )" +
                           coefficients + R"(}},
      "aperture": {"type": "circular", "radius": 30.0},
      "interaction": {"type": "ideal_mirror"}}]},
    {"type": "detector", "name": "focus", "pose": {"position": [0.0, 0.0, -100.0]},
     "surfaces": [{"id": "F"}]}]},
  "paths": [{"name": "main", "events": "auto"}],
  "optimization": {"operands": [], "generators": [{"type": "rms_spot", "path": "main"}]}
})";
  return rtt::io::parse_system(text);
}

}  // namespace

TEST_CASE("zero start scale: s = 1 mm / r_max^p for asphere coefficients (#493)",
          "[optim][variables]") {
  // A4 (p = 4) and A6 (p = 6) at 0 on the aperture radius 30 mm; A8 starts at 1e-20 (not 0:
  // its scale stays |A8|); the radius (not a coefficient) keeps 1.
  const System s = mirror(R"([{"value": 0.0, "variable": true}, {"value": 0.0, "variable": true},
                              {"value": 1e-20, "variable": true}])",
                          R"({"value": -200.0, "variable": true})");
  const std::vector<rtt::optim::Variable> v = rtt::optim::collect_variables(s);
  REQUIRE(v.size() == 4);
  CHECK(v[0].pointer == "/root/children/1/surfaces/0/shape/base/radius/value");
  CHECK(v[0].zero_scale == 1.0);
  CHECK(v[1].zero_scale == 1.0 / std::pow(30.0, 4));
  CHECK(v[2].zero_scale == 1.0 / std::pow(30.0, 6));
  CHECK(v[3].zero_scale == 1.0 / std::pow(30.0, 8));  // used only for a start at 0
}

TEST_CASE("zero start scale: other surfaces, apertures and the cases that keep 1 (#493)",
          "[optim][variables]") {
  const auto scales = [](const std::string& base, const std::string& aperture) {
    const std::string text = R"({
  "schema_version": "0.18.0", "units": {"length": "mm", "wavelength": "um"},
  "wavelengths": [{"um": 0.5876}], "aperture": {"type": "epd", "value": 10.0},
  "fields": {"points": [{}]},
  "parameters": [{"name": "W", "value": 0.0, "variable": true}],
  "root": {"type": "assembly", "name": "system", "children": [
    {"type": "lens", "name": "L", "material": "CONST:1.5", "surfaces": [
      {"id": "S1", "shape": {"base": )" +
                             base + R"(})" + aperture + R"(},
      {"id": "S2", "pose": {"position": [0.0, 0.0, 5.0]}}]},
    {"type": "detector", "name": "D", "pose": {"position": [0.0, 0.0, 50.0]},
     "surfaces": [{"id": "IMG"}]}]},
  "paths": [{"name": "main", "events": "auto"}]})";
    std::vector<double> out;
    for (const auto& v : rtt::optim::collect_variables(rtt::io::parse_system(text))) {
      out.push_back(v.zero_scale);
    }
    return out;
  };
  const std::string two = R"([{"value": 0.0, "variable": true}, {"value": 0.0, "variable": true}])";
  const std::string circle = R"(, "aperture": {"type": "circular", "radius": 2.0})";
  // the table row W first (s = 1), then the coefficients: odd asphere A1, A2 (p = 1, 2)
  CHECK(scales(R"({"type": "odd_asphere", "curvature": 0.0, "conic": 0.0, "coefficients": )" + two +
                   "}",
               circle) == std::vector<double>{1.0, 0.5, 0.25});
  // toroid and cylinder: A4, A6 of the profile (p = 4, 6)
  CHECK(scales(R"({"type": "cylinder", "radius": 50.0, "conic": 0.0, "coefficients": )" + two + "}",
               circle) == std::vector<double>{1.0, 1.0 / 16.0, 1.0 / 64.0});
  CHECK(scales(R"({"type": "toroid", "radius": 50.0, "conic": 0.0, "radius_of_rotation": 60.0,
                  "coefficients": )" +
                   two + "}",
               circle) == std::vector<double>{1.0, 1.0 / 16.0, 1.0 / 64.0});
  const std::string asphere =
      R"({"type": "even_asphere", "radius": 50.0, "conic": 0.0, "coefficients": )" + two + "}";
  // rim radii: the corner of a rectangle 3 x 4 (5), the larger semi-axis of an ellipse (4)
  CHECK(scales(asphere, R"(, "aperture": {"type": "rectangular", "half_width_x": 3.0,
                            "half_width_y": 4.0})") ==
        std::vector<double>{1.0, 1.0 / 625.0, 1.0 / 15625.0});
  CHECK(scales(asphere, R"(, "aperture": {"type": "elliptical", "semi_axis_x": 4.0,
                            "semi_axis_y": 2.0})") ==
        std::vector<double>{1.0, 1.0 / 256.0, 1.0 / 4096.0});
  // no aperture: 1 (no rim to scale with); a coefficient with bounds: the solver keeps 1 (LM
  // test below), the Variable still carries its scale
  CHECK(scales(asphere, "") == std::vector<double>{1.0, 1.0, 1.0});
  // Q-polynomials are normalized (mm): 1
  CHECK(scales(R"({"type": "qcon", "curvature": 0.02, "conic": 0.0, "normalization_radius": 2.0,
                  "coefficients": )" +
                   two + "}",
               circle) == std::vector<double>{1.0, 1.0, 1.0});
}

TEST_CASE("zero start scale: A4 and A6 from 0 turn a sphere into the paraboloid (#493)",
          "[optim][acceptance]") {
  // The paraboloid z = r^2 / (2R) is free of spherical aberration on axis. The sphere
  // z = c r^2 / (1 + sqrt(1 - c^2 r^2)), c = 1/R, is r^2/(2R) + r^4/(8R^3) + r^6/(16R^5) +
  // 5 r^8/(128 R^7) + ... for either sign of R (binomial series, derived in docs/quellen.md); the
  // paraboloid differs from it by -r^4/(8R^3) - r^6/(16R^5) - ..., so A4 = -1/(8R^3) = 1.5625e-8
  // and A6 = -1/(16R^5) = 1.953125e-13 for R = -200 mm. With A4 and A6 only, the optimum also
  // balances the r^8 term. Its share against the term each coefficient carries, at the edge of
  // the beam r = 25 mm: (5/16) (r/R)^4 = 7.6e-5 for A4 and (5/8) (r/R)^2 = 0.98 % for A6; the
  // bounds allow 6.6 and 5 times that (5e-4 and 5 %). The residual sag after balancing, a
  // fraction of 5 r^8/(128 R^7) = 4.6e-7 mm, tilts the rays by at most 8 * 4.6e-7 / 25 rad and
  // misses the focus 100 mm away by 2 * 1.5e-7 * 100 = 3e-5 mm at most: bound of the RMS spot.
  // Before #493 the step of A4 was cbrt(eps_f) = 1e-3 mm^-3, a sag of 390 mm at the rim, and
  // both coefficients stayed at 0 (RMS spot 0.10 mm).
  const System s =
      mirror(R"([{"value": 0.0, "variable": true}, {"value": 0.0, "variable": true}])");
  const rtt::material::MaterialLibrary lib;
  const rtt::optim::OptimResult r = rtt::optim::optimize(s, lib);
  REQUIRE(r.variables.size() == 2);
  constexpr double kR = -200.0;
  const double a4 = -1.0 / (8.0 * kR * kR * kR);
  const double a6 = -1.0 / (16.0 * std::pow(kR, 5));
  INFO("A4 " << r.variables[0].end << " A6 " << r.variables[1].end);
  CHECK(std::abs(r.variables[0].end - a4) < 5e-4 * a4);
  CHECK(std::abs(r.variables[1].end - a6) < 0.05 * a6);
  REQUIRE(!r.generators.empty());
  CHECK(r.generators[0].rms < 3e-5);
  CHECK(r.generators[0].rays_lost == 0);
  // The bias of the difference step: against the run with eps_f = 1e-15 (h 100 times smaller).
  // The bias of the derivative is of the order (h/s)^2 = 1e-6 relative; at the optimum it moves
  // the solution by the residual over the start residual (1e-6, spot 1e-7 against 0.1 mm) times
  // that, about 1e-12. The bound is the step test xtol = 1.5e-8 of both runs, with a margin of
  // 7: 1e-7 relative.
  rtt::optim::OptimizeOptions fine;
  fine.function_precision = 1e-15;
  const rtt::optim::OptimResult f = rtt::optim::optimize(s, lib, nullptr, fine);
  REQUIRE(f.variables.size() == 2);
  CHECK(std::abs(r.variables[0].end - f.variables[0].end) < 1e-7 * a4);
  CHECK(std::abs(r.variables[1].end - f.variables[1].end) < 1e-7 * a6);
}
