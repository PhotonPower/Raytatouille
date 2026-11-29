// Operands, merit evaluation and optimize() (ADR 0030, points 1-3, 5, 10-12; #167, tests M1-M8).
// Tolerances are derived beforehand (solution_tolerance below), not measured.

#include <tbb/global_control.h>
#include <tbb/info.h>

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "rtt/analysis/opd.hpp"
#include "rtt/analysis/spot.hpp"
#include "rtt/compile/compiled_system.hpp"
#include "rtt/compile/errors.hpp"
#include "rtt/io/edit.hpp"
#include "rtt/io/json_io.hpp"
#include "rtt/model/optimization.hpp"
#include "rtt/model/parameters.hpp"
#include "rtt/optim/merit.hpp"
#include "rtt/optim/optimize.hpp"
#include "rtt/optim/variables.hpp"
#include "rtt/paraxial/paraxial.hpp"
#include "rtt/paraxial/prescription.hpp"
#include "rtt/trace/ray_batch.hpp"
#include "rtt/trace/run_control.hpp"
#include "rtt/trace/sequential.hpp"
#include "rtt/trace/sources.hpp"

using rtt::material::MaterialLibrary;
using rtt::model::FirstOrderOperand;
using rtt::model::FirstOrderQuantity;
using rtt::model::OperandCommon;
using rtt::model::Param;
using rtt::model::System;
using rtt::optim::LmStatus;
using rtt::optim::MeritEvaluation;
using rtt::optim::MeritFunction;
using rtt::optim::OptimError;
using rtt::optim::optimize;
using rtt::optim::OptimizeOptions;
using rtt::optim::OptimResult;

namespace {

constexpr double kN = 1.5168;  // CONST index of m1/singlet_const

System load(const std::string& relative) {
  return rtt::io::load_system(std::string(RTT_REFERENCE_DIR) + "/" + relative);
}

rtt::model::Element& element(System& s, std::size_t child) {
  return std::get<rtt::model::Element>(s.root.children[child].value);
}

Param& radius(System& s, std::size_t child, std::size_t surface) {
  return std::get<rtt::model::Conic>(element(s, child).surfaces[surface].shape.base).radius;
}

OperandCommon common(double target,
                     double weight = 1.0,
                     std::optional<std::string> configuration = std::nullopt) {
  return {target, weight, std::move(configuration), std::nullopt};
}

FirstOrderOperand efl(double target, std::optional<std::string> configuration = std::nullopt) {
  FirstOrderOperand op;
  op.common = common(target, 1.0, std::move(configuration));
  op.quantity = FirstOrderQuantity::Efl;
  op.path = "main";
  return op;
}

/// A row of the parameter table without bounds.
rtt::model::ParameterRow row(std::string name,
                             rtt::model::ParameterForm form,
                             bool variable = false) {
  rtt::model::ParameterRow r;
  r.name = std::move(name);
  r.form = std::move(form);
  r.variable = variable;
  return r;
}

/// Makes the first unbound Param whose pointer ends with `suffix` variable; returns its pointer.
std::string make_variable(System& s, std::string_view suffix) {
  std::string found;
  rtt::model::for_each_param(s, [&](std::string_view pointer, Param& p) {
    if (found.empty() && pointer.ends_with(suffix) && !p.is_bound()) {
      p.variable = true;
      found = pointer;
    }
  });
  REQUIRE(!found.empty());
  return found;
}

/// Real index of the environment at the reference wavelength (compiled media, ADR 0021).
double environment_index(const System& s, const MaterialLibrary& lib) {
  const rtt::compile::CompiledSystem cs = rtt::compile::compile(s, lib);
  return cs.media()[cs.environment_medium()].index[cs.reference_wavelength()].real();
}

/// m1/singlet_const: stop, plano-convex L1 (R1 = 51.68 on L1.S1 at z = 5, L1.S2 plane at z = 9),
/// detector IMG at z = 106.363; object at infinity, EPD 20, field angles y = 0, 3.5, 5 degree
/// (no field type in the file: FieldType::AngleDeg), three wavelengths (reference 0.5876 um).
System singlet() {
  return load("m1/singlet_const.rtt.json");
}

// A priori bound on the error of the solution when the run stops with the step test (ADR 0030,
// point 8; MNT eq. (3.15b)), as in test_levenberg_marquardt.cpp: ||D h|| <= xtol (||D theta|| +
// xtol), and with mu <= lambda_min / 2 at the last solve ||e_z|| <= 1.5 ||h_z||; the bound uses
// 2. Here every Jacobian is diagonal with entries j_i, d_i = |j_i| (no bounds, theta = p), so
// A_z = I and lambda_min = 1. In p: |e_i| <= ||e_z|| / d_i.
double solution_tolerance(std::span<const double> d,
                          std::span<const double> p_star,
                          double mu_last,
                          double xtol) {
  INFO("mu at the last solve = " << mu_last);
  REQUIRE(mu_last <= 0.5);
  double scaled = 0.0;
  double d_min = d[0];
  for (std::size_t i = 0; i < d.size(); ++i) {
    scaled += d[i] * p_star[i] * d[i] * p_star[i];
    d_min = std::min(d_min, d[i]);
  }
  return 2.0 * xtol * (std::sqrt(scaled) + xtol) / d_min;
}

}  // namespace

TEST_CASE("merit M9: kMeritPrecision is a power of ten in [eps_M, 1e-6]", "[optim][merit]") {
  // The value comes from the measurement in test_merit_noise.cpp ([.noise]); above 1e-6 the
  // finding goes to the coordinator first (plan #167).
  // The powers of ten as literals (correctly rounded by the compiler, unlike std::pow).
  constexpr std::array<double, 11> kPowers = {1e-16, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11,
                                              1e-10, 1e-9,  1e-8,  1e-7,  1e-6};
  constexpr double p = rtt::optim::kMeritPrecision;
  CHECK(p >= std::numeric_limits<double>::epsilon());
  CHECK(std::find(kPowers.begin(), kPowers.end(), p) != kPowers.end());
}

TEST_CASE("m5/two_lens_gap: L2 lies D behind L1.S2, the image 45 mm behind L2.S2",
          "[optim][reference]") {
  // ADR 0028 (relative_to_preceding) and ADR 0029 (the row D bound to the z position of L2):
  // L1.S2 at 5 + 4 = 9 mm, L2.S1 at 9 + D, L2.S2 4 mm behind it, IMG 45 mm behind L2.S2. All
  // positions are small integers or halves, so the sums are exact.
  const System s = load("m5/two_lens_gap.rtt.json");
  const MaterialLibrary lib;
  const auto z_of = [](const rtt::compile::CompiledSystem& cs, const char* id) {
    return cs.surfaces()[*cs.find_surface(rtt::model::SurfaceId{id})].to_global.translation().z();
  };
  const rtt::compile::CompiledSystem cs = rtt::compile::compile(s, lib);
  CHECK(z_of(cs, "L1.S2") == 9.0);
  CHECK(z_of(cs, "L2.S1") == 19.0);  // D = 10
  CHECK(z_of(cs, "L2.S2") == 23.0);
  CHECK(z_of(cs, "IMG") == 68.0);
  // The variables of the run: D first (table), then the image distance (model Param).
  const std::vector<rtt::optim::Variable> vars = rtt::optim::collect_variables(s);
  REQUIRE(vars.size() == 2);
  CHECK(vars[0].pointer == "/parameters/0/value");
  CHECK(vars[0].bounds.min == std::optional<double>(1.0));
  const rtt::compile::CompiledSystem moved =
      rtt::compile::compile(rtt::optim::with_values(s, vars, std::vector<double>{12.5, 45.0}), lib);
  CHECK(z_of(moved, "L2.S1") == 21.5);
  CHECK(z_of(moved, "IMG") == 70.5);
}

TEST_CASE("merit M1: every operand is exactly its analysis", "[optim][merit]") {
  System s = singlet();
  s.parameters = {row("K", 2.5)};
  auto& ops = s.optimization.operands;
  ops.emplace_back(efl(0.0));  // 0
  FirstOrderOperand bfl = efl(0.0);
  bfl.quantity = FirstOrderQuantity::Bfl;
  bfl.wavelength = 0;
  ops.emplace_back(bfl);  // 1
  FirstOrderOperand fno = efl(0.0);
  fno.quantity = FirstOrderQuantity::ImageFNumber;
  ops.emplace_back(fno);  // 2
  rtt::model::RayOperand ray_img;
  ray_img.common = common(0.0);
  ray_img.path = "main";
  ray_img.surface = rtt::model::SurfaceId{"IMG"};
  ray_img.field = 2;
  ray_img.px = 0.25;
  ray_img.py = 0.75;
  ops.emplace_back(ray_img);  // 3: ray_y at the image
  rtt::model::RayOperand ray_stop = ray_img;
  ray_stop.surface = rtt::model::SurfaceId{"STO"};
  ray_stop.coordinate = rtt::model::RayCoordinate::X;
  ops.emplace_back(ray_stop);  // 4: ray_x at the stop
  rtt::model::SpotRmsOperand spot;
  spot.common = common(0.0);
  spot.path = "main";
  spot.field = 1;
  spot.rings = 4;
  ops.emplace_back(spot);  // 5: centroid, reference wavelength
  rtt::model::SpotRmsOperand poly = spot;
  poly.field = 2;
  poly.polychromatic = true;
  poly.reference = rtt::model::SpotReference::Chief;
  ops.emplace_back(poly);  // 6: chief, all wavelengths
  rtt::model::OpdRmsOperand opd;
  opd.common = common(0.0);
  opd.path = "main";
  opd.field = 1;
  opd.wavelength = 2;
  opd.grid = 17;
  ops.emplace_back(opd);  // 7
  rtt::model::ParamValueOperand param;
  param.common = common(0.0);
  param.parameter = "K";
  ops.emplace_back(param);  // 8
  rtt::model::RayOperand ray_img_x = ray_img;
  ray_img_x.coordinate = rtt::model::RayCoordinate::X;
  ops.emplace_back(ray_img_x);  // 9: ray_x at the image

  // A dispersive glass (#193 review, P2-1): an operand that ignored its wavelength, field or
  // polychromatic flag would differ from the analysis by the dispersion of N-BK7, not only by
  // that of air (the CONST lens of singlet_const).
  element(s, 1).material = "SCHOTT:N-BK7";
  MaterialLibrary lib;
  lib.add_catalog(std::string(RTT_CATALOG_DIR) + "/schott.agf");
  const MeritFunction merit(s, lib, nullptr);
  REQUIRE(merit.variables().empty());
  REQUIRE(merit.size() == 10);
  const MeritEvaluation e = merit.evaluate({});
  REQUIRE(e.valid());

  const rtt::compile::CompiledSystem cs = rtt::compile::compile(s, lib);
  const rtt::compile::PathId main = *cs.find_path("main");
  const std::uint16_t ref = cs.reference_wavelength();
  const rtt::paraxial::FirstOrder fo = rtt::paraxial::first_order(cs, main, ref);
  CHECK(e.values[0] == *fo.efl);
  CHECK(e.values[1] == *rtt::paraxial::first_order(cs, main, 0).bfl);
  CHECK(e.values[2] == *rtt::paraxial::prescription(cs, main, ref).paraxial_working_f_number);
  // The ray at the last event: the state the plain trace leaves in the batch, in local
  // coordinates of IMG (the detector is not tilted, so local = global - vertex).
  const std::uint16_t field = 2;
  rtt::trace::RayBatch rays = rtt::trace::make_rays(cs, main, std::span(&field, 1), ref,
                                                    rtt::trace::SinglePupilPoint{0.25, 0.75});
  static_cast<void>(rtt::trace::SequentialTracer().trace(cs, main, rays));
  REQUIRE(rays.status()[0] == rtt::trace::RayStatus::Alive);
  const std::uint32_t img = *cs.find_surface(rtt::model::SurfaceId{"IMG"});
  const rtt::math::Vec3 local =
      cs.surfaces()[img].to_local.apply_point({rays.pos_x()[0], rays.pos_y()[0], rays.pos_z()[0]});
  CHECK(e.values[3] == local.y());
  CHECK(e.values[9] == local.x());
  CHECK(local.x() != 0.0);  // content guard: px = 0.25 gives a skew ray
  // At the stop real aiming hits the target px R_s = 0.25 * 10 mm within kAimTolerance (the
  // stop is the first surface, so the entrance pupil is the stop, R_s = EPD / 2).
  CHECK(std::abs(e.values[4] - 2.5) <= rtt::trace::kAimTolerance);
  rtt::analysis::SpotOptions so;
  so.sampling = rtt::trace::HexapolarPupil{4};
  CHECK(e.values[5] == rtt::analysis::spot(cs, main, 1, ref, so).stats.rms_centroid);
  CHECK(e.values[6] == rtt::analysis::spot(cs, main, 2, std::nullopt, so).stats.rms_chief);
  rtt::analysis::OpdOptions oo;
  oo.grid = 17;
  CHECK(e.values[7] == rtt::analysis::opd_map(cs, main, 1, 2, oo).rms);
  CHECK(e.values[8] == 2.5);
  // Target 0, weight 1: the residual is the value.
  for (std::size_t i = 0; i < e.values.size(); ++i) CHECK(e.residuals[i] == e.values[i]);
  // Guards: the same analysis at another wavelength, field or monochromatic differs, so an
  // operand that ignored these settings fails above (#193 review, P2-1).
  CHECK(e.values[1] != *fo.bfl);
  CHECK(e.values[5] != rtt::analysis::spot(cs, main, 2, ref, so).stats.rms_centroid);
  CHECK(e.values[6] != rtt::analysis::spot(cs, main, 2, ref, so).stats.rms_chief);
  CHECK(e.values[7] != rtt::analysis::opd_map(cs, main, 1, ref, oo).rms);
}

TEST_CASE("merit M1: magnification is first_order's lateral magnification", "[optim][merit]") {
  // A finite object 500 mm before the global origin (the stop): the singlet images it.
  System s = singlet();
  s.object.at_infinity = false;
  s.object.distance = Param(500.0);
  FirstOrderOperand m = efl(0.0);
  m.quantity = FirstOrderQuantity::Magnification;
  s.optimization.operands = {m};
  const MaterialLibrary lib;
  const MeritEvaluation e = MeritFunction(s, lib, nullptr).evaluate({});
  REQUIRE(e.valid());
  const rtt::compile::CompiledSystem cs = rtt::compile::compile(s, lib);
  const std::optional<double> expected =
      rtt::paraxial::first_order(cs, *cs.find_path("main"), cs.reference_wavelength())
          .lateral_magnification;
  REQUIRE(expected.has_value());
  CHECK(e.values[0] == *expected);
  CHECK(*expected < 0.0);  // content guard: a real, inverted image
}

TEST_CASE("merit M1: residual sqrt(w) (v - t)", "[optim][merit]") {
  System s = singlet();
  FirstOrderOperand op = efl(80.0);
  op.common.weight = 4.0;
  s.optimization.operands.emplace_back(op);
  const MaterialLibrary lib;
  const MeritEvaluation e = MeritFunction(s, lib, nullptr).evaluate({});
  REQUIRE(e.valid());
  CHECK(e.residuals[0] == 2.0 * (e.values[0] - 80.0));
  CHECK(e.values[0] != 80.0);  // content guard: a non-zero residual
}

TEST_CASE("merit M2: an evaluation equals the system changed by hand", "[optim][merit]") {
  System s = singlet();
  s.configurations = {{"near"}, {"far"}};
  s.parameters = {row("Z", 5.0, true), row("R", std::vector<double>{51.68, 60.0}, true)};
  element(s, 1).pose.position[2] = Param::bound("Z");
  radius(s, 1, 0) = Param::bound("R");
  element(s, 2).pose.position[2].variable = true;  // detector z
  s.aperture.value.variable = true;                // EPD
  rtt::model::RayOperand ray;
  ray.common = common(0.0, 1.0, "far");
  ray.path = "main";
  ray.surface = rtt::model::SurfaceId{"IMG"};
  ray.field = 2;
  ray.py = 1.0;
  s.optimization.operands = {efl(0.0, "near"), efl(0.0, "far"), ray,
                             rtt::model::ParamValueOperand{common(0.0, 1.0, "far"), "R"},
                             rtt::model::ParamValueOperand{common(0.0), "Z"}};
  const MaterialLibrary lib;
  const MeritFunction merit(s, lib, nullptr);
  // ADR 0030, point 5: table rows first (R per configuration), then the model Params.
  const auto& vars = merit.variables();
  REQUIRE(vars.size() == 5);
  CHECK(vars[0].pointer == "/parameters/0/value");
  CHECK(vars[1].pointer == "/parameters/1/values/0");
  CHECK(vars[2].pointer == "/parameters/1/values/1");
  CHECK(vars[3].row.empty());
  CHECK(vars[4].row.empty());
  const std::vector<double> p = {5.5, 50.0, 62.5, 19.0, 104.0};
  // vars[3] and vars[4] in edit-form order: the aperture comes before the tree.
  REQUIRE(vars[3].pointer == "/aperture/value/value");
  const MeritEvaluation e = merit.evaluate(p);
  REQUIRE(e.valid());

  System hand = s;
  hand.parameters[0].form = 5.5;
  hand.parameters[1].form = std::vector<double>{50.0, 62.5};
  hand.aperture.value.value = 19.0;
  element(hand, 2).pose.position[2].value = 104.0;
  const rtt::compile::CompiledSystem near = rtt::compile::compile(hand, lib, 0);
  const rtt::compile::CompiledSystem far = rtt::compile::compile(hand, lib, 1);
  CHECK(e.values[0] == *rtt::paraxial::first_order(near, *near.find_path("main"), 1).efl);
  CHECK(e.values[1] == *rtt::paraxial::first_order(far, *far.find_path("main"), 1).efl);
  CHECK(e.values[0] != e.values[1]);  // content guard: the configurations differ
  const std::uint16_t field = 2;
  const rtt::compile::PathId main = *far.find_path("main");
  rtt::trace::RayBatch rays =
      rtt::trace::make_rays(far, main, std::span(&field, 1), 1, rtt::trace::SinglePupilPoint{0, 1});
  static_cast<void>(rtt::trace::SequentialTracer().trace(far, main, rays));
  const std::uint32_t img = *far.find_surface(rtt::model::SurfaceId{"IMG"});
  CHECK(e.values[2] ==
        far.surfaces()[img]
            .to_local.apply_point({rays.pos_x()[0], rays.pos_y()[0], rays.pos_z()[0]})
            .y());
  CHECK(e.values[3] == 62.5);
  CHECK(e.values[4] == 5.5);
}

TEST_CASE("optimize M3: EFL of a plano-convex lens, analytic R1", "[optim][optimize]") {
  // Paraxial y-nu trace (Greivenkamp, OPTI-201/202, p. 9-2: n'u' = nu - y phi, phi = (n' - n) C)
  // in the environment index n_a (air at the system's temperature and pressure): a ray parallel
  // to the axis at height y gets n u' = -y (n - n_a) / R1 at L1.S1; L1.S2 is plane (phi = 0), so
  // n_a u'' = n u' for every thickness, and Phi = -n_a u'' / y = (n - n_a) / R1 (first_order).
  // EFL = R1 / (n - n_a), linear in R1: target 80 mm gives R1* = 80 (n - n_a), and
  // d = |dEFL/dR1| = 1 / (n - n_a).
  System s = singlet();
  radius(s, 1, 0) = Param(60.0);
  radius(s, 1, 0).variable = true;
  s.optimization.operands = {efl(80.0)};
  OptimizeOptions options;
  options.ftol = 0.0;  // only the step test (or exact zero) ends the run: the bound below holds
  const MaterialLibrary lib;
  const double n_air = environment_index(s, lib);
  OptimResult r = optimize(s, lib, nullptr, options);
  REQUIRE((r.status == LmStatus::ConvergedStep || r.status == LmStatus::ConvergedGradient));
  const double r_star = 80.0 * (kN - n_air);
  const std::vector<double> d = {1.0 / (kN - n_air)};
  const double tol = solution_tolerance(
      d, std::vector<double>{r_star}, r.history.empty() ? 0.0 : r.history.back().mu, options.xtol);
  INFO("tolerance = " << tol);
  REQUIRE(r.variables.size() == 1);
  CHECK(std::abs(r.variables[0].end - r_star) <= tol);
  CHECK(radius(r.system, 1, 0).value == r.variables[0].end);
  CHECK(r.variables[0].changed);
  CHECK(r.diagnostics.empty());
  // The operand table comes from the evaluation of the final state.
  REQUIRE(r.operands.size() == 1);
  // One operand carries the whole merit (100 r^2 / r^2, within a few ulp), or 0 at r = 0.
  const double share = r.operands[0].value == 80.0 ? 0.0 : 100.0;
  CHECK(std::abs(r.operands[0].contribution - share) <= 1e-12);
}

TEST_CASE("optimize M4: two configurations, two independent unknowns", "[optim][optimize]") {
  System s = singlet();
  s.configurations = {{"long"}, {"short"}};
  s.parameters = {row("R", std::vector<double>{60.0, 60.0}, true)};
  radius(s, 1, 0) = Param::bound("R");
  s.optimization.operands = {efl(100.0, "long"), efl(80.0, "short")};
  OptimizeOptions options;
  options.ftol = 0.0;
  const MaterialLibrary lib;
  const double n_air = environment_index(s, lib);
  OptimResult r = optimize(s, lib, nullptr, options);
  REQUIRE((r.status == LmStatus::ConvergedStep || r.status == LmStatus::ConvergedGradient));
  const std::vector<double> p_star = {100.0 * (kN - n_air), 80.0 * (kN - n_air)};
  const std::vector<double> d = {1.0 / (kN - n_air), 1.0 / (kN - n_air)};
  REQUIRE(!r.history.empty());
  const double tol = solution_tolerance(d, p_star, r.history.back().mu, options.xtol);
  INFO("tolerance = " << tol);
  REQUIRE(r.variables.size() == 2);
  CHECK(r.variables[0].pointer == "/parameters/0/values/0");
  CHECK(r.variables[1].pointer == "/parameters/0/values/1");
  CHECK(std::abs(r.variables[0].end - p_star[0]) <= tol);
  CHECK(std::abs(r.variables[1].end - p_star[1]) <= tol);
  // The binding stays; the table holds the result.
  CHECK(radius(r.system, 1, 0).param == std::optional<std::string>("R"));
  CHECK(std::get<std::vector<double>>(r.system.parameters[0].form) ==
        std::vector<double>{r.variables[0].end, r.variables[1].end});
}

TEST_CASE("optimize M5: the result patch", "[optim][optimize]") {
  System s = singlet();
  s.configurations = {{"long"}, {"short"}};
  s.parameters = {row("R", std::vector<double>{60.0, 60.0}, true)};
  radius(s, 1, 0) = Param::bound("R");
  element(s, 2).pose.position[2].variable = true;
  rtt::model::RayOperand ray;
  ray.common = common(0.0);
  ray.path = "main";
  ray.surface = rtt::model::SurfaceId{"IMG"};
  ray.py = 1.0;
  s.optimization.operands = {efl(100.0, "long"), efl(80.0, "short"), ray};
  const MaterialLibrary lib;
  const OptimResult r = optimize(s, lib);
  REQUIRE(r.patch != "[]");
  const rtt::io::PatchResult applied = rtt::io::apply_patch(s, r.patch);
  CHECK(rtt::io::to_json(applied.system) == rtt::io::to_json(r.system));
  const rtt::io::PatchResult back =
      rtt::io::apply_patch(applied.system, applied.inverse, rtt::io::EditCheck::StructureOnly);
  CHECK(rtt::io::to_json(back.system) == rtt::io::to_json(s));

  SECTION("no accepted step: empty patch, bitwise the input") {
    OptimizeOptions none;
    none.max_iterations = 0;
    const OptimResult z = optimize(s, lib, nullptr, none);
    CHECK(z.status == LmStatus::MaxIterations);
    CHECK(z.patch == "[]");
    CHECK(z.system == s);
    CHECK(rtt::io::to_json(z.system) == rtt::io::to_json(s));
  }
}

TEST_CASE("optimize M6: bitwise for 1, 4 and all threads, with and without RunControl",
          "[optim][optimize]") {
  System s = singlet();
  s.configurations = {{"long"}, {"short"}};
  s.parameters = {row("R", std::vector<double>{60.0, 60.0}, true)};
  radius(s, 1, 0) = Param::bound("R");
  element(s, 2).pose.position[2].variable = true;
  rtt::model::SpotRmsOperand spot;
  spot.common = common(0.0, 1.0, "long");
  spot.path = "main";
  s.optimization.operands = {efl(100.0, "long"), efl(80.0, "short"), spot};
  const MaterialLibrary lib;
  const auto run = [&](std::size_t threads, bool control) {
    const tbb::global_control limit(tbb::global_control::max_allowed_parallelism, threads);
    rtt::trace::RunControl c;
    if (control) c.cancel = rtt::trace::CancelToken{};  // active, never requested
    return optimize(s, lib, nullptr, {}, c);
  };
  const OptimResult one = run(1, false);
  for (const std::size_t threads : {std::size_t{1}, std::size_t{4},
                                    static_cast<std::size_t>(tbb::info::default_concurrency())}) {
    for (const bool control : {false, true}) {
      INFO("threads " << threads << ", control " << control);
      const OptimResult other = run(threads, control);
      CHECK(other.patch == one.patch);
      CHECK(other.evaluations == one.evaluations);
      REQUIRE(other.history.size() == one.history.size());
      for (std::size_t k = 0; k < one.history.size(); ++k) {
        CHECK(other.history[k].phi == one.history[k].phi);
      }
    }
  }
  CHECK(one.patch != "[]");  // content guard
}

TEST_CASE("optimize M7: input errors at the start", "[optim][optimize]") {
  const MaterialLibrary lib;
  SECTION("no variable") {
    System s = singlet();
    s.optimization.operands = {efl(80.0)};
    try {
      static_cast<void>(optimize(s, lib));
      FAIL("no OptimError");
    } catch (const OptimError& e) {
      REQUIRE(e.diagnostics().size() == 1);
      CHECK(e.diagnostics()[0].code == "optim.no_variables");
    }
  }
  SECTION("no operand and no generator") {
    System s = singlet();
    radius(s, 1, 0).variable = true;
    try {
      static_cast<void>(optimize(s, lib));
      FAIL("no OptimError");
    } catch (const OptimError& e) {
      REQUIRE(e.diagnostics().size() == 1);
      CHECK(e.diagnostics()[0].code == "optim.no_operands");
    }
  }
  SECTION("neither variables nor operands: both codes") {
    try {
      static_cast<void>(optimize(singlet(), lib));
      FAIL("no OptimError");
    } catch (const OptimError& e) {
      REQUIRE(e.diagnostics().size() == 2);
      CHECK(e.diagnostics()[0].code == "optim.no_variables");
      CHECK(e.diagnostics()[1].code == "optim.no_operands");
    }
  }
  SECTION("magnification with the object at infinity") {
    System s = singlet();
    radius(s, 1, 0).variable = true;
    FirstOrderOperand m = efl(-1.0);
    m.quantity = FirstOrderQuantity::Magnification;
    s.optimization.operands = {efl(80.0), m};
    try {
      static_cast<void>(optimize(s, lib));
      FAIL("no OptimError");
    } catch (const OptimError& e) {
      REQUIRE(e.diagnostics().size() == 1);
      CHECK(e.diagnostics()[0].code == "merit.operand_unsupported");
      CHECK(e.diagnostics()[0].location == "/optimization/operands/1");
    }
  }
  SECTION("an operand on a crystal path (ordinary and extraordinary events)") {
    System s = load("m4/calcite_walkoff.rtt.json");
    make_variable(s, "/position/2");
    FirstOrderOperand op = efl(80.0);
    op.path = "o";
    s.optimization.operands = {op};
    try {
      static_cast<void>(optimize(s, lib));
      FAIL("no OptimError");
    } catch (const OptimError& e) {
      REQUIRE(e.diagnostics().size() == 1);
      CHECK(e.diagnostics()[0].code == "merit.operand_unsupported");
      CHECK(e.diagnostics()[0].location == "/optimization/operands/0");
    }
  }
  SECTION("an undefined value at the start names the operand") {
    // m2/telecentric_4f is afocal: first_order accepts the path, but there is no EFL.
    System s = load("m2/telecentric_4f.rtt.json");
    make_variable(s, "/position/2");
    s.optimization.operands = {efl(80.0)};
    try {
      static_cast<void>(optimize(s, lib));
      FAIL("no exception");
    } catch (const std::invalid_argument& e) {
      CHECK(std::string(e.what()).find("/optimization/operands/0") != std::string::npos);
    }
  }
}

TEST_CASE("optimize M7: an invalid trial is a rejected step with a warning", "[optim][optimize]") {
  // EFL = R1 / (n - n_a) (M3) with target 15 mm wants R1* = 15 (n - n_a) ~ 7.75 mm, but the rim ray
  // (py = 1, height 10 mm at the stop = L1.S1 aperture side) cannot meet a sphere of radius
  // below 10 mm. The first trial, close to the undamped step R1 = 60 -> 7.75 (tau = 1e-3, the
  // problem is linear in R1), therefore has an undefined ray operand: an invalid evaluation,
  // rejected (ADR 0030, point 10). Content guard: the ray operand is valid at the start.
  System s = singlet();
  radius(s, 1, 0) = Param(60.0);
  radius(s, 1, 0).variable = true;
  rtt::model::RayOperand ray;
  ray.common = common(0.0, 1e-6);
  ray.path = "main";
  ray.surface = rtt::model::SurfaceId{"IMG"};
  ray.py = 1.0;
  s.optimization.operands = {efl(15.0), ray};
  const MaterialLibrary lib;
  REQUIRE(MeritFunction(s, lib, nullptr).evaluate(std::vector<double>{60.0}).valid());
  const OptimResult r = optimize(s, lib);
  CHECK(r.failed_evaluations > 0);
  std::size_t warnings = 0;
  for (const auto& d : r.diagnostics) warnings += d.code == "optim.evaluation_failed" ? 1 : 0;
  CHECK(warnings == 1);
}

TEST_CASE("optimize M7: a Jacobian column without a valid evaluation fails the run",
          "[optim][optimize]") {
  // Row E = 1e308 (1 + 1e300 (X - 1.79769)^2), the square written as a product (the grammar has
  // no power), is exactly 1e308 at the start X = 1.79769 and overflows on both sides of it: the
  // difference step h = eps_f^(1/3) max(|X|, 1) is at least eps_M^(1/3) * 1.79769 = 1.1e-5 for
  // any eps_f >= eps_M (ADR 0030, point 9), so 1e300 h^2 >= 1.2e290 and E(X +- h) = inf
  // (evaluated left to right: 1e300 h h stays finite, the product with 1e308 does not). validate
  // reports a non-finite row (parameters.not_finite), so compile throws on both sides: the column
  // of X has no valid evaluation, the run ends with status Failed and the input (ADR 0030, point
  // 10). One invalid side alone would give a one-sided column (addendum #289).
  System s = singlet();
  s.parameters = {row("X", 1.79769, true),
                  row("E", rtt::model::ParameterExpression{
                               "1e308 * (1 + 1e300 * (X - 1.79769) * (X - 1.79769))"})};
  s.optimization.operands = {efl(80.0)};
  const MaterialLibrary lib;
  const OptimResult r = optimize(s, lib);
  CHECK(r.status == LmStatus::Failed);
  CHECK(r.patch == "[]");
  CHECK(r.system == s);
  CHECK(r.failed_evaluations >= 1);
  bool reported = false;
  for (const auto& d : r.diagnostics) {
    reported =
        reported || (d.code == "optim.jacobian_failed" && d.location == "/parameters/0/value");
  }
  CHECK(reported);
}

TEST_CASE("optimize M7: cancellation keeps the last accepted state", "[optim][optimize]") {
  System s = singlet();
  radius(s, 1, 0) = Param(60.0);
  radius(s, 1, 0).variable = true;
  s.optimization.operands = {efl(80.0)};
  const MaterialLibrary lib;
  rtt::trace::CancelToken token;
  token.request_cancel();  // before the start: the run ends with the input
  rtt::trace::RunControl c;
  c.cancel = token;
  const OptimResult r = optimize(s, lib, nullptr, {}, c);
  CHECK(r.status == LmStatus::Cancelled);
  CHECK(r.patch == "[]");
  CHECK(r.system == s);
  CHECK(r.evaluations == 0);  // nothing evaluated (ADR 0030, point 11, addendum #167)
  CHECK(r.operands.empty());
  REQUIRE(r.variables.size() == 1);
  CHECK(r.variables[0].end == 60.0);
  CHECK_FALSE(r.variables[0].changed);

  SECTION("during the first Jacobian: the start state, no final evaluation") {
    rtt::trace::CancelToken during;
    rtt::trace::RunControl d;
    d.cancel = during;
    d.min_interval = std::chrono::milliseconds{0};
    d.progress = [during](const rtt::trace::Progress& p) mutable {
      if (p.stage == "jacobian") during.request_cancel();
    };
    const OptimResult m = optimize(s, lib, nullptr, {}, d);
    CHECK(m.status == LmStatus::Cancelled);
    CHECK(m.patch == "[]");
    CHECK(m.system == s);
    CHECK(m.operands.empty());
    CHECK(m.evaluations >= 2);  // the start check and the solver's start
  }

  SECTION("after the first accepted step: that state, bitwise the run with k_max = K") {
    // #193 review, P2-2 (F8: the best state). The request comes with the progress report of the
    // first solve in stage "optimize"; the solver honours it before its next evaluation and
    // ends with the last accepted state, reached by solve K. The same run without a request but
    // with max_iterations = K ends in that state too (ADR 0030, point 8, step 7).
    rtt::trace::CancelToken after;
    rtt::trace::RunControl d;
    d.cancel = after;
    d.min_interval = std::chrono::milliseconds{0};
    d.progress = [after](const rtt::trace::Progress& p) mutable {
      if (p.stage == "optimize" && p.done >= 1) after.request_cancel();
    };
    const OptimResult m = optimize(s, lib, nullptr, {}, d);
    CHECK(m.status == LmStatus::Cancelled);
    REQUIRE(!m.history.empty());
    REQUIRE(m.history.front().accepted);  // content guard: the first step was taken
    CHECK(m.patch != "[]");
    CHECK(m.system != s);
    CHECK(m.variables[0].changed);
    CHECK(m.operands.empty());  // no final evaluation after the request
    // A solve that started before the request is discarded (ADR 0030, point 11) but counted in
    // the history (k counts every solve, point 8); K is the solve of the last accepted state.
    int k_accepted = 0;
    for (const auto& it : m.history) {
      if (it.accepted) k_accepted = it.k;
    }
    INFO("iterations " << m.iterations << ", last accepted solve " << k_accepted);
    OptimizeOptions k_max;
    k_max.max_iterations = k_accepted;
    const OptimResult limited = optimize(s, lib, nullptr, k_max);
    CHECK(limited.status == LmStatus::MaxIterations);
    CHECK(limited.patch == m.patch);
    CHECK(limited.variables[0].end == m.variables[0].end);
  }
}

TEST_CASE("optimize M8: a bound that excludes the optimum", "[optim][optimize]") {
  System s = singlet();
  radius(s, 1, 0) = Param(60.0);
  radius(s, 1, 0).variable = true;
  radius(s, 1, 0).min = 45.0;  // R1* = 80 (n - n_a) ~ 41.32 mm lies below (M3)
  s.optimization.operands = {efl(80.0)};
  const MaterialLibrary lib;
  const OptimResult r = optimize(s, lib);
  // The run converges against the bound; at_bound is the criterion of ADR 0030, point 5
  // (within 1e-6 max(1, |bound|) of it, bounds.hpp), and the value never leaves the range.
  CHECK((r.status == LmStatus::ConvergedStep || r.status == LmStatus::ConvergedGradient ||
         r.status == LmStatus::ConvergedMerit));
  REQUIRE(r.variables.size() == 1);
  CHECK(r.variables[0].at_bound);
  CHECK(r.variables[0].end >= 45.0);
  bool warned = false;
  for (const auto& d : r.diagnostics) {
    warned =
        warned || (d.code == "optim.parameter_at_bound" && d.location == r.variables[0].pointer);
  }
  CHECK(warned);
}

namespace {

/// An ideal lens f = 50 (ADR 0031) with a baffle of radius 4 behind it in the converging beam,
/// the detector 5 mm behind the focus. The baffle's z is the variable row Z (start `z`, a JSON
/// number); the merit is one rms_spot generator (rings 3, arms 6) and a weak operand
/// param_value Z with target `target` that pulls Z towards one side. The baffle has no optical
/// effect: the generator depends on Z only through which rays it clips (#289).
System baffle_system(const std::string& z, const std::string& target) {
  const std::string json = R"json({
  "schema_version": "0.7.0",
  "name": "baffle behind an ideal lens, issue 289",
  "units": {"length": "mm", "wavelength": "um"},
  "environment": {"medium": "VACUUM"},
  "wavelengths": [{"um": 0.5876, "reference": true}],
  "aperture": {"type": "epd", "value": 10.0},
  "fields": {"points": [{}]},
  "parameters": [{"name": "Z", "value": )json" +
                           z + R"json(, "variable": true}],
  "root": {"type": "assembly", "name": "system", "children": [
    {"type": "stop", "name": "stop", "pose": {"position": [0.0, 0.0, -1.0]},
     "surfaces": [{"id": "STO", "aperture": {"type": "circular", "radius": 10.0}}]},
    {"type": "thin_element", "name": "lens",
     "surfaces": [{"id": "IL", "aperture": {"type": "circular", "radius": 30.0},
                   "interaction": {"type": "ideal_lens", "focal_length": 50.0}}]},
    {"type": "thin_element", "name": "baffle", "pose": {"position": [0.0, 0.0, {"param": "Z"}]},
     "surfaces": [{"id": "B", "aperture": {"type": "circular", "radius": 4.0}}]},
    {"type": "detector", "name": "image", "pose": {"position": [0.0, 0.0, 55.0]},
     "surfaces": [{"id": "IMG", "aperture": {"type": "circular", "radius": 30.0}}]}]},
  "paths": [{"name": "main", "events": "auto"}],
  "optimization": {
    "operands": [{"type": "param_value", "parameter": "Z", "target": )json" +
                           target + R"json(, "weight": 0.01}],
    "generators": [
      {"type": "rms_spot", "path": "main", "reference": "centroid", "rings": 3, "arms": 6}]}
})json";
  return rtt::io::parse_system(json);
}

/// Geometry of baffle_system: the outer ring has rho_3 = sqrt((1 + sqrt(3/5)) / 2) (Gauss-Legendre
/// nodes in rho^2, trace::GaussPupil); behind the ideal lens its 6 rays run to the focus at z = 50
/// at the height 5 rho_3 (50 - z) / 50, so the baffle clips them all for z below
/// 50 (1 - 4 / (5 rho_3)) = 7.535584 mm. The inner rings (rho_2 = sqrt(1/2)) never reach radius
/// 4 behind the lens.
double baffle_edge() {
  const double rho3 = std::sqrt((1.0 + std::sqrt(3.0 / 5.0)) / 2.0);
  return 50.0 * (1.0 - 4.0 / (5.0 * rho3));
}

/// Rays of the generator that do not arrive at the value z of the row.
std::size_t lost_at(const System& s, double z) {
  const MaterialLibrary lib;
  return MeritFunction(s, lib, nullptr).evaluate(std::vector<double>{z}).generators.at(0).rays_lost;
}

bool reported(const OptimResult& r, std::string_view code, std::string_view text) {
  return std::any_of(r.diagnostics.begin(), r.diagnostics.end(), [&](const auto& d) {
    return d.code == code && d.message.find(text) != std::string::npos;
  });
}

/// A run that ended by one of the convergence tests (not Failed, MaxIterations or Cancelled).
bool converged(LmStatus s) {
  return s == LmStatus::ConvergedGradient || s == LmStatus::ConvergedStep ||
         s == LmStatus::ConvergedMerit;
}

}  // namespace

TEST_CASE("optimize #289: generator rays lost at the edge make the evaluation invalid",
          "[optim][optimize]") {
  // baffle_system from Z = 8 with the pull towards Z = 7, beyond the clip of the outer ring at
  // 7.535584. All 18 rays arrive at the start, and that set holds for the run (ADR 0030, addendum
  // #289): every trial and difference point below the edge is invalid. A difference point there
  // makes the column one-sided (from above), a trial there is rejected, so the run moves towards
  // the edge and stops on its open side with all rays. Before #289 the clip lowered the merit
  // (the rays farthest from the centroid of the defocused spot drop out with residuals 0), and
  // the run went into it and ended with 6 lost rays.
  const System s = baffle_system("8.0", "7.0");
  REQUIRE(lost_at(s, 8.0) == 0);
  // Content guard: the edge lies where the comment says.
  REQUIRE(lost_at(s, baffle_edge() + 1e-6) == 0);
  REQUIRE(lost_at(s, baffle_edge() - 1e-6) == 6);

  const OptimResult r = optimize(s, MaterialLibrary{});
  INFO("status " << static_cast<int>(r.status));
  CHECK(converged(r.status));
  REQUIRE(r.variables.size() == 1);
  CHECK(r.variables[0].end > baffle_edge());
  CHECK(r.variables[0].end < 8.0);  // content: the pull moved Z towards the edge
  REQUIRE(r.generators.size() == 1);
  CHECK(r.generators[0].rays_launched == 18);
  CHECK(r.generators[0].rays_lost == 0);
  CHECK(r.failed_evaluations >= 1);
  // The suffix of the start-set rule (the base text also names a changed ray set).
  CHECK(reported(r, "optim.evaluation_failed", "differed from the start"));
  CHECK_FALSE(reported(r, "optim.rays_lost", ""));
}

TEST_CASE("optimize #289: generator rays that come back make the evaluation invalid",
          "[optim][optimize]") {
  // As above from Z = 7 with the pull towards Z = 8: at the start the outer ring is clipped
  // (12 of 18 rays arrive), and that set holds for the run. Above the edge the ring would come
  // back: invalid as well (variant A of #289; rays jumping from 0 to their deviation would make
  // the column worthless and change the centroid). The run stops on the clipped side of the edge,
  // and the rays lost at the start stay out and are reported. Before #289 the run crossed the
  // edge and ended with all rays.
  const System s = baffle_system("7.0", "8.0");
  REQUIRE(lost_at(s, 7.0) == 6);
  REQUIRE(lost_at(s, baffle_edge() + 1e-6) == 0);  // content guard: the comeback

  const OptimResult r = optimize(s, MaterialLibrary{});
  INFO("status " << static_cast<int>(r.status));
  CHECK(converged(r.status));
  REQUIRE(r.variables.size() == 1);
  CHECK(r.variables[0].end < baffle_edge());
  CHECK(r.variables[0].end > 7.0);  // content: the pull moved Z towards the edge
  REQUIRE(r.generators.size() == 1);
  CHECK(r.generators[0].rays_lost == 6);
  CHECK(r.failed_evaluations >= 1);
  // The suffix of the start-set rule (the base text also names a changed ray set).
  CHECK(reported(r, "optim.evaluation_failed", "differed from the start"));
  CHECK(reported(r, "optim.rays_lost", "at the start"));
}

namespace {

/// baffle_system with the generator replaced by one operand after the pull (operand 1): spot_rms
/// (hexapolar rings 3) or opd_rms (grid 9). Both reach the baffle only with their outer rays: the
/// hexapolar ring 3 (pupil radius 1) and the four grid points at radius 1 run behind the lens at
/// the height 5 (50 - z) / 50 and are clipped for z < 10 (#299). The next rays inward (ring 2 at
/// radius 2/3, grid points at sqrt(0.75^2 + 0.5^2) = 0.901): ring 2 never (its height stays
/// below 4, also in the parallel beam before the lens), the grid points only for z < 5.6.
System baffle_operand_system(const std::string& z, const std::string& target, bool opd) {
  System s = baffle_system(z, target);
  s.optimization.generators.clear();
  if (opd) {
    rtt::model::OpdRmsOperand o;
    o.path = "main";
    o.grid = 9;
    o.common.weight = 1e-4;  // about 12 waves of defocus: a residual of the order of the pull
    s.optimization.operands.emplace_back(o);
  } else {
    rtt::model::SpotRmsOperand o;
    o.path = "main";
    o.rings = 3;
    s.optimization.operands.emplace_back(o);
  }
  return s;
}

/// The ray set of operand 1 at the value z of the row.
std::vector<std::uint8_t> operand_mask(const System& s, double z) {
  const MaterialLibrary lib;
  return MeritFunction(s, lib, nullptr).evaluate(std::vector<double>{z}).operand_arrived.at(1);
}

std::size_t zeros(const std::vector<std::uint8_t>& mask) {
  return static_cast<std::size_t>(std::count(mask.begin(), mask.end(), std::uint8_t{0}));
}

}  // namespace

TEST_CASE("merit #299: operand_arrived holds the ray set of spot_rms and opd_rms",
          "[optim][merit]") {
  for (const bool opd : {false, true}) {
    INFO("opd_rms " << opd);
    const System s = baffle_operand_system("11.0", "9.0", opd);
    const std::size_t clipped = opd ? std::size_t{4} : std::size_t{18};
    const std::vector<std::uint8_t> open = operand_mask(s, 11.0);
    REQUIRE(!open.empty());
    CHECK(zeros(open) == 0);
    const std::vector<std::uint8_t> in = operand_mask(s, 9.0);
    REQUIRE(in.size() == open.size());
    CHECK(zeros(in) == clipped);
    // Content guard: the edge lies where the comment of baffle_operand_system says.
    CHECK(zeros(operand_mask(s, 10.0 + 1e-6)) == 0);
    CHECK(zeros(operand_mask(s, 10.0 - 1e-6)) == clipped);
    // param_value has no ray set.
    const MaterialLibrary lib;
    const MeritEvaluation e = MeritFunction(s, lib, nullptr).evaluate(std::vector<double>{9.0});
    REQUIRE(e.operand_arrived.size() == 2);
    CHECK(e.operand_arrived[0].empty());
  }
  // spot_rms in trace order: centre, rings 1 and 2 (1 + 6 + 12 = 19 rays), then ring 3.
  const std::vector<std::uint8_t> spot =
      operand_mask(baffle_operand_system("11.0", "9.0", false), 9.0);
  REQUIRE(spot.size() == 37);
  for (std::size_t i = 0; i < spot.size(); ++i) CHECK(spot[i] == (i < 19 ? 1 : 0));
}

TEST_CASE("optimize #299: spot_rms and opd_rms rays lost at the edge make the evaluation invalid",
          "[optim][optimize]") {
  // As "optimize #289: generator rays lost at the edge" with a spot_rms or opd_rms operand
  // instead of the generator: from Z = 11 with the pull towards Z = 9, beyond the clip at 10. The
  // set of the operand's rays at the start holds for the run (ADR 0030, addendum #299), so the
  // run stops on the open side of the edge. Before #299 the clipped rays fell silently out of the
  // RMS, and the run went into the clip.
  for (const bool opd : {false, true}) {
    INFO("opd_rms " << opd);
    const System s = baffle_operand_system("11.0", "9.0", opd);
    REQUIRE(zeros(operand_mask(s, 11.0)) == 0);
    const OptimResult r = optimize(s, MaterialLibrary{});
    INFO("status " << static_cast<int>(r.status));
    CHECK(converged(r.status));
    REQUIRE(r.variables.size() == 1);
    CHECK(r.variables[0].end > 10.0);
    CHECK(r.variables[0].end < 11.0);  // content: the pull moved Z towards the edge
    CHECK(zeros(operand_mask(s, r.variables[0].end)) == 0);
    CHECK(r.failed_evaluations >= 1);
    CHECK(reported(r, "optim.evaluation_failed", "differed from the start"));
    CHECK_FALSE(reported(r, "optim.rays_lost", ""));
  }
}

TEST_CASE("optimize #299: spot_rms and opd_rms rays that come back make the evaluation invalid",
          "[optim][optimize]") {
  // From Z = 9 (clipped) with the pull towards Z = 11: the rays lost at the start stay out, the
  // run stops on the clipped side, and optim.rays_lost names the operand. Before #299 the run
  // crossed the edge and the rays came back.
  for (const bool opd : {false, true}) {
    INFO("opd_rms " << opd);
    const System s = baffle_operand_system("9.0", "11.0", opd);
    const std::vector<std::uint8_t> start = operand_mask(s, 9.0);
    REQUIRE(zeros(start) == (opd ? std::size_t{4} : std::size_t{18}));
    const OptimResult r = optimize(s, MaterialLibrary{});
    INFO("status " << static_cast<int>(r.status));
    CHECK(converged(r.status));
    REQUIRE(r.variables.size() == 1);
    CHECK(r.variables[0].end < 10.0);
    CHECK(r.variables[0].end > 9.0);  // content: the pull moved Z towards the edge
    CHECK(r.failed_evaluations >= 1);
    CHECK(reported(r, "optim.evaluation_failed", "differed from the start"));
    const std::string text = std::to_string(zeros(start)) + " of " + std::to_string(start.size()) +
                             " rays of the operand were lost";
    CHECK(std::any_of(r.diagnostics.begin(), r.diagnostics.end(), [&](const auto& d) {
      return d.code == "optim.rays_lost" && d.location == "/optimization/operands/1" &&
             d.message.find(text) != std::string::npos;
    }));
  }
}

TEST_CASE("aperture as Param: a bound stop radius traces bitwise like the number (ADR 0050)",
          "[optim][merit]") {
  System plain = singlet();
  plain.aperture = {rtt::model::SystemApertureType::StopSize, Param(0.0)};
  rtt::model::RayOperand marginal;
  marginal.common = common(0.0);
  marginal.path = "main";
  marginal.surface = rtt::model::SurfaceId{"IMG"};
  marginal.field = 2;
  marginal.py = 1.0;
  rtt::model::SpotRmsOperand spot;
  spot.common = common(0.0);
  spot.path = "main";
  spot.field = 1;
  spot.rings = 4;
  plain.optimization.operands = {marginal, spot};
  System bound = plain;
  bound.parameters = {row("R_STOP", 10.0)};
  std::get<rtt::model::CircularAperture>(*element(bound, 0).surfaces[0].aperture).radius =
      Param::bound("R_STOP");
  const MaterialLibrary lib;
  const MeritEvaluation a = MeritFunction(plain, lib, nullptr).evaluate({});
  const MeritEvaluation b = MeritFunction(bound, lib, nullptr).evaluate({});
  REQUIRE(a.values.size() == 2);
  // Content guard: the marginal ray reaches the image off the axis, the spot is not a point.
  CHECK(std::abs(a.values[0]) > 1e-3);
  CHECK(a.values[1] > 0.0);
  CHECK(a.values == b.values);
}

TEST_CASE("aperture as Param: optimize the stop radius at stop_size (#281 d, ADR 0050)",
          "[optim][optimize]") {
  // With stop_size and real aiming the ray at pupil coordinate p meets the stop at p R_s within
  // kAimTolerance (ADR 0032, addendum #229), and R_s is the radius of the stop aperture. So the
  // operand ray_y at the stop for py = 1 is the radius r itself: target 6 gives r* = 6, d = 1.
  System s = singlet();
  s.aperture = {rtt::model::SystemApertureType::StopSize, Param(0.0)};
  const std::string pointer = make_variable(s, "/aperture/radius");
  CHECK(pointer == "/root/children/0/surfaces/0/aperture/radius");
  rtt::model::RayOperand rim;
  rim.common = common(6.0);
  rim.path = "main";
  rim.surface = rtt::model::SurfaceId{"STO"};
  rim.py = 1.0;
  s.optimization.operands = {rim};
  OptimizeOptions options;
  options.ftol = 0.0;
  const MaterialLibrary lib;
  OptimResult r = optimize(s, lib, nullptr, options);
  REQUIRE((r.status == LmStatus::ConvergedStep || r.status == LmStatus::ConvergedGradient));
  REQUIRE(r.variables.size() == 1);
  const double tol =
      solution_tolerance(std::vector<double>{1.0}, std::vector<double>{6.0},
                         r.history.empty() ? 0.0 : r.history.back().mu, options.xtol) +
      2.0 * rtt::trace::kAimTolerance;
  INFO("tolerance = " << tol << ", end = " << r.variables[0].end);
  CHECK(std::abs(r.variables[0].end - 6.0) <= tol);
  CHECK(std::get<rtt::model::CircularAperture>(*element(r.system, 0).surfaces[0].aperture)
            .radius.value == r.variables[0].end);
  CHECK(r.variables[0].changed);
}

// --- Exact constraints (#196, ADR 0056) ---------------------------------------------------------

namespace {

rtt::model::ParamValueOperand constraint_on(std::string parameter, double target) {
  rtt::model::ParamValueOperand o;
  o.parameter = std::move(parameter);
  o.common.target = target;
  o.common.constraint = rtt::model::ConstraintKind::Equal;
  return o;
}

bool has(const std::vector<rtt::model::Diagnostic>& d,
         std::string_view code,
         std::string_view location) {
  return std::any_of(d.begin(), d.end(), [&](const rtt::model::Diagnostic& x) {
    return x.code == code && x.location == location;
  });
}

}  // namespace

TEST_CASE("optimize: a constraint on a parameter row is met exactly", "[optim][196]") {
  // Rows X (variable) and the radius R1 of the singlet; minimize (efl - 80)^2 subject to X = 2:
  // X does not act on the efl, so the run moves R1 for the efl and X to 2 by the start projection
  // (a linear constraint, exact in one correction). The result table marks the constraint.
  System s = singlet();
  radius(s, 1, 0).variable = true;
  s.parameters = {row("X", 1.0, true)};
  s.optimization.operands = {efl(80.0), constraint_on("X", 2.0)};
  const MaterialLibrary lib;
  const OptimResult r = optimize(s, lib);
  REQUIRE(r.status != LmStatus::Failed);
  REQUIRE(r.operands.size() == 2);
  CHECK(std::abs(r.operands[1].value - 2.0) <= 1e-12 * 2.0);
  CHECK(r.operands[1].constraint);
  CHECK(r.operands[1].weight == 0.0);
  CHECK(r.operands[1].contribution == 0.0);
  CHECK_FALSE(r.operands[0].constraint);
  CHECK(r.operands[0].weight == 1.0);
  CHECK(std::abs(r.operands[0].value - 80.0) < 1e-6);  // content guard: the efl is reached too
  CHECK_FALSE(has(r.diagnostics, "optim.constraint_violated", "/optimization/operands/1"));
}

TEST_CASE("optimize: errors of exact constraints at the start", "[optim][196]") {
  const MaterialLibrary lib;
  const auto codes = [&](const System& s) {
    try {
      static_cast<void>(optimize(s, lib));
    } catch (const OptimError& e) {
      return e.diagnostics();
    }
    return std::vector<rtt::model::Diagnostic>{};
  };
  SECTION("more constraints than variables") {
    System s = singlet();
    s.parameters = {row("X", 1.0, true), row("Y", 1.0, false)};
    s.optimization.operands = {efl(80.0), constraint_on("X", 2.0), constraint_on("Y", 1.0)};
    CHECK(has(codes(s), "optim.constraints_too_many", "/optimization"));
  }
  SECTION("only constraints: nothing to minimize") {
    System s = singlet();
    s.parameters = {row("X", 1.0, true)};
    s.optimization.operands = {constraint_on("X", 2.0)};
    CHECK(has(codes(s), "optim.no_operands", ""));
  }
  SECTION("a constraint that cannot be met: E = X X = -1") {
    System s = singlet();
    s.parameters = {row("X", 1.0, true), row("E", rtt::model::ParameterExpression{"X * X"})};
    s.optimization.operands = {efl(80.0), constraint_on("E", -1.0)};
    CHECK(has(codes(s), "optim.constraint_infeasible", "/optimization/operands/1"));
  }
}

TEST_CASE("optimize: dependent constraints fail the run", "[optim][196]") {
  // X = 1.5 and D = 2 X = 3 agree but are linearly dependent: the projection of the start finds
  // C D^-2 C^T singular (ADR 0056, point 2), the run ends with status Failed and the input.
  System s = singlet();
  radius(s, 1, 0).variable = true;
  s.parameters = {row("X", 1.0, true), row("D", rtt::model::ParameterExpression{"2 * X"})};
  s.optimization.operands = {efl(80.0), constraint_on("X", 1.5), constraint_on("D", 3.0)};
  const MaterialLibrary lib;
  const OptimResult r = optimize(s, lib);
  CHECK(r.status == LmStatus::Failed);
  CHECK(r.patch == "[]");
  CHECK(has(r.diagnostics, "optim.constraints_dependent", "/optimization"));
}

TEST_CASE("optimize: a constraint missed in the final state is a warning", "[optim][196]") {
  // The start Jacobian has no valid column (row E as in "a Jacobian column without a valid
  // evaluation fails the run" above), so the run fails before the start is projected and the
  // constraint X = 2 stays at X = 1.79769 (ADR 0056, point 7).
  System s = singlet();
  s.parameters = {row("X", 1.79769, true),
                  row("E", rtt::model::ParameterExpression{
                               "1e308 * (1 + 1e300 * (X - 1.79769) * (X - 1.79769))"})};
  s.optimization.operands = {efl(80.0), constraint_on("X", 2.0)};
  const MaterialLibrary lib;
  const OptimResult r = optimize(s, lib);
  CHECK(r.status == LmStatus::Failed);
  CHECK(has(r.diagnostics, "optim.constraint_violated", "/optimization/operands/1"));
}

TEST_CASE("optimize: several constraints around an ordinary operand", "[optim][196]") {
  // Order of the file: constraint X = 2, efl (ordinary), constraint Y = 3. The solver takes the
  // constraints last (ADR 0056, point 8); the table keeps the file order, and an infeasible
  // constraint is reported at its own pointer, here the second (E = Y Y = -1 instead of Y = 3).
  System s = singlet();
  radius(s, 1, 0).variable = true;
  s.parameters = {row("X", 1.0, true), row("Y", 1.0, true)};
  s.optimization.operands = {constraint_on("X", 2.0), efl(80.0), constraint_on("Y", 3.0)};
  const MaterialLibrary lib;
  const OptimResult r = optimize(s, lib);
  REQUIRE(r.status != LmStatus::Failed);
  REQUIRE(r.operands.size() == 3);
  CHECK(r.operands[0].constraint);
  CHECK_FALSE(r.operands[1].constraint);
  CHECK(r.operands[2].constraint);
  CHECK(std::abs(r.operands[0].value - 2.0) <= 1e-12 * 2.0);
  CHECK(std::abs(r.operands[2].value - 3.0) <= 1e-12 * 3.0);
  CHECK(std::abs(r.operands[1].value - 80.0) < 1e-6);
  CHECK(r.operands[1].contribution == 100.0);  // the only part of F
  // An infeasible second constraint is named at its pointer.
  System bad = s;
  bad.parameters.push_back(row("E", rtt::model::ParameterExpression{"Y * Y"}));
  bad.optimization.operands[2] = constraint_on("E", -1.0);
  try {
    static_cast<void>(optimize(bad, lib));
    FAIL("no OptimError");
  } catch (const OptimError& e) {
    CHECK(has(e.diagnostics(), "optim.constraint_infeasible", "/optimization/operands/2"));
  }
}

TEST_CASE("optimize: a variable stalled by a tiny start value is reported (#448)",
          "[optim][optimize]") {
  // ADR 0030, addendum #448: m5/singlet_solve with the curvature row C1 started at 1e-18 instead
  // of 0.0097: its difference step 1e-21 does not change the merit function, C1 stays, and the
  // result carries the warning optim.variable_stalled at the pointer of the row. Started at its
  // file value, C1 moves and there is no such warning (content guard).
  System s = load("m5/singlet_solve.rtt.json");
  REQUIRE(s.parameters[3].name == "C1");
  const auto stalled = [](const rtt::optim::OptimResult& r) {
    for (const auto& d : r.diagnostics) {
      if (d.code == "optim.variable_stalled") return d.location;
    }
    return std::string();
  };
  const rtt::optim::OptimResult normal = rtt::optim::optimize(s, MaterialLibrary{});
  CHECK(stalled(normal).empty());
  REQUIRE_FALSE(normal.variables.empty());
  CHECK(normal.variables[0].changed);
  s.parameters[3].form = 1e-18;
  const rtt::optim::OptimResult tiny = rtt::optim::optimize(s, MaterialLibrary{});
  CHECK(stalled(tiny) == "/parameters/3/value");
  CHECK_FALSE(tiny.variables[0].changed);
}
