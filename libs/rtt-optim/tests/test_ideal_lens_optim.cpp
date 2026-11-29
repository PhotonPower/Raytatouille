// A variable focal length of an ideal lens that reaches f = 0 during optimization (#178, review
// of #217 by f2): compile rejects f = 0 (interaction.focal_length_invalid), so that evaluation is
// invalid (ADR 0030, point 10) and the run ends without an exception.

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <optional>
#include <string>
#include <variant>

#include "rtt/io/json_io.hpp"
#include "rtt/material/material.hpp"
#include "rtt/model/model.hpp"
#include "rtt/optim/optimize.hpp"

using rtt::model::Element;
using rtt::model::IdealLens;
using rtt::model::Param;
using rtt::model::System;
using rtt::optim::LmStatus;
using rtt::optim::OptimResult;

namespace {

bool has(const OptimResult& r, const std::string& code, const std::string& location) {
  for (const rtt::model::Diagnostic& d : r.diagnostics) {
    if (d.code == code && d.location == location) return true;
  }
  return false;
}

}  // namespace

TEST_CASE("ideal lens: an evaluation at f = 0 is invalid, the run ends without exception",
          "[optim][ideal]") {
  // The focal length is bound to the row F = X - K of the parameter table, X a variable row with
  // start 1 and K = 1 - h. The Jacobian steps the unbounded X by h = cbrt(eps_f) max(|theta|, s)
  // with s = |theta| at the start = 1 (levenberg_marquardt.cpp; ADR 0030, addendum #448), so
  // theta - h = 1 - h = K and F = 0 exactly, provided the test has the same h as the solver to the
  // last bit. Both therefore call cbrt at run time on the same value (volatile: no folding by the
  // compiler, which rounds correctly while a C library need not; GCC 13 -O3 folded
  // cbrt(kMeritPrecision) in CI). No exactness of cbrt is assumed: glibc's cbrt is not correctly
  // rounded, even for an exact cube such as 2^-30.
  // The operand is a ray of a path that bypasses the lenses (STO -> IMG): every evaluation
  // compiles the whole system, the lens included, so only f = 0 fails. Only the side theta - h of
  // the Jacobian column is invalid, so the column is one-sided (ADR 0030, addendum #289) and 0,
  // because the operand does not depend on f: g = 0, the run ends with ConvergedGradient at the
  // start, and the invalid evaluation is still reported.
  System s = rtt::io::load_system(std::string(RTT_REFERENCE_DIR) + "/r2/ideal_lens.rtt.json");
  rtt::optim::OptimizeOptions options;
  volatile double eps_f = rtt::optim::kMeritPrecision;  // not a constant for the compiler
  options.function_precision = eps_f;
  const double h = std::cbrt(static_cast<double>(eps_f));
  // K as the solver's theta - h: theta_0 = 1 = s, so h_solver = h max(|1|, 1) = h, and the
  // expression X - K is exactly 0 at X = 1 - h. The content guard is the failed evaluation below.
  const double k = 1.0 - h * std::max(std::abs(1.0), 1.0);
  REQUIRE(h < 1.0);
  rtt::model::ParameterRow x;
  x.name = "X";
  x.form = 1.0;
  x.variable = true;
  rtt::model::ParameterRow kr;
  kr.name = "K";
  kr.form = k;
  rtt::model::ParameterRow fr;
  fr.name = "F";
  fr.form = rtt::model::ParameterExpression{"X - K"};
  s.parameters = {x, kr, fr};
  const Param f = Param::bound("F");
  std::get<IdealLens>(std::get<Element>(s.root.children[1].value).surfaces[0].interaction)
      .focal_length = f;
  using rtt::model::EventKind;
  using rtt::model::SurfaceId;
  s.paths.push_back(
      {"free",
       false,
       {{SurfaceId{"STO"}, EventKind::Transmit, 0}, {SurfaceId{"IMG"}, EventKind::Transmit, 0}}});
  rtt::model::RayOperand op;
  op.path = "free";
  op.surface = SurfaceId{"IMG"};
  op.py = 1.0;
  op.common.target = 0.0;
  s.optimization.operands = {op};

  OptimResult r;
  REQUIRE_NOTHROW(r = rtt::optim::optimize(s, rtt::material::MaterialLibrary{}, nullptr, options));
  CHECK(r.status == LmStatus::ConvergedGradient);
  CHECK(r.failed_evaluations >= 1);
  CHECK(has(r, "optim.evaluation_failed", "/optimization"));
  CHECK_FALSE(has(r, "optim.jacobian_failed", "/parameters/0/value"));
  // The result is the last accepted state, the input.
  CHECK(r.system == s);
  CHECK(r.patch == "[]");
}
