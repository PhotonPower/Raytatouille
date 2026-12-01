// Selection rules and minimax curvature (#471 part B; ADR 0059, point 8; selection.hpp).
//
// Reference file selection_rules (Fieldtracing): the method per row of table tab:selection at
// epsilon = 2 %, exact. The decision table of Fieldtracing tests/test_plan.py, one case per row.
// The minimax fits against hand values: a line through two points equioscillates (Chebyshev
// alternation: the optimum has equal residuals of alternating sign); a quadratic phase is
// reproduced exactly; no perturbation of the optimum lowers the largest residual (the problem
// is convex); and the aplanatic exit field of the paper's example (section 7.5: f = 21.65 mm,
// a = 12.5 mm, lambda = 0.5 um) gives the minimax curvature -521 1/mm² and the residual gradient
// 230 1/mm of the paper over a cloud of 10981 samples (the subset grows).

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "field_reference.hpp"
#include "rtt/field/field.hpp"
#include "rtt/field/selection.hpp"
#include "simplex.hpp"

using rtt::field::CurvatureFit;
using rtt::field::Mat2;
using rtt::field::Method;
using rtt::field::Situation;
using rtt::field::Vec2;
using rtt::field::test::Array;
using rtt::field::test::decode_array;
using rtt::field::test::load_field_reference;

namespace {

constexpr double kPi = std::numbers::pi;

Situation strong() {
  Situation s;
  s.fresnel_min = 500.0;
  s.fresnel_max = 600.0;
  s.fresnel_number = 95.0;
  return s;
}

double max_residual(const std::vector<Vec2>& p, const std::vector<Vec2>& g, const Mat2& c) {
  double worst = 0.0;
  for (std::size_t i = 0; i < p.size(); ++i) {
    worst = std::max(worst, (g[i] - c * p[i]).cwiseAbs().maxCoeff());
  }
  return worst;
}

/// Centre plus rings j = 1..rings with 6 j points on radius j / rings (Fieldtracing
/// tests/test_example_7_5.py, polar_cloud).
std::vector<Vec2> polar_cloud(double radius, int rings) {
  std::vector<Vec2> pts{Vec2::Zero()};
  for (int j = 1; j <= rings; ++j) {
    const double r = radius * j / rings;
    for (int i = 0; i < 6 * j; ++i) {
      const double phi = 2.0 * kPi * i / (6.0 * j);
      pts.emplace_back(r * std::cos(phi), r * std::sin(phi));
    }
  }
  return pts;
}

}  // namespace

TEST_CASE("simplex: textbook answers of Ferguson, Linear Programming", "[field][selection]") {
  // T. S. Ferguson, Linear Programming, A Concise Introduction (UCLA), section 7.3, Exercise 3:
  // the Chebyshev point of psi_1 = y1 + y2 - 1, psi_2 = 2 y1 - y2 + 1, psi_3 = y1 - y2 - 2 is
  // y = (0, -1/2) with the value 3/2. As the program (13): minimise mu subject to +-psi_j <= mu.
  {
    const std::vector<double> c{0.0, 0.0, 1.0};
    const std::vector<double> a{1.0,  1.0, -1.0, -1.0, -1.0, -1.0, 2.0,  -1.0, -1.0,
                                -2.0, 1.0, -1.0, 1.0,  -1.0, -1.0, -1.0, 1.0,  -1.0};
    const std::vector<double> b{1.0, -1.0, -1.0, 1.0, 2.0, -2.0};
    const rtt::field::detail::LinearProgramResult r = rtt::field::detail::minimize_free(c, a, b);
    REQUIRE(r.ok);
    CHECK(std::abs(r.x[0]) < 1e-14);
    CHECK(std::abs(r.x[1] + 0.5) < 1e-14);
    CHECK(std::abs(r.value - 1.5) < 1e-14);
  }
  // section 6, Example 1, the program that cycles under the plain pivot rules: maximise 3 x1 -
  // 5 x2 + x3 - 2 x4 subject to x >= 0, x1 - 2 x2 - x3 + 2 x4 <= 0, 2 x1 - 3 x2 - x3 + x4 <= 0,
  // x3 <= 1. Optimum 2.5 at (1/2, 0, 1, 0) (all vertices enumerated in #471). A degenerate
  // program; the simplex here runs on its dual, so this is a check of the answer, not of the
  // smallest-subscript rule itself.
  {
    const std::vector<double> c{-3.0, 5.0, -1.0, 2.0};
    const std::vector<double> a{1.0, -2.0, -1.0, 2.0, 2.0, -3.0, -1.0, 1.0,  0.0, 0.0,
                                1.0, 0.0,  -1.0, 0.0, 0.0, 0.0,  0.0,  -1.0, 0.0, 0.0,
                                0.0, 0.0,  -1.0, 0.0, 0.0, 0.0,  0.0,  -1.0};
    const std::vector<double> b{0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0};
    const rtt::field::detail::LinearProgramResult r = rtt::field::detail::minimize_free(c, a, b);
    REQUIRE(r.ok);
    CHECK(std::abs(r.value + 2.5) < 1e-14);
    CHECK(std::abs(r.x[0] - 0.5) < 1e-14);
    CHECK(std::abs(r.x[2] - 1.0) < 1e-14);
  }
  // unbounded: minimise x subject to x <= 1 only
  const std::vector<double> c1{1.0};
  const std::vector<double> a1{1.0};
  const std::vector<double> b1{1.0};
  CHECK_FALSE(rtt::field::detail::minimize_free(c1, a1, b1).ok);
  // infeasible: x <= -1 and -x <= -1
  const std::vector<double> a2{1.0, -1.0};
  const std::vector<double> b2{-1.0, -1.0};
  CHECK_FALSE(rtt::field::detail::minimize_free(c1, a2, b2).ok);
}

TEST_CASE("selection_rules: the method of every row against the reference file",
          "[field][selection]") {
  const auto r =
      load_field_reference(std::string(RTT_REFERENCE_DIR) + "/field/selection_rules.result.json");
  const double eps = r.parameters.at("tolerance").get<double>();
  const auto cases = r.inputs.at("cases").get<std::vector<std::string>>();
  const Array figures = decode_array(r.inputs.at("figures"), "/inputs/figures");
  const auto methods = r.expected.at("methods").get<std::vector<std::string>>();
  REQUIRE(cases.size() == 7);
  REQUIRE(figures.shape == std::vector<std::size_t>{7, 5});
  for (std::size_t i = 0; i < cases.size(); ++i) {
    INFO(cases[i]);
    Situation s;
    s.fresnel_min = figures.real[5 * i];
    s.fresnel_max = figures.real[5 * i + 1];
    s.edge_ratio = figures.real[5 * i + 2];
    s.target_fresnel = figures.real[5 * i + 3];
    s.fresnel_number = figures.real[5 * i + 4];
    // the figures the file does not hold (Fieldtracing tools/reference_cases.py)
    if (cases[i] == "interface") {
      s.interface = true;
      s.curvature_radius_mm = 5.0;
      s.wavelength_mm = 5e-4;
    }
    if (cases[i] == "near_edge") {
      s.fft_samples = 3e3;
      s.sft_samples = 500.0;
    }
    CHECK(rtt::field::method_name(rtt::field::select_method(s, eps).method) == methods[i]);
  }
  // content guard: all seven methods with an operator or a rule are distinct
  CHECK(methods == std::vector<std::string>{"lpia", "geometric", "sft", "fft", "mixed", "debye",
                                            "rayleigh_sommerfeld"});
}

TEST_CASE("select_method: the decision table of Fieldtracing", "[field][selection]") {
  struct Row {
    const char* name;
    Situation s;
    Method expected;
  };
  Situation interface;
  interface.interface = true;
  interface.curvature_radius_mm = 5.0;
  interface.wavelength_mm = 5e-4;
  Situation tiny = interface;
  tiny.curvature_radius_mm = 0.01;
  Situation away = strong();
  away.target_fresnel = 300.0;
  Situation near_edge = away;
  near_edge.edge_ratio = 0.3;
  Situation sft = near_edge;
  sft.fft_samples = 3e3;
  sft.sft_samples = 500.0;
  Situation fft = near_edge;
  fft.fft_samples = 500.0;
  fft.sft_samples = 3e3;
  Situation between;
  between.fresnel_min = 20.0;
  between.fresnel_max = 30.0;
  between.target_fresnel = 300.0;
  between.sft_samples = 500.0;
  Situation weak;
  weak.fresnel_min = 0.0;
  weak.fresnel_max = 0.5;
  Situation mixed;
  mixed.fresnel_min = 0.0;
  mixed.fresnel_max = 600.0;
  Situation caustic = strong();
  caustic.target_fresnel = 0.01;
  Situation small_nf;
  small_nf.fresnel_min = 60.0;
  small_nf.fresnel_max = 70.0;
  small_nf.fresnel_number = 11.0;
  small_nf.target_fresnel = 0.01;
  const std::array<Row, 10> rows = {{
      {"interface", interface, Method::Lpia},
      {"interface, R ~ lambda", tiny, Method::Rigorous},
      {"strong, away from edges", away, Method::Geometric},
      {"strong, near an edge", sft, Method::Sft},
      {"near an edge, FFT cheaper", fft, Method::Fft},
      {"F between 1 and 1/eps", between, Method::Sft},
      {"weakly curved", weak, Method::Fft},
      {"mixed", mixed, Method::Mixed},
      {"target near a caustic", caustic, Method::Debye},
      {"focus, small Fresnel number", small_nf, Method::RayleighSommerfeld},
  }};
  for (const Row& row : rows) {
    const rtt::field::Selection got = rtt::field::select_method(row.s, 0.02);
    INFO(row.name << ": " << got.reason);
    CHECK(got.method == row.expected);
    CHECK_FALSE(got.reason.empty());
  }
  CHECK_THROWS_AS(rtt::field::select_method(weak, 0.0), std::invalid_argument);
}

TEST_CASE("figures and error terms by hand", "[field][selection]") {
  CHECK(std::abs(rtt::field::min_edge_distance(0.0415, 0.01) -
                 0.0415 / (std::sqrt(2 * kPi) * 0.01)) < 1e-15);
  CHECK(std::abs(rtt::field::min_edge_distance(41.5e-3, 0.01) - 1.66) < 0.01);  // paper 7.5
  CHECK(rtt::field::sft_step(-200.0, 10.0) == 0.01);                            // sqrt(2/200)/10
  CHECK(rtt::field::sft_step(-200.0, 10.0, 1000.0) == kPi / 1000.0);
  CHECK(rtt::field::nyquist_samples(2.0, kPi * 100.0) == 200.0);
  CHECK(rtt::field::grid_edge_error(10.0) == 0.04);
  CHECK(std::isinf(rtt::field::grid_edge_error(0.0)));
  CHECK(rtt::field::q_for_tolerance(0.04) == 10.0);
  CHECK(rtt::field::q_for_tolerance(0.2) == 4.0);  // q_min
  CHECK(rtt::field::q_for_tolerance(0.03) == 14.0);
}

TEST_CASE("fit_curvature_radial: Chebyshev alternation by hand", "[field][selection]") {
  // r = (1, 2), g = (1, 3): the residuals 1 - c and 3 - 2c alternate at c = 4/3, t = 1/3
  const std::array<double, 2> rho{1.0, 2.0};
  const std::array<double, 2> g{1.0, 3.0};
  const CurvatureFit fit = rtt::field::fit_curvature_radial(rho, g);
  CHECK(std::abs(fit.curvature(0, 0) - 4.0 / 3.0) < 1e-14);
  CHECK(fit.curvature(0, 1) == 0.0);
  CHECK(std::abs(fit.residual - 1.0 / 3.0) < 1e-14);
  // an exact line: residual 0
  const std::array<double, 3> r3{0.5, 1.0, 2.0};
  const std::array<double, 3> g3{-260.5, -521.0, -1042.0};
  const CurvatureFit line = rtt::field::fit_curvature_radial(r3, g3);
  CHECK(std::abs(line.curvature(0, 0) + 521.0) < 1e-12);
  CHECK(line.residual < 1e-12);
  const std::array<double, 1> zero{0.0};
  CHECK_THROWS_AS(rtt::field::fit_curvature_radial(zero, zero), std::invalid_argument);
  CHECK_THROWS_AS(rtt::field::fit_curvature_radial(r3, g), std::invalid_argument);
}

TEST_CASE("fit_curvature: exact for a quadratic phase, optimal for a sphere",
          "[field][selection]") {
  const Mat2 c{{-300.0, 80.0}, {80.0, -200.0}};
  std::vector<Vec2> pts;
  std::vector<Vec2> g;
  for (int i = -5; i <= 5; ++i) {
    for (int j = -5; j <= 5; ++j) {
      pts.emplace_back(0.1 * i, 0.07 * j);
      g.emplace_back(c * pts.back());
    }
  }
  const CurvatureFit exact = rtt::field::fit_curvature(pts, g);
  CHECK((exact.curvature - c).cwiseAbs().maxCoeff() < 1e-9);
  CHECK(exact.residual < 1e-9);
  // a sphere (not quadratic): no perturbation of the optimum lowers the largest residual
  const double k = 2.0 * kPi / 0.5e-3;
  for (Vec2& gi : g) gi = Vec2::Zero();
  for (std::size_t i = 0; i < pts.size(); ++i) {
    g[i] = -k * pts[i] / std::sqrt(400.0 + pts[i].squaredNorm());
  }
  const CurvatureFit fit = rtt::field::fit_curvature(pts, g);
  CHECK(std::abs(max_residual(pts, g, fit.curvature) - fit.residual) <= 1e-9 * fit.residual);
  CHECK(fit.residual > 0.0);  // content guard: the sphere is not quadratic
  for (const Mat2& d :
       {Mat2{{1.0, 0.0}, {0.0, 0.0}}, Mat2{{0.0, 1.0}, {1.0, 0.0}}, Mat2{{0.0, 0.0}, {0.0, 1.0}},
        Mat2{{1.0, 0.0}, {0.0, 1.0}}, Mat2{{1.0, -1.0}, {-1.0, 0.5}}}) {
    for (const double step : {1e-3, -1e-3, 1e-1, -1e-1}) {
      CHECK(max_residual(pts, g, fit.curvature + step * d) >= fit.residual * (1.0 - 1e-12));
    }
  }
  CHECK_THROWS_AS(rtt::field::fit_curvature(std::vector<Vec2>(2), std::vector<Vec2>(2)),
                  std::invalid_argument);
}

TEST_CASE("fit_curvature: the minimax curvature of the paper's example 7.5", "[field][selection]") {
  // aplanatic lens, NA 0.5, a = 12.5 mm, f = a / tan(asin 0.5) = 21.65 mm; cloud of 10981
  // samples of radius 1.05 a, of which those inside the stop enter (as the planner does)
  const double a = 12.5;
  const double f = a / std::tan(std::asin(0.5));
  const std::vector<Vec2> cloud = polar_cloud(1.05 * a, 60);
  REQUIRE(cloud.size() == 10981);
  const rtt::field::GridlessField field = rtt::field::aplanatic_field(cloud, f, 0.5);
  std::vector<Vec2> pts;
  std::vector<Vec2> g;
  for (std::size_t i = 0; i < cloud.size(); ++i) {
    if (cloud[i].norm() > a) continue;
    pts.push_back(cloud[i]);
    g.push_back(field.gradient[i]);
  }
  const CurvatureFit fit = rtt::field::fit_curvature(pts, g);
  // paper, section 7.5 step 3b: c = -521 1/mm², residual gradient 230 1/mm
  CHECK(std::abs(fit.curvature(0, 0) + 521.0) < 1.0);
  CHECK(std::abs(fit.curvature(1, 1) + 521.0) < 1.0);
  CHECK(std::abs(fit.curvature(0, 1)) < 1.0);
  CHECK(std::abs(fit.residual - 230.0) < 2.5);
  CHECK(std::abs(max_residual(pts, g, fit.curvature) - fit.residual) <= 1e-9 * fit.residual);
}
