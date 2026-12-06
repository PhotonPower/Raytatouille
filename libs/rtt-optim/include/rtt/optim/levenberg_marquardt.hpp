#pragma once

/// @file levenberg_marquardt.hpp
/// Damped Levenberg-Marquardt for nonlinear least squares (ADR 0030, points 1 and 5-11), with
/// optional exact equality constraints (ADR 0056).
///
/// Minimizes F = 1/2 f^T f over n variables with optional bounds, subject to g = 0 if the last p
/// residuals are constraints (LmOptions::constraint_tolerances). The solver is Algorithm 3.16
/// of K. Madsen, H. B. Nielsen, O. Tingleff, "Methods for Non-Linear Least Squares Problems",
/// 2nd ed., IMM DTU 2004 (MNT), applied to the scaled internal variables z = D theta, with the
/// damping update of H. B. Nielsen, IMM-REP-1999-05, eq. (2.5), the column scaling and the
/// F-convergence test of MINPACK-1 (Moré, Garbow, Hillstrom, ANL-80-74, sections 2.5 and 2.3)
/// and the bound transformations of MINUIT (bounds.hpp). The Jacobian is a central difference
/// in theta, evaluated in parallel over the variables; one-sided with f(theta) if exactly one
/// side is invalid (ADR 0030, addendum #289). Sources and conventions: docs/quellen.md.
///
/// Results are bitwise reproducible: they do not depend on the number of threads, the
/// partitioning or the RunControl (ADR 0004, ADR 0030 point 11).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "rtt/optim/bounds.hpp"
#include "rtt/trace/run_control.hpp"

namespace rtt::optim {

/// Options of the solver (ADR 0030, points 7-9). Not part of the model or the file.
struct LmOptions {
  /// k_max: maximum number of solves of the damped normal equations (MNT eq. (3.15c)). Every
  /// solve counts, accepted or not.
  int max_iterations = 100;
  /// Relative decrease of F, actual and predicted (MINPACK-1 F-convergence, section 2.3).
  /// Default sqrt(eps_M) with eps_M = DBL_EPSILON.
  double ftol = 1.4901161193847656e-8;
  /// Scaled step: ||D h|| <= xtol (||D theta|| + xtol) (MNT eq. (3.15b)). Default sqrt(eps_M).
  double xtol = 1.4901161193847656e-8;
  /// Scaled gradient: ||D^-1 g||_inf <= gtol (MNT eq. (3.15a)). Default 0: only g = 0.
  double gtol = 0.0;
  /// mu_0 = tau max_i (J_z^T J_z)_ii (MNT eq. (3.14)).
  double tau = 1e-3;
  /// eps_f: absolute noise of the residuals relative to the fixed scale ||f(theta_0)||_inf;
  /// sets the central-difference step h_j = eps_f^(1/3) max(|theta_j|, s_j) with s_j = |theta_j| at
  /// the start for a variable without bounds, zero_start_scales[j] (1 if empty) for a start at 0
  /// without bounds, and 1 with bounds (ADR 0030, addenda #448 and #493). Default eps_M.
  double function_precision = 2.220446049250313e-16;
  /// Scale s_j of a variable that starts at exactly 0 without bounds, in its unit, finite and
  /// > 0 (ADR 0030, addendum #493; optimize gives 1 mm / r_max^p for an asphere coefficient).
  /// Empty (the default): 1 for every variable, as before #493. Otherwise one entry per variable.
  std::vector<double> zero_start_scales;
  /// Equality constraints (ADR 0056): one absolute tolerance per constraint (> 0, finite, in the
  /// unit of its residual). With p entries the last p residuals are the constraints g, the first
  /// m - p (at least one) the residuals f of F. A state counts as feasible if |g_i| <= tolerance_i
  /// for every i. Empty (the default): no constraints, the run is bitwise as without them.
  std::vector<double> constraint_tolerances;
};

/// How the run ended (ADR 0030, point 8).
enum class LmStatus : std::uint8_t {
  ConvergedGradient,  ///< ||D^-1 g||_inf <= gtol
  ConvergedStep,      ///< ||D h|| <= xtol (||D theta|| + xtol); h is not applied
  ConvergedMerit,     ///< small relative actual and predicted decrease of F
  MaxIterations,      ///< k >= k_max
  Cancelled,          ///< cancellation through the RunControl; last accepted state
  /// Both sides of a Jacobian column invalid, constraints that cannot be satisfied at the start or
  /// that are linearly dependent (ADR 0056); last accepted state
  Failed,
};

/// One solve of the damped normal equations.
struct LmIteration {
  int k = 0;                    ///< number of this solve (1, 2, ...)
  double F = 0.0;               ///< F of the current (last accepted) state after this solve
  double mu = 0.0;              ///< damping mu used in this solve
  double rho = 0.0;             ///< gain ratio; NaN without a valid trial
  double step_norm = 0.0;       ///< ||D h||; NaN if the decomposition failed
  bool accepted = false;        ///< the trial theta + h was accepted
  std::size_t evaluations = 0;  ///< evaluations of f so far (cumulative)
};

/// Result of levenberg_marquardt().
struct LmResult {
  LmStatus status = LmStatus::MaxIterations;
  /// External values of the last accepted state. A variable whose internal value did not
  /// change keeps its input value bitwise (ADR 0030, point 12).
  std::vector<double> p;
  std::vector<std::uint8_t> changed;   ///< 1 if theta_j differs from the start
  std::vector<std::uint8_t> at_bound;  ///< 1 if p_j lies at a bound (bounds.hpp, at_bound)
  /// 1 for a variable without bounds whose start 0 < |theta_0| < 1 sets a step below eps_f^(1/3)
  /// (ADR 0030, addendum #448) and that did not change although its column of the start Jacobian
  /// was 0 or its gradient there was not 0: the step may be too small for f to resolve.
  std::vector<std::uint8_t> stalled;
  /// Residuals at p; empty if the run was cancelled before the start evaluation.
  std::vector<double> f;
  double F = 0.0;                      ///< 1/2 f^T f; NaN if f is empty
  int iterations = 0;                  ///< k, the number of solves
  std::size_t evaluations = 0;         ///< evaluations of f
  std::size_t failed_evaluations = 0;  ///< evaluations that returned false or threw
  /// Status Failed: the smallest variable index whose Jacobian column had no valid evaluation on
  /// either side.
  std::optional<std::size_t> failed_variable;
  /// Status Failed at the start (ADR 0056, point 5): the projection onto g = 0 did not reach the
  /// tolerances; the index (0-based among the constraints) of the largest |g_i| / tolerance_i at
  /// the start. The state is the start.
  std::optional<std::size_t> infeasible_constraint;
  /// Status Failed (ADR 0056, point 2): the rows of the constraint Jacobian C are linearly
  /// dependent (rank test on C H^-1 C^T in the KKT step, or on C D^-2 C^T in a projection) at
  /// the Jacobian in use: that of the last accepted state, or during the projection of the start
  /// one at an intermediate point, after which the state is reset to the start.
  bool dependent_constraints = false;
  std::vector<LmIteration> history;  ///< one entry per solve, accepted or not
};

/// Residuals f(p) in R^m for the external values p (n values, in the units of the variables).
/// Returns false if the evaluation is invalid; an exception counts as false, and so do
/// non-finite residuals. Called concurrently from several threads while the Jacobian is formed,
/// so it must be thread-safe, and it must be deterministic (same p, same f).
using Residuals = std::function<bool(std::span<const double> p, std::span<double> f)>;

/// Called after every accepted solve (ADR 0030, addendum #378), for a live display:
/// - `iteration`: the entry of this solve as it will stand in LmResult::history (k, F of the new
///   state, mu, rho, step_norm; accepted is true), except `evaluations`, which counts up to the
///   call (the history entry also counts the Jacobian that follows);
/// - `p`: external values of the new state, n values in the units of the variables; a variable
///   whose internal value did not change keeps its start value bitwise (as LmResult::p);
/// - `changed`: per variable 1 if theta_j differs from the start (as LmResult::changed).
///
/// Called on the calling thread, never from the parallel part, right after the acceptance and
/// before the Jacobian of the new state. It does not change the run: the result is bitwise the
/// same with and without it. Any exception (std::bad_alloc included) ends the run like a
/// cancellation, with status Cancelled and this state (the history ends with this solve); it is
/// not rethrown. An exception of the progress callback later in this solve (RunControl) is
/// rethrown as before; the state was then already reported.
using LmAcceptedCallback = std::function<void(const LmIteration& iteration,
                                              std::span<const double> p,
                                              std::span<const std::uint8_t> changed)>;

/// Minimizes 1/2 f(p)^T f(p) from p0 within the bounds (ADR 0030), subject to the equality
/// constraints of LmOptions::constraint_tolerances (ADR 0056): every solve takes the damped KKT
/// step with the linearized constraints, and every trial is projected back onto g = 0 before the
/// gain ratio; F, LmIteration::F and LmResult::F are then 1/2 of the sum of squares of the first
/// m - p residuals only. A projected start is not reported to on_accepted (it is no accepted
/// solve); LmResult::changed shows it if the run ends before the first accepted step.
///
/// @param residuals the residual function, see Residuals
/// @param m         number of residuals (>= 1, and > p), fixed for the run; with constraints the
///                  last p of them are g
/// @param p0        start values (n >= 1), finite and within the bounds
/// @param bounds    one entry per variable
/// @param options   tolerances and steps, see LmOptions
/// @param control   cancellation and progress (stages "jacobian" with 2n evaluations per
///                  Jacobian and "optimize" with k_max solves). A cancellation ends the run
///                  with status Cancelled and the last accepted state, without an exception; an
///                  exception of the progress callback is rethrown.
/// @param on_accepted optional, called after every accepted solve, see LmAcceptedCallback
/// @throws std::invalid_argument for invalid input or if f is invalid at p0
[[nodiscard]] LmResult levenberg_marquardt(const Residuals& residuals,
                                           std::size_t m,
                                           std::vector<double> p0,
                                           std::vector<Bounds> bounds,
                                           const LmOptions& options = {},
                                           const trace::RunControl& control = {},
                                           const LmAcceptedCallback& on_accepted = {});

}  // namespace rtt::optim
