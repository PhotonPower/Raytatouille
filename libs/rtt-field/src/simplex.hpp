#pragma once

// Internal dense simplex for the small linear programs of the minimax curvature fit (decision
// on #285: an own dense simplex, no HiGHS). Not part of the public API.

#include <cstddef>
#include <span>
#include <vector>

namespace rtt::field::detail {

/// Result of `minimize_free`.
struct LinearProgramResult {
  std::vector<double> x;  ///< the minimiser
  double value = 0.0;     ///< c^T x
  bool ok = false;        ///< false if the program is infeasible or unbounded (or no convergence)
};

/// minimize c^T x subject to A x <= b with x free (n variables, m constraints; A row-major m x n).
/// Solved through its dual, min b^T y subject to A^T y = -c, y >= 0, by the two-phase simplex
/// method with Bland's rule (no cycling); x is the vector of simplex multipliers of the optimal
/// dual basis, the solution of A_B x = b_B over the n constraints of the basis (docs/quellen.md,
/// row "Minimax-Krümmung"). Meant for small n (here 2 to 4) and up to a few thousand rows.
/// Deterministic.
[[nodiscard]] LinearProgramResult minimize_free(std::span<const double> c,
                                                std::span<const double> a,
                                                std::span<const double> b);

}  // namespace rtt::field::detail
