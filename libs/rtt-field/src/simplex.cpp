#include "simplex.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace rtt::field::detail {

namespace {

/// Revised simplex on min cost^T z, M z = r (r >= 0), z >= 0, with the columns of M given by
/// `column(k, out)`; n rows, the last n columns are the artificial unit vectors. Bland's rule:
/// the entering column is the smallest index with a negative reduced cost, the leaving row the
/// smallest basic index among the minimum ratios (no cycling).
class Simplex {
 public:
  Simplex(std::size_t n, std::size_t m, std::span<const double> a, std::span<const double> rhs)
      : n_(n), m_(m), a_(a), sign_(n), binv_(n * n, 0.0), basis_(n), x_b_(n) {
    for (std::size_t j = 0; j < n; ++j) {
      sign_[j] = rhs[j] < 0.0 ? -1.0 : 1.0;
      x_b_[j] = sign_[j] * rhs[j];
      binv_[j * n + j] = 1.0;
      basis_[j] = m + j;  // artificial
    }
    for (const double v : a) scale_ = std::max(scale_, std::abs(v));
    for (const double v : rhs) scale_ = std::max(scale_, std::abs(v));
  }

  /// Column k of M: y_i has the entries sign_j A[i][j]; artificial m + j is e_j.
  void column(std::size_t k, std::vector<double>& out) const {
    for (std::size_t j = 0; j < n_; ++j) {
      out[j] = k < m_ ? sign_[j] * a_[k * n_ + j] : (k - m_ == j ? 1.0 : 0.0);
    }
  }

  /// Runs the simplex with the costs `cost` (size m + n); artificial columns may enter only if
  /// `artificial_may_enter`. Returns false if the program is unbounded or the iteration limit
  /// is reached (Bland's rule excludes cycling in exact arithmetic; the limit guards rounding).
  bool run(const std::vector<double>& cost, bool artificial_may_enter) {
    // pivot tolerance relative to the matrix, reduced-cost tolerance relative to the costs (the
    // costs b are gradients of about 1e4 1/mm; rounding noise must not look like a descent)
    const double tol = 1e-12 * scale_;
    double cost_scale = 0.0;
    for (const double c : cost) cost_scale = std::max(cost_scale, std::abs(c));
    const double tol_cost = 1e-11 * std::max(cost_scale, 1e-300);
    std::vector<double> pi(n_);
    std::vector<double> col(n_);
    std::vector<double> u(n_);
    const std::size_t columns = artificial_may_enter ? m_ + n_ : m_;
    for (std::size_t iteration = 0; iteration < 100 * (m_ + n_) + 1000; ++iteration) {
      // simplex multipliers pi = c_B^T B^-1
      for (std::size_t j = 0; j < n_; ++j) {
        double s = 0.0;
        for (std::size_t r = 0; r < n_; ++r) s += cost[basis_[r]] * binv_[r * n_ + j];
        pi[j] = s;
      }
      std::size_t entering = columns;
      for (std::size_t k = 0; k < columns; ++k) {
        if (std::find(basis_.begin(), basis_.end(), k) != basis_.end()) continue;
        column(k, col);
        double d = cost[k];
        for (std::size_t j = 0; j < n_; ++j) d -= pi[j] * col[j];
        if (d < -tol_cost) {
          entering = k;
          break;
        }
      }
      if (entering == columns) return true;  // optimal
      column(entering, col);
      for (std::size_t r = 0; r < n_; ++r) {
        double s = 0.0;
        for (std::size_t j = 0; j < n_; ++j) s += binv_[r * n_ + j] * col[j];
        u[r] = s;
      }
      double best = std::numeric_limits<double>::infinity();
      for (std::size_t r = 0; r < n_; ++r) {
        if (u[r] > tol) best = std::min(best, x_b_[r] / u[r]);
      }
      std::size_t leave = n_;
      for (std::size_t r = 0; r < n_; ++r) {
        if (u[r] > tol && x_b_[r] / u[r] <= best + tol &&
            (leave == n_ || basis_[r] < basis_[leave])) {
          leave = r;
        }
      }
      if (leave == n_) return false;  // unbounded
      pivot(leave, entering, u);
    }
    return false;
  }

  void pivot(std::size_t leave, std::size_t entering, const std::vector<double>& u) {
    const double p = u[leave];
    for (std::size_t j = 0; j < n_; ++j) binv_[leave * n_ + j] /= p;
    x_b_[leave] /= p;
    for (std::size_t r = 0; r < n_; ++r) {
      if (r == leave || u[r] == 0.0) continue;
      for (std::size_t j = 0; j < n_; ++j) binv_[r * n_ + j] -= u[r] * binv_[leave * n_ + j];
      x_b_[r] -= u[r] * x_b_[leave];
    }
    basis_[leave] = entering;
  }

  /// Drives artificial columns out of the basis where a structural column can replace them.
  void remove_artificials() {
    std::vector<double> col(n_);
    std::vector<double> u(n_);
    for (std::size_t r = 0; r < n_; ++r) {
      if (basis_[r] < m_) continue;
      for (std::size_t k = 0; k < m_; ++k) {
        if (std::find(basis_.begin(), basis_.end(), k) != basis_.end()) continue;
        column(k, col);
        for (std::size_t q = 0; q < n_; ++q) {
          double s = 0.0;
          for (std::size_t j = 0; j < n_; ++j) s += binv_[q * n_ + j] * col[j];
          u[q] = s;
        }
        if (std::abs(u[r]) > 1e-9 * scale_) {
          pivot(r, k, u);
          break;
        }
      }
    }
  }

  [[nodiscard]] bool artificial_in_basis() const {
    return std::any_of(basis_.begin(), basis_.end(), [this](std::size_t k) { return k >= m_; });
  }

  [[nodiscard]] double phase_one_value() const {
    double s = 0.0;
    for (std::size_t r = 0; r < n_; ++r) {
      if (basis_[r] >= m_) s += x_b_[r];
    }
    return s;
  }

  /// Simplex multipliers of the costs, unscaled: x_j = sign_j pi_j.
  [[nodiscard]] std::vector<double> multipliers(const std::vector<double>& cost) const {
    std::vector<double> x(n_);
    for (std::size_t j = 0; j < n_; ++j) {
      double s = 0.0;
      for (std::size_t r = 0; r < n_; ++r) s += cost[basis_[r]] * binv_[r * n_ + j];
      x[j] = sign_[j] * s;
    }
    return x;
  }

  [[nodiscard]] double scale() const { return scale_; }

 private:
  std::size_t n_;
  std::size_t m_;
  std::span<const double> a_;
  std::vector<double> sign_;
  std::vector<double> binv_;  // B^-1, row-major n x n
  std::vector<std::size_t> basis_;
  std::vector<double> x_b_;
  double scale_ = 1.0;
};

}  // namespace

LinearProgramResult minimize_free(std::span<const double> c,
                                  std::span<const double> a,
                                  std::span<const double> b) {
  const std::size_t n = c.size();
  const std::size_t m = b.size();
  if (n == 0 || a.size() != n * m) {
    throw std::invalid_argument("minimize_free: A must hold b.size() * c.size() entries");
  }
  // dual: min b^T y, A^T y = -c, y >= 0
  std::vector<double> rhs(n);
  for (std::size_t j = 0; j < n; ++j) rhs[j] = -c[j];
  Simplex s(n, m, a, rhs);
  // phase 1: minimise the sum of the artificial variables
  std::vector<double> cost(m + n, 0.0);
  for (std::size_t j = 0; j < n; ++j) cost[m + j] = 1.0;
  LinearProgramResult out;
  if (!s.run(cost, true)) return out;
  if (s.phase_one_value() > 1e-9 * s.scale()) return out;  // dual infeasible: primal unbounded
  s.remove_artificials();
  if (s.artificial_in_basis()) return out;  // rank-deficient A: x not determined
  // phase 2: the dual costs b
  std::fill(cost.begin(), cost.end(), 0.0);
  for (std::size_t i = 0; i < m; ++i) cost[i] = b[i];
  if (!s.run(cost, false)) return out;  // dual unbounded: primal infeasible
  out.x = s.multipliers(cost);
  out.value = 0.0;
  for (std::size_t j = 0; j < n; ++j) out.value += c[j] * out.x[j];
  out.ok = true;
  return out;
}

}  // namespace rtt::field::detail
