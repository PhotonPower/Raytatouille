#pragma once

/// @file quadrature.hpp
/// Gauss-Legendre quadrature (NIST DLMF, Sec. 3.5(v); docs/quellen.md). Used by the Gaussian
/// pupil sampling of rtt-trace (#168) and the Richards-Wolf reference of rtt-field (#468;
/// ADR 0047, addendum #468).

#include <vector>

namespace rtt::math {

/// Largest n of `gauss_legendre`: beyond about 520 the normalisation h_n of the monic Legendre
/// polynomials underflows in double and the weights are lost.
inline constexpr int kGaussLegendreMaxNodes = 500;

/// Nodes and weights of the n-point Gauss-Legendre rule on [-1, 1].
struct GaussLegendre {
  std::vector<double> x;  ///< nodes, ascending, exactly symmetric (0 is a node for odd n)
  std::vector<double> w;  ///< weights, exactly symmetric, sum 2
};

/// Nodes (ascending) and weights of the n-point Gauss-Legendre rule on [-1, 1] (NIST DLMF,
/// Sec. 3.5(v), Eq. (3.5.21): w(x) = 1; exact for polynomials of degree <= 2n - 1, Eq.
/// (3.5.20_1)), \int_{-1}^{1} f dx ~ sum_k w_k f(x_k).
/// - The nodes are the zeros of the monic Legendre polynomial p_n. It follows from the
///   three-term recurrence x p_m = p_{m+1} + alpha_m p_m + beta_m p_{m-1}, p_{-1} = 0, p_0 = 1
///   (Eq. (3.5.30)), with alpha_m = 0 and beta_m = m^2 / (4 m^2 - 1) (Eq. (3.5.33_1) for
///   Jacobi alpha = beta = 0, i.e. Legendre; there alpha_0 is 0/0, and alpha_m = 0 for all m
///   follows from the symmetry of w = 1 on [-1, 1]). Newton's method on p_n, with p_n' from the
///   differentiated recurrence, from the start -cos(pi (k + 3/4) / (n + 1/2)) for node k.
/// - The weights are w_k = beta_0 v_{k,1}^2 (Eq. (3.5.32)) with the normalized eigenvector v_k of
///   the Jacobi matrix (3.5.31). By the orthonormal recurrence (3.5.30_5), v_k is proportional
///   to (q_0, ..., q_{n-1})(x_k) with q_m = p_m / sqrt(h_m), h_0 = beta_0 = 2,
///   h_m = h_{m-1} beta_m. Hence v_{k,1}^2 = q_0^2 / sum q_m^2 = 1 / (h_0 sum q_m^2) and
///   w_k = 1 / sum_{m < n} q_m(x_k)^2 (derived in docs/quellen.md).
/// The negative nodes are computed and mirrored, so nodes and weights are exactly symmetric.
/// Moved unchanged from rtt-trace (#468): the nodes and weights are bitwise those of before.
/// @param n number of nodes, 1 <= n <= kGaussLegendreMaxNodes
/// @throws std::invalid_argument if n is outside [1, kGaussLegendreMaxNodes]
[[nodiscard]] GaussLegendre gauss_legendre(int n);

}  // namespace rtt::math
