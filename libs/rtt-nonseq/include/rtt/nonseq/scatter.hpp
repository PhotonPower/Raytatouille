#pragma once

/// @file scatter.hpp
/// Scattering distributions of the models Gauss and ABg in direction cosines (ADR 0060, point 2;
/// #459 PR 3).
///
/// Conventions: a direction leaving the surface into the half space of a branch has the direction
/// cosines (alpha, beta) along the axes t1, t2 of the tangent plane at the hit (Krywonos 2011,
/// Eq. (14): alpha = sin theta cos phi, beta = sin theta sin phi), dimensionless, inside the unit
/// circle; beta_0 is the point of the specular direction. A BSDF f in 1/sr is the density of the
/// scattered power per d alpha d beta, since d alpha d beta = cos theta d Omega (ADR 0060,
/// "Hergeleitet"): dPhi_s / Phi_i = f d alpha d beta.

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "rtt/compile/compiled_system.hpp"
#include "rtt/model/surface.hpp"

namespace rtt::nonseq {

/// f(r) of a model at the distance r = |beta - beta_0| >= 0 in direction cosines, 1/sr:
/// Gauss tis / (pi sigma^2) exp(-r^2 / sigma^2) (Krywonos 2011, Eqs. (21), (22), normalised to the
/// integral tis over the plane), ABg A / (B + r^g) (Freniere 2012 with Krywonos Eq. (21)),
/// Lambert rho / pi (NBS 160, Eq. (C4)); 0 for a table.
[[nodiscard]] double scatter_bsdf(const model::ScatterModel& m, double r) noexcept;

/// Arc angle Delta phi(r) in rad of the circle of radius r about beta_0, |beta_0| = b0 in [0, 1),
/// that lies inside the unit circle: 2 pi for r <= 1 - b0, 0 for r >= 1 + b0, otherwise
/// 2 arccos((r^2 + b0^2 - 1) / (2 r b0)) (law of cosines; ADR 0060, point 2).
[[nodiscard]] double arc_angle(double r, double b0) noexcept;

/// The radial distribution of a Gauss or ABg model about beta_0 inside the unit circle for one
/// event (ADR 0060, point 2, decision "exact sampling in the unit circle"): the mass of the ring
/// [r, r + dr] is f(r) r Delta phi(r) dr, built on a fixed grid in r over [0, 1 + b0]. tis() is its
/// integral on that grid (TIS(theta_i), the integral of f over the unit circle, without
/// renormalisation), and sample() draws from the same grid, so that weight and sampling agree.
///
/// Grid (implementation detail, Nachtrag PR 3): 256 cells w0 sinh(x asinh(L / w0)), x uniform,
/// concentrated about r = 0 with the width w0 of the model (sigma; B^(1/g) for g > 0, else 1),
/// joined with 128 cells clustered at both ends of [1 - b0, 1 + b0], where Delta phi has square
/// root ends; four-point Gauss-Legendre per cell.
class RadialScatter {
 public:
  /// @param m  GaussScatter or AbgScatter with valid parameters (validate)
  /// @param b0 |beta_0|, clamped to [0, 1 - 1e-12]
  /// @throws std::invalid_argument for another model
  RadialScatter(const model::ScatterModel& m, double b0);

  /// Integral of f over the unit circle (dimensionless); >= 0.
  [[nodiscard]] double tis() const noexcept { return tis_; }

  /// The point (alpha, beta) inside the unit circle for (u1, u2) in [0, 1)^2: the cell of r by
  /// the cumulative masses (u1), r inside the cell with a density linear between the values of
  /// f(r) r Delta phi(r) at its ends (the rest of u1), then the angle uniformly on the arc of
  /// radius r inside the circle (u2), about the direction of beta_0 (about +alpha for b0 = 0).
  /// @param beta0 (alpha_0, beta_0) with |beta_0| as passed to the constructor
  [[nodiscard]] std::array<double, 2> sample(const std::array<double, 2>& beta0,
                                             double u1,
                                             double u2) const noexcept;

 private:
  double b0_ = 0.0;
  double tis_ = 0.0;
  std::vector<double> edges_;    ///< cell boundaries in r, ascending
  std::vector<double> density_;  ///< f(r) r Delta phi(r) at the boundaries
  std::vector<double> cdf_;      ///< cumulative masses at the upper boundaries
};

/// Sampling of a compiled BSDF table at one system wavelength (ADR 0060, point 6; #459 PR 5):
/// per incidence of the table a piecewise constant 2D distribution of the masses value * area of
/// its cells (PBRT 4ed, §A.5.5, marginal over the rows, conditional over the columns), and the
/// linear mix of the neighbouring incidences.
class BsdfSampler {
 public:
  /// Neighbours of an incidence and their linear weights t_j (sum 1): theta clamped to the
  /// table's range (decision 10 on #459), phi periodic over 360 deg; 1, 2 or 4 entries.
  struct Mix {
    std::array<std::size_t, 4> incidence{};  ///< index phi * n_theta + theta
    std::array<double, 4> weight{};
    std::size_t count = 0;
  };

  /// @param table compiled table; @param wavelength index into its values (system wavelength)
  BsdfSampler(const compile::CompiledBsdf& table, std::size_t wavelength);

  /// The mix for the angle of incidence theta (rad, from the normal) and the azimuth phi (rad)
  /// of the specular direction in the frame of the surface (used only for an anisotropic table).
  [[nodiscard]] Mix mix(double theta, double phi) const noexcept;

  /// TIS of one incidence (sum of value * area).
  [[nodiscard]] double tis(std::size_t incidence) const noexcept;

  /// BSDF value in 1/sr of one incidence at the table coordinates (a, b): the value of the cell,
  /// 0 outside the circle of validity.
  [[nodiscard]] double value(std::size_t incidence, double a, double b) const noexcept;

  /// A point (a, b) in table coordinates for (u1, u2) in [0, 1)^2 by PBRT §A.5.5: the row by the
  /// marginal (u1), the column by the conditional (u2), the position in the cell from the
  /// remainders; a rim cell picks one of its inside sub-cells. A point that rounding or the
  /// corner of a rim sub-cell puts on or beyond the unit circle is pulled radially to 1 - 1e-12,
  /// so that every sample is a real direction. Requires tis(incidence) > 0.
  [[nodiscard]] std::array<double, 2> sample(std::size_t incidence,
                                             double u1,
                                             double u2) const noexcept;

  [[nodiscard]] bool isotropic() const noexcept { return table_->phi_i.empty(); }

 private:
  const compile::CompiledBsdf* table_;
  std::size_t wavelength_;
  std::vector<double> row_cdf_;     ///< [incidence][row]: cumulative row masses
  std::vector<double> column_cdf_;  ///< [incidence][row][column]: cumulative within the row
  /// Per cell (row-major): the inside sub-cells of a rim cell (row-major index), empty otherwise;
  /// computed once, so that sample() does not allocate.
  std::vector<std::vector<std::uint32_t>> inside_;
};

}  // namespace rtt::nonseq
