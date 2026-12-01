#pragma once

/// @file selection.hpp
/// Local figures of merit, selection rules and minimax curvature of field tracing (ADR 0059,
/// point 8; Fieldtracing `selection.*` and `chain.plan_*`, paper section 7; #471), and the planner
/// that applies them to a field and builds the operator chain (chain.hpp) with its error budget.
///
/// h is an eigenvalue of the phase Hessian (1/mm² in the space domain); lengths in mm.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "rtt/field/chain.hpp"
#include "rtt/field/lpia.hpp"
#include "rtt/field/types.hpp"
#include "rtt/model/validate.hpp"

namespace rtt::field {

/// Constant of the relative error of the Debye integral, 1.5 / N_F (Fieldtracing table
/// tab:errors; measured, docs/quellen.md, row "Fresnel-Zahl der Apertur").
inline constexpr double kDebyeErrorConstant = 1.5;

/// Constant of the error of a subpixel-weighted hard edge on a grid, 0.4 / q with q = w / step
/// samples per Fresnel width (Fieldtracing `SFT_EDGE_CONSTANT`: measured 0.16 to 0.35 for a
/// rotated rectangle and a circular stop away from the axis; 0.4 is the bound with margin).
inline constexpr double kSftEdgeConstant = 0.4;

/// Fresnel-zone width w = |h|^(-1/2) in mm for a phase-Hessian eigenvalue h in 1/mm² (paper
/// section 7.1); +inf for h = 0.
[[nodiscard]] double fresnel_width(double h) noexcept;

/// Local Fresnel number F = |h| L_U^2 (paper section 7.1), dimensionless; L_U the length in mm over
/// which the residual U varies. The stationary phase (PFT, geometric propagation) has relative
/// corrections of order 1 / F.
[[nodiscard]] double local_fresnel_number(double h, double length_u) noexcept;

/// Ratio of the neglected edge wave to the geometric part, w / (sqrt(2 pi) d_e) (paper eq.
/// edge_ratio, from the asymptotics of the uniform edge solution; docs/quellen.md, row
/// "Kennzahlen"), dimensionless; w the Fresnel width and d_e the distance of the stationary point
/// to the nearest edge, both in mm (d_e > 0).
[[nodiscard]] double edge_wave_ratio(double w, double edge_distance) noexcept;

/// Samples per direction of a direct FFT over the SFT, sqrt(2 F_a) / (pi q) (paper eq.
/// sft_gain), with the Fresnel number of the aperture F_a = |h| a^2 = 2 pi N_F and q the samples
/// per Fresnel width of the SFT grid; dimensionless.
[[nodiscard]] double sft_gain(double fresnel_aperture, double q) noexcept;

/// Relative error of the Debye integral, kDebyeErrorConstant / N_F with the Fresnel number of the
/// aperture N_F = a^2 / (lambda f); +inf for N_F <= 0.
[[nodiscard]] double debye_error(double fresnel_number) noexcept;

/// Smallest edge distance d_e in mm at which the edge wave stays below `tolerance`:
/// w / (sqrt(2 pi) tolerance) (inverse of `edge_wave_ratio`).
[[nodiscard]] double min_edge_distance(double w, double tolerance) noexcept;

/// SFT grid step min(w_c / q, pi / max |grad psi_res|) in mm with w_c = sqrt(2 / |c|) (paper
/// section 7.4); the second term only for max_residual_gradient > 0 (1/mm).
/// @param c curvature of the carrier in 1/mm² (!= 0)
/// @param q samples per Fresnel width w_c (> 0)
[[nodiscard]] double sft_step(double c, double q, double max_residual_gradient = 0.0) noexcept;

/// Samples per direction of a direct FFT, window max |grad psi| / pi (paper section 7.4);
/// window in mm, gradient in 1/mm.
[[nodiscard]] double nyquist_samples(double window, double max_gradient) noexcept;

/// Relative error of a subpixel-weighted hard edge on a grid with q samples per Fresnel width,
/// kSftEdgeConstant / q; +inf for q <= 0.
[[nodiscard]] double grid_edge_error(double q) noexcept;

/// Samples per Fresnel width that keep `grid_edge_error` below `tolerance`:
/// max(q_min, ceil(kSftEdgeConstant / tolerance)).
[[nodiscard]] double q_for_tolerance(double tolerance, double q_min = 4.0) noexcept;

/// Result of a minimax curvature fit.
struct CurvatureFit {
  Mat2 curvature = Mat2::Zero();  ///< C in 1/mm² (symmetric)
  double residual = 0.0;          ///< largest Cartesian component of grad psi - C rho, 1/mm
};

/// Minimax curvature c of a rotationally symmetric phase (paper section 7.4; Fieldtracing
/// `fit_curvature_radial`): minimises max_i |psi'(rho_i) - c rho_i| exactly as a linear program
/// (own dense simplex, decision on #285). The result is c I.
/// @param rho radial sample positions in mm (include the rim)
/// @param gradient psi'(rho) at the samples in 1/mm
/// @throws std::invalid_argument if the sizes differ, there is no sample, a value is not
///         finite, or all rho are zero
[[nodiscard]] CurvatureFit fit_curvature_radial(std::span<const double> rho,
                                                std::span<const double> gradient);

/// Minimax curvature matrix C for an SFT on an axis-aligned grid (paper section 7.4;
/// Fieldtracing `fit_curvature`): minimises the largest Cartesian component of the residual
/// gradient grad psi - C rho over the samples, with C symmetric (a linear program in c11, c12,
/// c22 and the bound t). Large clouds are solved on a subset (the 100 samples farthest out, the
/// 100 with the largest gradients, 200 spread evenly) that grows by the violated samples until
/// none is violated: the optimum of the whole program at the cost of a few small ones. The
/// residual is the largest over all samples.
/// @param points sample positions in mm (include the rim)
/// @param gradient grad psi at the samples in 1/mm
/// @throws std::invalid_argument if the sizes differ, there are fewer than 3 samples, a value is
///         not finite, or the samples do not determine C (e.g. all on a line through the origin)
[[nodiscard]] CurvatureFit fit_curvature(std::span<const Vec2> points,
                                         std::span<const Vec2> gradient);

/// Building block of one step (Fieldtracing `selection.METHODS`).
enum class Method : std::uint8_t {
  Lpia,                ///< local plane interface approximation (interface)
  Rigorous,            ///< a locally rigorous solver (interface; no operator chain)
  Geometric,           ///< geometric propagation (PFT)
  Sft,                 ///< semi-analytical Fourier transform
  Fft,                 ///< direct FFT
  Mixed,               ///< mixed chart (no operator chain)
  Debye,               ///< Debye integral
  RayleighSommerfeld,  ///< direct Rayleigh-Sommerfeld integral
};

/// Name of a method as Fieldtracing writes it ("lpia", "rigorous", "geometric", "sft", "fft",
/// "mixed", "debye", "rayleigh_sommerfeld").
[[nodiscard]] std::string_view method_name(Method m) noexcept;

/// Figures of merit of one step of a chain (paper section 7.1; Fieldtracing `Situation`).
struct Situation {
  /// Smallest and largest local Fresnel number F_j = |h_j| L_U^2 over the illuminated samples.
  double fresnel_min = std::numeric_limits<double>::infinity();
  double fresnel_max = std::numeric_limits<double>::infinity();
  double edge_ratio = 0.0;  ///< largest edge-wave ratio w / (sqrt(2 pi) d_e); 0 without a stop
  /// Local Fresnel number of the field in the target plane |h_2| L_U^2 |J|; small near a caustic.
  double target_fresnel = std::numeric_limits<double>::infinity();
  /// Fresnel number N_F = F_max / (2 pi) of the aperture for focusing.
  double fresnel_number = std::numeric_limits<double>::infinity();
  /// Samples per direction of a direct FFT and of the SFT (cost).
  double fft_samples = std::numeric_limits<double>::infinity();
  double sft_samples = std::numeric_limits<double>::infinity();
  bool interface = false;  ///< a surface (row LPIA of the table)
  /// Smallest curvature radius of surface and wavefront in mm (interface).
  double curvature_radius_mm = std::numeric_limits<double>::infinity();
  double wavelength_mm = 0.0;  ///< wavelength in the medium in mm (interface)
};

/// Result of `select_method`.
struct Selection {
  Method method = Method::Fft;
  std::string reason;  ///< the deciding figures in words
};

/// Building block for one step by the selection rules of table tab:selection (Fieldtracing
/// `select_method`), in this order with epsilon = tolerance:
/// 1. interface: LPIA if lambda / R_c <= epsilon, else Rigorous;
/// 2. weakly curved, F_max <= 1: FFT;
/// 3. F_min <= 1: Mixed if F_max >= 1 / epsilon, else FFT;
/// 4. target near a caustic, F_target epsilon < 1: Debye if 1.5 / N_F <= epsilon, else
///    RayleighSommerfeld;
/// 5. strongly curved and away from edges, 1 / F_min <= epsilon and edge ratio <= epsilon:
///    Geometric;
/// 6. otherwise SFT, unless the direct FFT needs no more samples (cost, paper eq. sft_gain).
/// @param s the figures
/// @param tolerance epsilon, dimensionless (> 0)
/// @throws std::invalid_argument if tolerance is not finite and > 0
[[nodiscard]] Selection select_method(const Situation& s, double tolerance);

/// Operators for one step with the reasons and the predicted error budget (Fieldtracing
/// `chain.Plan`; ADR 0059, point 8: the plan is part of the result).
struct Plan {
  Method method = Method::Fft;  ///< the chosen building block
  std::string reason;           ///< the deciding figures in words
  Situation situation;          ///< the figures of merit
  /// Predicted relative errors per source of table tab:errors, relative to the largest field
  /// amplitude in the target plane (names as Fieldtracing: stationary_phase, edge_wave,
  /// interpolation, phase_taylor (rad), hard_edge_grid, debye, k_boundary, aliasing, lpia).
  std::map<std::string, double> budget;
  std::vector<chain::Operator> operators;  ///< the chain to apply; empty: no chain for the method
  /// field.axis_zone (circular stop on a grid), field.no_chain (method without operators); empty
  /// location.
  std::vector<model::Diagnostic> warnings;
  /// Numerical parameters; the names carry the unit (samples, step_mm, q, window_mm, period_mm,
  /// axis_zone_mm, memory_gb, curvature_min_per_mm2, ...).
  std::map<std::string, double> parameters;

  /// Sum of the budget terms (conservative; the largest term dominates, paper section 7.3).
  [[nodiscard]] double predicted_error() const;

  /// Applies the operators (`chain::run_chain`).
  /// @throws std::invalid_argument if the plan has no operators (field.no_chain), or what the
  ///         operators throw
  [[nodiscard]] chain::ChainResult run(const chain::Field& start) const;
};

/// Plans an interface (row interface of table tab:selection; Fieldtracing `plan_interface`). The
/// LPIA error is taken as lambda / R_c with R_c the smaller of the surface radius and the
/// incident wavefront radius k / max |h| (an order of magnitude only), lambda the smaller
/// wavelength of the two media. The plan holds `chain::lpia_surface` for Method::Lpia.
/// @param f cloud in the space domain on z = 0
/// @param n2 refractive index behind the surface
/// @param sag surface in mm
/// @param sag_gradient gradient of the surface
/// @param z_out output plane in mm
/// @param surface_radius smallest curvature radius of the surface in mm (+inf for a plane)
/// @param tolerance epsilon of the selection rules (> 0)
/// @throws std::invalid_argument if the field is not valid or not in the space domain, has no
///         usable sample, n2 is not finite and > 0, surface_radius is NaN or 0, or tolerance is
///         not finite and > 0
[[nodiscard]] Plan plan_interface(const GridlessField& f,
                                  double n2,
                                  const Sag& sag,
                                  const SagGradient& sag_gradient,
                                  double z_out,
                                  double surface_radius,
                                  double tolerance = 0.02);

/// Options of `plan_propagation` (Fieldtracing keyword arguments).
struct PlanOptions {
  std::optional<chain::Aperture> stop;  ///< stop in the plane of the field; none: no stop
  double tolerance = 0.02;              ///< epsilon of the selection rules (> 0)
  /// Variation length L_U of U in mm; none: the stop size (radius or smaller half width), or the
  /// radius of the cloud without a stop or for a custom stop.
  std::optional<double> length_u;
  /// Samples across the k-disc (Debye) or per direction of the focal grid (Rayleigh-Sommerfeld,
  /// default 64); none: Debye from the focus window, so that the periodic copies stay below
  /// tolerance / 10.
  std::optional<std::size_t> focus_samples;
  /// Full width of the region of interest in the target plane in mm (Debye); none: ten Airy
  /// diameters, 12.2 lambda / sin theta.
  std::optional<double> focus_window;
  std::optional<Method> method;  ///< force a method instead of the rules (for comparisons)
};

/// Plans stop + propagation of a space cloud to the plane at `distance_mm` (paper section 7;
/// Fieldtracing `plan_propagation`). Figures over the usable samples inside the stop: F_j = |h_j|
/// L_U^2, edge ratio w / (sqrt(2 pi) d_e), target Fresnel number |h_2| L_U^2 |J| (smallest singular
/// value of H_1 adj(M), finite at a focus), N_F = F_max / (2 pi), and the samples per direction of
/// the SFT (step `sft_step` with the minimax curvature `fit_curvature`, window at least 1.3 times
/// the illuminated width and 1.1 times the chirp lengths of both SFTs) and of the direct FFT (q
/// samples per Fresnel width sqrt(2 d / k) and twice the Nyquist rate; window twice the width),
/// for the same edge accuracy q = `q_for_tolerance`. The chosen operators apply the stop: on the
/// cloud (geometric), on the grid with subpixel weights (SFT, FFT, Rayleigh-Sommerfeld) or as the
/// k-disc (Debye, sin_max = a / sqrt(a^2 + d^2)).
///
/// Error budget (table tab:errors): stationary phase 1 / F_min and edge wave (geometric); hard
/// edge on a grid 0.4 / q (`grid_edge_error`); interpolation of U, e^T Q e / 8 over the edge e to
/// the nearest sample with the second derivatives Q of the mesh fit; Taylor phase, the difference
/// of the expansions of neighbours at their midpoint; Debye 1.5 / N_F, k-disc boundary 0.02 / n
/// and the periodic copies (`airy_alias_error`). For a circular stop on a grid the budget does
/// not hold within parameters["axis_zone_mm"] = 3 sqrt(2 |1/h - d/k|) of the axis (caustic of the
/// edge wave, field.axis_zone).
/// @param f cloud in the space domain (the stop is not applied yet)
/// @param distance_mm plane distance in mm (> 0)
/// @param options stop, tolerance and the rest
/// @throws std::invalid_argument if the field is not valid or not in the space domain, no usable
///         sample lies inside the stop, the stop size (or the radius of the samples) is not > 0,
///         distance_mm is not finite and > 0, an option is out of range, a forced SFT has no
///         minimax curvature, or as `fit_curvature`
[[nodiscard]] Plan plan_propagation(const GridlessField& f,
                                    double distance_mm,
                                    const PlanOptions& options = {});

}  // namespace rtt::field
