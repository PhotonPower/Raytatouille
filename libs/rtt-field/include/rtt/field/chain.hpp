#pragma once

/// @file chain.hpp
/// Operators on the hybrid representation with a common interface and a protocol (ADR 0059,
/// points 2, 5 and 8; Fieldtracing `chain.*`, paper eq. system_chain and table tab:chaining;
/// #471 part A).
///
/// Every operator maps a field to a field of the hybrid form U exp(i psi) and returns a log entry
/// with its figures of merit and validity warnings:
///
///   Step s = chain::sft(field);   // s.field, s.entry
///
/// Operators are pure functions; a system E_out = P_M T_M ... P_1 T_1 P_0 E_in is a list of
/// operators applied with `run_chain`. Representations: `GridlessField` (a cloud in space or
/// frequency) and `GriddedField` (a grid with an analytic quadratic carrier, plain or on the SFT
/// lattice k = C rho'). A wrong representation is an input error (std::invalid_argument).
///
/// | operator | input -> output | accuracy (table tab:chaining) |
/// | --- | --- | --- |
/// | `geometric_propagation` | cloud (space) -> cloud (space) | O(1/F) |
/// | `lpia_surface` | cloud (space) -> cloud (space) | LPIA validity |
/// | `aperture` | cloud or plain grid (space) -> same | Kirchhoff model |
/// | `pft`, `inverse_pft` | cloud <-> cloud (frequency) | O(1/F) |
/// | `angular_spectrum` | frequency cloud or grid, plain space grid -> same | exact |
/// | `sft`, `inverse_sft` | grid with carrier <-> grid on the lattice k = C rho' | discretisation |
/// | `fft`, `inverse_fft` | plain grid <-> plain grid | discretisation |
/// | `resample` | cloud (space) -> grid with carrier (only U interpolated) | interpolation |
/// | `debye` | cloud (space, exit plane) -> grid in the focal region | about 1.5 / N_F |
/// | `rayleigh_sommerfeld` | plain space grid -> grid (direct sum) | discretisation |
///
/// Metric names carry their unit (e.g. `fresnel_width_min_mm`). Warnings are diagnostics of the
/// producer `field` with an empty location (docs/diagnostics.md).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "rtt/field/focus.hpp"
#include "rtt/field/lpia.hpp"
#include "rtt/field/mesh.hpp"
#include "rtt/field/pft.hpp"
#include "rtt/field/sft.hpp"
#include "rtt/field/types.hpp"
#include "rtt/model/validate.hpp"

namespace rtt::field::chain {

/// A field in either representation.
using Field = std::variant<GridlessField, GriddedField>;

/// Protocol entry of one operator (Fieldtracing `chain.LogEntry`).
struct LogEntry {
  std::string op;                           ///< operator name, e.g. "sft"
  std::map<std::string, double> metrics;    ///< figures of merit; the name carries the unit
  std::vector<model::Diagnostic> warnings;  ///< validity warnings (producer `field`)
};

/// Result of one operator.
struct Step {
  Field field;
  LogEntry entry;
};

/// An operator with its parameters bound, e.g. [](const Field& f) { return sft(f); }.
using Operator = std::function<Step(const Field&)>;

/// Result of `run_chain`.
struct ChainResult {
  Field field;                ///< the final field
  std::vector<LogEntry> log;  ///< one entry per operator, in order
};

/// Applies the operators in order (paper eq. system_chain).
/// @throws what an operator throws, or std::invalid_argument if an operator is empty
[[nodiscard]] ChainResult run_chain(const Field& start, std::span<const Operator> operators);

/// Source of the Jacobian in `geometric_propagation`.
enum class JacobianSource : std::uint8_t {
  Hessian,  ///< from the stored phase Hessian (`propagate`)
  Mesh,     ///< from the landing points of neighbouring rays (`mesh_jacobian`), for clouds
            ///< without a reliable Hessian; the new Hessian uses grad psi fitted on the mesh
};

/// Options of `geometric_propagation`.
struct GeometricStepOptions {
  JacobianSource jacobian = JacobianSource::Hessian;
  /// Variation length L_U of U in mm for the Fresnel-number check; none: no check.
  std::optional<double> length_u;
  double min_fresnel = 10.0;  ///< warn below this local Fresnel number (> 0)
  /// Mesh options (JacobianSource::Mesh) and the caustic threshold of |J| (both sources).
  MeshOptions mesh;
};

/// Geometric propagation by the plane distance `distance_mm` in the medium of the field (paper
/// eq. jacobian_amplitude; `propagate`). Metrics: distance_mm, fresnel_width_min_mm and
/// fresnel_width_max_mm (from the Hessian of the input), fresnel_number_min (with length_u),
/// jacobian_min_abs, maslov_max, caustic_nodes (mesh). Warnings: field.asymptotic_small_fresnel,
/// field.caustic (min |J| below the threshold), field.mesh_undetermined (JacobianSource::Mesh:
/// rays without a mesh Jacobian, status MeshUndetermined). With JacobianSource::Mesh the status
/// follows from the input status and the mesh alone.
/// @param f cloud in the space domain
/// @param distance_mm plane distance in mm
/// @throws std::invalid_argument for a wrong representation, or as `propagate`,
///         `mesh_jacobian` and `fit_derivatives` (fewer than 3 usable samples with the mesh), or if
///         length_u is set but not finite and > 0, or min_fresnel is not finite and > 0
[[nodiscard]] Step geometric_propagation(const Field& f,
                                         double distance_mm,
                                         const GeometricStepOptions& options = {});

/// LPIA step through the surface z = h(x, y) to the plane z_out (paper eq. interface_amplitude;
/// `trace_surface`, `interface_amplitude`). The field lies on z = 0 in its medium. The Jacobian
/// comes from the neighbouring rays (`mesh_jacobian`, any arrangement); the new gradient is the
/// transverse wave vector n2 k0 s_perp and the new Hessian (d k_perp / d rho_1)(d rho_2 /
/// d rho_1)^-1, both fitted on the mesh (k_perp is conserved behind the surface). Metrics:
/// z_out_mm, jacobian_min_abs, maslov_max, caustic_nodes, cos_incidence_min,
/// wavefront_radius_min_mm (k / max |h| of the new Hessian). Warnings: field.caustic,
/// field.mesh_undetermined.
/// @param f cloud in the space domain on z = 0
/// @param n2 refractive index behind the surface
/// @param sag surface in mm
/// @param sag_gradient gradient of the surface
/// @param z_out output plane in mm
/// @param mesh mesh options and caustic threshold
/// @throws std::invalid_argument for a wrong representation, or as `trace_surface` and
///         `mesh_jacobian` (fewer than 3 rays that reach the plane)
[[nodiscard]] Step lpia_surface(const Field& f,
                                double n2,
                                const Sag& sag,
                                const SagGradient& sag_gradient,
                                double z_out,
                                const MeshOptions& mesh = {});

/// A stop in the plane of the field (Fieldtracing `chain.Aperture`): the transmitting region and
/// the distance to its edge, both with x and y in mm.
struct Aperture {
  std::function<bool(double, double)> inside;
  std::function<double(double, double)> edge_distance;  ///< mm, >= 0
  /// Shape for the planner (selection.hpp): its size and, for a circle, the axis zone.
  enum class Shape : std::uint8_t { Custom, Circular, Rectangular } shape = Shape::Custom;
  /// Radius of a circle, smaller half width of a rectangle, in mm; 0 for a custom stop.
  double size_mm = 0.0;
};

/// Circular stop of radius `radius` mm, optionally with a central obscuration of `inner_radius`
/// mm (Fieldtracing `CircularAperture`): inside for inner <= r <= radius; edge distance to the
/// nearer of the two circles.
/// @throws std::invalid_argument unless 0 <= inner_radius < radius, both finite
[[nodiscard]] Aperture circular_aperture(double radius, double inner_radius = 0.0);

/// Rectangular stop |x| <= half_x, |y| <= half_y in mm (Fieldtracing `RectangularAperture`): edge
/// distance min(half_x - |x|, half_y - |y|) inside, the distance to the rectangle outside.
/// @throws std::invalid_argument unless both half widths are finite and > 0
[[nodiscard]] Aperture rectangular_aperture(double half_x, double half_y);

/// Multiplies the residual by the indicator of the stop (Kirchhoff model, table tab:chaining).
/// Phase and samples are unchanged. On a cloud the samples outside get U = 0; the edge-wave
/// ratio w / (sqrt(2 pi) d_e) (`edge_wave_ratio`, w from the smallest |h|) of the transmitted
/// samples is logged (metrics transmitted_samples, edge_distance_min_mm, edge_wave_ratio_max),
/// field.edge_wave above `tolerance`. On a plain grid each sample is weighted by the covered
/// fraction of its cell (`region_weights`; metric transmitted_area_mm2).
/// @param f cloud or plain grid in the space domain
/// @param stop the stop
/// @param tolerance epsilon of the selection rules (> 0)
/// @param oversample sub-samples per cell and axis for the grid (>= 1)
/// @throws std::invalid_argument for a wrong representation, an empty function of the stop, or a
///         bad tolerance or oversample
[[nodiscard]] Step aperture(const Field& f,
                            const Aperture& stop,
                            double tolerance = 1e-2,
                            std::size_t oversample = 8);

/// Pointwise Fourier transform of a space cloud (`rtt::field::pft`). Metrics: fresnel_width_min_mm,
/// fresnel_width_max_mm, fresnel_number_min (with length_u). Warnings of `pft`.
/// @throws std::invalid_argument for a wrong representation, or as `rtt::field::pft`
[[nodiscard]] Step pft(const Field& f, const PftOptions& options = {});

/// Inverse pointwise Fourier transform of a frequency cloud (`rtt::field::inverse_pft`); metrics
/// as `pft` with the spectral Hessian (names ending in _per_mm).
/// @throws std::invalid_argument for a wrong representation, or as `rtt::field::inverse_pft`
[[nodiscard]] Step inverse_pft(const Field& f, const PftOptions& options = {});

/// Plane-wave propagation by dz mm, F -> F exp(i k_z dz) (Stamnes, PHYS 261 Part 2, Eq.
/// (0.1.5)), exact in every chart (Fieldtracing `chain.angular_spectrum`):
/// - frequency cloud: psi~ += k_z dz, grad psi~ -= dz k / k_z, Hessian -= dz (I / k_z + k k^T /
///   k_z^3); the residual is unchanged; samples with |k| >= k get the status Evanescent and NaN;
/// - frequency grid without carrier: values exp(i k_z dz) (Im k_z >= 0: evanescent parts decay);
/// - frequency grid with carrier B: the paraxial part -dz |k|^2 / (2 k) goes into the carrier
///   (B - dz / k I), the rest exp(i (k_z + |k|^2 / (2 k)) dz) into the values, so they stay smooth
///   for the inverse SFT;
/// - plain space grid: the carrier is folded into the values (`physical`), then `angular_spectrum`
///   of propagation.hpp per component; the output has no carrier.
/// Metrics: dz_mm and sin_theta_max (cloud), evanescent_fraction (frequency grid), grid (space).
/// @throws std::invalid_argument for a space cloud ("transform first"), a space grid that is not
///         plain or whose carrier is not resolved (`physical`), or a dz that is not finite
[[nodiscard]] Step angular_spectrum(const Field& f, double dz);

/// SFT of a plain space grid with carrier C (`rtt::field::sft`). Metrics: fresnel_width_min_mm,
/// samples_per_w_c, window_mm, sft_gain (`sft_gain` with F_a = min |c| (n step / 2)^2 and q =
/// w_c / step, w_c = sqrt(2 / max |c|)). Warnings: field.sft_sampling.
/// @throws std::invalid_argument for a wrong representation ("use fft" for C = 0), or as
///         `rtt::field::sft`
[[nodiscard]] Step sft(const Field& f, const SftOptions& options = {});

/// Inverse SFT of a frequency grid with carrier (`rtt::field::inverse_sft`); metric
/// samples_per_w_c of L^T B L.
/// @throws std::invalid_argument for a wrong representation ("use inverse_fft" for B = 0), or as
///         `rtt::field::inverse_sft`
[[nodiscard]] Step inverse_sft(const Field& f);

/// Fourier transform of a plain space grid (`ft`, convention (2 pi)^-2); a carrier is folded into
/// the values first (`physical`). Output: plain frequency grid with step 2 pi / (n step), no
/// carrier. Metrics: window_mm, k_max_over_k (pi / step / k).
/// @throws std::invalid_argument for a wrong representation, or as `physical`
[[nodiscard]] Step fft(const Field& f);

/// Inverse Fourier transform of a plain frequency grid (`ift`); the carrier is folded in first.
/// Metric: window_per_mm.
/// @throws std::invalid_argument for a wrong representation, or as `physical`
[[nodiscard]] Step inverse_fft(const Field& f);

/// Resamples a space cloud on an n x n grid with the carrier C (`to_grid`; only U is
/// interpolated). Metrics: residual_phase_per_step (max |grad (psi - 1/2 rho^T C rho)| step over
/// the usable samples, must be <= pi), window_mm.
/// @param f cloud in the space domain
/// @param n samples per axis
/// @param step grid step in mm
/// @param curvature carrier C in 1/mm²
/// @throws std::invalid_argument for a wrong representation, or as `to_grid`
[[nodiscard]] Step resample(const Field& f,
                            std::size_t n,
                            double step,
                            const Mat2& curvature = Mat2::Zero());

/// Field near the focus by the Debye integral (`rtt::field::debye`). Metrics: distance_mm,
/// sin_max, fresnel_number. Warnings: field.debye_small_fresnel.
/// @param f cloud in the space domain on the exit plane
/// @param distance_mm distance from the exit plane to the target plane in mm
/// @param sin_max sine of the marginal-ray angle
/// @param options sampling of the Debye integral
/// @throws std::invalid_argument for a wrong representation, or as `rtt::field::debye`
[[nodiscard]] Step debye(const Field& f,
                         double distance_mm,
                         double sin_max,
                         const DebyeOptions& options = {});

/// Direct Rayleigh-Sommerfeld integral (kernel of the first kind, `rayleigh_sommerfeld_kernel`)
/// onto the centred n_out x n_out grid at `distance_mm`: rectangle rule over a plain space grid,
/// cost N_in N_out (samples with U = 0 are skipped). Metrics: distance_mm, sources.
/// @param f plain space grid (its carrier must be resolved, `physical`)
/// @param distance_mm plane distance in mm (> 0)
/// @param n_out output samples per axis (> 0)
/// @param step_out output step in mm (> 0)
/// @throws std::invalid_argument for a wrong representation, a bad output grid or distance, or as
///         `physical`
[[nodiscard]] Step rayleigh_sommerfeld(const Field& f,
                                       double distance_mm,
                                       std::size_t n_out,
                                       double step_out);

}  // namespace rtt::field::chain
