#pragma once

/// @file system.hpp
/// Hybrid field tracing through a sequential system with an intermediate stop (I3, #473;
/// ADR 0059, point 7; Fieldtracing paper eq. system_chain, E_out = P_M T_M ... P_1 T_1 P_0 E_in:
/// every factor may use its own approximation).
///
/// Decisions on #473: the part of the system behind the stop is a second path of the model,
/// traced as rays from the field (`trace_field_from`, rays.hpp); the rays continue behind the
/// stop only if the edge wave there is negligible, otherwise the field stays wave-optical up to
/// the target plane, and surfaces behind the stop are an input error (diagnostic
/// field.wave_before_surface). Whether the edge wave is negligible decides its ratio with the
/// Fresnel width at the next surface (decision on #473 after the review).

#include <optional>
#include <vector>

#include "rtt/compile/compiled_system.hpp"
#include "rtt/field/chain.hpp"
#include "rtt/field/rays.hpp"
#include "rtt/field/selection.hpp"
#include "rtt/model/validate.hpp"
#include "rtt/trace/sources.hpp"

namespace rtt::field {

/// Options of `trace_system_field`.
struct SystemFieldOptions {
  TraceFieldOptions trace;  ///< field index, polarization and mesh of the front path
  /// Tolerance epsilon (also of the switch back to rays), variation length and the rest of the
  /// plan when no surface follows the stop; `stop` is replaced by the stop argument, `method`
  /// forces the wave-optical method.
  PlanOptions plan;
  PathFieldOptions back;  ///< mesh of the rays behind the stop
};

/// Result of `trace_system_field`.
struct SystemField {
  RayField front;  ///< field on the stop plane from the front path (stop not applied)
  /// Plan of stop + propagation to the target plane (figures, budget); only if no surface
  /// follows the stop.
  std::optional<Plan> plan;
  /// Largest edge-wave ratio w / (sqrt(2 pi) d_e) of the transmitted samples with the Fresnel
  /// width of the switch back to rays (if surfaces follow the stop), dimensionless.
  double edge_ratio = 0.0;
  /// True if the rays continue behind the stop through the back path; false if the plan's
  /// operators carry the field to the target plane.
  bool rays = false;
  std::optional<RayField> back;  ///< the rays behind the stop (if `rays`)
  chain::Field field;            ///< the field on the target plane
  /// With rays the stop (op "aperture"; metrics transmitted_samples, edge_distance_min_mm,
  /// edge_wave_ratio_max, next_surface_distance_mm), without rays the plan's operators.
  std::vector<chain::LogEntry> log;
  /// field.maslov_mirrors of both paths, the plan's warnings and those of the log.
  std::vector<model::Diagnostic> warnings;
};

/// Field on the plane z = z_target behind an intermediate stop (paper eq. system_chain):
/// 1. `trace_field` along `front` to the stop plane z = z_stop (a plane input wave, as there);
/// 2. if `back` has no surface event, `plan_propagation` of the stop and of the distance z_target
///    - z_stop chooses the operators (geometric, SFT, FFT, Debye or Rayleigh-Sommerfeld by the
///    selection rules), which carry the field to z_target in the medium of the stop plane. A
///    surface event is anything but a Refract or Transmit event of order 0 between equal media at
///    a surface without aperture and phase layers whose interaction is Fresnel or
///    IdealAntiReflection (a dummy plane or a detector without aperture);
/// 3. otherwise the rays continue, if the edge wave at the stop is negligible (decisions on
///    #473): the largest edge-wave ratio w / (sqrt(2 pi) d_e) of the transmitted samples is at
///    most epsilon, with d_e = stop.edge_distance and the Fresnel width w the smaller of
///    |h_min|^(-1/2) (h_min the eigenvalue of the Hessian smallest in magnitude) and sqrt(L / k),
///    L the distance from the stop plane to the vertex of the first surface of `back` and k the
///    wave number at the stop (a collimated beam thus counts by the distance). The samples
///    outside the stop get the status OutsideStop and are not traced, the rest is traced along
///    `back` (`trace_field_from`, with the apertures of its events).
/// The stop lies in the plane z = z_stop with its centre on the axis, in the coordinates of the
/// field (x, y in mm).
/// @param system compiled system
/// @param front path from object space to the stop plane
/// @param sampling pupil sampling of the front path
/// @param z_stop global z of the stop plane in mm
/// @param stop the stop (chain::circular_aperture, chain::rectangular_aperture or custom)
/// @param back path from the stop plane on; it starts in the medium of object space (every
///        path of rtt-compile does), so the stop plane must lie there
/// @param z_target global z of the target plane in mm, > z_stop
/// @param options trace, plan and mesh options
/// @throws std::invalid_argument if z_stop or z_target is not finite or z_target <= z_stop, the
///         stop has no inside test, the tolerance is not finite and > 0; with surfaces behind the
///         stop if the stop has no edge distance or the first surface does not lie behind the
///         stop plane, or with the message "field.wave_before_surface: ..." if the edge wave is
///         not negligible; or as `trace_field`, `plan_propagation`, `trace_field_from` and the
///         plan's operators
[[nodiscard]] SystemField trace_system_field(const compile::CompiledSystem& system,
                                             compile::PathId front,
                                             const trace::PupilSampling& sampling,
                                             double z_stop,
                                             const chain::Aperture& stop,
                                             compile::PathId back,
                                             double z_target,
                                             const SystemFieldOptions& options = {});

}  // namespace rtt::field
