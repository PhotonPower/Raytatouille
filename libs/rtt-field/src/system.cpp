#include "rtt/field/system.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "cloud.hpp"

// Hybrid field tracing through a system with an intermediate stop (#473; decisions on #473).

namespace rtt::field {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

/// True if the event changes the field: anything but a Refract or Transmit event of order 0
/// between equal media at a surface without aperture and phase layers whose interaction is
/// Fresnel or IdealAntiReflection (a dummy plane, a detector without aperture).
bool is_surface(const compile::CompiledSystem& system, const compile::CompiledEvent& e) {
  const compile::CompiledSurface& surface = system.surfaces()[e.surface];
  const bool passive_kind =
      e.kind == model::EventKind::Refract || e.kind == model::EventKind::Transmit;
  const bool passive_interaction =
      std::holds_alternative<model::Fresnel>(surface.interaction) ||
      std::holds_alternative<model::IdealAntiReflection>(surface.interaction);
  return !passive_kind || !passive_interaction || e.medium_before != e.medium_after ||
         e.order != 0 || !surface.phases.empty() || surface.aperture.has_value();
}

/// Index of the first surface event of the path; none if there is none.
std::optional<std::size_t> first_surface(const compile::CompiledSystem& system,
                                         const compile::CompiledPath& path) {
  for (std::size_t i = 0; i < path.events.size(); ++i) {
    if (is_surface(system, path.events[i])) return i;
  }
  return std::nullopt;
}

void append(std::vector<model::Diagnostic>& to, const std::vector<model::Diagnostic>& from) {
  to.insert(to.end(), from.begin(), from.end());
}

/// Smallest |eigenvalue| of a symmetric 2x2 matrix (closed form); +inf if not finite.
double smallest_curvature(const Mat2& h) {
  if (!h.allFinite()) return kInf;
  const double mean = 0.5 * (h(0, 0) + h(1, 1));
  const double half = 0.5 * (h(0, 0) - h(1, 1));
  const double off = 0.5 * (h(0, 1) + h(1, 0));
  const double radius = std::hypot(half, off);
  return std::min(std::abs(mean - radius), std::abs(mean + radius));
}

}  // namespace

SystemField trace_system_field(const compile::CompiledSystem& system,
                               compile::PathId front,
                               const trace::PupilSampling& sampling,
                               double z_stop,
                               const chain::Aperture& stop,
                               compile::PathId back,
                               double z_target,
                               const SystemFieldOptions& options) {
  if (!std::isfinite(z_stop) || !std::isfinite(z_target) || !(z_target > z_stop)) {
    throw std::invalid_argument(
        "trace_system_field: z_stop and z_target must be finite with z_target > z_stop");
  }
  if (!stop.inside) throw std::invalid_argument("trace_system_field: the stop has no inside test");
  const compile::CompiledPath& back_path = system.path(back);  // std::out_of_range if foreign
  const std::optional<std::size_t> surface = first_surface(system, back_path);
  const double tolerance = options.plan.tolerance;
  if (!std::isfinite(tolerance) || !(tolerance > 0.0)) {
    throw std::invalid_argument("trace_system_field: the tolerance must be finite and > 0");
  }

  SystemField out;
  out.front = trace_field(system, front, sampling, z_stop, options.trace);
  append(out.warnings, out.front.warnings);

  if (!surface) {
    // no surface behind the stop: the plan's operators carry the field to the target plane
    PlanOptions po = options.plan;
    po.stop = stop;
    out.plan = plan_propagation(out.front.field, z_target - z_stop, po);
    append(out.warnings, out.plan->warnings);
    chain::ChainResult r = out.plan->run(chain::Field{out.front.field});
    for (const chain::LogEntry& e : r.log) append(out.warnings, e.warnings);
    out.log = std::move(r.log);
    out.field = std::move(r.field);
    return out;
  }

  // Surfaces follow: the rays continue only with a negligible edge wave (decisions on #473). The
  // Fresnel width is the smaller of |h_min|^(-1/2) and sqrt(L / k), L the distance from the stop
  // plane to the vertex of the first surface of the back path.
  if (!stop.edge_distance) {
    throw std::invalid_argument("trace_system_field: the stop has no edge distance");
  }
  const compile::CompiledSurface& next = system.surfaces()[back_path.events[*surface].surface];
  const double distance = next.to_global.translation().z() - z_stop;
  if (!(distance > 0.0)) {
    throw std::invalid_argument(
        "trace_system_field: the first surface of the back path must lie behind the stop plane");
  }
  GridlessField at_stop = out.front.field;
  const double k =
      2.0 * std::numbers::pi * at_stop.refractive_index / (at_stop.wavelength_um * 1e-3);
  const double w_distance = std::sqrt(distance / k);
  double ratio_max = 0.0;
  double edge_min = kInf;
  double transmitted = 0.0;
  for (std::size_t i = 0; i < at_stop.size(); ++i) {
    if (!detail::can_launch(at_stop, i)) continue;
    const Vec2& p = at_stop.points[i];
    if (!stop.inside(p.x(), p.y())) {
      // blocked like a vignetted ray of the whole path: not traced
      at_stop.status[i] = SampleStatus::OutsideStop;
      at_stop.amplitude[i] = CVec3::Constant(Complex{kNaN, kNaN});
      continue;
    }
    transmitted += 1.0;
    const double d_e = stop.edge_distance(p.x(), p.y());
    const double w = std::min(fresnel_width(smallest_curvature(at_stop.hessian[i])), w_distance);
    edge_min = std::min(edge_min, d_e);
    ratio_max = std::max(ratio_max, d_e > 0.0 ? edge_wave_ratio(w, d_e) : kInf);
  }
  out.edge_ratio = ratio_max;
  if (!(ratio_max <= tolerance)) {
    throw std::invalid_argument(
        "field.wave_before_surface: the path behind the stop has surfaces, but the edge wave at "
        "the stop is not negligible (edge ratio " +
        std::to_string(ratio_max) + " > tolerance " + std::to_string(tolerance) +
        "); the rays cannot continue (decision on #473)");
  }
  chain::LogEntry entry;
  entry.op = "aperture";
  entry.metrics["transmitted_samples"] = transmitted;
  entry.metrics["edge_distance_min_mm"] = edge_min;
  entry.metrics["edge_wave_ratio_max"] = ratio_max;
  entry.metrics["next_surface_distance_mm"] = distance;
  out.log.push_back(std::move(entry));
  RayField behind = trace_field_from(at_stop, z_stop, system, back, z_target, options.back);
  append(out.warnings, behind.warnings);
  out.rays = true;
  out.field = behind.field;
  out.back = std::move(behind);
  return out;
}

}  // namespace rtt::field
