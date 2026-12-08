#include "rtt/nonseq/setup.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "rtt/math/units.hpp"
#include "rtt/model/pose.hpp"

namespace rtt::nonseq {

// the limit of the file and of the scene are one (ADR 0061, point 2)
static_assert(model::kMaxNonseqMeshTriangles == kMaxMeshTriangles);

namespace {

/// Index of the element `name` in `system`.
std::uint32_t element_index(const compile::CompiledSystem& system, const std::string& name) {
  const auto& els = system.elements();
  for (std::size_t e = 0; e < els.size(); ++e) {
    if (els[e].name == name) return static_cast<std::uint32_t>(e);
  }
  throw std::invalid_argument("nonseq: no element '" + name + "'");
}

/// deg -> rad; the upper limit of the range maps to exactly `limit_rad`, so that check_source()
/// and the detector check accept it whatever the rounding of deg_to_rad. Defensive only: in
/// IEEE double 90 (pi/180) == pi/2 and 180 (pi/180) == pi already.
double angle(double deg, double limit_deg, double limit_rad) {
  return deg == limit_deg ? limit_rad : math::deg_to_rad(deg);
}

/// Global pose of a source or detector (ADR 0057, point 6).
math::Isometry3 global_pose(const compile::CompiledSystem& system,
                            const model::Pose& pose,
                            const std::optional<std::string>& relative_to) {
  const math::Isometry3 local = model::to_isometry(pose);
  if (!relative_to) return local;
  for (const compile::NodeFrame& f : system.node_frames()) {
    if (f.location == *relative_to) return f.to_global * local;
  }
  throw std::invalid_argument("nonseq: relative_to '" + *relative_to + "' names no node");
}

EmitterShape shape(const model::SourceShape& s) {
  if (const auto* c = std::get_if<model::SourceCircle>(&s)) return Disc{c->radius};
  const auto& r = std::get<model::SourceRectangle>(s);
  return Rectangle{r.half_width_x, r.half_width_y};
}

Source source(const compile::CompiledSystem& system, const model::NonseqSource& m) {
  constexpr double kPi = std::numbers::pi;
  Source s;
  // model::validate guarantees the shape of collimated and Lambert sources; without it the
  // default disc of radius 0 fails check_source() in trace().
  const EmitterShape area = m.shape ? shape(*m.shape) : EmitterShape{Disc{0.0}};
  switch (m.kind) {
    case model::SourceKind::Point:
      s.emitter = PointEmitter{angle(m.max_angle_deg.value_or(180.0), 180.0, kPi)};
      break;
    case model::SourceKind::Collimated:
      s.emitter = CollimatedEmitter{area};
      break;
    case model::SourceKind::Lambert:
      s.emitter = LambertEmitter{area, angle(m.max_angle_deg.value_or(90.0), 90.0, kPi / 2.0)};
      break;
  }
  s.pose = global_pose(system, m.pose, m.relative_to);
  s.power = m.power;
  s.rays = m.rays;
  s.sampling = m.sampling == model::SourceSampling::Grid ? Sampling::Grid : Sampling::Random;
  s.wavelengths = m.wavelengths;
  return s;
}

/// The Detector face of the surface `id`.
std::uint32_t detector_face(const compile::CompiledSystem& system,
                            const Scene& scene,
                            const model::SurfaceId& id) {
  const std::optional<std::uint32_t> si = system.find_surface(id);
  if (si) {
    for (std::size_t f = 0; f < scene.faces().size(); ++f) {
      const Face& face = scene.faces()[f];
      if (face.kind == FaceKind::Detector && face.system_surface == *si) {
        return static_cast<std::uint32_t>(f);
      }
    }
  }
  throw std::invalid_argument("nonseq: surface '" + id.str() + "' has no detector face");
}

}  // namespace

SceneOptions scene_options(const compile::CompiledSystem& system,
                           const model::Nonsequential& section) {
  SceneOptions o;
  for (const model::NonseqBody& b : section.bodies) {
    const std::uint32_t e = element_index(system, b.element);
    if (b.rim == model::RimInteraction::Absorber) o.absorbing_rims.push_back(e);
  }
  for (const model::NonseqStop& st : section.stops) {
    o.stop_screens.push_back({element_index(system, st.element), st.screen_scale});
  }
  for (const model::NonseqDetector& d : section.detectors) {
    const auto* irr = std::get_if<model::IrradianceDetectorSpec>(&d);
    if (irr == nullptr || !irr->transparent) continue;
    const std::optional<std::uint32_t> si = system.find_surface(irr->surface);
    if (!si) throw std::invalid_argument("nonseq: no surface '" + irr->surface.str() + "'");
    const std::uint32_t e = system.surfaces()[*si].element;
    bool listed = false;
    for (const std::uint32_t x : o.transparent_detectors) listed = listed || x == e;
    if (!listed) o.transparent_detectors.push_back(e);
  }
  // the compiled meshes of the section (ADR 0061, points 4 and 5)
  for (const compile::CompiledMesh& cm : system.meshes()) {
    SceneMesh m;
    m.name = cm.name;
    m.mesh.nodes = cm.nodes;
    m.mesh.triangles = cm.triangles;
    m.to_global = cm.to_global;
    m.medium = cm.medium;
    m.interaction = cm.interaction;
    m.coating = cm.coating;
    m.scatter = cm.scatter;
    m.reflect_table = cm.reflect_table;
    m.transmit_table = cm.transmit_table;
    o.meshes.push_back(std::move(m));
  }
  return o;
}

NonseqInput make_input(const compile::CompiledSystem& system,
                       const Scene& scene,
                       const model::Nonsequential& section) {
  NonseqInput in;
  in.options.splitting =
      section.splitting == model::NonseqSplitting::Full ? Splitting::Full : Splitting::MonteCarlo;
  in.options.seed = section.seed;
  in.options.max_depth = section.max_depth;
  in.options.min_relative_power = section.min_relative_power;
  in.options.report_min_share = section.report_min_share;
  in.options.scatter_rays = section.scatter_rays;
  in.options.roulette_threshold = section.roulette_threshold;
  in.sources.reserve(section.sources.size());
  for (const model::NonseqSource& s : section.sources) in.sources.push_back(source(system, s));
  in.detectors.reserve(section.detectors.size());
  for (const model::NonseqDetector& d : section.detectors) {
    if (const auto* irr = std::get_if<model::IrradianceDetectorSpec>(&d)) {
      in.detectors.emplace_back(IrradianceDetector{detector_face(system, scene, irr->surface),
                                                   irr->pixels[0], irr->pixels[1]});
    } else {
      const auto& m = std::get<model::IntensityDetectorSpec>(d);
      in.detectors.emplace_back(IntensityDetector{global_pose(system, m.pose, m.relative_to),
                                                  angle(m.theta_max_deg, 180.0, std::numbers::pi),
                                                  m.bins[0], m.bins[1]});
    }
  }
  return in;
}

NonseqResult trace(const compile::CompiledSystem& system,
                   const model::Nonsequential& section,
                   const trace::RunControl& control) {
  // The tracer does not scatter in volumes yet (ADR 0062, PR 2); never run such a section as if
  // the body did not scatter.
  const auto scatters = [](const auto& entry) { return entry.volume_scatter.has_value(); };
  if (std::any_of(section.bodies.begin(), section.bodies.end(), scatters) ||
      std::any_of(section.meshes.begin(), section.meshes.end(), scatters)) {
    throw std::invalid_argument(
        "nonseq::trace: volume_scatter is not supported by the tracer yet (ADR 0062)");
  }
  const Scene scene = Scene::build(system, scene_options(system, section));
  const NonseqInput in = make_input(system, scene, section);
  NonseqResult result = trace(system, scene, in.sources, in.detectors, in.options, control);
  // Names of the section (ADR 0057, Nachtrag PR 6); the fields are in the order of the section.
  for (const model::NonseqSource& s : section.sources) result.sources.push_back(s.name);
  for (std::size_t d = 0; d < section.detectors.size(); ++d) {
    result.detectors[d].name =
        std::visit([](const auto& spec) { return spec.name; }, section.detectors[d]);
  }
  return result;
}

}  // namespace rtt::nonseq
