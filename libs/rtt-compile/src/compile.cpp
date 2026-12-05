#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "rtt/coating/catalog.hpp"
#include "rtt/coating/thickness.hpp"
#include "rtt/compile/compiled_system.hpp"
#include "rtt/compile/errors.hpp"
#include "rtt/compile/perturbation.hpp"
#include "rtt/diagnostics/codes.hpp"
#include "rtt/material/uniaxial.hpp"
#include "rtt/math/isometry.hpp"
#include "rtt/math/units.hpp"
#include "rtt/math/zernike.hpp"
#include "rtt/model/parameters.hpp"

namespace rtt::compile {
namespace {

/// The surface of the system stop (ADR 0039, point 3; ADR 0049, point 3): the surface named by
/// aperture.stop if it is active, else the surface of the first active Stop element; none
/// without an active stop. validate allows at most one active stop (stop.multiple) and checks
/// that aperture.stop names a surface (stop.surface_unknown).
std::optional<std::uint32_t> stop_surface_of(const std::vector<CompiledSurface>& surfaces,
                                             const model::SystemAperture& aperture) {
  if (const std::optional<model::SurfaceId>& named = aperture.stop) {
    const model::SurfaceId& id = named.value();
    for (std::size_t i = 0; i < surfaces.size(); ++i) {
      if (surfaces[i].id != id) continue;
      if (surfaces[i].active) return static_cast<std::uint32_t>(i);
      break;
    }
  }
  for (std::size_t i = 0; i < surfaces.size(); ++i) {
    if (surfaces[i].element_kind == model::ElementKind::Stop && surfaces[i].active) {
      return static_cast<std::uint32_t>(i);
    }
  }
  return std::nullopt;
}

/// Index of the first event at `surface` in `events`, whatever its kind; none if there is none.
std::optional<std::size_t> first_event_at(const std::vector<CompiledEvent>& events,
                                          std::uint32_t surface) {
  for (std::size_t e = 0; e < events.size(); ++e) {
    if (events[e].surface == surface) return e;
  }
  return std::nullopt;
}

/// Dependent false for the static_assert over the BaseShape alternatives in compile_shape().
template <class>
inline constexpr bool kUnhandledShape = false;

/// The values of `params` in order (polynomial coefficients of a shape).
std::vector<double> values(const std::vector<model::Param>& params) {
  std::vector<double> out;
  out.reserve(params.size());
  for (const model::Param& p : params) out.push_back(p.value);
  return out;
}

/// Phase layers of the model as phase functions of rtt-geom (ADR 0025, point 1): the same numbers
/// (lines per mm; coefficients in rad, no factor 2 pi), only parameters turned into values and
/// orientation_deg into rad. validate() guarantees lines_per_mm > 0 and normalization_radius > 0;
/// non-finite coefficients or orientations (only possible through the API) make the rtt-geom
/// constructors throw std::invalid_argument.
template <class>
inline constexpr bool kUnhandledPhase = false;

std::vector<geom::PhaseFunction<double>> compile_phases(
    const std::vector<model::PhaseLayer>& phases) {
  std::vector<geom::PhaseFunction<double>> out;
  out.reserve(phases.size());
  for (const model::PhaseLayer& layer : phases) {
    out.push_back(std::visit(
        [](const auto& p) -> geom::PhaseFunction<double> {
          using P = std::decay_t<decltype(p)>;
          if constexpr (std::is_same_v<P, model::LinearGrating>) {
            return geom::LinearGratingPhase<double>(p.lines_per_mm.value,
                                                    math::deg_to_rad(p.orientation_deg));
          } else if constexpr (std::is_same_v<P, model::RadialPhase>) {
            std::vector<double> coefficients;
            coefficients.reserve(p.coefficients.size());
            for (const model::Param& c : p.coefficients) coefficients.push_back(c.value);
            return geom::RadialPhasePolynomial<double>(p.normalization_radius.value,
                                                       std::move(coefficients));
          } else if constexpr (std::is_same_v<P, model::ChirpedGrating>) {
            std::vector<double> lines;
            lines.reserve(p.lines_per_mm.size());
            for (const model::Param& g : p.lines_per_mm) lines.push_back(g.value);
            return geom::ChirpedGratingPhase<double>(std::move(lines), p.normalization_radius.value,
                                                     math::deg_to_rad(p.orientation_deg));
          } else {
            static_assert(kUnhandledPhase<P>, "compile_phases: unhandled phase layer");
          }
        },
        layer));
  }
  return out;
}

std::string idx(const std::string& base, std::size_t i) {
  return base + "/" + std::to_string(i);
}

std::string join_errors(const std::vector<model::Diagnostic>& diagnostics) {
  std::string text = "cannot compile system";
  for (const auto& d : diagnostics) text += "\n  " + model::to_string(d);
  return text;
}

/// What the path builder needs to know about an element.
struct ElementInfo {
  model::ElementKind kind = model::ElementKind::Lens;
  /// Lens and Plate: one medium per segment (segment i between surfaces i and i + 1, ADR 0017).
  /// Mirror: the substrate, if any, as one body. Empty if the element has no material. With a
  /// material change of a Perturbation the perturbed media (ADR 0036, point 1c).
  std::vector<std::uint32_t> media;
  /// The nominal media (equal to `media` without material changes): the structure of the
  /// element (segmented, ambiguous inner surfaces) comes from them, so that a Perturbation never
  /// changes the path rules.
  std::vector<std::uint32_t> structure_media;
  /// JSON pointer of the material of each entry of `media`: .../material for the shorthand,
  /// .../material/<i> for a list entry.
  std::vector<std::string> media_locations;
  /// The media follow the segments: every Lens, and a Plate with different segment materials.
  /// Otherwise (Mirror, Plate of one material) Refract toggles inside <-> environment.
  bool segmented = false;
  /// A crystal whose parts could not be resolved (errors reported): no media, and its events
  /// are not checked against the crystal path rules, to avoid follow-up errors.
  bool unresolved_crystal = false;
  /// A material of the element could not be resolved (reported): material changes are skipped.
  bool unresolved_material = false;
  /// False if the element or an ancestor has active false (ADR 0049): no path visits it.
  bool active = true;
  std::string location;             ///< JSON pointer of the element
  std::uint32_t first_surface = 0;  ///< surfaces [first_surface, first_surface + count)
  std::uint32_t surface_count = 0;
};

/// Collects the pieces of a CompiledSystem and all errors found on the way.
class Compiler {
 public:
  Compiler(const model::System& system,
           const material::MaterialLibrary& materials,
           const coating::CoatingLibrary& coatings,
           const coating::BsdfLibrary& bsdfs,
           const Perturbation& perturbation)
      : system_(system),
        materials_(materials),
        coatings_(coatings),
        bsdfs_(bsdfs),
        perturbation_(perturbation) {
    for (const auto& w : system.wavelengths) wavelengths_um_.push_back(w.um);
  }

  void run() {
    if (wavelengths_um_.size() > std::numeric_limits<std::uint16_t>::max()) {
      report("wavelengths.too_many", "/wavelengths",
             "at most 65535 wavelengths are supported (RayBatch::wl is 16 bit)");
    }
    // The environment is always media_[0] (CompiledSystem::environment_medium()).
    const std::optional<std::uint32_t> environment =
        medium(system_.environment.medium, "/environment/medium");
    environment_ = environment.value_or(0);
    environment_resolved_ = environment.has_value();
    // The medium of the object space (ADR 0037) is where every path starts; the environment if the
    // object has none. Resolved after the environment, which stays media_[0].
    object_medium_ = environment_;
    if (system_.object.medium) {
      object_medium_ = medium(*system_.object.medium, "/object/medium").value_or(environment_);
    }
    check_object_na();
    check_air_range();
    check_perturbation_values();
    const math::Isometry3 root = model::to_isometry(system_.root.pose);
    node_frames_.push_back({"/root", math::Isometry3::identity(), root});
    add_assembly(system_.root, root, std::nullopt, "/root", system_.root.active);
    check_perturbation_targets();
    // ADR 0038, point 3: the vertex z of the surface object.reference names, in its nominal frame.
    if (system_.object.reference) {
      for (std::size_t k = 0; k < surfaces_.size(); ++k) {
        if (surfaces_[k].id != *system_.object.reference) continue;
        reference_vertex_z_ = nominal_surfaces_[k].translation().z();
        break;
      }
    }
    for (std::size_t p = 0; p < system_.paths.size(); ++p) {
      paths_.push_back(build_path(system_.paths[p], idx("/paths", p)));
    }
    check_stop_on_paths();
    check_wavelength_ranges();
    if (system_.nonsequential) {
      for (std::size_t i = 0; i < system_.nonsequential->meshes.size(); ++i) {
        add_mesh(system_.nonsequential->meshes[i], idx("/nonsequential/meshes", i));
      }
    }
  }

  /// A triangle mesh body (ADR 0061, point 4): the medium of its material, the coating with that
  /// medium as substrate, the scattering tables and the global frame from relative_to.
  void add_mesh(const model::NonseqMesh& m, const std::string& location) {
    CompiledMesh c;
    c.name = m.name;
    c.location = location;
    math::Isometry3 frame = math::Isometry3::identity();
    if (m.relative_to) {
      bool found = false;
      for (const NodeFrame& f : node_frames_) {
        if (f.location == *m.relative_to) {
          frame = f.to_global;
          found = true;
          break;
        }
      }
      // validate reports an unknown node (nonsequential.relative_to_unknown) before compile
      if (!found) throw std::logic_error("compile: relative_to of a mesh names no node");
    }
    c.to_global = frame * model::to_isometry(m.pose);
    c.medium = environment_;
    if (m.material) c.medium = medium(*m.material, location + "/material").value_or(environment_);
    c.interaction = m.interaction;
    if (const auto* ref = std::get_if<model::CoatingRef>(&m.interaction)) {
      if (const auto coating = compiled_coating(ref->name, location + "/interaction/name")) {
        c.coating = SurfaceCoating{*coating, c.medium};
      }
    }
    c.scatter = m.scatter;
    if (m.scatter) {
      const model::SurfaceScatter& sc = *m.scatter;
      if (const std::optional<model::ScatterModel>& r = sc.reflect; r.has_value()) {
        c.reflect_table = resolve_table(r.value(), location + "/scatter/reflect/name");
      }
      if (const std::optional<model::ScatterModel>& t = sc.transmit; t.has_value()) {
        c.transmit_table = resolve_table(t.value(), location + "/scatter/transmit/name");
      }
    }
    c.nodes.reserve(m.nodes.size() / 3);
    for (std::size_t k = 0; k + 2 < m.nodes.size(); k += 3) {
      c.nodes.emplace_back(m.nodes[k], m.nodes[k + 1], m.nodes[k + 2]);
    }
    c.triangles.reserve(m.triangles.size() / 3);
    for (std::size_t k = 0; k + 2 < m.triangles.size(); k += 3) {
      c.triangles.push_back({m.triangles[k], m.triangles[k + 1], m.triangles[k + 2]});
    }
    meshes_.push_back(std::move(c));
  }

  std::vector<model::Diagnostic> errors_;
  std::vector<model::Diagnostic> warnings_;
  std::vector<double> wavelengths_um_;
  std::vector<CompiledSurface> surfaces_;
  std::vector<NodeFrame> node_frames_;  // pre-order, see CompiledSystem::node_frames()
  std::vector<CompiledElement>
      compiled_elements_;  ///< in tree order, see CompiledSystem::elements()
  std::vector<CompiledMedium> media_;
  std::vector<CompiledCoating> compiled_coatings_;
  std::vector<CompiledPath> paths_;
  std::vector<CompiledMesh> meshes_;
  /// The nominal vertex z of the reference surface of the object distance (ADR 0038), if any.
  std::optional<double> reference_vertex_z_;

 private:
  /// Adds a diagnostic with the severity of `code` in the registry: errors make compile() throw,
  /// warnings end up in CompiledSystem::diagnostics().
  void report(diagnostics::DiagnosticCode code, std::string location, std::string message) {
    auto& list = code.severity() == model::Severity::Error ? errors_ : warnings_;
    list.push_back(
        {code.severity(), std::move(location), std::move(message), std::string(code.str())});
  }

  /// Warning for every path that does not visit the stop of a system that has one (ADR 0023;
  /// ADR 0039, point 3): aiming, pupils, Seidel sums and OPD on such a path throw NoStopError.
  void check_stop_on_paths() {
    const std::optional<std::uint32_t> stop = stop_surface_of(surfaces_, system_.aperture);
    if (!stop) return;
    for (std::size_t p = 0; p < paths_.size(); ++p) {
      if (first_event_at(paths_[p].events, *stop)) continue;
      // The Stop element by its name, a stop surface (aperture.stop) by its id.
      const CompiledSurface& s = surfaces_[*stop];
      const std::string name =
          s.element_kind == model::ElementKind::Stop ? s.element_name : s.id.str();
      report("stop.not_on_path", idx("/paths", p),
             "path '" + paths_[p].name + "' does not visit the stop '" + name +
                 "': aiming, pupils, Seidel sums and OPD on it need a stop (NoStopError)");
    }
  }

  /// Index of the medium for `reference`, resolving and evaluating it on first use.
  std::optional<std::uint32_t> medium(const std::string& reference, const std::string& location) {
    if (const auto it = medium_index_.find(reference); it != medium_index_.end()) {
      return it->second;
    }
    std::shared_ptr<const material::Material> material;
    try {
      material = materials_.resolve(reference);
    } catch (const material::UnknownMaterial& e) {
      report("material.unknown", location, e.what());
      return std::nullopt;
    }
    // Materials are evaluated once per wavelength into constants (ADR 0014).
    CompiledMedium m{reference, {}};
    m.index.reserve(wavelengths_um_.size());
    for (const double wl : wavelengths_um_) {
      m.index.push_back(
          material->index(wl, system_.environment.temperature_c, system_.environment.pressure_atm));
    }
    const auto index = static_cast<std::uint32_t>(media_.size());
    media_.push_back(std::move(m));
    media_checks_.push_back({material->wavelength_range_um(), location, false});
    medium_index_.emplace(reference, index);
    return index;
  }

  /// Medium of a crystal element (ADR 0026, points 1-3), a medium of its own: n_O and n_E per
  /// wavelength and the optic axis `axis` (element coordinates) rotated into global coordinates
  /// and normalised. Each part is resolved with its own JSON pointer (material.unknown);
  /// kappa != 0 at a system wavelength is crystal.absorbing at the part. None if a part cannot
  /// be resolved. `location` is the JSON pointer of the element.
  std::optional<std::uint32_t> crystal_medium(const model::CrystalMaterial& crystal,
                                              const std::array<double, 3>& axis,
                                              const math::Isometry3& to_global,
                                              const std::string& location) {
    const std::string where = location + "/material";
    const auto part = [&](const std::string& reference,
                          const char* name) -> std::shared_ptr<const material::Material> {
      try {
        return materials_.resolve(reference);
      } catch (const material::UnknownMaterial& e) {
        report("material.unknown", where + "/" + name, e.what());
        return nullptr;
      }
    };
    auto ordinary = part(crystal.ordinary, "ordinary");
    auto extraordinary = part(crystal.extraordinary, "extraordinary");
    if (ordinary == nullptr || extraordinary == nullptr) return std::nullopt;
    const material::UniaxialMaterial uniaxial(std::move(ordinary), std::move(extraordinary));

    CompiledMedium m{crystal.ordinary, {}};
    m.reference_extraordinary = crystal.extraordinary;
    m.index.reserve(wavelengths_um_.size());
    m.index_extraordinary.reserve(wavelengths_um_.size());
    const double t = system_.environment.temperature_c;
    const double p = system_.environment.pressure_atm;
    bool absorbing_o = false;
    bool absorbing_e = false;
    for (const double wl : wavelengths_um_) {
      const math::Complex n_o = uniaxial.n_ordinary(wl, t, p);
      const math::Complex n_e = uniaxial.n_extraordinary(wl, t, p);
      // M4 has no absorbing crystals (ADR 0026, point 1); one error per part.
      if (n_o.imag() != 0.0 && !absorbing_o) {
        absorbing_o = true;
        report("crystal.absorbing", where + "/ordinary",
               "kappa = " + number(n_o.imag()) + " at " + number(wl) +
                   " um: absorbing crystals "
                   "are not supported in M4 (ADR 0026)");
      }
      if (n_e.imag() != 0.0 && !absorbing_e) {
        absorbing_e = true;
        report("crystal.absorbing", where + "/extraordinary",
               "kappa = " + number(n_e.imag()) + " at " + number(wl) +
                   " um: absorbing crystals "
                   "are not supported in M4 (ADR 0026)");
      }
      m.index.push_back(n_o);
      m.index_extraordinary.push_back(n_e.real());
    }
    m.optic_axis = to_global.apply_vector(math::Vec3(axis[0], axis[1], axis[2])).normalized();

    const auto index = static_cast<std::uint32_t>(media_.size());
    media_.push_back(std::move(m));
    media_checks_.push_back({uniaxial.wavelength_range_um(), where, true});
    return index;
  }

  /// Material changes of the overlay for `element` (ADR 0036, point 1c): replaces the perturbed
  /// entries of info.media by media of their own. One material (the shorthand, or a list of equal
  /// entries, ADR 0035, point 2, addendum #254): one perturbed medium for all segments, from
  /// segment 0 of the list; otherwise the entry of the segment. Errors at the material of the
  /// element
  /// (at the element itself if it has none): tolerances.material_unsupported for a crystal or an
  /// element without material.
  /// @throws std::invalid_argument for a `segment` that does not fit the element (see compile())
  void apply_material_changes(const model::Element& element, ElementInfo& info) {
    const auto first = perturbation_.materials.lower_bound(MaterialTarget{element.name, {}});
    for (auto it = first; it != perturbation_.materials.end() && it->first.element == element.name;
         ++it) {
      used_material_elements_.insert(element.name);
      const auto& [target, change] = *it;
      if (element.crystal) {
        report(
            "tolerances.material_unsupported", info.location + "/material",
            "material tolerance at the crystal element '" + element.name + "' (ADR 0035, point 2)");
        continue;
      }
      if (info.media.empty()) {
        report("tolerances.material_unsupported", info.location,
               "material tolerance at the element '" + element.name +
                   "' without material (ADR 0035, point 2)");
        continue;
      }
      const auto& list = element.segment_materials;
      // A list of equal entries is one material, like the shorthand (ADR 0035, point 2).
      const bool one_material =
          std::adjacent_find(list.begin(), list.end(), std::not_equal_to<>()) == list.end();
      const std::string what = "compile: the material change of element '" + element.name;
      std::size_t k = 0;  // the segment of a list (0 for the shorthand)
      if (list.empty()) {
        if (target.segment.has_value()) {
          throw std::invalid_argument(what + "' has one material and takes no segment");
        }
      } else {
        if (!target.segment.has_value()) {
          throw std::invalid_argument(what + "' needs a segment");
        }
        k = target.segment.value();
        if (one_material && k != 0) {
          throw std::invalid_argument(
              what + "' has one material in all segments and takes only segment 0");
        }
        if (k >= list.size()) {
          throw std::invalid_argument(what + "' needs a segment below " +
                                      std::to_string(list.size()));
        }
      }
      if (change.is_zero() || info.unresolved_material) continue;  // its error stops compile()
      if (!one_material) {
        if (const auto m = perturbed_medium(info.media[k], change, info.media_locations[k])) {
          info.media[k] = *m;
        }
      } else if (const auto m = perturbed_medium(info.media[0], change, info.media_locations[0])) {
        info.media.assign(info.media.size(), *m);  // the shorthand holds for all segments
      }
    }
  }

  /// Medium of `nominal` with the material change `change` (ADR 0036, point 1c; MaterialChange):
  /// n_d, n_F and n_C of the nominal material at the vacuum wavelengths of the lines (absolute,
  /// at the environment temperature and pressure, as the medium), D = n_F - n_C,
  /// nu_d = (n_d - 1) / D, D' = (n_d + dn - 1) / (nu_d + dnu) and per system wavelength
  /// n' = n + dn + (D'/D - 1)(n - n_d) on the real part, kappa unchanged; D = 0: n' = n + dn.
  /// At lambda_d the bracket is exactly 0, so n'_d = n_d + dn up to one rounding. Errors at
  /// `location`: tolerances.material_unsupported (line outside the range, kappa != 0 at a line),
  /// tolerances.abbe_on_const (dnu != 0 with D = 0), tolerances.limit_invalid (n_d + dn <= 1,
  /// nu_d + dnu <= 0). None after an error, also if the material did not resolve (reported by
  /// medium()).
  std::optional<std::uint32_t> perturbed_medium(std::uint32_t nominal,
                                                const MaterialChange& change,
                                                const std::string& location) {
    const std::string reference = media_[nominal].reference;
    std::shared_ptr<const material::Material> material;
    try {
      material = materials_.resolve(reference);
    } catch (const material::UnknownMaterial&) {
      return std::nullopt;  // reported by medium()
    }
    // n_d, n_F, n_C with the helper that also gives the class limits of abbe (#260).
    const FraunhoferIndices lines = fraunhofer_indices(*material, system_.environment.temperature_c,
                                                       system_.environment.pressure_atm);
    constexpr std::array<const char*, 3> kNames{"d", "F", "C"};
    switch (lines.status) {
      case FraunhoferIndices::Status::OutOfRange:
        report("tolerances.material_unsupported", location,
               std::string("the line ") + kNames.at(lines.line) + " (" +
                   number(lines.wavelength_um) +
                   " um in vacuum) is outside the valid range of material '" + reference +
                   "': no material tolerance (ADR 0036, point 1c)");
        return std::nullopt;
      case FraunhoferIndices::Status::Complex:
        report("tolerances.material_unsupported", location,
               std::string("material '") + reference + "' has a complex index at the line " +
                   kNames.at(lines.line) + ": no material tolerance (ADR 0035, point 2)");
        return std::nullopt;
      case FraunhoferIndices::Status::Ok:
        break;
    }
    const double nd = lines.nd;
    const double dispersion = lines.dispersion();  // D = n_F - n_C
    if (dispersion == 0.0 && change.delta_vd != 0.0) {
      report("tolerances.abbe_on_const", location,
             "Abbe number tolerance at material '" + reference +
                 "' with n_F = n_C: nu_d is not defined (ADR 0035, point 2)");
      return std::nullopt;
    }
    if (!(nd + change.delta_nd > 1.0)) {
      report("tolerances.limit_invalid", location,
             "n_d + delta n_d = " + number(nd + change.delta_nd) + " <= 1 for material '" +
                 reference + "' (ADR 0036, point 1c)");
      return std::nullopt;
    }
    double scale = 1.0;  // D'/D
    // No nu_d for D = 0.
    if (const std::optional<double> abbe = lines.abbe_number()) {
      const double vd = *abbe;
      if (!(vd + change.delta_vd > 0.0)) {
        report("tolerances.limit_invalid", location,
               "nu_d + delta nu_d = " + number(vd + change.delta_vd) + " <= 0 for material '" +
                   reference + "' (ADR 0036, point 1c)");
        return std::nullopt;
      }
      scale = (nd + change.delta_nd - 1.0) / (vd + change.delta_vd) / dispersion;
    }
    CompiledMedium m{reference, {}};
    m.index.reserve(media_[nominal].index.size());
    for (const math::Complex& value : media_[nominal].index) {
      m.index.emplace_back(value.real() + change.delta_nd + (scale - 1.0) * (value.real() - nd),
                           value.imag());
    }
    const auto index = static_cast<std::uint32_t>(media_.size());
    MediumCheck check = media_checks_[nominal];
    media_.push_back(std::move(m));
    media_checks_.push_back(std::move(check));
    return index;
  }

  /// Every system wavelength must lie in the valid range of every medium that a path uses
  /// (decided for #23); unused media are not checked. One error per medium, at the first place
  /// on a path where the ray meets it: /environment/medium or the material of an element.
  /// Runs only if nothing failed before: after an unresolved material the medium indices of
  /// the events are placeholders that may not even exist in media_.
  /// The object-space NA is read paraxially, tan U = NA / n, with n of the object space (ADR 0037).
  /// NA >= n is not physical. For air validate reports it (aperture.na_not_physical), so only an
  /// object medium other than AIR is checked here, at the reference wavelength.
  void check_object_na() {
    if (system_.aperture.type != model::SystemApertureType::ObjectSpaceNA) return;
    if (!system_.object.medium || *system_.object.medium == "AIR") return;
    const auto resolved = medium_index_.find(*system_.object.medium);
    if (resolved == medium_index_.end()) return;  // unresolved: material.unknown is reported
    std::size_t reference = 0;
    for (std::size_t i = 0; i < system_.wavelengths.size(); ++i) {
      if (system_.wavelengths[i].reference) reference = i;
    }
    const double n = media_[resolved->second].index[reference].real();
    const double na = system_.aperture.value.value;
    if (na >= n) {
      report("aperture.na_exceeds_index", "/aperture/value",
             "object-space NA " + std::to_string(na) + " is not below the index " +
                 std::to_string(n) + " of the object medium '" + *system_.object.medium + "'");
    }
  }

  /// AIR (the environment or the object space) outside the range of validity of the Ciddor
  /// formula (docs/quellen.md, "Brechzahl der Luft (Ciddor)": NIST calculator 0.3 to 1.7 um,
  /// -40 to 100 degC, 10 to 140 kPa): a warning, the index is extrapolated (decision in #335).
  void check_air_range() {
    const bool environment = system_.environment.medium == "AIR";
    const bool object = system_.object.medium && *system_.object.medium == "AIR";
    if (!environment && !object) return;
    constexpr double kMinUm = 0.3;
    constexpr double kMaxUm = 1.7;
    constexpr double kMinC = -40.0;
    constexpr double kMaxC = 100.0;
    constexpr double kMinKpa = 10.0;
    constexpr double kMaxKpa = 140.0;
    constexpr double kKpaPerAtm = 101.325;
    std::vector<std::string> outside;
    for (const double wl : wavelengths_um_) {
      if (wl < kMinUm || wl > kMaxUm) outside.push_back("wavelength " + number(wl) + " um");
    }
    const double t = system_.environment.temperature_c;
    if (t < kMinC || t > kMaxC) outside.push_back("temperature " + number(t) + " degC");
    const double p = system_.environment.pressure_atm * kKpaPerAtm;
    if (p < kMinKpa || p > kMaxKpa) outside.push_back("pressure " + number(p) + " kPa");
    if (outside.empty()) return;
    std::string what;
    for (const std::string& o : outside) what += (what.empty() ? "" : ", ") + o;
    report("environment.air_out_of_range", environment ? "/environment/medium" : "/object/medium",
           "AIR outside the range of the Ciddor formula (0.3 to 1.7 um, -40 to 100 degC, 10 to "
           "140 kPa): " +
               what + "; the index is extrapolated");
  }

  void check_wavelength_ranges() {
    if (!errors_.empty()) return;
    check_coating_ranges();
    std::vector<std::optional<std::string>> where(media_.size());
    for (const CompiledPath& path : paths_) {
      for (const CompiledEvent& event : path.events) {
        const ElementInfo& element = elements_[surface_element_[event.surface]];
        for (const std::uint32_t m : {event.medium_before, event.medium_after}) {
          if (where[m]) continue;
          if (m == environment_) {
            where[m] = "/environment/medium";
          } else if (const auto j = std::find(element.media.begin(), element.media.end(), m);
                     j != element.media.end()) {
            // The material of this element: shorthand or list entry (ADR 0017, #27).
            where[m] = element.media_locations[static_cast<std::size_t>(j - element.media.begin())];
          } else {
            where[m] = media_checks_[m].location;  // medium of an element entered earlier
          }
        }
      }
    }
    for (std::size_t m = 0; m < media_.size(); ++m) {
      const std::optional<material::WavelengthRange>& range = media_checks_[m].range;
      const std::optional<std::string>& location = where[m];
      if (!location.has_value() || !range.has_value()) continue;
      const material::WavelengthRange& valid = range.value();
      for (const double wl : wavelengths_um_) {
        if (valid.contains(wl)) continue;
        if (!media_checks_[m].crystal) {
          report("material.wavelength_out_of_range", location.value(),
                 "wavelength " + number(wl) + " um is outside the valid range [" +
                     number(valid.min_um) + ", " + number(valid.max_um) + "] um of material '" +
                     media_[m].reference + "'");
        } else {
          // A crystal is valid where both parts are (#129); disjoint ranges have no common one.
          const std::string crystal = "crystal ('" + media_[m].reference + "', '" +
                                      media_[m].reference_extraordinary + "')";
          report("material.wavelength_out_of_range", location.value(),
                 valid.min_um > valid.max_um
                     ? "the ordinary and extraordinary parts of the " + crystal +
                           " have no common valid range of wavelengths"
                     : "wavelength " + number(wl) + " um is outside the common valid range [" +
                           number(valid.min_um) + ", " + number(valid.max_um) + "] um of the " +
                           crystal);
        }
        break;
      }
    }
  }

  /// Every system wavelength must lie in the valid range of every layer material of a coating
  /// on a surface that a path uses (as for media, #23). One error per coating and layer, at
  /// the interaction of the first such surface.
  void check_coating_ranges() {
    std::vector<std::optional<std::string>> where(compiled_coatings_.size());
    for (const CompiledPath& path : paths_) {
      for (const CompiledEvent& event : path.events) {
        const auto& coating = surfaces_[event.surface].coating;
        if (coating && !where[coating->coating]) {
          where[coating->coating] = surface_locations_[event.surface] + "/interaction/name";
        }
      }
    }
    for (const CoatingCheck& check : coating_checks_) {
      const std::optional<std::string>& location = where[check.coating];
      if (!location.has_value() || !check.range.has_value()) continue;
      const material::WavelengthRange& valid = check.range.value();
      for (const double wl : wavelengths_um_) {
        if (valid.contains(wl)) continue;
        report("coating.wavelength_out_of_range", location.value(),
               "wavelength " + number(wl) + " um is outside the valid range [" +
                   number(valid.min_um) + ", " + number(valid.max_um) + "] um of material '" +
                   check.material + "' in layer " + std::to_string(check.layer) + " of coating '" +
                   compiled_coatings_[check.coating].reference + "'");
        break;
      }
    }
  }

  /// Substrate side and compiled design of a CoatingRef at surface j of an element (ADR 0019).
  /// `location` is the JSON pointer of the interaction.
  std::optional<SurfaceCoating> surface_coating(const model::CoatingRef& ref,
                                                const ElementInfo& info,
                                                std::size_t j,
                                                const std::string& location) {
    std::optional<std::uint32_t> substrate;
    const std::size_t last = info.surface_count - 1;
    switch (info.kind) {
      case model::ElementKind::Lens:
      case model::ElementKind::Plate:
        if (info.media.empty()) {
          // Not reachable (decision in #338): validate requires a material for a lens or plate
          // (element.material_missing), and an unresolved one keeps a placeholder medium, so
          // media is never empty here. coating.no_substrate stays for the mirror below.
          throw std::logic_error("compile: a lens or plate without media after validate");
        }
        if (!info.segmented || j == 0) {
          // Every face of a plate of one material bounds its inside; the first surface of a
          // segmented element bounds segment 0.
          substrate = info.media[0];
        } else if (j == last) {
          substrate = info.media[last - 1];
        } else {
          report("coating.substrate_ambiguous", location,
                 "coating on an inner surface between two segments: the substrate side is "
                 "ambiguous (ADR 0019)");
        }
        break;
      case model::ElementKind::Mirror:
        if (info.media.empty()) {
          report("coating.no_substrate", location,
                 "coating on a mirror without substrate material: no substrate "
                 "(ADR 0019; use ideal_mirror for a mirror without substrate)");
        } else {
          substrate = info.media[0];
        }
        break;
      case model::ElementKind::ThinElement:
      case model::ElementKind::Stop:
      case model::ElementKind::Detector:
        report("coating.not_allowed", location,
               "coating on a surface of a thin element, stop or detector: only lens, plate and "
               "mirror surfaces have a substrate (ADR 0019)");
        break;
    }
    const std::optional<std::uint32_t> coating = compiled_coating(ref.name, location + "/name");
    if (!substrate || !coating) return std::nullopt;
    return SurfaceCoating{*coating, *substrate};
  }

  /// Index of the compiled coating for `reference`, resolving and evaluating it on first use.
  std::optional<std::uint32_t> compiled_coating(const std::string& reference,
                                                const std::string& location) {
    if (const auto it = coating_index_.find(reference); it != coating_index_.end()) {
      return it->second;
    }
    std::shared_ptr<const coating::CoatingDesign> design;
    try {
      design = coatings_.resolve(reference);
    } catch (const coating::UnknownCoating& e) {
      report("coating.unknown", location, e.what());
      coating_index_.emplace(reference, std::nullopt);  // report once
      return std::nullopt;
    }
    const auto index = static_cast<std::uint32_t>(compiled_coatings_.size());
    const double t = system_.environment.temperature_c;
    const double p = system_.environment.pressure_atm;
    CompiledCoating compiled{
        reference, std::vector<std::vector<coating::Layer<double>>>(wavelengths_um_.size())};
    bool ok = true;
    std::vector<CoatingCheck> checks;  // appended to coating_checks_ only on success
    for (std::size_t k = 0; k < design->layers.size(); ++k) {
      const coating::LayerSpec& spec = design->layers[k];
      const std::string what = "layer " + std::to_string(k) + " of coating '" + reference + "'";
      std::shared_ptr<const material::Material> material;
      try {
        material = materials_.resolve(spec.material);
      } catch (const material::UnknownMaterial& e) {
        report("coating.layer_material_unknown", location, what + ": " + e.what());
        ok = false;
        continue;
      }
      // QWOT: d = count lambda0 / (4 Re n(lambda0)) at the environment temperature and pressure
      // (thickness.hpp, Byrnes Eq. (8) with (2)); the design wavelength must lie in the range of
      // the material. physical_thickness_um() also rejects Re n <= 0 or not finite.
      double index_at_design = 1.0;  // unused for a physical thickness
      if (const auto* qwot = std::get_if<coating::QuarterWaves>(&spec.thickness)) {
        const double l0 = qwot->design_wavelength_um;
        const auto range = material->wavelength_range_um();
        if (range && !range->contains(l0)) {
          report("coating.design_wavelength_out_of_range", location,
                 what + ": design wavelength " + number(l0) +
                     " um is outside the valid range of material '" + spec.material + "'");
          ok = false;
          continue;
        }
        index_at_design = material->index(l0, t, p).real();
      }
      double thickness_um = 0.0;
      try {
        thickness_um = coating::physical_thickness_um(spec.thickness, index_at_design);
      } catch (const std::invalid_argument& e) {
        report("coating.thickness_invalid", location, what + ": " + e.what());
        ok = false;
        continue;
      }
      for (std::size_t w = 0; w < wavelengths_um_.size(); ++w) {
        compiled.layers[w].push_back({material->index(wavelengths_um_[w], t, p), thickness_um});
      }
      checks.push_back({index, k, spec.material, material->wavelength_range_um()});
    }
    if (!ok) {
      coating_index_.emplace(reference, std::nullopt);
      return std::nullopt;
    }
    compiled_coatings_.push_back(std::move(compiled));
    coating_checks_.insert(coating_checks_.end(), checks.begin(), checks.end());
    coating_index_.emplace(reference, index);
    return index;
  }

  /// Shortest text that reads back to the same double, independent of the global locale.
  static std::string number(double value) {
    std::array<char, 32> buffer{};
    const auto [end, ec] = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
    return ec == std::errc{} ? std::string(buffer.data(), end) : std::string("?");
  }

  /// Finite values in every entry of the overlay (ADR 0036, point 1); the root is no target.
  /// @throws std::invalid_argument otherwise (API misuse, see compile())
  void check_perturbation_values() const {
    const auto finite = [](const math::Vec3& v) { return v.allFinite(); };
    const auto check_motion = [&](const RigidMotion& m, const std::string& what) {
      if (!finite(m.translation_mm) || !finite(m.rotation_rad) ||
          (m.pivot_mm && !finite(*m.pivot_mm))) {
        throw std::invalid_argument("compile: the perturbation of " + what +
                                    " has a non-finite value");
      }
    };
    for (const auto& [name, motion] : perturbation_.nodes)
      check_motion(motion, "node '" + name + "'");
    for (const auto& [id, motion] : perturbation_.surfaces) {
      check_motion(motion, "surface '" + id.str() + "'");
    }
    for (const auto& [target, change] : perturbation_.materials) {
      if (!std::isfinite(change.delta_nd) || !std::isfinite(change.delta_vd)) {
        throw std::invalid_argument("compile: the material change of element '" + target.element +
                                    "' has a non-finite value");
      }
    }
    for (const auto& [id, a] : perturbation_.zernike) {
      if (a.size() > static_cast<std::size_t>(math::kMaxZernikeTerms) ||
          !std::all_of(a.begin(), a.end(), [](double v) { return std::isfinite(v); })) {
        throw std::invalid_argument("compile: the Zernike error of surface '" + id.str() +
                                    "' has more than 231 or non-finite coefficients");
      }
    }
    if (perturbation_.nodes.contains(system_.root.name)) {
      throw std::invalid_argument("compile: the root assembly '" + system_.root.name +
                                  "' cannot be perturbed (ADR 0035)");
    }
  }

  /// Every entry of the overlay must have met its target in the tree.
  /// @throws std::invalid_argument for the first entry without target
  void check_perturbation_targets() const {
    for (const auto& [name, motion] : perturbation_.nodes) {
      if (!used_nodes_.contains(name)) {
        throw std::invalid_argument("compile: no node '" + name + "' for the perturbation");
      }
    }
    for (const auto& [id, motion] : perturbation_.surfaces) {
      if (!used_surfaces_.contains(id)) {
        throw std::invalid_argument("compile: no surface '" + id.str() + "' for the perturbation");
      }
    }
    for (const auto& [id, a] : perturbation_.zernike) {
      if (!used_zernike_.contains(id)) {
        throw std::invalid_argument("compile: no surface '" + id.str() + "' for the Zernike error");
      }
    }
    for (const auto& [target, change] : perturbation_.materials) {
      if (!used_material_elements_.contains(target.element)) {
        throw std::invalid_argument("compile: no element '" + target.element +
                                    "' for the material change");
      }
    }
  }

  /// The motion of the node `name`, or nullptr if it has none or the identity.
  const RigidMotion* node_motion(const std::string& name) {
    const auto it = perturbation_.nodes.find(name);
    if (it == perturbation_.nodes.end()) return nullptr;
    used_nodes_.insert(name);
    return it->second.is_identity() ? nullptr : &it->second;
  }

  /// Appends the Zernike error of the overlay for surface `s` (ADR 0051, point 7), if any and not
  /// all zero, as one Noll term after the surface's own terms; a shape without terms becomes a
  /// stack on its base.
  /// The normalization radius is the semi-diameter of the aperture (the circumscribed radius,
  /// #177): radius, half diagonal, major semi-axis, circumradius or farthest polygon vertex.
  /// @throws std::invalid_argument for a surface without aperture (validate reports that for the
  ///         tolerance items; an API caller gets the exception)
  void add_zernike_error(CompiledShape& shape, const model::Surface& s) {
    const auto it = perturbation_.zernike.find(s.id);
    if (it == perturbation_.zernike.end()) return;
    used_zernike_.insert(s.id);
    // All zero: no term, the shape stays as it is (like an identity motion or a zero material
    // change), so Phi_0 and the other items keep the nominal intersection.
    if (std::all_of(it->second.begin(), it->second.end(), [](double v) { return v == 0.0; })) {
      return;
    }
    if (!s.aperture) {
      throw std::invalid_argument("compile: the Zernike error of surface '" + s.id.str() +
                                  "' needs an aperture");
    }
    const double radius = std::visit(
        [](const auto& a) -> double {
          using A = std::decay_t<decltype(a)>;
          if constexpr (std::is_same_v<A, model::CircularAperture>) {
            return a.radius.value;
          } else if constexpr (std::is_same_v<A, model::RectangularAperture>) {
            return std::hypot(a.half_width_x.value, a.half_width_y.value);
          } else if constexpr (std::is_same_v<A, model::EllipticalAperture>) {
            return std::max(a.semi_axis_x.value, a.semi_axis_y.value);
          } else if constexpr (std::is_same_v<A, model::RegularPolygonAperture>) {
            return a.circumradius.value;
          } else {
            double r = 0.0;
            for (const std::array<double, 2>& v : a.vertices)
              r = std::max(r, std::hypot(v[0], v[1]));
            return r;
          }
        },
        *s.aperture);
    geom::TermVariant<double> term = geom::ZernikeTerm<double>::noll(radius, it->second);
    if (auto* stacked = std::get_if<geom::Stacked<double>>(&shape)) {
      std::vector<geom::TermVariant<double>> terms(stacked->terms().begin(),
                                                   stacked->terms().end());
      terms.push_back(std::move(term));
      shape = geom::Stacked<double>(stacked->base(), std::move(terms));
      return;
    }
    shape = std::visit(
        [&](auto&& base) -> CompiledShape {
          using B = std::decay_t<decltype(base)>;
          if constexpr (std::is_same_v<B, geom::Stacked<double>>) {
            throw std::logic_error("compile: a stack is handled above");
          } else {
            return geom::Stacked<double>(
                geom::BaseShapeVariant<double>(std::forward<decltype(base)>(base)),
                std::vector<geom::TermVariant<double>>{std::move(term)});
          }
        },
        std::move(shape));
  }

  /// The motion of the surface `id`, or nullptr if it has none or the identity.
  const RigidMotion* surface_motion(const model::SurfaceId& id) {
    const auto it = perturbation_.surfaces.find(id);
    if (it == perturbation_.surfaces.end()) return nullptr;
    used_surfaces_.insert(id);
    return it->second.is_identity() ? nullptr : &it->second;
  }

  /// T = Tr(t) Tr(P) R Tr(-P) in the coordinates of the node with pose `pose` (ADR 0036, point
  /// 1b): p -> t + P + R (p - P), R = Rx Ry Rz as rotation_deg (ADR 0028, point 3). Without an
  /// explicit pivot P is the pivot of the pose in node coordinates (ADR 0035, point 2): the
  /// pivot itself for translate_first, Q - t for rotate_first, the node point that the pose
  /// p_ref = Q + R_pose (t + p - Q) maps onto Q.
  static math::Isometry3 motion_transform(const RigidMotion& motion, const model::Pose& pose) {
    math::Vec3 pivot(pose.pivot[0], pose.pivot[1], pose.pivot[2]);
    if (motion.pivot_mm) {
      pivot = *motion.pivot_mm;
    } else if (pose.order == model::PoseOrder::RotateFirst) {
      pivot -= math::Vec3(pose.position[0].value, pose.position[1].value, pose.position[2].value);
    }
    const math::Mat3 r = math::rotation_xyz_intrinsic(motion.rotation_rad);
    return {r, motion.translation_mm + pivot - r * pivot};
  }

  /// Frames of a placed node or surface (see place()).
  struct Placed {
    math::Isometry3 nominal;  ///< G: the reference of later placements (ADR 0036, point 1b)
    math::Isometry3 global;   ///< G' = O G T, the frame the tracer sees; G without overlay
    /// Overlay O of the subtree: the one of the parent, times G T G^-1 with a motion; none if
    /// no ancestor and not the node itself moves.
    std::optional<math::Isometry3> overlay;
  };

  /// Global transform of a node: global(reference) * to_isometry(pose) (ADR 0028, point 2). The
  /// reference is `parent` for absolute poses, the last surface compiled so far, i.e. the last
  /// one before the node in tree order (pre-order), for relative_to_preceding, and `sibling`,
  /// the global transform of the preceding sibling, for relative_to_sibling. For absolute poses
  /// this is the expression before schema 0.4, parent * to_isometry(pose), so such systems stay
  /// bitwise. validate() guarantees that the reference exists (pose.no_preceding,
  /// pose.no_sibling, pose.relative_first_surface); compile() runs it first. `parent` and
  /// `sibling` are nominal frames.
  /// Overlay (ADR 0036, point 1b; #254): with the overlay O of the parent and the motion T of the
  /// node, the node is at G' = O G T, and its subtree gets the overlay O G T G^-1. Without both,
  /// G' is G without any arithmetic, so systems without overlay stay bitwise.
  /// Records the node's frames at `location` (NodeFrame, #169): O * reference and G'.
  [[nodiscard]] Placed place(const model::Pose& pose,
                             const math::Isometry3& parent,
                             const math::Isometry3* sibling,
                             const std::string& location,
                             const std::optional<math::Isometry3>& overlay,
                             const RigidMotion* motion) {
    const math::Isometry3 reference = reference_of(pose, parent, sibling);
    const math::Isometry3 global = reference * model::to_isometry(pose);
    Placed placed{global, global, overlay};
    if (motion != nullptr) {
      const math::Isometry3 moved = global * motion_transform(*motion, pose);
      const math::Isometry3 own = moved * global.inverse();  // G T G^-1
      placed.global = overlay ? *overlay * moved : moved;
      placed.overlay = overlay ? *overlay * own : own;
    } else if (overlay) {
      placed.global = *overlay * global;
    }
    node_frames_.push_back({location, overlay ? *overlay * reference : reference, placed.global});
    return placed;
  }

  /// The global frame a pose is given in (ADR 0028, point 2), see place().
  [[nodiscard]] math::Isometry3 reference_of(const model::Pose& pose,
                                             const math::Isometry3& parent,
                                             const math::Isometry3* sibling) const {
    switch (pose.reference) {
      case model::PoseReference::Absolute:
        return parent;
      case model::PoseReference::RelativeToPreceding:
        if (nominal_surfaces_.empty()) {
          throw std::logic_error("compile: relative_to_preceding without a preceding surface");
        }
        return nominal_surfaces_.back();  // nominal frame (ADR 0036, point 1b)
      case model::PoseReference::RelativeToSibling:
        if (sibling == nullptr) {
          throw std::logic_error("compile: relative_to_sibling without a preceding sibling");
        }
        return *sibling;
    }
    throw std::logic_error("compile: unknown pose reference");
  }

  /// Adds the children of an assembly whose nominal global transform is `to_global` and whose
  /// subtree has the overlay `overlay`, each placed with place() (ADR 0028, point 2). `active`
  /// is the effective state of the assembly (ADR 0049, point 1): false if it or an ancestor has
  /// active false. Inactive nodes are placed like active ones (ADR 0049, point 2).
  void add_assembly(const model::Assembly& assembly,
                    const math::Isometry3& to_global,
                    const std::optional<math::Isometry3>& overlay,
                    const std::string& location,
                    bool active) {
    math::Isometry3 previous;  // nominal transform of the preceding child (valid if i > 0)
    for (std::size_t i = 0; i < assembly.children.size(); ++i) {
      const std::string child_location = idx(location + "/children", i);
      const auto& value = assembly.children[i].value;
      const math::Isometry3* sibling = i > 0 ? &previous : nullptr;
      if (const auto* sub = std::get_if<model::Assembly>(&value)) {
        const Placed placed =
            place(sub->pose, to_global, sibling, child_location, overlay, node_motion(sub->name));
        add_assembly(*sub, placed.nominal, placed.overlay, child_location, active && sub->active);
        previous = placed.nominal;
      } else {
        const auto& element = std::get<model::Element>(value);
        const Placed placed = place(element.pose, to_global, sibling, child_location, overlay,
                                    node_motion(element.name));
        add_element(element, placed, child_location, active && element.active);
        previous = placed.nominal;
      }
    }
  }

  /// `frame`: the frames of the element (place()); its surfaces are placed in the nominal frame
  /// and moved with the overlay of the element, axes follow the perturbed frame. `active`: the
  /// effective state of the element (ADR 0049); an inactive element is compiled completely
  /// (materials, coatings, structure checks), only the paths skip it.
  void add_element(const model::Element& element,
                   const Placed& frame,
                   const std::string& location,
                   bool active) {
    const math::Isometry3& to_global = frame.global;
    ElementInfo info;
    info.kind = element.kind;
    info.active = active;
    info.location = location;
    info.first_surface = static_cast<std::uint32_t>(surfaces_.size());
    info.surface_count = static_cast<std::uint32_t>(element.surfaces.size());
    // Unresolved materials are reported by medium(); index 0 is only a placeholder then.
    const bool lens_or_plate =
        element.kind == model::ElementKind::Lens || element.kind == model::ElementKind::Plate;
    if (const auto& crystal = element.crystal) {
      // A crystal holds for all segments (ADR 0026, point 1; validate: Lens or Plate only).
      // An unresolved crystal leaves the element without media; its errors stop compile().
      // validate() guarantees a finite, non-zero optic axis for a crystal.
      const std::array<double, 3> axis = element.optic_axis.value_or(std::array{0.0, 0.0, 1.0});
      if (const auto m = crystal_medium(*crystal, axis, to_global, location)) {
        const std::size_t count = element.surfaces.size() - 1;
        info.media.assign(count, *m);
        info.media_locations.assign(count, location + "/material");
      } else {
        info.unresolved_crystal = true;
      }
    } else if (lens_or_plate && !element.segment_materials.empty()) {
      for (std::size_t i = 0; i < element.segment_materials.size(); ++i) {
        info.media_locations.push_back(idx(location + "/material", i));
        const auto m = medium(element.segment_materials[i], info.media_locations.back());
        info.unresolved_material = info.unresolved_material || !m;
        info.media.push_back(m.value_or(0));
      }
    } else if (element.material) {
      // The shorthand holds for all segments; resolved once, reported once.
      const std::optional<std::uint32_t> resolved =
          medium(*element.material, location + "/material");
      info.unresolved_material = !resolved;
      const std::uint32_t m = resolved.value_or(0);
      const std::size_t count = lens_or_plate ? element.surfaces.size() - 1 : 1;
      info.media.assign(count, m);
      info.media_locations.assign(count, location + "/material");
    }
    // Equal references share one medium index, so equal indices mean one material (#27).
    const bool uniform = std::adjacent_find(info.media.begin(), info.media.end(),
                                            std::not_equal_to<>()) == info.media.end();
    info.segmented = element.kind == model::ElementKind::Lens ||
                     (element.kind == model::ElementKind::Plate && !uniform);
    info.structure_media = info.media;
    apply_material_changes(element, info);
    const auto element_index = static_cast<std::uint32_t>(elements_.size());
    elements_.push_back(info);

    for (std::size_t j = 0; j < element.surfaces.size(); ++j) {
      const model::Surface& s = element.surfaces[j];
      const std::string surface_location = idx(location + "/surfaces", j);
      CompiledSurface c;
      c.id = s.id;
      c.element_kind = element.kind;
      c.element_name = element.name;
      // ADR 0034, point 7: only a mirror without material is an ideal conductor.
      c.ideal_conductor = element.kind == model::ElementKind::Mirror && !element.material;
      c.element = element_index;
      c.location = surface_location;
      c.active = active;
      // Surface j > 0 may refer to surface j - 1, the last surface added and its preceding
      // sibling (ADR 0028, point 2); surface 0 is absolute (validate). Nominal frames, the
      // overlay of the element and the motion of the surface (ADR 0036, point 1b).
      const Placed placed =
          place(s.pose, frame.nominal, j > 0 ? &nominal_surfaces_.back() : nullptr,
                surface_location, frame.overlay, surface_motion(s.id));
      nominal_surfaces_.push_back(placed.nominal);
      c.to_global = placed.global;
      c.to_local = c.to_global.inverse();
      c.shape = compile_shape(s.shape, surface_location + "/shape");
      add_zernike_error(c.shape, s);
      c.aperture = s.aperture;
      c.obscurations = s.obscurations;
      c.phases = s.phases;
      c.phase_functions = compile_phases(s.phases);
      c.interaction = s.interaction;
      c.diffraction_efficiency = s.diffraction_efficiency;
      c.scatter = s.scatter;
      if (s.scatter) {
        const std::string scatter_location = surface_location + "/scatter";
        const model::SurfaceScatter& sc = *s.scatter;
        if (const std::optional<model::ScatterModel>& m = sc.reflect; m.has_value()) {
          c.reflect_table = resolve_table(m.value(), scatter_location + "/reflect/name");
        }
        if (const std::optional<model::ScatterModel>& m = sc.transmit; m.has_value()) {
          c.transmit_table = resolve_table(m.value(), scatter_location + "/transmit/name");
        }
      }
      // A model acts from both sides, and the crystal modes have no scattering model (ADR 0060,
      // point 2, decision on #459).
      if (element.crystal && s.scatter) {
        report("scatter.crystal", surface_location + "/scatter",
               "scattering at a surface of a crystal element is not supported (ADR 0060)");
      }
      // Axes of ideal elements are given in element coordinates (ADR 0021).
      if (const auto* polarizer = std::get_if<model::IdealPolarizer>(&s.interaction)) {
        const auto& a = polarizer->transmission_axis;
        c.ideal_axis = to_global.apply_vector(math::Vec3(a[0], a[1], a[2]));
      } else if (const auto* retarder = std::get_if<model::IdealRetarder>(&s.interaction)) {
        const auto& a = retarder->fast_axis;
        c.ideal_axis = to_global.apply_vector(math::Vec3(a[0], a[1], a[2]));
      } else if (const auto* lens = std::get_if<model::IdealLens>(&s.interaction)) {
        c.ideal_lens = ideal_lens(lens->focal_length, lens->object_distance, std::nullopt,
                                  surface_location + "/interaction");
      } else if (const auto* cyl = std::get_if<model::IdealCylinderLens>(&s.interaction)) {
        c.ideal_lens = ideal_lens(cyl->focal_length, cyl->object_distance, cyl->axis_deg,
                                  surface_location + "/interaction");
      }
      // At a crystal surface only fresnel and ideal_anti_reflection, as projections without
      // reflection loss in M4 (ADR 0026, point 5); independent of the paths.
      if (element.crystal && !std::holds_alternative<model::Fresnel>(s.interaction) &&
          !std::holds_alternative<model::IdealAntiReflection>(s.interaction)) {
        report("crystal.interaction_unsupported", surface_location + "/interaction",
               "only fresnel and ideal_anti_reflection are supported at a crystal surface in M4 "
               "(ADR 0026)");
      } else if (const auto* ref = std::get_if<model::CoatingRef>(&s.interaction)) {
        c.coating = surface_coating(*ref, info, j, surface_location + "/interaction");
      }
      surface_index_.emplace(s.id, static_cast<std::uint32_t>(surfaces_.size()));
      surface_locations_.push_back(surface_location);
      surface_element_.push_back(element_index);
      surfaces_.push_back(std::move(c));
    }

    // Media in front of and behind each surface in the element's surface order (#81): a
    // refraction through the surfaces in order, from the environment, with the rules of cross()
    // (ADR 0017). Independent of the paths.
    MediumState state{std::nullopt, 0, environment_};
    for (std::uint32_t j = 0; j < info.surface_count; ++j) {
      CompiledSurface& c = surfaces_[info.first_surface + j];
      c.medium_front = state.current;
      // In order from outside through the first surface, cross() is never ambiguous.
      if (const std::optional<MediumState> crossed = cross(info.first_surface + j, state)) {
        state = *crossed;
      }
      c.medium_back = state.current;
    }
    compiled_elements_.push_back(CompiledElement{element.name, element.kind, info.first_surface,
                                                 info.surface_count, info.media, info.segmented,
                                                 active});
  }

  /// The resolved data of an ideal (cylinder) lens (ADR 0031, points 1, 3 and 4). validate()
  /// has checked unbound values, and since #353 also bound ones (its run on the resolved system
  /// in compile()); the checks here are a second guard.
  CompiledIdealLens ideal_lens(const model::Param& focal_length,
                               const std::optional<model::Param>& object_distance,
                               std::optional<double> axis_deg,
                               const std::string& location) {
    CompiledIdealLens lens;
    lens.focal_length = focal_length.value;
    if (!std::isfinite(lens.focal_length) || lens.focal_length == 0.0) {
      report("interaction.focal_length_invalid", location + "/focal_length",
             "focal length must be non-zero and finite (after the parameter table)");
    }
    if (object_distance) {
      const double d = object_distance->value;
      if (!std::isfinite(d) || d == 0.0) {
        report("interaction.object_distance_invalid", location + "/object_distance",
               "object distance must be non-zero and finite (after the parameter table)");
      } else {
        lens.t_o = 1.0 / -d;  // t_o = 1/s with s = -object_distance (ADR 0031, point 3)
      }
    }
    if (axis_deg) {
      // b = (-sin psi, cos psi, 0), psi from the local x to the y axis (ADR 0031, point 4).
      const double psi = *axis_deg * std::numbers::pi / 180.0;
      lens.power_axis = math::Vec3(-std::sin(psi), std::cos(psi), 0.0);
    }
    return lens;
  }

  CompiledShape compile_shape(const model::ShapeStack& shape, const std::string& location) {
    geom::BaseShapeVariant<double> base = compile_base(shape.base);
    if (shape.terms.empty()) {
      // Without terms the surface is its base shape, as before (ADR 0051, point 1).
      return std::visit([](auto&& b) -> CompiledShape { return std::forward<decltype(b)>(b); },
                        std::move(base));
    }
    std::vector<geom::TermVariant<double>> terms;
    terms.reserve(shape.terms.size());
    for (std::size_t i = 0; i < shape.terms.size(); ++i) {
      const model::ShapeTerm& term = shape.terms[i];
      terms.push_back(std::visit(
          [&](const auto& t) -> geom::TermVariant<double> {
            using S = std::decay_t<decltype(t)>;
            // validate() guarantees a finite radius > 0 and at most 231 / 37 coefficients.
            if constexpr (std::is_same_v<S, model::ZernikeSag>) {
              const std::vector<double> a = values(t.coefficients);
              return geom::ZernikeTerm<double>::noll(t.normalization_radius.value, a);
            } else if constexpr (std::is_same_v<S, model::ZernikeFringeSag>) {
              const std::vector<double> a = values(t.coefficients);
              return geom::ZernikeTerm<double>::fringe(t.normalization_radius.value, a);
            } else if constexpr (std::is_same_v<S, model::XyPolynomial>) {
              // validate() guarantees a finite radius > 0 and at most 230 coefficients.
              return geom::XyPolynomialTerm<double>(t.normalization_radius.value,
                                                    values(t.coefficients));
            } else if constexpr (std::is_same_v<S, model::GridSag>) {
              // validate() guarantees sizes, spacings and list lengths (ADR 0051, point 5).
              geom::GridSagTerm<double> grid(t.nx, t.ny, t.spacing_x, t.spacing_y, t.decenter_x,
                                             t.decenter_y, t.sag, t.dz_dx, t.dz_dy, t.d2z_dxdy);
              // ADR 0051, point 6: vertex and start plane need sag(0, 0).
              if (!grid.in_domain(0.0, 0.0)) {
                report("shape.grid_vertex_outside", idx(location + "/terms", i),
                       "the grid does not contain the vertex (0, 0)");
              }
              return grid;
            } else {
              static_assert(kUnhandledShape<S>, "compile_shape: unhandled shape term");
            }
          },
          term));
    }
    return geom::Stacked<double>(std::move(base), std::move(terms));
  }

  static geom::BaseShapeVariant<double> compile_base(const model::BaseShape& shape_base) {
    // Every base type has its own branch; a new one must not become a plane (ADR 0041, point 6).
    return std::visit(
        [](const auto& base) -> geom::BaseShapeVariant<double> {
          using B = std::decay_t<decltype(base)>;
          if constexpr (std::is_same_v<B, model::Plane>) {
            return geom::Plane<double>{};
          } else if constexpr (std::is_same_v<B, model::Conic>) {
            // c = 1/R (docs/architecture.md, Konventionen); validate() guarantees R finite, != 0.
            return geom::Conic<double>(1.0 / base.radius.value, base.conic.value);
          } else if constexpr (std::is_same_v<B, model::EvenAsphere>) {
            // Same c = 1/R as the conic; coefficients[0] = A4 in model and rtt-geom.
            std::vector<double> coefficients;
            coefficients.reserve(base.coefficients.size());
            for (const model::Param& a : base.coefficients) coefficients.push_back(a.value);
            return geom::EvenAsphere<double>(1.0 / base.radius.value, base.conic.value,
                                             std::move(coefficients));
          } else if constexpr (std::is_same_v<B, model::Biconic>) {
            // c_x = 1/R_x, c_y = 1/R_y (ADR 0042, point 1); validate() guarantees both finite
            // and non-zero.
            return geom::Biconic<double>(1.0 / base.radius_x.value, 1.0 / base.radius_y.value,
                                         base.conic_x.value, base.conic_y.value);
          } else if constexpr (std::is_same_v<B, model::Toroid>) {
            // Profile c = 1/R as the even asphere, c_R = 1/radius_of_rotation (ADR 0042,
            // point 1).
            return geom::Toroid<double>(1.0 / base.radius.value, base.conic.value,
                                        values(base.coefficients),
                                        1.0 / base.radius_of_rotation.value);
          } else if constexpr (std::is_same_v<B, model::Cylinder>) {
            return geom::Cylinder<double>(1.0 / base.radius.value, base.conic.value,
                                          values(base.coefficients));
          } else if constexpr (std::is_same_v<B, model::OddAsphere>) {
            // The curvature itself, not 1/R (ADR 0043, point 1, F10); validate() guarantees it
            // finite, 0 is a plane base.
            return geom::OddAsphere<double>(base.curvature.value, base.conic.value,
                                            values(base.coefficients));
          } else if constexpr (std::is_same_v<B, model::Axicon>) {
            // angle_deg in rad; validate() guarantees |alpha| < 90 deg, also bound (#353).
            return geom::Axicon<double>(math::deg_to_rad(base.angle_deg.value));
          } else if constexpr (std::is_same_v<B, model::QCon>) {
            // c as is (F10), rho and the a_m in mm; validate() guarantees c finite, rho > 0.
            return geom::QCon<double>(base.curvature.value, base.conic.value,
                                      base.normalization_radius.value, values(base.coefficients));
          } else if constexpr (std::is_same_v<B, model::QBfs>) {
            return geom::QBfs<double>(base.curvature.value, base.conic.value,
                                      base.normalization_radius.value, values(base.coefficients));
          } else {
            static_assert(kUnhandledShape<B>, "compile_shape: unhandled base shape");
          }
        },
        shape_base);
  }

  /// `location` is the JSON pointer of the path in the system file. Inactive elements are
  /// skipped (ADR 0049, point 2): an automatic path leaves them out, with paths.inactive_mirror
  /// for a mirror and paths.image_changed if the last element is inactive; an explicit path
  /// drops its events at their surfaces (validate reports paths.inactive_surface). A path that
  /// loses all its events this way gives paths.all_inactive.
  CompiledPath build_path(const model::Path& path, const std::string& location) {
    CompiledPath compiled{path.name, {}};
    bool skipped = false;  // an event or element left out because it is inactive
    // Index of each compiled event in the model path, for the locations of errors at events: an
    // explicit path may skip events at inactive surfaces (ADR 0049).
    std::vector<std::size_t> origin;
    if (path.automatic) {
      for (const ElementInfo& e : elements_) {
        if (!e.active) {
          skipped = true;
          if (e.kind == model::ElementKind::Mirror &&
              inactive_mirror_reported_.emplace(e.location).second) {
            report("paths.inactive_mirror", e.location,
                   "the mirror is inactive: the automatic path leaves it out, the fold is gone and "
                   "the rays go straight on (ADR 0049)");
          }
          continue;
        }
        // A mirror on a substrate with several surfaces (Mangin mirror) refracts at its front
        // surface; reflecting at every surface would be wrong (#6).
        if (e.kind == model::ElementKind::Mirror && !e.media.empty() && e.surface_count > 1) {
          if (mangin_reported_.emplace(e.location).second) {
            report("paths.mangin_mirror_automatic", e.location + "/surfaces",
                   "mirror with substrate material on the automatic path: use an explicit path "
                   "(Refract, Reflect, Refract)");
          }
          continue;
        }
        // A plate of one material with more than 2 surfaces is a prism or cube: which faces
        // the ray uses depends on the design, so the tree order is no path (#27).
        if (e.kind == model::ElementKind::Plate && !e.media.empty() && !e.segmented &&
            e.surface_count > 2) {
          if (uniform_plate_reported_.emplace(e.location).second) {
            report("paths.uniform_plate_automatic", e.location + "/surfaces",
                   "plate with more than 2 surfaces and uniform material needs an explicit path "
                   "(prism or cube: the faces used depend on the design)");
          }
          continue;
        }
        const model::EventKind kind = automatic_event(e.kind);
        for (std::uint32_t s = 0; s < e.surface_count; ++s) {
          origin.push_back(compiled.events.size());
          compiled.events.push_back({e.first_surface + s, kind, 0, 0, 0});
        }
      }
    } else {
      for (std::size_t k = 0; k < path.events.size(); ++k) {
        const model::Event& event = path.events[k];
        // validate() guarantees that every referenced surface exists.
        const std::uint32_t surface = surface_index_.at(event.surface);
        // Only transmit acts at an ideal lens (ADR 0031, point 7): a static path rule, checked
        // also at inactive surfaces, so that switching on brings no new error (ADR 0049).
        if (surfaces_[surface].ideal_lens &&
            (event.kind == model::EventKind::Refract || event.kind == model::EventKind::Reflect)) {
          report("paths.ideal_lens_event", idx(location + "/events", k),
                 "surface " + event.surface.str() +
                     " is an ideal lens: only transmit is allowed there (ADR 0031)");
        }
        if (!surfaces_[surface].active) {
          skipped = true;  // paths.inactive_surface comes from validate
          continue;
        }
        origin.push_back(k);
        compiled.events.push_back({surface, event.kind, event.order, 0, 0});
      }
    }
    if (compiled.events.empty() && skipped) {
      report("paths.all_inactive", location,
             "path '" + path.name +
                 "' has no event left: all its elements are inactive (ADR 0049); every "
                 "computation on it throws");
    } else if (path.automatic && !elements_.empty() && !elements_.back().active) {
      report("paths.image_changed", location,
             "the last element is inactive: the image surface of the automatic path '" + path.name +
                 "' is another surface than with it (ADR 0049)");
    }
    assign_media(compiled.events, origin, location + "/events");
    check_crystal_events(compiled.events, origin, location + "/events", path.automatic);
    return compiled;
  }

  /// Path rules at crystals (ADR 0026, point 4) and the mode of each event inside a crystal.
  /// B is the medium before, A after, "beyond" the other side of the surface. Allowed: entry
  /// (B isotropic, A crystal) with Ordinary or Extraordinary; exit (B crystal, A isotropic) with
  /// Refract; Transmit from outside; Transmit inside with order 0 (the mode is kept); Reflect
  /// from outside at an ideal_anti_reflection surface. Errors at the event (`location`/origin[k],
  /// the index of compiled event k in the model path):
  /// Refract into a crystal: paths.crystal_mode_required; a mode whose A is not a crystal:
  /// paths.mode_without_crystal; crystal to crystal, Reflect inside a crystal, Reflect from
  /// outside at any other interaction, Transmit inside with order != 0: crystal.unsupported.
  /// An automatic path through a crystal element has no mode: crystal.unsupported at `location`.
  void check_crystal_events(std::vector<CompiledEvent>& events,
                            const std::vector<std::size_t>& origin,
                            const std::string& location,
                            bool automatic) {
    if (!environment_resolved_) return;  // its error stops compile(); see environment_resolved_
    // After an unresolved material, medium indices are placeholders that may not exist in
    // media_ (see check_wavelength_ranges); such a medium counts as isotropic.
    const auto crystal = [&](std::uint32_t medium) {
      return medium < media_.size() && media_[medium].is_crystal();
    };
    if (automatic) {
      for (const CompiledEvent& e : events) {
        if (crystal(e.medium_before) || crystal(e.medium_after)) {
          report("crystal.unsupported", location,
                 "the automatic path passes the crystal element '" +
                     surfaces_[e.surface].element_name +
                     "' and has no mode: use an explicit path with Ordinary or Extraordinary "
                     "(ADR 0026)");
          return;
        }
      }
      return;
    }
    CrystalMode mode = CrystalMode::None;
    for (std::size_t k = 0; k < events.size(); ++k) {
      CompiledEvent& e = events[k];
      if (elements_[surface_element_[e.surface]].unresolved_crystal) continue;
      const bool before = crystal(e.medium_before);
      const bool after = crystal(e.medium_after);
      const bool is_mode =
          e.kind == model::EventKind::Ordinary || e.kind == model::EventKind::Extraordinary;
      const std::string at = idx(location, origin[k]);
      const std::string surface = "surface " + surfaces_[e.surface].id.str();
      e.crystal_mode = before ? mode : CrystalMode::None;
      if (is_mode && !after) {
        report("paths.mode_without_crystal", at,
               surface +
                   ": Ordinary and Extraordinary enter a crystal; here the ray does not "
                   "(ADR 0026)");
      } else if (before && after && (is_mode || e.kind == model::EventKind::Refract)) {
        report("crystal.unsupported", at,
               surface +
                   ": the ray is in a crystal before and after this event (crystal to "
                   "crystal, or an element without material inside a crystal); not "
                   "supported in M4 (ADR 0026)");
      } else if (is_mode) {
        mode = e.kind == model::EventKind::Ordinary ? CrystalMode::Ordinary
                                                    : CrystalMode::Extraordinary;
      } else if (e.kind == model::EventKind::Refract && after) {
        report("paths.crystal_mode_required", at,
               surface +
                   ": a crystal is entered with Ordinary or Extraordinary, not Refract "
                   "(ADR 0026)");
      } else if (e.kind == model::EventKind::Reflect && before) {
        report("crystal.unsupported", at,
               surface + ": reflection inside a crystal is not supported in M4 (ADR 0026)");
      } else if (e.kind == model::EventKind::Reflect && crystal(e.medium_beyond) &&
                 !std::holds_alternative<model::IdealAntiReflection>(
                     surfaces_[e.surface].interaction)) {
        report("crystal.unsupported", at,
               surface +
                   ": reflection at a crystal from outside needs ideal_anti_reflection "
                   "in M4 (ADR 0026)");
      } else if (e.kind == model::EventKind::Transmit && before && e.order != 0) {
        report("crystal.unsupported", at,
               surface +
                   ": a diffraction order inside a crystal is not supported in M4 "
                   "(ADR 0026)");
      } else if (e.kind == model::EventKind::Transmit && before &&
                 surfaces_[e.surface].ideal_lens) {
        report("crystal.unsupported", at,
               surface + ": an ideal lens inside a crystal is not supported (ADR 0031)");
      }
      if (!after) mode = CrystalMode::None;
    }
  }

  /// Lens and Plate refract, Mirror reflects, Stop, Detector and ThinElement transmit (#5).
  static model::EventKind automatic_event(model::ElementKind kind) {
    switch (kind) {
      case model::ElementKind::Lens:
      case model::ElementKind::Plate:
        return model::EventKind::Refract;
      case model::ElementKind::Mirror:
        return model::EventKind::Reflect;
      case model::ElementKind::ThinElement:
      case model::ElementKind::Stop:
      case model::ElementKind::Detector:
        return model::EventKind::Transmit;
    }
    return model::EventKind::Transmit;
  }

  /// Where a ray is along a path: element it is in (none = environment), segment of that
  /// element, and the current medium.
  struct MediumState {
    std::optional<std::uint32_t> inside;
    std::uint32_t segment = 0;
    std::uint32_t current = 0;
  };

  /// State after crossing `surface` (Refract, Ordinary, Extraordinary) from `s` by the rules
  /// above; none if the side is ambiguous (inner surface between different materials reached
  /// from outside). An element without material does not change the state.
  [[nodiscard]] std::optional<MediumState> cross(std::uint32_t surface,
                                                 const MediumState& s,
                                                 bool* skipped_segment = nullptr) const {
    const std::uint32_t element = surface_element_[surface];
    const ElementInfo& info = elements_[element];
    if (info.media.empty()) return s;
    const std::uint32_t i = surface - info.first_surface;  // surface in the element
    const std::uint32_t last = info.surface_count - 1;
    std::uint32_t segment = s.segment;
    bool leave = false;
    if (!info.segmented) {
      leave = s.inside == element;
      segment = 0;
    } else if (s.inside == element && i == segment + 1) {  // forward through surface i
      leave = i == last;
      segment = i;
    } else if (s.inside == element && i == segment) {  // backward through surface i
      leave = i == 0;
      if (!leave) segment = i - 1;
    } else if (s.inside == element) {
      leave = true;  // the surface does not bound the segment
      // The segments between the current one and surface i are skipped (#335). That is only
      // harmless if surface i is the outer surface in the direction of travel (the last one
      // forwards, the first backwards), so that leaving into the environment is right, and every
      // skipped segment is the same nominal glass as the current one.
      if (skipped_segment != nullptr) {
        const bool forward = i > segment;
        const bool outer = forward ? i == last : i == 0;
        const std::uint32_t lo = forward ? segment + 1 : i;
        const std::uint32_t hi = forward ? i : segment;  // segments [lo, hi) are skipped
        bool same_glass = true;
        for (std::uint32_t k = lo; k < hi; ++k) {
          same_glass = same_glass && info.structure_media[k] == info.structure_media[segment];
        }
        if (!outer || !same_glass) *skipped_segment = true;
      }
    } else if (i == 0 || i == last) {
      segment = i == 0 ? 0 : last - 1;
    } else if (info.structure_media[i - 1] == info.structure_media[i]) {
      segment = i;  // both sides are the same material (nominal, see ElementInfo)
    } else {
      return std::nullopt;
    }
    if (leave) return MediumState{std::nullopt, segment, environment_};
    return MediumState{element, segment, info.media[segment]};
  }

  /// Media before and after each event (rules decided for #5 and #27, docs/architecture.md,
  /// "Medien entlang eines Pfads"). The ray starts in the environment. Reflect and Transmit keep
  /// the medium, with any order (ADR 0025), and so does every event at an element without
  /// material.
  /// Refract, Ordinary and Extraordinary
  /// - at surface i of a Lens, or of a Plate with different segment materials, with N surfaces
  ///   (segment j between surfaces j and j + 1):
  ///   from segment i - 1 into segment i (the environment if i = N - 1), from segment i into
  ///   segment i - 1 (the environment if i = 0), from any other segment of the same element into
  ///   the environment; from outside the element through the first surface into segment 0,
  ///   through the last surface into segment N - 2, and through an inner surface into its two
  ///   neighbouring segments if they have the same material, otherwise it is an error (the
  ///   side is ambiguous);
  /// - at a Plate of one material (shorthand, or a list of equal entries; prisms, cubes) and
  ///   at a Mirror with substrate (#6): toggle between the inside and the environment at every
  ///   surface. For a Plate with 2 surfaces this equals the segment rule.
  /// Outside an element means in the environment or in another element: elements do not nest,
  /// so entering B while in A leaves A, and leaving B goes to the environment.
  /// medium_beyond is the medium a crossing would reach, also for events that do not cross
  /// (#61); from_inside tells whether the ray is inside the surface's element before the event.
  /// `location` is the JSON pointer of the events; errors add the index of the event in the model
  /// path, `origin[k]` for compiled event k (they differ after skipped events, ADR 0049).
  /// Reports paths.segment_skipped for an event at a surface that does not bound the current
  /// segment (except same glass up to the outer surface) and paths.transmit_medium_change for
  /// transmit at a surface whose other side is another nominal medium (#335).
  void assign_media(std::vector<CompiledEvent>& events,
                    const std::vector<std::size_t>& origin,
                    const std::string& location) {
    // A path starts in the medium of the object space (the environment unless the object has a
    // medium of its own, ADR 0037).
    MediumState state{std::nullopt, 0, object_medium_};
    for (std::size_t k = 0; k < events.size(); ++k) {
      CompiledEvent& event = events[k];
      event.medium_before = state.current;
      event.from_inside = state.inside == surface_element_[event.surface];
      const bool crosses = event.kind == model::EventKind::Refract ||
                           event.kind == model::EventKind::Ordinary ||
                           event.kind == model::EventKind::Extraordinary;
      bool skipped_segment = false;
      const std::optional<MediumState> crossed = cross(event.surface, state, &skipped_segment);
      // The medium on the other side of the surface, also for events that do not cross it
      // (Fresnel and coatings on Reflect need it, #61); an ambiguous side counts as none.
      event.medium_beyond = crossed ? crossed->current : state.current;
      if (skipped_segment) {
        // Inside a segmented element the ray reaches a surface that does not bound its segment
        // and would skip a segment (decision in #335), whatever the event: refract, reflect and
        // transmit all reach that surface through the segments in between.
        report("paths.segment_skipped", idx(location, origin[k]),
               "surface " + surfaces_[event.surface].id.str() + " of element '" +
                   surfaces_[event.surface].element_name +
                   "' does not bound the segment the ray is in: the path skips a segment (pass a "
                   "cemented group surface by surface, ADR 0017)");
      }
      // Nominal media (architecture.md, path rules): a perturbed segment keeps the reference of
      // its nominal material, so compare the references (an unresolved one is reported anyway).
      const auto reference = [&](std::uint32_t m) -> const std::string* {
        return m < media_.size() ? &media_[m].reference : nullptr;
      };
      const std::string* beyond = reference(event.medium_beyond);
      const std::string* current = reference(state.current);
      if (event.kind == model::EventKind::Transmit && beyond != nullptr && current != nullptr &&
          *beyond != *current) {
        report("paths.transmit_medium_change", idx(location, origin[k]),
               "transmit at surface " + surfaces_[event.surface].id.str() +
                   ", whose other side is another medium: the ray keeps its medium (use refract "
                   "to enter it)");
      }
      if (crosses) {
        if (crossed) {
          state = *crossed;
        } else {
          const std::uint32_t element = surface_element_[event.surface];
          const ElementInfo& info = elements_[element];
          const std::uint32_t i = event.surface - info.first_surface;
          report("paths.inner_surface_ambiguous", idx(location, origin[k]),
                 "inner surface " + surfaces_[event.surface].id.str() + " of element '" +
                     surfaces_[event.surface].element_name +
                     "' reached from outside the element is ambiguous: the segments on its two "
                     "sides have different materials ('" +
                     media_[info.media[i - 1]].reference + "', '" +
                     media_[info.media[i]].reference +
                     "'); enter a cemented group through its first or last surface (ADR 0017)");
          state = MediumState{std::nullopt, state.segment, environment_};
        }
      }
      event.medium_after = state.current;
    }
  }

  /// The compiled table of a `table` model (ADR 0060, point 6), null for other models or on an
  /// error (reported at `location`).
  std::shared_ptr<const CompiledBsdf> resolve_table(const model::ScatterModel& model,
                                                    const std::string& location) {
    const auto* ref = std::get_if<model::TableScatter>(&model);
    if (ref == nullptr) return nullptr;
    if (const auto it = tables_.find(ref->name); it != tables_.end()) return it->second;
    const std::shared_ptr<const coating::BsdfTable> table = bsdfs_.find(ref->name);
    if (!table) {
      report("scatter.table_unknown", location,
             "no BSDF table '" + ref->name + "' (load its catalog)");
      return nullptr;
    }
    std::shared_ptr<const CompiledBsdf> compiled = compile_table(*table, ref->name, location);
    tables_.emplace(ref->name, compiled);
    return compiled;
  }

  /// A table interpolated to the system wavelengths, with cell areas and TIS (ADR 0060,
  /// point 6; Nachtrag PR 5). Reports wavelengths outside the table, TIS above 1 and an
  /// incomplete range of angles of incidence.
  std::shared_ptr<const CompiledBsdf> compile_table(const coating::BsdfTable& t,
                                                    const std::string& reference,
                                                    const std::string& location) {
    constexpr double kDeg = std::numbers::pi / 180.0;
    auto cb = std::make_shared<CompiledBsdf>();
    cb->reference = reference;
    for (const double d : t.theta_i_deg) cb->theta_i.push_back(d * kDeg);
    for (const double d : t.phi_i_deg) cb->phi_i.push_back(d * kDeg);
    cb->cells = t.cells;
    cb->radius = t.theta_s_max_deg == 90.0 ? 1.0 : std::sin(t.theta_s_max_deg * kDeg);
    // Cell areas inside the circle: whole, none, or the inside sub-cells at the rim.
    const std::uint32_t n = t.cells;
    const double h = 2.0 / n;
    const double r2 = cb->radius * cb->radius;
    cb->area.assign(std::size_t{n} * n, 0.0);
    for (std::uint32_t r = 0; r < n; ++r) {
      for (std::uint32_t c = 0; c < n; ++c) {
        const double a0 = -1.0 + c * h;
        const double b0 = -1.0 + r * h;
        const double far_a = std::max(std::abs(a0), std::abs(a0 + h));
        const double far_b = std::max(std::abs(b0), std::abs(b0 + h));
        const double near_a =
            a0 <= 0.0 && a0 + h >= 0.0 ? 0.0 : std::min(std::abs(a0), std::abs(a0 + h));
        const double near_b =
            b0 <= 0.0 && b0 + h >= 0.0 ? 0.0 : std::min(std::abs(b0), std::abs(b0 + h));
        double area = 0.0;
        if (far_a * far_a + far_b * far_b <= r2) {
          area = h * h;
        } else if (near_a * near_a + near_b * near_b < r2) {
          std::uint32_t inside = 0;
          for (std::uint32_t sr = 0; sr < kBsdfRimSubcells; ++sr) {
            for (std::uint32_t sc = 0; sc < kBsdfRimSubcells; ++sc) {
              if (bsdf_subcell_inside(n, r, c, sr, sc, cb->radius)) ++inside;
            }
          }
          area = h * h * inside / (kBsdfRimSubcells * kBsdfRimSubcells);
        }
        cb->area[std::size_t{r} * n + c] = area;
      }
    }
    const std::size_t incidences = t.phi_count() * t.theta_i_deg.size();
    const std::size_t nw = t.wavelengths_um.size();
    const std::size_t cells = std::size_t{n} * n;
    bool range_ok = true;
    for (std::size_t w = 0; w < wavelengths_um_.size(); ++w) {
      const double wl = wavelengths_um_[w];
      // linear in wavelength between the bracketing table wavelengths (ADR 0060, point 6)
      std::size_t lo = 0;
      double f = 0.0;
      const double first = t.wavelengths_um.front();
      const double last = t.wavelengths_um.back();
      if (wl < first * (1.0 - 1e-12) || wl > last * (1.0 + 1e-12)) {
        report("scatter.table_wavelength", location,
               "the system wavelength " + std::to_string(wl) + " um lies outside the table '" +
                   reference + "' (" + std::to_string(first) + " ... " + std::to_string(last) +
                   " um)");
        range_ok = false;
        continue;
      }
      if (nw > 1) {
        lo = static_cast<std::size_t>(
            std::upper_bound(t.wavelengths_um.begin(), t.wavelengths_um.end(), wl) -
            t.wavelengths_um.begin());
        lo = std::min(lo == 0 ? 0 : lo - 1, nw - 2);
        f = std::clamp(
            (wl - t.wavelengths_um[lo]) / (t.wavelengths_um[lo + 1] - t.wavelengths_um[lo]), 0.0,
            1.0);
      }
      std::vector<double> values(incidences * cells);
      std::vector<double> tis(incidences, 0.0);
      for (std::size_t k = 0; k < incidences; ++k) {
        const std::size_t base0 = (k * nw + lo) * cells;
        const std::size_t base1 = nw > 1 ? (k * nw + lo + 1) * cells : base0;
        for (std::size_t q = 0; q < cells; ++q) {
          const double v = (1.0 - f) * t.bsdf[base0 + q] + f * t.bsdf[base1 + q];
          values[k * cells + q] = v;
          tis[k] += v * cb->area[q];
        }
        double specular = 0.0;
        if (!t.specular.empty()) {
          specular =
              (1.0 - f) * t.specular[k * nw + lo] + f * t.specular[k * nw + (nw > 1 ? lo + 1 : lo)];
        }
        if (tis[k] > 1.0 + 1e-9 || specular + tis[k] > 1.0 + 1e-9) {
          report("scatter.table_tis", location,
                 "the table '" + reference + "' gives TIS " + std::to_string(tis[k]) +
                     " and a measured specular fraction " + std::to_string(specular) +
                     " at incidence " + std::to_string(k) + ": their sum must not exceed 1");
          range_ok = false;
          break;
        }
      }
      cb->values.push_back(std::move(values));
      cb->tis.push_back(std::move(tis));
      if (!range_ok) break;
    }
    // decision 10 on #459: the nearest angle holds outside the table, warn if it is incomplete
    if (t.theta_i_deg.front() > 0.0 || t.theta_i_deg.back() < 85.0) {
      report("scatter.table_range", location,
             "the table '" + reference + "' covers " + std::to_string(t.theta_i_deg.front()) +
                 " ... " + std::to_string(t.theta_i_deg.back()) +
                 " deg of incidence; outside, the nearest angle holds");
    }
    return cb;
  }

  const model::System& system_;
  const material::MaterialLibrary& materials_;
  const coating::CoatingLibrary& coatings_;
  const coating::BsdfLibrary& bsdfs_;
  const Perturbation& perturbation_;
  /// Resolved BSDF tables by reference (ADR 0060, point 6), shared between surfaces.
  std::map<std::string, std::shared_ptr<const CompiledBsdf>, std::less<>> tables_;
  /// Nominal global transform of every surface added so far (ADR 0036, point 1b): placements
  /// refer to these, never to the perturbed CompiledSurface::to_global.
  std::vector<math::Isometry3> nominal_surfaces_;
  /// Targets of the overlay met in the tree (check_perturbation_targets()).
  std::set<std::string, std::less<>> used_nodes_;
  std::set<model::SurfaceId> used_surfaces_;
  std::set<std::string, std::less<>> used_material_elements_;
  std::set<model::SurfaceId> used_zernike_;
  std::vector<std::string> surface_locations_;  // JSON pointer per surface
  /// Compiled coating per reference; none once it failed (reported once).
  std::map<std::string, std::optional<std::uint32_t>, std::less<>> coating_index_;
  /// Valid wavelength range of each layer material, checked for coatings on a path.
  struct CoatingCheck {
    std::uint32_t coating;
    std::size_t layer;
    std::string material;
    std::optional<material::WavelengthRange> range;
  };
  std::vector<CoatingCheck> coating_checks_;
  std::uint32_t environment_ = 0;
  /// Medium of the object space: where every path starts (environment_ without object.medium).
  std::uint32_t object_medium_ = 0;
  /// False if /environment/medium is unresolved: environment_ is then a placeholder that may
  /// alias another medium, and the crystal path rules are skipped (no follow-up errors).
  bool environment_resolved_ = true;
  std::vector<ElementInfo> elements_;
  std::vector<std::uint32_t> surface_element_;  // owning element per surface
  std::map<model::SurfaceId, std::uint32_t> surface_index_;
  std::map<std::string, std::uint32_t, std::less<>> medium_index_;
  /// Valid wavelength range and first referencing JSON pointer, per entry of media_. For a
  /// crystal the range is the intersection of both parts (empty if they are disjoint).
  struct MediumCheck {
    std::optional<material::WavelengthRange> range;
    std::string location;
    bool crystal = false;
  };
  std::vector<MediumCheck> media_checks_;
  std::set<std::string> mangin_reported_;           // mirrors already reported as Mangin mirrors
  std::set<std::string> uniform_plate_reported_;    // plates already reported, see build_path
  std::set<std::string> inactive_mirror_reported_;  // inactive mirrors reported, see build_path
};

}  // namespace

CompileError::CompileError(std::vector<model::Diagnostic> diagnostics)
    : std::runtime_error(join_errors(diagnostics)), diagnostics_(std::move(diagnostics)) {}

NoStopError::NoStopError(std::string path_name, std::string location)
    : std::invalid_argument("the path '" + path_name + "' (" + location +
                            ") has no stop: aiming at the stop, the pupils, Seidel sums and OPD "
                            "need a Stop element on the path"),
      path_name_(std::move(path_name)),
      location_(std::move(location)) {}

std::optional<std::size_t> stop_event(const CompiledSystem& system, PathId path) {
  const CompiledPath& p = system.path(path);
  const std::optional<std::uint32_t> stop = system.stop_surface();
  if (!stop) return std::nullopt;
  return first_event_at(p.events, *stop);
}

void require_stop(const CompiledSystem& system, PathId path) {
  if (!stop_event(system, path)) {
    throw NoStopError(system.path(path).name, "/paths/" + std::to_string(path.index));
  }
}

CompiledSystem compile(const model::System& system,
                       const material::MaterialLibrary& materials,
                       std::size_t configuration) {
  const coating::CoatingLibrary none;
  return compile(system, materials, none, configuration);
}

std::size_t configuration_index(const model::System& system, std::string_view name) {
  if (const std::optional<std::size_t> k = model::find_configuration(system, name)) return *k;
  constexpr diagnostics::DiagnosticCode kCode = "config.unknown";
  throw CompileError(
      {{kCode.severity(), system.configurations.empty() ? "" : "/configurations",
        "no configuration '" + std::string(name) + "' in the system", std::string(kCode.str())}});
}

CompiledSystem compile(const model::System& system,
                       const material::MaterialLibrary& materials,
                       const coating::CoatingLibrary& coatings,
                       std::string_view configuration) {
  return compile(system, materials, coatings, configuration_index(system, configuration));
}

CompiledSystem compile(const model::System& system,
                       const material::MaterialLibrary& materials,
                       std::string_view configuration) {
  const coating::CoatingLibrary none;
  return compile(system, materials, none, configuration_index(system, configuration));
}

CompiledSystem compile(const model::System& system,
                       const material::MaterialLibrary& materials,
                       const coating::CoatingLibrary& coatings,
                       std::size_t configuration) {
  return compile(system, materials, coatings, configuration, Perturbation{});
}

CompiledSystem with_object_at_infinity(const CompiledSystem& system) {
  CompiledSystem v = system;
  v.object_.at_infinity = true;
  v.object_.reference.reset();
  v.object_.slope = {};  // a tilt needs a finite object (ADR 0055)
  v.object_reference_z_.reset();
  v.fields_ = {model::FieldType::AngleDeg, {{0.0, 0.0, 1.0}}};
  // Type and value only: a stop on a surface stays the stop (ADR 0039, #400); the reading belongs
  // to object_na (ADR 0040).
  v.aperture_.type = model::SystemApertureType::StopSize;
  v.aperture_.value = model::Param(0.0);
  v.aperture_.reading = model::ApertureReading::Paraxial;
  return v;
}

CompiledSystem compile(const model::System& input,
                       const material::MaterialLibrary& materials,
                       const coating::CoatingLibrary& coatings,
                       std::size_t configuration,
                       const Perturbation& perturbation) {
  const coating::BsdfLibrary none;
  return compile(input, materials, coatings, none, configuration, perturbation);
}

CompiledSystem compile(const model::System& input,
                       const material::MaterialLibrary& materials,
                       const coating::CoatingLibrary& coatings,
                       const coating::BsdfLibrary& bsdfs,
                       std::size_t configuration,
                       const Perturbation& perturbation) {
  std::vector<model::Diagnostic> diagnostics = model::validate(input);
  if (model::has_errors(diagnostics)) {
    std::erase_if(diagnostics,
                  [](const model::Diagnostic& d) { return d.severity != model::Severity::Error; });
    throw CompileError(std::move(diagnostics));
  }
  const std::size_t configurations = model::configuration_count(input);
  if (configuration >= configurations) {
    constexpr diagnostics::DiagnosticCode kCode = "config.unknown";
    throw CompileError({{kCode.severity(), input.configurations.empty() ? "" : "/configurations",
                         "configuration " + std::to_string(configuration) + " does not exist (" +
                             std::to_string(configurations) + " in the system)",
                         std::string(kCode.str())}});
  }
  // The column of the parameter table (ADR 0029, point 5): bound Params get their values before
  // the poses are composed. Without bound Params the input is compiled as it is (no copy).
  bool bound = false;
  model::for_each_param(input, [&bound](std::string_view /*pointer*/, const model::Param& p) {
    bound = bound || p.is_bound();
  });
  std::optional<model::System> resolved;
  if (bound) {
    resolved = model::resolve_parameters(input, configuration);
    // validate() skips the ranges of bound Params (#353). The resolved system has none, and the
    // input had no error, so every error here comes from a value of the table: the same code and
    // JSON pointer as for an unbound value.
    std::vector<model::Diagnostic> range = model::validate(*resolved);
    std::erase_if(range,
                  [](const model::Diagnostic& d) { return d.severity != model::Severity::Error; });
    if (!range.empty()) {
      const std::string where = input.configurations.empty()
                                    ? std::string(" (value from the parameter table)")
                                    : " (value from the parameter table, configuration '" +
                                          input.configurations[configuration].name + "')";
      for (model::Diagnostic& d : range) d.message += where;
      throw CompileError(std::move(range));
    }
  }
  const model::System& system = resolved ? *resolved : input;
  // ADR 0038, point 5: the nominal vertex z of the reference, one per configuration.
  const std::vector<double>& reference_z = perturbation.object_reference_z;
  if (!reference_z.empty()) {
    if (!input.object.reference || input.object.at_infinity) {
      throw std::invalid_argument(
          "compile: object_reference_z for a system without object.reference");
    }
    if (reference_z.size() != configurations ||
        !std::all_of(reference_z.begin(), reference_z.end(),
                     [](double z) { return std::isfinite(z); })) {
      throw std::invalid_argument(
          "compile: object_reference_z needs one finite value per configuration");
    }
  }

  Compiler compiler(system, materials, coatings, bsdfs, perturbation);
  compiler.run();
  if (!compiler.errors_.empty()) throw CompileError(std::move(compiler.errors_));

  CompiledSystem cs;
  cs.wavelengths_um_ = std::move(compiler.wavelengths_um_);
  for (std::size_t i = 0; i < system.wavelengths.size(); ++i) {
    if (system.wavelengths[i].reference) cs.reference_wl_ = static_cast<std::uint16_t>(i);
    cs.wavelength_weights_.push_back(system.wavelengths[i].weight);
  }
  cs.temperature_c_ = system.environment.temperature_c;
  cs.aperture_ = system.aperture;
  cs.fields_ = system.fields;
  cs.object_ = system.object;
  // The position of the object (ADR 0038, points 3 to 5): from the origin, or in front of the
  // vertex of the reference surface in its nominal frame.
  cs.object_z_ = -system.object.distance.value;
  if (system.object.reference && !system.object.at_infinity) {
    // validate guarantees the surface (object.reference_surface_unknown).
    double z_ref = 0.0;
    if (reference_z.empty()) {
      const std::optional<double>& vertex_z = compiler.reference_vertex_z_;
      if (!vertex_z) {
        throw std::logic_error("compile: no vertex for object.reference after validate");
      }
      z_ref = *vertex_z;
    } else {
      z_ref = reference_z[configuration];
    }
    cs.object_reference_z_ = z_ref;
    cs.object_z_ = z_ref - system.object.distance.value;
  }
  cs.configuration_ = configuration;
  if (!input.configurations.empty())
    cs.configuration_name_ = input.configurations[configuration].name;
  cs.surfaces_ = std::move(compiler.surfaces_);
  cs.stop_surface_ = stop_surface_of(cs.surfaces_, system.aperture);
  cs.node_frames_ = std::move(compiler.node_frames_);
  cs.meshes_ = std::move(compiler.meshes_);
  cs.elements_ = std::move(compiler.compiled_elements_);
  cs.media_ = std::move(compiler.media_);
  cs.coatings_ = std::move(compiler.compiled_coatings_);
  cs.paths_ = std::move(compiler.paths_);
  cs.diagnostics_ = std::move(diagnostics);  // only warnings are left
  cs.diagnostics_.insert(cs.diagnostics_.end(), compiler.warnings_.begin(),
                         compiler.warnings_.end());
  return cs;
}

std::optional<std::uint32_t> CompiledSystem::find_surface(const model::SurfaceId& id) const {
  for (std::size_t i = 0; i < surfaces_.size(); ++i) {
    if (surfaces_[i].id == id) return static_cast<std::uint32_t>(i);
  }
  return std::nullopt;
}

std::optional<PathId> CompiledSystem::find_path(std::string_view name) const {
  for (std::size_t i = 0; i < paths_.size(); ++i) {
    if (paths_[i].name == name) return PathId{static_cast<std::uint32_t>(i)};
  }
  return std::nullopt;
}

}  // namespace rtt::compile
