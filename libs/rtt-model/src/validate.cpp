#include "rtt/model/validate.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "expression.hpp"
#include "mesh_check.hpp"
#include "rtt/math/quadrature.hpp"
#include "rtt/model/parameters.hpp"
#include "rtt/model/tolerance_classes.hpp"
#include "tolerance_targets.hpp"

namespace rtt::model {

namespace {

/// TIS of an ABg model at normal incidence, 2 pi A integral_0^1 r / (B + r^g) dr (Freniere 2012,
/// "Total Scatter" at beta_0 = 0; ADR 0060, point 2): the largest TIS over the angles of
/// incidence, since f falls off radially about beta_0 (decision 5 on #459). Four-point
/// Gauss-Legendre (NIST DLMF, Eq. (3.5.21)) on 512 cells w0 sinh(x asinh(1 / w0)), concentrated
/// about r = 0 with w0 = B^(1/g) (1 for g = 0), the same kind of grid as the core of
/// rtt::nonseq::RadialScatter.
/// @pre A >= 0, B > 0, g >= 0, all finite
double abg_tis_normal(double a, double b, double g) {
  constexpr int kCells = 512;
  static const math::GaussLegendre gl = math::gauss_legendre(4);
  const double w0 = std::max(g > 0.0 ? std::pow(b, 1.0 / g) : 1.0, 1e-9);
  const double span = std::asinh(1.0 / w0);
  double sum = 0.0;
  double lo = 0.0;
  for (int k = 1; k <= kCells; ++k) {
    const double hi = k == kCells ? 1.0 : w0 * std::sinh(span * k / kCells);
    const double h = hi - lo;
    double cell = 0.0;
    for (std::size_t q = 0; q < gl.x.size(); ++q) {
      const double r = lo + 0.5 * h * (gl.x[q] + 1.0);
      cell += gl.w[q] * r / (b + std::pow(r, g));
    }
    sum += 0.5 * h * cell;
    lo = hi;
  }
  return 2.0 * std::numbers::pi * a * sum;
}

/// Dependent false for the static_assert over the shape alternatives (ADR 0041, point 6: every
/// base and term type has its own branch).
template <class>
inline constexpr bool kUnhandledShape = false;
template <class>
inline constexpr bool kUnhandledAperture = false;

/// Name of the base type as in the file format ("plane", "conic", "even_asphere", "biconic",
/// "toroid", "cylinder", "odd_asphere", "axicon", "qcon", "qbfs").
std::string base_type_name(const BaseShape& base) {
  return std::visit(
      [](const auto& b) -> std::string {
        using B = std::decay_t<decltype(b)>;
        if constexpr (std::is_same_v<B, Plane>) {
          return "plane";
        } else if constexpr (std::is_same_v<B, Conic>) {
          return "conic";
        } else if constexpr (std::is_same_v<B, EvenAsphere>) {
          return "even_asphere";
        } else if constexpr (std::is_same_v<B, Biconic>) {
          return "biconic";
        } else if constexpr (std::is_same_v<B, Toroid>) {
          return "toroid";
        } else if constexpr (std::is_same_v<B, Cylinder>) {
          return "cylinder";
        } else if constexpr (std::is_same_v<B, OddAsphere>) {
          return "odd_asphere";
        } else if constexpr (std::is_same_v<B, Axicon>) {
          return "axicon";
        } else if constexpr (std::is_same_v<B, QCon>) {
          return "qcon";
        } else if constexpr (std::is_same_v<B, QBfs>) {
          return "qbfs";
        } else {
          static_assert(kUnhandledShape<B>, "base_type_name: unhandled base shape");
        }
      },
      base);
}

std::string idx(std::string_view base, std::size_t i) {
  return std::string(base) + "/" + std::to_string(i);
}

bool finite_positive(double v) {
  return std::isfinite(v) && v > 0.0;
}

/// [A-Za-z_][A-Za-z0-9_]* in ASCII (ADR 0029, point 1).
bool valid_row_name(const std::string& name) {
  const auto letter = [](char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
  };
  const auto digit = [](char c) { return c >= '0' && c <= '9'; };
  if (name.empty() || !letter(name[0])) return false;
  return std::all_of(name.begin() + 1, name.end(), [&](char c) { return letter(c) || digit(c); });
}

/// Empty or only ASCII white space.
bool blank(const std::string& text) {
  return std::all_of(text.begin(), text.end(), [](char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
  });
}

bool nonzero_axis(const std::array<double, 3>& a) {
  return std::isfinite(a[0]) && std::isfinite(a[1]) && std::isfinite(a[2]) &&
         (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) > 1e-24;
}

class Validator {
 public:
  explicit Validator(const System& system) : system_(system) {}

  std::vector<Diagnostic> run() {
    check_configurations();
    check_parameters();
    // The evaluating codes of the table (#164): expressions and non-finite results.
    static_cast<void>(evaluate_parameters(system_, &out_));
    check_wavelengths();
    check_aperture();
    check_fields();
    check_object_and_environment();
    // ADR 0049, point 1: only parts are switched off, not the system.
    if (!system_.root.active) {
      report("node.root_inactive", "/root/active",
             "the root assembly cannot be inactive; switch off its children instead");
    }
    check_assembly(system_.root, "/root", false);
    check_stops();
    check_object_reference();  // after the tree: needs the surface ids
    check_paths();
    check_optimization();
    check_tolerances();
    if (system_.nonsequential) check_nonsequential(*system_.nonsequential);  // after the tree
    check_scatter_targets();  // after the tree: the target elements are known
    return std::move(out_);
  }

 private:
  /// Adds a diagnostic with the severity of `code` in the registry.
  void report(diagnostics::DiagnosticCode code, std::string location, std::string message) {
    out_.push_back(
        {code.severity(), std::move(location), std::move(message), std::string(code.str())});
  }

  void check_wavelengths() {
    if (system_.wavelengths.empty()) {
      report("wavelengths.empty", "/wavelengths", "at least one wavelength is required");
      return;
    }
    std::size_t references = 0;
    for (std::size_t i = 0; i < system_.wavelengths.size(); ++i) {
      const Wavelength& w = system_.wavelengths[i];
      const std::string loc = idx("/wavelengths", i);
      if (!finite_positive(w.um))
        report("wavelengths.value_invalid", loc + "/um", "wavelength must be finite and > 0 um");
      if (!std::isfinite(w.weight) || w.weight < 0.0)
        report("wavelengths.weight_invalid", loc + "/weight", "weight must be >= 0");
      if (w.reference) ++references;
    }
    if (references != 1) {
      report("wavelengths.reference_count", "/wavelengths",
             "exactly one wavelength must be the reference, found " + std::to_string(references));
    }
  }

  void check_aperture() {
    // ADR 0040, point 1: reading real only for object_na (another type only through the
    // C++ API: the reader rejects it in files and edits).
    if (system_.aperture.reading != ApertureReading::Paraxial &&
        system_.aperture.type != SystemApertureType::ObjectSpaceNA) {
      report("aperture.reading_not_na", "/aperture/reading",
             "a reading of the aperture needs the type object_na");
    }
    const Param& v = system_.aperture.value;
    const bool checked = system_.aperture.type != SystemApertureType::StopSize;
    check_param(v, "/aperture/value", checked);
    if (v.is_bound()) return;  // its value comes from the table (ADR 0029, point 3)
    if (checked && !finite_positive(v.value)) {
      report("aperture.value_invalid", "/aperture/value", "aperture value must be finite and > 0");
    }
    // The object space is the environment unless the object has a medium of its own (ADR 0037).
    const std::string& object_medium =
        system_.object.medium ? *system_.object.medium : system_.environment.medium;
    if (system_.aperture.type == SystemApertureType::ObjectSpaceNA && v.value >= 1.0 &&
        object_medium == "AIR") {
      report("aperture.na_not_physical", "/aperture/value",
             "object-space NA >= 1 in air is not physical");
    }
  }

  void check_fields() {
    if (system_.fields.points.empty()) {
      report("fields.empty", "/fields/points", "at least one field point is required");
    }
    for (std::size_t i = 0; i < system_.fields.points.size(); ++i) {
      const Field& f = system_.fields.points[i];
      const std::string loc = idx("/fields/points", i);
      if (!std::isfinite(f.x) || !std::isfinite(f.y))
        report("fields.coordinate_invalid", loc, "field coordinates must be finite");
      if (!std::isfinite(f.weight) || f.weight < 0.0)
        report("fields.weight_invalid", loc + "/weight", "weight must be >= 0");
    }
  }

  /// object.reference (ADR 0038, point 7): a surface of the system, only for a finite object. Any
  /// surface is allowed, also one on no path: it only fixes a point on the z axis.
  void check_object_reference() {
    const std::optional<SurfaceId>& r = system_.object.reference;
    if (!r) return;
    if (system_.object.at_infinity) {
      report("object.reference_at_infinity", "/object/reference",
             "a reference of the object distance needs a finite object");
    }
    if (!surface_ids_.contains(r->str())) {
      report("object.reference_surface_unknown", "/object/reference",
             "no surface '" + r->str() + "' for the reference of the object distance");
    }
  }

  void check_object_and_environment() {
    const Param& d = system_.object.distance;
    check_param(d, "/object/distance", !system_.object.at_infinity);
    if (!system_.object.at_infinity && !d.is_bound() && !finite_positive(d.value)) {
      report("object.distance_invalid", "/object/distance",
             "finite object distance must be > 0 mm");
    }
    if (system_.object.at_infinity && system_.object.medium) {
      report("object.medium_infinite", "/object/medium",
             "a medium of the object space needs a finite object");
    }
    // ADR 0055: the slopes of a tilted object plane, finite object only; with them the
    // conversion of a paraxial image height (which assumes a plane object normal to the axis)
    // is not defined.
    const std::array<Param, 2>& slope = system_.object.slope;
    for (std::size_t i = 0; i < 2; ++i) {
      check_param(slope[i], "/object/slope/" + std::to_string(i), false);  // finite value
    }
    const bool tilted = slope[0] != Param{} || slope[1] != Param{};
    if (system_.object.at_infinity && tilted) {
      report("object.slope_infinite", "/object/slope",
             "a tilted object plane needs a finite object");
    }
    if (!system_.object.at_infinity && tilted &&
        system_.fields.type == FieldType::ParaxialImageHeight) {
      report("fields.image_height_tilted_object", "/fields/type",
             "paraxial image heights need an object plane normal to the axis (ADR 0055)");
    }
    const Environment& e = system_.environment;
    if (!std::isfinite(e.temperature_c) || e.temperature_c <= -273.15) {
      report("environment.temperature_invalid", "/environment/temperature_c",
             "temperature must be above absolute zero");
    }
    if (!std::isfinite(e.pressure_atm) || e.pressure_atm < 0.0) {
      report("environment.pressure_invalid", "/environment/pressure_atm",
             "pressure must be >= 0 atm");
    }
    if (e.medium.empty())
      report("environment.medium_empty", "/environment/medium", "medium must not be empty");
  }

  /// `has_sibling`: the node is not the first child of its assembly (ADR 0028, point 5).
  void check_assembly(const Assembly& a, const std::string& loc, bool has_sibling) {
    if (a.name.empty()) report("node.name_empty", loc + "/name", "assembly name must not be empty");
    check_name(a.name, loc);
    node_locations_.insert(loc);
    check_node_pose(a.pose, loc, has_sibling);
    // The effective state of the subtree (ADR 0049, point 1), restored after it.
    const bool outer = active_;
    active_ = active_ && a.active;
    for (std::size_t i = 0; i < a.children.size(); ++i) {
      const std::string child_loc = idx(loc + "/children", i);
      const auto& v = a.children[i].value;
      if (const auto* sub = std::get_if<Assembly>(&v)) {
        check_assembly(*sub, child_loc, i > 0);
      } else {
        check_element(std::get<Element>(v), child_loc, i > 0);
      }
    }
    active_ = outer;
  }

  /// Reference of an assembly or element pose (ADR 0028, point 5): the preceding surface in tree
  /// order (pre-order, so surfaces_seen_ counts the surfaces before the node) or the preceding
  /// sibling must exist.
  void check_node_pose(const Pose& pose, const std::string& loc, bool has_sibling) {
    const std::string rloc = loc + "/pose/reference";
    if (pose.reference == PoseReference::RelativeToPreceding && surfaces_seen_ == 0) {
      report("pose.no_preceding", rloc, "no surface precedes this node in tree order");
    }
    if (pose.reference == PoseReference::RelativeToSibling && !has_sibling) {
      report("pose.no_sibling", rloc, "the first node of an assembly has no preceding sibling");
    }
    check_pose_values(pose, loc + "/pose");
  }

  /// Params and pivot of a pose.
  void check_pose_values(const Pose& pose, const std::string& loc) {
    for (std::size_t k = 0; k < 3; ++k) {
      check_param(pose.position[k], idx(loc + "/position", k), false);
      check_param(pose.rotation_deg[k], idx(loc + "/rotation_deg", k), false);
      if (!std::isfinite(pose.pivot[k])) {
        report("value.not_finite", idx(loc + "/pivot", k), "pivot must be finite");
      }
    }
  }

  // ------------------------------------------------- parameter table (ADR 0029) -----

  void check_configurations() {
    std::unordered_set<std::string> names;
    for (std::size_t k = 0; k < system_.configurations.size(); ++k) {
      const std::string& name = system_.configurations[k].name;
      const std::string loc = idx("/configurations", k) + "/name";
      if (blank(name)) {
        report("configurations.name_invalid", loc, "configuration name must not be blank");
      } else if (!names.insert(name).second) {
        report("configurations.name_duplicate", loc, "duplicate configuration name '" + name + "'");
      }
    }
  }

  void check_parameters() {
    const std::size_t columns = std::max<std::size_t>(1, system_.configurations.size());
    for (std::size_t i = 0; i < system_.parameters.size(); ++i) {
      const ParameterRow& row = system_.parameters[i];
      const std::string loc = idx("/parameters", i);
      if (!valid_row_name(row.name)) {
        report("parameters.name_invalid", loc + "/name",
               "row name '" + row.name + "' is not of the form [A-Za-z_][A-Za-z0-9_]*");
      } else if (!row_names_.insert(row.name).second) {
        report("parameters.name_duplicate", loc + "/name", "duplicate row name '" + row.name + "'");
      }
      if (const auto* value = std::get_if<double>(&row.form)) {
        check_value(*value, loc + "/value");
        check_bounds(row.min, row.max, loc, {{*value, loc + "/value"}});
      } else if (const auto* values = std::get_if<std::vector<double>>(&row.form)) {
        if (values->size() != columns) {
          report("parameters.values_count", loc + "/values",
                 "expected " + std::to_string(columns) + " values (one per configuration), found " +
                     std::to_string(values->size()));
        }
        std::vector<std::pair<double, std::string>> located;
        for (std::size_t k = 0; k < values->size(); ++k) {
          check_value((*values)[k], idx(loc + "/values", k));
          located.emplace_back((*values)[k], idx(loc + "/values", k));
        }
        check_bounds(row.min, row.max, loc, located);
      } else {
        // A derived row follows its inputs (ADR 0029, point 4).
        if (row.variable) {
          report("parameters.variable_expression", loc + "/variable",
                 "a row with an expression cannot be variable");
        }
        if (row.min || row.max) {
          report("bounds.invalid", loc + (row.min ? "/min" : "/max"),
                 "bounds are only allowed at rows with value or values");
        }
      }
    }
  }

  void check_value(double v, const std::string& loc) {
    if (!std::isfinite(v)) report("value.not_finite", loc, "value must be finite");
  }

  /// min < max if both are set; values outside are a warning (a start value may lie outside).
  void check_bounds(const std::optional<double>& min,
                    const std::optional<double>& max,
                    const std::string& loc,
                    const std::vector<std::pair<double, std::string>>& values) {
    bool finite = true;
    if (min && !std::isfinite(*min)) {
      report("value.not_finite", loc + "/min", "bound must be finite");
      finite = false;
    }
    if (max && !std::isfinite(*max)) {
      report("value.not_finite", loc + "/max", "bound must be finite");
      finite = false;
    }
    if (!finite) return;
    if (min && max && !(*min < *max)) {
      report("bounds.invalid", loc + "/min", "min must be below max");
      return;
    }
    for (const auto& [v, at] : values) {
      if (std::isfinite(v) && ((min && v < *min) || (max && v > *max))) {
        report("bounds.value_outside", at, "value lies outside its bounds");
      }
    }
  }

  /// Every Param (ADR 0029, point 3): a bound one names an existing row and has neither
  /// variable nor bounds; an unbound one has a finite value (`checked`: the field has its own
  /// check of the value, which keeps its code) and valid bounds.
  void check_param(const Param& p, const std::string& loc, bool checked) {
    if (const std::optional<std::string>& name = p.param) {
      if (!row_names_.contains(*name)) {
        report("param.unknown_parameter", loc + "/param", "no parameter row '" + *name + "'");
      }
      if (p.variable || p.min || p.max) {
        report("param.bound_conflict", loc, "a bound Param has neither variable nor bounds");
      }
      return;
    }
    if (!checked) check_value(p.value, loc + "/value");
    check_bounds(p.min, p.max, loc, {{p.value, loc + "/value"}});
  }

  void check_name(const std::string& name, const std::string& loc) {
    if (name.empty()) return;
    auto [it, inserted] = node_names_.emplace(name, loc);
    if (!inserted)
      report("node.name_duplicate", loc + "/name",
             "duplicate node name '" + name + "' (first at " + it->second + ")");
  }

  void check_element(const Element& e, const std::string& loc, bool has_sibling) {
    if (e.name.empty()) report("node.name_empty", loc + "/name", "element name must not be empty");
    check_name(e.name, loc);
    node_locations_.insert(loc);
    if (!e.name.empty()) {
      element_kinds_.emplace(e.name, e.kind);
      // for volume_scatter of a body (ADR 0062, point 1): a crystal, and no ray gets in
      const bool sealed = !e.surfaces.empty() &&
                          std::all_of(e.surfaces.begin(), e.surfaces.end(), [](const Surface& f) {
                            return std::holds_alternative<Absorber>(f.interaction) ||
                                   std::holds_alternative<IdealMirror>(f.interaction);
                          });
      element_traits_.emplace(e.name, ElementTraits{e.crystal.has_value(), sealed});
    }
    check_node_pose(e.pose, loc, has_sibling);
    const std::size_t n = e.surfaces.size();
    switch (e.kind) {
      case ElementKind::Lens:
        if (n < 2)
          report("element.surface_count", loc + "/surfaces", "a lens needs at least 2 surfaces");
        check_segment_materials(e, loc, "a lens");
        break;
      case ElementKind::Plate:
        if (n < 2)
          report("element.surface_count", loc + "/surfaces", "a plate needs at least 2 surfaces");
        check_segment_materials(e, loc, "a plate");
        for (std::size_t i = 0; i < n; ++i) {
          // A plate stays plane-parallel: no other base and no terms (ADR 0051, point 6).
          if (!std::holds_alternative<Plane>(e.surfaces[i].shape.base) ||
              !e.surfaces[i].shape.terms.empty()) {
            report("element.plate_surface_not_plane", idx(loc + "/surfaces", i) + "/shape",
                   "plate surfaces must be planes without terms");
          }
        }
        break;
      case ElementKind::Mirror:
        if (n < 1)
          report("element.surface_count", loc + "/surfaces", "a mirror needs at least 1 surface");
        if (!e.segment_materials.empty()) {
          report("element.material_list_not_allowed", loc + "/material",
                 "a mirror takes a single substrate material, not a list");
        }
        break;
      case ElementKind::ThinElement:
      case ElementKind::Stop:
      case ElementKind::Detector:
        if (n != 1)
          report("element.surface_count", loc + "/surfaces",
                 "this element kind needs exactly 1 surface");
        if (e.material || !e.segment_materials.empty()) {
          report("element.material_not_allowed", loc + "/material",
                 "this element kind has no material");
        }
        break;
    }
    const bool active = active_ && e.active;
    if (e.kind == ElementKind::Stop) {
      stops_.push_back({loc, active});
      if (n == 1 && !e.surfaces[0].aperture) {
        report("stop.aperture_missing", loc + "/surfaces/0/aperture", "a stop needs an aperture");
      }
    }
    if (e.material && e.material->empty())
      report("element.material_empty", loc + "/material", "material must not be empty");
    check_crystal(e, loc);
    for (std::size_t i = 0; i < n; ++i) {
      const std::string sloc = idx(loc + "/surfaces", i);
      // The first surface defines the element's frame (ADR 0028, point 5); its reference would
      // lie outside the element. One diagnostic for both kinds.
      if (i == 0 && e.surfaces[0].pose.reference != PoseReference::Absolute) {
        report("pose.relative_first_surface", sloc + "/pose/reference",
               "the first surface of an element must be placed absolutely");
      }
      check_pose_values(e.surfaces[i].pose, sloc + "/pose");
      check_surface(e.surfaces[i], sloc);
      if (e.kind == ElementKind::Detector && e.surfaces[i].scatter) {
        // a detector face skips the candidates of the event (ADR 0060, point 1)
        report("scatter.side_without_branch", sloc + "/scatter",
               "a detector surface has no branches to scatter");
      }
      if (const auto& scatter = e.surfaces[i].scatter;
          e.kind == ElementKind::Mirror && scatter && scatter->transmit) {
        // the back of a mirror absorbs: no refracted branch (ADR 0060, points 1 and 9)
        report("scatter.side_without_branch", sloc + "/scatter/transmit",
               "a mirror surface has no transmitted branch");
      }
      check_ideal_lens_place(e, i, sloc);
      // For aperture.stop (ADR 0039, point 8): the first surface of each id.
      surface_info_.try_emplace(
          e.surfaces[i].id.str(),
          SurfaceInfo{e.kind, e.surfaces[i].aperture.has_value(), sloc, active});
    }
  }

  /// Crystal material and optic axis (ADR 0026, points 1 and 2).
  void check_crystal(const Element& e, const std::string& loc) {
    const std::string mloc = loc + "/material";
    const std::string aloc = loc + "/optic_axis";
    if (e.crystal) {
      if (e.kind != ElementKind::Lens && e.kind != ElementKind::Plate)
        report("crystal.kind_not_allowed", mloc, "only a lens or a plate can be a crystal");
      if (e.material || !e.segment_materials.empty()) {
        report("crystal.material_conflict", mloc,
               "crystal and isotropic material are both set; use one of them");
      }
      if (e.crystal->ordinary.empty())
        report("element.material_empty", mloc + "/ordinary", "material must not be empty");
      if (e.crystal->extraordinary.empty())
        report("element.material_empty", mloc + "/extraordinary", "material must not be empty");
      if (!e.optic_axis)
        report("crystal.optic_axis_missing", aloc, "a crystal needs an optic axis");
    } else if (e.optic_axis) {
      report("crystal.optic_axis_not_allowed", aloc, "optic axis at an element without crystal");
    }
    if (e.optic_axis && !nonzero_axis(*e.optic_axis))
      report("crystal.optic_axis_invalid", aloc, "optic axis must be finite and non-zero");
  }

  /// Lens and Plate: N surfaces have N - 1 segments, given either as one shorthand material
  /// for all segments or as a list with one entry per segment (ADR 0017).
  void check_segment_materials(const Element& e, const std::string& loc, std::string_view what) {
    if (e.crystal) return;  // check_crystal()
    const std::string mloc = loc + "/material";
    const std::size_t n = e.surfaces.size();
    const auto& list = e.segment_materials;
    if (e.material && !list.empty()) {
      report("element.material_both", mloc,
             "use either one material for all segments or a list, not both");
      return;
    }
    if (!e.material && list.empty()) {
      report("element.material_missing", mloc, std::string(what) + " needs a material");
      return;
    }
    if (list.empty()) return;
    const std::size_t segments = n < 2 ? 0 : n - 1;
    if (list.size() != segments) {
      report("element.segment_count", mloc,
             std::string(what) + " with " + std::to_string(n) + " surfaces needs " +
                 std::to_string(segments) + " segment materials, found " +
                 std::to_string(list.size()));
    }
    for (std::size_t i = 0; i < list.size(); ++i) {
      if (list[i].empty())
        report("element.material_empty", idx(mloc, i), "material must not be empty");
    }
  }

  void check_surface(const Surface& s, const std::string& loc) {
    ++surfaces_seen_;
    node_locations_.insert(loc);
    if (s.id.empty()) {
      report("surface.id_empty", loc + "/id", "surface id must not be empty");
    } else {
      auto [it, inserted] = surface_ids_.emplace(s.id.str(), loc);
      if (!inserted) {
        report("surface.id_duplicate", loc + "/id",
               "duplicate surface id '" + s.id.str() + "' (first at " + it->second + ")");
      }
    }
    check_shape(s.shape, loc + "/shape");
    check_normalization_extent(s, loc);
    check_grid_extent(s, loc);
    if (s.aperture) check_aperture(*s.aperture, loc + "/aperture");
    for (std::size_t i = 0; i < s.obscurations.size(); ++i) {
      check_obscuration(s, s.obscurations[i], idx(loc + "/obscurations", i));
    }
    for (std::size_t i = 0; i < s.phases.size(); ++i) {
      check_phase(s.phases[i], idx(loc + "/phases", i));
    }
    if (!s.phases.empty()) phase_surfaces_.insert(s.id.str());
    if (const auto& efficiency = s.diffraction_efficiency) {
      check_efficiency(s, *efficiency, loc + "/diffraction_efficiency");
    }
    check_interaction(s.interaction, loc + "/interaction");
    if (s.scatter) check_scatter(s.interaction, *s.scatter, loc + "/scatter");
  }

  // ========================================================== scattering =====
  //
  // The field "scatter" of a surface (ADR 0060, points 1 and 9). The crystal check needs the
  // media and is done by compile.

  void check_scatter_model(const ScatterModel& m, const std::string& loc) {
    const auto bad = [&](const std::string& key, const std::string& what) {
      report("scatter.parameter_invalid", loc + "/" + key, what);
    };
    const auto unit = [](double x) { return std::isfinite(x) && x >= 0.0 && x <= 1.0; };
    if (const auto* l = std::get_if<LambertScatter>(&m)) {
      if (!unit(l->rho)) bad("rho", "rho must be in [0, 1]");
    } else if (const auto* g = std::get_if<GaussScatter>(&m)) {
      if (!unit(g->tis)) bad("tis", "tis must be in [0, 1]");
      if (!(std::isfinite(g->sigma) && g->sigma > 0.0))
        bad("sigma", "sigma must be finite and > 0");
    } else if (const auto* a = std::get_if<AbgScatter>(&m)) {
      if (!(std::isfinite(a->a) && a->a >= 0.0)) bad("a", "A must be finite and >= 0");
      if (!(std::isfinite(a->b) && a->b > 0.0)) bad("b", "B must be finite and > 0");
      if (!(std::isfinite(a->g) && a->g >= 0.0)) bad("g", "g must be finite and >= 0");
      // decision 5 on #459: the specular branch w (1 - TIS) must not become negative
      if (std::isfinite(a->a) && a->a >= 0.0 && std::isfinite(a->b) && a->b > 0.0 &&
          std::isfinite(a->g) && a->g >= 0.0 && abg_tis_normal(a->a, a->b, a->g) > 1.0) {
        bad("a", "A, B and g give a total integrated scatter above 1 at normal incidence");
      }
    } else {
      const auto& t = std::get<TableScatter>(m);
      const auto colon = t.name.find(':');
      if (colon == std::string::npos || colon == 0 || colon + 1 == t.name.size()) {
        bad("name", "a table is referenced as CATALOG:NAME");
      }
    }
  }

  void check_scatter(const Interaction& interaction,
                     const SurfaceScatter& sc,
                     const std::string& loc) {
    if (sc.reflect) check_scatter_model(*sc.reflect, loc + "/reflect");
    if (sc.transmit) {
      check_scatter_model(*sc.transmit, loc + "/transmit");
      // no refracted branch behind an absorber or an ideal mirror (ADR 0060, point 9)
      if (std::holds_alternative<Absorber>(interaction) ||
          std::holds_alternative<IdealMirror>(interaction)) {
        report("scatter.side_without_branch", loc + "/transmit",
               "the interaction of this surface has no transmitted branch");
      }
    }
    // only a transmitted branch: absorber, ideal polarizer, retarder and lenses (decision 2 on
    // #459, 2026-12-03)
    if (sc.reflect && (std::holds_alternative<Absorber>(interaction) ||
                       std::holds_alternative<IdealPolarizer>(interaction) ||
                       std::holds_alternative<IdealRetarder>(interaction) ||
                       std::holds_alternative<IdealLens>(interaction) ||
                       std::holds_alternative<IdealCylinderLens>(interaction))) {
      report("scatter.side_without_branch", loc + "/reflect",
             "the interaction of this surface has no reflected branch");
    }
    if (sc.q && !(std::isfinite(*sc.q) && *sc.q > 0.0 && *sc.q < 1.0)) {
      report("scatter.target_invalid", loc + "/q", "q must be in (0, 1)");
    }
    if (sc.q && !sc.target) {
      report("scatter.target_invalid", loc + "/q", "q needs a target");
    }
    if (sc.target) {
      const ScatterTarget& target = *sc.target;
      if (const auto* e = std::get_if<ScatterTargetElement>(&target)) {
        scatter_targets_.emplace_back(e->element, loc + "/target/element");
      } else {
        const auto& sp = std::get<ScatterTargetSphere>(target);
        if (!(std::isfinite(sp.centre[0]) && std::isfinite(sp.centre[1]) &&
              std::isfinite(sp.centre[2]))) {
          report("scatter.target_invalid", loc + "/target/sphere/centre",
                 "the centre must be finite");
        }
        if (!(std::isfinite(sp.radius) && sp.radius > 0.0)) {
          report("scatter.target_invalid", loc + "/target/sphere/radius",
                 "the radius must be finite and > 0");
        }
      }
    }
    if (!sc.reflect && !sc.transmit && (sc.target || sc.q)) {
      report("scatter.target_invalid", loc, "a target without a scattering model");
    }
  }

  void check_scatter_targets() {
    for (const auto& [name, loc] : scatter_targets_) {
      if (!element_kinds_.contains(name)) {
        report("scatter.target_invalid", loc, "unknown element '" + name + "'");
      }
    }
  }

  /// Efficiency per diffraction order (ADR 0025, point 5); `list` is the surface's list.
  void check_efficiency(const Surface& s,
                        const std::vector<DiffractionEfficiency>& list,
                        const std::string& loc) {
    if (s.phases.empty()) {
      report("surface.efficiency_invalid", loc,
             "diffraction efficiency at a surface without phase layer");
    }
    if (list.empty()) {
      report("surface.efficiency_invalid", loc,
             "empty list of diffraction efficiencies (it would block every order)");
    }
    std::unordered_set<int> orders;
    for (std::size_t i = 0; i < list.size(); ++i) {
      const DiffractionEfficiency& d = list[i];
      if (!std::isfinite(d.efficiency) || d.efficiency < 0.0 || d.efficiency > 1.0) {
        report("surface.efficiency_invalid", idx(loc, i) + "/efficiency",
               "efficiency must be in [0, 1]");
      }
      if (!orders.insert(d.order).second) {
        report("surface.efficiency_invalid", idx(loc, i) + "/order",
               "order " + std::to_string(d.order) + " is listed twice");
      }
    }
  }

  void check_radius(const Param& r, const std::string& loc) {
    check_param(r, loc, true);
    if (r.is_bound()) return;  // its value comes from the table
    if (!std::isfinite(r.value) || r.value == 0.0) {
      report("shape.radius_invalid", loc,
             "radius must be finite and non-zero (use a plane for flat surfaces)");
    }
  }

  /// The base of odd asphere, Q-con and Q-bfs (ADR 0043, point 4): c finite, 0 allowed (a plane
  /// base); a conic constant at c = 0 has no effect; the coefficients as Params.
  void check_curvature_base(const Param& curvature,
                            const Param& conic,
                            const std::vector<Param>& coefficients,
                            const std::string& base) {
    check_param(curvature, base + "/curvature", true);
    const bool c_known = !curvature.is_bound();
    if (c_known && !std::isfinite(curvature.value)) {
      report("shape.curvature_invalid", base + "/curvature", "curvature must be finite");
    }
    check_param(conic, base + "/conic", false);
    if (c_known && curvature.value == 0.0 && !conic.is_bound() && conic.value != 0.0) {
      report("shape.conic_without_curvature", base + "/conic",
             "conic constant without effect: the curvature is 0 (a plane base)");
    }
    for (std::size_t k = 0; k < coefficients.size(); ++k) {
      check_param(coefficients[k], idx(base + "/coefficients", k), false);
    }
    if (coefficients.empty())
      report("shape.asphere_without_coefficients", base + "/coefficients",
             "asphere without coefficients");
  }

  /// The normalization radius of Q-con and Q-bfs (ADR 0043, point 4): finite and > 0; at Q-bfs
  /// also (1 + k) c^2 rho^2 < 1 (phi > 0 up to the normalization radius).
  template <class B>
  void check_normalization_radius(const B& b, const std::string& base) {
    const Param& rho = b.normalization_radius;
    check_param(rho, base + "/normalization_radius", true);
    if (rho.is_bound()) return;
    if (!finite_positive(rho.value)) {
      report("shape.normalization_radius_invalid", base + "/normalization_radius",
             "normalization radius must be finite and > 0 mm");
      return;
    }
    if constexpr (std::is_same_v<B, QBfs>) {
      if (b.curvature.is_bound() || b.conic.is_bound()) return;
      const double c = b.curvature.value;
      const double k = b.conic.value;
      if ((1.0 + k) * c * c * rho.value * rho.value >= 1.0) {
        report("shape.normalization_radius_invalid", base + "/normalization_radius",
               "Q-bfs needs (1 + conic) curvature^2 normalization_radius^2 < 1 (phi > 0)");
      }
    }
  }

  /// ADR 0043, point 2 (F3): Q-con and Q-bfs extrapolate beyond the normalization radius, and so
  /// do the Zernike terms and the XY polynomial (ADR 0051, point 1); a warning if the largest
  /// distance of the aperture from the axis (radius, half the diagonal, the major semi-axis)
  /// exceeds it by more than 1e-9 relative. No aperture, no warning.
  void check_normalization_extent(const Surface& s, const std::string& loc) {
    if (!s.aperture) return;
    std::vector<std::pair<const Param*, std::string>> radii;
    if (const auto* q = std::get_if<QCon>(&s.shape.base)) {
      radii.emplace_back(&q->normalization_radius, loc + "/shape/base/normalization_radius");
    }
    if (const auto* q = std::get_if<QBfs>(&s.shape.base)) {
      radii.emplace_back(&q->normalization_radius, loc + "/shape/base/normalization_radius");
    }
    for (std::size_t i = 0; i < s.shape.terms.size(); ++i) {
      std::visit(
          [&](const auto& t) {
            if constexpr (requires { t.normalization_radius; }) {
              radii.emplace_back(&t.normalization_radius,
                                 idx(loc + "/shape/terms", i) + "/normalization_radius");
            }
          },
          s.shape.terms[i]);
    }
    if (radii.empty()) return;
    // The extent of the aperture: radius, half diagonal, major semi-axis, circumradius of a
    // regular polygon or the farthest vertex of a polygon (ADR 0050). A bound aperture dimension
    // has its value only after resolve_parameters (#353).
    const bool bound = std::visit(
        [](const auto& a) {
          using A = std::decay_t<decltype(a)>;
          if constexpr (std::is_same_v<A, CircularAperture>) {
            return a.radius.is_bound();
          } else if constexpr (std::is_same_v<A, RectangularAperture>) {
            return a.half_width_x.is_bound() || a.half_width_y.is_bound();
          } else if constexpr (std::is_same_v<A, EllipticalAperture>) {
            return a.semi_axis_x.is_bound() || a.semi_axis_y.is_bound();
          } else if constexpr (std::is_same_v<A, RegularPolygonAperture>) {
            return a.circumradius.is_bound();
          } else if constexpr (std::is_same_v<A, PolygonAperture>) {
            return false;
          } else {
            static_assert(kUnhandledAperture<A>, "validate: unhandled aperture");
          }
        },
        *s.aperture);
    if (bound) return;
    const double extent = std::visit(
        [](const auto& a) -> double {
          using A = std::decay_t<decltype(a)>;
          if constexpr (std::is_same_v<A, CircularAperture>) {
            return a.radius.value;
          } else if constexpr (std::is_same_v<A, RectangularAperture>) {
            return std::hypot(a.half_width_x.value, a.half_width_y.value);
          } else if constexpr (std::is_same_v<A, EllipticalAperture>) {
            return std::max(a.semi_axis_x.value, a.semi_axis_y.value);
          } else if constexpr (std::is_same_v<A, RegularPolygonAperture>) {
            return a.circumradius.value;
          } else if constexpr (std::is_same_v<A, PolygonAperture>) {
            double r = 0.0;
            for (const std::array<double, 2>& v : a.vertices)
              r = std::max(r, std::hypot(v[0], v[1]));
            return r;
          } else {
            static_assert(kUnhandledAperture<A>, "validate: unhandled aperture");
          }
        },
        *s.aperture);
    for (const auto& [rho, at] : radii) {
      if (rho->is_bound() || !finite_positive(rho->value)) continue;
      if (extent > rho->value * (1.0 + 1e-9)) {
        report("shape.normalization_radius_exceeded", at,
               "the aperture reaches beyond the normalization radius: the polynomials are "
               "extrapolated there");
      }
    }
  }

  /// ADR 0051, point 5: a warning if the aperture reaches beyond the rectangle of a grid sag
  /// (rays there miss the surface). The aperture's bounding box: radius, half widths, semi-axes,
  /// the vertices of a polygon. No aperture, a bound dimension or an invalid grid: no warning.
  void check_grid_extent(const Surface& s, const std::string& loc) {
    if (!s.aperture) return;
    const Aperture& ap = *s.aperture;
    double ex = 0.0;
    double ey = 0.0;
    if (const auto* c = std::get_if<CircularAperture>(&ap)) {
      if (c->radius.is_bound()) return;
      ex = ey = c->radius.value;
    } else if (const auto* r = std::get_if<RectangularAperture>(&ap)) {
      if (r->half_width_x.is_bound() || r->half_width_y.is_bound()) return;
      ex = r->half_width_x.value;
      ey = r->half_width_y.value;
    } else if (const auto* e = std::get_if<EllipticalAperture>(&ap)) {
      if (e->semi_axis_x.is_bound() || e->semi_axis_y.is_bound()) return;
      ex = e->semi_axis_x.value;
      ey = e->semi_axis_y.value;
    } else if (const auto* g = std::get_if<RegularPolygonAperture>(&ap)) {
      if (g->circumradius.is_bound()) return;
    }
    // Bounding box (x_lo, x_hi, y_lo, y_hi) of the aperture.
    std::array<double, 4> box{-ex, ex, -ey, ey};
    if (std::holds_alternative<RegularPolygonAperture>(ap) ||
        std::holds_alternative<PolygonAperture>(ap)) {
      const std::vector<std::array<double, 2>> v = aperture_vertices(ap);
      if (v.empty()) return;
      box = {v[0][0], v[0][0], v[0][1], v[0][1]};
      for (const std::array<double, 2>& p : v) {
        box = {std::min(box[0], p[0]), std::max(box[1], p[0]), std::min(box[2], p[1]),
               std::max(box[3], p[1])};
      }
    }
    for (std::size_t i = 0; i < s.shape.terms.size(); ++i) {
      const auto* grid = std::get_if<GridSag>(&s.shape.terms[i]);
      if (grid == nullptr || grid->nx < 3 || grid->ny < 3 || !finite_positive(grid->spacing_x) ||
          !finite_positive(grid->spacing_y)) {
        continue;
      }
      const double hx = (grid->nx - 1) / 2.0 * grid->spacing_x;
      const double hy = (grid->ny - 1) / 2.0 * grid->spacing_y;
      const double tol = 1e-9 * std::max(hx, hy);
      if (box[0] < grid->decenter_x - hx - tol || box[1] > grid->decenter_x + hx + tol ||
          box[2] < grid->decenter_y - hy - tol || box[3] > grid->decenter_y + hy + tol) {
        report("shape.grid_aperture_outside", idx(loc + "/shape/terms", i),
               "the aperture reaches beyond the grid: rays there miss the surface");
      }
    }
  }

  void check_shape(const ShapeStack& shape, const std::string& loc) {
    const std::string base = loc + "/base";
    std::visit(
        [&](const auto& b) {
          using B = std::decay_t<decltype(b)>;
          if constexpr (std::is_same_v<B, Plane>) {
            // No parameters.
          } else if constexpr (std::is_same_v<B, Conic>) {
            check_radius(b.radius, base + "/radius");
            check_param(b.conic, base + "/conic", false);
          } else if constexpr (std::is_same_v<B, EvenAsphere>) {
            check_radius(b.radius, base + "/radius");
            check_param(b.conic, base + "/conic", false);
            for (std::size_t k = 0; k < b.coefficients.size(); ++k) {
              check_param(b.coefficients[k], idx(base + "/coefficients", k), false);
            }
            if (b.coefficients.empty())
              report("shape.asphere_without_coefficients", base + "/coefficients",
                     "asphere without coefficients");
          } else if constexpr (std::is_same_v<B, Biconic>) {
            // ADR 0042, point 1: both radii finite and non-zero, as for the conic.
            check_radius(b.radius_x, base + "/radius_x");
            check_radius(b.radius_y, base + "/radius_y");
            check_param(b.conic_x, base + "/conic_x", false);
            check_param(b.conic_y, base + "/conic_y", false);
          } else if constexpr (std::is_same_v<B, Toroid> || std::is_same_v<B, Cylinder>) {
            // ADR 0042, point 1: the profile radius (and the radius of rotation) finite and
            // non-zero. Without coefficients the profile is a conic: no asphere without
            // coefficients.
            check_radius(b.radius, base + "/radius");
            check_param(b.conic, base + "/conic", false);
            for (std::size_t k = 0; k < b.coefficients.size(); ++k) {
              check_param(b.coefficients[k], idx(base + "/coefficients", k), false);
            }
            if constexpr (std::is_same_v<B, Toroid>) {
              check_radius(b.radius_of_rotation, base + "/radius_of_rotation");
            }
          } else if constexpr (std::is_same_v<B, OddAsphere>) {
            check_curvature_base(b.curvature, b.conic, b.coefficients, base);
          } else if constexpr (std::is_same_v<B, QCon> || std::is_same_v<B, QBfs>) {
            check_curvature_base(b.curvature, b.conic, b.coefficients, base);
            check_normalization_radius(b, base);
          } else if constexpr (std::is_same_v<B, Axicon>) {
            // ADR 0043, point 4 (F5): alpha finite with |alpha| < 90 deg.
            check_param(b.angle_deg, base + "/angle_deg", true);
            if (!b.angle_deg.is_bound() &&
                !(std::isfinite(b.angle_deg.value) && std::abs(b.angle_deg.value) < 90.0)) {
              report("shape.axicon_angle_invalid", base + "/angle_deg",
                     "axicon angle must be finite and below 90 deg in magnitude");
            }
          } else {
            static_assert(kUnhandledShape<B>, "check_shape: unhandled base shape");
          }
        },
        shape.base);
    for (std::size_t i = 0; i < shape.terms.size(); ++i) {
      const std::string t = idx(loc + "/terms", i);
      std::visit(
          [&](const auto& term) {
            using S = std::decay_t<decltype(term)>;
            if constexpr (std::is_same_v<S, ZernikeSag> || std::is_same_v<S, ZernikeFringeSag>) {
              // At most 231 Noll terms (n <= 20) or 37 Fringe terms (ADR 0051, points 2, 3).
              constexpr std::size_t kMax = std::is_same_v<S, ZernikeSag> ? 231 : 37;
              if (term.coefficients.size() > kMax) {
                report("shape.zernike_terms_invalid", t + "/coefficients",
                       "at most " + std::to_string(kMax) + " coefficients");
              }
              check_param(term.normalization_radius, t + "/normalization_radius", true);
              for (std::size_t k = 0; k < term.coefficients.size(); ++k) {
                check_param(term.coefficients[k], idx(t + "/coefficients", k), false);
              }
              if (!term.normalization_radius.is_bound() &&
                  !finite_positive(term.normalization_radius.value)) {
                report("shape.zernike_radius_invalid", t + "/normalization_radius",
                       "normalization radius must be > 0 mm");
              }
              if (term.coefficients.empty())
                report("shape.zernike_without_coefficients", t + "/coefficients",
                       "Zernike term without coefficients");
            } else if constexpr (std::is_same_v<S, XyPolynomial>) {
              // At most 230 terms (degree 20), R finite and > 0 (ADR 0051, point 4).
              if (term.coefficients.size() > 230) {
                report("shape.xy_terms_invalid", t + "/coefficients", "at most 230 coefficients");
              }
              check_param(term.normalization_radius, t + "/normalization_radius", true);
              for (std::size_t k = 0; k < term.coefficients.size(); ++k) {
                check_param(term.coefficients[k], idx(t + "/coefficients", k), false);
              }
              if (!term.normalization_radius.is_bound() &&
                  !finite_positive(term.normalization_radius.value)) {
                report("shape.xy_radius_invalid", t + "/normalization_radius",
                       "normalization radius must be > 0 mm");
              }
              if (term.coefficients.empty())
                report("shape.xy_without_coefficients", t + "/coefficients",
                       "XY polynomial without coefficients");
            } else if constexpr (std::is_same_v<S, GridSag>) {
              // ADR 0051, point 5.
              const auto in_range = [](int n) { return n >= 3 && n <= 4096; };
              if (!in_range(term.nx)) {
                report("shape.grid_size_invalid", t + "/nx", "nx must lie in [3, 4096]");
              }
              if (!in_range(term.ny)) {
                report("shape.grid_size_invalid", t + "/ny", "ny must lie in [3, 4096]");
              }
              if (!finite_positive(term.spacing_x)) {
                report("shape.grid_spacing_invalid", t + "/spacing_x",
                       "spacing must be finite and > 0 mm");
              }
              if (!finite_positive(term.spacing_y)) {
                report("shape.grid_spacing_invalid", t + "/spacing_y",
                       "spacing must be finite and > 0 mm");
              }
              if (!std::isfinite(term.decenter_x) || !std::isfinite(term.decenter_y)) {
                report("shape.grid_values_invalid",
                       t + (std::isfinite(term.decenter_x) ? "/decenter_y" : "/decenter_x"),
                       "decenter must be finite");
              }
              const std::size_t n =
                  in_range(term.nx) && in_range(term.ny)
                      ? static_cast<std::size_t>(term.nx) * static_cast<std::size_t>(term.ny)
                      : 0;
              const auto check_list = [&](const std::vector<double>& v, const char* key) {
                if (n != 0 && v.size() != n) {
                  report("shape.grid_values_invalid", t + "/" + key,
                         std::string(key) + " needs nx ny = " + std::to_string(n) +
                             " values, got " + std::to_string(v.size()));
                  return;
                }
                for (std::size_t k = 0; k < v.size(); ++k) {
                  if (!std::isfinite(v[k])) {
                    report("shape.grid_values_invalid", idx(t + "/" + key, k),
                           "grid value not finite");
                    return;
                  }
                }
              };
              check_list(term.sag, "sag");
              const bool any = !term.dz_dx.empty() || !term.dz_dy.empty() || !term.d2z_dxdy.empty();
              if (any) {
                check_list(term.dz_dx, "dz_dx");
                check_list(term.dz_dy, "dz_dy");
                check_list(term.d2z_dxdy, "d2z_dxdy");
              }
            } else {
              static_assert(kUnhandledShape<S>, "check_shape: unhandled shape term");
            }
          },
          shape.terms[i]);
    }
  }

  /// Aperture dimensions are Params (ADR 0050, point 1): each is checked like any Param; a bound
  /// dimension takes its value from the table and is checked after resolve_parameters (#353).
  void check_aperture(const Aperture& a, const std::string& loc) {
    // True if `p` is unbound and its value is not finite and > 0.
    const auto invalid = [](const Param& p) { return !p.is_bound() && !finite_positive(p.value); };
    if (const auto* c = std::get_if<CircularAperture>(&a)) {
      check_param(c->radius, loc + "/radius", true);
      check_param(c->inner_radius, loc + "/inner_radius", true);
      if (invalid(c->radius))
        report("surface_aperture.radius_invalid", loc + "/radius", "radius must be > 0 mm");
      const Param& inner = c->inner_radius;
      if (!inner.is_bound() && (!std::isfinite(inner.value) || inner.value < 0.0 ||
                                (!c->radius.is_bound() && inner.value >= c->radius.value))) {
        report("surface_aperture.inner_radius_invalid", loc + "/inner_radius",
               "inner radius must be >= 0 and < radius");
      }
    } else if (const auto* r = std::get_if<RectangularAperture>(&a)) {
      check_param(r->half_width_x, loc + "/half_width_x", true);
      check_param(r->half_width_y, loc + "/half_width_y", true);
      if (invalid(r->half_width_x) || invalid(r->half_width_y)) {
        report("surface_aperture.half_width_invalid", loc, "half widths must be > 0 mm");
      }
    } else if (const auto* e = std::get_if<EllipticalAperture>(&a)) {
      check_param(e->semi_axis_x, loc + "/semi_axis_x", true);
      check_param(e->semi_axis_y, loc + "/semi_axis_y", true);
      if (invalid(e->semi_axis_x) || invalid(e->semi_axis_y)) {
        report("surface_aperture.semi_axis_invalid", loc, "semi axes must be > 0 mm");
      }
    } else if (const auto* g = std::get_if<RegularPolygonAperture>(&a)) {
      check_param(g->circumradius, loc + "/circumradius", true);
      if (g->sides < 3 || g->sides > 1024) {
        report("surface_aperture.sides_invalid", loc + "/sides", "sides must lie in 3 ... 1024");
      }
      if (invalid(g->circumradius)) {
        report("surface_aperture.circumradius_invalid", loc + "/circumradius",
               "circumradius must be > 0 mm");
      }
      if (!std::isfinite(g->rotation_deg)) {
        report("surface_aperture.rotation_invalid", loc + "/rotation_deg",
               "rotation must be finite");
      }
    } else if (const auto* poly = std::get_if<PolygonAperture>(&a)) {
      check_polygon(poly->vertices, loc + "/vertices");
    }
  }

  /// Obscurations (ADR 0050, point 3): dimensions as Params (> 0), decenters finite (check_param),
  /// rotation finite. A centred circle that covers a circular aperture of the same surface is
  /// surface_obscuration.covers_aperture (the counterpart of inner_radius_invalid); bound values
  /// are skipped here and checked after resolve_parameters (#353).
  void check_obscuration(const Surface& s, const Obscuration& o, const std::string& loc) {
    const auto invalid = [](const Param& p) { return !p.is_bound() && !finite_positive(p.value); };
    std::visit(
        [&](const auto& ob) {
          using O = std::remove_cvref_t<decltype(ob)>;
          if constexpr (std::is_same_v<O, CircularObscuration>) {
            check_param(ob.radius, loc + "/radius", true);
            if (invalid(ob.radius)) {
              report("surface_obscuration.radius_invalid", loc + "/radius",
                     "radius must be > 0 mm");
            }
          } else if constexpr (std::is_same_v<O, RectangularObscuration>) {
            check_param(ob.half_width_x, loc + "/half_width_x", true);
            check_param(ob.half_width_y, loc + "/half_width_y", true);
            if (invalid(ob.half_width_x) || invalid(ob.half_width_y)) {
              report("surface_obscuration.half_width_invalid", loc, "half widths must be > 0 mm");
            }
          } else if constexpr (std::is_same_v<O, EllipticalObscuration>) {
            check_param(ob.semi_axis_x, loc + "/semi_axis_x", true);
            check_param(ob.semi_axis_y, loc + "/semi_axis_y", true);
            if (invalid(ob.semi_axis_x) || invalid(ob.semi_axis_y)) {
              report("surface_obscuration.semi_axis_invalid", loc, "semi axes must be > 0 mm");
            }
          } else {
            static_assert(kUnhandledAperture<O>, "validate: unhandled obscuration");
          }
          check_param(ob.decenter_x, loc + "/decenter_x", true);
          check_param(ob.decenter_y, loc + "/decenter_y", true);
          if constexpr (!std::is_same_v<O, CircularObscuration>) {
            if (!std::isfinite(ob.rotation_deg)) {
              report("surface_obscuration.rotation_invalid", loc + "/rotation_deg",
                     "rotation must be finite");
            }
          }
        },
        o);
    const auto* c = std::get_if<CircularObscuration>(&o);
    const auto* ap = s.aperture ? std::get_if<CircularAperture>(&*s.aperture) : nullptr;
    if (c != nullptr && ap != nullptr && !c->decenter_x.is_bound() && !c->decenter_y.is_bound() &&
        is_centred_circle(o) && !c->radius.is_bound() && !ap->radius.is_bound() &&
        c->radius.value >= ap->radius.value) {
      report("surface_obscuration.covers_aperture", loc + "/radius",
             "a centred circular obscuration must be smaller than the circular aperture");
    }
  }

  /// A simple polygon (ADR 0050, point 2): at least 3 finite vertices, no two consecutive ones
  /// equal, no U-turn (adjacent edges overlapping), no two non-adjacent edges that intersect or
  /// touch, and area > 0. The tests are exact in double (orientation signs).
  void check_polygon(const std::vector<std::array<double, 2>>& v, const std::string& loc) {
    using V = std::array<double, 2>;
    const std::size_t n = v.size();
    if (n < 3) {
      report("surface_aperture.vertices_invalid", loc, "a polygon needs at least 3 vertices");
      return;
    }
    for (std::size_t i = 0; i < n; ++i) {
      if (!std::isfinite(v[i][0]) || !std::isfinite(v[i][1])) {
        report("surface_aperture.vertices_invalid", idx(loc, i), "vertex not finite");
        return;
      }
    }
    // Cross product of (b - a) and (c - a): > 0 if c lies left of the line a -> b.
    const auto cross = [](const V& a, const V& b, const V& c) {
      return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    };
    double area2 = 0.0;  // twice the signed area (shoelace)
    for (std::size_t i = 0; i < n; ++i) {
      const V& a = v[i];
      const V& b = v[(i + 1) % n];
      const V& c = v[(i + 2) % n];
      if (a == b) {
        report("surface_aperture.vertices_invalid", idx(loc, (i + 1) % n),
               "two consecutive vertices are equal");
        return;
      }
      const double dot = (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1]);
      if (cross(a, b, c) == 0.0 && dot < 0.0) {
        report("surface_aperture.vertices_invalid", idx(loc, (i + 1) % n),
               "the polygon turns back at this vertex (adjacent edges overlap)");
        return;
      }
      area2 += a[0] * b[1] - b[0] * a[1];
    }
    // Segments p1-p2 and q1-q2 intersect or touch (orientation test, collinear overlap included).
    const auto on_segment = [](const V& a, const V& b, const V& c) {
      return std::min(a[0], b[0]) <= c[0] && c[0] <= std::max(a[0], b[0]) &&
             std::min(a[1], b[1]) <= c[1] && c[1] <= std::max(a[1], b[1]);
    };
    const auto sign = [](double x) { return (x > 0.0) - (x < 0.0); };
    const auto meet = [&](const V& p1, const V& p2, const V& q1, const V& q2) {
      const int d1 = sign(cross(q1, q2, p1));
      const int d2 = sign(cross(q1, q2, p2));
      const int d3 = sign(cross(p1, p2, q1));
      const int d4 = sign(cross(p1, p2, q2));
      if (d1 * d2 < 0 && d3 * d4 < 0) return true;
      return (d1 == 0 && on_segment(q1, q2, p1)) || (d2 == 0 && on_segment(q1, q2, p2)) ||
             (d3 == 0 && on_segment(p1, p2, q1)) || (d4 == 0 && on_segment(p1, p2, q2));
    };
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = i + 2; j < n; ++j) {
        if (i == 0 && j == n - 1) continue;  // edges n-1 and 0 are adjacent
        if (meet(v[i], v[(i + 1) % n], v[j], v[(j + 1) % n])) {
          report("surface_aperture.polygon_self_intersecting", loc,
                 "edges " + std::to_string(i) + " and " + std::to_string(j) +
                     " intersect or touch: the polygon is not simple");
          return;
        }
      }
    }
    // After the edge test, which catches a bow tie (area 0 as well): a simple polygon has area
    // 0 only if it is degenerate.
    if (area2 == 0.0) report("surface_aperture.vertices_invalid", loc, "the polygon has area 0");
  }

  void check_phase(const PhaseLayer& p, const std::string& loc) {
    if (const auto* g = std::get_if<LinearGrating>(&p)) {
      check_param(g->lines_per_mm, loc + "/lines_per_mm", true);
      if (!std::isfinite(g->orientation_deg))
        report("value.not_finite", loc + "/orientation_deg", "orientation must be finite");
      if (!g->lines_per_mm.is_bound() && !finite_positive(g->lines_per_mm.value))
        report("phase.lines_per_mm_invalid", loc + "/lines_per_mm", "must be > 0");
    } else if (const auto* r = std::get_if<RadialPhase>(&p)) {
      check_param(r->normalization_radius, loc + "/normalization_radius", true);
      for (std::size_t k = 0; k < r->coefficients.size(); ++k) {
        check_param(r->coefficients[k], idx(loc + "/coefficients", k), false);
      }
      if (!r->normalization_radius.is_bound() && !finite_positive(r->normalization_radius.value)) {
        report("phase.radius_invalid", loc + "/normalization_radius",
               "normalization radius must be > 0 mm");
      }
    } else if (const auto* c = std::get_if<ChirpedGrating>(&p)) {
      // ADR 0058, point 4: at least one coefficient, G_0 > 0, R > 0.
      if (c->lines_per_mm.empty()) {
        report("phase.lines_per_mm_invalid", loc + "/lines_per_mm",
               "a chirped grating needs at least one lines_per_mm value");
      }
      for (std::size_t k = 0; k < c->lines_per_mm.size(); ++k) {
        // G_0 is checked below (phase.lines_per_mm_invalid also for a value that is not finite).
        check_param(c->lines_per_mm[k], idx(loc + "/lines_per_mm", k), k == 0);
      }
      if (!c->lines_per_mm.empty() && !c->lines_per_mm[0].is_bound() &&
          !finite_positive(c->lines_per_mm[0].value)) {
        report("phase.lines_per_mm_invalid", idx(loc + "/lines_per_mm", 0), "must be > 0");
      }
      check_param(c->normalization_radius, loc + "/normalization_radius", true);
      if (!c->normalization_radius.is_bound() && !finite_positive(c->normalization_radius.value)) {
        report("phase.radius_invalid", loc + "/normalization_radius",
               "normalization radius must be > 0 mm");
      }
      if (!std::isfinite(c->orientation_deg))
        report("value.not_finite", loc + "/orientation_deg", "orientation must be finite");
    }
  }

  void check_interaction(const Interaction& i, const std::string& loc) {
    if (const auto* bs = std::get_if<IdealBeamSplitter>(&i)) {
      for (const double r : {bs->reflectance_s, bs->reflectance_p}) {
        if (!std::isfinite(r) || r < 0.0 || r > 1.0)
          report("interaction.reflectance_invalid", loc, "reflectance must be in [0, 1]");
      }
    } else if (const auto* c = std::get_if<CoatingRef>(&i)) {
      if (c->name.empty()) {
        report("interaction.coating_name_empty", loc + "/name", "coating name must not be empty");
      } else if (const std::size_t colon = c->name.find(':');
                 colon == std::string::npos || colon == 0 || colon + 1 == c->name.size() ||
                 c->name.find(':', colon + 1) != std::string::npos) {
        // CATALOG:NAME as the CoatingLibrary resolves it (ADR 0019); reported here, before
        // compile needs a coating library (decision in #335).
        report("interaction.coating_reference_invalid", loc + "/name",
               "coating reference '" + c->name + "' must be CATALOG:NAME");
      }
    } else if (const auto* pol = std::get_if<IdealPolarizer>(&i)) {
      if (!nonzero_axis(pol->transmission_axis))
        report("interaction.axis_invalid", loc + "/transmission_axis", "axis must be non-zero");
      if (!std::isfinite(pol->extinction_ratio) || pol->extinction_ratio < 0.0 ||
          pol->extinction_ratio > 1.0) {
        report("interaction.extinction_ratio_invalid", loc + "/extinction_ratio",
               "extinction ratio must be in [0, 1]");
      }
    } else if (const auto* ret = std::get_if<IdealRetarder>(&i)) {
      if (!nonzero_axis(ret->fast_axis))
        report("interaction.axis_invalid", loc + "/fast_axis", "axis must be non-zero");
      if (!std::isfinite(ret->retardance_waves))
        report("interaction.retardance_invalid", loc + "/retardance_waves", "must be finite");
    } else if (const auto* lens = std::get_if<IdealLens>(&i)) {
      check_ideal_lens(lens->focal_length, lens->object_distance, loc);
    } else if (const auto* cyl = std::get_if<IdealCylinderLens>(&i)) {
      check_ideal_lens(cyl->focal_length, cyl->object_distance, loc);
      check_value(cyl->axis_deg, loc + "/axis_deg");
    }
  }

  /// Focal length and object distance of an ideal (cylinder) lens (ADR 0031, point 7): non-zero
  /// and finite. A bound value is checked by compile after the resolution (ADR 0029).
  void check_ideal_lens(const Param& f,
                        const std::optional<Param>& object,
                        const std::string& loc) {
    check_param(f, loc + "/focal_length", true);
    if (!f.is_bound() && (!std::isfinite(f.value) || f.value == 0.0)) {
      report("interaction.focal_length_invalid", loc + "/focal_length",
             "focal length must be non-zero and finite");
    }
    if (!object) return;
    check_param(*object, loc + "/object_distance", true);
    if (!object->is_bound() && (!std::isfinite(object->value) || object->value == 0.0)) {
      report("interaction.object_distance_invalid", loc + "/object_distance",
             "object distance must be non-zero and finite");
    }
  }

  /// An ideal (cylinder) lens only at the single plane surface of a thin_element without shape
  /// terms or phases (ADR 0031, point 1).
  void check_ideal_lens_place(const Element& e, std::size_t i, const std::string& sloc) {
    const Surface& s = e.surfaces[i];
    if (!std::holds_alternative<IdealLens>(s.interaction) &&
        !std::holds_alternative<IdealCylinderLens>(s.interaction)) {
      return;
    }
    if (e.kind != ElementKind::ThinElement || e.surfaces.size() != 1 ||
        !std::holds_alternative<Plane>(s.shape.base) || !s.shape.terms.empty() ||
        !s.phases.empty()) {
      report("interaction.ideal_lens_not_allowed", sloc + "/interaction",
             "an ideal lens belongs to the single plane surface of a thin_element without shape "
             "terms or phases");
    }
  }

  /// At most one active stop: a Stop element or aperture.stop on a surface of a lens, mirror,
  /// plate or thin element with an aperture (ADR 0039, points 2 and 8). Inactive stops do not
  /// count (ADR 0049, point 3), but their structure is checked; defined stops none of which is
  /// active give stop.inactive.
  void check_stops() {
    std::vector<std::string> active_stops;
    for (const StopInfo& stop : stops_) {
      if (stop.active) active_stops.push_back(stop.location);
    }
    if (active_stops.size() > 1) {
      report("stop.multiple", active_stops[1], "only one active stop element is allowed");
    }
    bool named_active = false;  // aperture.stop names a surface of an active element
    if (system_.aperture.stop) {
      const std::string id = system_.aperture.stop->str();
      const auto it = surface_info_.find(id);
      named_active = it != surface_info_.end() && it->second.active;
      if (named_active && !active_stops.empty()) {
        report("stop.multiple", "/aperture/stop",
               "an active stop element and aperture.stop: only one stop is allowed");
      }
      if (it == surface_info_.end()) {
        report("stop.surface_unknown", "/aperture/stop", "no surface '" + id + "' for the stop");
      } else if (it->second.kind == ElementKind::Stop || it->second.kind == ElementKind::Detector) {
        report(
            "stop.surface_kind", "/aperture/stop",
            "the stop surface '" + id + "' must belong to a lens, mirror, plate or thin element");
      } else if (!it->second.has_aperture) {
        report("stop.aperture_missing", it->second.location + "/aperture",
               "the stop surface '" + id + "' needs an aperture");
      }
    }
    if (stops_.empty() && !system_.aperture.stop &&
        system_.aperture.type == SystemApertureType::StopSize) {
      report("aperture.stop_missing", "/aperture/type",
             "aperture type 'stop_size' requires a stop element or aperture.stop");
    }
    const bool defined = !stops_.empty() || (system_.aperture.stop &&
                                             surface_info_.contains(system_.aperture.stop->str()));
    if (defined && active_stops.empty() && !named_active) {
      report("stop.inactive", system_.aperture.stop ? "/aperture/stop" : stops_.front().location,
             "no stop is active: the system has no stop, aiming, pupils, Seidel sums and OPD "
             "throw NoStopError (ADR 0049)");
    }
  }

  void check_paths() {
    if (system_.paths.empty()) {
      report("paths.empty", "/paths", "at least one path is required");
      return;
    }
    std::unordered_set<std::string> names;
    for (std::size_t i = 0; i < system_.paths.size(); ++i) {
      const Path& p = system_.paths[i];
      const std::string loc = idx("/paths", i);
      if (p.name.empty()) report("paths.name_empty", loc + "/name", "path name must not be empty");
      if (!names.insert(p.name).second)
        report("paths.name_duplicate", loc + "/name", "duplicate path name '" + p.name + "'");
      if (!p.automatic && p.events.empty())
        report("paths.events_empty", loc + "/events", "explicit path without events");
      for (std::size_t k = 0; k < p.events.size(); ++k) {
        const Event& e = p.events[k];
        const std::string eloc = idx(loc + "/events", k);
        if (!surface_ids_.contains(e.surface.str())) {
          report("paths.unknown_surface", eloc + "/surface",
                 "unknown surface id '" + e.surface.str() + "'");
        } else if (!surface_active(e.surface.str())) {
          report("paths.inactive_surface", eloc,
                 "surface '" + e.surface.str() +
                     "' belongs to an inactive node: the event is skipped (ADR 0049)");
        }
        // ADR 0025: an event diffracts exactly when its surface has a phase layer.
        if (e.order != 0 && surface_ids_.contains(e.surface.str()) &&
            !phase_surfaces_.contains(e.surface.str())) {
          report("paths.order_not_allowed", eloc + "/order",
                 "diffraction order at a surface without phase layer");
        }
      }
    }
  }

  // ------------------------------------------------ merit function (ADR 0030) -----

  /// The section "optimization" (ADR 0030, points 2-4; #162 part B): names, indices, surfaces on
  /// the path, weights, sampling and finite numbers. Whether an operand can be evaluated on its
  /// path (merit.operand_unsupported) is decided when the optimization starts (#167).
  void check_optimization() { check_merit(system_.optimization, "/optimization"); }

  void check_common(const OperandCommon& c, const std::string& loc) {
    if (!std::isfinite(c.target)) report("value.not_finite", loc + "/target", "must be finite");
    check_weight(c.weight, loc);
    if (c.constraint && c.weight != 1.0) {
      report("merit.constraint_weight", loc + "/weight", "a constraint has no weight");
    }
    check_configuration(c.configuration, loc);
  }

  void check_weight(double weight, const std::string& loc) {
    if (!std::isfinite(weight) || weight < 0.0) {
      report("merit.weight_invalid", loc + "/weight", "weight must be finite and >= 0");
    }
  }

  void check_configuration(const std::optional<std::string>& name, const std::string& loc) {
    if (!name) return;
    const auto& cs = system_.configurations;
    if (std::none_of(cs.begin(), cs.end(), [&](const Configuration& c) { return c.name == *name; }))
      report("merit.unknown_configuration", loc + "/configuration",
             "unknown configuration '" + *name + "'");
  }

  /// The path of that name, or none (reported as merit.unknown_path).
  const Path* check_path(const std::string& name, const std::string& loc) {
    const auto& ps = system_.paths;
    const auto it =
        std::find_if(ps.begin(), ps.end(), [&](const Path& p) { return p.name == name; });
    if (it != ps.end()) return &*it;
    report("merit.unknown_path", loc + "/path", "unknown path '" + name + "'");
    return nullptr;
  }

  void check_field(std::uint16_t field, const std::string& loc) {
    if (field >= system_.fields.points.size()) {
      report("merit.index_out_of_range", loc,
             "field " + std::to_string(field) + " does not exist (" +
                 std::to_string(system_.fields.points.size()) + " fields)");
    }
  }

  void check_wavelength(std::uint16_t wavelength, const std::string& loc) {
    if (wavelength >= system_.wavelengths.size()) {
      report("merit.index_out_of_range", loc,
             "wavelength " + std::to_string(wavelength) + " does not exist (" +
                 std::to_string(system_.wavelengths.size()) + " wavelengths)");
    }
  }

  void check_sampling(int n, const std::string& loc) {
    if (n < 1) report("merit.sampling_invalid", loc, "must be at least 1");
  }

  // Gauss-Legendre rings: 1 .. kGaussLegendreMaxNodes (#479).
  void check_gauss_rings(int n, const std::string& loc) {
    check_sampling(n, loc);
    if (n > math::kGaussLegendreMaxNodes) {
      report("merit.sampling_invalid", loc,
             "must be at most " + std::to_string(math::kGaussLegendreMaxNodes) + " Gauss rings");
    }
  }

  void check_operand(const FirstOrderOperand& op, const std::string& loc) {
    check_common(op.common, loc);
    check_path(op.path, loc);
    if (op.wavelength) check_wavelength(*op.wavelength, loc + "/wavelength");
  }

  void check_operand(const RayOperand& op, const std::string& loc) {
    check_common(op.common, loc);
    if (const Path* p = check_path(op.path, loc)) check_ray_surface(*p, op, loc);
    check_field(op.field, loc + "/field");
    if (!std::isfinite(op.px)) report("value.not_finite", loc + "/px", "must be finite");
    if (!std::isfinite(op.py)) report("value.not_finite", loc + "/py", "must be finite");
    if (op.wavelength) check_wavelength(*op.wavelength, loc + "/wavelength");
  }

  /// The surface of a ray operand must be on its path; `occurrence` picks one of several events
  /// at it. An automatic path meets every surface of the system once. These checks ignore
  /// active, so switching a part off never adds an error; an operand at a surface of an inactive
  /// node then gives merit.surface_inactive and is left out (ADR 0049, point 4).
  void check_ray_surface(const Path& p, const RayOperand& op, const std::string& loc) {
    const std::string& id = op.surface.str();
    std::size_t count = 0;
    if (p.automatic) {
      count = surface_ids_.contains(id) ? 1 : 0;
    } else {
      count = static_cast<std::size_t>(
          std::count_if(p.events.begin(), p.events.end(),
                        [&](const Event& e) { return e.surface == op.surface; }));
    }
    if (count == 0) {
      report("merit.surface_not_on_path", loc + "/surface",
             "path '" + p.name + "' does not meet surface '" + id + "'");
    } else if (op.occurrence && *op.occurrence >= count) {
      report("merit.surface_not_on_path", loc + "/occurrence",
             "path '" + p.name + "' meets surface '" + id + "' " + std::to_string(count) +
                 " time(s); occurrence is 0-based");
    } else if (!op.occurrence && count > 1) {
      report("merit.surface_ambiguous", loc + "/surface",
             "path '" + p.name + "' meets surface '" + id + "' " + std::to_string(count) +
                 " times; set occurrence");
    } else if (!surface_active(id)) {
      report("merit.surface_inactive", loc + "/surface",
             "surface '" + id +
                 "' belongs to an inactive node: the operand is left out (merit function or "
                 "tolerance criterion, ADR 0049)");
    }
  }

  /// False if the surface `id` belongs to an inactive node (ADR 0049); true for unknown ids.
  [[nodiscard]] bool surface_active(const std::string& id) const {
    const auto it = surface_info_.find(id);
    return it == surface_info_.end() || it->second.active;
  }

  void check_operand(const SpotRmsOperand& op, const std::string& loc) {
    check_common(op.common, loc);
    check_path(op.path, loc);
    check_field(op.field, loc + "/field");
    if (op.wavelength) {
      if (op.polychromatic) {
        report("merit.polychromatic_wavelength", loc + "/wavelength",
               "a polychromatic spot uses all wavelengths; it has no wavelength");
      } else {
        check_wavelength(*op.wavelength, loc + "/wavelength");
      }
    }
    check_sampling(op.rings, loc + "/rings");
  }

  void check_operand(const OpdRmsOperand& op, const std::string& loc) {
    check_common(op.common, loc);
    check_path(op.path, loc);
    check_field(op.field, loc + "/field");
    if (op.wavelength) check_wavelength(*op.wavelength, loc + "/wavelength");
    check_sampling(op.grid, loc + "/grid");
  }

  void check_operand(const ParamValueOperand& op, const std::string& loc) {
    check_common(op.common, loc);
    if (!row_names_.contains(op.parameter)) {
      report("merit.unknown_parameter", loc + "/parameter",
             "unknown parameter row '" + op.parameter + "'");
    }
  }

  template <class G>
  void check_generator(const G& g, const std::string& loc) {
    check_path(g.path, loc);
    check_configuration(g.configuration, loc);
    check_selection(g.fields, loc + "/fields",
                    [&](std::uint16_t k, const std::string& at) { check_field(k, at); });
    check_selection(g.wavelengths, loc + "/wavelengths",
                    [&](std::uint16_t k, const std::string& at) { check_wavelength(k, at); });
    check_gauss_rings(g.rings, loc + "/rings");
    check_sampling(g.arms, loc + "/arms");
    check_weight(g.weight, loc);
  }

  template <class F>
  void check_selection(const std::optional<std::vector<std::uint16_t>>& list,
                       const std::string& loc,
                       F check) {
    if (!list) return;
    if (list->empty()) {
      report("merit.selection_empty", loc, "a selection is not empty; omit it for all");
      return;
    }
    for (std::size_t k = 0; k < list->size(); ++k) check((*list)[k], idx(loc, k));
  }

  // ---- tolerance set (ADR 0035, point 9, and its addendum #253) --------------------------

  void check_tolerances() {
    const ToleranceSet& t = system_.tolerances;
    if (t.empty()) return;
    const detail::TargetIndex index(system_);
    system_rows_ = system_level_rows();
    aperture_rows_ = aperture_rows();
    check_tolerance_class(t.tolerance_class, "/tolerances/class");
    check_overrides(index);
    check_items(index);
    check_hashes();
    check_compensators(index);
    check_criteria();
    if (const std::optional<MonteCarloDefaults>& m = t.monte_carlo) {
      constexpr std::uint64_t kMaxSeed = (std::uint64_t{1} << 53) - 1;
      constexpr std::uint64_t kMaxTrials = std::uint64_t{1} << 32;
      if (m->seed && *m->seed > kMaxSeed) {
        report("tolerances.monte_carlo_invalid", "/tolerances/monte_carlo/seed",
               "seed above 2^53 - 1 (not exact as a JSON number in many tools)");
      }
      if (m->trials && (*m->trials == 0 || *m->trials > kMaxTrials)) {
        report("tolerances.monte_carlo_invalid", "/tolerances/monte_carlo/trials",
               "trials outside 1 ... 2^32");
      }
    }
  }

  /// The rows that the object distance, the object slopes (ADR 0055, decision on #358) or the
  /// system aperture depend on: bound directly, or read by an expression row they depend on
  /// (ADR 0029, point 2), for every configuration. Such a row is no tolerance or compensator
  /// target (ADR 0035, addendum #253; #255).
  std::unordered_set<std::string> system_level_rows() const {
    std::unordered_set<std::string> rows;
    for (const Param* p : {&system_.object.distance, &system_.object.slope[0],
                           &system_.object.slope[1], &system_.aperture.value}) {
      if (p->param) rows.insert(*p->param);
    }
    return with_expression_sources(std::move(rows));
  }

  /// The rows that an aperture dimension depends on, directly or through expression rows. Apertures
  /// are never toleranced (ADR 0050, point 1), so these rows are no targets or compensators.
  std::unordered_set<std::string> aperture_rows() const {
    std::unordered_set<std::string> rows;
    for_each_param(system_, [&](std::string_view pointer, const Param& p) {
      if (p.param && is_aperture_pointer(pointer)) rows.insert(*p.param);
    });
    return with_expression_sources(std::move(rows));
  }

  /// True if the edit-form pointer of a Param lies in a surface aperture or obscuration
  /// (ADR 0050, point 1).
  static bool is_aperture_pointer(std::string_view pointer) {
    return (pointer.find("/aperture/") != std::string_view::npos ||
            pointer.find("/obscurations/") != std::string_view::npos) &&
           pointer.rfind("/root", 0) == 0;
  }

  /// `rows` plus every row read by an expression row in it, transitively (ADR 0029, point 2).
  std::unordered_set<std::string> with_expression_sources(
      std::unordered_set<std::string> rows) const {
    const std::vector<ParameterRow>& table = system_.parameters;
    // A row reads only earlier rows, so one pass from the end collects the closure.
    for (std::size_t r = table.size(); r-- > 0;) {
      const auto* e = std::get_if<ParameterExpression>(&table[r].form);
      if (e == nullptr || !rows.contains(table[r].name)) continue;
      const auto resolve = [&](std::string_view name) {
        for (std::size_t k = 0; k < r; ++k) {
          if (table[k].name == name) return detail::NameLookup{detail::NameStatus::Found, k};
        }
        return detail::NameLookup{detail::NameStatus::Unknown, 0};
      };
      const auto parsed = detail::parse_expression(e->text, resolve);
      if (const auto* x = std::get_if<detail::Expression>(&parsed)) {
        for (const detail::Instruction& i : x->code) {
          if (i.op == detail::OpCode::Row) rows.insert(table[i.row].name);
        }
      }  // a syntax error is reported by the parameter checks
    }
    return rows;
  }

  void check_tolerance_class(ToleranceClass c, const std::string& loc) {
    if (static_cast<std::uint8_t>(c) > static_cast<std::uint8_t>(ToleranceClass::Precise)) {
      report("tolerances.class_unknown", loc, "unknown tolerance class");
    }
  }

  /// `curvature`: the target carries a curvature instead of a radius (odd asphere, Q-con,
  /// Q-bfs); there C' = C (1 + delta) may reach 0 or change its sign as a valid trial (ADR 0035,
  /// addendum #314), so curvature_relative >= 1 is no error (ADR 0043, addendum PR C).
  void check_limit(double limit, ToleranceKind kind, const std::string& loc, bool curvature) {
    if (!std::isfinite(limit) || limit <= 0.0) {
      report("tolerances.limit_invalid", loc, "limit must be finite and > 0");
    } else if (kind == ToleranceKind::CurvatureRelative && limit >= 1.0 && !curvature) {
      report("tolerances.limit_invalid", loc,
             "curvature_relative >= 1 allows C' = 0 or a change of sign");
    }
  }

  /// True if `target` is a surface whose base carries a curvature (detail::curvature_base).
  static bool on_curvature(const detail::TargetIndex& index, const ToleranceTarget& target) {
    if (target.anchor != ToleranceAnchor::Surface) return false;
    const detail::SurfaceEntry* s = index.surface(target.name);
    return s != nullptr && detail::curvature_base(s->surface->shape.base);
  }

  /// The anchor of an item, override or compensator: false if it does not resolve (reported).
  bool check_anchor(const detail::TargetIndex& index,
                    const ToleranceTarget& target,
                    const std::string& loc) {
    switch (target.anchor) {
      case ToleranceAnchor::Surface:
        if (index.surface(target.name) != nullptr) return true;
        report("tolerances.unknown_target", loc + "/surface",
               "unknown surface '" + target.name + "'");
        return false;
      case ToleranceAnchor::Node:
        if (index.is_root(target.name)) {
          report("tolerances.target_invalid", loc + "/node", "the root is not a target");
          return false;
        }
        if (index.node(target.name) != nullptr) return true;
        report("tolerances.unknown_target", loc + "/node", "unknown node '" + target.name + "'");
        return false;
      case ToleranceAnchor::Parameter:
        if (index.row(target.name) != nullptr) return true;
        report("tolerances.unknown_target", loc + "/parameter",
               "unknown parameter row '" + target.name + "'");
        return false;
    }
    return false;
  }

  /// The pose of the anchor's object (surface or node).
  static const Pose* anchor_pose(const detail::TargetIndex& index, const ToleranceTarget& t) {
    if (t.anchor == ToleranceAnchor::Surface) return &index.surface(t.name)->surface->pose;
    const detail::NodeEntry* n = index.node(t.name);
    return n->element != nullptr ? &n->element->pose : &n->assembly->pose;
  }

  /// The segment structure of a material kind (ADR 0035, point 2; addendum #254): the target is
  /// an element, `segment` is given exactly for a material list, lies inside it and is 0 at a
  /// uniform list. Returns the element, or null after a report.
  const Element* check_segment(const detail::TargetIndex& index,
                               const ToleranceTarget& t,
                               const std::string& loc) {
    const detail::NodeEntry* n = t.anchor == ToleranceAnchor::Node ? index.node(t.name) : nullptr;
    if (n == nullptr || n->element == nullptr) {
      report("tolerances.target_invalid", loc + "/kind",
             "index and abbe need an element as target");
      return nullptr;
    }
    const Element& e = *n->element;
    const auto& list = e.segment_materials;
    if (list.empty()) {
      if (t.segment) {
        report("tolerances.target_invalid", loc + "/segment",
               "element '" + e.name + "' has one material: no segment");
        return nullptr;
      }
      return &e;
    }
    if (!t.segment) {
      report("tolerances.target_invalid", loc,
             "element '" + e.name + "' has several materials: segment is required");
      return nullptr;
    }
    const std::uint32_t segment = *t.segment;
    if (segment >= list.size()) {
      report("tolerances.target_invalid", loc + "/segment",
             "element '" + e.name + "' has " + std::to_string(list.size()) + " segments");
      return nullptr;
    }
    // A uniform list is one material and one body (ADR 0035, addendum #254): only segment 0.
    if (segment >= 1 && std::all_of(list.begin(), list.end(),
                                    [&](const std::string& x) { return x == list.front(); })) {
      report("tolerances.target_invalid", loc + "/segment",
             "element '" + e.name + "' has one material in every segment: segment 0");
      return nullptr;
    }
    return &e;
  }

  /// The material kinds of an explicit item: the segment structure, then an isotropic material;
  /// metals, crystals and CONST at abbe are reported.
  void check_material(const detail::TargetIndex& index,
                      const ToleranceTarget& t,
                      ToleranceKind kind,
                      const std::string& loc) {
    const Element* element = check_segment(index, t, loc);
    if (element == nullptr) return;
    const Element& e = *element;
    const std::optional<std::string> material =
        e.segment_materials.empty()
            ? e.material
            : std::optional<std::string>(e.segment_materials[t.segment.value_or(0)]);
    if (e.crystal || !material) {
      report("tolerances.material_unsupported", loc + "/node",
             "element '" + e.name + "' has no isotropic material");
      return;
    }
    switch (detail::classify_material(*material)) {
      case detail::MaterialClass::Metal:
        report("tolerances.material_unsupported", loc + "/node",
               "'" + *material + "' is a metal (complex index)");
        break;
      case detail::MaterialClass::RealConst:
        if (kind == ToleranceKind::Abbe) {
          report("tolerances.abbe_on_const", loc + "/kind",
                 "'" + *material + "' has no dispersion: the Abbe number is not defined");
        }
        break;
      case detail::MaterialClass::Other:
        break;
    }
  }

  /// Whether kind, anchor, param and segment fit (ADR 0035, points 2 and 3); `limit` is checked
  /// against the radius for the kind radius.
  void check_item_target(const detail::TargetIndex& index,
                         const ToleranceTarget& t,
                         ToleranceKind kind,
                         double limit,
                         const std::string& loc) {
    if (!check_anchor(index, t, loc)) return;
    if (t.param && kind != ToleranceKind::Param) {
      report("tolerances.target_invalid", loc + "/param", "param only with the kind param");
      return;
    }
    if (t.segment && kind != ToleranceKind::Index && kind != ToleranceKind::Abbe) {
      report("tolerances.target_invalid", loc + "/segment", "segment only with index and abbe");
      return;
    }
    if (t.term && kind != ToleranceKind::Zernike) {
      report("tolerances.target_invalid", loc + "/term", "term only with the kind zernike");
      return;
    }
    const bool row = t.anchor == ToleranceAnchor::Parameter;
    switch (kind) {
      case ToleranceKind::Radius:
      case ToleranceKind::CurvatureRelative:
      case ToleranceKind::Conic: {
        const BaseShape* base = t.anchor == ToleranceAnchor::Surface
                                    ? &index.surface(t.name)->surface->shape.base
                                    : nullptr;
        // The Param that the kind perturbs: the radius (radius, curvature_relative) or the conic
        // of conic and even asphere, the curvature (curvature_relative) or the conic of odd
        // asphere, Q-con and Q-bfs (ADR 0035, addendum #314).
        const Param* radius = nullptr;
        const Param* conic = nullptr;
        if (base != nullptr) {
          if (const auto* c = std::get_if<Conic>(base)) {
            radius = &c->radius;
            conic = &c->conic;
          } else if (const auto* a = std::get_if<EvenAsphere>(base)) {
            radius = &a->radius;
            conic = &a->conic;
          } else if (kind != ToleranceKind::Radius) {
            if (const auto* o = std::get_if<OddAsphere>(base)) {
              radius = &o->curvature;
              conic = &o->conic;
            } else if (const auto* q = std::get_if<QCon>(base)) {
              radius = &q->curvature;
              conic = &q->conic;
            } else if (const auto* r = std::get_if<QBfs>(base)) {
              radius = &r->curvature;
              conic = &r->conic;
            }
          }
        }
        if (radius == nullptr) {
          // The reason names the base type (ADR 0041, point 6); a node or row has none.
          const std::string needs =
              kind == ToleranceKind::Radius
                  ? "needs a surface with a conic or even asphere base"
                  : "needs a surface with a conic, even asphere, odd asphere, Q-con or Q-bfs "
                    "base";
          report(
              "tolerances.target_invalid", loc + "/kind",
              base != nullptr ? needs + " (base type \"" + base_type_name(*base) + "\")" : needs);
          return;
        }
        const Param& p = kind == ToleranceKind::Conic ? *conic : *radius;
        if (p.param) {
          report("tolerances.bound_param", loc,
                 "bound to row '" + *p.param + "': tolerance the row instead");
        } else if (kind == ToleranceKind::Radius && std::isfinite(limit) &&
                   limit >= std::abs(p.value)) {
          report("tolerances.limit_invalid", loc + "/limit",
                 "a radius limit >= |R| allows R' = 0 or a change of sign");
        }
        return;
      }
      case ToleranceKind::Thickness: {
        if (row) {
          report("tolerances.target_invalid", loc + "/kind", "thickness needs a surface or node");
          return;
        }
        const Param& z = anchor_pose(index, t)->position[2];
        if (z.param) {
          report("tolerances.bound_param", loc,
                 "bound to row '" + *z.param + "': tolerance the row instead");
        }
        return;
      }
      case ToleranceKind::Param: {
        if (row) {
          report("tolerances.target_invalid", loc + "/kind", "param needs a surface or node");
          return;
        }
        if (!t.param) {
          report("tolerances.target_invalid", loc, "the kind param needs a param pointer");
          return;
        }
        const std::optional<std::string> anchor = index.anchor_pointer(t);
        if (!anchor) return;  // unreachable: check_anchor found the surface or node
        const Param* p = index.param(*anchor + *t.param);
        if (p == nullptr) {
          report("tolerances.target_invalid", loc + "/param",
                 "'" + *t.param + "' is not a Param of '" + t.name + "'");
        } else if (is_aperture_pointer(*anchor + *t.param)) {
          report("tolerances.target_invalid", loc + "/param",
                 "aperture and obscuration dimensions are not toleranced (ADR 0050)");
        } else if (p->param) {
          report("tolerances.bound_param", loc + "/param",
                 "bound to row '" + *p->param + "': tolerance the row instead");
        }
        return;
      }
      case ToleranceKind::Parameter: {
        if (!row) {
          report("tolerances.target_invalid", loc + "/kind", "parameter needs a parameter row");
          return;
        }
        if (std::holds_alternative<ParameterExpression>(index.row(t.name)->form)) {
          report("tolerances.bound_param", loc + "/parameter",
                 "row '" + t.name + "' is an expression");
        } else if (system_rows_.contains(t.name)) {
          report("tolerances.target_invalid", loc + "/parameter",
                 "the object distance, the object slopes or the system aperture depend on row '" +
                     t.name + "'");
        } else if (aperture_rows_.contains(t.name)) {
          report("tolerances.target_invalid", loc + "/parameter",
                 "an aperture dimension depends on row '" + t.name +
                     "'; apertures are not toleranced (ADR 0050)");
        }
        return;
      }
      case ToleranceKind::Index:
      case ToleranceKind::Abbe:
        check_material(index, t, kind, loc);
        return;
      case ToleranceKind::Zernike: {
        // ADR 0051, point 7: a surface with an aperture (its semi-diameter normalizes the term),
        // the Noll index 2 ... 231 (the piston only shifts).
        if (t.anchor != ToleranceAnchor::Surface) {
          report("tolerances.target_invalid", loc + "/kind", "zernike needs a surface");
          return;
        }
        if (!t.term || *t.term < 2 || *t.term > 231) {
          report("tolerances.target_invalid", loc + (t.term ? "/term" : ""),
                 "zernike needs a Noll index term in [2, 231]");
          return;
        }
        if (!index.surface(t.name)->surface->aperture) {
          report("tolerances.target_invalid", loc + "/surface",
                 "surface '" + t.name +
                     "' has no aperture: the semi-diameter normalizes the Zernike term");
        }
        return;
      }
      default:  // rigid
        if (row) {
          report("tolerances.target_invalid", loc + "/kind",
                 "a position or tilt needs a surface or node");
        }
        return;
    }
  }

  void check_overrides(const detail::TargetIndex& index) {
    std::unordered_set<std::string> classes;
    std::unordered_set<std::string> values;
    std::unordered_set<std::string> pivots;
    const std::vector<ToleranceOverride>& overrides = system_.tolerances.overrides;
    for (std::size_t i = 0; i < overrides.size(); ++i) {
      const std::string loc = idx("/tolerances/overrides", i);
      if (const auto* c = std::get_if<ToleranceClassOverride>(&overrides[i])) {
        ToleranceTarget t;
        t.name = c->node;
        if (check_anchor(index, t, loc) && !classes.insert(c->node).second) {
          report("tolerances.target_invalid", loc, "a second class for node '" + c->node + "'");
        }
        check_tolerance_class(c->tolerance_class, loc + "/class");
      } else if (const auto* v = std::get_if<ToleranceValueOverride>(&overrides[i])) {
        check_limit(v->limit, v->kind, loc + "/limit", on_curvature(index, v->target));
        if (!check_anchor(index, v->target, loc)) continue;
        if (v->target.param || !detail::class_generates(index, v->target, v->kind)) {
          report("tolerances.target_invalid", loc + "/kind",
                 "no class generates '" + std::string(tolerance_kind_name(v->kind)) +
                     "' at this target; use an explicit item");
          continue;
        }
        if (v->kind == ToleranceKind::Index || v->kind == ToleranceKind::Abbe) {
          // Only the segment structure: where the class skips the material (CONST at abbe, no
          // material, a crystal or metal, no Lens or Plate) the value has no effect and is no
          // error (ADR 0035, point 5).
          check_segment(index, v->target, loc);
        } else if (v->target.segment) {
          report("tolerances.target_invalid", loc + "/segment", "segment only with index and abbe");
        }
        if (v->target.term) {
          report("tolerances.target_invalid", loc + "/term", "term only with the kind zernike");
        }
        const std::optional<std::string> anchor = index.anchor_pointer(v->target);
        if (!anchor) continue;  // unreachable: a surface or node, checked above
        const std::string key =
            *anchor + ":" + std::string(tolerance_kind_name(v->kind)) + ":" +
            (v->target.segment ? std::to_string(*v->target.segment) : std::string("-"));
        if (!values.insert(key).second) {
          report("tolerances.target_invalid", loc, "a second single value for this target");
        }
      } else {
        const auto& p = std::get<TolerancePivotOverride>(overrides[i]);
        if (!std::all_of(p.pivot.begin(), p.pivot.end(),
                         [](double x) { return std::isfinite(x); })) {
          report("tolerances.limit_invalid", loc + "/pivot", "pivot must be finite");
        }
        if (!check_anchor(index, p.target, loc)) continue;
        if (p.target.anchor == ToleranceAnchor::Parameter || p.target.param || p.target.segment ||
            p.target.term) {
          report("tolerances.target_invalid", loc, "a pivot belongs to a surface or node");
        } else if (const std::optional<std::string> anchor = index.anchor_pointer(p.target);
                   anchor && !pivots.insert(*anchor).second) {
          report("tolerances.target_invalid", loc, "a second pivot for this target");
        }
      }
    }
  }

  void check_tolerance_id(const std::string& id, const std::string& loc, bool item) {
    if (blank(id)) {
      report("tolerances.id_invalid", loc, "id must not be empty");
    } else if (item && id.starts_with("class:")) {
      report("tolerances.id_invalid", loc, "ids starting with class: are those of class items");
    }
  }

  void check_items(const detail::TargetIndex& index) {
    std::unordered_set<std::string> ids;
    std::unordered_set<std::string> quantities;
    const std::vector<ToleranceItem>& items = system_.tolerances.items;
    for (std::size_t i = 0; i < items.size(); ++i) {
      const ToleranceItem& item = items[i];
      const std::string loc = idx("/tolerances/items", i);
      check_tolerance_id(item.id, loc + "/id", true);
      if (!blank(item.id) && !ids.insert(item.id).second) {
        report("tolerances.id_duplicate", loc + "/id", "duplicate id '" + item.id + "'");
      }
      check_limit(item.limit, item.kind, loc + "/limit", on_curvature(index, item.target));
      check_item_target(index, item.target, item.kind, item.limit, loc);
      if (const std::optional<std::string> q = detail::quantity(index, item.target, item.kind)) {
        if (!quantities.insert(*q).second) {
          report("tolerances.quantity_duplicate", loc, "another item perturbs the same quantity");
        }
      }
    }
  }

  /// Hash collisions over the generated and the explicit ids, in this order (ADR 0035, point
  /// 5; ADR 0036, point 5). Equal ids are id_duplicate (explicit) or node.name_duplicate.
  void check_hashes() {
    std::unordered_map<std::uint64_t, std::string> seen;
    const auto add = [&](const std::string& id, const std::string& loc) {
      const auto [it, inserted] = seen.emplace(tolerance_id_hash(id), id);
      if (!inserted && it->second != id) {
        report("tolerances.id_hash_collision", loc,
               "ids '" + it->second + "' and '" + id + "' have the same FNV-1a hash");
      }
    };
    for (const ClassTolerance& c : class_tolerances(system_).items) {
      if (c.generated()) add(c.id, "/tolerances/class");
    }
    const std::vector<ToleranceItem>& items = system_.tolerances.items;
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (!blank(items[i].id)) add(items[i].id, idx("/tolerances/items", i) + "/id");
    }
  }

  void check_compensators(const detail::TargetIndex& index) {
    const ToleranceSet& t = system_.tolerances;
    std::unordered_set<std::string> targets;
    for (std::size_t i = 0; i < t.compensators.size(); ++i) {
      const Compensator& k = t.compensators[i];
      const std::string loc = idx("/tolerances/compensators", i);
      if (!std::isfinite(k.travel_min) || k.travel_min >= 0.0) {
        report("tolerances.compensator_bounds", loc + "/travel_min",
               "travel_min must be finite and < 0");
      }
      if (!std::isfinite(k.travel_max) || k.travel_max <= 0.0) {
        report("tolerances.compensator_bounds", loc + "/travel_max",
               "travel_max must be finite and > 0");
      }
      if (!check_anchor(index, k.target, loc)) continue;
      std::string key;
      if (k.target.segment || k.target.term) {
        report("tolerances.compensator_target", loc, "a compensator has no segment or term");
        continue;
      }
      if (k.target.anchor == ToleranceAnchor::Parameter) {
        if (k.target.param) {
          report("tolerances.compensator_target", loc + "/param", "a row has no param pointer");
          continue;
        }
        const ParameterForm& form = index.row(k.target.name)->form;
        if (std::holds_alternative<ParameterExpression>(form)) {
          report("tolerances.bound_param", loc + "/parameter",
                 "row '" + k.target.name + "' is an expression");
          continue;
        }
        if (!std::holds_alternative<double>(form)) {
          report("tolerances.compensator_target", loc + "/parameter",
                 "a row with values per configuration is not a compensator");
          continue;
        }
        if (system_rows_.contains(k.target.name)) {
          report("tolerances.compensator_target", loc + "/parameter",
                 "the object distance, the object slopes or the system aperture depend on row '" +
                     k.target.name + "'");
          continue;
        }
        if (aperture_rows_.contains(k.target.name)) {
          report("tolerances.compensator_target", loc + "/parameter",
                 "an aperture dimension depends on row '" + k.target.name +
                     "'; apertures are not toleranced (ADR 0050)");
          continue;
        }
        key = "row:" + k.target.name;
      } else {
        if (!k.target.param) {
          report("tolerances.compensator_target", loc,
                 "a compensator at a surface or node needs a param pointer");
          continue;
        }
        const std::optional<std::string> anchor = index.anchor_pointer(k.target);
        if (!anchor) continue;  // unreachable: check_anchor found the surface or node
        key = *anchor + *k.target.param;
        const Param* p = index.param(key);
        if (p == nullptr) {
          report("tolerances.compensator_target", loc + "/param",
                 "'" + *k.target.param + "' is not a Param of '" + k.target.name + "'");
          continue;
        }
        if (is_aperture_pointer(key)) {
          report("tolerances.compensator_target", loc + "/param",
                 "aperture and obscuration dimensions are not compensators (ADR 0050)");
          continue;
        }
        if (p->param) {
          report("tolerances.bound_param", loc + "/param",
                 "bound to row '" + *p->param + "': use the row as compensator");
          continue;
        }
      }
      if (!targets.insert(key).second) {
        report("tolerances.compensator_target", loc, "a second compensator on the same target");
      }
    }
    if (const std::optional<Optimization>& m = t.compensator_merit) {
      check_merit(*m, "/tolerances/compensator_merit");
    }
    // The addendum #253 to ADR 0035: the effective merit of the compensators is not empty.
    if (!t.compensators.empty()) {
      if (!t.compensator_merit && system_.optimization.empty()) {
        report("tolerances.compensator_merit_missing", "/tolerances/compensators",
               "compensators need a compensator_merit or an optimization with operands");
      } else if (t.compensator_merit && t.compensator_merit->empty()) {
        report("tolerances.compensator_merit_missing", "/tolerances/compensator_merit",
               "the compensator merit has neither operands nor generators");
      }
    }
  }

  void check_criteria() {
    std::unordered_set<std::string> ids;
    const std::vector<Criterion>& criteria = system_.tolerances.criteria;
    for (std::size_t i = 0; i < criteria.size(); ++i) {
      const Criterion& c = criteria[i];
      const std::string loc = idx("/tolerances/criteria", i);
      check_tolerance_id(c.id, loc + "/id", false);
      if (!blank(c.id) && !ids.insert(c.id).second) {
        report("tolerances.id_duplicate", loc + "/id", "duplicate criterion id '" + c.id + "'");
      }
      const std::string op = loc + "/operand";
      std::visit([&](const auto& o) { check_operand(o, op); }, c.operand);
      // By value: GCC 13 takes a reference to the result of std::visit for a dangling temporary.
      const OperandCommon common = std::visit([](const auto& o) { return o.common; }, c.operand);
      if (common.target != 0.0) {
        report("tolerances.criterion_bounds", op + "/target", "a criterion has no target");
      }
      if (common.weight != 1.0) {
        report("tolerances.criterion_bounds", op + "/weight", "a criterion has no weight");
      }
      if (common.constraint) {
        report("tolerances.criterion_bounds", op + "/constraint",
               "a criterion is not a constraint (ADR 0056, point 6)");
      }
      if (!c.min && !c.max && !c.max_change) {
        report("tolerances.criterion_bounds", loc, "a criterion needs min, max or max_change");
      }
      const auto finite = [&](const std::optional<double>& v, const char* key) {
        if (v && !std::isfinite(*v)) {
          report("tolerances.criterion_bounds", loc + "/" + key, "must be finite");
          return false;
        }
        return true;
      };
      if (finite(c.min, "min") && finite(c.max, "max") && c.min && c.max && *c.min > *c.max) {
        report("tolerances.criterion_bounds", loc + "/min", "min > max");
      }
      if (finite(c.max_change, "max_change") && c.max_change && *c.max_change <= 0.0) {
        report("tolerances.criterion_bounds", loc + "/max_change", "max_change must be > 0");
      }
    }
  }

  /// Operands and generators of a merit function at `loc` (as check_optimization).
  void check_merit(const Optimization& o, const std::string& loc) {
    for (std::size_t i = 0; i < o.operands.size(); ++i) {
      const std::string at = idx(loc + "/operands", i);
      std::visit([&](const auto& op) { check_operand(op, at); }, o.operands[i]);
    }
    for (std::size_t i = 0; i < o.generators.size(); ++i) {
      const std::string at = idx(loc + "/generators", i);
      std::visit([&](const auto& g) { check_generator(g, at); }, o.generators[i]);
    }
  }

  // ======================================================== nonsequential =====
  //
  // The section "nonsequential" (ADR 0057, point 9; decisions 13 and 14 on #450).

  void check_nonsequential(const Nonsequential& n) {
    const std::string loc = "/nonsequential";
    if (n.seed > kMaxFileSeed) {
      report("nonsequential.option_invalid", loc + "/seed", "seed must be in [0, 2^53 - 1]");
    }
    if (n.max_depth == 0) {
      report("nonsequential.option_invalid", loc + "/max_depth", "max_depth must be > 0");
    }
    if (!(std::isfinite(n.min_relative_power) && n.min_relative_power >= 0.0)) {
      report("nonsequential.option_invalid", loc + "/min_relative_power",
             "min_relative_power must be finite and >= 0");
    }
    if (!(n.report_min_share >= 0.0 && n.report_min_share <= 1.0)) {
      report("nonsequential.option_invalid", loc + "/report_min_share",
             "report_min_share must be in [0, 1]");
    }
    if (n.scatter_rays == 0) {
      report("nonsequential.option_invalid", loc + "/scatter_rays", "scatter_rays must be > 0");
    }
    if (n.roulette_threshold) {
      const double w = *n.roulette_threshold;
      if (!(std::isfinite(w) && w > 0.0)) {
        report("nonsequential.option_invalid", loc + "/roulette/threshold",
               "the roulette threshold must be finite and > 0");
      } else if (w <= n.min_relative_power) {
        report("nonsequential.roulette_ineffective", loc + "/roulette/threshold",
               "the roulette threshold is at most min_relative_power: roulette never acts");
      }
    }
    std::unordered_map<std::string, std::string> names;
    for (std::size_t i = 0; i < n.sources.size(); ++i) {
      const std::string at = idx(loc + "/sources", i);
      check_nonseq_name(n.sources[i].name, at, names);
      check_source(n.sources[i], at);
    }
    names.clear();
    std::unordered_map<std::string, bool> transparency;  // surface id -> transparent
    for (std::size_t i = 0; i < n.detectors.size(); ++i) {
      const std::string at = idx(loc + "/detectors", i);
      std::visit(
          [&](const auto& d) {
            check_nonseq_name(d.name, at, names);
            check_detector(d, at, transparency);
          },
          n.detectors[i]);
    }
    std::unordered_set<std::string> seen;
    for (std::size_t i = 0; i < n.bodies.size(); ++i) {
      const std::string at = idx(loc + "/bodies", i);
      const std::string& name = n.bodies[i].element;
      check_nonseq_element(
          name, at, seen,
          [](ElementKind k) { return k == ElementKind::Lens || k == ElementKind::Plate; },
          "a lens or plate");
      if (n.bodies[i].volume_scatter) {
        const auto traits = element_traits_.find(name);
        check_volume_scatter(*n.bodies[i].volume_scatter, at + "/volume_scatter");
        if (traits != element_traits_.end() && traits->second.crystal) {
          report("nonsequential.volume_scatter_crystal", at + "/volume_scatter",
                 "a crystal body cannot scatter in its volume");
        } else if (traits != element_traits_.end() && traits->second.sealed) {
          report("nonsequential.volume_scatter_unreachable", at + "/volume_scatter",
                 "all surfaces of the body are absorber or ideal_mirror: no ray gets in");
        }
      }
    }
    seen.clear();
    for (std::size_t i = 0; i < n.stops.size(); ++i) {
      const std::string at = idx(loc + "/stops", i);
      check_nonseq_element(
          n.stops[i].element, at, seen, [](ElementKind k) { return k == ElementKind::Stop; },
          "a stop");
      const double scale = n.stops[i].screen_scale;
      if (!(std::isfinite(scale) && scale > 1.0)) {
        report("nonsequential.screen_scale_invalid", at + "/screen_scale",
               "screen_scale must be finite and > 1");
      }
    }
    names.clear();
    for (std::size_t i = 0; i < n.meshes.size(); ++i) {
      const std::string at = idx(loc + "/meshes", i);
      check_nonseq_name(n.meshes[i].name, at, names);
      check_mesh(n.meshes[i], at);
    }
  }

  /// Volume scattering of a body or mesh (ADR 0062, point 1): mu_s finite and > 0, g in (-1, 1).
  void check_volume_scatter(const VolumeScatter& v, const std::string& at) {
    if (!(std::isfinite(v.mu_s) && v.mu_s > 0.0)) {
      report("nonsequential.volume_scatter_invalid", at + "/mu_s",
             "mu_s must be finite and > 0 (1/mm)");
    }
    const double g = std::get<HenyeyGreenstein>(v.phase).g;
    if (!(std::isfinite(g) && g > -1.0 && g < 1.0)) {
      report("nonsequential.volume_scatter_invalid", at + "/phase/g",
             "g must be finite and in (-1, 1)");
    }
  }

  /// A triangle mesh body (ADR 0061, points 2 and 3).
  void check_mesh(const NonseqMesh& m, const std::string& at) {
    if (m.crystal) {
      // one optic axis per mesh would be new format (ADR 0061, point 2; decision on #460)
      report("nonsequential.mesh_crystal", at + "/material", "a mesh cannot be a uniaxial crystal");
    }
    check_nonseq_pose(m.pose, m.relative_to, at);
    const Interaction& i = m.interaction;
    const bool coated = std::holds_alternative<CoatingRef>(i);
    if (!coated && !std::holds_alternative<Fresnel>(i) && !std::holds_alternative<Absorber>(i) &&
        !std::holds_alternative<IdealMirror>(i)) {
      report("nonsequential.mesh_interaction", at + "/interaction",
             "a mesh interaction is fresnel, absorber, ideal_mirror or coating");
    } else {
      check_interaction(i, at + "/interaction");
    }
    if ((coated || std::holds_alternative<Fresnel>(i)) && !m.material && !m.crystal) {
      report("nonsequential.mesh_material", at + "/material",
             "a mesh with fresnel or coating needs a material");
    }
    if (m.material && m.material->empty()) {
      report("nonsequential.mesh_material", at + "/material", "material must not be empty");
    }
    if (m.scatter) check_scatter(i, *m.scatter, at + "/scatter");
    if (m.volume_scatter) {
      check_volume_scatter(*m.volume_scatter, at + "/volume_scatter");
      if (std::holds_alternative<Absorber>(i) || std::holds_alternative<IdealMirror>(i)) {
        report("nonsequential.volume_scatter_unreachable", at + "/volume_scatter",
               "the mesh is absorber or ideal_mirror: no ray gets in");
      }
    }
    detail::check_mesh(m.nodes, m.triangles,
                       [&](diagnostics::DiagnosticCode code, const std::string& where,
                           const std::string& message) { report(code, at + where, message); });
  }

  /// Largest seed the file keeps exactly (a JSON number is a double, ADR 0035, point 8).
  static constexpr std::uint64_t kMaxFileSeed = (std::uint64_t{1} << 53U) - 1U;
  /// Largest number of start rays per wavelength (ADR 0057, Nachtrag PR 4).
  static constexpr std::uint64_t kMaxSourceRays = std::uint64_t{1} << 40U;

  void check_nonseq_name(const std::string& name,
                         const std::string& at,
                         std::unordered_map<std::string, std::string>& names) {
    if (name.empty()) {
      report("nonsequential.name_empty", at + "/name", "name must not be empty");
      return;
    }
    auto [it, inserted] = names.emplace(name, at);
    if (!inserted) {
      report("nonsequential.name_duplicate", at + "/name",
             "duplicate name '" + name + "' (first at " + it->second + ")");
    }
  }

  /// A pose of the section: plain finite numbers, reference Absolute (decision 14 on #450), and
  /// relative_to a node of the tree.
  void check_nonseq_pose(const Pose& pose,
                         const std::optional<std::string>& relative_to,
                         const std::string& at) {
    const std::string ploc = at + "/pose";
    if (pose.reference != PoseReference::Absolute) {
      report("nonsequential.pose_param", ploc + "/reference",
             "the pose of a source, detector or mesh has no reference; use relative_to");
    }
    const auto check3 = [&](const std::array<Param, 3>& v, const std::string& key) {
      for (std::size_t k = 0; k < 3; ++k) {
        std::string base = ploc;
        base += '/';
        base += key;
        const std::string vloc = idx(base, k);
        if (!v[k].is_plain()) {
          report("nonsequential.pose_param", vloc,
                 "the pose of a source, detector or mesh holds plain numbers only");
        } else {
          check_value(v[k].value, vloc);
        }
      }
    };
    check3(pose.position, "position");
    check3(pose.rotation_deg, "rotation_deg");
    for (std::size_t k = 0; k < 3; ++k) check_value(pose.pivot[k], idx(ploc + "/pivot", k));
    if (relative_to && !node_locations_.contains(*relative_to)) {
      report("nonsequential.relative_to_unknown", at + "/relative_to",
             "no node at '" + *relative_to + "'");
    }
  }

  void check_source_shape(const SourceShape& shape, const std::string& at) {
    const auto bad = [](double v) { return !(std::isfinite(v) && v > 0.0); };
    if (const auto* c = std::get_if<SourceCircle>(&shape)) {
      if (bad(c->radius)) {
        report("nonsequential.shape_invalid", at + "/radius", "radius must be finite and > 0");
      }
      return;
    }
    const auto& r = std::get<SourceRectangle>(shape);
    if (bad(r.half_width_x)) {
      report("nonsequential.shape_invalid", at + "/half_width_x",
             "half_width_x must be finite and > 0");
    }
    if (bad(r.half_width_y)) {
      report("nonsequential.shape_invalid", at + "/half_width_y",
             "half_width_y must be finite and > 0");
    }
  }

  void check_angle(double deg, double max_deg, const std::string& at) {
    if (!(deg > 0.0 && deg <= max_deg)) {
      report("nonsequential.angle_invalid", at,
             "angle must be in (0, " + std::string(max_deg == 90.0 ? "90" : "180") + "] degree");
    }
  }

  void check_source(const NonseqSource& s, const std::string& at) {
    // Shape and angle by kind (ADR 0057, point 6): a point has no shape, a collimated source no
    // angle; collimated and Lambert sources need a shape.
    const bool point = s.kind == SourceKind::Point;
    if (point && s.shape) {
      report("nonsequential.shape_invalid", at + "/shape", "a point source has no shape");
    } else if (!point && !s.shape) {
      report("nonsequential.shape_invalid", at + "/shape", "this source needs a shape");
    } else if (s.shape) {
      check_source_shape(*s.shape, at + "/shape");
    }
    if (s.max_angle_deg) {
      if (s.kind == SourceKind::Collimated) {
        report("nonsequential.angle_invalid", at + "/max_angle_deg",
               "a collimated source has no max_angle_deg");
      } else {
        check_angle(*s.max_angle_deg, point ? 180.0 : 90.0, at + "/max_angle_deg");
      }
    }
    check_nonseq_pose(s.pose, s.relative_to, at);
    if (!(std::isfinite(s.power) && s.power > 0.0)) {
      report("nonsequential.power_invalid", at + "/power", "power must be finite and > 0 W");
    }
    if (s.rays == 0 || s.rays > kMaxSourceRays) {
      report("nonsequential.rays_invalid", at + "/rays", "rays must be in [1, 2^40]");
    }
    std::unordered_set<std::uint16_t> wl;
    for (std::size_t i = 0; i < s.wavelengths.size(); ++i) {
      const std::uint16_t w = s.wavelengths[i];
      if (w >= system_.wavelengths.size()) {
        report("nonsequential.wavelength_invalid", idx(at + "/wavelengths", i),
               "no system wavelength with index " + std::to_string(w));
      } else if (!wl.insert(w).second) {
        report("nonsequential.wavelength_invalid", idx(at + "/wavelengths", i),
               "wavelength index " + std::to_string(w) + " listed twice");
      }
    }
  }

  void check_bins(const std::array<std::uint32_t, 2>& bins, const std::string& at) {
    for (std::size_t k = 0; k < 2; ++k) {
      if (bins[k] == 0) report("nonsequential.bins_invalid", idx(at, k), "must be > 0");
    }
    if (std::uint64_t{bins[0]} * bins[1] > kMaxDetectorCells) {
      report("nonsequential.bins_invalid", at, "at most 2^24 cells per detector");
    }
  }

  void check_detector(const IrradianceDetectorSpec& d,
                      const std::string& at,
                      std::unordered_map<std::string, bool>& transparency) {
    check_bins(d.pixels, at + "/pixels");
    const std::string& id = d.surface.str();
    const auto it = surface_info_.find(id);
    if (it == surface_info_.end()) {
      report("nonsequential.surface_unknown", at + "/surface", "no surface '" + id + "'");
      return;
    }
    if (it->second.kind != ElementKind::Detector) {
      report("nonsequential.detector_kind", at + "/surface",
             "the surface '" + id + "' of an irradiance detector must belong to a detector");
      return;
    }
    if (!it->second.active) {
      report("nonsequential.detector_inactive", at + "/surface",
             "the detector of surface '" + id + "' is inactive");
    }
    const auto [t, inserted] = transparency.emplace(id, d.transparent);
    if (!inserted && t->second != d.transparent) {
      // At the surface: transparent false is the default and not written in the file.
      report("nonsequential.transparent_conflict", at + "/surface",
             "detectors on surface '" + id + "' disagree on transparent");
    }
  }

  void check_detector(const IntensityDetectorSpec& d,
                      const std::string& at,
                      std::unordered_map<std::string, bool>& /*transparency*/) {
    check_bins(d.bins, at + "/bins");
    check_angle(d.theta_max_deg, 180.0, at + "/theta_max_deg");
    check_nonseq_pose(d.pose, d.relative_to, at);
  }

  template <class Allowed>
  void check_nonseq_element(const std::string& name,
                            const std::string& at,
                            std::unordered_set<std::string>& seen,
                            Allowed allowed,
                            const char* what) {
    const auto it = element_kinds_.find(name);
    if (it == element_kinds_.end()) {
      report("nonsequential.element_unknown", at + "/element", "no element '" + name + "'");
    } else if (!allowed(it->second)) {
      report("nonsequential.element_kind", at + "/element",
             "the element '" + name + "' must be " + what);
    }
    if (!seen.insert(name).second) {
      report("nonsequential.element_duplicate", at + "/element",
             "the element '" + name + "' is listed twice");
    }
  }

  const System& system_;
  std::vector<Diagnostic> out_;
  std::unordered_map<std::string, std::string> surface_ids_;
  /// Element kind, aperture and location of each surface id, for aperture.stop (ADR 0039).
  struct SurfaceInfo {
    ElementKind kind = ElementKind::Lens;
    bool has_aperture = false;
    std::string location;
    bool active = true;  ///< effective state of the element (ADR 0049)
  };
  std::unordered_map<std::string, SurfaceInfo> surface_info_;
  std::unordered_set<std::string> phase_surfaces_;  // ids of surfaces with a phase layer
  std::unordered_map<std::string, std::string> node_names_;
  /// JSON pointers of all nodes and surfaces, for nonsequential relative_to (ADR 0057, point 6).
  std::unordered_set<std::string> node_locations_;
  /// Kind of each named element, for nonsequential bodies and stops (ADR 0057, point 9).
  std::unordered_map<std::string, ElementKind> element_kinds_;
  /// What volume_scatter of a body needs to know about its element (ADR 0062, point 1).
  struct ElementTraits {
    bool crystal = false;  ///< uniaxial crystal: error
    bool sealed = false;   ///< all surfaces absorber or ideal_mirror: no ray gets in (warning)
  };
  std::unordered_map<std::string, ElementTraits> element_traits_;
  std::vector<std::pair<std::string, std::string>> scatter_targets_;  ///< (element, pointer)
  /// Location and effective state of each Stop element (ADR 0049, point 3).
  struct StopInfo {
    std::string location;
    bool active = true;
  };
  std::vector<StopInfo> stops_;
  std::unordered_set<std::string> row_names_;      // names of the parameter rows (ADR 0029)
  std::unordered_set<std::string> system_rows_;    // rows of object distance and aperture (#255)
  std::unordered_set<std::string> aperture_rows_;  // rows of aperture dimensions (ADR 0050)
  std::size_t surfaces_seen_ = 0;                  // surfaces before the node in tree order
  bool active_ = true;  // effective state of the node being checked (ADR 0049, point 1)
};

}  // namespace

std::vector<Diagnostic> validate(const System& system) {
  return Validator(system).run();
}

bool has_errors(const std::vector<Diagnostic>& diagnostics) {
  return std::any_of(diagnostics.begin(), diagnostics.end(),
                     [](const Diagnostic& d) { return d.severity == Severity::Error; });
}

std::string to_string(const Diagnostic& diagnostic) {
  std::string text = diagnostic.severity == Severity::Error ? "error " : "warning ";
  if (!diagnostic.code.empty()) text += "[" + diagnostic.code + "] ";
  return text + diagnostic.location + ": " + diagnostic.message;
}

}  // namespace rtt::model
