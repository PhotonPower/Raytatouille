#include "rtt/optim/variables.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

#include "rtt/diagnostics/codes.hpp"
#include "rtt/model/parameters.hpp"
#include "rtt/model/surface.hpp"

namespace rtt::optim {

namespace {

template <class>
inline constexpr bool kUnhandled = false;

/// Largest distance of the aperture boundary from the local axis, mm (Params at their values);
/// none without aperture or for a value that is not finite and > 0.
std::optional<double> rim_radius(const std::optional<model::Aperture>& aperture) {
  if (!aperture) return std::nullopt;
  const double r = std::visit(
      [](const auto& a) -> double {
        using A = std::remove_cvref_t<decltype(a)>;
        if constexpr (std::is_same_v<A, model::CircularAperture>) {
          return a.radius.value;
        } else if constexpr (std::is_same_v<A, model::RectangularAperture>) {
          return std::hypot(a.half_width_x.value, a.half_width_y.value);  // the corner
        } else if constexpr (std::is_same_v<A, model::EllipticalAperture>) {
          return std::max(a.semi_axis_x.value, a.semi_axis_y.value);
        } else if constexpr (std::is_same_v<A, model::RegularPolygonAperture>) {
          return a.circumradius.value;
        } else if constexpr (std::is_same_v<A, model::PolygonAperture>) {
          double m = 0.0;
          for (const auto& v : a.vertices) m = std::max(m, std::hypot(v[0], v[1]));
          return m;
        } else {
          static_assert(kUnhandled<A>, "rim_radius: unhandled aperture");
        }
      },
      *aperture);
  if (!(std::isfinite(r) && r > 0.0)) return std::nullopt;
  return r;
}

/// The scales of a start at 0 (ADR 0030, addendum #493) by the pointer of the Param (as
/// model::for_each_param writes it): 1 mm / r_max^p for the coefficient of r^p of an even
/// asphere, toroid or cylinder (A4, A6, ...: p = 4 + 2 i) and of an odd asphere (A1, A2, ...:
/// p = 1 + i), r_max the rim radius of the aperture of the surface. Normalised coefficients
/// (Zernike, Q-polynomials, XY polynomial, phase layers) are already in mm or rad and keep 1.
class ZeroScales {
 public:
  /// The apertures with the values of configuration 0, bound Params included (the same tree and
  /// pointers); the input as it is if its table has an error (optimize reports it first).
  explicit ZeroScales(const model::System& system) {
    try {
      assembly(model::resolve_parameters(system, 0).root, "/root");
    } catch (const std::invalid_argument&) {
      assembly(system.root, "/root");
    }
  }
  [[nodiscard]] double of(std::string_view pointer) const {
    const auto it = scales_.find(pointer);
    return it == scales_.end() ? 1.0 : it->second;
  }

 private:
  void assembly(const model::Assembly& a, const std::string& loc) {
    for (std::size_t i = 0; i < a.children.size(); ++i) {
      const std::string child = loc + "/children/" + std::to_string(i);
      if (const auto* sub = std::get_if<model::Assembly>(&a.children[i].value)) {
        assembly(*sub, child);
      } else {
        const auto& e = std::get<model::Element>(a.children[i].value);
        for (std::size_t k = 0; k < e.surfaces.size(); ++k) {
          surface(e.surfaces[k], child + "/surfaces/" + std::to_string(k));
        }
      }
    }
  }
  void surface(const model::Surface& s, const std::string& loc) {
    const std::optional<double> r = rim_radius(s.aperture);
    if (!r) return;
    const auto add = [&](const std::vector<model::Param>& coefficients, int first, int step) {
      for (std::size_t i = 0; i < coefficients.size(); ++i) {
        const double p = first + step * static_cast<double>(i);
        const double scale = 1.0 / std::pow(*r, p);
        // a scale beyond the range of double (many terms on a tiny or huge rim) keeps 1
        if (std::isfinite(scale) && scale > 0.0) {
          scales_[loc + "/shape/base/coefficients/" + std::to_string(i)] = scale;
        }
      }
    };
    std::visit(
        [&](const auto& b) {
          using B = std::remove_cvref_t<decltype(b)>;
          if constexpr (std::is_same_v<B, model::EvenAsphere> || std::is_same_v<B, model::Toroid> ||
                        std::is_same_v<B, model::Cylinder>) {
            add(b.coefficients, 4, 2);  // A4, A6, ... of r (of y for toroid and cylinder)
          } else if constexpr (std::is_same_v<B, model::OddAsphere>) {
            add(b.coefficients, 1, 1);  // A1, A2, ...
          } else if constexpr (std::is_same_v<B, model::Plane> || std::is_same_v<B, model::Conic> ||
                               std::is_same_v<B, model::Biconic> ||
                               std::is_same_v<B, model::Axicon> || std::is_same_v<B, model::QCon> ||
                               std::is_same_v<B, model::QBfs>) {
            // no coefficients of r^p; the a_m of Q-con and Q-bfs are in mm over the normalized
            // radius, so their unit is already the scale (s = 1)
          } else {
            static_assert(kUnhandled<B>, "ZeroScales: unhandled base shape");
          }
        },
        s.shape.base);
  }
  std::map<std::string, double, std::less<>> scales_;
};

}  // namespace

std::vector<Variable> collect_variables(const model::System& system) {
  std::vector<Variable> out;
  // Table rows first, in table order (ADR 0030, point 5).
  for (std::size_t i = 0; i < system.parameters.size(); ++i) {
    const model::ParameterRow& row = system.parameters[i];
    if (!row.variable) continue;
    const Bounds bounds{row.min, row.max};
    const std::string base = "/parameters/" + std::to_string(i);
    if (const auto* value = std::get_if<double>(&row.form)) {
      out.push_back({base + "/value", row.name, std::nullopt, std::nullopt, *value, bounds});
    } else if (const auto* values = std::get_if<std::vector<double>>(&row.form)) {
      for (std::size_t k = 0; k < values->size(); ++k) {
        out.push_back({base + "/values/" + std::to_string(k), row.name, k, std::nullopt,
                       (*values)[k], bounds});
      }
    }
    // An expression row is never variable (validate: parameters.variable_expression).
  }
  // Then the model Params, in the order of for_each_param (the order of the edit form); a Param
  // in an inactive node is no variable (ADR 0049, point 4).
  const std::vector<std::string> inactive = model::inactive_nodes(system);
  const ZeroScales zero_scales(system);
  std::size_t index = 0;
  model::for_each_param(system, [&](std::string_view pointer, const model::Param& param) {
    if (param.variable && !param.is_bound() && !model::in_inactive_node(inactive, pointer)) {
      out.push_back({std::string(pointer) + "/value", std::string(), std::nullopt, index,
                     param.value, Bounds{param.min, param.max}, zero_scales.of(pointer)});
    }
    ++index;
  });
  return out;
}

std::vector<model::Diagnostic> inactive_variables(const model::System& system) {
  constexpr diagnostics::DiagnosticCode kCode = "optim.variable_inactive";
  std::vector<model::Diagnostic> out;
  const std::vector<std::string> inactive = model::inactive_nodes(system);
  if (inactive.empty()) return out;
  model::for_each_param(system, [&](std::string_view pointer, const model::Param& param) {
    if (param.variable && !param.is_bound() && model::in_inactive_node(inactive, pointer)) {
      out.push_back({kCode.severity(), std::string(pointer),
                     "the Param is variable but in an inactive node: it is not a variable and "
                     "keeps its value (ADR 0049)",
                     std::string(kCode.str())});
    }
  });
  return out;
}

model::System with_values(const model::System& system,
                          std::span<const Variable> variables,
                          std::span<const double> values) {
  if (variables.size() != values.size()) {
    throw std::invalid_argument("with_values: one value per variable is needed");
  }
  model::System out = system;
  std::vector<std::optional<std::size_t>> by_param;  // Param index -> variable index
  for (std::size_t v = 0; v < variables.size(); ++v) {
    const Variable& var = variables[v];
    if (var.param_index) {
      if (by_param.size() <= *var.param_index) by_param.resize(*var.param_index + 1);
      by_param[*var.param_index] = v;
      continue;
    }
    const std::optional<std::size_t> row = model::find_parameter(out, var.row);
    if (!row) throw std::invalid_argument("with_values: unknown parameter row '" + var.row + "'");
    model::ParameterForm& form = out.parameters[*row].form;
    if (var.configuration) {
      std::get<std::vector<double>>(form).at(*var.configuration) = values[v];
    } else {
      form = values[v];
    }
  }
  if (!by_param.empty()) {
    std::size_t index = 0;
    model::for_each_param(out, [&](std::string_view /*pointer*/, model::Param& param) {
      if (index < by_param.size() && by_param[index]) param.value = values[*by_param[index]];
      ++index;
    });
  }
  return out;
}

}  // namespace rtt::optim
