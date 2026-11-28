#include <nanobind/nanobind.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <filesystem>
#include <iterator>
#include <new>
#include <stdexcept>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include "bindings.hpp"
#include "rtt/diagnostics/codes.hpp"
#include "rtt/io/json_io.hpp"
#include "rtt/io/result_names.hpp"
#include "rtt/model/parameters.hpp"
#include "rtt/model/system.hpp"
#include "rtt/model/validate.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace rtt::py {
namespace {

/// Runs a file operation of rtt-io; I/O failures (std::runtime_error that is not a ParseError)
/// become OSError, ParseError is translated in errors.cpp.
template <typename F>
auto with_os_error(F&& f) {
  try {
    return f();
  } catch (const io::ParseError&) {
    throw;
  } catch (const std::runtime_error& e) {
    PyErr_SetString(PyExc_OSError, e.what());
    throw nb::python_error();
  }
}

}  // namespace

void bind_model(nb::module_& m) {
  // Names from rtt/io/result_names.hpp, shared with the C++ result writer (ADR 0052).
  nb::enum_<model::Severity>(m, "Severity", "Severity of a Diagnostic.")
      .value(io::result_name(model::Severity::Error).data(), model::Severity::Error)
      .value(io::result_name(model::Severity::Warning).data(), model::Severity::Warning);

  nb::class_<model::Diagnostic>(m, "Diagnostic", "Result of a semantic check of a System.")
      .def_ro("severity", &model::Diagnostic::severity)
      .def_ro("code", &model::Diagnostic::code,
              "Stable code, e.g. \"material.unknown\" (docs/diagnostics.md, ADR 0022).")
      .def_ro("location", &model::Diagnostic::location,
              "JSON pointer into the system file, e.g. \"/root/children/0\".")
      .def_ro("message", &model::Diagnostic::message)
      .def("__str__", [](const model::Diagnostic& d) { return model::to_string(d); })
      .def("__repr__",
           [](const model::Diagnostic& d) { return "Diagnostic(" + model::to_string(d) + ")"; });

  m.def(
      "diagnostic_codes",
      [] {
        std::vector<std::tuple<std::string, model::Severity, std::string, std::string>> codes;
        codes.reserve(std::size(diagnostics::kCodes));
        for (const diagnostics::CodeInfo& info : diagnostics::kCodes) {
          codes.emplace_back(std::string(info.code), info.severity, std::string(info.producer),
                             std::string(info.summary));
        }
        return codes;
      },
      "Registry of the diagnostic codes as (code, severity, producer, summary), sorted by code "
      "(use raytatouille.diagnostics.CODES).");

  nb::class_<model::Environment>(m, "Environment", "Surroundings of the system.")
      .def(nb::init<>())
      .def_rw("temperature_c", &model::Environment::temperature_c, "Temperature in degC.")
      .def_rw("pressure_atm", &model::Environment::pressure_atm, "Air pressure in atm.")
      .def_rw("medium", &model::Environment::medium,
              "Material reference of the surrounding medium, e.g. \"AIR\" or \"VACUUM\".")
      .def("__eq__", &equal<model::Environment>, "other"_a)
      .attr("__hash__") = nb::none();  // mutable with value equality: not hashable

  nb::class_<model::Field>(
      m, "Field",
      "Field value: degree for field angles, mm for object and paraxial image heights (the "
      "system's field type decides).")
      .def(
          "__init__",
          [](model::Field* f, double x, double y, double weight) {
            new (f) model::Field{x, y, weight};
          },
          "x"_a = 0.0, "y"_a = 0.0, "weight"_a = 1.0)
      .def_rw("x", &model::Field::x)
      .def_rw("y", &model::Field::y)
      .def_rw("weight", &model::Field::weight, "Field weight, dimensionless.")
      .def("__eq__", &equal<model::Field>, "other"_a)
      .def("__repr__",
           [](const model::Field& f) {
             return nb::str("Field(x={!r}, y={!r}, weight={!r})").format(f.x, f.y, f.weight);
           })
      .attr("__hash__") = nb::none();  // mutable with value equality: not hashable

  nb::class_<model::Wavelength>(m, "Wavelength", "One system wavelength (read-only copy).")
      .def_ro("um", &model::Wavelength::um, "Vacuum wavelength in um.")
      .def_ro("weight", &model::Wavelength::weight, "Weight, dimensionless.")
      .def_ro("reference", &model::Wavelength::reference,
              "True for the reference wavelength (exactly one per system).")
      .def("__eq__", &equal<model::Wavelength>, "other"_a)
      .def("__hash__", [](const model::Wavelength& w) {
        // Read-only, so hashable by value, consistent with __eq__ (ADR 0024).
        return nb::hash(nb::make_tuple(w.um, w.weight, w.reference));
      });

  bind_model_tree(m);  // the tree types are needed by the properties of System

  nb::class_<model::System>(
      m, "System",
      "Optical system as described by a system file (*.rtt.json). The whole tree is readable "
      "as immutable copies (raytatouille.model); only the name and the environment can be "
      "changed from Python.")
      .def(nb::init<>())
      .def_rw("name", &model::System::name)
      .def_ro("schema_version", &model::System::schema_version,
              "File format version of the model, e.g. \"0.4.0\".")
      .def_rw("environment", &model::System::environment,
              "Surroundings; changes act on this System.")
      .def_prop_ro(
          "wavelengths", [](const model::System& s) { return s.wavelengths; },
          "System wavelengths in model order (copies).")
      .def_prop_ro(
          "object_space", [](const model::System& s) { return s.object; },
          "Position of the object (copy; file key \"object\").")
      .def_prop_ro(
          "aperture", [](const model::System& s) { return s.aperture; }, "System aperture (copy).")
      .def_prop_ro(
          "fields", [](const model::System& s) { return s.fields; }, "Field points (copy).")
      .def_prop_ro(
          "root", [](const model::System& s) { return s.root; },
          "Root assembly of the element tree (copy). Each access copies the whole tree; keep "
          "the result in a variable instead of reading it again in a loop.")
      .def_prop_ro(
          "paths", [](const model::System& s) { return s.paths; }, "Ray paths in order (copies).")
      .def_prop_ro(
          "configurations", [](const model::System& s) { return s.configurations; },
          "Configurations (copies, ADR 0029); empty for only the nominal configuration.")
      .def_prop_ro(
          "parameters", [](const model::System& s) { return s.parameters; },
          "Rows of the parameter table in evaluation order (copies, ADR 0029).")
      .def_prop_ro(
          "optimization", [](const model::System& s) { return s.optimization; },
          "The merit function (copy, ADR 0030): operands and generators; both empty without "
          "one.")
      .def_prop_ro(
          "tolerances", [](const model::System& s) { return s.tolerances; },
          "The tolerance set (copy, ADR 0035): class, overrides, items, compensators, "
          "criteria; empty without one.")
      .def_prop_ro(
          "nonsequential", [](const model::System& s) { return s.nonsequential; },
          "Sources, detectors and options of the non-sequential tracer (copy, schema 0.14, "
          "ADR 0057, point 9); None without the section.")
      // Pickling (#336), e.g. for multiprocessing: the canonical file form, which reads back to
      // an equal System (the round trip of rtt-io, test_roundtrip.cpp).
      .def(
          "__getstate__", [](const model::System& s) { return io::to_json(s); },
          "The canonical file text (as to_json()) for pickle, protocol 2 or higher; copy.copy and "
          "copy.deepcopy go through it too.")
      .def(
          "__setstate__",
          [](model::System& s, const std::string& text) {
            new (&s) model::System(io::parse_system(text));
          },
          "state"_a,
          "Restores a pickled System from its file text. A state of a newer schema version than "
          "this library reads raises ParseError.")
      .def("to_dict", &edit_dict, nb::sig("def to_dict(self) -> dict[str, typing.Any]"),
           "The edit form (ADR 0024) as Python objects: the system file with every value written "
           "(defaults included) and every Param as {\"value\": ..., \"variable\": ...}, keys in "
           "file order. Commands of raytatouille.Editor and raytatouille.apply_patch address it "
           "with JSON pointers.")
      .def("json_at", &json_at, "pointer"_a,
           nb::sig("def json_at(self, pointer: str) -> typing.Any"),
           "The value at a JSON pointer (RFC 6901) in the edit form, e.g. "
           "\"/root/children/1/surfaces/0/shape/base/radius\".\n\nRaises KeyError if there is "
           "no value there and ValueError for an invalid pointer or array index.")
      .def("locate_surface", &locate_surface, "id"_a,
           "Current JSON pointer of the surface with this id, e.g. "
           "\"/root/children/1/surfaces/0\"; None if there is none. A stable anchor for "
           "references that outlive structural changes (ADR 0024 point 2).")
      .def("locate_node", &locate_node, "name"_a,
           "Current JSON pointer of the assembly or element with this name; None if there is "
           "none. Node names and surface ids are separate name spaces.")
      .def("locate_path", &locate_path, "name"_a,
           "Current JSON pointer of the path with this name, e.g. \"/paths/0\"; None if there "
           "is none.")
      .def(
          "locate_parameter",
          [](const model::System& s, std::string_view name) -> std::optional<std::string> {
            if (const auto i = model::find_parameter(s, name)) {
              return "/parameters/" + std::to_string(*i);
            }
            return std::nullopt;
          },
          "name"_a,
          "Current JSON pointer of the parameter row with this name, e.g. \"/parameters/1\"; "
          "None if there is none (ADR 0029: row names are stable anchors).")
      .def(
          "resolved",
          [](const model::System& s, const std::variant<std::size_t, std::string>& configuration) {
            std::size_t k = 0;
            if (const auto* name = std::get_if<std::string>(&configuration)) {
              const auto found = model::find_configuration(s, *name);
              if (!found) throw std::invalid_argument("no configuration '" + *name + "'");
              k = *found;
            } else {
              k = std::get<std::size_t>(configuration);
            }
            return model::resolve_parameters(s, k);
          },
          "configuration"_a = std::variant<std::size_t, std::string>{std::size_t{0}},
          "The System of one configuration (index or name; ADR 0029, point 3): a copy in which "
          "every Param bound to a row of the parameter table has the row's value in that "
          "configuration as a plain value. The table and the configurations stay; saved, it is "
          "a file with fixed numbers.\n\nRaises ValueError for an unknown configuration or an "
          "error of the table (the diagnostic of validate in the message).")
      .def("to_json", &io::to_json,
           "Canonical JSON text (2-space indent, LF, trailing newline, defaults omitted).")
      .def_static(
          "from_json",
          [](std::string_view text) {
            std::vector<model::Diagnostic> warnings;
            model::System s = io::parse_system(text, warnings);
            warn(warnings);
            return s;
          },
          "text"_a,
          "Parses a system from JSON text. A file of an older schema version is migrated; what "
          "the migration drops (the pickups of a file before 0.4) is issued as "
          "RaytatouilleWarning with code io.pickup_dropped and the pointer into the text.\n\n"
          "Raises ParseError for structural errors.")
      .def(
          "save",
          [](const model::System& s, const std::filesystem::path& file) {
            with_os_error([&] {
              io::save_system(s, file);
              return 0;
            });
          },
          "file"_a, "Writes the canonical JSON text to `file`.\n\nRaises OSError on failure.")
      .def("__eq__", &equal<model::System>, "other"_a)
      .attr("__hash__") = nb::none();  // mutable with value equality: not hashable

  m.def(
      "load",
      [](const std::filesystem::path& file) {
        std::vector<model::Diagnostic> warnings;
        model::System s = with_os_error([&] { return io::load_system(file, warnings); });
        warn(warnings);
        return s;
      },
      "file"_a,
      "Reads a system file (*.rtt.json). A file of an older schema version is migrated; what the "
      "migration drops (the pickups of a file before 0.4) is issued as RaytatouilleWarning with "
      "code io.pickup_dropped and the pointer into the file.\n\nRaises ParseError for "
      "structural errors and OSError if the file cannot be read.");
  m.def(
      "save",
      [](const model::System& s, const std::filesystem::path& file) {
        with_os_error([&] {
          io::save_system(s, file);
          return 0;
        });
      },
      "system"_a, "file"_a,
      "Writes the canonical JSON text of `system` to `file`.\n\nRaises OSError on failure.");
  m.def("validate", &model::validate, "system"_a,
        "Runs all semantic checks and returns the diagnostics (errors and warnings); an empty "
        "list means the model is consistent. Does not raise for an inconsistent model.");
}

}  // namespace rtt::py
