#pragma once

/// @file system.hpp
/// Root of the optical model. Pure data, no tracing logic.

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "rtt/model/element.hpp"
#include "rtt/model/nonsequential.hpp"
#include "rtt/model/optimization.hpp"
#include "rtt/model/param.hpp"
#include "rtt/model/path.hpp"
#include "rtt/model/tolerance.hpp"

namespace rtt::model {

/// Version of the file format written by this library. rtt-io also reads 0.1 to 0.13 files and
/// migrates them (0.2: per-segment materials of Lens and Plate, ADR 0017; 0.3: orders at every
/// event without "diffract", diffraction efficiency, crystals and optic axis, ADR 0025/0026; 0.4:
/// Pose.reference and Pose.order, ADR 0028; parameter table, configurations and bounds, pickup
/// dropped, ADR 0029; merit function, ADR 0030; 0.5: ideal lenses, ADR 0031; 0.6: tolerance
/// set, ADR 0035; 0.7: medium of the object space, ADR 0037; 0.8: reference of the object
/// distance, ADR 0038, the stop on a surface, ADR 0039, and the reading of object_na, ADR 0040;
/// 0.9: the base shapes biconic, toroid and cylinder, ADR 0042, and odd_asphere, axicon, qcon
/// and qbfs, ADR 0043; 0.10: the flag active of assemblies and elements, ADR 0049; 0.11: aperture
/// dimensions as Param, ADR 0050; 0.12: the tilt of the object plane object.slope, ADR 0055;
/// 0.13: exact constraints of the merit function, ADR 0056; 0.14: the section nonsequential,
/// ADR 0057; 0.15: the phase layer chirped_grating, ADR 0058; 0.16: surface scattering, ADR 0060;
/// 0.17: triangle mesh bodies nonsequential.meshes, ADR 0061; 0.18: volume scattering
/// volume_scatter of non-sequential bodies and meshes, ADR 0062).
inline constexpr std::string_view kSchemaVersion = "0.18.0";

struct Wavelength {
  double um = 0.0;  ///< vacuum wavelength in micrometre
  double weight = 1.0;
  bool reference = false;  ///< exactly one wavelength is the reference
  bool operator==(const Wavelength&) const = default;
};

enum class FieldType : std::uint8_t { AngleDeg, ObjectHeight, ParaxialImageHeight };

struct Field {
  double x = 0.0;  ///< degree or mm depending on FieldType
  double y = 0.0;
  double weight = 1.0;
  bool operator==(const Field&) const = default;
};

struct FieldSet {
  FieldType type = FieldType::AngleDeg;
  std::vector<Field> points;
  bool operator==(const FieldSet&) const = default;
};

/// What SystemAperture::value means.
enum class SystemApertureType : std::uint8_t {
  EntrancePupilDiameter,  ///< mm
  /// Dimensionless F-number at infinite conjugates: EPD = |EFL| / F#, also for a finite object.
  ImageSpaceFNumber,
  /// Object-space numerical aperture NA, dimensionless, finite objects only, read paraxially:
  /// the paraxial marginal slope from the axial object point is u = NA / n, n the refractive
  /// index of object space (first_order, ray aiming of object-space telecentric systems). With
  /// paraxial aiming the marginal ray has tan U = NA / n; with real aiming it hits the paraxial
  /// stop edge R_s, and its tan U differs from NA / n by the pupil aberration.
  /// Greivenkamp, OPTI-502, Sec. 9, p. 9-34:
  /// NA = n sin U ≈ n u; a real marginal ray with n sin U = NA differs for a large NA
  /// (docs/quellen.md). With an object-space telecentric system only ObjectSpaceNA and
  /// StopSize define the bundle. SystemAperture::reading = Real reads it as n sin U = NA for the
  /// aiming instead (ADR 0040); the paraxial quantities keep u = NA / n.
  ObjectSpaceNA,
  StopSize,  ///< use the stop aperture as defined; the value is not used
};

/// How an ObjectSpaceNA is read for the aiming (schema 0.8, ADR 0040).
enum class ApertureReading : std::uint8_t {
  /// u = NA / n, the paraxial marginal slope (first_order and the aiming; the default).
  Paraxial,
  /// n_ref sin U = NA for the real marginal ray from the axial object point in the meridional
  /// plane at the reference wavelength, n_ref the index of object space there; only the aiming
  /// changes (ADR 0040, points 2 to 5), first_order keeps u = NA / n.
  Real,
};

struct SystemAperture {
  SystemApertureType type = SystemApertureType::EntrancePupilDiameter;
  Param value;
  /// Stop on a surface (schema 0.8, ADR 0039): the aperture of this surface of a lens, mirror,
  /// plate or thin element is the system stop; none: the Stop element, if any. A system has
  /// either a Stop element or this (validate: stop.multiple, stop.surface_kind).
  std::optional<SurfaceId> stop = std::nullopt;
  /// Reading of an ObjectSpaceNA (ADR 0040); Real only for that type (validate:
  /// aperture.reading_not_na).
  ApertureReading reading = ApertureReading::Paraxial;
  bool operator==(const SystemAperture&) const = default;
};

struct ObjectSpace {
  bool at_infinity = true;
  /// mm from the object along -z to the global origin, or to `reference`; used if !at_infinity
  Param distance;
  /// Medium of the object space (schema 0.7, ADR 0037): the medium in which the rays of a finite
  /// object start, as a material reference "CATALOG:NAME" like Environment::medium. None: the
  /// environment. Only for a finite object (validate: object.medium_infinite).
  std::optional<std::string> medium = std::nullopt;
  /// Reference of the distance (schema 0.8, ADR 0038): none, the global origin; or a surface, then
  /// the object lies `distance` in front of the nominal vertex of that surface along -z (only
  /// the vertex z counts). Only for a finite object (validate: object.reference_at_infinity).
  std::optional<SurfaceId> reference = std::nullopt;
  /// Tilt of the object plane (schema 0.12, ADR 0055): slopes sx = dz/dx and sy = dz/dy,
  /// dimensionless. The object plane is z = z_obj + sx x + sy y through the axial object point, as
  /// the surface type "Tilted" of OpticStudio (z = x tan(theta_x) + y tan(theta_y)); an object
  /// height (x, y) lies at that z. Only for a finite object (validate: object.slope_infinite).
  std::array<Param, 2> slope{};
  bool operator==(const ObjectSpace&) const = default;
};

struct Environment {
  double temperature_c = 20.0;
  double pressure_atm = 1.0;
  std::string medium = "AIR";
  bool operator==(const Environment&) const = default;
};

/// A configuration: one column of the parameter table (ADR 0029, point 5).
struct Configuration {
  std::string name;  ///< not empty, not only white space, unique
  bool operator==(const Configuration&) const = default;
};

/// Expression of a derived row of the parameter table (ADR 0029, point 2); evaluated from #164.
struct ParameterExpression {
  std::string text;
  bool operator==(const ParameterExpression&) const = default;
};

/// The three forms of a row (ADR 0029, point 1): one value for all configurations, one value per
/// configuration (in the order of System::configurations), or an expression of earlier rows.
using ParameterForm = std::variant<double, std::vector<double>, ParameterExpression>;

/// Row of the parameter table (ADR 0029). The unit is that of the Params bound to it.
struct ParameterRow {
  std::string name;  ///< [A-Za-z_][A-Za-z0-9_]*, unique, case-sensitive
  ParameterForm form = 0.0;
  /// True if the optimizer may change it: one unknown for a value, one per configuration for
  /// values; never for an expression (validate: parameters.variable_expression).
  bool variable = false;
  /// Bounds for the optimizer, independent rows only (unit of the row).
  std::optional<double> min;
  std::optional<double> max;
  bool operator==(const ParameterRow&) const = default;
};

struct System {
  std::string schema_version{kSchemaVersion};
  std::string name;
  Environment environment;
  ObjectSpace object;
  std::vector<Wavelength> wavelengths;
  SystemAperture aperture;
  FieldSet fields;
  Assembly root;
  std::vector<Path> paths;
  /// Configurations (ADR 0029); empty means only the nominal configuration (index 0, no name).
  std::vector<Configuration> configurations;
  /// Parameter table in file order (ADR 0029); a row may only use rows before it.
  std::vector<ParameterRow> parameters;
  /// Merit function (ADR 0030, section "optimization"); empty: none.
  Optimization optimization;
  /// Tolerance set (ADR 0035, section "tolerances"); empty: none.
  ToleranceSet tolerances;
  /// Sources, detectors and options of the non-sequential tracer (ADR 0057, point 9, section
  /// "nonsequential"); none: no section.
  std::optional<Nonsequential> nonsequential;
  bool operator==(const System&) const = default;
};

}  // namespace rtt::model
