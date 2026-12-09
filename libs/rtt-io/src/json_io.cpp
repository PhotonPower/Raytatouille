#include "rtt/io/json_io.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "json_format.hpp"
#include "json_tree.hpp"
#include "rtt/diagnostics/codes.hpp"
#include "rtt/json/strict.hpp"

namespace rtt::io {

namespace {

using Json = nlohmann::json;
using OJson = nlohmann::ordered_json;
using namespace rtt::model;

/// Dependent false for the static_assert over the shape alternatives (ADR 0041, point 6: every
/// base and term type has its own branch).
template <class>
inline constexpr bool kUnhandledShape = false;

// ===================================================================== tables =====

template <class E>
using EnumTable = std::initializer_list<std::pair<std::string_view, E>>;

const EnumTable<ElementKind> kElementKinds = {
    {"lens", ElementKind::Lens},   {"mirror", ElementKind::Mirror},
    {"plate", ElementKind::Plate}, {"thin_element", ElementKind::ThinElement},
    {"stop", ElementKind::Stop},   {"detector", ElementKind::Detector},
};

const EnumTable<EventKind> kEventKinds = {
    {"refract", EventKind::Refract},
    {"reflect", EventKind::Reflect},
    {"transmit", EventKind::Transmit},
    {"ordinary", EventKind::Ordinary},
    {"extraordinary", EventKind::Extraordinary},
};

const EnumTable<FieldType> kFieldTypes = {
    {"angle_deg", FieldType::AngleDeg},
    {"object_height", FieldType::ObjectHeight},
    {"paraxial_image_height", FieldType::ParaxialImageHeight},
};

const EnumTable<SystemApertureType> kApertureTypes = {
    {"epd", SystemApertureType::EntrancePupilDiameter},
    {"image_fnumber", SystemApertureType::ImageSpaceFNumber},
    {"object_na", SystemApertureType::ObjectSpaceNA},
    {"stop_size", SystemApertureType::StopSize},
};

const EnumTable<ApertureReading> kApertureReadings = {
    {"paraxial", ApertureReading::Paraxial},
    {"real", ApertureReading::Real},
};

const EnumTable<PoseReference> kPoseReferences = {
    {"absolute", PoseReference::Absolute},
    {"relative_to_preceding", PoseReference::RelativeToPreceding},
    {"relative_to_sibling", PoseReference::RelativeToSibling},
};

const EnumTable<PoseOrder> kPoseOrders = {
    {"translate_first", PoseOrder::TranslateFirst},
    {"rotate_first", PoseOrder::RotateFirst},
};

/// Operand types of the paraxial quantities (ADR 0030, point 3).
const EnumTable<FirstOrderQuantity> kFirstOrderTypes = {
    {"efl", FirstOrderQuantity::Efl},
    {"bfl", FirstOrderQuantity::Bfl},
    {"image_fnumber", FirstOrderQuantity::ImageFNumber},
    {"magnification", FirstOrderQuantity::Magnification},
};

const EnumTable<ConstraintKind> kConstraintKinds = {
    {"equal", ConstraintKind::Equal},
};

const EnumTable<SpotReference> kSpotReferences = {
    {"centroid", SpotReference::Centroid},
    {"chief", SpotReference::Chief},
};

/// Tolerance kinds (ADR 0035, point 2), in the order of the table there.
const EnumTable<ToleranceKind> kToleranceKinds = {
    {"radius", ToleranceKind::Radius},
    {"curvature_relative", ToleranceKind::CurvatureRelative},
    {"conic", ToleranceKind::Conic},
    {"thickness", ToleranceKind::Thickness},
    {"param", ToleranceKind::Param},
    {"parameter", ToleranceKind::Parameter},
    {"decenter_x", ToleranceKind::DecenterX},
    {"decenter_y", ToleranceKind::DecenterY},
    {"shift_z", ToleranceKind::ShiftZ},
    {"tilt_x_deg", ToleranceKind::TiltXDeg},
    {"tilt_y_deg", ToleranceKind::TiltYDeg},
    {"tilt_z_deg", ToleranceKind::TiltZDeg},
    {"index", ToleranceKind::Index},
    {"abbe", ToleranceKind::Abbe},
    {"zernike", ToleranceKind::Zernike},
};

const EnumTable<ToleranceDistribution> kToleranceDistributions = {
    {"normal", ToleranceDistribution::Normal},
    {"uniform", ToleranceDistribution::Uniform},
    {"endpoint", ToleranceDistribution::Endpoint},
};

const EnumTable<ToleranceClass> kToleranceClasses = {
    {"none", ToleranceClass::None},
    {"coarse", ToleranceClass::Coarse},
    {"normal", ToleranceClass::Normal},
    {"precise", ToleranceClass::Precise},
};

/// File keys of the anchors (ADR 0035, point 2).
const EnumTable<ToleranceAnchor> kToleranceAnchors = {
    {"surface", ToleranceAnchor::Surface},
    {"node", ToleranceAnchor::Node},
    {"parameter", ToleranceAnchor::Parameter},
};

template <class E>
std::string_view enum_name(E value, const EnumTable<E>& table) {
  for (const auto& [name, v] : table) {
    if (v == value) return name;
  }
  return "?";
}

// ===================================================================== reader =====

/// Location of the value being read, as a JSON pointer.
class Ctx {
 public:
  Ctx() = default;
  explicit Ctx(std::string pointer) : pointer_(std::move(pointer)) {}
  /// The key as a reference token: "~" and "/" are masked (RFC 6901, Sec. 3).
  [[nodiscard]] Ctx at(std::string_view key) const {
    return Ctx(pointer_ + "/" + rtt::json::pointer_token(key));
  }
  [[nodiscard]] Ctx at(std::size_t i) const { return Ctx(pointer_ + "/" + std::to_string(i)); }
  [[noreturn]] void fail(const std::string& message) const { throw ParseError(pointer_, message); }
  [[nodiscard]] const std::string& pointer() const noexcept { return pointer_; }

 private:
  std::string pointer_;
};

std::string_view type_name(const Json& j) {
  return j.type_name();
}

/// Checks that `j` is an object containing only allowed keys.
void expect_object(const Json& j, const Ctx& c, std::initializer_list<std::string_view> allowed) {
  if (!j.is_object()) c.fail("expected an object, got " + std::string(type_name(j)));
  for (const auto& item : j.items()) {
    bool ok = false;
    for (const std::string_view key : allowed) ok = ok || item.key() == key;
    if (!ok) c.at(item.key()).fail("unknown key '" + item.key() + "'");
  }
}

const Json* find(const Json& j, std::string_view key) {
  const auto it = j.find(std::string(key));
  return it == j.end() ? nullptr : &*it;
}

const Json& require(const Json& j, std::string_view key, const Ctx& c) {
  const Json* v = find(j, key);
  if (v == nullptr) c.fail("missing required key '" + std::string(key) + "'");
  return *v;
}

double read_number(const Json& j, const Ctx& c) {
  if (!j.is_number()) c.fail("expected a number, got " + std::string(type_name(j)));
  return j.get<double>();
}

int read_int(const Json& j, const Ctx& c) {
  if (!j.is_number_integer()) c.fail("expected an integer, got " + std::string(type_name(j)));
  // Strict (ADR 0008): a value outside int is an error, not cut off by get<int>() (#35).
  constexpr auto kMin = std::numeric_limits<int>::min();
  constexpr auto kMax = std::numeric_limits<int>::max();
  const bool in_range = j.is_number_unsigned()
                            ? j.get<std::uint64_t>() <= static_cast<std::uint64_t>(kMax)
                            : j.get<std::int64_t>() >= kMin && j.get<std::int64_t>() <= kMax;
  if (!in_range) {
    c.fail("integer " + j.dump() + " out of range (" + std::to_string(kMin) + " ... " +
           std::to_string(kMax) + ")");
  }
  return j.get<int>();
}

bool read_bool(const Json& j, const Ctx& c) {
  if (!j.is_boolean()) c.fail("expected true or false, got " + std::string(type_name(j)));
  return j.get<bool>();
}

std::string read_string(const Json& j, const Ctx& c) {
  if (!j.is_string()) c.fail("expected a string, got " + std::string(type_name(j)));
  return j.get<std::string>();
}

/// Checks that `j` is an array (a check without return value, so that no reference to the
/// parameter is handed back; the callers keep using `j`).
void expect_array(const Json& j, const Ctx& c) {
  if (!j.is_array()) c.fail("expected an array, got " + std::string(type_name(j)));
}

/// Required key whose value must be an array.
const Json& require_array(const Json& j, std::string_view key, const Ctx& c) {
  const Json& v = require(j, key, c);
  if (!v.is_array()) c.at(key).fail("expected an array, got " + std::string(type_name(v)));
  return v;
}

template <class E>
E read_enum(const Json& j, const Ctx& c, const EnumTable<E>& table) {
  const std::string s = read_string(j, c);
  for (const auto& [name, v] : table) {
    if (name == s) return v;
  }
  std::string allowed;
  for (const auto& entry : table) {
    allowed += (allowed.empty() ? "" : ", ") + std::string(entry.first);
  }
  c.fail("unknown value '" + s + "', expected one of: " + allowed);
}

/// Param (ADR 0029, point 3): a plain number, {"value": n, "variable": b, "min": n, "max": n}
/// (only value required) or a reference {"param": "NAME"} without anything else.
Param read_param(const Json& j, const Ctx& c) {
  if (j.is_number()) return Param(j.get<double>());
  if (!j.is_object()) c.fail("expected a number or a parameter object");
  if (const Json* name = find(j, "param")) {
    expect_object(j, c, {"param"});
    return Param::bound(read_string(*name, c.at("param")));
  }
  expect_object(j, c, {"value", "variable", "min", "max"});
  Param p(read_number(require(j, "value", c), c.at("value")));
  if (const Json* v = find(j, "variable")) p.variable = read_bool(*v, c.at("variable"));
  if (const Json* v = find(j, "min")) p.min = read_number(*v, c.at("min"));
  if (const Json* v = find(j, "max")) p.max = read_number(*v, c.at("max"));
  return p;
}

std::vector<Param> read_param_list(const Json& j, const Ctx& c) {
  std::vector<Param> out;
  expect_array(j, c);
  const Json& a = j;
  out.reserve(a.size());
  for (std::size_t i = 0; i < a.size(); ++i) out.push_back(read_param(a[i], c.at(i)));
  return out;
}

std::array<Param, 3> read_param3(const Json& j, const Ctx& c) {
  expect_array(j, c);
  const Json& a = j;
  if (a.size() != 3) c.fail("expected exactly 3 values");
  return {read_param(a[0], c.at(0)), read_param(a[1], c.at(1)), read_param(a[2], c.at(2))};
}

std::array<Param, 2> read_param2(const Json& j, const Ctx& c) {
  expect_array(j, c);
  const Json& a = j;
  if (a.size() != 2) c.fail("expected exactly 2 values");
  return {read_param(a[0], c.at(0)), read_param(a[1], c.at(1))};
}

std::array<double, 3> read_vec3(const Json& j, const Ctx& c) {
  expect_array(j, c);
  const Json& a = j;
  if (a.size() != 3) c.fail("expected exactly 3 numbers");
  return {read_number(a[0], c.at(0)), read_number(a[1], c.at(1)), read_number(a[2], c.at(2))};
}

template <class T, class F>
void read_opt(const Json& j, std::string_view key, const Ctx& c, T& target, F reader) {
  if (const Json* v = find(j, key)) target = reader(*v, c.at(key));
}

Pose read_pose(const Json& j, const Ctx& c) {
  expect_object(j, c, {"reference", "order", "position", "rotation_deg", "pivot"});
  Pose p;
  if (const Json* r = find(j, "reference")) {
    p.reference = read_enum(*r, c.at("reference"), kPoseReferences);
  }
  if (const Json* o = find(j, "order")) p.order = read_enum(*o, c.at("order"), kPoseOrders);
  read_opt(j, "position", c, p.position, read_param3);
  read_opt(j, "rotation_deg", c, p.rotation_deg, read_param3);
  read_opt(j, "pivot", c, p.pivot, read_vec3);
  return p;
}

std::string read_type(const Json& j, const Ctx& c) {
  if (!j.is_object()) c.fail("expected an object, got " + std::string(type_name(j)));
  return read_string(require(j, "type", c), c.at("type"));
}

BaseShape read_base_shape(const Json& j, const Ctx& c) {
  const std::string type = read_type(j, c);
  if (type == "plane") {
    expect_object(j, c, {"type"});
    return Plane{};
  }
  if (type == "conic") {
    expect_object(j, c, {"type", "radius", "conic"});
    Conic s;
    s.radius = read_param(require(j, "radius", c), c.at("radius"));
    read_opt(j, "conic", c, s.conic, read_param);
    return s;
  }
  if (type == "even_asphere") {
    expect_object(j, c, {"type", "radius", "conic", "coefficients"});
    EvenAsphere s;
    s.radius = read_param(require(j, "radius", c), c.at("radius"));
    read_opt(j, "conic", c, s.conic, read_param);
    read_opt(j, "coefficients", c, s.coefficients, read_param_list);
    return s;
  }
  // ADR 0042, point 1: the anamorphic types; conic constants and coefficients are optional as
  // for even_asphere, the radii are required.
  if (type == "biconic") {
    expect_object(j, c, {"type", "radius_x", "radius_y", "conic_x", "conic_y"});
    Biconic s;
    s.radius_x = read_param(require(j, "radius_x", c), c.at("radius_x"));
    s.radius_y = read_param(require(j, "radius_y", c), c.at("radius_y"));
    read_opt(j, "conic_x", c, s.conic_x, read_param);
    read_opt(j, "conic_y", c, s.conic_y, read_param);
    return s;
  }
  if (type == "toroid") {
    expect_object(j, c, {"type", "radius", "conic", "coefficients", "radius_of_rotation"});
    Toroid s;
    s.radius = read_param(require(j, "radius", c), c.at("radius"));
    read_opt(j, "conic", c, s.conic, read_param);
    read_opt(j, "coefficients", c, s.coefficients, read_param_list);
    s.radius_of_rotation =
        read_param(require(j, "radius_of_rotation", c), c.at("radius_of_rotation"));
    return s;
  }
  if (type == "cylinder") {
    expect_object(j, c, {"type", "radius", "conic", "coefficients"});
    Cylinder s;
    s.radius = read_param(require(j, "radius", c), c.at("radius"));
    read_opt(j, "conic", c, s.conic, read_param);
    read_opt(j, "coefficients", c, s.coefficients, read_param_list);
    return s;
  }
  // ADR 0043, point 4: the curvature of the odd asphere and the angle of the axicon are
  // required, conic constant and coefficients optional as for even_asphere.
  if (type == "odd_asphere") {
    expect_object(j, c, {"type", "curvature", "conic", "coefficients"});
    OddAsphere s;
    s.curvature = read_param(require(j, "curvature", c), c.at("curvature"));
    read_opt(j, "conic", c, s.conic, read_param);
    read_opt(j, "coefficients", c, s.coefficients, read_param_list);
    return s;
  }
  if (type == "axicon") {
    expect_object(j, c, {"type", "angle_deg"});
    Axicon s;
    s.angle_deg = read_param(require(j, "angle_deg", c), c.at("angle_deg"));
    return s;
  }
  if (type == "qcon" || type == "qbfs") {
    // ADR 0043, point 4: curvature and normalization radius are required, conic constant and
    // coefficients optional as for odd_asphere.
    expect_object(j, c, {"type", "curvature", "conic", "normalization_radius", "coefficients"});
    const auto fill = [&](auto& s) {
      s.curvature = read_param(require(j, "curvature", c), c.at("curvature"));
      read_opt(j, "conic", c, s.conic, read_param);
      s.normalization_radius =
          read_param(require(j, "normalization_radius", c), c.at("normalization_radius"));
      read_opt(j, "coefficients", c, s.coefficients, read_param_list);
    };
    if (type == "qcon") {
      QCon s;
      fill(s);
      return s;
    }
    QBfs s;
    fill(s);
    return s;
  }
  c.at("type").fail("unknown shape type '" + type +
                    "', expected plane, conic, even_asphere, biconic, toroid, cylinder, "
                    "odd_asphere, axicon, qcon or qbfs");
}

ShapeTerm read_shape_term(const Json& j, const Ctx& c) {
  const std::string type = read_type(j, c);
  // The polynomial terms have the keys type, normalization_radius and coefficients.
  const auto zernike = [&](auto z) -> ShapeTerm {
    expect_object(j, c, {"type", "normalization_radius", "coefficients"});
    z.normalization_radius =
        read_param(require(j, "normalization_radius", c), c.at("normalization_radius"));
    read_opt(j, "coefficients", c, z.coefficients, read_param_list);
    return z;
  };
  if (type == "zernike_sag") return zernike(ZernikeSag{});
  if (type == "zernike_fringe_sag") return zernike(ZernikeFringeSag{});  // ADR 0051, point 3
  if (type == "xy_polynomial") return zernike(XyPolynomial{});           // ADR 0051, point 4
  if (type == "grid_sag") {                                              // ADR 0051, point 5
    expect_object(j, c,
                  {"type", "nx", "ny", "spacing_x", "spacing_y", "decenter_x", "decenter_y", "sag",
                   "dz_dx", "dz_dy", "d2z_dxdy"});
    // Plain numbers, not Params; lengths and the derivative lists are checked by validate().
    const auto numbers = [&](const char* key, std::vector<double>& out) {
      const Json* list = find(j, key);
      if (list == nullptr) return;
      const Ctx at = c.at(key);
      expect_array(*list, at);
      out.reserve(list->size());
      for (std::size_t i = 0; i < list->size(); ++i)
        out.push_back(read_number((*list)[i], at.at(i)));
    };
    GridSag g;
    g.nx = read_int(require(j, "nx", c), c.at("nx"));
    g.ny = read_int(require(j, "ny", c), c.at("ny"));
    g.spacing_x = read_number(require(j, "spacing_x", c), c.at("spacing_x"));
    g.spacing_y = read_number(require(j, "spacing_y", c), c.at("spacing_y"));
    read_opt(j, "decenter_x", c, g.decenter_x, read_number);
    read_opt(j, "decenter_y", c, g.decenter_y, read_number);
    (void)require(j, "sag", c);
    numbers("sag", g.sag);
    numbers("dz_dx", g.dz_dx);
    numbers("dz_dy", g.dz_dy);
    numbers("d2z_dxdy", g.d2z_dxdy);
    return g;
  }
  c.at("type").fail("unknown shape term type '" + type +
                    "', expected zernike_sag, zernike_fringe_sag, xy_polynomial or grid_sag");
}

ShapeStack read_shape(const Json& j, const Ctx& c) {
  expect_object(j, c, {"base", "terms"});
  ShapeStack s;
  read_opt(j, "base", c, s.base, read_base_shape);
  if (const Json* t = find(j, "terms")) {
    const Ctx tc = c.at("terms");
    expect_array(*t, tc);
    const Json& a = *t;
    for (std::size_t i = 0; i < a.size(); ++i) {
      s.terms.push_back(read_shape_term(a[i], c.at("terms").at(i)));
    }
  }
  return s;
}

Aperture read_aperture(const Json& j, const Ctx& c) {
  const std::string type = read_type(j, c);
  if (type == "circular") {
    expect_object(j, c, {"type", "radius", "inner_radius"});
    CircularAperture a;
    a.radius = read_param(require(j, "radius", c), c.at("radius"));
    read_opt(j, "inner_radius", c, a.inner_radius, read_param);
    return a;
  }
  if (type == "rectangular") {
    expect_object(j, c, {"type", "half_width_x", "half_width_y"});
    return RectangularAperture{read_param(require(j, "half_width_x", c), c.at("half_width_x")),
                               read_param(require(j, "half_width_y", c), c.at("half_width_y"))};
  }
  if (type == "elliptical") {
    expect_object(j, c, {"type", "semi_axis_x", "semi_axis_y"});
    return EllipticalAperture{read_param(require(j, "semi_axis_x", c), c.at("semi_axis_x")),
                              read_param(require(j, "semi_axis_y", c), c.at("semi_axis_y"))};
  }
  if (type == "regular_polygon") {  // ADR 0050, point 2
    expect_object(j, c, {"type", "sides", "circumradius", "rotation_deg"});
    RegularPolygonAperture a;
    const int sides = read_int(require(j, "sides", c), c.at("sides"));
    if (sides < 0 || sides > std::numeric_limits<std::uint16_t>::max()) {
      c.at("sides").fail("sides " + std::to_string(sides) + " out of range (0 ... 65535)");
    }
    a.sides = static_cast<std::uint16_t>(sides);
    a.circumradius = read_param(require(j, "circumradius", c), c.at("circumradius"));
    read_opt(j, "rotation_deg", c, a.rotation_deg, read_number);
    return a;
  }
  if (type == "polygon") {
    expect_object(j, c, {"type", "vertices"});
    const Json& list = require(j, "vertices", c);
    const Ctx at = c.at("vertices");
    expect_array(list, at);
    PolygonAperture a;
    for (std::size_t i = 0; i < list.size(); ++i) {
      const Json& v = list[i];
      expect_array(v, at.at(i));
      if (v.size() != 2) at.at(i).fail("expected [x, y]");
      a.vertices.push_back({read_number(v[0], at.at(i).at(0)), read_number(v[1], at.at(i).at(1))});
    }
    return a;
  }
  c.at("type").fail("unknown aperture type '" + type +
                    "', expected circular, rectangular, elliptical, regular_polygon or polygon");
}

/// Obscuration (ADR 0050, point 3): dimensions and decenters as Param, rotation as a number.
Obscuration read_obscuration(const Json& j, const Ctx& c) {
  const std::string type = read_type(j, c);
  const auto centre = [&](auto& o) {
    read_opt(j, "decenter_x", c, o.decenter_x, read_param);
    read_opt(j, "decenter_y", c, o.decenter_y, read_param);
  };
  if (type == "circular") {
    expect_object(j, c, {"type", "radius", "decenter_x", "decenter_y"});
    CircularObscuration o;
    o.radius = read_param(require(j, "radius", c), c.at("radius"));
    centre(o);
    return o;
  }
  if (type == "rectangular") {
    expect_object(
        j, c, {"type", "half_width_x", "half_width_y", "decenter_x", "decenter_y", "rotation_deg"});
    RectangularObscuration o;
    o.half_width_x = read_param(require(j, "half_width_x", c), c.at("half_width_x"));
    o.half_width_y = read_param(require(j, "half_width_y", c), c.at("half_width_y"));
    centre(o);
    read_opt(j, "rotation_deg", c, o.rotation_deg, read_number);
    return o;
  }
  if (type == "elliptical") {
    expect_object(
        j, c, {"type", "semi_axis_x", "semi_axis_y", "decenter_x", "decenter_y", "rotation_deg"});
    EllipticalObscuration o;
    o.semi_axis_x = read_param(require(j, "semi_axis_x", c), c.at("semi_axis_x"));
    o.semi_axis_y = read_param(require(j, "semi_axis_y", c), c.at("semi_axis_y"));
    centre(o);
    read_opt(j, "rotation_deg", c, o.rotation_deg, read_number);
    return o;
  }
  c.at("type").fail("unknown obscuration type '" + type +
                    "', expected circular, rectangular or elliptical");
}

PhaseLayer read_phase(const Json& j, const Ctx& c) {
  const std::string type = read_type(j, c);
  if (type == "linear_grating") {
    expect_object(j, c, {"type", "lines_per_mm", "orientation_deg"});
    LinearGrating g;
    g.lines_per_mm = read_param(require(j, "lines_per_mm", c), c.at("lines_per_mm"));
    read_opt(j, "orientation_deg", c, g.orientation_deg, read_number);
    return g;
  }
  if (type == "radial_phase") {
    expect_object(j, c, {"type", "normalization_radius", "coefficients"});
    RadialPhase r;
    r.normalization_radius =
        read_param(require(j, "normalization_radius", c), c.at("normalization_radius"));
    read_opt(j, "coefficients", c, r.coefficients, read_param_list);
    return r;
  }
  if (type == "chirped_grating") {
    // ADR 0058, point 1.
    expect_object(j, c, {"type", "lines_per_mm", "normalization_radius", "orientation_deg"});
    ChirpedGrating g;
    g.lines_per_mm = read_param_list(require(j, "lines_per_mm", c), c.at("lines_per_mm"));
    g.normalization_radius =
        read_param(require(j, "normalization_radius", c), c.at("normalization_radius"));
    read_opt(j, "orientation_deg", c, g.orientation_deg, read_number);
    return g;
  }
  c.at("type").fail("unknown phase type '" + type +
                    "', expected linear_grating, radial_phase or chirped_grating");
}

Interaction read_interaction(const Json& j, const Ctx& c) {
  const std::string type = read_type(j, c);
  if (type == "fresnel") {
    expect_object(j, c, {"type"});
    return Fresnel{};
  }
  if (type == "ideal_mirror") {
    expect_object(j, c, {"type"});
    return IdealMirror{};
  }
  if (type == "ideal_anti_reflection") {
    expect_object(j, c, {"type"});
    return IdealAntiReflection{};
  }
  if (type == "absorber") {
    expect_object(j, c, {"type"});
    return Absorber{};
  }
  if (type == "ideal_beam_splitter") {
    expect_object(j, c, {"type", "reflectance_s", "reflectance_p"});
    IdealBeamSplitter b;
    read_opt(j, "reflectance_s", c, b.reflectance_s, read_number);
    read_opt(j, "reflectance_p", c, b.reflectance_p, read_number);
    return b;
  }
  if (type == "coating") {
    expect_object(j, c, {"type", "name"});
    return CoatingRef{read_string(require(j, "name", c), c.at("name"))};
  }
  if (type == "ideal_polarizer") {
    expect_object(j, c, {"type", "transmission_axis", "extinction_ratio"});
    IdealPolarizer p;
    read_opt(j, "transmission_axis", c, p.transmission_axis, read_vec3);
    read_opt(j, "extinction_ratio", c, p.extinction_ratio, read_number);
    return p;
  }
  if (type == "ideal_retarder") {
    expect_object(j, c, {"type", "fast_axis", "retardance_waves"});
    IdealRetarder r;
    read_opt(j, "fast_axis", c, r.fast_axis, read_vec3);
    read_opt(j, "retardance_waves", c, r.retardance_waves, read_number);
    return r;
  }
  if (type == "ideal_lens") {  // ADR 0031, point 1
    expect_object(j, c, {"type", "focal_length", "object_distance"});
    IdealLens l;
    l.focal_length = read_param(require(j, "focal_length", c), c.at("focal_length"));
    if (const Json* d = find(j, "object_distance")) {
      l.object_distance = read_param(*d, c.at("object_distance"));
    }
    return l;
  }
  if (type == "ideal_cylinder_lens") {  // ADR 0031, points 1 and 4
    expect_object(j, c, {"type", "focal_length", "axis_deg", "object_distance"});
    IdealCylinderLens l;
    l.focal_length = read_param(require(j, "focal_length", c), c.at("focal_length"));
    read_opt(j, "axis_deg", c, l.axis_deg, read_number);
    if (const Json* d = find(j, "object_distance")) {
      l.object_distance = read_param(*d, c.at("object_distance"));
    }
    return l;
  }
  c.at("type").fail("unknown interaction type '" + type + "'");
}

/// Efficiency per diffraction order (ADR 0025): [{"order": m, "efficiency": eta}, ...]. Values
/// and duplicates are checked by validate.
std::vector<DiffractionEfficiency> read_efficiency(const Json& j, const Ctx& c) {
  expect_array(j, c);
  const Json& a = j;
  std::vector<DiffractionEfficiency> out;
  out.reserve(a.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    const Ctx ci = c.at(i);
    expect_object(a[i], ci, {"order", "efficiency"});
    out.push_back({read_int(require(a[i], "order", ci), ci.at("order")),
                   read_number(require(a[i], "efficiency", ci), ci.at("efficiency"))});
  }
  return out;
}

/// A scattering model of the field "scatter" (ADR 0060, point 1).
ScatterModel read_scatter_model(const Json& j, const Ctx& c) {
  if (!j.is_object()) c.fail("expected an object");
  const std::string type = read_string(require(j, "type", c), c.at("type"));
  if (type == "lambert") {
    expect_object(j, c, {"type", "rho"});
    return LambertScatter{read_number(require(j, "rho", c), c.at("rho"))};
  }
  if (type == "gauss") {
    expect_object(j, c, {"type", "tis", "sigma"});
    return GaussScatter{read_number(require(j, "tis", c), c.at("tis")),
                        read_number(require(j, "sigma", c), c.at("sigma"))};
  }
  if (type == "abg") {
    expect_object(j, c, {"type", "a", "b", "g"});
    return AbgScatter{read_number(require(j, "a", c), c.at("a")),
                      read_number(require(j, "b", c), c.at("b")),
                      read_number(require(j, "g", c), c.at("g"))};
  }
  if (type == "table") {
    expect_object(j, c, {"type", "name"});
    return TableScatter{read_string(require(j, "name", c), c.at("name"))};
  }
  c.at("type").fail("unknown scattering model '" + type + "' (lambert, gauss, abg or table)");
}

/// The field "scatter" of a surface (ADR 0060, point 1).
SurfaceScatter read_scatter(const Json& j, const Ctx& c) {
  expect_object(j, c, {"reflect", "transmit", "target", "q"});
  SurfaceScatter sc;
  if (const Json* r = find(j, "reflect")) sc.reflect = read_scatter_model(*r, c.at("reflect"));
  if (const Json* t = find(j, "transmit")) sc.transmit = read_scatter_model(*t, c.at("transmit"));
  if (const Json* t = find(j, "target")) {
    const Ctx tc = c.at("target");
    expect_object(*t, tc, {"element", "sphere"});
    const Json* element = find(*t, "element");
    const Json* sphere = find(*t, "sphere");
    if ((element == nullptr) == (sphere == nullptr)) {
      tc.fail("a target is either {\"element\": name} or {\"sphere\": {...}}");
    }
    if (element != nullptr) {
      sc.target = ScatterTargetElement{read_string(*element, tc.at("element"))};
    } else {
      const Ctx sp = tc.at("sphere");
      expect_object(*sphere, sp, {"centre", "radius"});
      sc.target = ScatterTargetSphere{read_vec3(require(*sphere, "centre", sp), sp.at("centre")),
                                      read_number(require(*sphere, "radius", sp), sp.at("radius"))};
    }
  }
  if (const Json* q = find(j, "q")) sc.q = read_number(*q, c.at("q"));
  return sc;
}

Surface read_surface(const Json& j, const Ctx& c) {
  expect_object(j, c,
                {"id", "pose", "shape", "aperture", "obscurations", "phases",
                 "diffraction_efficiency", "interaction", "scatter"});
  Surface s;
  s.id = SurfaceId(read_string(require(j, "id", c), c.at("id")));
  read_opt(j, "pose", c, s.pose, read_pose);
  read_opt(j, "shape", c, s.shape, read_shape);
  if (const Json* a = find(j, "aperture")) s.aperture = read_aperture(*a, c.at("aperture"));
  if (const Json* o = find(j, "obscurations")) {
    const Ctx oc = c.at("obscurations");
    expect_array(*o, oc);
    for (std::size_t i = 0; i < o->size(); ++i) {
      s.obscurations.push_back(read_obscuration((*o)[i], oc.at(i)));
    }
  }
  if (const Json* p = find(j, "phases")) {
    const Ctx pc = c.at("phases");
    expect_array(*p, pc);
    const Json& a = *p;
    for (std::size_t i = 0; i < a.size(); ++i)
      s.phases.push_back(read_phase(a[i], c.at("phases").at(i)));
  }
  if (const Json* d = find(j, "diffraction_efficiency")) {
    s.diffraction_efficiency = read_efficiency(*d, c.at("diffraction_efficiency"));
  }
  read_opt(j, "interaction", c, s.interaction, read_interaction);
  if (const Json* sc = find(j, "scatter")) s.scatter = read_scatter(*sc, c.at("scatter"));
  return s;
}

/// Element material: a string (shorthand, one material for all segments), a non-empty
/// array of strings (one material per segment, ADR 0017) or a crystal object
/// {"ordinary": ..., "extraordinary": ...} (ADR 0026).
void read_material(const Json& j, const Ctx& c, Element& e) {
  if (j.is_string()) {
    e.material = j.get<std::string>();
    return;
  }
  if (j.is_object()) {
    expect_object(j, c, {"ordinary", "extraordinary"});
    e.crystal = CrystalMaterial{read_string(require(j, "ordinary", c), c.at("ordinary")),
                                read_string(require(j, "extraordinary", c), c.at("extraordinary"))};
    return;
  }
  if (!j.is_array()) {
    c.fail("expected a string, an array of strings or a crystal object, got " +
           std::string(type_name(j)));
  }
  if (j.empty()) c.fail("expected at least one material");
  e.segment_materials.reserve(j.size());
  for (std::size_t i = 0; i < j.size(); ++i) {
    e.segment_materials.push_back(read_string(j[i], c.at(i)));
  }
}

Node read_node(const Json& j, const Ctx& c);

Assembly read_assembly_body(const Json& j, const Ctx& c) {
  expect_object(j, c, {"type", "name", "active", "pose", "children"});
  Assembly a;
  a.name = read_string(require(j, "name", c), c.at("name"));
  if (const Json* v = find(j, "active")) a.active = read_bool(*v, c.at("active"));
  read_opt(j, "pose", c, a.pose, read_pose);
  const Json& children = require_array(j, "children", c);
  a.children.reserve(children.size());
  for (std::size_t i = 0; i < children.size(); ++i) {
    a.children.push_back(read_node(children[i], c.at("children").at(i)));
  }
  return a;
}

Node read_node(const Json& j, const Ctx& c) {
  const std::string type = read_type(j, c);
  if (type == "assembly") return Node{read_assembly_body(j, c)};
  expect_object(j, c, {"type", "name", "active", "pose", "material", "optic_axis", "surfaces"});
  Element e;
  e.kind = read_enum(require(j, "type", c), c.at("type"), kElementKinds);
  e.name = read_string(require(j, "name", c), c.at("name"));
  if (const Json* v = find(j, "active")) e.active = read_bool(*v, c.at("active"));
  read_opt(j, "pose", c, e.pose, read_pose);
  if (const Json* m = find(j, "material")) read_material(*m, c.at("material"), e);
  if (const Json* a = find(j, "optic_axis")) e.optic_axis = read_vec3(*a, c.at("optic_axis"));
  const Json& surfaces = require_array(j, "surfaces", c);
  e.surfaces.reserve(surfaces.size());
  for (std::size_t i = 0; i < surfaces.size(); ++i) {
    e.surfaces.push_back(read_surface(surfaces[i], c.at("surfaces").at(i)));
  }
  return Node{std::move(e)};
}

/// `before_0_3`: the file predates schema 0.3, where the event kind "diffract" existed.
Path read_path(const Json& j, const Ctx& c, bool before_0_3) {
  expect_object(j, c, {"name", "events"});
  Path p;
  p.name = read_string(require(j, "name", c), c.at("name"));
  const Json& events = require(j, "events", c);
  const Ctx ec = c.at("events");
  if (events.is_string()) {
    if (events.get<std::string>() != "auto") ec.fail("expected \"auto\" or a list of events");
    p.automatic = true;
    return p;
  }
  expect_array(events, ec);
  const Json& a = events;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const Ctx c2 = ec.at(i);
    expect_object(a[i], c2, {"surface", "kind", "order"});
    Event e;
    e.surface = SurfaceId(read_string(require(a[i], "surface", c2), c2.at("surface")));
    if (const Json* k = find(a[i], "kind")) {
      // Migration to 0.3 (ADR 0025, point 4): "diffract" kept the medium like "transmit" and is
      // read as "transmit" with the same order; the media of the path stay the same.
      if (before_0_3 && k->is_string() && k->get<std::string>() == "diffract") {
        e.kind = EventKind::Transmit;
      } else {
        e.kind = read_enum(*k, c2.at("kind"), kEventKinds);
      }
    }
    read_opt(a[i], "order", c2, e.order, read_int);
    p.events.push_back(std::move(e));
  }
  return p;
}

// ================================================================== migration =====

/// "major.minor" of a version string with exactly two dots, otherwise empty.
std::string major_minor(const std::string& version) {
  if (std::count(version.begin(), version.end(), '.') != 2) return {};
  return version.substr(0, version.rfind('.'));
}

/// Material forms newer than the file: 0.2 adds the array form of "material" (ADR 0017), 0.3
/// the crystal object (ADR 0026). Such a form in a file that claims an older version is an
/// error, so that a version is never silently upgraded.
void check_material_forms(const Json& node, const Ctx& c, bool lists_allowed) {
  if (!node.is_object()) return;  // structural errors are reported by the reader
  if (const Json* m = find(node, "material")) {
    if (m->is_array() && !lists_allowed) {
      c.at("material").fail("material lists need schema_version 0.2 or later");
    }
    if (m->is_object()) c.at("material").fail("crystal materials need schema_version 0.3 or later");
  }
  if (const Json* children = find(node, "children"); children != nullptr && children->is_array()) {
    for (std::size_t i = 0; i < children->size(); ++i) {
      check_material_forms((*children)[i], c.at("children").at(i), lists_allowed);
    }
  }
}

/// Which migrations a file needs.
struct Migration {
  bool before_0_3 = false;   ///< the event kind "diffract" existed
  bool before_0_4 = false;   ///< Params could carry a pickup; no 0.4 forms
  bool before_0_5 = false;   ///< no ideal lenses (ADR 0031)
  bool before_0_6 = false;   ///< no tolerance set (ADR 0035)
  bool before_0_7 = false;   ///< no medium of the object space (ADR 0037)
  bool before_0_8 = false;   ///< no reference of the object distance (ADR 0038)
  bool before_0_9 = false;   ///< no anamorphic base shapes (ADR 0042), no odd asphere, no axicon
  bool before_0_10 = false;  ///< no flag "active" of assemblies and elements (ADR 0049)
  bool before_0_11 = false;  ///< aperture dimensions only as numbers (ADR 0050)
  bool before_0_12 = false;  ///< no tilted object plane (ADR 0055)
  bool before_0_13 = false;  ///< no exact constraints in the merit function (ADR 0056)
  bool before_0_14 = false;  ///< no section "nonsequential" (ADR 0057)
  bool before_0_15 = false;  ///< no phase layer "chirped_grating" (ADR 0058)
  bool before_0_16 = false;  ///< no surface scattering (ADR 0060)
  bool before_0_17 = false;  ///< no triangle meshes in "nonsequential" (ADR 0061)
  bool before_0_18 = false;  ///< no "volume_scatter" of bodies and meshes (ADR 0062)
};

/// Checks the schema version of `j` and tells which migrations to the current version it needs.
/// Pre-1.0 rule: major and minor must match a supported version, patch may differ. The reader
/// then reads `j` (after migrate_0_4 for files before 0.4) as a current file and the writer
/// writes kSchemaVersion.
/// - 0.1 -> 0.2 (ADR 0017): content unchanged, only material lists are new.
/// - 0.2 -> 0.3 (ADR 0025, 0026): the event kind "diffract" is read as "transmit" (read_path);
///   crystals, the optic axis and diffraction efficiencies are new.
/// - 0.3 -> 0.4 (ADR 0028, 0029): the pickup of a Param is dropped with io.pickup_dropped;
///   Pose.reference/order, the parameter table, configurations, bounds and the merit function
///   (ADR 0030) are new.
/// - 0.4 -> 0.5 (ADR 0031): content unchanged, only the interactions ideal_lens and
///   ideal_cylinder_lens are new.
/// - 0.5 -> 0.6 (ADR 0035): content unchanged, only the section "tolerances" is new.
/// - 0.6 -> 0.7 (ADR 0037): content unchanged, only "object.medium" is new.
/// - 0.7 -> 0.8 (ADR 0038 to 0040): content unchanged, only "object.reference", "aperture.stop"
///   and "aperture.reading" are new.
/// - 0.8 -> 0.9 (ADR 0042, ADR 0043): content unchanged, only the base shapes biconic, toroid,
///   cylinder, odd_asphere, axicon, qcon and qbfs are new.
/// - 0.9 -> 0.10 (ADR 0049): content unchanged, only the flag "active" of assemblies and elements
///   is new; without it every node is active.
/// - 0.10 -> 0.11 (ADR 0050, ADR 0051): content unchanged, aperture dimensions may now be Param
///   objects (a number reads as before); the aperture types regular_polygon and polygon, the
///   surface obscurations and the shape terms besides zernike_sag are new.
/// - 0.11 -> 0.12 (ADR 0055): content unchanged, only "object.slope" is new.
/// - 0.12 -> 0.13 (ADR 0056): content unchanged, only the key "constraint" of an operand is new.
/// - 0.13 -> 0.14 (ADR 0057, point 9): content unchanged, only the section "nonsequential" is new.
/// - 0.14 -> 0.15 (ADR 0058, point 6): content unchanged, only the phase layer "chirped_grating"
///   is new.
/// - 0.15 -> 0.16 (ADR 0060, point 1): content unchanged, only the surface field "scatter" and the
///   options "scatter_rays" and "roulette" of "nonsequential" are new.
/// - 0.16 -> 0.17 (ADR 0061, point 2): content unchanged, only the list "meshes" of
///   "nonsequential" is new.
/// - 0.17 -> 0.18 (ADR 0062, point 1): content unchanged, only the key "volume_scatter" of the
///   entries of "bodies" and "meshes" is new.
Migration migrate(const Json& j, const std::string& version, const Ctx& c) {
  const std::string ours(kSchemaVersion);
  const std::string mm = major_minor(version);
  if (!mm.empty() && mm == major_minor(ours)) return {};
  if (mm == "0.1" || mm == "0.2") {
    if (const Json* root = find(j, "root")) {
      check_material_forms(*root, Ctx().at("root"), mm == "0.2");
    }
    return {true, true, true, true, true, true, true, true,
            true, true, true, true, true, true, true, true};
  }
  if (mm == "0.3")
    return {false, true, true, true, true, true, true, true,
            true,  true, true, true, true, true, true, true};
  if (mm == "0.4")
    return {false, false, true, true, true, true, true, true,
            true,  true,  true, true, true, true, true, true};
  if (mm == "0.5")
    return {false, false, false, true, true, true, true, true,
            true,  true,  true,  true, true, true, true, true};
  if (mm == "0.6")
    return {false, false, false, false, true, true, true, true,
            true,  true,  true,  true,  true, true, true, true};
  if (mm == "0.7")
    return {false, false, false, false, false, true, true, true,
            true,  true,  true,  true,  true,  true, true, true};
  if (mm == "0.8") {
    return {false, false, false, false, false, false, true, true,
            true,  true,  true,  true,  true,  true,  true, true};
  }
  if (mm == "0.9") {
    return {false, false, false, false, false, false, false, true,
            true,  true,  true,  true,  true,  true,  true,  true};
  }
  if (mm == "0.10") {
    return {false, false, false, false, false, false, false, false,
            true,  true,  true,  true,  true,  true,  true,  true};
  }
  if (mm == "0.11") {
    return {false, false, false, false, false, false, false, false,
            false, true,  true,  true,  true,  true,  true,  true};
  }
  if (mm == "0.12") {
    return {false, false, false, false, false, false, false, false,
            false, false, true,  true,  true,  true,  true,  true};
  }
  if (mm == "0.13") {
    return {false, false, false, false, false, false, false, false,
            false, false, false, true,  true,  true,  true,  true};
  }
  if (mm == "0.14") {
    return {false, false, false, false, false, false, false, false,
            false, false, false, false, true,  true,  true,  true};
  }
  if (mm == "0.15") {
    return {false, false, false, false, false, false, false, false,
            false, false, false, false, false, true,  true,  true};
  }
  if (mm == "0.16") {
    return {false, false, false, false, false, false, false, false,
            false, false, false, false, false, false, true,  true};
  }
  if (mm == "0.17") {
    return {false, false, false, false, false, false, false, false,
            false, false, false, false, false, false, false, true};
  }
  c.fail("incompatible schema_version '" + version + "', this build reads " + ours +
         " and migrates 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.10, 0.11, 0.12, 0.13, 0.14, "
         "0.15, 0.16 and 0.17");
}

/// Files before 0.13 (ADR 0056): the key "constraint" of an operand (of the merit function, the
/// compensator merit or a criterion) is an error at its pointer.
void check_0_13_constraints(const Json& j, const Ctx& c) {
  const auto check = [](const Json* operands, const Ctx& oc) {
    if (operands == nullptr || !operands->is_array()) return;
    for (std::size_t i = 0; i < operands->size(); ++i) {
      const Json& op = (*operands)[i];
      if (op.is_object() && find(op, "constraint") != nullptr) {
        oc.at(i)
            .at("constraint")
            .fail("an exact constraint needs schema_version 0.13 or later (ADR 0056)");
      }
    }
  };
  if (const Json* o = find(j, "optimization"); o != nullptr && o->is_object()) {
    check(find(*o, "operands"), c.at("optimization").at("operands"));
  }
  const Json* t = find(j, "tolerances");
  if (t == nullptr || !t->is_object()) return;
  const Ctx tc = c.at("tolerances");
  if (const Json* m = find(*t, "compensator_merit"); m != nullptr && m->is_object()) {
    check(find(*m, "operands"), tc.at("compensator_merit").at("operands"));
  }
  if (const Json* k = find(*t, "criteria"); k != nullptr && k->is_array()) {
    for (std::size_t i = 0; i < k->size(); ++i) {
      const Json& crit = (*k)[i];
      const Json* op = crit.is_object() ? find(crit, "operand") : nullptr;
      if (op != nullptr && op->is_object() && find(*op, "constraint") != nullptr) {
        tc.at("criteria")
            .at(i)
            .at("operand")
            .at("constraint")
            .fail("an exact constraint needs schema_version 0.13 or later (ADR 0056)");
      }
    }
  }
}

/// Files before 0.9 (ADR 0042, ADR 0043, point 4): a biconic, toroid, cylinder, odd_asphere,
/// axicon, qcon or qbfs base is an error at the type of its base shape, so that a version is never
/// silently upgraded.
void check_0_9_forms(const Json& node, const Ctx& c) {
  if (!node.is_object()) return;  // structural errors are reported by the reader
  if (const Json* surfaces = find(node, "surfaces"); surfaces != nullptr && surfaces->is_array()) {
    for (std::size_t i = 0; i < surfaces->size(); ++i) {
      const Json* shape = find((*surfaces)[i], "shape");
      const Json* base = shape != nullptr ? find(*shape, "base") : nullptr;
      const Json* type = base != nullptr ? find(*base, "type") : nullptr;
      if (type == nullptr || !type->is_string()) continue;
      const bool anamorphic = *type == "biconic" || *type == "toroid" || *type == "cylinder";
      const bool rotational =
          *type == "odd_asphere" || *type == "axicon" || *type == "qcon" || *type == "qbfs";
      if (anamorphic || rotational) {
        c.at("surfaces")
            .at(i)
            .at("shape")
            .at("base")
            .at("type")
            .fail("the shape '" + type->get<std::string>() +
                  "' needs schema_version 0.9 or later (" + (anamorphic ? "ADR 0042" : "ADR 0043") +
                  ")");
      }
    }
  }
  if (const Json* children = find(node, "children"); children != nullptr && children->is_array()) {
    for (std::size_t i = 0; i < children->size(); ++i) {
      check_0_9_forms((*children)[i], c.at("children").at(i));
    }
  }
}

/// Before schema 0.11 the tolerance kind zernike (items and overrides) and the key term of the
/// items do not exist (ADR 0051, point 7).
void check_0_11_tolerances(const Json& j, const Ctx& c) {
  const Json* tolerances = find(j, "tolerances");
  if (tolerances == nullptr || !tolerances->is_object()) return;
  const Json* items = find(*tolerances, "items");
  const Ctx at = c.at("tolerances").at("items");
  for (std::size_t i = 0; items != nullptr && items->is_array() && i < items->size(); ++i) {
    const Json& item = (*items)[i];
    if (!item.is_object()) continue;
    if (const Json* kind = find(item, "kind"); kind != nullptr && *kind == "zernike") {
      at.at(i).at("kind").fail("the tolerance kind zernike needs schema_version 0.11 or later");
    }
    if (find(item, "term") != nullptr) {
      at.at(i).at("term").fail("term needs schema_version 0.11 or later (ADR 0051)");
    }
  }
  if (const Json* overrides = find(*tolerances, "overrides");
      overrides != nullptr && overrides->is_array()) {
    const Ctx oat = c.at("tolerances").at("overrides");
    for (std::size_t i = 0; i < overrides->size(); ++i) {
      const Json& o = (*overrides)[i];
      if (!o.is_object()) continue;
      if (const Json* kind = find(o, "kind"); kind != nullptr && *kind == "zernike") {
        oat.at(i).at("kind").fail("the tolerance kind zernike needs schema_version 0.11 or later");
      }
    }
  }
}

/// Files before 0.11 (ADR 0050, points 1 to 3; ADR 0051): the aperture types regular_polygon and
/// polygon and a shape term other than zernike_sag are an error at the type, an aperture
/// dimension that is not a number (a Param object) at that dimension and the key "obscurations"
/// at that key, so that a version is never silently upgraded.
void check_0_11_forms(const Json& node, const Ctx& c) {
  if (!node.is_object()) return;  // structural errors are reported by the reader
  if (const Json* surfaces = find(node, "surfaces"); surfaces != nullptr && surfaces->is_array()) {
    for (std::size_t i = 0; i < surfaces->size(); ++i) {
      if (const Json* shape = find((*surfaces)[i], "shape");
          shape != nullptr && shape->is_object()) {
        if (const Json* terms = find(*shape, "terms"); terms != nullptr && terms->is_array()) {
          for (std::size_t k = 0; k < terms->size(); ++k) {
            const Json* type = find((*terms)[k], "type");
            if (type != nullptr && type->is_string() && *type != "zernike_sag") {
              c.at("surfaces")
                  .at(i)
                  .at("shape")
                  .at("terms")
                  .at(k)
                  .at("type")
                  .fail("the shape term '" + type->get<std::string>() +
                        "' needs schema_version 0.11 or later (ADR 0051)");
            }
          }
        }
      }
      if (find((*surfaces)[i], "obscurations") != nullptr) {
        c.at("surfaces")
            .at(i)
            .at("obscurations")
            .fail("obscurations need schema_version 0.11 or later (ADR 0050)");
      }
      const Json* aperture = find((*surfaces)[i], "aperture");
      if (aperture == nullptr || !aperture->is_object()) continue;
      if (const Json* type = find(*aperture, "type");
          type != nullptr && (*type == "regular_polygon" || *type == "polygon")) {
        c.at("surfaces")
            .at(i)
            .at("aperture")
            .at("type")
            .fail("the aperture '" + type->get<std::string>() +
                  "' needs schema_version 0.11 or later (ADR 0050)");
      }
      for (const char* key : {"radius", "inner_radius", "half_width_x", "half_width_y",
                              "semi_axis_x", "semi_axis_y"}) {
        const Json* value = find(*aperture, key);
        if (value != nullptr && value->is_object()) {
          c.at("surfaces")
              .at(i)
              .at("aperture")
              .at(key)
              .fail(std::string(
                  "an aperture dimension as a parameter object needs schema_version 0.11 "
                  "or later (ADR 0050)"));
        }
      }
    }
  }
  if (const Json* children = find(node, "children"); children != nullptr && children->is_array()) {
    for (std::size_t i = 0; i < children->size(); ++i) {
      check_0_11_forms((*children)[i], c.at("children").at(i));
    }
  }
}

/// Files before 0.10 (ADR 0049): the key "active" of an assembly or element (also the root) is an
/// error at that key, so that a version is never silently upgraded.
void check_0_10_forms(const Json& node, const Ctx& c) {
  if (!node.is_object()) return;  // structural errors are reported by the reader
  if (find(node, "active") != nullptr) {
    c.at("active").fail("the key 'active' needs schema_version 0.10 or later (ADR 0049)");
  }
  if (const Json* children = find(node, "children"); children != nullptr && children->is_array()) {
    for (std::size_t i = 0; i < children->size(); ++i) {
      check_0_10_forms((*children)[i], c.at("children").at(i));
    }
  }
}

/// Files before 0.15 (ADR 0058): a phase layer "chirped_grating" is an error at its type.
void check_0_15_forms(const Json& node, const Ctx& c) {
  if (!node.is_object()) return;  // structural errors are reported by the reader
  if (const Json* surfaces = find(node, "surfaces"); surfaces != nullptr && surfaces->is_array()) {
    for (std::size_t i = 0; i < surfaces->size(); ++i) {
      const Json* phases = find((*surfaces)[i], "phases");
      if (phases == nullptr || !phases->is_array()) continue;
      for (std::size_t k = 0; k < phases->size(); ++k) {
        const Json* type = find((*phases)[k], "type");
        if (type != nullptr && type->is_string() && *type == "chirped_grating") {
          c.at("surfaces")
              .at(i)
              .at("phases")
              .at(k)
              .at("type")
              .fail(
                  "the phase layer 'chirped_grating' needs schema_version 0.15 or later (ADR "
                  "0058)");
        }
      }
    }
  }
  if (const Json* children = find(node, "children"); children != nullptr && children->is_array()) {
    for (std::size_t i = 0; i < children->size(); ++i) {
      check_0_15_forms((*children)[i], c.at("children").at(i));
    }
  }
}

/// Files before 0.16 (ADR 0060): the surface field "scatter" is an error at its pointer.
void check_0_16_forms(const Json& node, const Ctx& c) {
  if (!node.is_object()) return;  // structural errors are reported by the reader
  if (const Json* surfaces = find(node, "surfaces"); surfaces != nullptr && surfaces->is_array()) {
    for (std::size_t i = 0; i < surfaces->size(); ++i) {
      if (find((*surfaces)[i], "scatter") != nullptr) {
        c.at("surfaces")
            .at(i)
            .at("scatter")
            .fail("surface scattering needs schema_version 0.16 or later (ADR 0060)");
      }
    }
  }
  if (const Json* children = find(node, "children"); children != nullptr && children->is_array()) {
    for (std::size_t i = 0; i < children->size(); ++i) {
      check_0_16_forms((*children)[i], c.at("children").at(i));
    }
  }
}

/// Files before 0.5 (ADR 0031): an ideal lens or ideal cylinder lens is an error at the type of
/// its interaction, so that a version is never silently upgraded.
void check_0_5_forms(const Json& node, const Ctx& c) {
  if (!node.is_object()) return;  // structural errors are reported by the reader
  if (const Json* surfaces = find(node, "surfaces"); surfaces != nullptr && surfaces->is_array()) {
    for (std::size_t i = 0; i < surfaces->size(); ++i) {
      const Json* interaction = find((*surfaces)[i], "interaction");
      const Json* type = interaction != nullptr ? find(*interaction, "type") : nullptr;
      if (type != nullptr && type->is_string() &&
          (*type == "ideal_lens" || *type == "ideal_cylinder_lens")) {
        c.at("surfaces")
            .at(i)
            .at("interaction")
            .at("type")
            .fail("the interaction '" + type->get<std::string>() +
                  "' needs schema_version 0.5 or later (ADR 0031)");
      }
    }
  }
  if (const Json* children = find(node, "children"); children != nullptr && children->is_array()) {
    for (std::size_t i = 0; i < children->size(); ++i) {
      check_0_5_forms((*children)[i], c.at("children").at(i));
    }
  }
}

/// A Param object: no "type" (the system aperture {"type", "value"} has one) and "value" or
/// "param".
bool param_object(const Json& j) {
  return j.is_object() && !j.contains("type") && (j.contains("value") || j.contains("param"));
}

/// Files before 0.4 (ADR 0029, point 6): drops every pickup, keeping value and variable, with
/// the warning io.pickup_dropped at its pointer in the file; a 0.4 form (Pose.reference or
/// .order, a bound Param or bounds, the parameter table, configurations or the merit function) is
/// an error, so that a version is never silently upgraded.
void migrate_0_4(Json& j, const Ctx& c, std::vector<Diagnostic>* warnings, bool top) {
  const auto newer = [](const Ctx& at, std::string_view what) {
    at.fail(std::string(what) + " needs schema_version 0.4 or later");
  };
  if (j.is_array()) {
    for (std::size_t i = 0; i < j.size(); ++i) migrate_0_4(j[i], c.at(i), warnings, false);
    return;
  }
  if (!j.is_object()) return;
  if (top) {
    if (j.contains("configurations")) newer(c.at("configurations"), "configurations");
    if (j.contains("parameters")) newer(c.at("parameters"), "a parameter table");
    if (j.contains("optimization")) newer(c.at("optimization"), "a merit function");
  }
  if (param_object(j)) {
    for (const char* key : {"param", "min", "max"}) {
      if (j.contains(key)) newer(c.at(key), "'" + std::string(key) + "' at a parameter");
    }
    if (const auto it = j.find("pickup"); it != j.end()) {
      const std::string text = it->is_string() ? it->get<std::string>() : it->dump();
      if (warnings != nullptr) {
        constexpr diagnostics::DiagnosticCode kCode = "io.pickup_dropped";
        warnings->push_back(
            {kCode.severity(), c.at("pickup").pointer(),
             "pickup '" + text + "' dropped: schema 0.4 has a parameter table instead (ADR 0029)",
             std::string(kCode.str())});
      }
      j.erase(it);
    }
    return;
  }
  if (const auto pose = j.find("pose"); pose != j.end() && pose->is_object()) {
    for (const char* key : {"reference", "order"}) {
      if (pose->contains(key)) newer(c.at("pose").at(key), "'" + std::string(key) + "' of a pose");
    }
  }
  for (auto& [key, value] : j.items()) migrate_0_4(value, c.at(key), warnings, false);
}

/// Rows of the parameter table (ADR 0029, point 1): a name and exactly one of value, values,
/// expression; variable at every row; min and max only at value and values rows.
ParameterRow read_parameter_row(const Json& j, const Ctx& c) {
  expect_object(j, c, {"name", "value", "values", "expression", "variable", "min", "max"});
  ParameterRow r;
  r.name = read_string(require(j, "name", c), c.at("name"));
  const Json* value = find(j, "value");
  const Json* values = find(j, "values");
  const Json* expression = find(j, "expression");
  const int forms =
      (value != nullptr ? 1 : 0) + (values != nullptr ? 1 : 0) + (expression != nullptr ? 1 : 0);
  if (forms != 1) c.fail("a parameter row needs exactly one of value, values, expression");
  if (value != nullptr) {
    r.form = read_number(*value, c.at("value"));
  } else if (values != nullptr) {
    const Ctx vc = c.at("values");
    expect_array(*values, vc);
    std::vector<double> v;
    v.reserve(values->size());
    for (std::size_t k = 0; k < values->size(); ++k)
      v.push_back(read_number((*values)[k], vc.at(k)));
    r.form = std::move(v);
  } else {
    for (const char* key : {"min", "max"}) {
      if (find(j, key) != nullptr) {
        c.at(key).fail("bounds are only allowed at rows with value or values");
      }
    }
    r.form = ParameterExpression{read_string(*expression, c.at("expression"))};
  }
  if (const Json* v = find(j, "variable")) r.variable = read_bool(*v, c.at("variable"));
  if (const Json* v = find(j, "min")) r.min = read_number(*v, c.at("min"));
  if (const Json* v = find(j, "max")) r.max = read_number(*v, c.at("max"));
  return r;
}

/// Index into the fields or wavelengths of the system: an integer 0 ... 65535 (the range against
/// the system is validate's, merit.index_out_of_range).
std::uint16_t read_index(const Json& j, const Ctx& c) {
  const int v = read_int(j, c);
  if (v < 0 || v > std::numeric_limits<std::uint16_t>::max()) {
    c.fail("index " + std::to_string(v) + " out of range (0 ... 65535)");
  }
  return static_cast<std::uint16_t>(v);
}

/// Fields or wavelengths of a generator: a non-empty list of indices (missing means all).
std::vector<std::uint16_t> read_selection(const Json& j, const Ctx& c) {
  expect_array(j, c);
  if (j.empty()) c.fail("a selection is not empty; omit it for all");
  std::vector<std::uint16_t> out;
  out.reserve(j.size());
  for (std::size_t k = 0; k < j.size(); ++k) out.push_back(read_index(j[k], c.at(k)));
  return out;
}

std::optional<std::string> read_configuration(const Json& j, const Ctx& c) {
  if (const Json* v = find(j, "configuration")) return read_string(*v, c.at("configuration"));
  return std::nullopt;
}

/// target (required), weight, constraint and configuration of an operand (ADR 0030, point 2;
/// ADR 0056, point 6: a constraint has no weight).
OperandCommon read_common(const Json& j, const Ctx& c) {
  OperandCommon o;
  o.target = read_number(require(j, "target", c), c.at("target"));
  if (const Json* v = find(j, "constraint")) {
    o.constraint = read_enum(*v, c.at("constraint"), kConstraintKinds);
    if (find(j, "weight") != nullptr) c.at("weight").fail("a constraint has no weight");
  }
  read_opt(j, "weight", c, o.weight, read_number);
  o.configuration = read_configuration(j, c);
  return o;
}

std::string read_path_name(const Json& j, const Ctx& c) {
  return read_string(require(j, "path", c), c.at("path"));
}

/// One operand (ADR 0030, point 3); keys that do not belong to its type are errors.
Operand read_operand(const Json& j, const Ctx& c) {
  const std::string type = read_type(j, c);
  for (const auto& [name, quantity] : kFirstOrderTypes) {
    if (type != name) continue;
    expect_object(
        j, c, {"type", "path", "configuration", "wavelength", "target", "weight", "constraint"});
    FirstOrderOperand o;
    o.common = read_common(j, c);
    o.quantity = quantity;
    o.path = read_path_name(j, c);
    read_opt(j, "wavelength", c, o.wavelength, read_index);
    return o;
  }
  if (type == "ray_x" || type == "ray_y") {
    expect_object(j, c,
                  {"type", "path", "configuration", "surface", "occurrence", "field", "px", "py",
                   "wavelength", "target", "weight", "constraint"});
    RayOperand o;
    o.common = read_common(j, c);
    o.coordinate = type == "ray_x" ? RayCoordinate::X : RayCoordinate::Y;
    o.path = read_path_name(j, c);
    o.surface = SurfaceId(read_string(require(j, "surface", c), c.at("surface")));
    if (const Json* v = find(j, "occurrence")) {
      const int n = read_int(*v, c.at("occurrence"));
      if (n < 0) c.at("occurrence").fail("occurrence is 0-based and not negative");
      o.occurrence = static_cast<std::uint32_t>(n);
    }
    read_opt(j, "field", c, o.field, read_index);
    read_opt(j, "px", c, o.px, read_number);
    read_opt(j, "py", c, o.py, read_number);
    read_opt(j, "wavelength", c, o.wavelength, read_index);
    return o;
  }
  if (type == "spot_rms") {
    expect_object(j, c,
                  {"type", "path", "configuration", "field", "wavelength", "polychromatic",
                   "reference", "rings", "target", "weight", "constraint"});
    SpotRmsOperand o;
    o.common = read_common(j, c);
    o.path = read_path_name(j, c);
    read_opt(j, "field", c, o.field, read_index);
    read_opt(j, "polychromatic", c, o.polychromatic, read_bool);
    if (o.polychromatic && find(j, "wavelength") != nullptr) {
      c.at("wavelength").fail("a polychromatic spot uses all wavelengths and has no wavelength");
    }
    read_opt(j, "wavelength", c, o.wavelength, read_index);
    if (const Json* r = find(j, "reference")) {
      o.reference = read_enum(*r, c.at("reference"), kSpotReferences);
    }
    read_opt(j, "rings", c, o.rings, read_int);
    return o;
  }
  if (type == "opd_rms") {
    expect_object(j, c,
                  {"type", "path", "configuration", "field", "wavelength", "grid", "target",
                   "weight", "constraint"});
    OpdRmsOperand o;
    o.common = read_common(j, c);
    o.path = read_path_name(j, c);
    read_opt(j, "field", c, o.field, read_index);
    read_opt(j, "wavelength", c, o.wavelength, read_index);
    read_opt(j, "grid", c, o.grid, read_int);
    return o;
  }
  if (type == "param_value") {
    expect_object(j, c, {"type", "parameter", "configuration", "target", "weight", "constraint"});
    ParamValueOperand o;
    o.common = read_common(j, c);
    o.parameter = read_string(require(j, "parameter", c), c.at("parameter"));
    return o;
  }
  c.at("type").fail("unknown operand type '" + type +
                    "', expected efl, bfl, image_fnumber, magnification, ray_x, ray_y, spot_rms, "
                    "opd_rms or param_value");
}

/// The keys every generator has (ADR 0030, point 4); no target (always 0).
template <class G>
void read_generator_common(const Json& j, const Ctx& c, G& g) {
  g.path = read_path_name(j, c);
  g.configuration = read_configuration(j, c);
  read_opt(j, "fields", c, g.fields, read_selection);
  read_opt(j, "wavelengths", c, g.wavelengths, read_selection);
  read_opt(j, "rings", c, g.rings, read_int);
  read_opt(j, "arms", c, g.arms, read_int);
  read_opt(j, "weight", c, g.weight, read_number);
}

Generator read_generator(const Json& j, const Ctx& c) {
  const std::string type = read_type(j, c);
  if (type == "rms_spot") {
    expect_object(j, c,
                  {"type", "path", "configuration", "fields", "wavelengths", "reference", "rings",
                   "arms", "weight"});
    SpotGenerator g;
    read_generator_common(j, c, g);
    if (const Json* r = find(j, "reference")) {
      g.reference = read_enum(*r, c.at("reference"), kSpotReferences);
    }
    return g;
  }
  if (type == "rms_wavefront") {
    expect_object(
        j, c,
        {"type", "path", "configuration", "fields", "wavelengths", "rings", "arms", "weight"});
    WavefrontGenerator g;
    read_generator_common(j, c, g);
    return g;
  }
  c.at("type").fail("unknown generator type '" + type + "', expected rms_spot or rms_wavefront");
}

/// The section "optimization" (ADR 0030, point 2): both lists optional.
Optimization read_optimization(const Json& j, const Ctx& c) {
  expect_object(j, c, {"operands", "generators"});
  Optimization o;
  if (const Json* a = find(j, "operands")) {
    const Ctx oc = c.at("operands");
    expect_array(*a, oc);
    for (std::size_t i = 0; i < a->size(); ++i)
      o.operands.push_back(read_operand((*a)[i], oc.at(i)));
  }
  if (const Json* a = find(j, "generators")) {
    const Ctx gc = c.at("generators");
    expect_array(*a, gc);
    for (std::size_t i = 0; i < a->size(); ++i) {
      o.generators.push_back(read_generator((*a)[i], gc.at(i)));
    }
  }
  return o;
}

// ================================================================ tolerances =====
//
// The section "tolerances" (ADR 0035). The reader checks keys and types (ADR 0008); whether
// kind, anchor, param and segment fit together, and every range, is validate's
// (tolerances.*).

/// A non-negative integer up to 2^64 - 1 (Monte Carlo seed and trials; the ranges of ADR 0035,
/// point 8 are validate's).
std::uint64_t read_uint64(const Json& j, const Ctx& c) {
  if (!j.is_number_integer()) c.fail("expected an integer, got " + std::string(type_name(j)));
  if (!j.is_number_unsigned()) c.fail("expected a non-negative integer, got " + j.dump());
  return j.get<std::uint64_t>();
}

/// A 0-based segment index (ADR 0017).
std::uint32_t read_segment(const Json& j, const Ctx& c) {
  const int v = read_int(j, c);
  if (v < 0) c.fail("a segment is 0-based and not negative");
  return static_cast<std::uint32_t>(v);
}

/// Exactly one of the anchor keys in `allowed` (ADR 0035, point 2), plus "param" and "segment"
/// if present. The keys of `j` are checked by the caller.
ToleranceTarget read_target(const Json& j,
                            const Ctx& c,
                            std::initializer_list<ToleranceAnchor> allowed) {
  ToleranceTarget t;
  int found = 0;
  std::string names;
  for (const ToleranceAnchor a : allowed) {
    const std::string_view key = enum_name(a, kToleranceAnchors);
    names += (names.empty() ? "" : ", ") + std::string(key);
    if (const Json* v = find(j, key)) {
      ++found;
      t.anchor = a;
      t.name = read_string(*v, c.at(key));
    }
  }
  if (found != 1) c.fail("expected exactly one target of: " + names);
  read_opt(j, "param", c, t.param, read_string);
  read_opt(j, "segment", c, t.segment, read_segment);
  return t;
}

ToleranceItem read_tolerance_item(const Json& j, const Ctx& c) {
  expect_object(j, c,
                {"id", "surface", "node", "parameter", "param", "segment", "term", "kind", "limit",
                 "distribution"});
  ToleranceItem item;
  item.id = read_string(require(j, "id", c), c.at("id"));
  item.target = read_target(
      j, c, {ToleranceAnchor::Surface, ToleranceAnchor::Node, ToleranceAnchor::Parameter});
  // The Noll index of the kind zernike (ADR 0051, point 7); its range is checked by validate.
  if (const Json* term = find(j, "term")) {
    const int v = read_int(*term, c.at("term"));
    if (v < 0 || v > std::numeric_limits<std::uint16_t>::max()) {
      c.at("term").fail("term " + std::to_string(v) + " out of range (0 ... 65535)");
    }
    item.target.term = static_cast<std::uint16_t>(v);
  }
  item.kind = read_enum(require(j, "kind", c), c.at("kind"), kToleranceKinds);
  item.limit = read_number(require(j, "limit", c), c.at("limit"));
  if (const Json* d = find(j, "distribution")) {
    item.distribution = read_enum(*d, c.at("distribution"), kToleranceDistributions);
  }
  return item;
}

/// One entry of "overrides": exactly one of the forms class, single value and pivot (ADR 0035,
/// point 5); a mixed entry is an error at the entry.
ToleranceOverride read_tolerance_override(const Json& j, const Ctx& c) {
  if (!j.is_object()) c.fail("expected an object, got " + std::string(type_name(j)));
  const bool has_class = find(j, "class") != nullptr;
  const bool has_kind = find(j, "kind") != nullptr;
  const bool has_pivot = find(j, "pivot") != nullptr;
  if ((has_class ? 1 : 0) + (has_kind ? 1 : 0) + (has_pivot ? 1 : 0) != 1) {
    c.fail("an override has exactly one of class, kind (a single value) and pivot");
  }
  if (has_class) {
    expect_object(j, c, {"node", "class"});
    ToleranceClassOverride o;
    o.node = read_string(require(j, "node", c), c.at("node"));
    o.tolerance_class = read_enum(require(j, "class", c), c.at("class"), kToleranceClasses);
    return o;
  }
  if (has_kind) {
    expect_object(j, c, {"node", "surface", "segment", "kind", "limit", "distribution"});
    ToleranceValueOverride o;
    o.target = read_target(j, c, {ToleranceAnchor::Surface, ToleranceAnchor::Node});
    o.kind = read_enum(require(j, "kind", c), c.at("kind"), kToleranceKinds);
    o.limit = read_number(require(j, "limit", c), c.at("limit"));
    if (const Json* d = find(j, "distribution")) {
      o.distribution = read_enum(*d, c.at("distribution"), kToleranceDistributions);
    }
    return o;
  }
  expect_object(j, c, {"node", "surface", "pivot"});
  TolerancePivotOverride o;
  o.target = read_target(j, c, {ToleranceAnchor::Surface, ToleranceAnchor::Node});
  o.pivot = read_vec3(require(j, "pivot", c), c.at("pivot"));
  return o;
}

Compensator read_compensator(const Json& j, const Ctx& c) {
  expect_object(j, c, {"surface", "node", "parameter", "param", "travel_min", "travel_max"});
  Compensator k;
  k.target = read_target(
      j, c, {ToleranceAnchor::Surface, ToleranceAnchor::Node, ToleranceAnchor::Parameter});
  k.travel_min = read_number(require(j, "travel_min", c), c.at("travel_min"));
  k.travel_max = read_number(require(j, "travel_max", c), c.at("travel_max"));
  return k;
}

/// The operand of a criterion: an operand of ADR 0030 without target and weight (ADR 0035,
/// point 7); the model keeps target 0 and weight 1.
Operand read_criterion_operand(const Json& j, const Ctx& c) {
  if (!j.is_object()) return read_operand(j, c);                // reports the structural error
  for (const char* key : {"target", "weight", "constraint"}) {  // constraint: ADR 0056
    if (find(j, key) != nullptr) {
      c.at(key).fail("the operand of a criterion has no " + std::string(key));
    }
  }
  Json with_target = j;
  with_target["target"] = 0.0;
  return read_operand(with_target, c);
}

Criterion read_criterion(const Json& j, const Ctx& c) {
  expect_object(j, c, {"id", "operand", "min", "max", "max_change"});
  Criterion k;
  k.id = read_string(require(j, "id", c), c.at("id"));
  k.operand = read_criterion_operand(require(j, "operand", c), c.at("operand"));
  read_opt(j, "min", c, k.min, read_number);
  read_opt(j, "max", c, k.max, read_number);
  read_opt(j, "max_change", c, k.max_change, read_number);
  return k;
}

/// The optional list `key` of `j`, each entry read by `reader`.
template <class T, class F>
void read_list(const Json& j, std::string_view key, const Ctx& c, std::vector<T>& out, F reader) {
  if (const Json* a = find(j, key)) {
    const Ctx lc = c.at(key);
    expect_array(*a, lc);
    out.reserve(a->size());
    for (std::size_t i = 0; i < a->size(); ++i) out.push_back(reader((*a)[i], lc.at(i)));
  }
}

/// The section "tolerances" (ADR 0035, point 1): every key optional.
ToleranceSet read_tolerances(const Json& j, const Ctx& c) {
  expect_object(j, c,
                {"class", "overrides", "items", "compensators", "compensator_merit", "criteria",
                 "monte_carlo"});
  ToleranceSet t;
  if (const Json* v = find(j, "class")) {
    t.tolerance_class = read_enum(*v, c.at("class"), kToleranceClasses);
  }
  read_list(j, "overrides", c, t.overrides, read_tolerance_override);
  read_list(j, "items", c, t.items, read_tolerance_item);
  read_list(j, "compensators", c, t.compensators, read_compensator);
  read_opt(j, "compensator_merit", c, t.compensator_merit, read_optimization);
  read_list(j, "criteria", c, t.criteria, read_criterion);
  if (const Json* m = find(j, "monte_carlo")) {
    const Ctx mc = c.at("monte_carlo");
    expect_object(*m, mc, {"seed", "trials"});
    MonteCarloDefaults d;
    read_opt(*m, "seed", mc, d.seed, read_uint64);
    read_opt(*m, "trials", mc, d.trials, read_uint64);
    t.monte_carlo = d;
  }
  return t;
}

// ============================================================== nonsequential =====
//
// The section "nonsequential" (ADR 0057, point 9; decisions 13 and 14 on #450). The reader
// checks keys and types (ADR 0008); ranges, names and references are validate's
// (nonsequential.*).

const EnumTable<NonseqSplitting> kNonseqSplittings = {
    {"monte_carlo", NonseqSplitting::MonteCarlo},
    {"full", NonseqSplitting::Full},
};

const EnumTable<SourceKind> kSourceKinds = {
    {"point", SourceKind::Point},
    {"collimated", SourceKind::Collimated},
    {"lambert", SourceKind::Lambert},
};

const EnumTable<SourceSampling> kSourceSamplings = {
    {"random", SourceSampling::Random},
    {"grid", SourceSampling::Grid},
};

const EnumTable<RimInteraction> kRimInteractions = {
    {"fresnel", RimInteraction::Fresnel},
    {"absorber", RimInteraction::Absorber},
};

/// A non-negative integer that fits into 32 bits.
std::uint32_t read_uint32(const Json& j, const Ctx& c) {
  const std::uint64_t v = read_uint64(j, c);
  if (v > std::numeric_limits<std::uint32_t>::max()) {
    c.fail("integer " + j.dump() + " out of range (0 ... 4294967295)");
  }
  return static_cast<std::uint32_t>(v);
}

/// Two non-negative 32-bit integers (pixels, bins).
std::array<std::uint32_t, 2> read_uint32_pair(const Json& j, const Ctx& c) {
  expect_array(j, c);
  if (j.size() != 2) c.fail("expected exactly 2 integers");
  return {read_uint32(j[0], c.at(0)), read_uint32(j[1], c.at(1))};
}

/// A wavelength index (uint16, architecture.md, ray batch).
std::uint16_t read_wavelength_index(const Json& j, const Ctx& c) {
  const std::uint64_t v = read_uint64(j, c);
  if (v > std::numeric_limits<std::uint16_t>::max()) {
    c.fail("integer " + j.dump() + " out of range (0 ... 65535)");
  }
  return static_cast<std::uint16_t>(v);
}

/// The shape of an extended source, written like an aperture (decision 13 on #450).
SourceShape read_source_shape(const Json& j, const Ctx& c) {
  const std::string type = read_type(j, c);
  if (type == "circular") {
    expect_object(j, c, {"type", "radius"});
    return SourceCircle{read_number(require(j, "radius", c), c.at("radius"))};
  }
  if (type == "rectangular") {
    expect_object(j, c, {"type", "half_width_x", "half_width_y"});
    return SourceRectangle{read_number(require(j, "half_width_x", c), c.at("half_width_x")),
                           read_number(require(j, "half_width_y", c), c.at("half_width_y"))};
  }
  c.at("type").fail("unknown source shape '" + type + "' (circular, rectangular)");
}

NonseqSource read_source(const Json& j, const Ctx& c) {
  if (!j.is_object()) c.fail("expected an object, got " + std::string(type_name(j)));
  NonseqSource s;
  s.kind = read_enum(require(j, "kind", c), c.at("kind"), kSourceKinds);
  // The keys of each kind (ADR 0057, point 6): a point has no shape, a collimated source no
  // angle, and both extended sources need a shape.
  switch (s.kind) {
    case SourceKind::Point:
      expect_object(j, c,
                    {"name", "kind", "pose", "relative_to", "max_angle_deg", "power", "rays",
                     "sampling", "wavelengths"});
      break;
    case SourceKind::Collimated:
      expect_object(j, c,
                    {"name", "kind", "pose", "relative_to", "shape", "power", "rays", "sampling",
                     "wavelengths"});
      break;
    case SourceKind::Lambert:
      expect_object(j, c,
                    {"name", "kind", "pose", "relative_to", "shape", "max_angle_deg", "power",
                     "rays", "sampling", "wavelengths"});
      break;
  }
  if (s.kind != SourceKind::Point) {
    s.shape = read_source_shape(require(j, "shape", c), c.at("shape"));
  }
  read_opt(j, "max_angle_deg", c, s.max_angle_deg, read_number);
  s.name = read_string(require(j, "name", c), c.at("name"));
  read_opt(j, "pose", c, s.pose, read_pose);
  read_opt(j, "relative_to", c, s.relative_to, read_string);
  s.power = read_number(require(j, "power", c), c.at("power"));
  s.rays = read_uint64(require(j, "rays", c), c.at("rays"));
  if (const Json* v = find(j, "sampling")) {
    s.sampling = read_enum(*v, c.at("sampling"), kSourceSamplings);
  }
  read_list(j, "wavelengths", c, s.wavelengths, read_wavelength_index);
  return s;
}

NonseqDetector read_detector(const Json& j, const Ctx& c) {
  if (!j.is_object()) c.fail("expected an object, got " + std::string(type_name(j)));
  const std::string kind = read_string(require(j, "kind", c), c.at("kind"));
  if (kind == "irradiance") {
    expect_object(j, c, {"name", "kind", "surface", "pixels", "transparent"});
    IrradianceDetectorSpec d;
    d.name = read_string(require(j, "name", c), c.at("name"));
    d.surface = SurfaceId(read_string(require(j, "surface", c), c.at("surface")));
    read_opt(j, "pixels", c, d.pixels, read_uint32_pair);
    read_opt(j, "transparent", c, d.transparent, read_bool);
    return d;
  }
  if (kind == "intensity") {
    expect_object(j, c, {"name", "kind", "pose", "relative_to", "theta_max_deg", "bins"});
    IntensityDetectorSpec d;
    d.name = read_string(require(j, "name", c), c.at("name"));
    read_opt(j, "pose", c, d.pose, read_pose);
    read_opt(j, "relative_to", c, d.relative_to, read_string);
    read_opt(j, "theta_max_deg", c, d.theta_max_deg, read_number);
    read_opt(j, "bins", c, d.bins, read_uint32_pair);
    return d;
  }
  c.at("kind").fail("unknown detector kind '" + kind + "' (irradiance, intensity)");
}

/// Volume scattering of a body or mesh (ADR 0062, point 1): "mu_s" and "phase" are required; the
/// phase is an object with "type" (only "henyey_greenstein" with "g" so far).
VolumeScatter read_volume_scatter(const Json& j, const Ctx& c) {
  expect_object(j, c, {"mu_s", "phase"});
  VolumeScatter v;
  v.mu_s = read_number(require(j, "mu_s", c), c.at("mu_s"));
  const Json& phase = require(j, "phase", c);
  const Ctx pc = c.at("phase");
  if (!phase.is_object()) pc.fail("expected an object, got " + std::string(type_name(phase)));
  const std::string type = read_string(require(phase, "type", pc), pc.at("type"));
  if (type != "henyey_greenstein") {
    pc.at("type").fail("unknown phase function '" + type + "' (henyey_greenstein)");
  }
  expect_object(phase, pc, {"type", "g"});
  v.phase = HenyeyGreenstein{read_number(require(phase, "g", pc), pc.at("g"))};
  return v;
}

NonseqBody read_body(const Json& j, const Ctx& c) {
  expect_object(j, c, {"element", "rim", "volume_scatter"});
  NonseqBody b;
  b.element = read_string(require(j, "element", c), c.at("element"));
  if (const Json* v = find(j, "rim")) b.rim = read_enum(*v, c.at("rim"), kRimInteractions);
  if (const Json* v = find(j, "volume_scatter")) {
    b.volume_scatter = read_volume_scatter(*v, c.at("volume_scatter"));
  }
  return b;
}

NonseqStop read_nonseq_stop(const Json& j, const Ctx& c) {
  expect_object(j, c, {"element", "screen_scale"});
  NonseqStop st;
  st.element = read_string(require(j, "element", c), c.at("element"));
  read_opt(j, "screen_scale", c, st.screen_scale, read_number);
  return st;
}

/// A triangle mesh body (ADR 0061, point 2): flat lists of vertices (mm) and vertex indices,
/// the interaction and the scattering in the form of a surface (decisions on #460).
NonseqMesh read_mesh(const Json& j, const Ctx& c) {
  expect_object(j, c,
                {"name", "pose", "relative_to", "material", "interaction", "scatter",
                 "volume_scatter", "nodes", "triangles"});
  NonseqMesh m;
  m.name = read_string(require(j, "name", c), c.at("name"));
  read_opt(j, "pose", c, m.pose, read_pose);
  read_opt(j, "relative_to", c, m.relative_to, read_string);
  if (const Json* mat = find(j, "material")) {
    // a string, or the crystal object of an element (ADR 0026), which validate rejects
    if (mat->is_object()) {
      const Ctx mc = c.at("material");
      expect_object(*mat, mc, {"ordinary", "extraordinary"});
      m.crystal =
          CrystalMaterial{read_string(require(*mat, "ordinary", mc), mc.at("ordinary")),
                          read_string(require(*mat, "extraordinary", mc), mc.at("extraordinary"))};
    } else {
      m.material = read_string(*mat, c.at("material"));
    }
  }
  read_opt(j, "interaction", c, m.interaction, read_interaction);
  if (const Json* sc = find(j, "scatter")) m.scatter = read_scatter(*sc, c.at("scatter"));
  if (const Json* v = find(j, "volume_scatter")) {
    m.volume_scatter = read_volume_scatter(*v, c.at("volume_scatter"));
  }
  expect_array(require(j, "nodes", c), c.at("nodes"));
  read_list(j, "nodes", c, m.nodes, read_number);
  expect_array(require(j, "triangles", c), c.at("triangles"));
  read_list(j, "triangles", c, m.triangles, read_uint32);
  return m;
}

/// The section "nonsequential" (ADR 0057, point 9): every key optional.
Nonsequential read_nonsequential(const Json& j, const Ctx& c) {
  expect_object(j, c,
                {"splitting", "seed", "max_depth", "min_relative_power", "report_min_share",
                 "scatter_rays", "roulette", "sources", "detectors", "bodies", "stops", "meshes"});
  Nonsequential n;
  if (const Json* v = find(j, "splitting")) {
    n.splitting = read_enum(*v, c.at("splitting"), kNonseqSplittings);
  }
  read_opt(j, "seed", c, n.seed, read_uint64);
  read_opt(j, "max_depth", c, n.max_depth, read_uint32);
  read_opt(j, "min_relative_power", c, n.min_relative_power, read_number);
  read_opt(j, "report_min_share", c, n.report_min_share, read_number);
  read_opt(j, "scatter_rays", c, n.scatter_rays, read_uint32);
  if (const Json* r = find(j, "roulette")) {
    const Ctx rc = c.at("roulette");
    expect_object(*r, rc, {"threshold"});
    n.roulette_threshold = read_number(require(*r, "threshold", rc), rc.at("threshold"));
  }
  read_list(j, "sources", c, n.sources, read_source);
  read_list(j, "detectors", c, n.detectors, read_detector);
  read_list(j, "bodies", c, n.bodies, read_body);
  read_list(j, "stops", c, n.stops, read_nonseq_stop);
  read_list(j, "meshes", c, n.meshes, read_mesh);
  return n;
}

System read_migrated(const Json& j, const Migration& m);

/// object.reference (ADR 0038, points 1 and 2): the text "origin" (none) or the reference form
/// {"surface": "<id>"} with exactly that key.
std::optional<SurfaceId> read_object_reference(const Json& j, const Ctx& c) {
  if (j.is_string()) {
    if (j.get<std::string>() == "origin") return std::nullopt;
    c.fail("expected \"origin\" or {\"surface\": id}, got \"" + j.get<std::string>() + "\"");
  }
  expect_object(j, c, {"surface"});
  return SurfaceId(read_string(require(j, "surface", c), c.at("surface")));
}

/// aperture.stop (ADR 0039, points 1 and 9): only the reference form {"surface": "<id>"} of
/// ADR 0038, point 1, with exactly that key.
SurfaceId read_stop_surface(const Json& j, const Ctx& c) {
  expect_object(j, c, {"surface"});
  return SurfaceId(read_string(require(j, "surface", c), c.at("surface")));
}

/// `warnings` may be null: the warnings of the migration are dropped.
System read_system_tree(const Json& j, std::vector<Diagnostic>* warnings) {
  const Ctx c;
  if (!j.is_object()) c.fail("expected an object, got " + std::string(type_name(j)));
  const std::string version = read_string(require(j, "schema_version", c), c.at("schema_version"));
  const Migration m = migrate(j, version, c.at("schema_version"));
  // Files before 0.6 (ADR 0035, point 10): a tolerance set is an error, so that a version is
  // never silently upgraded; checked first, so that its pointer does not depend on other forms.
  if (m.before_0_6 && find(j, "tolerances") != nullptr) {
    c.at("tolerances").fail("a tolerance set needs schema_version 0.6 or later (ADR 0035)");
  }
  // Files before 0.7 (ADR 0037): a medium of the object space is an error at its pointer, so that
  // a version is never silently upgraded.
  if (m.before_0_7) {
    const Json* object = find(j, "object");
    if (object != nullptr && object->is_object() && find(*object, "medium") != nullptr) {
      c.at("object").at("medium").fail(
          "an object medium needs schema_version 0.7 or later (ADR 0037)");
    }
  }
  // Files before 0.8 (ADR 0038): a reference of the object distance is an error at its pointer.
  if (m.before_0_8) {
    const Json* object = find(j, "object");
    if (object != nullptr && object->is_object() && find(*object, "reference") != nullptr) {
      c.at("object")
          .at("reference")
          .fail("a reference of the object distance needs schema_version 0.8 or later (ADR 0038)");
    }
    // ADR 0039, point 9: the stop on a surface as well.
    const Json* aperture = find(j, "aperture");
    if (aperture != nullptr && aperture->is_object() && find(*aperture, "stop") != nullptr) {
      c.at("aperture")
          .at("stop")
          .fail("a stop on a surface needs schema_version 0.8 or later (ADR 0039)");
    }
    // ADR 0040, point 1: the reading of object_na as well.
    if (aperture != nullptr && aperture->is_object() && find(*aperture, "reading") != nullptr) {
      c.at("aperture")
          .at("reading")
          .fail("a reading of the aperture needs schema_version 0.8 or later (ADR 0040)");
    }
  }
  if (m.before_0_5) {
    if (const Json* root = find(j, "root")) check_0_5_forms(*root, c.at("root"));
  }
  if (m.before_0_9) {
    if (const Json* root = find(j, "root")) check_0_9_forms(*root, c.at("root"));
  }
  if (m.before_0_10) {
    if (const Json* root = find(j, "root")) check_0_10_forms(*root, c.at("root"));
  }
  if (m.before_0_11) {
    if (const Json* root = find(j, "root")) check_0_11_forms(*root, c.at("root"));
    check_0_11_tolerances(j, c);
  }
  // Files before 0.12 (ADR 0055): a tilted object plane is an error at its pointer.
  if (m.before_0_12) {
    const Json* object = find(j, "object");
    if (object != nullptr && object->is_object() && find(*object, "slope") != nullptr) {
      c.at("object").at("slope").fail(
          "a tilted object plane needs schema_version 0.12 or later (ADR 0055)");
    }
  }
  // Files before 0.13 (ADR 0056): an exact constraint is an error at its pointer.
  if (m.before_0_13) check_0_13_constraints(j, c);
  // Files before 0.14 (ADR 0057, point 9): the section "nonsequential" is an error.
  if (m.before_0_14 && find(j, "nonsequential") != nullptr) {
    c.at("nonsequential")
        .fail("a section nonsequential needs schema_version 0.14 or later (ADR 0057)");
  }
  // Files before 0.15 (ADR 0058, point 6): a chirped grating is an error at its type.
  if (m.before_0_15) {
    if (const Json* root = find(j, "root")) check_0_15_forms(*root, c.at("root"));
  }
  // Files before 0.16 (ADR 0060, point 1): scattering and its nonsequential options are errors.
  if (m.before_0_16) {
    if (const Json* root = find(j, "root")) check_0_16_forms(*root, c.at("root"));
    if (const Json* n = find(j, "nonsequential"); n != nullptr && n->is_object()) {
      for (const char* key : {"scatter_rays", "roulette"}) {
        if (find(*n, key) != nullptr) {
          c.at("nonsequential")
              .at(key)
              .fail(std::string(key) + " needs schema_version 0.16 or later (ADR 0060)");
        }
      }
    }
  }
  // Files before 0.17 (ADR 0061, point 2): a list of meshes is an error.
  if (m.before_0_17) {
    if (const Json* n = find(j, "nonsequential");
        n != nullptr && n->is_object() && find(*n, "meshes") != nullptr) {
      c.at("nonsequential")
          .at("meshes")
          .fail("meshes need schema_version 0.17 or later (ADR 0061)");
    }
  }
  // Files before 0.18 (ADR 0062, point 1): volume_scatter of a body or mesh is an error.
  if (m.before_0_18) {
    if (const Json* n = find(j, "nonsequential"); n != nullptr && n->is_object()) {
      for (const char* list : {"bodies", "meshes"}) {
        const Json* entries = find(*n, list);
        if (entries == nullptr || !entries->is_array()) continue;
        for (std::size_t i = 0; i < entries->size(); ++i) {
          const Json& entry = (*entries)[i];
          if (entry.is_object() && find(entry, "volume_scatter") != nullptr) {
            c.at("nonsequential")
                .at(list)
                .at(i)
                .at("volume_scatter")
                .fail("volume_scatter needs schema_version 0.18 or later (ADR 0062)");
          }
        }
      }
    }
  }
  if (!m.before_0_4) return read_migrated(j, m);
  Json current = j;
  migrate_0_4(current, c, warnings, true);
  return read_migrated(current, m);
}

/// Reads `j` as a current file; `m` tells the reader which older forms to accept.
System read_migrated(const Json& j, const Migration& m) {
  const Ctx c;
  const bool before_0_3 = m.before_0_3;
  expect_object(j, c,
                {"schema_version", "name", "units", "environment", "object", "wavelengths",
                 "aperture", "fields", "configurations", "parameters", "root", "paths",
                 "optimization", "tolerances", "nonsequential"});
  System s;
  s.schema_version = std::string(kSchemaVersion);
  read_opt(j, "name", c, s.name, read_string);

  {
    const Ctx u = c.at("units");
    const Json& units = require(j, "units", c);
    expect_object(units, u, {"length", "wavelength"});
    if (read_string(require(units, "length", u), u.at("length")) != "mm") {
      u.at("length").fail("length unit must be \"mm\"");
    }
    if (read_string(require(units, "wavelength", u), u.at("wavelength")) != "um") {
      u.at("wavelength").fail("wavelength unit must be \"um\"");
    }
  }

  if (const Json* e = find(j, "environment")) {
    const Ctx ec = c.at("environment");
    expect_object(*e, ec, {"temperature_c", "pressure_atm", "medium"});
    read_opt(*e, "temperature_c", ec, s.environment.temperature_c, read_number);
    read_opt(*e, "pressure_atm", ec, s.environment.pressure_atm, read_number);
    read_opt(*e, "medium", ec, s.environment.medium, read_string);
  }

  if (const Json* o = find(j, "object")) {
    const Ctx oc = c.at("object");
    expect_object(*o, oc, {"at_infinity", "distance", "medium", "reference", "slope"});
    s.object.at_infinity = read_bool(require(*o, "at_infinity", oc), oc.at("at_infinity"));
    read_opt(*o, "distance", oc, s.object.distance, read_param);
    read_opt(*o, "medium", oc, s.object.medium, read_string);
    if (const Json* r = find(*o, "reference")) {
      s.object.reference = read_object_reference(*r, oc.at("reference"));
    }
    read_opt(*o, "slope", oc, s.object.slope, read_param2);  // ADR 0055
  }

  {
    const Ctx wc = c.at("wavelengths");
    const Json& a = require_array(j, "wavelengths", c);
    for (std::size_t i = 0; i < a.size(); ++i) {
      const Ctx c2 = wc.at(i);
      expect_object(a[i], c2, {"um", "weight", "reference"});
      Wavelength w;
      w.um = read_number(require(a[i], "um", c2), c2.at("um"));
      read_opt(a[i], "weight", c2, w.weight, read_number);
      read_opt(a[i], "reference", c2, w.reference, read_bool);
      s.wavelengths.push_back(w);
    }
  }

  {
    const Ctx ac = c.at("aperture");
    const Json& a = require(j, "aperture", c);
    expect_object(a, ac, {"type", "value", "stop", "reading"});
    s.aperture.type = read_enum(require(a, "type", ac), ac.at("type"), kApertureTypes);
    if (s.aperture.type == SystemApertureType::StopSize) {
      read_opt(a, "value", ac, s.aperture.value, read_param);
    } else {
      s.aperture.value = read_param(require(a, "value", ac), ac.at("value"));
    }
    if (const Json* st = find(a, "stop")) s.aperture.stop = read_stop_surface(*st, ac.at("stop"));
    // ADR 0040, point 1: only for object_na; also an explicit "paraxial" elsewhere is an error.
    if (const Json* r = find(a, "reading")) {
      if (s.aperture.type != SystemApertureType::ObjectSpaceNA) {
        ac.at("reading").fail("a reading needs the aperture type object_na (ADR 0040)");
      }
      s.aperture.reading = read_enum(*r, ac.at("reading"), kApertureReadings);
    }
  }

  {
    const Ctx fc = c.at("fields");
    const Json& f = require(j, "fields", c);
    expect_object(f, fc, {"type", "points"});
    if (const Json* t = find(f, "type")) s.fields.type = read_enum(*t, fc.at("type"), kFieldTypes);
    const Json& pts = require_array(f, "points", fc);
    for (std::size_t i = 0; i < pts.size(); ++i) {
      const Ctx pc = fc.at("points").at(i);
      expect_object(pts[i], pc, {"x", "y", "weight"});
      Field p;
      read_opt(pts[i], "x", pc, p.x, read_number);
      read_opt(pts[i], "y", pc, p.y, read_number);
      read_opt(pts[i], "weight", pc, p.weight, read_number);
      s.fields.points.push_back(p);
    }
  }

  if (const Json* a = find(j, "configurations")) {
    const Ctx cc = c.at("configurations");
    expect_array(*a, cc);
    if (a->empty()) cc.fail("a configurations section is not empty; omit it for one configuration");
    for (std::size_t k = 0; k < a->size(); ++k) {
      const Ctx kc = cc.at(k);
      expect_object((*a)[k], kc, {"name"});
      s.configurations.push_back({read_string(require((*a)[k], "name", kc), kc.at("name"))});
    }
  }

  if (const Json* a = find(j, "parameters")) {
    const Ctx pc = c.at("parameters");
    expect_array(*a, pc);
    s.parameters.reserve(a->size());
    for (std::size_t i = 0; i < a->size(); ++i) {
      s.parameters.push_back(read_parameter_row((*a)[i], pc.at(i)));
    }
  }

  {
    const Ctx rc = c.at("root");
    const Json& r = require(j, "root", c);
    if (read_type(r, rc) != "assembly") rc.at("type").fail("root must be an assembly");
    s.root = read_assembly_body(r, rc);
  }

  {
    const Ctx pc = c.at("paths");
    const Json& a = require_array(j, "paths", c);
    for (std::size_t i = 0; i < a.size(); ++i) {
      s.paths.push_back(read_path(a[i], pc.at(i), before_0_3));
    }
  }

  if (const Json* o = find(j, "optimization")) {
    s.optimization = read_optimization(*o, c.at("optimization"));
  }
  if (const Json* t = find(j, "tolerances")) s.tolerances = read_tolerances(*t, c.at("tolerances"));
  if (const Json* n = find(j, "nonsequential")) {
    s.nonsequential = read_nonsequential(*n, c.at("nonsequential"));
  }
  return s;
}

// ===================================================================== writer =====
//
// Two forms (json_tree.hpp): the canonical form omits values equal to their defaults and writes
// a plain Param as a number; the edit form (ADR 0024) writes every value and every Param as an
// object. Optional members without a value (surface aperture, diffraction efficiency, element
// material, optic axis, bounds) are missing in both. A bound Param is {"param": …} in both, without
// a value; the edit form writes configurations only if there are any (an empty section is not
// readable, ADR 0029) and parameters and the merit function always (both lists, so that a patch
// can add the first entry). Operands always carry their target (ADR 0030, point 2).

OJson num(double v) {
  if (!std::isfinite(v)) throw std::invalid_argument("cannot write non-finite number to JSON");
  return OJson(v);
}

class Writer {
 public:
  explicit Writer(detail::Form form) : edit_(form == detail::Form::Edit) {}

  OJson system(const System& s) const {
    OJson o;
    o["schema_version"] = std::string(kSchemaVersion);
    if (edit_ || !s.name.empty()) o["name"] = s.name;
    o["units"] = OJson{{"length", "mm"}, {"wavelength", "um"}};

    if (edit_ || s.environment != Environment{}) {
      const Environment d;
      OJson e;
      if (edit_ || s.environment.temperature_c != d.temperature_c)
        e["temperature_c"] = num(s.environment.temperature_c);
      if (edit_ || s.environment.pressure_atm != d.pressure_atm)
        e["pressure_atm"] = num(s.environment.pressure_atm);
      if (edit_ || s.environment.medium != d.medium) e["medium"] = s.environment.medium;
      o["environment"] = std::move(e);
    }

    if (edit_ || s.object != ObjectSpace{}) {
      OJson ob;
      ob["at_infinity"] = s.object.at_infinity;
      if (edit_ || s.object.distance != Param{}) ob["distance"] = param(s.object.distance);
      if (s.object.medium) ob["medium"] = *s.object.medium;
      // ADR 0055: the slopes of a tilted object plane when set; in the edit form always, like the
      // distance, since both are Params (model::for_each_param visits /object/slope/0 and /1).
      if (edit_ || s.object.slope != std::array<Param, 2>{}) {
        ob["slope"] = OJson::array({param(s.object.slope[0]), param(s.object.slope[1])});
      }
      // ADR 0038, point 8: the origin is the default and is not written (also not in the edit
      // form, like the medium: a patch adds /object/reference).
      if (s.object.reference) {
        OJson ref;
        ref["surface"] = s.object.reference->str();
        ob["reference"] = std::move(ref);
      }
      o["object"] = std::move(ob);
    }

    OJson wl = OJson::array();
    for (const Wavelength& w : s.wavelengths) {
      OJson wo;
      wo["um"] = num(w.um);
      if (edit_ || w.weight != 1.0) wo["weight"] = num(w.weight);
      if (edit_ || w.reference) wo["reference"] = w.reference;
      wl.push_back(std::move(wo));
    }
    o["wavelengths"] = std::move(wl);

    OJson ap;
    ap["type"] = std::string(enum_name(s.aperture.type, kApertureTypes));
    if (edit_ || s.aperture.type != SystemApertureType::StopSize || s.aperture.value != Param{}) {
      ap["value"] = param(s.aperture.value);
    }
    // ADR 0039, point 9: only a set stop surface, after value (also in the edit form, like
    // object.reference: a patch adds /aperture/stop).
    if (s.aperture.stop) {
      OJson st;
      st["surface"] = s.aperture.stop->str();
      ap["stop"] = std::move(st);
    }
    // ADR 0040, point 1: only real is written; paraxial is the default (also in the edit form:
    // a patch adds /aperture/reading).
    if (s.aperture.reading != ApertureReading::Paraxial) {
      ap["reading"] = std::string(enum_name(s.aperture.reading, kApertureReadings));
    }
    o["aperture"] = std::move(ap);

    OJson fields;
    if (edit_ || s.fields.type != FieldType::AngleDeg)
      fields["type"] = std::string(enum_name(s.fields.type, kFieldTypes));
    OJson pts = OJson::array();
    for (const Field& f : s.fields.points) {
      OJson fo = OJson::object();
      if (edit_ || f.x != 0.0) fo["x"] = num(f.x);
      if (edit_ || f.y != 0.0) fo["y"] = num(f.y);
      if (edit_ || f.weight != 1.0) fo["weight"] = num(f.weight);
      pts.push_back(std::move(fo));
    }
    fields["points"] = std::move(pts);
    o["fields"] = std::move(fields);

    if (!s.configurations.empty()) {
      OJson cs = OJson::array();
      for (const Configuration& c : s.configurations) cs.push_back(OJson{{"name", c.name}});
      o["configurations"] = std::move(cs);
    }
    if (edit_ || !s.parameters.empty()) {
      OJson rows = OJson::array();
      for (const ParameterRow& r : s.parameters) rows.push_back(parameter_row(r));
      o["parameters"] = std::move(rows);
    }

    o["root"] = assembly(s.root);

    OJson paths = OJson::array();
    for (const Path& p : s.paths) paths.push_back(path(p));
    o["paths"] = std::move(paths);

    if (edit_ || !s.optimization.empty()) o["optimization"] = optimization(s.optimization);
    if (edit_ || !s.tolerances.empty()) o["tolerances"] = tolerances(s.tolerances);
    // ADR 0057, point 9: only when present, also in the edit form (a patch adds /nonsequential).
    if (s.nonsequential) o["nonsequential"] = nonsequential(*s.nonsequential);
    return o;
  }

 private:
  // ADR 0057, point 9: the section "nonsequential"; the canonical form omits defaults, the edit
  // form writes every value. Sources and detectors are always written (also empty), bodies and
  // stops only when there are any (in the edit form always).
  OJson nonsequential(const Nonsequential& n) const {
    const Nonsequential d;
    OJson o;
    if (edit_ || n.splitting != d.splitting) {
      o["splitting"] = std::string(enum_name(n.splitting, kNonseqSplittings));
    }
    if (edit_ || n.seed != d.seed) o["seed"] = n.seed;
    if (edit_ || n.max_depth != d.max_depth) o["max_depth"] = n.max_depth;
    if (edit_ || n.min_relative_power != d.min_relative_power) {
      o["min_relative_power"] = num(n.min_relative_power);
    }
    if (edit_ || n.report_min_share != d.report_min_share) {
      o["report_min_share"] = num(n.report_min_share);
    }
    if (edit_ || n.scatter_rays != d.scatter_rays) o["scatter_rays"] = n.scatter_rays;
    if (n.roulette_threshold) {
      OJson r;
      r["threshold"] = num(*n.roulette_threshold);
      o["roulette"] = std::move(r);
    }
    OJson sources = OJson::array();
    for (const NonseqSource& src : n.sources) sources.push_back(source(src));
    o["sources"] = std::move(sources);
    OJson detectors = OJson::array();
    for (const NonseqDetector& det : n.detectors) {
      detectors.push_back(std::visit([this](const auto& x) { return detector(x); }, det));
    }
    o["detectors"] = std::move(detectors);
    if (edit_ || !n.bodies.empty()) {
      OJson bodies = OJson::array();
      for (const NonseqBody& b : n.bodies) {
        OJson bo;
        bo["element"] = b.element;
        if (edit_ || b.rim != RimInteraction::Fresnel) {
          bo["rim"] = std::string(enum_name(b.rim, kRimInteractions));
        }
        if (b.volume_scatter) bo["volume_scatter"] = volume_scatter(*b.volume_scatter);
        bodies.push_back(std::move(bo));
      }
      o["bodies"] = std::move(bodies);
    }
    if (edit_ || !n.stops.empty()) {
      OJson stops = OJson::array();
      for (const NonseqStop& st : n.stops) {
        OJson so;
        so["element"] = st.element;
        if (edit_ || st.screen_scale != NonseqStop{}.screen_scale) {
          so["screen_scale"] = num(st.screen_scale);
        }
        stops.push_back(std::move(so));
      }
      o["stops"] = std::move(stops);
    }
    if (edit_ || !n.meshes.empty()) {
      OJson meshes = OJson::array();
      for (const NonseqMesh& m : n.meshes) meshes.push_back(mesh(m));
      o["meshes"] = std::move(meshes);
    }
    return o;
  }

  /// Volume scattering of a body or mesh (ADR 0062, point 1).
  static OJson volume_scatter(const VolumeScatter& v) {
    OJson o;
    o["mu_s"] = num(v.mu_s);
    OJson phase;
    phase["type"] = "henyey_greenstein";
    phase["g"] = num(std::get<HenyeyGreenstein>(v.phase).g);
    o["phase"] = std::move(phase);
    return o;
  }

  /// A triangle mesh body (ADR 0061, point 2): interaction and scattering as at a surface, the
  /// lists flat and complete in both forms.
  OJson mesh(const NonseqMesh& m) const {
    OJson o;
    o["name"] = m.name;
    put_nonseq_pose(o, m.pose, m.relative_to);
    if (m.material) {
      o["material"] = *m.material;
    } else if (m.crystal) {
      OJson c;
      c["ordinary"] = m.crystal->ordinary;
      c["extraordinary"] = m.crystal->extraordinary;
      o["material"] = std::move(c);
    }
    if (edit_ || !std::holds_alternative<Fresnel>(m.interaction)) {
      o["interaction"] = interaction(m.interaction);
    }
    if (m.scatter) o["scatter"] = scatter(*m.scatter);
    if (m.volume_scatter) o["volume_scatter"] = volume_scatter(*m.volume_scatter);
    OJson nodes = OJson::array();
    for (const double x : m.nodes) nodes.push_back(num(x));
    o["nodes"] = std::move(nodes);
    OJson triangles = OJson::array();
    for (const std::uint32_t i : m.triangles) triangles.push_back(i);
    o["triangles"] = std::move(triangles);
    return o;
  }

  static OJson source_shape(const SourceShape& shape) {
    OJson o;
    if (const auto* c = std::get_if<SourceCircle>(&shape)) {
      o["type"] = "circular";
      o["radius"] = num(c->radius);
      return o;
    }
    const auto& r = std::get<SourceRectangle>(shape);
    o["type"] = "rectangular";
    o["half_width_x"] = num(r.half_width_x);
    o["half_width_y"] = num(r.half_width_y);
    return o;
  }

  /// pose and relative_to of a source or intensity detector, after name and kind.
  /// pose (plain numbers in both forms, decision 14 on #450: no Params, so the edit form has no
  /// Param objects here and for_each_param visits nothing) and relative_to. A reference other
  /// than absolute or a Param that is not plain can only come from the API; validate rejects
  /// both (nonsequential.pose_param), the writer keeps them (the Param as an object) so that
  /// the file shows the error and the round trip stays lossless.
  void put_nonseq_pose(OJson& o, const Pose& p, const std::optional<std::string>& rel) const {
    const auto values = [this](const std::array<Param, 3>& v) {
      OJson a = OJson::array();
      for (const Param& x : v) a.push_back(x.is_plain() ? num(x.value) : param(x));
      return a;
    };
    const Pose d;
    if (edit_ || !p.is_identity() || p.reference != d.reference) {
      OJson j;
      if (p.reference != d.reference) {
        j["reference"] = std::string(enum_name(p.reference, kPoseReferences));
      }
      if (edit_ || p.order != d.order) j["order"] = std::string(enum_name(p.order, kPoseOrders));
      if (edit_ || p.position != d.position) j["position"] = values(p.position);
      if (edit_ || p.rotation_deg != d.rotation_deg) j["rotation_deg"] = values(p.rotation_deg);
      if (edit_ || p.pivot != d.pivot) j["pivot"] = vec3(p.pivot);
      o["pose"] = std::move(j);
    }
    if (rel) o["relative_to"] = *rel;
  }

  OJson source(const NonseqSource& s) const {
    OJson o;
    o["name"] = s.name;
    o["kind"] = std::string(enum_name(s.kind, kSourceKinds));
    put_nonseq_pose(o, s.pose, s.relative_to);
    // shape and max_angle_deg only when set, in both forms (none is the default of the kind).
    if (s.shape) o["shape"] = source_shape(*s.shape);
    if (s.max_angle_deg) o["max_angle_deg"] = num(*s.max_angle_deg);
    o["power"] = num(s.power);
    o["rays"] = s.rays;
    if (edit_ || s.sampling != SourceSampling::Random) {
      o["sampling"] = std::string(enum_name(s.sampling, kSourceSamplings));
    }
    if (edit_ || !s.wavelengths.empty()) {
      OJson wl = OJson::array();
      for (const std::uint16_t w : s.wavelengths) wl.push_back(w);
      o["wavelengths"] = std::move(wl);
    }
    return o;
  }

  OJson detector(const IrradianceDetectorSpec& d) const {
    const IrradianceDetectorSpec def;
    OJson o;
    o["name"] = d.name;
    o["kind"] = "irradiance";
    o["surface"] = d.surface.str();
    if (edit_ || d.pixels != def.pixels) o["pixels"] = OJson::array({d.pixels[0], d.pixels[1]});
    if (edit_ || d.transparent) o["transparent"] = d.transparent;
    return o;
  }

  OJson detector(const IntensityDetectorSpec& d) const {
    const IntensityDetectorSpec def;
    OJson o;
    o["name"] = d.name;
    o["kind"] = "intensity";
    put_nonseq_pose(o, d.pose, d.relative_to);
    if (edit_ || d.theta_max_deg != def.theta_max_deg) o["theta_max_deg"] = num(d.theta_max_deg);
    if (edit_ || d.bins != def.bins) o["bins"] = OJson::array({d.bins[0], d.bins[1]});
    return o;
  }

  OJson param(const Param& p) const {
    // A bound Param has no value of its own (ADR 0029, point 3): only the reference.
    if (const std::optional<std::string>& name = p.param) return OJson{{"param", *name}};
    if (!edit_ && p.is_plain()) return num(p.value);
    OJson o;
    o["value"] = num(p.value);
    if (edit_ || p.variable) o["variable"] = p.variable;
    if (p.min) o["min"] = num(*p.min);
    if (p.max) o["max"] = num(*p.max);
    return o;
  }

  OJson parameter_row(const ParameterRow& r) const {
    OJson o;
    o["name"] = r.name;
    if (const auto* value = std::get_if<double>(&r.form)) {
      o["value"] = num(*value);
    } else if (const auto* values = std::get_if<std::vector<double>>(&r.form)) {
      OJson a = OJson::array();
      for (const double v : *values) a.push_back(num(v));
      o["values"] = std::move(a);
    } else {
      o["expression"] = std::get<ParameterExpression>(r.form).text;
    }
    if (edit_ || r.variable) o["variable"] = r.variable;
    if (r.min) o["min"] = num(*r.min);
    if (r.max) o["max"] = num(*r.max);
    return o;
  }

  OJson param_list(const std::vector<Param>& v) const {
    OJson a = OJson::array();
    for (const Param& p : v) a.push_back(param(p));
    return a;
  }

  OJson param3(const std::array<Param, 3>& v) const {
    return OJson::array({param(v[0]), param(v[1]), param(v[2])});
  }

  static OJson vec3(const std::array<double, 3>& v) {
    return OJson::array({num(v[0]), num(v[1]), num(v[2])});
  }

  void put_pose(OJson& o, const Pose& p) const {
    if (!edit_ && p.is_identity()) return;
    const Pose d;
    OJson j;
    if (edit_ || p.reference != d.reference)
      j["reference"] = std::string(enum_name(p.reference, kPoseReferences));
    if (edit_ || p.order != d.order) j["order"] = std::string(enum_name(p.order, kPoseOrders));
    if (edit_ || p.position != d.position) j["position"] = param3(p.position);
    if (edit_ || p.rotation_deg != d.rotation_deg) j["rotation_deg"] = param3(p.rotation_deg);
    if (edit_ || p.pivot != d.pivot) j["pivot"] = vec3(p.pivot);
    o["pose"] = std::move(j);
  }

  OJson base_shape(const BaseShape& b) const {
    OJson o;
    // Every base type has its own branch; a new one must not be written as {} (ADR 0041,
    // point 6).
    std::visit(
        [&](const auto& s) {
          using S = std::decay_t<decltype(s)>;
          if constexpr (std::is_same_v<S, Plane>) {
            o["type"] = "plane";
          } else if constexpr (std::is_same_v<S, Conic>) {
            o["type"] = "conic";
            o["radius"] = param(s.radius);
            if (edit_ || s.conic != Param{}) o["conic"] = param(s.conic);
          } else if constexpr (std::is_same_v<S, EvenAsphere>) {
            o["type"] = "even_asphere";
            o["radius"] = param(s.radius);
            if (edit_ || s.conic != Param{}) o["conic"] = param(s.conic);
            if (edit_ || !s.coefficients.empty()) o["coefficients"] = param_list(s.coefficients);
          } else if constexpr (std::is_same_v<S, Biconic>) {
            o["type"] = "biconic";
            o["radius_x"] = param(s.radius_x);
            o["radius_y"] = param(s.radius_y);
            if (edit_ || s.conic_x != Param{}) o["conic_x"] = param(s.conic_x);
            if (edit_ || s.conic_y != Param{}) o["conic_y"] = param(s.conic_y);
          } else if constexpr (std::is_same_v<S, Toroid>) {
            o["type"] = "toroid";
            o["radius"] = param(s.radius);
            if (edit_ || s.conic != Param{}) o["conic"] = param(s.conic);
            if (edit_ || !s.coefficients.empty()) o["coefficients"] = param_list(s.coefficients);
            o["radius_of_rotation"] = param(s.radius_of_rotation);
          } else if constexpr (std::is_same_v<S, Cylinder>) {
            o["type"] = "cylinder";
            o["radius"] = param(s.radius);
            if (edit_ || s.conic != Param{}) o["conic"] = param(s.conic);
            if (edit_ || !s.coefficients.empty()) o["coefficients"] = param_list(s.coefficients);
          } else if constexpr (std::is_same_v<S, OddAsphere>) {
            o["type"] = "odd_asphere";
            o["curvature"] = param(s.curvature);
            if (edit_ || s.conic != Param{}) o["conic"] = param(s.conic);
            if (edit_ || !s.coefficients.empty()) o["coefficients"] = param_list(s.coefficients);
          } else if constexpr (std::is_same_v<S, Axicon>) {
            o["type"] = "axicon";
            o["angle_deg"] = param(s.angle_deg);
          } else if constexpr (std::is_same_v<S, QCon> || std::is_same_v<S, QBfs>) {
            o["type"] = std::is_same_v<S, QCon> ? "qcon" : "qbfs";
            o["curvature"] = param(s.curvature);
            if (edit_ || s.conic != Param{}) o["conic"] = param(s.conic);
            o["normalization_radius"] = param(s.normalization_radius);
            if (edit_ || !s.coefficients.empty()) o["coefficients"] = param_list(s.coefficients);
          } else {
            static_assert(kUnhandledShape<S>, "base_shape: unhandled base shape");
          }
        },
        b);
    return o;
  }

  OJson shape(const ShapeStack& s) const {
    OJson o;
    if (edit_ || !std::holds_alternative<Plane>(s.base)) o["base"] = base_shape(s.base);
    if (edit_ || !s.terms.empty()) {
      OJson a = OJson::array();
      for (const ShapeTerm& t : s.terms) {
        OJson to;
        std::visit(
            [&](const auto& term) {
              using S = std::decay_t<decltype(term)>;
              if constexpr (std::is_same_v<S, ZernikeSag> || std::is_same_v<S, ZernikeFringeSag> ||
                            std::is_same_v<S, XyPolynomial>) {
                if constexpr (std::is_same_v<S, ZernikeSag>) {
                  to["type"] = "zernike_sag";
                } else if constexpr (std::is_same_v<S, ZernikeFringeSag>) {
                  to["type"] = "zernike_fringe_sag";
                } else {
                  to["type"] = "xy_polynomial";
                }
                to["normalization_radius"] = param(term.normalization_radius);
                if (edit_ || !term.coefficients.empty()) {
                  to["coefficients"] = param_list(term.coefficients);
                }
              } else if constexpr (std::is_same_v<S, GridSag>) {
                // ADR 0051, point 5: the decenter if not 0, the derivatives if given (the edit
                // form writes every key).
                const auto numbers = [](const std::vector<double>& v) {
                  OJson list = OJson::array();
                  for (const double x : v) list.push_back(num(x));
                  return list;
                };
                to["type"] = "grid_sag";
                to["nx"] = term.nx;
                to["ny"] = term.ny;
                to["spacing_x"] = num(term.spacing_x);
                to["spacing_y"] = num(term.spacing_y);
                if (edit_ || term.decenter_x != 0.0) to["decenter_x"] = num(term.decenter_x);
                if (edit_ || term.decenter_y != 0.0) to["decenter_y"] = num(term.decenter_y);
                to["sag"] = numbers(term.sag);
                if (edit_ || !term.dz_dx.empty()) to["dz_dx"] = numbers(term.dz_dx);
                if (edit_ || !term.dz_dy.empty()) to["dz_dy"] = numbers(term.dz_dy);
                if (edit_ || !term.d2z_dxdy.empty()) to["d2z_dxdy"] = numbers(term.d2z_dxdy);
              } else {
                static_assert(kUnhandledShape<S>, "shape: unhandled shape term");
              }
            },
            t);
        a.push_back(std::move(to));
      }
      o["terms"] = std::move(a);
    }
    return o;
  }

  OJson aperture(const Aperture& a) const {
    OJson o;
    if (const auto* c = std::get_if<CircularAperture>(&a)) {
      o["type"] = "circular";
      o["radius"] = param(c->radius);
      if (edit_ || c->inner_radius != Param{}) o["inner_radius"] = param(c->inner_radius);
    } else if (const auto* r = std::get_if<RectangularAperture>(&a)) {
      o["type"] = "rectangular";
      o["half_width_x"] = param(r->half_width_x);
      o["half_width_y"] = param(r->half_width_y);
    } else if (const auto* e = std::get_if<EllipticalAperture>(&a)) {
      o["type"] = "elliptical";
      o["semi_axis_x"] = param(e->semi_axis_x);
      o["semi_axis_y"] = param(e->semi_axis_y);
    } else if (const auto* g = std::get_if<RegularPolygonAperture>(&a)) {
      o["type"] = "regular_polygon";
      o["sides"] = g->sides;
      o["circumradius"] = param(g->circumradius);
      if (edit_ || g->rotation_deg != 0.0) o["rotation_deg"] = num(g->rotation_deg);
    } else if (const auto* poly = std::get_if<PolygonAperture>(&a)) {
      o["type"] = "polygon";
      OJson vertices = OJson::array();
      for (const std::array<double, 2>& v : poly->vertices) {
        vertices.push_back(OJson::array({num(v[0]), num(v[1])}));
      }
      o["vertices"] = std::move(vertices);
    }
    return o;
  }

  OJson obscuration(const Obscuration& ob) const {
    OJson o;
    std::visit(
        [&](const auto& x) {
          using O = std::remove_cvref_t<decltype(x)>;
          if constexpr (std::is_same_v<O, CircularObscuration>) {
            o["type"] = "circular";
            o["radius"] = param(x.radius);
          } else if constexpr (std::is_same_v<O, RectangularObscuration>) {
            o["type"] = "rectangular";
            o["half_width_x"] = param(x.half_width_x);
            o["half_width_y"] = param(x.half_width_y);
          } else {
            static_assert(std::is_same_v<O, EllipticalObscuration>, "unhandled obscuration");
            o["type"] = "elliptical";
            o["semi_axis_x"] = param(x.semi_axis_x);
            o["semi_axis_y"] = param(x.semi_axis_y);
          }
          if (edit_ || x.decenter_x != Param{}) o["decenter_x"] = param(x.decenter_x);
          if (edit_ || x.decenter_y != Param{}) o["decenter_y"] = param(x.decenter_y);
          if constexpr (!std::is_same_v<O, CircularObscuration>) {
            if (edit_ || x.rotation_deg != 0.0) o["rotation_deg"] = num(x.rotation_deg);
          }
        },
        ob);
    return o;
  }

  OJson phase(const PhaseLayer& p) const {
    OJson o;
    if (const auto* g = std::get_if<LinearGrating>(&p)) {
      o["type"] = "linear_grating";
      o["lines_per_mm"] = param(g->lines_per_mm);
      if (edit_ || g->orientation_deg != 0.0) o["orientation_deg"] = num(g->orientation_deg);
    } else if (const auto* r = std::get_if<RadialPhase>(&p)) {
      o["type"] = "radial_phase";
      o["normalization_radius"] = param(r->normalization_radius);
      if (edit_ || !r->coefficients.empty()) o["coefficients"] = param_list(r->coefficients);
    } else if (const auto* c = std::get_if<ChirpedGrating>(&p)) {
      o["type"] = "chirped_grating";
      o["lines_per_mm"] = param_list(c->lines_per_mm);
      o["normalization_radius"] = param(c->normalization_radius);
      if (edit_ || c->orientation_deg != 0.0) o["orientation_deg"] = num(c->orientation_deg);
    }
    return o;
  }

  OJson interaction(const Interaction& i) const {
    OJson o;
    if (std::holds_alternative<Fresnel>(i)) {
      o["type"] = "fresnel";
    } else if (std::holds_alternative<IdealMirror>(i)) {
      o["type"] = "ideal_mirror";
    } else if (std::holds_alternative<IdealAntiReflection>(i)) {
      o["type"] = "ideal_anti_reflection";
    } else if (std::holds_alternative<Absorber>(i)) {
      o["type"] = "absorber";
    } else if (const auto* b = std::get_if<IdealBeamSplitter>(&i)) {
      const IdealBeamSplitter d;
      o["type"] = "ideal_beam_splitter";
      if (edit_ || b->reflectance_s != d.reflectance_s) o["reflectance_s"] = num(b->reflectance_s);
      if (edit_ || b->reflectance_p != d.reflectance_p) o["reflectance_p"] = num(b->reflectance_p);
    } else if (const auto* c = std::get_if<CoatingRef>(&i)) {
      o["type"] = "coating";
      o["name"] = c->name;
    } else if (const auto* p = std::get_if<IdealPolarizer>(&i)) {
      const IdealPolarizer d;
      o["type"] = "ideal_polarizer";
      if (edit_ || p->transmission_axis != d.transmission_axis)
        o["transmission_axis"] = vec3(p->transmission_axis);
      if (edit_ || p->extinction_ratio != d.extinction_ratio)
        o["extinction_ratio"] = num(p->extinction_ratio);
    } else if (const auto* r = std::get_if<IdealRetarder>(&i)) {
      const IdealRetarder d;
      o["type"] = "ideal_retarder";
      if (edit_ || r->fast_axis != d.fast_axis) o["fast_axis"] = vec3(r->fast_axis);
      if (edit_ || r->retardance_waves != d.retardance_waves)
        o["retardance_waves"] = num(r->retardance_waves);
    } else if (const auto* l = std::get_if<IdealLens>(&i)) {
      // ADR 0031, point 1: object_distance only when set, also in the edit form.
      o["type"] = "ideal_lens";
      o["focal_length"] = param(l->focal_length);
      if (l->object_distance) o["object_distance"] = param(*l->object_distance);
    } else if (const auto* y = std::get_if<IdealCylinderLens>(&i)) {
      o["type"] = "ideal_cylinder_lens";
      o["focal_length"] = param(y->focal_length);
      if (edit_ || y->axis_deg != 0.0) o["axis_deg"] = num(y->axis_deg);
      if (y->object_distance) o["object_distance"] = param(*y->object_distance);
    }
    return o;
  }

  OJson surface(const Surface& s) const {
    OJson o;
    o["id"] = s.id.str();
    put_pose(o, s.pose);
    // The default ShapeStack is a plane without terms. Tested directly rather than with
    // `!= ShapeStack{}`: with six base types GCC 16 at -O2 reports a false
    // -Wnull-dereference in the inlined variant comparison of the empty term lists.
    const bool default_shape = std::holds_alternative<Plane>(s.shape.base) && s.shape.terms.empty();
    if (edit_ || !default_shape) o["shape"] = shape(s.shape);
    if (s.aperture) o["aperture"] = aperture(*s.aperture);
    // The edit form writes the list always, so that a patch can add the first obscuration.
    if (edit_ || !s.obscurations.empty()) {
      OJson a = OJson::array();
      for (const Obscuration& ob : s.obscurations) a.push_back(obscuration(ob));
      o["obscurations"] = std::move(a);
    }
    if (edit_ || !s.phases.empty()) {
      OJson a = OJson::array();
      for (const PhaseLayer& p : s.phases) a.push_back(phase(p));
      o["phases"] = std::move(a);
    }
    if (s.diffraction_efficiency) {
      OJson a = OJson::array();
      for (const DiffractionEfficiency& d : *s.diffraction_efficiency) {
        OJson eo;
        eo["order"] = d.order;
        eo["efficiency"] = num(d.efficiency);
        a.push_back(std::move(eo));
      }
      o["diffraction_efficiency"] = std::move(a);
    }
    if (edit_ || !std::holds_alternative<Fresnel>(s.interaction))
      o["interaction"] = interaction(s.interaction);
    if (s.scatter) o["scatter"] = scatter(*s.scatter);
    return o;
  }

  // ADR 0060, point 1: the field "scatter" of a surface.
  static OJson scatter_model(const ScatterModel& m) {
    OJson o;
    if (const auto* l = std::get_if<LambertScatter>(&m)) {
      o["type"] = "lambert";
      o["rho"] = num(l->rho);
    } else if (const auto* g = std::get_if<GaussScatter>(&m)) {
      o["type"] = "gauss";
      o["tis"] = num(g->tis);
      o["sigma"] = num(g->sigma);
    } else if (const auto* a = std::get_if<AbgScatter>(&m)) {
      o["type"] = "abg";
      o["a"] = num(a->a);
      o["b"] = num(a->b);
      o["g"] = num(a->g);
    } else {
      o["type"] = "table";
      o["name"] = std::get<TableScatter>(m).name;
    }
    return o;
  }

  static OJson scatter(const SurfaceScatter& sc) {
    OJson o;
    if (sc.reflect) o["reflect"] = scatter_model(*sc.reflect);
    if (sc.transmit) o["transmit"] = scatter_model(*sc.transmit);
    if (sc.target) {
      OJson t;
      const ScatterTarget& target = *sc.target;
      if (const auto* e = std::get_if<ScatterTargetElement>(&target)) {
        t["element"] = e->element;
      } else {
        const auto& sp = std::get<ScatterTargetSphere>(target);
        OJson so;
        so["centre"] = vec3(sp.centre);
        so["radius"] = num(sp.radius);
        t["sphere"] = std::move(so);
      }
      o["target"] = std::move(t);
    }
    if (sc.q) o["q"] = num(*sc.q);
    return o;
  }

  OJson assembly(const Assembly& a) const {
    OJson o;
    o["type"] = "assembly";
    o["name"] = a.name;
    if (edit_ || !a.active) o["active"] = a.active;  // ADR 0049: canonical only if false
    put_pose(o, a.pose);
    OJson children = OJson::array();
    for (const Node& c : a.children) children.push_back(node(c));
    o["children"] = std::move(children);
    return o;
  }

  OJson node(const Node& n) const {
    if (const auto* a = std::get_if<Assembly>(&n.value)) return assembly(*a);
    const auto& e = std::get<Element>(n.value);
    OJson o;
    o["type"] = std::string(enum_name(e.kind, kElementKinds));
    o["name"] = e.name;
    if (edit_ || !e.active) o["active"] = e.active;  // ADR 0049: canonical only if false
    put_pose(o, e.pose);
    if (e.material && !e.segment_materials.empty()) {
      throw std::invalid_argument("element '" + e.name +
                                  "': material and segment_materials are both set");
    }
    if (e.crystal && (e.material || !e.segment_materials.empty())) {
      throw std::invalid_argument("element '" + e.name +
                                  "': crystal and isotropic material are both set");
    }
    if (e.material) {
      o["material"] = *e.material;
    } else if (!e.segment_materials.empty()) {
      OJson a = OJson::array();
      for (const std::string& m : e.segment_materials) a.push_back(m);
      o["material"] = std::move(a);
    } else if (e.crystal) {
      OJson m;
      m["ordinary"] = e.crystal->ordinary;
      m["extraordinary"] = e.crystal->extraordinary;
      o["material"] = std::move(m);
    }
    if (e.optic_axis) o["optic_axis"] = vec3(*e.optic_axis);
    OJson surfaces = OJson::array();
    for (const Surface& s : e.surfaces) surfaces.push_back(surface(s));
    o["surfaces"] = std::move(surfaces);
    return o;
  }

  OJson path(const Path& p) const {
    OJson o;
    o["name"] = p.name;
    if (p.automatic) {
      o["events"] = "auto";
      return o;
    }
    OJson events = OJson::array();
    for (const Event& e : p.events) {
      OJson eo;
      eo["surface"] = e.surface.str();
      if (edit_ || e.kind != EventKind::Refract)
        eo["kind"] = std::string(enum_name(e.kind, kEventKinds));
      if (edit_ || e.order != 0) eo["order"] = e.order;
      events.push_back(std::move(eo));
    }
    o["events"] = std::move(events);
    return o;
  }

  // ---- merit function (ADR 0030): keys in the order type, path or parameter, configuration,
  // the keys of the type, target, weight.

  OJson optimization(const Optimization& m) const {
    OJson o;
    if (edit_ || !m.operands.empty()) {
      OJson a = OJson::array();
      for (const Operand& op : m.operands) {
        a.push_back(std::visit([this](const auto& x) { return operand(x); }, op));
      }
      o["operands"] = std::move(a);
    }
    if (edit_ || !m.generators.empty()) {
      OJson a = OJson::array();
      for (const Generator& g : m.generators) {
        a.push_back(std::visit([this](const auto& x) { return generator(x); }, g));
      }
      o["generators"] = std::move(a);
    }
    return o;
  }

  static void put_configuration(OJson& o, const std::optional<std::string>& configuration) {
    if (configuration) o["configuration"] = *configuration;
  }

  /// target, then weight, or for a constraint the key "constraint" and no weight (ADR 0056,
  /// point 6; validate rejects a constraint whose weight is not 1, the writer drops it).
  void put_target_weight(OJson& o, const OperandCommon& c) const {
    o["target"] = num(c.target);
    if (c.constraint) {
      o["constraint"] = std::string(enum_name(*c.constraint, kConstraintKinds));
      return;
    }
    if (edit_ || c.weight != OperandCommon{}.weight) o["weight"] = num(c.weight);
  }

  static void put_index(OJson& o, const char* key, const std::optional<std::uint16_t>& index) {
    if (index) o[key] = *index;
  }

  static OJson selection(const std::vector<std::uint16_t>& list) {
    OJson a = OJson::array();
    for (const std::uint16_t k : list) a.push_back(k);
    return a;
  }

  OJson operand(const FirstOrderOperand& op) const {
    OJson o;
    o["type"] = std::string(enum_name(op.quantity, kFirstOrderTypes));
    o["path"] = op.path;
    put_configuration(o, op.common.configuration);
    put_index(o, "wavelength", op.wavelength);
    put_target_weight(o, op.common);
    return o;
  }

  OJson operand(const RayOperand& op) const {
    const RayOperand d;
    OJson o;
    o["type"] = op.coordinate == RayCoordinate::X ? "ray_x" : "ray_y";
    o["path"] = op.path;
    put_configuration(o, op.common.configuration);
    o["surface"] = op.surface.str();
    if (op.occurrence) o["occurrence"] = *op.occurrence;
    if (edit_ || op.field != d.field) o["field"] = op.field;
    if (edit_ || op.px != d.px) o["px"] = num(op.px);
    if (edit_ || op.py != d.py) o["py"] = num(op.py);
    put_index(o, "wavelength", op.wavelength);
    put_target_weight(o, op.common);
    return o;
  }

  OJson operand(const SpotRmsOperand& op) const {
    const SpotRmsOperand d;
    OJson o;
    o["type"] = "spot_rms";
    o["path"] = op.path;
    put_configuration(o, op.common.configuration);
    if (edit_ || op.field != d.field) o["field"] = op.field;
    put_index(o, "wavelength", op.wavelength);
    if (edit_ || op.polychromatic != d.polychromatic) o["polychromatic"] = op.polychromatic;
    if (edit_ || op.reference != d.reference) {
      o["reference"] = std::string(enum_name(op.reference, kSpotReferences));
    }
    if (edit_ || op.rings != d.rings) o["rings"] = op.rings;
    put_target_weight(o, op.common);
    return o;
  }

  OJson operand(const OpdRmsOperand& op) const {
    const OpdRmsOperand d;
    OJson o;
    o["type"] = "opd_rms";
    o["path"] = op.path;
    put_configuration(o, op.common.configuration);
    if (edit_ || op.field != d.field) o["field"] = op.field;
    put_index(o, "wavelength", op.wavelength);
    if (edit_ || op.grid != d.grid) o["grid"] = op.grid;
    put_target_weight(o, op.common);
    return o;
  }

  OJson operand(const ParamValueOperand& op) const {
    OJson o;
    o["type"] = "param_value";
    o["parameter"] = op.parameter;
    put_configuration(o, op.common.configuration);
    put_target_weight(o, op.common);
    return o;
  }

  template <class G>
  void put_generator_sampling(OJson& o, const G& g) const {
    const G d;
    if (edit_ || g.rings != d.rings) o["rings"] = g.rings;
    if (edit_ || g.arms != d.arms) o["arms"] = g.arms;
    if (edit_ || g.weight != d.weight) o["weight"] = num(g.weight);
  }

  template <class G>
  static void put_generator_head(OJson& o, const char* type, const G& g) {
    o["type"] = type;
    o["path"] = g.path;
    put_configuration(o, g.configuration);
    if (g.fields) o["fields"] = selection(*g.fields);
    if (g.wavelengths) o["wavelengths"] = selection(*g.wavelengths);
  }

  OJson generator(const SpotGenerator& g) const {
    OJson o;
    put_generator_head(o, "rms_spot", g);
    if (edit_ || g.reference != SpotGenerator{}.reference) {
      o["reference"] = std::string(enum_name(g.reference, kSpotReferences));
    }
    put_generator_sampling(o, g);
    return o;
  }

  OJson generator(const WavefrontGenerator& g) const {
    OJson o;
    put_generator_head(o, "rms_wavefront", g);
    put_generator_sampling(o, g);
    return o;
  }

  // ---- tolerance set (ADR 0035): keys in the order of point 1; an entry starts with its id,
  // then the anchor, param, segment, kind, limit, distribution.

  OJson tolerances(const ToleranceSet& t) const {
    OJson o;
    if (edit_ || t.tolerance_class != ToleranceClass::None) {
      o["class"] = std::string(enum_name(t.tolerance_class, kToleranceClasses));
    }
    if (edit_ || !t.overrides.empty()) {
      OJson a = OJson::array();
      for (const ToleranceOverride& v : t.overrides) {
        a.push_back(std::visit([this](const auto& x) { return tolerance_override(x); }, v));
      }
      o["overrides"] = std::move(a);
    }
    if (edit_ || !t.items.empty()) {
      OJson a = OJson::array();
      for (const ToleranceItem& item : t.items) a.push_back(tolerance_item(item));
      o["items"] = std::move(a);
    }
    if (edit_ || !t.compensators.empty()) {
      OJson a = OJson::array();
      for (const Compensator& k : t.compensators) {
        OJson ko;
        put_target(ko, k.target);
        ko["travel_min"] = num(k.travel_min);
        ko["travel_max"] = num(k.travel_max);
        a.push_back(std::move(ko));
      }
      o["compensators"] = std::move(a);
    }
    if (const std::optional<Optimization>& m = t.compensator_merit) {
      o["compensator_merit"] = optimization(*m);
    }
    if (edit_ || !t.criteria.empty()) {
      OJson a = OJson::array();
      for (const Criterion& k : t.criteria) a.push_back(criterion(k));
      o["criteria"] = std::move(a);
    }
    if (const std::optional<MonteCarloDefaults>& m = t.monte_carlo) {
      OJson mo = OJson::object();
      if (m->seed) mo["seed"] = *m->seed;
      if (m->trials) mo["trials"] = *m->trials;
      o["monte_carlo"] = std::move(mo);
    }
    return o;
  }

  static void put_target(OJson& o, const ToleranceTarget& t) {
    o[std::string(enum_name(t.anchor, kToleranceAnchors))] = t.name;
    if (t.param) o["param"] = *t.param;
    if (t.segment) o["segment"] = *t.segment;
    if (t.term) o["term"] = *t.term;
  }

  void put_kind_limit(OJson& o,
                      ToleranceKind kind,
                      double limit,
                      ToleranceDistribution distribution) const {
    o["kind"] = std::string(enum_name(kind, kToleranceKinds));
    o["limit"] = num(limit);
    if (edit_ || distribution != ToleranceDistribution::Normal) {
      o["distribution"] = std::string(enum_name(distribution, kToleranceDistributions));
    }
  }

  OJson tolerance_item(const ToleranceItem& item) const {
    OJson o;
    o["id"] = item.id;
    put_target(o, item.target);
    put_kind_limit(o, item.kind, item.limit, item.distribution);
    return o;
  }

  OJson tolerance_override(const ToleranceClassOverride& v) const {
    OJson o;
    o["node"] = v.node;
    o["class"] = std::string(enum_name(v.tolerance_class, kToleranceClasses));
    return o;
  }

  OJson tolerance_override(const ToleranceValueOverride& v) const {
    OJson o;
    put_target(o, v.target);
    put_kind_limit(o, v.kind, v.limit, v.distribution);
    return o;
  }

  OJson tolerance_override(const TolerancePivotOverride& v) const {
    OJson o;
    put_target(o, v.target);
    o["pivot"] = OJson::array({num(v.pivot[0]), num(v.pivot[1]), num(v.pivot[2])});
    return o;
  }

  /// A criterion: its operand without target, weight and constraint (ADR 0035, point 7; ADR
  /// 0056). Values other than target 0, weight 1 and no constraint can only come from the API;
  /// validate rejects them (tolerances.criterion_bounds), the writer drops them.
  OJson criterion(const Criterion& k) const {
    OJson o;
    o["id"] = k.id;
    OJson op = std::visit([this](const auto& x) { return operand(x); }, k.operand);
    op.erase("target");
    op.erase("weight");
    op.erase("constraint");  // ADR 0056: validate rejects it there (tolerances.criterion_bounds)
    o["operand"] = std::move(op);
    if (k.min) o["min"] = num(*k.min);
    if (k.max) o["max"] = num(*k.max);
    if (k.max_change) o["max_change"] = num(*k.max_change);
    return o;
  }

  bool edit_;
};

OJson write_tree(const System& s, detail::Form form) {
  return Writer(form).system(s);
}

}  // namespace

namespace {

System parse_with(std::string_view json_text, std::vector<Diagnostic>* warnings) {
  Json j;
  try {
    // Duplicate keys, syntax errors and number overflow (ADR 0008 addendum, ADR 0020).
    j = rtt::json::parse_strict(json_text);
  } catch (const rtt::json::StrictParseError& e) {
    throw ParseError(e.pointer(), e.message());
  }
  return read_system_tree(j, warnings);
}

std::string read_file(const std::filesystem::path& file) {
  const std::ifstream in(file, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open '" + file.string() + "'");
  std::ostringstream buffer;
  buffer << in.rdbuf();
  return buffer.str();
}

}  // namespace

model::System parse_system(std::string_view json_text, std::vector<model::Diagnostic>& warnings) {
  // Appended only when reading succeeds, so that `warnings` is unchanged if it throws.
  std::vector<Diagnostic> found;
  System s = parse_with(json_text, &found);
  warnings.insert(warnings.end(), found.begin(), found.end());
  return s;
}

model::System parse_system(std::string_view json_text) {
  return parse_with(json_text, nullptr);
}

model::System load_system(const std::filesystem::path& file,
                          std::vector<model::Diagnostic>& warnings) {
  return parse_system(read_file(file), warnings);
}

model::System load_system(const std::filesystem::path& file) {
  return parse_system(read_file(file));
}

std::string to_json(const model::System& system) {
  return detail::format_canonical(write_tree(system, detail::Form::Canonical));
}

model::System detail::read_system(const nlohmann::json& j) {
  return read_system_tree(j, nullptr);
}

nlohmann::ordered_json detail::write_system(const model::System& s, Form form) {
  return write_tree(s, form);
}

nlohmann::json detail::plain(const nlohmann::ordered_json& j) {
  switch (j.type()) {
    case nlohmann::ordered_json::value_t::object: {
      Json o = Json::object();
      for (const auto& item : j.items()) o[item.key()] = plain(item.value());
      return o;
    }
    case nlohmann::ordered_json::value_t::array: {
      Json a = Json::array();
      for (const auto& v : j) a.push_back(plain(v));
      return a;
    }
    case nlohmann::ordered_json::value_t::string:
      return j.get<std::string>();
    case nlohmann::ordered_json::value_t::boolean:
      return j.get<bool>();
    case nlohmann::ordered_json::value_t::number_integer:
      return j.get<std::int64_t>();
    case nlohmann::ordered_json::value_t::number_unsigned:
      return j.get<std::uint64_t>();
    case nlohmann::ordered_json::value_t::number_float:
      return j.get<double>();
    default:
      return nullptr;
  }
}

void save_system(const model::System& system, const std::filesystem::path& file) {
  const std::string text = to_json(system);
  std::ofstream out(file, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot write '" + file.string() + "'");
  out << text;
  if (!out) throw std::runtime_error("write failed for '" + file.string() + "'");
}

}  // namespace rtt::io
