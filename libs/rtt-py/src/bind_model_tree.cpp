// Read access to the model tree (#82, ADR 0024 point 1): immutable typed copies of every model
// type below System. The classes have no constructor and only read-only attributes; System
// hands out copies (bind_model.cpp), so an object stays valid when the System changes or is
// freed.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "bindings.hpp"
#include "rtt/io/result_names.hpp"
#include "rtt/model/element.hpp"
#include "rtt/model/nonsequential.hpp"
#include "rtt/model/optimization.hpp"
#include "rtt/model/param.hpp"
#include "rtt/model/path.hpp"
#include "rtt/model/pose.hpp"
#include "rtt/model/surface.hpp"
#include "rtt/model/system.hpp"
#include "rtt/model/tolerance.hpp"
#include "rtt/nonseq/trace.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace rtt::py {
namespace {

/// Read-only (n, 3) NumPy copy of a flat list of n triples (a copy owned by the array).
template <typename T>
nb::ndarray<nb::numpy, const T, nb::ndim<2>, nb::c_contig> triples(const std::vector<T>& flat) {
  auto data = std::make_unique<std::vector<T>>(flat);
  const T* values = data->data();
  const std::size_t shape[2] = {flat.size() / 3, 3};
  return {values, 2, shape, owning_capsule(std::move(data))};
}

/// A read-only class: value equality, not hashable (it holds lists), no constructor.
template <typename T>
nb::class_<T> read_only_class(nb::module_& m, const char* name, const char* doc) {
  nb::class_<T> cls(m, name, doc);
  cls.def("__eq__", &equal<T>, "other"_a);
  cls.attr("__hash__") = nb::none();
  return cls;
}

/// The reference form {"surface": "<id>"} of the file (ADR 0038, point 1) as a typed copy, so
/// that the tree mirrors the file (ADR 0024); also for aperture.stop (ADR 0039).
struct SurfaceReference {
  std::string surface;  ///< the SurfaceId
  bool operator==(const SurfaceReference&) const = default;
};

/// Children of an assembly as the alternatives themselves (Assembly or Element).
std::vector<std::variant<model::Assembly, model::Element>> children(const model::Assembly& a) {
  std::vector<std::variant<model::Assembly, model::Element>> out;
  out.reserve(a.children.size());
  for (const model::Node& n : a.children) {
    out.push_back(std::visit(
        [](const auto& v) -> std::variant<model::Assembly, model::Element> { return v; }, n.value));
  }
  return out;
}

/// target, weight, configuration and constraint of an operand as attributes of its own (file
/// keys of the same names, ADR 0030 point 2, ADR 0056 point 6).
template <typename T>
void common_attributes(nb::class_<T>& cls) {
  cls.def_prop_ro(
         "target", [](const T& o) { return o.common.target; },
         "Target in the unit of the operand's value.")
      .def_prop_ro(
          "weight", [](const T& o) { return o.common.weight; },
          "Weight w >= 0 of the residual sqrt(w) (value - target).")
      .def_prop_ro(
          "configuration", [](const T& o) { return o.common.configuration; },
          "Name of a configuration; None: configuration 0.")
      .def_prop_ro(
          "constraint", [](const T& o) { return o.common.constraint; },
          "ConstraintKind of an exact constraint (value = target, ADR 0056; then weight is 1 "
          "and unused); None: an ordinary weighted operand.");
}

/// The merit function (ADR 0030, points 2-4; #162 part B). The defaults are those of
/// rtt/model/optimization.hpp.
void bind_optimization(nb::module_& m) {
  nb::enum_<model::ConstraintKind>(m, "ConstraintKind",
                                   "Kind of an exact constraint (ADR 0056; file key constraint).")
      .value("EQUAL", model::ConstraintKind::Equal, "value = target exactly (file: equal).");
  nb::enum_<model::FirstOrderQuantity>(m, "FirstOrderQuantity",
                                       "Paraxial quantity of a first-order operand.")
      .value("EFL", model::FirstOrderQuantity::Efl, "effective focal length, mm (file: \"efl\")")
      .value("BFL", model::FirstOrderQuantity::Bfl, "back focal length, mm (file: \"bfl\")")
      .value("IMAGE_F_NUMBER", model::FirstOrderQuantity::ImageFNumber,
             "image-space F-number, dimensionless (file: \"image_fnumber\")")
      .value("MAGNIFICATION", model::FirstOrderQuantity::Magnification,
             "paraxial magnification, dimensionless (file: \"magnification\")");
  nb::enum_<model::RayCoordinate>(m, "RayCoordinate", "Coordinate of a ray operand.")
      .value("X", model::RayCoordinate::X, "x in mm (file: \"ray_x\")")
      .value("Y", model::RayCoordinate::Y, "y in mm (file: \"ray_y\")");
  nb::enum_<model::SpotReference>(m, "SpotReference", "Reference point of a spot RMS.")
      .value("CENTROID", model::SpotReference::Centroid, "the centroid (file: \"centroid\")")
      .value("CHIEF", model::SpotReference::Chief, "the chief ray (file: \"chief\")");

  auto first_order = read_only_class<model::FirstOrderOperand>(
      m, "FirstOrderOperand",
      "A paraxial quantity of a path (file types efl, bfl, image_fnumber, magnification; "
      "read-only copy).");
  common_attributes(first_order);
  first_order.def_ro("quantity", &model::FirstOrderOperand::quantity, "The quantity.")
      .def_ro("path", &model::FirstOrderOperand::path, "Name of a path.")
      .def_ro("wavelength", &model::FirstOrderOperand::wavelength,
              "Wavelength index; None: the reference wavelength.");

  auto ray = read_only_class<model::RayOperand>(
      m, "RayOperand",
      "x or y of a real ray in mm in the local coordinates of a surface (file types ray_x, "
      "ray_y; read-only copy).");
  common_attributes(ray);
  ray.def_ro("coordinate", &model::RayOperand::coordinate, "X or Y.")
      .def_ro("path", &model::RayOperand::path, "Name of a path.")
      .def_prop_ro(
          "surface", [](const model::RayOperand& o) { return o.surface.str(); },
          "Id of a surface on the path.")
      .def_ro("occurrence", &model::RayOperand::occurrence,
              "Which event at the surface (0-based) if the path meets it more than once; None: "
              "it meets it once.")
      .def_ro("field", &model::RayOperand::field, "Field index.")
      .def_ro("px", &model::RayOperand::px,
              "Normalised pupil x (unit circle: rim of the paraxial entrance pupil).")
      .def_ro("py", &model::RayOperand::py, "Normalised pupil y, +y meridional.")
      .def_ro("wavelength", &model::RayOperand::wavelength,
              "Wavelength index; None: the reference wavelength.");

  auto spot = read_only_class<model::SpotRmsOperand>(
      m, "SpotRmsOperand",
      "RMS spot radius of one field in mm (file type spot_rms; read-only copy).");
  common_attributes(spot);
  spot.def_ro("path", &model::SpotRmsOperand::path, "Name of a path.")
      .def_ro("field", &model::SpotRmsOperand::field, "Field index.")
      .def_ro("wavelength", &model::SpotRmsOperand::wavelength,
              "Wavelength index; None: the reference wavelength, or all if polychromatic.")
      .def_ro("polychromatic", &model::SpotRmsOperand::polychromatic,
              "True: all wavelengths with their weights.")
      .def_ro("reference", &model::SpotRmsOperand::reference, "Centroid or chief ray.")
      .def_ro("rings", &model::SpotRmsOperand::rings, "Rings of the hexapolar pupil.");

  auto opd = read_only_class<model::OpdRmsOperand>(
      m, "OpdRmsOperand",
      "RMS wavefront error of one field in waves (file type opd_rms; read-only copy).");
  common_attributes(opd);
  opd.def_ro("path", &model::OpdRmsOperand::path, "Name of a path.")
      .def_ro("field", &model::OpdRmsOperand::field, "Field index.")
      .def_ro("wavelength", &model::OpdRmsOperand::wavelength,
              "Wavelength index; None: the reference wavelength.")
      .def_ro("grid", &model::OpdRmsOperand::grid, "Points per side of the pupil grid.");

  auto value = read_only_class<model::ParamValueOperand>(
      m, "ParamValueOperand",
      "Value of a parameter row in a configuration (file type param_value; read-only copy).");
  common_attributes(value);
  value.def_ro("parameter", &model::ParamValueOperand::parameter, "Name of a parameter row.");

  read_only_class<model::SpotGenerator>(
      m, "SpotGenerator",
      "Spot generator: two residuals per ray, target 0 (file type rms_spot; read-only copy).")
      .def_ro("path", &model::SpotGenerator::path, "Name of a path.")
      .def_ro("configuration", &model::SpotGenerator::configuration,
              "Name of a configuration; None: configuration 0.")
      .def_ro("fields", &model::SpotGenerator::fields, "Field indices; None: all fields.")
      .def_ro("wavelengths", &model::SpotGenerator::wavelengths,
              "Wavelength indices; None: all wavelengths.")
      .def_ro("reference", &model::SpotGenerator::reference, "Centroid or chief ray.")
      .def_ro("rings", &model::SpotGenerator::rings, "Gauss-Legendre rings in rho^2.")
      .def_ro("arms", &model::SpotGenerator::arms, "Arms per ring.")
      .def_ro("weight", &model::SpotGenerator::weight, "Weight >= 0.");

  read_only_class<model::WavefrontGenerator>(
      m, "WavefrontGenerator",
      "Wavefront generator: one residual per ray in waves, target 0 (file type rms_wavefront; "
      "read-only copy).")
      .def_ro("path", &model::WavefrontGenerator::path, "Name of a path.")
      .def_ro("configuration", &model::WavefrontGenerator::configuration,
              "Name of a configuration; None: configuration 0.")
      .def_ro("fields", &model::WavefrontGenerator::fields, "Field indices; None: all fields.")
      .def_ro("wavelengths", &model::WavefrontGenerator::wavelengths,
              "Wavelength indices; None: all wavelengths.")
      .def_ro("rings", &model::WavefrontGenerator::rings, "Gauss-Legendre rings in rho^2.")
      .def_ro("arms", &model::WavefrontGenerator::arms, "Arms per ring.")
      .def_ro("weight", &model::WavefrontGenerator::weight, "Weight >= 0.");

  read_only_class<model::Optimization>(m, "Optimization",
                                       "The merit function (ADR 0030; read-only copy).")
      .def_ro("operands", &model::Optimization::operands, "Operands in file order.")
      .def_ro("generators", &model::Optimization::generators, "Generators in file order.");
}

/// The anchor of a tolerance target as one attribute per file key (ADR 0035, points 2 and 3):
/// the name at the key of the anchor, None at the others.
template <typename T>
void anchor_attribute(nb::class_<T>& cls,
                      const char* key,
                      model::ToleranceAnchor anchor,
                      const char* doc) {
  cls.def_prop_ro(
      key,
      [anchor](const T& o) -> std::optional<std::string> {
        if (o.target.anchor != anchor) return std::nullopt;
        return o.target.name;
      },
      doc);
}

template <typename T>
void surface_node_attributes(nb::class_<T>& cls) {
  anchor_attribute(cls, "surface", model::ToleranceAnchor::Surface,
                   "Id of the target surface; None if the target is not a surface.");
  anchor_attribute(cls, "node", model::ToleranceAnchor::Node,
                   "Name of the target element or assembly; None if the target is not a node.");
}

template <typename T>
void row_attribute(nb::class_<T>& cls) {
  anchor_attribute(cls, "parameter", model::ToleranceAnchor::Parameter,
                   "Name of the target row of the parameter table; None if the target is not a "
                   "row.");
}

template <typename T>
void param_attribute(nb::class_<T>& cls) {
  cls.def_prop_ro(
      "param", [](const T& o) { return o.target.param; },
      "JSON pointer of a Param relative to the anchor's object in the edit form, e.g. "
      "\"/shape/base/conic\"; None without.");
}

template <typename T>
void segment_attribute(nb::class_<T>& cls) {
  cls.def_prop_ro(
      "segment", [](const T& o) { return o.target.segment; },
      "0-based segment of an element with several materials (index and abbe); None without.");
}

/// The tolerance set (ADR 0035; #253). The defaults are those of rtt/model/tolerance.hpp.
void bind_tolerances(nb::module_& m) {
  nb::enum_<model::ToleranceKind>(m, "ToleranceKind",
                                  "What a tolerance changes (ADR 0035, point 2).")
      .value("RADIUS", model::ToleranceKind::Radius, "R' = R + dR, mm (file: \"radius\")")
      .value("CURVATURE_RELATIVE", model::ToleranceKind::CurvatureRelative,
             "C' = C (1 + d), dimensionless (file: \"curvature_relative\")")
      .value("CONIC", model::ToleranceKind::Conic, "conic constant k' = k + dk (file: \"conic\")")
      .value("THICKNESS", model::ToleranceKind::Thickness,
             "offset on pose.position[2] of the target, mm (file: \"thickness\")")
      .value("PARAM", model::ToleranceKind::Param,
             "offset on the value of the attached Param (file: \"param\")")
      .value("PARAMETER", model::ToleranceKind::Parameter,
             "offset on a row of the parameter table (file: \"parameter\")")
      .value("DECENTER_X", model::ToleranceKind::DecenterX,
             "rigid shift along x of the nominal frame, mm (file: \"decenter_x\")")
      .value("DECENTER_Y", model::ToleranceKind::DecenterY,
             "rigid shift along y of the nominal frame, mm (file: \"decenter_y\")")
      .value("SHIFT_Z", model::ToleranceKind::ShiftZ,
             "rigid shift along z of the nominal frame, mm (file: \"shift_z\")")
      .value("TILT_X_DEG", model::ToleranceKind::TiltXDeg,
             "rigid rotation about x through the pivot, degree (file: \"tilt_x_deg\")")
      .value("TILT_Y_DEG", model::ToleranceKind::TiltYDeg,
             "rigid rotation about y through the pivot, degree (file: \"tilt_y_deg\")")
      .value("TILT_Z_DEG", model::ToleranceKind::TiltZDeg,
             "rigid rotation about z through the pivot, degree (file: \"tilt_z_deg\")")
      .value("INDEX", model::ToleranceKind::Index, "dn_d, dimensionless (file: \"index\")")
      .value("ABBE", model::ToleranceKind::Abbe, "dnu_d, dimensionless (file: \"abbe\")")
      .value("ZERNIKE", model::ToleranceKind::Zernike,
             "Zernike surface error a_j in mm of the Noll term `term` on a surface, normalized to "
             "the semi-diameter of its aperture (file: \"zernike\")");
  nb::enum_<model::ToleranceDistribution>(m, "ToleranceDistribution",
                                          "Distribution of a tolerance within [-T, T].")
      .value("NORMAL", model::ToleranceDistribution::Normal,
             "sigma = T/2, truncated at +-T (file: \"normal\")")
      .value("UNIFORM", model::ToleranceDistribution::Uniform,
             "uniform on [-T, T] (file: \"uniform\")")
      .value("ENDPOINT", model::ToleranceDistribution::Endpoint,
             "-T or +T with probability 1/2 each (file: \"endpoint\")");
  nb::enum_<model::ToleranceClass>(m, "ToleranceClass",
                                   "Tolerance class (ADR 0035, point 5); file key \"class\".")
      .value("NONE", model::ToleranceClass::None, "no generated items (file: \"none\")")
      .value("COARSE", model::ToleranceClass::Coarse, "(file: \"coarse\")")
      .value("NORMAL", model::ToleranceClass::Normal, "(file: \"normal\")")
      .value("PRECISE", model::ToleranceClass::Precise, "(file: \"precise\")");

  auto item = read_only_class<model::ToleranceItem>(
      m, "ToleranceItem", "An explicit tolerance (ADR 0035, point 2; read-only copy).");
  item.def_ro("id", &model::ToleranceItem::id,
              "Id; determines the random sequence of the item (ADR 0036).");
  surface_node_attributes(item);
  row_attribute(item);
  param_attribute(item);
  segment_attribute(item);
  item.def_prop_ro(
      "term", [](const model::ToleranceItem& o) { return o.target.term; },
      "Noll index j of the kind zernike (2 ... 231, ADR 0051); None for the other kinds.");
  item.def_ro("kind", &model::ToleranceItem::kind, "What the tolerance changes.")
      .def_ro("limit", &model::ToleranceItem::limit,
              "Limit T > 0 in the unit of the kind; the perturbation lies in [-T, T].")
      .def_ro("distribution", &model::ToleranceItem::distribution, "Distribution in [-T, T].");

  read_only_class<model::ToleranceClassOverride>(
      m, "ToleranceClassOverride",
      "Another class for a node and its subtree; NONE switches generation off (read-only copy).")
      .def_ro("node", &model::ToleranceClassOverride::node, "Name of an element or assembly.")
      .def_ro("tolerance_class", &model::ToleranceClassOverride::tolerance_class,
              "The class (file key \"class\").");

  auto value = read_only_class<model::ToleranceValueOverride>(
      m, "ToleranceValueOverride",
      "A single value for one generated kind at one node or surface (read-only copy).");
  surface_node_attributes(value);
  segment_attribute(value);
  value.def_ro("kind", &model::ToleranceValueOverride::kind, "The generated kind.")
      .def_ro("limit", &model::ToleranceValueOverride::limit, "Limit T > 0.")
      .def_ro("distribution", &model::ToleranceValueOverride::distribution,
              "Distribution in [-T, T].");

  auto pivot = read_only_class<model::TolerancePivotOverride>(
      m, "TolerancePivotOverride",
      "The pivot of the tilts of one node or surface, not inherited (read-only copy).");
  surface_node_attributes(pivot);
  pivot.def_ro("pivot", &model::TolerancePivotOverride::pivot,
               "Pivot [x, y, z] in mm in the coordinates of the target.");

  auto compensator = read_only_class<model::Compensator>(
      m, "Compensator",
      "An unbound Param or a row of the form value that the compensation may move (ADR 0035, "
      "point 6; read-only copy).");
  surface_node_attributes(compensator);
  row_attribute(compensator);
  param_attribute(compensator);
  compensator
      .def_ro("travel_min", &model::Compensator::travel_min,
              "Lower travel (< 0) relative to the value of the trial, unit of the target.")
      .def_ro("travel_max", &model::Compensator::travel_max,
              "Upper travel (> 0) relative to the value of the trial, unit of the target.");

  read_only_class<model::Criterion>(
      m, "Criterion",
      "An operand with bounds on its value (ADR 0035, point 7); its target is 0 and its weight "
      "1 (read-only copy).")
      .def_ro("id", &model::Criterion::id, "Id, unique among the criteria.")
      .def_ro("operand", &model::Criterion::operand, "The operand (ADR 0030).")
      .def_ro("min", &model::Criterion::min, "Absolute lower bound; None without.")
      .def_ro("max", &model::Criterion::max, "Absolute upper bound; None without.")
      .def_ro("max_change", &model::Criterion::max_change,
              "Bound on |value - nominal value|; None without.");

  read_only_class<model::MonteCarloDefaults>(
      m, "MonteCarloDefaults", "Defaults of a Monte Carlo run (ADR 0035, point 8; read-only copy).")
      .def_ro("seed", &model::MonteCarloDefaults::seed, "Seed; None without.")
      .def_ro("trials", &model::MonteCarloDefaults::trials, "Number of trials; None without.");

  read_only_class<model::ToleranceSet>(m, "ToleranceSet",
                                       "The tolerance set (ADR 0035; read-only copy).")
      .def_ro("tolerance_class", &model::ToleranceSet::tolerance_class,
              "Class of the system (file key \"class\").")
      .def_ro("overrides", &model::ToleranceSet::overrides,
              "Overrides in file order: ToleranceClassOverride, ToleranceValueOverride or "
              "TolerancePivotOverride.")
      .def_ro("items", &model::ToleranceSet::items, "Explicit items in file order.")
      .def_ro("compensators", &model::ToleranceSet::compensators, "Compensators in file order.")
      .def_ro("compensator_merit", &model::ToleranceSet::compensator_merit,
              "Merit function of the compensators; None: the system's optimization is used.")
      .def_ro("criteria", &model::ToleranceSet::criteria, "Criteria in file order.")
      .def_ro("monte_carlo", &model::ToleranceSet::monte_carlo,
              "Monte Carlo defaults; None without.");
}

/// Kind of a detector as the file key "kind" names it (ADR 0057, point 7); the model tells it by
/// the class (IrradianceDetectorSpec or IntensityDetectorSpec). The same enum is the kind of a
/// detector field of NonseqResult (ADR 0057, Nachtrag PR 6).
using nonseq::DetectorKind;

/// The section "nonsequential" (schema 0.14, ADR 0057, point 9; #450, decisions 13, 14, 16).
void bind_nonsequential(nb::module_& m) {
  nb::enum_<model::NonseqSplitting>(m, "NonseqSplitting",
                                    "How a non-sequential ray continues at a hit with several "
                                    "branches (ADR 0057, point 4).")
      .value("MONTE_CARLO", model::NonseqSplitting::MonteCarlo,
             "One branch, chosen by its weight (file \"monte_carlo\").")
      .value("FULL", model::NonseqSplitting::Full, "Every branch with weight > 0 (file \"full\").");
  nb::enum_<model::SourceKind>(m, "SourceKind", "Kind of a source (file key \"kind\").")
      .value("POINT", model::SourceKind::Point, "Point, uniform in a cone (file \"point\").")
      .value("COLLIMATED", model::SourceKind::Collimated,
             "Along the local +z axis over a shape (file \"collimated\").")
      .value("LAMBERT", model::SourceKind::Lambert,
             "Cosine-weighted directions over a shape (file \"lambert\").");
  nb::enum_<model::SourceSampling>(m, "SourceSampling",
                                   "How the start rays of a source are sampled.")
      .value("RANDOM", model::SourceSampling::Random,
             "Philox-4x32-10 with the seed (file \"random\").")
      .value("GRID", model::SourceSampling::Grid,
             "Cell centres of a regular grid (file \"grid\").");
  nb::enum_<model::RimInteraction>(m, "RimInteraction",
                                   "Interaction of the generated mantle of a body.")
      .value("FRESNEL", model::RimInteraction::Fresnel, "Fresnel (file \"fresnel\", the default).")
      .value("ABSORBER", model::RimInteraction::Absorber, "Absorbs (file \"absorber\").");
  // Names from rtt/io/result_names.hpp, shared with the C++ result writer (ADR 0052).
  nb::enum_<DetectorKind>(m, "DetectorKind", "Kind of a detector (file key \"kind\").")
      .value(io::result_name(DetectorKind::Irradiance).data(), DetectorKind::Irradiance,
             "IrradianceDetectorSpec (file \"irradiance\").")
      .value(io::result_name(DetectorKind::Intensity).data(), DetectorKind::Intensity,
             "IntensityDetectorSpec (file \"intensity\").");

  read_only_class<model::SourceCircle>(
      m, "SourceCircle", "Emitting disc of a source (file type \"circular\"; read-only copy).")
      .def_ro("radius", &model::SourceCircle::radius, "Radius in mm.");
  read_only_class<model::SourceRectangle>(
      m, "SourceRectangle",
      "Emitting rectangle of a source (file type \"rectangular\"; read-only copy).")
      .def_ro("half_width_x", &model::SourceRectangle::half_width_x, "Half width along x in mm.")
      .def_ro("half_width_y", &model::SourceRectangle::half_width_y, "Half width along y in mm.");

  read_only_class<model::NonseqSource>(
      m, "NonseqSource",
      "A source of the non-sequential tracer (ADR 0057, point 6; read-only copy).")
      .def_ro("name", &model::NonseqSource::name, "Name, unique among the sources.")
      .def_ro("kind", &model::NonseqSource::kind, "SourceKind.")
      .def_ro("pose", &model::NonseqSource::pose,
              "Local source coordinates -> frame of relative_to (plain numbers, decision 14 on "
              "#450); the rays leave along the local +z axis.")
      .def_ro("relative_to", &model::NonseqSource::relative_to,
              "JSON pointer of the node whose global frame the pose is relative to; None: global.")
      .def_ro(
          "shape", &model::NonseqSource::shape,
          "SourceCircle or SourceRectangle of a collimated or Lambert source; None for a point.")
      .def_ro("max_angle_deg", &model::NonseqSource::max_angle_deg,
              "Cone half-angle in degree of a point (None: 180) or Lambert source (None: 90).")
      .def_ro("power", &model::NonseqSource::power, "Power in W.")
      .def_ro("rays", &model::NonseqSource::rays, "Start rays per wavelength.")
      .def_ro("sampling", &model::NonseqSource::sampling, "SourceSampling.")
      .def_ro("wavelengths", &model::NonseqSource::wavelengths,
              "Indices of the system wavelengths; empty: all.");

  read_only_class<model::IrradianceDetectorSpec>(
      m, "IrradianceDetectorSpec",
      "Irradiance detector on the surface of a detector element (ADR 0057, point 7; read-only "
      "copy).")
      .def_ro("name", &model::IrradianceDetectorSpec::name, "Name, unique among the detectors.")
      .def_prop_ro(
          "kind", [](const model::IrradianceDetectorSpec&) { return DetectorKind::Irradiance; },
          "DetectorKind.IRRADIANCE.")
      .def_prop_ro(
          "surface", [](const model::IrradianceDetectorSpec& d) { return d.surface.str(); },
          "Id of the detector surface.")
      .def_ro("pixels", &model::IrradianceDetectorSpec::pixels,
              "[n_x, n_y], pixels along local x and y.")
      .def_ro("transparent", &model::IrradianceDetectorSpec::transparent,
              "True: counts and lets the ray pass; False: absorbs.");

  read_only_class<model::IntensityDetectorSpec>(
      m, "IntensityDetectorSpec",
      "Polar intensity detector in the far field (ADR 0057, point 7; read-only copy).")
      .def_ro("name", &model::IntensityDetectorSpec::name, "Name, unique among the detectors.")
      .def_prop_ro(
          "kind", [](const model::IntensityDetectorSpec&) { return DetectorKind::Intensity; },
          "DetectorKind.INTENSITY.")
      .def_ro("pose", &model::IntensityDetectorSpec::pose,
              "theta from the local +z axis, phi from the local +x axis; only the rotation counts.")
      .def_ro("relative_to", &model::IntensityDetectorSpec::relative_to,
              "JSON pointer of the node whose global frame the pose is relative to; None: global.")
      .def_ro("theta_max_deg", &model::IntensityDetectorSpec::theta_max_deg,
              "Largest theta in degree.")
      .def_ro("bins", &model::IntensityDetectorSpec::bins, "[n_theta, n_phi].");

  read_only_class<model::HenyeyGreenstein>(
      m, "HenyeyGreenstein",
      "Henyey-Greenstein phase function of the volume scattering (schema 0.18, ADR 0062; "
      "read-only copy).")
      .def_ro("g", &model::HenyeyGreenstein::g,
              "Mean cosine <cos theta> of the deflection angle, in (-1, 1); g > 0 scatters "
              "forward, g = 0 isotropically.");
  read_only_class<model::VolumeScatter>(
      m, "VolumeScatter",
      "Scattering in the volume of a non-sequential body or mesh (schema 0.18, ADR 0062; "
      "read-only copy). Only the non-sequential tracer sees it; absorption stays with the "
      "complex index of the material.")
      .def_ro("mu_s", &model::VolumeScatter::mu_s,
              "Scattering coefficient in 1/mm, the same for all wavelengths.")
      .def_ro("phase", &model::VolumeScatter::phase, "Phase function: HenyeyGreenstein.");
  read_only_class<model::NonseqBody>(m, "NonseqBody",
                                     "Options of a lens or plate body (read-only copy).")
      .def_ro("element", &model::NonseqBody::element, "Name of the element.")
      .def_ro("rim", &model::NonseqBody::rim, "RimInteraction of the generated mantle.")
      .def_ro("volume_scatter", &model::NonseqBody::volume_scatter,
              "VolumeScatter in all segments of the body (schema 0.18, ADR 0062), or None.");
  read_only_class<model::NonseqStop>(m, "NonseqStop", "Options of a stop (read-only copy).")
      .def_ro("element", &model::NonseqStop::element, "Name of the Stop element.")
      .def_ro("screen_scale", &model::NonseqStop::screen_scale,
              "Outer size of the absorbing screen / aperture size.");

  read_only_class<model::NonseqMesh>(
      m, "NonseqMesh",
      "Closed triangle mesh body of the non-sequential tracer (schema 0.17, ADR 0061; read-only "
      "copy): its material inside, the environment outside; only the non-sequential tracer sees "
      "it.")
      .def_ro("name", &model::NonseqMesh::name, "Name, unique among the meshes.")
      .def_ro("pose", &model::NonseqMesh::pose,
              "Mesh coordinates -> frame of relative_to (plain numbers, mm and degree).")
      .def_ro("relative_to", &model::NonseqMesh::relative_to,
              "JSON pointer of the node whose global frame the pose is relative to; None: global.")
      .def_ro("material", &model::NonseqMesh::material,
              "Material reference inside the mesh; None for an absorber or ideal mirror.")
      .def_ro("crystal", &model::NonseqMesh::crystal,
              "CrystalMaterial if the file names a crystal (rejected by validate), else None.")
      .def_ro("interaction", &model::NonseqMesh::interaction,
              "Fresnel, Absorber, IdealMirror or CoatingRef (the coating on the material).")
      .def_ro("scatter", &model::NonseqMesh::scatter, "SurfaceScatter as at a surface, or None.")
      .def_ro("volume_scatter", &model::NonseqMesh::volume_scatter,
              "VolumeScatter inside the mesh (schema 0.18, ADR 0062), or None.")
      .def_prop_ro(
          "nodes", [](const model::NonseqMesh& x) { return triples(x.nodes); },
          nb::rv_policy::reference,
          "Vertices as a read-only float64 array (N, 3) in mm, mesh coordinates (a copy).")
      .def_prop_ro(
          "triangles", [](const model::NonseqMesh& x) { return triples(x.triangles); },
          nb::rv_policy::reference,
          "Triangles as a read-only uint32 array (M, 3) of 0-based vertex indices, "
          "counter-clockwise seen from outside (a copy).");
  read_only_class<model::Nonsequential>(
      m, "Nonsequential",
      "The section nonsequential (schema 0.14, ADR 0057, point 9; read-only copy).")
      .def_ro("splitting", &model::Nonsequential::splitting, "NonseqSplitting.")
      .def_ro("seed", &model::Nonsequential::seed, "Seed of the random generator.")
      .def_ro("max_depth", &model::Nonsequential::max_depth,
              "A branch ends after this many events.")
      .def_ro("min_relative_power", &model::Nonsequential::min_relative_power,
              "A branch ends below this share of its start weight.")
      .def_ro("report_min_share", &model::Nonsequential::report_min_share,
              "Smallest share of the source power a path needs for the report.")
      .def_ro("scatter_rays", &model::Nonsequential::scatter_rays,
              "Samples per scattered branch with splitting full (schema 0.16, ADR 0060).")
      .def_ro("roulette_threshold", &model::Nonsequential::roulette_threshold,
              "Russian roulette below this weight; None: off (schema 0.16, ADR 0060).")
      .def_ro("sources", &model::Nonsequential::sources, "NonseqSource list in file order.")
      .def_ro("detectors", &model::Nonsequential::detectors,
              "IrradianceDetectorSpec or IntensityDetectorSpec in file order.")
      .def_ro("bodies", &model::Nonsequential::bodies, "NonseqBody list in file order.")
      .def_ro("stops", &model::Nonsequential::stops, "NonseqStop list in file order.")
      .def_ro("meshes", &model::Nonsequential::meshes, "NonseqMesh list in file order.");
}

}  // namespace

void bind_model_tree(nb::module_& m) {
  nb::enum_<model::ElementKind>(m, "ElementKind", "Kind of an element (file key \"type\").")
      .value("LENS", model::ElementKind::Lens,
             ">= 2 surfaces, one material per segment (cemented groups allowed)")
      .value("MIRROR", model::ElementKind::Mirror,
             ">= 1 surface, substrate material optional (shorthand `material` only)")
      .value("PLATE", model::ElementKind::Plate,
             ">= 2 plane surfaces, one material per segment (plates, cubes, prisms)")
      .value("THIN_ELEMENT", model::ElementKind::ThinElement,
             "exactly 1 surface without thickness (ideal polarizer, retarder, splitter)")
      .value("STOP", model::ElementKind::Stop, "exactly 1 surface, aperture stop")
      .value("DETECTOR", model::ElementKind::Detector, "exactly 1 surface");

  // Names from rtt/io/result_names.hpp, shared with the C++ result writer (ADR 0052).
  nb::enum_<model::EventKind>(m, "EventKind", "What a ray does at the surface of an event.")
      .value(io::result_name(model::EventKind::Refract).data(), model::EventKind::Refract,
             "refraction into the next medium")
      .value(io::result_name(model::EventKind::Reflect).data(), model::EventKind::Reflect,
             "reflection")
      .value(io::result_name(model::EventKind::Transmit).data(), model::EventKind::Transmit,
             "pass without refraction (thin element, detector)")
      .value(io::result_name(model::EventKind::Ordinary).data(), model::EventKind::Ordinary,
             "ordinary ray in a uniaxial crystal")
      .value(io::result_name(model::EventKind::Extraordinary).data(),
             model::EventKind::Extraordinary, "extraordinary ray in a uniaxial crystal");

  nb::enum_<model::FieldType>(m, "FieldType", "Meaning of the field values x and y.")
      .value("ANGLE_DEG", model::FieldType::AngleDeg, "field angle in degree")
      .value("OBJECT_HEIGHT", model::FieldType::ObjectHeight, "object height in mm")
      .value("PARAXIAL_IMAGE_HEIGHT", model::FieldType::ParaxialImageHeight,
             "paraxial image height in mm");

  nb::enum_<model::SystemApertureType>(m, "SystemApertureType",
                                       "What the value of the system aperture means.")
      .value("ENTRANCE_PUPIL_DIAMETER", model::SystemApertureType::EntrancePupilDiameter,
             "entrance pupil diameter in mm (file: \"epd\")")
      .value("IMAGE_SPACE_F_NUMBER", model::SystemApertureType::ImageSpaceFNumber,
             "image-space F-number at infinite conjugates, EPD = |EFL| / F#, also for a finite "
             "object; dimensionless (file: \"image_fnumber\")")
      .value("OBJECT_SPACE_NA", model::SystemApertureType::ObjectSpaceNA,
             "object-space numerical aperture NA, dimensionless, finite objects only, read "
             "paraxially: the paraxial marginal slope from the axial object point is u = NA / n, "
             "n the index of object space (Greivenkamp, OPTI-502, Sec. 9, p. 9-34: "
             "NA = n sin U ~ n u). With paraxial aiming the marginal ray has tan U = NA / n; with "
             "real aiming it hits the paraxial stop edge R_s, and its tan U differs from NA / n "
             "by the pupil aberration; SystemAperture.reading REAL reads it as n sin U = NA for "
             "the aiming instead (ADR 0040); file: \"object_na\"")
      .value("STOP_SIZE", model::SystemApertureType::StopSize,
             "the stop aperture as defined; the value is not used (file: \"stop_size\")");

  nb::enum_<model::ApertureReading>(m, "ApertureReading",
                                    "How OBJECT_SPACE_NA is read for the aiming (ADR 0040).")
      .value("PARAXIAL", model::ApertureReading::Paraxial,
             "u = NA / n, the paraxial marginal slope (the default; file: no reading or "
             "\"paraxial\")")
      .value("REAL", model::ApertureReading::Real,
             "n_ref sin U = NA for the real marginal ray from the axial object point in the "
             "meridional plane at the reference wavelength; only the aiming changes, the paraxial "
             "quantities keep u = NA / n (file: \"real\")");

  read_only_class<model::Param>(
      m, "Param",
      "Numeric design parameter (read-only copy). Its unit is that of the attribute that holds "
      "it. Either a value (unbound) or bound to a row of System.parameters (ADR 0029).")
      .def_prop_ro(
          "value",
          [](const model::Param& p) -> std::optional<double> {
            if (p.is_bound()) return std::nullopt;
            return p.value;
          },
          "Current value; None for a Param bound to a parameter row (its value comes from the "
          "table, ADR 0029).")
      .def_ro("variable", &model::Param::variable,
              "True if the optimizer may change it (unbound Params only).")
      .def_ro("min", &model::Param::min,
              "Lower bound for the optimizer, unit of the value; None if not set.")
      .def_ro("max", &model::Param::max,
              "Upper bound for the optimizer, unit of the value; None if not set.")
      .def_ro("param", &model::Param::param,
              "Name of the parameter row it is bound to (file: {\"param\": ...}); None for a "
              "value.")
      .def("__repr__", [](const model::Param& p) {
        if (p.is_bound()) return nb::str("Param(param={!r})").format(*p.param);
        nb::str text = nb::str("Param(value={!r}").format(p.value);
        if (p.variable) text = nb::str("{}, variable=True").format(text);
        if (p.min) text = nb::str("{}, min={!r}").format(text, *p.min);
        if (p.max) text = nb::str("{}, max={!r}").format(text, *p.max);
        return nb::str("{})").format(text);
      });

  nb::enum_<model::PoseReference>(
      m, "PoseReference",
      "What a Pose is relative to (ADR 0028): global(X) = global(reference) * pose(X).")
      .value("ABSOLUTE", model::PoseReference::Absolute, "the parent node (file: \"absolute\")")
      .value("RELATIVE_TO_PRECEDING", model::PoseReference::RelativeToPreceding,
             "the last surface before the node in tree order (file: "
             "\"relative_to_preceding\")")
      .value("RELATIVE_TO_SIBLING", model::PoseReference::RelativeToSibling,
             "the preceding sibling in the same assembly or element (file: "
             "\"relative_to_sibling\")");

  nb::enum_<model::PoseOrder>(m, "PoseOrder",
                              "Order of translation and rotation of a Pose (ADR 0028).")
      .value("TRANSLATE_FIRST", model::PoseOrder::TranslateFirst,
             "p_ref = t + P + R (p - P), pivot P in the node's coordinates (file: "
             "\"translate_first\")")
      .value("ROTATE_FIRST", model::PoseOrder::RotateFirst,
             "p_ref = Q + R (t + p - Q), pivot Q in the reference frame: a coordinate break "
             "(file: \"rotate_first\")");

  read_only_class<model::Pose>(
      m, "Pose",
      "Placement of a node relative to its reference (read-only copy, ADR 0028). With order "
      "TRANSLATE_FIRST: translation, then intrinsic X -> Y -> Z rotation about the pivot, "
      "p_ref = position + pivot + R (p_child - pivot) with R = Rx Ry Rz; with ROTATE_FIRST the "
      "rotation about the pivot (in the reference frame) comes first and the translation runs "
      "along the rotated axes. Right-handed coordinates, +z is the optical axis, y the "
      "meridional direction.")
      .def_ro("reference", &model::Pose::reference,
              "What the pose is relative to (PoseReference); ABSOLUTE is the parent node.")
      .def_ro("order", &model::Pose::order, "Order of translation and rotation (PoseOrder).")
      .def_ro("position", &model::Pose::position,
              "Translation x, y, z in mm, in the reference frame (TRANSLATE_FIRST) or along the "
              "rotated axes (ROTATE_FIRST) (Param each).")
      .def_ro("rotation_deg", &model::Pose::rotation_deg,
              "Rotation angles about x, y, z in degree, intrinsic X -> Y -> Z (Param each).")
      .def_ro("pivot", &model::Pose::pivot,
              "Pivot point x, y, z in mm, in the node's coordinates (TRANSLATE_FIRST) or in the "
              "reference frame (ROTATE_FIRST); tolerances tilt about it.");

  read_only_class<model::Configuration>(
      m, "Configuration", "A configuration: one column of the parameter table (ADR 0029).")
      .def_ro("name", &model::Configuration::name, "Name, unique.");

  read_only_class<model::ParameterRow>(
      m, "ParameterRow",
      "Row of the parameter table (read-only copy, ADR 0029): exactly one of value (all "
      "configurations), values (one per configuration) and expression (earlier rows); the "
      "other two are None. Its unit is that of the Params bound to it.")
      .def_ro("name", &model::ParameterRow::name, "Name, [A-Za-z_][A-Za-z0-9_]*, unique.")
      .def_prop_ro(
          "value",
          [](const model::ParameterRow& r) -> std::optional<double> {
            if (const auto* v = std::get_if<double>(&r.form)) return *v;
            return std::nullopt;
          },
          "The value in all configurations, or None.")
      .def_prop_ro(
          "values",
          [](const model::ParameterRow& r) -> std::optional<std::vector<double>> {
            if (const auto* v = std::get_if<std::vector<double>>(&r.form)) return *v;
            return std::nullopt;
          },
          "One value per configuration (order of System.configurations), or None.")
      .def_prop_ro(
          "expression",
          [](const model::ParameterRow& r) -> std::optional<std::string> {
            if (const auto* e = std::get_if<model::ParameterExpression>(&r.form)) return e->text;
            return std::nullopt;
          },
          "Expression of earlier rows, or None.")
      .def_ro("variable", &model::ParameterRow::variable,
              "True if the optimizer may change it (never for an expression).")
      .def_ro("min", &model::ParameterRow::min, "Lower bound, or None.")
      .def_ro("max", &model::ParameterRow::max, "Upper bound, or None.")
      .def("__repr__", [](const model::ParameterRow& r) {
        return nb::str("ParameterRow({!r})").format(r.name);
      });

  // ---------------------------------------------------------------- shape -----
  read_only_class<model::Plane>(m, "Plane", "Flat surface z = 0 (read-only copy).");
  read_only_class<model::Conic>(
      m, "Conic",
      "Conic of revolution, a sphere for conic = 0 (read-only copy). The radius is positive if "
      "the centre of curvature lies on the +z side of the vertex.")
      .def_ro("radius", &model::Conic::radius, "Vertex radius of curvature in mm (Param).")
      .def_ro("conic", &model::Conic::conic, "Conic constant, dimensionless (Param).");
  read_only_class<model::EvenAsphere>(
      m, "EvenAsphere",
      "Conic plus even polynomial z = conic(r) + A4 r^4 + A6 r^6 + ... (read-only copy).")
      .def_ro("radius", &model::EvenAsphere::radius,
              "Vertex radius of curvature in mm, sign as for Conic (Param).")
      .def_ro("conic", &model::EvenAsphere::conic, "Conic constant, dimensionless (Param).")
      .def_ro("coefficients", &model::EvenAsphere::coefficients,
              "A4, A6, A8, ...: A_n in mm^(1 - n) for the term A_n r^n (Param each).");
  // The anamorphic base shapes (ADR 0042, point 1): local frame of the surface, the rotation of
  // the surface about z orients their sections.
  read_only_class<model::Biconic>(
      m, "Biconic",
      "Biconic z = (c_x x^2 + c_y y^2) / (1 + sqrt(1 - (1 + k_x) c_x^2 x^2 - (1 + k_y) c_y^2 "
      "y^2)), c_x = 1/radius_x, c_y = 1/radius_y, in the local frame of the surface (ADR 0042; "
      "read-only copy). Each radius has the sign of Conic.radius in its section; no asphere "
      "terms.")
      .def_ro("radius_x", &model::Biconic::radius_x,
              "Vertex radius of curvature R_x of the x-z section in mm, finite and non-zero "
              "(Param).")
      .def_ro("radius_y", &model::Biconic::radius_y,
              "Vertex radius of curvature R_y of the y-z section in mm, finite and non-zero "
              "(Param).")
      .def_ro("conic_x", &model::Biconic::conic_x,
              "Conic constant k_x of the x-z section, dimensionless (Param).")
      .def_ro("conic_y", &model::Biconic::conic_y,
              "Conic constant k_y of the y-z section, dimensionless (Param).");
  read_only_class<model::Toroid>(
      m, "Toroid",
      "Toroid (ADR 0042; read-only copy): the profile z_y(y) = c y^2 / (1 + sqrt(1 - (1 + k) "
      "c^2 y^2)) + A4 y^4 + A6 y^6 + ... in the local y-z plane, c = 1/radius, rotated about "
      "the axis parallel to y through (x, z) = (0, radius_of_rotation). Both radii have the "
      "sign of Conic.radius (positive: centre of curvature or axis of rotation on the +z side "
      "of the vertex); radius_of_rotation == radius with conic 0 and no coefficients is a "
      "sphere.")
      .def_ro("radius", &model::Toroid::radius,
              "Vertex radius of curvature of the y-z profile in mm, finite and non-zero (Param).")
      .def_ro("conic", &model::Toroid::conic,
              "Conic constant of the profile, dimensionless (Param).")
      .def_ro("coefficients", &model::Toroid::coefficients,
              "A4, A6, A8, ... of the profile: A_n in mm^(1 - n) for the term A_n y^n (Param "
              "each).")
      .def_ro("radius_of_rotation", &model::Toroid::radius_of_rotation,
              "Radius of rotation R in mm, finite and non-zero: the axis of rotation lies at "
              "z = R (Param).");
  read_only_class<model::Cylinder>(
      m, "Cylinder",
      "Cylinder (ADR 0042; read-only copy): the profile z = z_y(y) of Toroid in the local y-z "
      "plane, flat in x; the radius has the sign of Conic.radius.")
      .def_ro("radius", &model::Cylinder::radius,
              "Vertex radius of curvature of the y-z profile in mm, finite and non-zero (Param).")
      .def_ro("conic", &model::Cylinder::conic,
              "Conic constant of the profile, dimensionless (Param).")
      .def_ro("coefficients", &model::Cylinder::coefficients,
              "A4, A6, A8, ... of the profile: A_n in mm^(1 - n) for the term A_n y^n (Param "
              "each).");
  // The rotationally symmetric shapes of ADR 0043 (point 1).
  read_only_class<model::OddAsphere>(
      m, "OddAsphere",
      "Odd asphere z = c r^2 / (1 + sqrt(1 - (1 + k) c^2 r^2)) + A1 r + A2 r^2 + A3 r^3 + ... "
      "(ADR 0043; read-only copy). The base carries its curvature c, not a radius: c = 0 is a "
      "plane base. The vertex curvature is c + 2 A2; A1 != 0 makes a cone at the vertex without "
      "a paraxial model.")
      .def_ro("curvature", &model::OddAsphere::curvature,
              "Curvature c of the base conic in 1/mm, finite, 0 allowed; positive with the "
              "centre of curvature on the +z side (Param).")
      .def_ro("conic", &model::OddAsphere::conic,
              "Conic constant k of the base, dimensionless; without effect at c = 0 (Param).")
      .def_ro("coefficients", &model::OddAsphere::coefficients,
              "A1, A2, A3, ...: A_n in mm^(1 - n) for the term A_n r^n (Param each).");
  // Forbes Q-con and Q-bfs (ADR 0043, point 1): the same fields.
  read_only_class<model::QCon>(
      m, "QCon",
      "Forbes Q-con asphere z = c r^2 / (1 + sqrt(1 - (1 + k) c^2 r^2)) + u^4 sum a_m "
      "Q^con_m(u^2), u = r / normalization_radius (ADR 0043; read-only copy). Forbes 2007 writes "
      "the conic as epsilon = 1 + k. Beyond the normalization radius the polynomials are "
      "extrapolated.")
      .def_ro("curvature", &model::QCon::curvature,
              "Curvature c of the base conic in 1/mm, finite, 0 allowed (Param).")
      .def_ro("conic", &model::QCon::conic, "Conic constant k of the base, dimensionless (Param).")
      .def_ro("normalization_radius", &model::QCon::normalization_radius,
              "Normalization radius rho in mm, > 0: half the clear aperture (Param).")
      .def_ro("coefficients", &model::QCon::coefficients, "a_0, a_1, ... in mm (Param each).");
  read_only_class<model::QBfs>(
      m, "QBfs",
      "Forbes Q-bfs asphere with a conic base z = c r^2 / (1 + phi) + u^2 (1 - u^2) / sigma sum "
      "a_m Q^bfs_m(u^2), phi = sqrt(1 - (1 + k) c^2 r^2), 1/sigma = sqrt(1 - k c^2 r^2) / phi, "
      "u = r / normalization_radius (Forbes 2011, Eq. (2.4); ADR 0043; read-only copy). Defined "
      "for phi > 0; the vertex curvature is c + 2 S(0) / rho^2.")
      .def_ro("curvature", &model::QBfs::curvature,
              "Curvature c of the base conic in 1/mm, finite, 0 allowed (Param).")
      .def_ro("conic", &model::QBfs::conic, "Conic constant k of the base, dimensionless (Param).")
      .def_ro("normalization_radius", &model::QBfs::normalization_radius,
              "Normalization radius rho in mm, > 0, with (1 + k) c^2 rho^2 < 1 (Param).")
      .def_ro("coefficients", &model::QBfs::coefficients, "a_0, a_1, ... in mm (Param each).");
  read_only_class<model::Axicon>(
      m, "Axicon",
      "Axicon z = r tan(alpha), a cone with its apex at the vertex (ADR 0043; read-only copy). "
      "alpha > 0 lets the mantle rise towards +z; alpha = 0 is the plane. No paraxial model at "
      "the apex.")
      .def_ro("angle_deg", &model::Axicon::angle_deg,
              "Base angle alpha between mantle and the plane z = 0 in degree, |alpha| < 90 "
              "(Param).");
  read_only_class<model::ZernikeSag>(
      m, "ZernikeSag",
      "Additive Zernike sag term in Noll ordering, orthonormal polynomials as "
      "analysis.zernike(); coefficients[0] is j = 1 (ADR 0051; read-only copy).")
      .def_ro("normalization_radius", &model::ZernikeSag::normalization_radius,
              "Normalization radius in mm (Param).")
      .def_ro("coefficients", &model::ZernikeSag::coefficients,
              "Zernike coefficients in mm (Param each).");
  read_only_class<model::ZernikeFringeSag>(
      m, "ZernikeFringeSag",
      "Additive Zernike sag term in the Fringe set, polynomials without normalisation (1 at the "
      "rim); coefficients[k] is Fringe term k + 1, at most 37 (ADR 0051; read-only copy).")
      .def_ro("normalization_radius", &model::ZernikeFringeSag::normalization_radius,
              "Normalization radius in mm (Param).")
      .def_ro("coefficients", &model::ZernikeFringeSag::coefficients,
              "Zernike coefficients in mm (Param each).");
  read_only_class<model::XyPolynomial>(
      m, "XyPolynomial",
      "Additive XY polynomial term, sum of c_k (x/R)^i (y/R)^j without a constant term; "
      "coefficients[0] is x, then y, x^2, x y, y^2, x^3, ..., at most 230 (degree 20) "
      "(ADR 0051; read-only copy).")
      .def_ro("normalization_radius", &model::XyPolynomial::normalization_radius,
              "Normalization radius R in mm (Param).")
      .def_ro("coefficients", &model::XyPolynomial::coefficients,
              "Polynomial coefficients in mm (Param each).");
  read_only_class<model::GridSag>(
      m, "GridSag",
      "Additive grid sag with bicubic Hermite interpolation (ADR 0051; read-only copy): nx by ny "
      "points, x_i = decenter_x + (i - (nx - 1)/2) spacing_x, y_j likewise, value k = j nx + i. "
      "Outside the grid the surface is missed; no paraxial model.")
      .def_ro("nx", &model::GridSag::nx, "Points along x, 3 ... 4096.")
      .def_ro("ny", &model::GridSag::ny, "Points along y, 3 ... 4096.")
      .def_ro("spacing_x", &model::GridSag::spacing_x, "Spacing along x in mm.")
      .def_ro("spacing_y", &model::GridSag::spacing_y, "Spacing along y in mm.")
      .def_ro("decenter_x", &model::GridSag::decenter_x, "Centre of the grid, x in mm.")
      .def_ro("decenter_y", &model::GridSag::decenter_y, "Centre of the grid, y in mm.")
      .def_ro("sag", &model::GridSag::sag, "nx ny sag values in mm, index j nx + i.")
      .def_ro("dz_dx", &model::GridSag::dz_dx,
              "dz/dx per point (dimensionless), empty if estimated by finite differences.")
      .def_ro("dz_dy", &model::GridSag::dz_dy,
              "dz/dy per point (dimensionless), empty if estimated by finite differences.")
      .def_ro("d2z_dxdy", &model::GridSag::d2z_dxdy,
              "d2z/dxdy per point in 1/mm, empty if estimated by finite differences.");
  read_only_class<model::ShapeStack>(
      m, "ShapeStack",
      "Total sag = base + sum of the terms, in the local xy plane (read-only copy).")
      .def_ro("base", &model::ShapeStack::base,
              "Base shape: Plane, Conic, EvenAsphere, Biconic, Toroid, Cylinder, OddAsphere, "
              "Axicon, QCon or QBfs.")
      .def_ro("terms", &model::ShapeStack::terms,
              "Additive terms (ZernikeSag, ZernikeFringeSag, XyPolynomial, GridSag).");

  // ------------------------------------------------------------- aperture -----
  read_only_class<model::CircularAperture>(m, "CircularAperture",
                                           "Circular aperture, an annulus if inner_radius > 0 "
                                           "(read-only copy).")
      .def_ro("radius", &model::CircularAperture::radius, "Outer radius in mm (Param, ADR 0050).")
      .def_ro("inner_radius", &model::CircularAperture::inner_radius,
              "Inner radius in mm (Param); 0 for a full disc.");
  read_only_class<model::RectangularAperture>(m, "RectangularAperture",
                                              "Rectangular aperture (read-only copy).")
      .def_ro("half_width_x", &model::RectangularAperture::half_width_x,
              "Half width in x, mm (Param).")
      .def_ro("half_width_y", &model::RectangularAperture::half_width_y,
              "Half width in y, mm (Param).");
  read_only_class<model::EllipticalAperture>(m, "EllipticalAperture",
                                             "Elliptical aperture (read-only copy).")
      .def_ro("semi_axis_x", &model::EllipticalAperture::semi_axis_x, "Semi-axis in x, mm (Param).")
      .def_ro("semi_axis_y", &model::EllipticalAperture::semi_axis_y,
              "Semi-axis in y, mm (Param).");
  read_only_class<model::RegularPolygonAperture>(
      m, "RegularPolygonAperture",
      "Regular polygon aperture (ADR 0050): vertex k at circumradius R and angle rotation_deg + "
      "360 k / sides degree from the local +x axis towards +y (read-only copy).")
      .def_ro("sides", &model::RegularPolygonAperture::sides, "Number of sides, 3 ... 1024.")
      .def_ro("circumradius", &model::RegularPolygonAperture::circumradius,
              "Circumradius R in mm (Param).")
      .def_ro("rotation_deg", &model::RegularPolygonAperture::rotation_deg,
              "Angle of the first vertex from the local +x axis towards +y, degree.");
  read_only_class<model::PolygonAperture>(
      m, "PolygonAperture",
      "Simple polygon aperture (ADR 0050): vertices (x, y) in mm in the local frame, either "
      "orientation, convex or concave; the last joins the first (read-only copy).")
      .def_ro("vertices", &model::PolygonAperture::vertices, "Vertices [(x, y), ...] in mm.");

  // ---------------------------------------------------------- obscurations -----
  read_only_class<model::CircularObscuration>(
      m, "CircularObscuration",
      "Circular obscuration (ADR 0050): blocks light strictly inside the disc of `radius` around "
      "(decenter_x, decenter_y) in the local frame (read-only copy).")
      .def_ro("radius", &model::CircularObscuration::radius, "Radius in mm (Param).")
      .def_ro("decenter_x", &model::CircularObscuration::decenter_x,
              "x of the centre in mm (Param).")
      .def_ro("decenter_y", &model::CircularObscuration::decenter_y,
              "y of the centre in mm (Param).");
  read_only_class<model::RectangularObscuration>(
      m, "RectangularObscuration",
      "Rectangular obscuration (ADR 0050), e.g. a spider arm: centre (decenter_x, decenter_y), "
      "axes turned by rotation_deg from the local +x axis towards +y (read-only copy).")
      .def_ro("half_width_x", &model::RectangularObscuration::half_width_x,
              "Half width along the turned x axis, mm (Param).")
      .def_ro("half_width_y", &model::RectangularObscuration::half_width_y,
              "Half width along the turned y axis, mm (Param).")
      .def_ro("decenter_x", &model::RectangularObscuration::decenter_x,
              "x of the centre in mm (Param).")
      .def_ro("decenter_y", &model::RectangularObscuration::decenter_y,
              "y of the centre in mm (Param).")
      .def_ro("rotation_deg", &model::RectangularObscuration::rotation_deg,
              "Rotation from the local +x axis towards +y, degree.");
  read_only_class<model::EllipticalObscuration>(
      m, "EllipticalObscuration",
      "Elliptical obscuration (ADR 0050): centre (decenter_x, decenter_y), axes turned by "
      "rotation_deg from the local +x axis towards +y (read-only copy).")
      .def_ro("semi_axis_x", &model::EllipticalObscuration::semi_axis_x,
              "Semi-axis along the turned x axis, mm (Param).")
      .def_ro("semi_axis_y", &model::EllipticalObscuration::semi_axis_y,
              "Semi-axis along the turned y axis, mm (Param).")
      .def_ro("decenter_x", &model::EllipticalObscuration::decenter_x,
              "x of the centre in mm (Param).")
      .def_ro("decenter_y", &model::EllipticalObscuration::decenter_y,
              "y of the centre in mm (Param).")
      .def_ro("rotation_deg", &model::EllipticalObscuration::rotation_deg,
              "Rotation from the local +x axis towards +y, degree.");

  // --------------------------------------------------------------- phases -----
  read_only_class<model::LinearGrating>(
      m, "LinearGrating",
      "Straight-line grating; orientation_deg = 0 means grooves parallel to the local y axis "
      "(read-only copy).")
      .def_ro("lines_per_mm", &model::LinearGrating::lines_per_mm,
              "Groove density in lines per mm (Param).")
      .def_ro("orientation_deg", &model::LinearGrating::orientation_deg,
              "Groove orientation in degree.");
  read_only_class<model::RadialPhase>(
      m, "RadialPhase",
      "Rotationally symmetric phase phi = sum c_k rho^(2k), rho = r / normalization_radius "
      "(read-only copy).")
      .def_ro("normalization_radius", &model::RadialPhase::normalization_radius,
              "Normalization radius in mm (Param).")
      .def_ro("coefficients", &model::RadialPhase::coefficients,
              "c_1, c_2, ... in radian; coefficients[0] belongs to rho^2 (Param each).");
  read_only_class<model::ChirpedGrating>(
      m, "ChirpedGrating",
      "Grating with a polynomial line density G(u) = sum_k lines_per_mm[k] (u / "
      "normalization_radius)^k, u = x cos psi + y sin psi (schema 0.15, ADR 0058; read-only "
      "copy).")
      .def_ro("lines_per_mm", &model::ChirpedGrating::lines_per_mm,
              "G_0, G_1, ... in lines per mm; G_k belongs to (u / R)^k (Param each).")
      .def_ro("normalization_radius", &model::ChirpedGrating::normalization_radius,
              "Normalization radius R in mm (Param).")
      .def_ro("orientation_deg", &model::ChirpedGrating::orientation_deg,
              "Orientation psi of the grating vector in degree, as LinearGrating.");

  // ---------------------------------------------------------- interaction -----
  read_only_class<model::Fresnel>(
      m, "Fresnel",
      "Uncoated interface, Fresnel coefficients from the two media; the default (read-only "
      "copy).");
  read_only_class<model::IdealMirror>(
      m, "IdealMirror",
      "Lossless mirror, R = 1 for s and p, no phase difference (read-only copy).");
  read_only_class<model::IdealAntiReflection>(
      m, "IdealAntiReflection", "Lossless anti-reflection interface, T = 1 (read-only copy).");
  read_only_class<model::Absorber>(m, "Absorber", "Fully absorbing surface (read-only copy).");
  read_only_class<model::IdealBeamSplitter>(
      m, "IdealBeamSplitter",
      "Lossless beam splitter, T = 1 - R per polarization (read-only copy).")
      .def_ro("reflectance_s", &model::IdealBeamSplitter::reflectance_s,
              "Intensity reflectance for s polarization, dimensionless.")
      .def_ro("reflectance_p", &model::IdealBeamSplitter::reflectance_p,
              "Intensity reflectance for p polarization, dimensionless.");
  read_only_class<model::CoatingRef>(
      m, "CoatingRef", "Thin-film coating defined in a coating catalog (read-only copy).")
      .def_ro("name", &model::CoatingRef::name,
              "Catalog reference of the coating, e.g. \"DEMO:AR_MGF2\".");
  read_only_class<model::IdealPolarizer>(
      m, "IdealPolarizer",
      "Ideal linear polarizer; the axis is projected perpendicular to the ray direction "
      "(read-only copy).")
      .def_ro("transmission_axis", &model::IdealPolarizer::transmission_axis,
              "Transmission axis x, y, z in element coordinates, dimensionless.")
      .def_ro("extinction_ratio", &model::IdealPolarizer::extinction_ratio,
              "T_min / T_max, dimensionless; 0 is a perfect polarizer.");
  read_only_class<model::IdealRetarder>(
      m, "IdealRetarder",
      "Ideal linear retarder; a positive retardance delays the slow axis (read-only copy).")
      .def_ro("fast_axis", &model::IdealRetarder::fast_axis,
              "Fast axis x, y, z in element coordinates, dimensionless.")
      .def_ro("retardance_waves", &model::IdealRetarder::retardance_waves,
              "Retardance in waves (0.25 for a quarter-wave plate).");
  read_only_class<model::IdealLens>(
      m, "IdealLens",
      "Ideal lens without thickness (ADR 0031): images the plane at s onto the plane at s' with "
      "1/s' = 1/s + 1/f for every ray, not only paraxially. The OPD is exact only for objects in "
      "the plane of object_distance (read-only copy).")
      .def_ro("focal_length", &model::IdealLens::focal_length,
              "f in mm along the propagation in the surrounding medium, f > 0 converges (Param).")
      .def_ro("object_distance", &model::IdealLens::object_distance,
              "Design conjugate for the optical path in mm, positive for a real object in front "
              "(Param); None: object at infinity.");
  read_only_class<model::IdealCylinderLens>(
      m, "IdealCylinderLens",
      "Ideal cylinder lens (ADR 0031): the ideal lens in the direction of power "
      "(-sin psi, cos psi, 0) only; the slope along the axis (cos psi, sin psi, 0) stays "
      "(read-only copy).")
      .def_ro("focal_length", &model::IdealCylinderLens::focal_length,
              "f in mm along the propagation, f > 0 converges (Param).")
      .def_ro("axis_deg", &model::IdealCylinderLens::axis_deg,
              "Cylinder axis psi in degree, local surface frame, from the x to the y axis.")
      .def_ro("object_distance", &model::IdealCylinderLens::object_distance,
              "Design conjugate for the optical path in mm (Param); None: object at infinity.");

  // -------------------------------------------------------------- surface -----
  read_only_class<model::DiffractionEfficiency>(
      m, "DiffractionEfficiency",
      "Power fraction of one diffraction order at a surface with phase layers (ADR 0025; "
      "read-only copy).")
      .def_ro("order", &model::DiffractionEfficiency::order, "Diffraction order.")
      .def_ro("efficiency", &model::DiffractionEfficiency::efficiency,
              "Power fraction of the order, 0 ... 1, dimensionless.");
  // surface scattering (schema 0.16, ADR 0060; no effect in the tracer before #459 PR 2)
  read_only_class<model::LambertScatter>(m, "LambertScatter",
                                         "Lambert scatterer, BSDF rho / pi (read-only copy).")
      .def_ro("rho", &model::LambertScatter::rho, "TIS = rho, 0 ... 1.");
  read_only_class<model::GaussScatter>(
      m, "GaussScatter",
      "Gaussian in direction cosines around the specular direction (read-only copy).")
      .def_ro("tis", &model::GaussScatter::tis, "Integral over the whole plane, 0 ... 1.")
      .def_ro("sigma", &model::GaussScatter::sigma, "1/e radius in direction cosines.");
  read_only_class<model::AbgScatter>(m, "AbgScatter",
                                     "ABg model A / (B + |beta - beta_0|^g) (read-only copy).")
      .def_ro("a", &model::AbgScatter::a, "A in 1/sr.")
      .def_ro("b", &model::AbgScatter::b, "B, dimensionless.")
      .def_ro("g", &model::AbgScatter::g, "g, dimensionless.");
  read_only_class<model::TableScatter>(m, "TableScatter",
                                       "Tabulated BSDF from a catalog (read-only copy).")
      .def_ro("name", &model::TableScatter::name, "Reference CATALOG:NAME.");
  read_only_class<model::ScatterTargetElement>(
      m, "ScatterTargetElement", "Target aid: the bounding sphere of an element (read-only copy).")
      .def_ro("element", &model::ScatterTargetElement::element, "Element name.");
  read_only_class<model::ScatterTargetSphere>(m, "ScatterTargetSphere",
                                              "Target aid: a sphere, global mm (read-only copy).")
      .def_ro("centre", &model::ScatterTargetSphere::centre, "Centre (x, y, z) in mm.")
      .def_ro("radius", &model::ScatterTargetSphere::radius, "Radius in mm.");
  read_only_class<model::SurfaceScatter>(
      m, "SurfaceScatter",
      "The field scatter of a surface (schema 0.16, ADR 0060; read-only copy). Models: "
      "LambertScatter, GaussScatter, AbgScatter, TableScatter.")
      .def_ro("reflect", &model::SurfaceScatter::reflect,
              "Model for the reflected half space, or None.")
      .def_ro("transmit", &model::SurfaceScatter::transmit,
              "Model for the transmitted half space, or None.")
      .def_ro("target", &model::SurfaceScatter::target,
              "ScatterTargetElement, ScatterTargetSphere or None.")
      .def_ro("q", &model::SurfaceScatter::q, "Fraction of the target technique, or None.");
  read_only_class<model::Surface>(m, "Surface",
                                  "Surface with its layer stack (read-only copy): shape, "
                                  "aperture, phases, interaction.")
      .def_prop_ro(
          "id", [](const model::Surface& s) { return s.id.str(); },
          "Stable surface id, unique in the system; paths refer to it.")
      .def_ro("pose", &model::Surface::pose, "Placement in the element.")
      .def_ro("shape", &model::Surface::shape, "Sag of the surface.")
      .def_ro("aperture", &model::Surface::aperture,
              "Clear aperture (CircularAperture, RectangularAperture, EllipticalAperture, "
              "RegularPolygonAperture, PolygonAperture); None for an unlimited surface.")
      .def_ro("obscurations", &model::Surface::obscurations,
              "Obscurations (CircularObscuration, RectangularObscuration, "
              "EllipticalObscuration, ADR 0050): a ray strictly inside one ends Vignetted.")
      .def_ro("phases", &model::Surface::phases,
              "Phase layers (LinearGrating, RadialPhase, ChirpedGrating).")
      .def_ro("diffraction_efficiency", &model::Surface::diffraction_efficiency,
              "Efficiency per diffraction order (DiffractionEfficiency); None: every order has "
              "efficiency 1. If given, orders not listed have efficiency 0.")
      .def_ro("scatter", &model::Surface::scatter,
              "Surface scattering in the non-sequential tracer (SurfaceScatter), or None.")
      .def_ro("interaction", &model::Surface::interaction,
              "Interaction (Fresnel, IdealMirror, IdealAntiReflection, IdealBeamSplitter, "
              "CoatingRef, IdealPolarizer, IdealRetarder, Absorber, IdealLens, "
              "IdealCylinderLens).")
      .def("__repr__",
           [](const model::Surface& s) { return nb::str("Surface(id={!r})").format(s.id.str()); });

  // -------------------------------------------------------------- element -----
  read_only_class<model::CrystalMaterial>(
      m, "CrystalMaterial",
      "Uniaxial crystal (ADR 0026): catalog references for the principal indices n_O and n_E "
      "(read-only copy).")
      .def_ro("ordinary", &model::CrystalMaterial::ordinary,
              "Catalog reference for n_O, e.g. \"BIREFRINGENT:CALCITE\".")
      .def_ro("extraordinary", &model::CrystalMaterial::extraordinary,
              "Catalog reference for n_E, e.g. \"BIREFRINGENT:CALCITE-E\".");
  read_only_class<model::Element>(
      m, "Element",
      "A physical body (read-only copy). An element with N surfaces has N - 1 segments; segment i "
      "is the glass between surfaces i and i + 1. The material is given either as `material` "
      "(one catalog reference for all segments) or as `segment_materials` (one per segment).")
      .def_ro("name", &model::Element::name, "Name, unique among assemblies and elements.")
      .def_ro("kind", &model::Element::kind, "Kind of the element.")
      .def_ro("pose", &model::Element::pose, "Placement in the parent assembly.")
      .def_ro("material", &model::Element::material,
              "Catalog reference for all segments, e.g. \"SCHOTT:N-BK7\"; None if the element "
              "has no material or uses segment_materials.")
      .def_ro("segment_materials", &model::Element::segment_materials,
              "Catalog reference per segment; empty if `material` is used or the element has no "
              "material.")
      .def_ro("crystal", &model::Element::crystal,
              "Uniaxial crystal for all segments (CrystalMaterial); None for an isotropic "
              "material or none. Then `material` and `segment_materials` are empty.")
      .def_ro("optic_axis", &model::Element::optic_axis,
              "Optic axis x, y, z of the crystal in element coordinates, dimensionless, not "
              "normalised; None without crystal.")
      .def_ro("surfaces", &model::Element::surfaces, "Surfaces in order.")
      .def_ro("active", &model::Element::active,
              "False: out of the computation, the geometry stays (ADR 0049); also inactive if an "
              "ancestor assembly is. Switch with Editor.set(pointer + \"/active\", False).")
      .def("segment_material", &model::Element::segment_material, "segment"_a,
           "Material of segment `segment` (between surfaces `segment` and `segment + 1`): the "
           "list entry or the shorthand `material`. None if the element has no isotropic "
           "material (none, or a crystal) or the segment does not exist.")
      .def("__repr__", [](const model::Element& e) {
        return nb::str("Element(name={!r}, kind={})").format(e.name, nb::cast(e.kind));
      });

  read_only_class<model::Assembly>(
      m, "Assembly", "Group of nodes moved and toleranced as one rigid body (read-only copy).")
      .def_ro("name", &model::Assembly::name, "Name, unique among assemblies and elements.")
      .def_ro("pose", &model::Assembly::pose, "Placement in the parent assembly.")
      .def_ro("active", &model::Assembly::active,
              "False: the assembly and its children are out of the computation, the geometry "
              "stays (ADR 0049); never False at the root.")
      .def_prop_ro("children", &children,
                   "Child nodes in order: Assembly or Element. Each access copies the subtrees; "
                   "keep the list in a variable instead of reading it again in a loop.")
      .def("__repr__", [](const model::Assembly& a) {
        return nb::str("Assembly(name={!r}, children={})").format(a.name, a.children.size());
      });

  // ---------------------------------------------------------------- paths -----
  read_only_class<model::Event>(m, "Event", "One event of a ray path (read-only copy).")
      .def_prop_ro(
          "surface", [](const model::Event& e) { return e.surface.str(); }, "Id of the surface.")
      .def_ro("kind", &model::Event::kind, "What the ray does at the surface.")
      .def_ro("order", &model::Event::order,
              "Diffraction order (ADR 0025); non-zero only at a surface with a phase layer.");

  read_only_class<model::Path>(
      m, "Path",
      "Ray path (read-only copy): either automatic (all surfaces in tree order; refracting at "
      "lenses and plates, reflecting at mirrors, transmitting at stops, detectors and thin "
      "elements) or a list of events.")
      .def_ro("name", &model::Path::name, "Name, unique among the paths.")
      .def_ro("automatic", &model::Path::automatic,
              "True for the automatic path (file: \"events\": \"auto\"); `events` is then empty.")
      .def_ro("events", &model::Path::events, "Events in order; empty for an automatic path.")
      .def("__repr__", [](const model::Path& p) {
        return nb::str("Path(name={!r}, automatic={!r}, events={})")
            .format(p.name, p.automatic, p.events.size());
      });

  // ------------------------------------------------------- system parts -----
  read_only_class<model::FieldSet>(m, "FieldSet", "Field points of the system (read-only copy).")
      .def_ro("type", &model::FieldSet::type,
              "Meaning of x and y: angle in degree or height in mm.")
      .def_prop_ro(
          "points", [](const model::FieldSet& f) { return f.points; },
          "Field points (copies; Field is mutable, but changing one does not change this "
          "FieldSet or the System).");

  // Registered before its users (SystemAperture.stop, ObjectSpace.reference), so that their
  // signatures name it.
  read_only_class<SurfaceReference>(
      m, "SurfaceReference",
      "A reference to a surface by its SurfaceId, {\"surface\": id} in the file (ADR 0038).")
      .def_ro("surface", &SurfaceReference::surface, "The SurfaceId.");

  read_only_class<model::SystemAperture>(m, "SystemAperture",
                                         "Aperture of the system (read-only copy).")
      .def_ro("type", &model::SystemAperture::type, "What `value` means.")
      .def_ro("value", &model::SystemAperture::value,
              "mm for ENTRANCE_PUPIL_DIAMETER, dimensionless for IMAGE_SPACE_F_NUMBER and "
              "OBJECT_SPACE_NA, not used for STOP_SIZE (Param).")
      .def_prop_ro(
          "stop",
          [](const model::SystemAperture& a) -> std::optional<SurfaceReference> {
            if (!a.stop) return std::nullopt;
            return SurfaceReference{a.stop->str()};
          },
          "The surface whose aperture is the system stop, as in the file (SurfaceReference, "
          "schema 0.8, ADR 0039); None: the stop element, if any.")
      .def_ro("reading", &model::SystemAperture::reading,
              "How OBJECT_SPACE_NA is read for the aiming (ApertureReading, schema 0.8, ADR "
              "0040); REAL only with OBJECT_SPACE_NA.");

  read_only_class<model::ObjectSpace>(m, "ObjectSpace", "Position of the object (read-only copy).")
      .def_ro("at_infinity", &model::ObjectSpace::at_infinity, "True for an object at infinity.")
      .def_ro("distance", &model::ObjectSpace::distance,
              "Distance from the object along -z to the global origin, or to the vertex of "
              "`reference`, in mm; used only if not at_infinity (Param).")
      .def_ro("medium", &model::ObjectSpace::medium,
              "Medium of the object space as a material reference (schema 0.7, ADR 0037); None "
              "for the environment. Only for a finite object.")
      .def_prop_ro(
          "reference",
          [](const model::ObjectSpace& o) -> std::optional<SurfaceReference> {
            if (!o.reference) return std::nullopt;
            return SurfaceReference{o.reference->str()};
          },
          "The surface whose nominal vertex the distance is measured from, as in the file "
          "(SurfaceReference, schema 0.8, ADR 0038); None for the global origin. Only for a "
          "finite object.")
      .def_ro("slope", &model::ObjectSpace::slope,
              "Tilt of the object plane (schema 0.12, ADR 0055): [sx, sy] = [dz/dx, dz/dy], "
              "dimensionless (Params); the object plane is z = z_obj + sx x + sy y through the "
              "axial object point, as the surface type Tilted of OpticStudio. Only for a finite "
              "object.");

  bind_optimization(m);
  bind_tolerances(m);
  bind_nonsequential(m);
}

}  // namespace rtt::py
