// Every registered diagnostic code (ADR 0022) with one case that produces it at the expected
// JSON pointer, from model::validate or from compile().

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "rtt/coating/bsdf.hpp"
#include "rtt/coating/catalog.hpp"
#include "rtt/compile/compiled_system.hpp"
#include "rtt/compile/perturbation.hpp"
#include "rtt/diagnostics/codes.hpp"
#include "rtt/material/material.hpp"
#include "test_support.hpp"

using rtt::coating::CoatingCatalog;
using rtt::coating::CoatingDesign;
using rtt::coating::CoatingLibrary;
using rtt::coating::LayerSpec;
using rtt::coating::PhysicalThickness;
using rtt::coating::QuarterWaves;
using rtt::compile::CompileError;
using rtt::material::MaterialLibrary;
using rtt::model::CrystalMaterial;
using rtt::model::Diagnostic;
using rtt::model::DiffractionEfficiency;
using rtt::model::Element;
using rtt::model::ElementKind;
using rtt::model::EventKind;
using rtt::model::Param;
using rtt::model::Pose;
using rtt::model::Severity;
using rtt::model::SurfaceId;
using rtt::model::System;
using rtt::model::test::element;

// The model's Severity is the registry's (rtt-diagnostics, layer Basis).
static_assert(std::is_same_v<rtt::model::Severity, rtt::diagnostics::Severity>);

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/// Constant index on a limited wavelength range, in um.
class RangedMaterial final : public rtt::material::Material {
 public:
  RangedMaterial(double n, rtt::material::WavelengthRange range) : n_(n), range_(range) {}
  [[nodiscard]] rtt::math::Complex index(double /*wavelength_um*/,
                                         double /*temperature_c*/,
                                         double /*pressure_atm*/) const override {
    return {n_, 0.0};
  }
  [[nodiscard]] std::optional<rtt::material::WavelengthRange> wavelength_range_um() const override {
    return range_;
  }

 private:
  double n_;
  rtt::material::WavelengthRange range_;
};

/// Materials of the compile cases: TEST:NARROW (n = 1.6 on [0.6, 0.7] um, outside the system
/// wavelength 0.5876 um), TEST:WIDE (n = 1.6 on [0.5, 0.7] um) and TEST:NEG (n = -0.5).
const MaterialLibrary& materials() {
  static const auto library = [] {
    auto m = std::make_unique<MaterialLibrary>();  // holds a mutex, cannot be moved
    m->add("TEST:NARROW",
           std::make_shared<const RangedMaterial>(1.6, rtt::material::WavelengthRange{0.6, 0.7}));
    m->add("TEST:WIDE",
           std::make_shared<const RangedMaterial>(1.6, rtt::material::WavelengthRange{0.5, 0.7}));
    m->add("TEST:NEG",
           std::make_shared<const RangedMaterial>(-0.5, rtt::material::WavelengthRange{0.3, 2.0}));
    return m;
  }();
  return *library;
}

/// Coatings T:OK, T:NARROW (layer outside the system wavelength), T:BAD_LAYER (unknown layer
/// material), T:QW_OUT (design wavelength outside the layer range), T:QW_NEG (QWOT with n < 0).
const CoatingLibrary& coatings() {
  static const auto library = [] {
    auto c = std::make_unique<CoatingLibrary>();
    c->add(CoatingCatalog{
        "T",
        {CoatingDesign{"OK", "", std::nullopt, {LayerSpec{"CONST:1.38", PhysicalThickness{0.1}}}},
         CoatingDesign{
             "NARROW", "", std::nullopt, {LayerSpec{"TEST:NARROW", PhysicalThickness{0.1}}}},
         CoatingDesign{
             "BAD_LAYER", "", std::nullopt, {LayerSpec{"NOPE:X", PhysicalThickness{0.1}}}},
         CoatingDesign{"QW_OUT", "", 0.9, {LayerSpec{"TEST:WIDE", QuarterWaves{1.0, 0.9}}}},
         CoatingDesign{"QW_NEG", "", 0.55, {LayerSpec{"TEST:NEG", QuarterWaves{1.0, 0.55}}}}}});
    return c;
  }();
  return *library;
}

/// BSDF tables (ADR 0060, point 6) for the singlet at 0.5876 um, 2 x 2 cells of value v:
/// T:NARROW (0.4 ... 0.5 um), T:HIGH (v = 1: TIS = pi, above 1),
/// T:SHORT (0 ... 60 deg).
const rtt::coating::BsdfLibrary& bsdfs() {
  static const auto library = [] {
    const auto table = [](const char* name, std::vector<double> theta, std::vector<double> wl,
                          double v) {
      rtt::coating::BsdfTable t;
      t.name = name;
      t.theta_i_deg = std::move(theta);
      t.wavelengths_um = std::move(wl);
      t.cells = 2;
      t.bsdf.assign(t.theta_i_deg.size() * t.wavelengths_um.size() * 4, v);
      return t;
    };
    auto b = std::make_unique<rtt::coating::BsdfLibrary>();
    b->add(rtt::coating::BsdfCatalog{
        "T",
        {table("NARROW", {0.0, 85.0}, {0.4, 0.5}, 0.01), table("HIGH", {0.0, 85.0}, {0.5876}, 1.0),
         table("SHORT", {0.0, 60.0}, {0.5876}, 0.01)}});
    return b;
  }();
  return *library;
}

/// Reference singlet (stop /root/children/0, lens L1 /root/children/1 with L1.S1 and L1.S2,
/// detector /root/children/2) in CONST:1.5168, so that it compiles without catalogue.
System singlet() {
  System s = rtt::model::test::make_singlet();
  element(s, 1).material = "CONST:1.5168";
  return s;
}

/// Row of the parameter table (ADR 0029).
rtt::model::ParameterRow row(std::string name, rtt::model::ParameterForm form) {
  rtt::model::ParameterRow r;
  r.name = std::move(name);
  r.form = std::move(form);
  return r;
}

/// An explicit tolerance item at a node or surface of the singlet (ADR 0035, point 2).
rtt::model::ToleranceItem tolerance(const std::string& id,
                                    rtt::model::ToleranceAnchor anchor,
                                    const std::string& name,
                                    rtt::model::ToleranceKind kind,
                                    double limit = 0.01) {
  rtt::model::ToleranceItem item;
  item.id = id;
  item.target.anchor = anchor;
  item.target.name = name;
  item.kind = kind;
  item.limit = limit;
  return item;
}

/// A compensator on the detector position of the singlet, travel [lo, hi] mm (ADR 0035,
/// point 6).
rtt::model::Compensator detector_focus(double lo, double hi) {
  rtt::model::Compensator k;
  k.target.anchor = rtt::model::ToleranceAnchor::Node;
  k.target.name = "image";
  k.target.param = "/pose/position/2";
  k.travel_min = lo;
  k.travel_max = hi;
  return k;
}

/// RMS spot operand on `path`, field 0, target 0 (ADR 0030).
rtt::model::SpotRmsOperand spot_rms(const std::string& path) {
  rtt::model::SpotRmsOperand o;
  o.path = path;
  return o;
}

/// A valid section "nonsequential" on the singlet (ADR 0057, point 9): a point source "S" with
/// 1000 rays and an irradiance detector "D" on IMG; the cases break one rule each.
rtt::model::Nonsequential& nonseq(System& s) {
  rtt::model::NonseqSource src;
  src.name = "S";
  src.power = 1.0;
  src.rays = 1000;
  rtt::model::IrradianceDetectorSpec det;
  det.name = "D";
  det.surface = SurfaceId("IMG");
  s.nonsequential = rtt::model::Nonsequential{};
  s.nonsequential->sources = {src};
  s.nonsequential->detectors = {det};
  return *s.nonsequential;
}

/// The section with one mesh: the unit cube [0, 1]^3 + (0, 0, 20) of CONST:1.5, 12 triangles
/// counter-clockwise seen from outside (ADR 0061, point 2).
rtt::model::NonseqMesh& mesh(System& s) {
  rtt::model::NonseqMesh m;
  m.name = "cube";
  m.material = "CONST:1.5";
  for (int k = 0; k < 8; ++k) {
    m.nodes.insert(m.nodes.end(), {static_cast<double>(k & 1), static_cast<double>((k >> 1) & 1),
                                   20.0 + static_cast<double>((k >> 2) & 1)});
  }
  m.triangles = {0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6, 0, 1, 5, 0, 5, 4,
                 2, 6, 7, 2, 7, 3, 0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5};
  rtt::model::Nonsequential& n = nonseq(s);
  n.meshes = {m};
  return n.meshes[0];
}

/// Ray operand y on path "main" at `surface`, field 0, chief ray (ADR 0030).
rtt::model::RayOperand ray_y(const std::string& surface) {
  rtt::model::RayOperand o;
  o.path = "main";
  o.surface = SurfaceId(surface);
  return o;
}

/// Lens L1 as a cemented doublet with three plane surfaces in CONST:1.5 and CONST:1.7.
void make_doublet(System& s) {
  Element& lens = element(s, 1);
  for (auto& surface : lens.surfaces) surface.shape.base = rtt::model::Plane{};
  rtt::model::Surface back = lens.surfaces[1];
  back.id = SurfaceId("L1.S3");
  back.pose = Pose::along_z(6.0);
  lens.surfaces.push_back(back);
  lens.material.reset();
  lens.segment_materials = {"CONST:1.5", "CONST:1.7"};
}

/// Overlay with a material change of L1 (#254).
rtt::compile::Perturbation material_change(double delta_nd, double delta_vd) {
  rtt::compile::Perturbation p;
  p.materials[{"L1", std::nullopt}] = {delta_nd, delta_vd};
  return p;
}

/// All diagnostics of `s`: validate() and, if it found no error, the errors of compile() or,
/// if it succeeds, its warnings (CompiledSystem::diagnostics(), validate's warnings included).
std::vector<Diagnostic> diagnose(const System& s,
                                 std::size_t configuration = 0,
                                 const rtt::compile::Perturbation& perturbation = {}) {
  std::vector<Diagnostic> d = rtt::model::validate(s);
  if (rtt::model::has_errors(d)) return d;
  try {
    return rtt::compile::compile(s, materials(), coatings(), bsdfs(), configuration, perturbation)
        .diagnostics();
  } catch (const CompileError& e) {
    d.insert(d.end(), e.diagnostics().begin(), e.diagnostics().end());
  }
  return d;
}

struct Case {
  const char* code;
  const char* location;
  std::function<void(System&)> mutate;
  std::size_t configuration = 0;              ///< compiled configuration (#165)
  rtt::compile::Perturbation perturbation{};  ///< overlay of compile() (#254)
};

std::vector<Case> cases() {
  using namespace rtt::model;
  return {
      // --- validate()
      {"wavelengths.empty", "/wavelengths", [](System& s) { s.wavelengths.clear(); }},
      {"wavelengths.value_invalid", "/wavelengths/0/um",
       [](System& s) { s.wavelengths[0].um = -1.0; }},
      {"wavelengths.weight_invalid", "/wavelengths/0/weight",
       [](System& s) { s.wavelengths[0].weight = -1.0; }},
      {"wavelengths.reference_count", "/wavelengths",
       [](System& s) { s.wavelengths.push_back({0.4861, 1.0, true}); }},
      {"aperture.value_invalid", "/aperture/value",
       [](System& s) { s.aperture.value = Param(0.0); }},
      {"aperture.na_not_physical", "/aperture/value",
       [](System& s) {
         s.aperture = {SystemApertureType::ObjectSpaceNA, Param(1.2)};
         s.object = {false, Param(100.0)};
       }},
      {"aperture.na_exceeds_index", "/aperture/value",
       [](System& s) {
         s.aperture = {SystemApertureType::ObjectSpaceNA, Param(1.6)};
         s.object = {false, Param(100.0)};
         s.object.medium = "CONST:1.5";
       }},
      {"object.medium_infinite", "/object/medium",
       [](System& s) { s.object.medium = "CONST:1.5"; }},
      {"object.slope_infinite", "/object/slope",
       [](System& s) { s.object.slope[1] = Param(-1.0); }},
      {"fields.image_height_tilted_object", "/fields/type",
       [](System& s) {
         s.object = {false, Param(100.0)};
         s.object.slope[1] = Param(-1.0);
         s.fields.type = rtt::model::FieldType::ParaxialImageHeight;
       }},
      {"object.reference_at_infinity", "/object/reference",
       [](System& s) { s.object.reference = SurfaceId("L1.S1"); }},
      {"object.reference_surface_unknown", "/object/reference",
       [](System& s) {
         s.object = {false, Param(100.0)};
         s.object.reference = SurfaceId("NOPE");
       }},
      {"aperture.reading_not_na", "/aperture/reading",
       [](System& s) { s.aperture.reading = rtt::model::ApertureReading::Real; }},
      {"stop.surface_unknown", "/aperture/stop",
       [](System& s) { s.aperture.stop = SurfaceId("NOPE"); }},
      {"stop.surface_kind", "/aperture/stop",
       [](System& s) { s.aperture.stop = SurfaceId("IMG"); }},
      {"aperture.stop_missing", "/aperture/type",
       [](System& s) {
         s.aperture.type = SystemApertureType::StopSize;
         element(s, 0).kind = ElementKind::ThinElement;
       }},
      {"fields.empty", "/fields/points", [](System& s) { s.fields.points.clear(); }},
      {"fields.coordinate_invalid", "/fields/points/0",
       [](System& s) { s.fields.points[0].x = kNaN; }},
      {"fields.weight_invalid", "/fields/points/0/weight",
       [](System& s) { s.fields.points[0].weight = -1.0; }},
      {"object.distance_invalid", "/object/distance",
       [](System& s) { s.object = {false, Param(-5.0)}; }},
      {"environment.temperature_invalid", "/environment/temperature_c",
       [](System& s) { s.environment.temperature_c = -300.0; }},
      {"environment.pressure_invalid", "/environment/pressure_atm",
       [](System& s) { s.environment.pressure_atm = -1.0; }},
      {"environment.medium_empty", "/environment/medium",
       [](System& s) { s.environment.medium.clear(); }},
      {"node.name_empty", "/root/children/1/name", [](System& s) { element(s, 1).name.clear(); }},
      {"node.name_duplicate", "/root/children/2/name",
       [](System& s) { element(s, 2).name = "L1"; }},
      {"node.root_inactive", "/root/active", [](System& s) { s.root.active = false; }},
      {"element.surface_count", "/root/children/1/surfaces",
       [](System& s) { element(s, 1).surfaces.pop_back(); }},
      {"element.plate_surface_not_plane", "/root/children/1/surfaces/0/shape",
       [](System& s) { element(s, 1).kind = ElementKind::Plate; }},
      {"element.material_missing", "/root/children/1/material",
       [](System& s) { element(s, 1).material.reset(); }},
      {"element.material_not_allowed", "/root/children/2/material",
       [](System& s) { element(s, 2).material = "AIR"; }},
      {"element.material_list_not_allowed", "/root/children/1/material",
       [](System& s) {
         element(s, 1).kind = ElementKind::Mirror;
         element(s, 1).material.reset();
         element(s, 1).segment_materials = {"CONST:1.5"};
       }},
      {"element.material_both", "/root/children/1/material",
       [](System& s) { element(s, 1).segment_materials = {"CONST:1.5"}; }},
      {"element.material_empty", "/root/children/1/material",
       [](System& s) { element(s, 1).material = ""; }},
      {"element.segment_count", "/root/children/1/material",
       [](System& s) {
         element(s, 1).material.reset();
         element(s, 1).segment_materials = {"CONST:1.5", "CONST:1.6"};
       }},
      {"stop.aperture_missing", "/root/children/0/surfaces/0/aperture",
       [](System& s) { element(s, 0).surfaces[0].aperture.reset(); }},
      {"stop.multiple", "/root/children/2",
       [](System& s) {
         element(s, 2).kind = ElementKind::Stop;
         element(s, 2).surfaces[0].aperture = CircularAperture{10.0, 0.0};
       }},
      {"surface.id_empty", "/root/children/1/surfaces/0/id",
       [](System& s) { element(s, 1).surfaces[0].id = SurfaceId(""); }},
      {"surface.id_duplicate", "/root/children/1/surfaces/1/id",
       [](System& s) { element(s, 1).surfaces[1].id = SurfaceId("L1.S1"); }},
      {"shape.radius_invalid", "/root/children/1/surfaces/0/shape/base/radius",
       [](System& s) { element(s, 1).surfaces[0].shape.base = Conic{Param(0.0), Param(0.0)}; }},
      {"shape.asphere_without_coefficients", "/root/children/1/surfaces/0/shape/base/coefficients",
       [](System& s) {
         element(s, 1).surfaces[0].shape.base = EvenAsphere{Param(51.68), Param(0.0), {}};
       }},
      // --- schema 0.9 (#314): odd asphere and axicon (ADR 0043, point 4)
      {"shape.curvature_invalid", "/root/children/1/surfaces/0/shape/base/curvature",
       [](System& s) {
         element(s, 1).surfaces[0].shape.base = OddAsphere{Param(kNaN), Param(0.0), {Param(1e-3)}};
       }},
      {"shape.conic_without_curvature", "/root/children/1/surfaces/0/shape/base/conic",
       [](System& s) {
         element(s, 1).surfaces[0].shape.base = OddAsphere{Param(0.0), Param(-1.0), {Param(1e-3)}};
       }},
      {"shape.axicon_angle_invalid", "/root/children/1/surfaces/0/shape/base/angle_deg",
       [](System& s) { element(s, 1).surfaces[0].shape.base = Axicon{Param(90.0)}; }},
      // Q-con and Q-bfs (ADR 0043, points 2 and 4); L1.S1 has the aperture radius 12.7 mm.
      {"shape.normalization_radius_invalid",
       "/root/children/1/surfaces/0/shape/base/normalization_radius",
       [](System& s) {
         element(s, 1).surfaces[0].shape.base =
             QCon{Param(0.01), Param(0.0), Param(0.0), {Param(1e-3)}};
       }},
      {"shape.normalization_radius_exceeded",
       "/root/children/1/surfaces/0/shape/base/normalization_radius",
       [](System& s) {
         element(s, 1).surfaces[0].shape.base =
             QBfs{Param(0.01), Param(0.0), Param(10.0), {Param(1e-3)}};
       }},
      {"shape.zernike_radius_invalid",
       "/root/children/1/surfaces/0/shape/terms/0/normalization_radius",
       [](System& s) {
         element(s, 1).surfaces[0].shape.terms.push_back(ZernikeSag{Param(0.0), {Param(1e-3)}});
       }},
      {"shape.zernike_without_coefficients",
       "/root/children/1/surfaces/0/shape/terms/0/coefficients",
       [](System& s) {
         element(s, 1).surfaces[0].shape.terms.push_back(ZernikeSag{Param(10.0), {}});
       }},
      {"shape.grid_size_invalid", "/root/children/1/surfaces/0/shape/terms/0/nx",
       [](System& s) {
         element(s, 1).surfaces[0].shape.terms.push_back(rtt::model::GridSag{
             2, 3, 1.0, 1.0, 0.0, 0.0, std::vector<double>(6, 0.0), {}, {}, {}});
       }},
      {"shape.grid_spacing_invalid", "/root/children/1/surfaces/0/shape/terms/0/spacing_y",
       [](System& s) {
         element(s, 1).surfaces[0].shape.terms.push_back(rtt::model::GridSag{
             3, 3, 1.0, 0.0, 0.0, 0.0, std::vector<double>(9, 0.0), {}, {}, {}});
       }},
      {"shape.grid_values_invalid", "/root/children/1/surfaces/0/shape/terms/0/dz_dy",
       [](System& s) {
         // Only part of the derivative lists.
         element(s, 1).surfaces[0].shape.terms.push_back(
             rtt::model::GridSag{3,
                                 3,
                                 1.0,
                                 1.0,
                                 0.0,
                                 0.0,
                                 std::vector<double>(9, 0.0),
                                 std::vector<double>(9, 0.0),
                                 {},
                                 std::vector<double>(9, 0.0)});
       }},
      {"shape.grid_aperture_outside", "/root/children/1/surfaces/0/shape/terms/0",
       [](System& s) {
         // A 3 x 3 grid with spacing 1 covers [-1, 1]^2, the aperture of L1.S1 reaches further.
         element(s, 1).surfaces[0].shape.terms.push_back(rtt::model::GridSag{
             3, 3, 1.0, 1.0, 0.0, 0.0, std::vector<double>(9, 0.0), {}, {}, {}});
       }},
      {"shape.grid_vertex_outside", "/root/children/1/surfaces/0/shape/terms/0",
       [](System& s) {
         // Centred on x = 50 mm, covering [40, 60] in x: the vertex lies outside (compile).
         element(s, 1).surfaces[0].shape.terms.push_back(rtt::model::GridSag{
             3, 3, 10.0, 10.0, 50.0, 0.0, std::vector<double>(9, 0.0), {}, {}, {}});
       }},
      {"shape.xy_radius_invalid", "/root/children/1/surfaces/0/shape/terms/0/normalization_radius",
       [](System& s) {
         element(s, 1).surfaces[0].shape.terms.push_back(
             rtt::model::XyPolynomial{Param(-1.0), {Param(1e-3)}});
       }},
      {"shape.xy_terms_invalid", "/root/children/1/surfaces/0/shape/terms/0/coefficients",
       [](System& s) {
         element(s, 1).surfaces[0].shape.terms.push_back(
             rtt::model::XyPolynomial{Param(10.0), std::vector<Param>(231, Param(0.0))});
       }},
      {"shape.xy_without_coefficients", "/root/children/1/surfaces/0/shape/terms/0/coefficients",
       [](System& s) {
         element(s, 1).surfaces[0].shape.terms.push_back(rtt::model::XyPolynomial{Param(10.0), {}});
       }},
      {"surface_aperture.radius_invalid", "/root/children/1/surfaces/0/aperture/radius",
       [](System& s) { element(s, 1).surfaces[0].aperture = CircularAperture{0.0, 0.0}; }},
      {"surface_aperture.inner_radius_invalid", "/root/children/1/surfaces/0/aperture/inner_radius",
       [](System& s) { element(s, 1).surfaces[0].aperture = CircularAperture{12.7, 13.0}; }},
      {"surface_aperture.half_width_invalid", "/root/children/1/surfaces/0/aperture",
       [](System& s) { element(s, 1).surfaces[0].aperture = RectangularAperture{0.0, 1.0}; }},
      {"surface_aperture.semi_axis_invalid", "/root/children/1/surfaces/0/aperture",
       [](System& s) { element(s, 1).surfaces[0].aperture = EllipticalAperture{1.0, 0.0}; }},
      {"surface_aperture.sides_invalid", "/root/children/1/surfaces/0/aperture/sides",
       [](System& s) {
         element(s, 1).surfaces[0].aperture = RegularPolygonAperture{2, Param(10.0), 0.0};
       }},
      {"surface_aperture.circumradius_invalid", "/root/children/1/surfaces/0/aperture/circumradius",
       [](System& s) {
         element(s, 1).surfaces[0].aperture = RegularPolygonAperture{6, Param(0.0), 0.0};
       }},
      {"surface_aperture.rotation_invalid", "/root/children/1/surfaces/0/aperture/rotation_deg",
       [](System& s) {
         element(s, 1).surfaces[0].aperture =
             RegularPolygonAperture{6, Param(10.0), std::numeric_limits<double>::infinity()};
       }},
      {"surface_aperture.vertices_invalid", "/root/children/1/surfaces/0/aperture/vertices",
       [](System& s) {
         element(s, 1).surfaces[0].aperture = PolygonAperture{{{0.0, 0.0}, {1.0, 0.0}}};
       }},
      // Obscurations (ADR 0050, point 3).
      {"surface_obscuration.radius_invalid", "/root/children/1/surfaces/0/obscurations/0/radius",
       [](System& s) {
         element(s, 1).surfaces[0].obscurations = {CircularObscuration{Param(0.0), {}, {}}};
       }},
      {"surface_obscuration.half_width_invalid", "/root/children/1/surfaces/0/obscurations/0",
       [](System& s) {
         element(s, 1).surfaces[0].obscurations = {
             RectangularObscuration{Param(1.0), Param(-1.0), {}, {}, 0.0}};
       }},
      {"surface_obscuration.semi_axis_invalid", "/root/children/1/surfaces/0/obscurations/0",
       [](System& s) {
         element(s, 1).surfaces[0].obscurations = {
             EllipticalObscuration{Param(0.0), Param(1.0), {}, {}, 0.0}};
       }},
      {"surface_obscuration.rotation_invalid",
       "/root/children/1/surfaces/0/obscurations/0/rotation_deg",
       [](System& s) {
         element(s, 1).surfaces[0].obscurations = {RectangularObscuration{
             Param(1.0), Param(1.0), {}, {}, std::numeric_limits<double>::quiet_NaN()}};
       }},
      {"surface_obscuration.covers_aperture", "/root/children/1/surfaces/0/obscurations/0/radius",
       [](System& s) {
         element(s, 1).surfaces[0].obscurations = {CircularObscuration{Param(1.0e4), {}, {}}};
       }},
      {"surface_aperture.polygon_self_intersecting",
       "/root/children/1/surfaces/0/aperture/vertices",
       [](System& s) {  // a bow tie
         element(s, 1).surfaces[0].aperture =
             PolygonAperture{{{0.0, 0.0}, {2.0, 2.0}, {2.0, 0.0}, {0.0, 2.0}}};
       }},
      {"phase.lines_per_mm_invalid", "/root/children/1/surfaces/0/phases/0/lines_per_mm",
       [](System& s) {
         element(s, 1).surfaces[0].phases.push_back(LinearGrating{Param(0.0), 0.0});
       }},
      {"phase.radius_invalid", "/root/children/1/surfaces/0/phases/0/normalization_radius",
       [](System& s) { element(s, 1).surfaces[0].phases.push_back(RadialPhase{Param(0.0), {}}); }},
      {"interaction.reflectance_invalid", "/root/children/1/surfaces/0/interaction",
       [](System& s) { element(s, 1).surfaces[0].interaction = IdealBeamSplitter{1.5, 0.5}; }},
      {"interaction.coating_name_empty", "/root/children/1/surfaces/0/interaction/name",
       [](System& s) { element(s, 1).surfaces[0].interaction = CoatingRef{""}; }},
      {"interaction.axis_invalid", "/root/children/1/surfaces/0/interaction/transmission_axis",
       [](System& s) {
         element(s, 1).surfaces[0].interaction = IdealPolarizer{{0.0, 0.0, 0.0}, 0.0};
       }},
      {"interaction.extinction_ratio_invalid",
       "/root/children/1/surfaces/0/interaction/extinction_ratio",
       [](System& s) {
         element(s, 1).surfaces[0].interaction = IdealPolarizer{{1.0, 0.0, 0.0}, 2.0};
       }},
      {"interaction.retardance_invalid", "/root/children/1/surfaces/0/interaction/retardance_waves",
       [](System& s) {
         element(s, 1).surfaces[0].interaction = IdealRetarder{{1.0, 0.0, 0.0}, kNaN};
       }},
      // The ideal lenses (#178, ADR 0031): the stop becomes a thin element with the lens.
      {"interaction.ideal_lens_not_allowed", "/root/children/1/surfaces/0/interaction",
       [](System& s) {
         element(s, 1).surfaces[0].interaction = IdealLens{Param(50.0), std::nullopt};
       }},
      {"interaction.focal_length_invalid", "/root/children/0/surfaces/0/interaction/focal_length",
       [](System& s) {
         element(s, 0).kind = ElementKind::ThinElement;
         element(s, 0).surfaces[0].interaction = IdealLens{Param(0.0), std::nullopt};
       }},
      {"interaction.object_distance_invalid",
       "/root/children/0/surfaces/0/interaction/object_distance",
       [](System& s) {
         element(s, 0).kind = ElementKind::ThinElement;
         element(s, 0).surfaces[0].interaction = IdealCylinderLens{Param(50.0), 0.0, Param(0.0)};
       }},
      {"paths.empty", "/paths", [](System& s) { s.paths.clear(); }},
      {"paths.name_empty", "/paths/0/name", [](System& s) { s.paths[0].name.clear(); }},
      {"paths.name_duplicate", "/paths/1/name", [](System& s) { s.paths.push_back(s.paths[0]); }},
      {"paths.events_empty", "/paths/0/events", [](System& s) { s.paths = {{"x", false, {}}}; }},
      {"paths.unknown_surface", "/paths/0/events/0/surface",
       [](System& s) { s.paths = {{"x", false, {{SurfaceId("NOPE"), EventKind::Transmit, 0}}}}; }},
      {"paths.order_not_allowed", "/paths/0/events/0/order",
       [](System& s) { s.paths = {{"x", false, {{SurfaceId("STO"), EventKind::Transmit, 1}}}}; }},
      {"surface.efficiency_invalid", "/root/children/1/surfaces/0/diffraction_efficiency",
       [](System& s) {
         element(s, 1).surfaces[0].diffraction_efficiency =
             std::vector<DiffractionEfficiency>{{1, 0.5}};
       }},
      {"crystal.kind_not_allowed", "/root/children/2/material",
       [](System& s) {
         element(s, 2).crystal = CrystalMaterial{"CONST:1.66", "CONST:1.49"};
         element(s, 2).optic_axis = std::array<double, 3>{0.0, 0.0, 1.0};
       }},
      {"crystal.material_conflict", "/root/children/1/material",
       [](System& s) {
         element(s, 1).crystal = CrystalMaterial{"CONST:1.66", "CONST:1.49"};
         element(s, 1).optic_axis = std::array<double, 3>{0.0, 0.0, 1.0};
       }},
      {"crystal.optic_axis_missing", "/root/children/1/optic_axis",
       [](System& s) {
         element(s, 1).material.reset();
         element(s, 1).crystal = CrystalMaterial{"CONST:1.66", "CONST:1.49"};
       }},
      {"crystal.optic_axis_invalid", "/root/children/1/optic_axis",
       [](System& s) {
         element(s, 1).material.reset();
         element(s, 1).crystal = CrystalMaterial{"CONST:1.66", "CONST:1.49"};
         element(s, 1).optic_axis = std::array<double, 3>{0.0, 0.0, 0.0};
       }},
      {"crystal.optic_axis_not_allowed", "/root/children/1/optic_axis",
       [](System& s) { element(s, 1).optic_axis = std::array<double, 3>{0.0, 0.0, 1.0}; }},
      // --- compile()
      {"crystal.unsupported", "/paths/0/events",
       [](System& s) {
         element(s, 1).material.reset();
         element(s, 1).crystal = CrystalMaterial{"CONST:1.66", "CONST:1.49"};
         element(s, 1).optic_axis = std::array<double, 3>{0.0, 1.0, 1.0};
       }},
      {"crystal.absorbing", "/root/children/1/material/ordinary",
       [](System& s) {
         element(s, 1).material.reset();
         element(s, 1).crystal = CrystalMaterial{"CONST:1.66,0.01", "CONST:1.49"};
         element(s, 1).optic_axis = std::array<double, 3>{0.0, 1.0, 1.0};
       }},
      {"crystal.interaction_unsupported", "/root/children/1/surfaces/0/interaction",
       [](System& s) {
         element(s, 1).material.reset();
         element(s, 1).crystal = CrystalMaterial{"CONST:1.66", "CONST:1.49"};
         element(s, 1).optic_axis = std::array<double, 3>{0.0, 1.0, 1.0};
         element(s, 1).surfaces[0].interaction = IdealMirror{};
       }},
      {"scatter.crystal", "/root/children/1/surfaces/0/scatter",  // ADR 0060, point 9
       [](System& s) {
         element(s, 1).material.reset();
         element(s, 1).crystal = CrystalMaterial{"CONST:1.66", "CONST:1.49"};
         element(s, 1).optic_axis = std::array<double, 3>{0.0, 1.0, 1.0};
         rtt::model::SurfaceScatter sc;
         sc.reflect = rtt::model::LambertScatter{0.1};
         element(s, 1).surfaces[0].scatter = sc;
       }},
      // BSDF tables (ADR 0060, point 6; #459 PR 5)
      {"scatter.table_unknown", "/root/children/1/surfaces/0/scatter/reflect/name",
       [](System& s) {
         rtt::model::SurfaceScatter sc;
         sc.reflect = rtt::model::TableScatter{"T:NONE"};
         element(s, 1).surfaces[0].scatter = sc;
       }},
      {"scatter.table_wavelength", "/root/children/1/surfaces/0/scatter/reflect/name",
       [](System& s) {
         rtt::model::SurfaceScatter sc;
         sc.reflect = rtt::model::TableScatter{"T:NARROW"};
         element(s, 1).surfaces[0].scatter = sc;
       }},
      {"scatter.table_tis", "/root/children/1/surfaces/0/scatter/transmit/name",
       [](System& s) {
         rtt::model::SurfaceScatter sc;
         sc.transmit = rtt::model::TableScatter{"T:HIGH"};
         element(s, 1).surfaces[0].scatter = sc;
       }},
      {"scatter.table_range", "/root/children/1/surfaces/0/scatter/reflect/name",
       [](System& s) {
         rtt::model::SurfaceScatter sc;
         sc.reflect = rtt::model::TableScatter{"T:SHORT"};
         element(s, 1).surfaces[0].scatter = sc;
       }},
      {"paths.crystal_mode_required", "/paths/0/events/1",
       [](System& s) {
         element(s, 1).material.reset();
         element(s, 1).crystal = CrystalMaterial{"CONST:1.66", "CONST:1.49"};
         element(s, 1).optic_axis = std::array<double, 3>{0.0, 1.0, 1.0};
         s.paths = {{"x",
                     false,
                     {{SurfaceId("STO"), EventKind::Transmit, 0},
                      {SurfaceId("L1.S1"), EventKind::Refract, 0},
                      {SurfaceId("L1.S2"), EventKind::Refract, 0}}}};
       }},
      {"paths.ideal_lens_event", "/paths/0/events/0",
       [](System& s) {
         element(s, 0).kind = ElementKind::ThinElement;
         element(s, 0).surfaces[0].interaction = IdealLens{Param(50.0), std::nullopt};
         s.paths = {{"x",
                     false,
                     {{SurfaceId("STO"), EventKind::Refract, 0},
                      {SurfaceId("L1.S1"), EventKind::Refract, 0},
                      {SurfaceId("L1.S2"), EventKind::Refract, 0}}}};
       }},
      {"paths.mode_without_crystal", "/paths/0/events/1",
       [](System& s) {
         s.paths = {{"x",
                     false,
                     {{SurfaceId("STO"), EventKind::Transmit, 0},
                      {SurfaceId("L1.S1"), EventKind::Ordinary, 0},
                      {SurfaceId("L1.S2"), EventKind::Refract, 0}}}};
       }},
      {"wavelengths.too_many", "/wavelengths",
       [](System& s) {
         s.wavelengths.assign(65536, {0.5876, 1.0, false});
         s.wavelengths[0].reference = true;
       }},
      {"material.unknown", "/root/children/1/material",
       [](System& s) { element(s, 1).material = "NOPE:X"; }},
      {"material.wavelength_out_of_range", "/root/children/1/material",
       [](System& s) { element(s, 1).material = "TEST:NARROW"; }},
      {"shape.zernike_terms_invalid", "/root/children/1/surfaces/0/shape/terms/0/coefficients",
       [](System& s) {
         element(s, 1).surfaces[0].shape.terms.push_back(
             rtt::model::ZernikeFringeSag{Param(10.0), std::vector<Param>(38, Param(0.0))});
       }},
      {"coating.unknown", "/root/children/1/surfaces/0/interaction/name",
       [](System& s) { element(s, 1).surfaces[0].interaction = CoatingRef{"T:NOPE"}; }},
      {"coating.no_substrate", "/root/children/1/surfaces/0/interaction",
       [](System& s) {
         element(s, 1).kind = ElementKind::Mirror;
         element(s, 1).material.reset();
         element(s, 1).surfaces[0].interaction = CoatingRef{"T:OK"};
       }},
      {"coating.not_allowed", "/root/children/0/surfaces/0/interaction",
       [](System& s) { element(s, 0).surfaces[0].interaction = CoatingRef{"T:OK"}; }},
      {"coating.substrate_ambiguous", "/root/children/1/surfaces/1/interaction",
       [](System& s) {
         make_doublet(s);
         element(s, 1).surfaces[1].interaction = CoatingRef{"T:OK"};
       }},
      {"coating.layer_material_unknown", "/root/children/1/surfaces/0/interaction/name",
       [](System& s) { element(s, 1).surfaces[0].interaction = CoatingRef{"T:BAD_LAYER"}; }},
      {"coating.design_wavelength_out_of_range", "/root/children/1/surfaces/0/interaction/name",
       [](System& s) { element(s, 1).surfaces[0].interaction = CoatingRef{"T:QW_OUT"}; }},
      {"coating.thickness_invalid", "/root/children/1/surfaces/0/interaction/name",
       [](System& s) { element(s, 1).surfaces[0].interaction = CoatingRef{"T:QW_NEG"}; }},
      {"coating.wavelength_out_of_range", "/root/children/1/surfaces/0/interaction/name",
       [](System& s) { element(s, 1).surfaces[0].interaction = CoatingRef{"T:NARROW"}; }},
      {"paths.mangin_mirror_automatic", "/root/children/1/surfaces",
       [](System& s) { element(s, 1).kind = ElementKind::Mirror; }},
      {"paths.uniform_plate_automatic", "/root/children/1/surfaces",
       [](System& s) {
         make_doublet(s);
         element(s, 1).kind = ElementKind::Plate;
         element(s, 1).segment_materials.clear();
         element(s, 1).material = "CONST:1.5";
       }},
      {"paths.inner_surface_ambiguous", "/paths/0/events/0",
       [](System& s) {
         make_doublet(s);
         s.paths = {{"x", false, {{SurfaceId("L1.S2"), EventKind::Refract, 0}}}};
       }},
      // Second producing sites of codes with several (second review of #98, H1).
      {"element.surface_count", "/root/children/1/surfaces",
       [](System& s) {
         element(s, 1).kind = ElementKind::Plate;
         element(s, 1).surfaces.pop_back();
       }},
      {"element.surface_count", "/root/children/1/surfaces",
       [](System& s) {
         element(s, 1).kind = ElementKind::Mirror;
         element(s, 1).surfaces.clear();
       }},
      {"element.surface_count", "/root/children/0/surfaces",
       [](System& s) { element(s, 0).surfaces.push_back(element(s, 0).surfaces[0]); }},
      {"element.material_empty", "/root/children/1/material/0",
       [](System& s) {
         element(s, 1).material.reset();
         element(s, 1).segment_materials = {""};
       }},
      {"interaction.axis_invalid", "/root/children/1/surfaces/0/interaction/fast_axis",
       [](System& s) {
         element(s, 1).surfaces[0].interaction = IdealRetarder{{0.0, 0.0, 0.0}, 0.25};
       }},
      {"node.name_empty", "/root/name", [](System& s) { s.root.name.clear(); }},
      // coating.no_substrate for a lens or plate is not reachable after validate(): both need a
      // material (element.material_missing), and an unresolved one keeps a placeholder medium.
      {"stop.not_on_path", "/paths/1",
       [](System& s) {
         // The stop inside an assembly is found as well (review of #86 B).
         rtt::model::Assembly group;
         group.name = "front";
         group.children.push_back(s.root.children[0]);
         s.root.children[0] = {group};
         s.paths.push_back({"lens only",
                            false,
                            {{SurfaceId("L1.S1"), EventKind::Refract, 0},
                             {SurfaceId("L1.S2"), EventKind::Refract, 0}}});
       }},
      {"stop.not_on_path", "/paths/1",
       [](System& s) {
         s.paths.push_back({"lens only",
                            false,
                            {{SurfaceId("L1.S1"), EventKind::Refract, 0},
                             {SurfaceId("L1.S2"), EventKind::Refract, 0}}});
       }},
      // --- #335: silent assumptions of compile and validate
      {"environment.air_out_of_range", "/environment/medium",
       [](System& s) { s.environment.temperature_c = 120.0; }},
      {"interaction.coating_reference_invalid", "/root/children/1/surfaces/0/interaction/name",
       [](System& s) { element(s, 1).surfaces[0].interaction = CoatingRef{"AR_VIS"}; }},
      {"interaction.coating_reference_invalid", "/root/children/1/surfaces/0/interaction/name",
       [](System& s) { element(s, 1).surfaces[0].interaction = CoatingRef{"A:B:C"}; }},
      {"paths.segment_skipped", "/paths/0/events/2",
       [](System& s) {
         make_doublet(s);
         s.paths = {{"skip",
                     false,
                     {{SurfaceId("STO"), EventKind::Transmit, 0},
                      {SurfaceId("L1.S1"), EventKind::Refract, 0},
                      {SurfaceId("L1.S3"), EventKind::Refract, 0},
                      {SurfaceId("IMG"), EventKind::Transmit, 0}}}};
       }},
      {"paths.transmit_medium_change", "/paths/0/events/1",
       [](System& s) {
         s.paths = {{"tunnel",
                     false,
                     {{SurfaceId("STO"), EventKind::Transmit, 0},
                      {SurfaceId("L1.S1"), EventKind::Transmit, 0},
                      {SurfaceId("IMG"), EventKind::Transmit, 0}}}};
       }},
      // --- ADR 0049 (#380): nodes taken out of the computation with active false
      {"stop.inactive", "/root/children/0", [](System& s) { element(s, 0).active = false; }},
      {"stop.inactive", "/aperture/stop",
       [](System& s) {
         element(s, 0).kind = ElementKind::ThinElement;
         element(s, 1).surfaces[0].aperture = CircularAperture{10.0, 0.0};
         s.aperture.stop = SurfaceId("L1.S1");
         element(s, 1).active = false;
       }},
      {"paths.inactive_surface", "/paths/1/events/1",
       [](System& s) {
         element(s, 1).active = false;
         s.paths.push_back({"explicit",
                            false,
                            {{SurfaceId("STO"), EventKind::Transmit, 0},
                             {SurfaceId("L1.S1"), EventKind::Refract, 0},
                             {SurfaceId("L1.S2"), EventKind::Refract, 0},
                             {SurfaceId("IMG"), EventKind::Transmit, 0}}});
       }},
      {"paths.inactive_mirror", "/root/children/2",
       [](System& s) {
         element(s, 2).kind = ElementKind::Mirror;
         element(s, 2).active = false;
       }},
      {"paths.image_changed", "/paths/0", [](System& s) { element(s, 2).active = false; }},
      {"paths.all_inactive", "/paths/0",
       [](System& s) {
         for (auto& child : s.root.children) std::get<Element>(child.value).active = false;
       }},
      {"merit.surface_inactive", "/optimization/operands/0/surface",
       [](System& s) {
         element(s, 1).active = false;
         s.optimization.operands = {ray_y("L1.S1")};
       }},
      // --- schema 0.4 (#162): relative placement (ADR 0028), parameter table (ADR 0029)
      {"pose.relative_first_surface", "/root/children/1/surfaces/0/pose/reference",
       [](System& s) {
         element(s, 1).surfaces[0].pose.reference = PoseReference::RelativeToSibling;
       }},
      {"pose.no_preceding", "/root/children/0/pose/reference",
       [](System& s) { element(s, 0).pose.reference = PoseReference::RelativeToPreceding; }},
      {"pose.no_sibling", "/root/children/0/pose/reference",
       [](System& s) { element(s, 0).pose.reference = PoseReference::RelativeToSibling; }},
      {"parameters.name_invalid", "/parameters/0/name",
       [](System& s) { s.parameters = {row("2D", 1.0)}; }},
      {"parameters.name_duplicate", "/parameters/1/name",
       [](System& s) { s.parameters = {row("D", 1.0), row("D", 2.0)}; }},
      {"parameters.values_count", "/parameters/0/values",
       [](System& s) { s.parameters = {row("D", std::vector<double>{1.0, 2.0})}; }},
      {"parameters.variable_expression", "/parameters/1/variable",
       [](System& s) {
         s.parameters = {row("D", 1.0), row("E", ParameterExpression{"2 * D"})};
         s.parameters[1].variable = true;
       }},
      // evaluating codes of the table (#164)
      {"parameters.expression_syntax", "/parameters/0/expression",
       [](System& s) { s.parameters = {row("D", ParameterExpression{"2 +"})}; }},
      {"parameters.unknown_name", "/parameters/0/expression",
       [](System& s) { s.parameters = {row("D", ParameterExpression{"2 * E"})}; }},
      {"parameters.forward_reference", "/parameters/0/expression",
       [](System& s) { s.parameters = {row("D", ParameterExpression{"2 * E"}), row("E", 1.0)}; }},
      {"parameters.not_finite", "/parameters/1/expression",
       [](System& s) {
         s.configurations = {{"a"}, {"b"}};
         s.parameters = {row("D", std::vector<double>{1.0, 0.0}),
                         row("E", ParameterExpression{"1 / D"})};
       }},
      {"param.unknown_parameter", "/root/children/2/pose/position/2/param",
       [](System& s) { element(s, 2).pose.position[2] = Param::bound("D"); }},
      {"param.bound_conflict", "/root/children/2/pose/position/2",
       [](System& s) {
         s.parameters = {row("D", 106.363)};
         Param p = Param::bound("D");
         p.variable = true;
         element(s, 2).pose.position[2] = p;
       }},
      {"bounds.invalid", "/parameters/0/min",
       [](System& s) {
         s.parameters = {row("D", 1.0)};
         s.parameters[0].min = 2.0;
         s.parameters[0].max = 0.0;
       }},
      {"bounds.value_outside", "/parameters/0/value",
       [](System& s) {
         s.parameters = {row("D", 1.0)};
         s.parameters[0].max = 0.5;
       }},
      {"configurations.name_invalid", "/configurations/0/name",
       [](System& s) { s.configurations = {{""}}; }},
      {"configurations.name_duplicate", "/configurations/1/name",
       [](System& s) { s.configurations = {{"a"}, {"a"}}; }},
      {"value.not_finite", "/root/children/1/pose/pivot/2",
       [](System& s) { element(s, 1).pose.pivot[2] = kNaN; }},
      // validate, merit function (ADR 0030, #162 part B)
      {"merit.unknown_path", "/optimization/operands/0/path",
       [](System& s) { s.optimization.operands = {spot_rms("other")}; }},
      {"merit.unknown_configuration", "/optimization/operands/0/configuration",
       [](System& s) {
         rtt::model::SpotRmsOperand o = spot_rms("main");
         o.common.configuration = "far";
         s.optimization.operands = {o};
       }},
      {"merit.unknown_parameter", "/optimization/operands/0/parameter",
       [](System& s) { s.optimization.operands = {rtt::model::ParamValueOperand{{}, "D"}}; }},
      {"merit.surface_not_on_path", "/optimization/operands/0/surface",
       [](System& s) { s.optimization.operands = {ray_y("NONE")}; }},
      {"merit.surface_ambiguous", "/optimization/operands/0/surface",
       [](System& s) {
         s.paths = {{"main",
                     false,
                     {{SurfaceId("STO"), EventKind::Transmit, 0},
                      {SurfaceId("L1.S1"), EventKind::Refract, 0},
                      {SurfaceId("L1.S2"), EventKind::Reflect, 0},
                      {SurfaceId("L1.S1"), EventKind::Refract, 0}}}};
         s.optimization.operands = {ray_y("L1.S1")};
       }},
      {"merit.index_out_of_range", "/optimization/operands/0/field",
       [](System& s) {
         rtt::model::SpotRmsOperand o = spot_rms("main");
         o.field = 9;
         s.optimization.operands = {o};
       }},
      {"merit.constraint_weight", "/optimization/operands/0/weight",
       [](System& s) {
         rtt::model::SpotRmsOperand o = spot_rms("main");
         o.common.constraint = rtt::model::ConstraintKind::Equal;
         o.common.weight = 2.0;
         s.optimization.operands = {o};
       }},
      {"merit.weight_invalid", "/optimization/operands/0/weight",
       [](System& s) {
         rtt::model::SpotRmsOperand o = spot_rms("main");
         o.common.weight = -1.0;
         s.optimization.operands = {o};
       }},
      {"merit.sampling_invalid", "/optimization/operands/0/rings",
       [](System& s) {
         rtt::model::SpotRmsOperand o = spot_rms("main");
         o.rings = 0;
         s.optimization.operands = {o};
       }},
      {"merit.selection_empty", "/optimization/generators/0/fields",
       [](System& s) {
         rtt::model::SpotGenerator g;
         g.path = "main";
         g.fields = std::vector<std::uint16_t>{};
         s.optimization.generators = {g};
       }},
      {"merit.polychromatic_wavelength", "/optimization/operands/0/wavelength",
       [](System& s) {
         rtt::model::SpotRmsOperand o = spot_rms("main");
         o.polychromatic = true;
         o.wavelength = 0;
         s.optimization.operands = {o};
       }},
      // --- schema 0.6 (#253): the tolerance set (ADR 0035, point 9)
      {"tolerances.unknown_target", "/tolerances/items/0/node",
       [](System& s) {
         s.tolerances.items = {
             tolerance("a", ToleranceAnchor::Node, "L9", ToleranceKind::DecenterX)};
       }},
      {"tolerances.target_invalid", "/tolerances/items/0/kind",
       [](System& s) {
         s.tolerances.items = {
             tolerance("a", ToleranceAnchor::Surface, "L1.S2", ToleranceKind::Radius)};
       }},
      {"tolerances.bound_param", "/tolerances/items/0",
       [](System& s) {
         ParameterRow row;
         row.name = "D";
         row.form = 106.363;
         s.parameters = {row};
         element(s, 2).pose.position[2] = Param::bound("D");
         s.tolerances.items = {
             tolerance("a", ToleranceAnchor::Node, "image", ToleranceKind::Thickness)};
       }},
      {"tolerances.limit_invalid", "/tolerances/items/0/limit",
       [](System& s) {
         s.tolerances.items = {
             tolerance("a", ToleranceAnchor::Node, "L1", ToleranceKind::DecenterX, 0.0)};
       }},
      {"tolerances.id_invalid", "/tolerances/items/0/id",
       [](System& s) {
         s.tolerances.items = {
             tolerance("", ToleranceAnchor::Node, "L1", ToleranceKind::DecenterX)};
       }},
      {"tolerances.id_duplicate", "/tolerances/items/1/id",
       [](System& s) {
         s.tolerances.items = {
             tolerance("a", ToleranceAnchor::Node, "L1", ToleranceKind::DecenterX),
             tolerance("a", ToleranceAnchor::Node, "L1", ToleranceKind::DecenterY)};
       }},
      {"tolerances.quantity_duplicate", "/tolerances/items/1",
       [](System& s) {
         s.tolerances.items = {
             tolerance("a", ToleranceAnchor::Node, "L1", ToleranceKind::DecenterX),
             tolerance("b", ToleranceAnchor::Node, "L1", ToleranceKind::DecenterX)};
       }},
      {"tolerances.id_hash_collision", "/tolerances/items/1/id",
       [](System& s) {
         // FNV-1a 64 of both ids is 0x4EAC0C95540867E4 (RFC 9923, Sec. 2 and 5).
         s.tolerances.items = {tolerance("8yn0iYCKYHlIj4-BwPqk", ToleranceAnchor::Node, "L1",
                                         ToleranceKind::DecenterX),
                               tolerance("GReLUrM4wMqfg9yzV3KQ", ToleranceAnchor::Node, "L1",
                                         ToleranceKind::DecenterY)};
       }},
      {"tolerances.class_unknown", "/tolerances/class",
       [](System& s) { s.tolerances.tolerance_class = static_cast<ToleranceClass>(7); }},
      {"tolerances.abbe_on_const", "/tolerances/items/0/kind",
       [](System& s) {
         element(s, 1).material = "CONST:1.5";
         s.tolerances.items = {tolerance("a", ToleranceAnchor::Node, "L1", ToleranceKind::Abbe)};
       }},
      {"tolerances.material_unsupported", "/tolerances/items/0/node",
       [](System& s) {
         element(s, 1).material = "CONST:1.5,2.0";
         s.tolerances.items = {tolerance("a", ToleranceAnchor::Node, "L1", ToleranceKind::Index)};
       }},
      {"tolerances.compensator_target", "/tolerances/compensators/0",
       [](System& s) {
         s.tolerances.compensators = {detector_focus(-1.0, 1.0)};
         s.tolerances.compensators[0].target.param.reset();
         s.tolerances.compensator_merit = rtt::model::Optimization{{spot_rms("main")}, {}};
       }},
      {"tolerances.compensator_bounds", "/tolerances/compensators/0/travel_min",
       [](System& s) {
         s.tolerances.compensators = {detector_focus(0.0, 1.0)};
         s.tolerances.compensator_merit = rtt::model::Optimization{{spot_rms("main")}, {}};
       }},
      {"tolerances.compensator_merit_missing", "/tolerances/compensators",
       [](System& s) { s.tolerances.compensators = {detector_focus(-1.0, 1.0)}; }},
      {"tolerances.criterion_bounds", "/tolerances/criteria/0",
       [](System& s) {
         s.tolerances.criteria = {rtt::model::Criterion{"spot", spot_rms("main"), std::nullopt,
                                                        std::nullopt, std::nullopt}};
       }},
      {"tolerances.monte_carlo_invalid", "/tolerances/monte_carlo/trials",
       [](System& s) { s.tolerances.monte_carlo = rtt::model::MonteCarloDefaults{1, 0}; }},
      // validate: the section "nonsequential" (ADR 0057, point 9)
      {"nonsequential.option_invalid", "/nonsequential/max_depth",
       [](System& s) { nonseq(s).max_depth = 0; }},
      {"nonsequential.name_empty", "/nonsequential/sources/0/name",
       [](System& s) { nonseq(s).sources[0].name.clear(); }},
      {"nonsequential.name_duplicate", "/nonsequential/detectors/1/name",
       [](System& s) {
         auto& n = nonseq(s);
         n.detectors.push_back(n.detectors[0]);
       }},
      {"nonsequential.angle_invalid", "/nonsequential/sources/0/max_angle_deg",
       [](System& s) {
         auto& src = nonseq(s).sources[0];
         src.kind = rtt::model::SourceKind::Lambert;
         src.shape = rtt::model::SourceCircle{1.0};
         src.max_angle_deg = 91.0;
       }},
      {"nonsequential.shape_invalid", "/nonsequential/sources/0/shape/half_width_y",
       [](System& s) {
         auto& src = nonseq(s).sources[0];
         src.kind = rtt::model::SourceKind::Collimated;
         src.shape = rtt::model::SourceRectangle{1.0, 0.0};
       }},
      {"nonsequential.power_invalid", "/nonsequential/sources/0/power",
       [](System& s) { nonseq(s).sources[0].power = kNaN; }},
      // --- schema 0.16 (#459): surface scattering and its options (ADR 0060)
      {"nonsequential.roulette_ineffective", "/nonsequential/roulette/threshold",
       [](System& s) { nonseq(s).roulette_threshold = 1e-9; }},
      {"scatter.parameter_invalid", "/root/children/1/surfaces/0/scatter/reflect/rho",
       [](System& s) {
         rtt::model::SurfaceScatter sc;
         sc.reflect = rtt::model::LambertScatter{2.0};
         element(s, 1).surfaces[0].scatter = sc;
       }},
      {"scatter.side_without_branch", "/root/children/1/surfaces/0/scatter/transmit",
       [](System& s) {
         rtt::model::SurfaceScatter sc;
         sc.transmit = rtt::model::LambertScatter{0.1};
         element(s, 1).surfaces[0].scatter = sc;
         element(s, 1).surfaces[0].interaction = rtt::model::IdealMirror{};
       }},
      {"scatter.target_invalid", "/root/children/1/surfaces/0/scatter/target/element",
       [](System& s) {
         rtt::model::SurfaceScatter sc;
         sc.reflect = rtt::model::LambertScatter{0.1};
         sc.target = rtt::model::ScatterTargetElement{"nobody"};
         element(s, 1).surfaces[0].scatter = sc;
       }},
      {"nonsequential.rays_invalid", "/nonsequential/sources/0/rays",
       [](System& s) { nonseq(s).sources[0].rays = (std::uint64_t{1} << 40U) + 1U; }},
      {"nonsequential.wavelength_invalid", "/nonsequential/sources/0/wavelengths/1",
       [](System& s) { nonseq(s).sources[0].wavelengths = {0, 0}; }},
      {"nonsequential.pose_param", "/nonsequential/sources/0/pose/position/2",
       [](System& s) { nonseq(s).sources[0].pose.position[2].variable = true; }},
      {"nonsequential.relative_to_unknown", "/nonsequential/sources/0/relative_to",
       [](System& s) { nonseq(s).sources[0].relative_to = "/root/children/7"; }},
      // validate: triangle meshes (ADR 0061, point 3)
      {"nonsequential.mesh_list", "/nonsequential/meshes/0/nodes",
       [](System& s) { mesh(s).nodes.pop_back(); }},
      {"nonsequential.mesh_size", "/nonsequential/meshes/0/triangles",
       [](System& s) {
         mesh(s).triangles.assign(3 * (rtt::model::kMaxNonseqMeshTriangles + 1), 0);
       }},
      {"nonsequential.mesh_node", "/nonsequential/meshes/0/nodes/4",
       [](System& s) { mesh(s).nodes[4] = kNaN; }},
      {"nonsequential.mesh_index", "/nonsequential/meshes/0/triangles/5",
       [](System& s) { mesh(s).triangles[5] = 8; }},
      {"nonsequential.mesh_degenerate", "/nonsequential/meshes/0/triangles/0",
       [](System& s) { mesh(s).triangles[1] = 0; }},
      {"nonsequential.mesh_open", "/nonsequential/meshes/0/triangles/12",
       [](System& s) { mesh(s).triangles.resize(33); }},
      {"nonsequential.mesh_orientation", "/nonsequential/meshes/0/triangles",
       [](System& s) {
         auto& t = mesh(s).triangles;  // one call: mesh() resets the list
         std::swap(t[1], t[2]);
       }},
      {"nonsequential.mesh_nesting", "/nonsequential/meshes/0/triangles/0",
       [](System& s) {
         auto& t = mesh(s).triangles;
         for (std::size_t k = 0; k < t.size(); k += 3) std::swap(t[k + 1], t[k + 2]);
       }},
      {"nonsequential.mesh_crystal", "/nonsequential/meshes/0/material",
       [](System& s) {
         rtt::model::NonseqMesh& m = mesh(s);
         m.material.reset();
         m.crystal = rtt::model::CrystalMaterial{"BIREFRINGENT:CALCITE", "BIREFRINGENT:CALCITE-E"};
       }},
      {"nonsequential.mesh_material", "/nonsequential/meshes/0/material",
       [](System& s) { mesh(s).material.reset(); }},
      {"nonsequential.mesh_interaction", "/nonsequential/meshes/0/interaction",
       [](System& s) { mesh(s).interaction = rtt::model::IdealAntiReflection{}; }},
      // validate: volume scattering (schema 0.18, ADR 0062, point 1)
      {"nonsequential.volume_scatter_invalid", "/nonsequential/bodies/0/volume_scatter/mu_s",
       [](System& s) {
         nonseq(s).bodies = {{"L1", rtt::model::RimInteraction::Fresnel, {{0.0, {}}}}};
       }},
      {"nonsequential.volume_scatter_invalid", "/nonsequential/meshes/0/volume_scatter/phase/g",
       [](System& s) {
         mesh(s).volume_scatter = rtt::model::VolumeScatter{0.5, rtt::model::HenyeyGreenstein{1.0}};
       }},
      {"nonsequential.volume_scatter_crystal", "/nonsequential/bodies/0/volume_scatter",
       [](System& s) {
         Element& lens = element(s, 1);
         lens.material.reset();
         lens.crystal =
             rtt::model::CrystalMaterial{"BIREFRINGENT:CALCITE", "BIREFRINGENT:CALCITE-E"};
         lens.optic_axis = std::array<double, 3>{0.0, 0.0, 1.0};
         nonseq(s).bodies = {{"L1", rtt::model::RimInteraction::Fresnel, {{0.5, {}}}}};
       }},
      {"nonsequential.volume_scatter_unreachable", "/nonsequential/bodies/0/volume_scatter",
       [](System& s) {
         for (auto& f : element(s, 1).surfaces) f.interaction = rtt::model::Absorber{};
         nonseq(s).bodies = {{"L1", rtt::model::RimInteraction::Fresnel, {{0.5, {}}}}};
       }},
      {"nonsequential.volume_scatter_unreachable", "/nonsequential/meshes/0/volume_scatter",
       [](System& s) {
         rtt::model::NonseqMesh& m = mesh(s);
         m.interaction = rtt::model::Absorber{};
         m.volume_scatter = rtt::model::VolumeScatter{0.5, {}};
       }},
      {"nonsequential.bins_invalid", "/nonsequential/detectors/0/pixels/1",
       [](System& s) {
         std::get<rtt::model::IrradianceDetectorSpec>(nonseq(s).detectors[0]).pixels = {4, 0};
       }},
      {"nonsequential.bins_invalid", "/nonsequential/detectors/0/pixels",
       [](System& s) {
         // 4097 x 4096 > 2^24 cells (ADR 0057, Nachtrag PR 5, i)
         std::get<rtt::model::IrradianceDetectorSpec>(nonseq(s).detectors[0]).pixels = {4097, 4096};
       }},
      {"nonsequential.surface_unknown", "/nonsequential/detectors/0/surface",
       [](System& s) {
         std::get<rtt::model::IrradianceDetectorSpec>(nonseq(s).detectors[0]).surface =
             SurfaceId("NOPE");
       }},
      {"nonsequential.detector_kind", "/nonsequential/detectors/0/surface",
       [](System& s) {
         std::get<rtt::model::IrradianceDetectorSpec>(nonseq(s).detectors[0]).surface =
             SurfaceId("L1.S2");
       }},
      {"nonsequential.detector_inactive", "/nonsequential/detectors/0/surface",
       [](System& s) {
         nonseq(s);
         element(s, 2).active = false;
       }},
      {"nonsequential.transparent_conflict", "/nonsequential/detectors/1/surface",
       [](System& s) {
         auto& n = nonseq(s);
         rtt::model::IrradianceDetectorSpec d2;
         d2.name = "D2";
         d2.surface = SurfaceId("IMG");
         d2.transparent = true;
         n.detectors.emplace_back(d2);
       }},
      {"nonsequential.element_unknown", "/nonsequential/bodies/0/element",
       [](System& s) { nonseq(s).bodies = {{"L9", rtt::model::RimInteraction::Absorber}}; }},
      {"nonsequential.element_kind", "/nonsequential/stops/0/element",
       [](System& s) { nonseq(s).stops = {{"L1", 2.0}}; }},
      {"nonsequential.element_duplicate", "/nonsequential/bodies/1/element",
       [](System& s) {
         nonseq(s).bodies = {{"L1", rtt::model::RimInteraction::Absorber},
                             {"L1", rtt::model::RimInteraction::Fresnel}};
       }},
      {"nonsequential.screen_scale_invalid", "/nonsequential/stops/0/screen_scale",
       [](System& s) { nonseq(s).stops = {{"stop", 1.0}}; }},
      // compile: a configuration index beyond the configurations (#165)
      {"config.unknown", "/configurations", [](System& s) { s.configurations = {{"a"}}; }, 1},
      // compile: material changes of the overlay (ADR 0036, point 1c; #254). L1 is CONST:1.5168;
      // TEST:WIDE starts at 0.5 um; the line F lies below it.
      {"tolerances.abbe_on_const", "/root/children/1/material", [](System&) {}, 0,
       material_change(1e-3, 1.0)},
      {"tolerances.limit_invalid", "/root/children/1/material", [](System&) {}, 0,
       material_change(-0.6, 0.0)},
      {"tolerances.material_unsupported", "/root/children/1/material",
       [](System& s) { element(s, 1).material = "TEST:WIDE"; }, 0, material_change(1e-3, 0.0)},
  };
}

}  // namespace

TEST_CASE("the unchanged singlet has no diagnostics", "[diagnostics]") {
  REQUIRE(diagnose(singlet()).empty());
}

TEST_CASE("every registered code has a case that produces it at its location", "[diagnostics]") {
  std::set<std::string> covered;
  for (const Case& c : cases()) {
    INFO(c.code);
    const rtt::diagnostics::CodeInfo* info = rtt::diagnostics::find_code(c.code);
    REQUIRE(info != nullptr);
    System s = singlet();
    c.mutate(s);
    const std::vector<Diagnostic> d = diagnose(s, c.configuration, c.perturbation);
    bool found = false;
    for (const Diagnostic& x : d) {
      INFO(rtt::model::to_string(x));
      // Every diagnostic has a registered code and the severity of its registry entry.
      const rtt::diagnostics::CodeInfo* registered = rtt::diagnostics::find_code(x.code);
      REQUIRE(registered != nullptr);
      REQUIRE(x.severity == registered->severity);
      found = found || (x.code == c.code && x.location == c.location);
    }
    REQUIRE(found);
    covered.insert(c.code);
  }
  for (const rtt::diagnostics::CodeInfo& info : rtt::diagnostics::kCodes) {
    if (info.producer != "validate" && info.producer != "compile") continue;  // see rtt-analysis
    if (rtt::diagnostics::is_retired(info.code)) continue;  // no longer produced (ADR 0022)
    INFO("no case for " << info.code);
    REQUIRE(covered.contains(std::string(info.code)));
  }
}

TEST_CASE("to_string puts the code in brackets", "[diagnostics]") {
  const Diagnostic error{Severity::Error, "/root/children/1/material", "material 'X' not found",
                         "material.unknown"};
  REQUIRE(rtt::model::to_string(error) ==
          "error [material.unknown] /root/children/1/material: material 'X' not found");
  const Diagnostic warning{Severity::Warning, "/aperture/value",
                           "object-space NA >= 1 in air is not physical",
                           "aperture.na_not_physical"};
  REQUIRE(rtt::model::to_string(warning) ==
          "warning [aperture.na_not_physical] /aperture/value: object-space NA >= 1 in air is "
          "not physical");
}

TEST_CASE("a Diagnostic without code prints as before", "[diagnostics]") {
  const Diagnostic d{Severity::Error, "/paths", "at least one path is required", ""};
  REQUIRE(d.code.empty());
  REQUIRE(rtt::model::to_string(d) == "error /paths: at least one path is required");
}

TEST_CASE("CompileError lists the codes in its message", "[diagnostics]") {
  System s = singlet();
  element(s, 1).material = "NOPE:X";
  try {
    (void)rtt::compile::compile(s, materials(), coatings());
    FAIL("no CompileError");
  } catch (const CompileError& e) {
    REQUIRE(e.diagnostics().size() == 1);
    REQUIRE(e.diagnostics()[0].code == "material.unknown");
    REQUIRE(std::string(e.what()).find("error [material.unknown] /root/children/1/material: ") !=
            std::string::npos);
  }
}
