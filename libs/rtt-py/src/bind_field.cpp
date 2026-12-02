// Field tracing (rtt-field, ADR 0059, point 10; #469) for Python: the field types, the field
// operator of one ray, the field from traced rays and the vector Debye PSF. Arrays are read-only
// NumPy copies (results, ADR 0002); raytatouille.field wraps the functions (system, path name,
// warnings).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bindings.hpp"
#include "rtt/field/chain.hpp"
#include "rtt/field/fourier.hpp"
#include "rtt/field/rays.hpp"
#include "rtt/field/selection.hpp"
#include "rtt/field/system.hpp"
#include "rtt/field/types.hpp"
#include "rtt/math/types.hpp"
#include "rtt/trace/sources.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace rtt::py {
namespace {

using field::CloudJacobian;
using field::CVec3;
using field::DebyePsf;
using field::Domain;
using field::GriddedField;
using field::GridlessField;
using field::RayField;
using field::SampleStatus;
using Cx = std::complex<double>;

template <typename T>
using Array = nb::ndarray<nb::numpy, const T, nb::c_contig>;

/// Read-only NumPy array of the given shape that owns `values` (row-major).
template <typename T>
Array<T> owned(std::vector<T> values, std::vector<std::size_t> shape) {
  auto data = std::make_unique<std::vector<T>>(std::move(values));
  const T* raw = data->data();
  const nb::capsule owner = owning_capsule(std::move(data));
  return Array<T>(raw, shape.size(), shape.data(), owner);
}

Array<double> points2(const std::vector<field::Vec2>& v) {
  std::vector<double> out;
  out.reserve(2 * v.size());
  for (const field::Vec2& p : v) out.insert(out.end(), {p.x(), p.y()});
  return owned<double>(std::move(out), {v.size(), 2});
}

Array<double> matrices2(const std::vector<field::Mat2>& v) {
  std::vector<double> out;
  out.reserve(4 * v.size());
  for (const field::Mat2& a : v) out.insert(out.end(), {a(0, 0), a(0, 1), a(1, 0), a(1, 1)});
  return owned<double>(std::move(out), {v.size(), 2, 2});
}

Array<double> matrix2(const field::Mat2& a) {
  return owned<double>({a(0, 0), a(0, 1), a(1, 0), a(1, 1)}, {2, 2});
}

Array<Cx> vectors3(const std::vector<CVec3>& v, std::vector<std::size_t> shape) {
  std::vector<Cx> out;
  out.reserve(3 * v.size());
  for (const CVec3& e : v) out.insert(out.end(), {e(0), e(1), e(2)});
  return owned<Cx>(std::move(out), std::move(shape));
}

/// A 3-vector from Python (any sequence of three numbers, complex allowed).
CVec3 cvec3(const std::array<Cx, 3>& v) {
  return {v[0], v[1], v[2]};
}

math::Vec3 vec3(const std::array<double, 3>& v) {
  return {v[0], v[1], v[2]};
}

/// A Python callable that releases its reference with the GIL held, whatever thread destroys it
/// (#473; the C++ calls run with the GIL released).
class PyCallable {
 public:
  explicit PyCallable(nb::callable f) : f_(std::move(f)) {}
  PyCallable(const PyCallable&) = delete;
  PyCallable& operator=(const PyCallable&) = delete;
  PyCallable(PyCallable&&) = delete;
  PyCallable& operator=(PyCallable&&) = delete;
  ~PyCallable() {
    const nb::gil_scoped_acquire gil;
    f_.reset();
  }
  /// f(x, y) under the GIL.
  [[nodiscard]] nb::object operator()(double x, double y) const {
    const nb::gil_scoped_acquire gil;
    return f_(x, y);
  }

 private:
  nb::object f_;
};

/// Shared by the C++ copies of the std::function that calls it.
using Callable = std::shared_ptr<const PyCallable>;

Callable keep(nb::callable f) {
  return std::make_shared<const PyCallable>(std::move(f));
}

/// Calls a Python callable with (x, y) under the GIL and converts the result like Python's
/// float() (any number, e.g. numpy.float64).
double call_float(const Callable& f, double x, double y) {
  const nb::gil_scoped_acquire gil;
  const nb::object r = (*f)(x, y);
  const double v = PyFloat_AsDouble(r.ptr());
  if (v == -1.0 && PyErr_Occurred() != nullptr) throw nb::python_error();
  return v;
}

/// Calls a Python callable with (x, y) under the GIL and takes the truth value of the result like
/// Python's bool() (e.g. numpy.bool_).
bool call_bool(const Callable& f, double x, double y) {
  const nb::gil_scoped_acquire gil;
  const nb::object r = (*f)(x, y);
  const int v = PyObject_IsTrue(r.ptr());
  if (v < 0) throw nb::python_error();
  return v != 0;
}

using DoubleArray = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using ComplexArray = nb::ndarray<const Cx, nb::c_contig, nb::device::cpu>;

/// Checks the shape of an input array.
template <typename A>
void require_shape(const A& a, std::initializer_list<std::size_t> shape, const char* name) {
  bool ok = a.ndim() == shape.size();
  std::size_t d = 0;
  for (const std::size_t n : shape) {
    if (ok && a.shape(d) != n) ok = false;
    ++d;
  }
  if (!ok) throw std::invalid_argument(std::string("gridless_field: wrong shape of ") + name);
}

/// The Method of a name of field::method_name.
field::Method method_of(const std::string& name) {
  for (const field::Method m :
       {field::Method::Lpia, field::Method::Rigorous, field::Method::Geometric, field::Method::Sft,
        field::Method::Fft, field::Method::Mixed, field::Method::Debye,
        field::Method::RayleighSommerfeld}) {
    if (field::method_name(m) == name) return m;
  }
  throw std::invalid_argument("unknown method " + name);
}

/// Mesh options from the keyword arguments of the bindings.
field::MeshOptions mesh_options(std::optional<double> max_edge_mm,
                                double min_quality,
                                double caustic_threshold) {
  field::MeshOptions o;
  o.max_edge_mm = max_edge_mm;
  o.min_quality = min_quality;
  o.caustic_threshold = caustic_threshold;
  return o;
}

}  // namespace

void bind_field(nb::module_& m) {
  nb::enum_<SampleStatus>(m, "SampleStatus", nb::is_arithmetic(),
                          "State of one sample of a field (ADR 0059, point 5); "
                          "GridlessField.status holds these values as uint8.")
      .value("OK", SampleStatus::Ok, "valid sample")
      .value("EVANESCENT", SampleStatus::Evanescent, "no propagating wave for this transverse k")
      .value("CAUSTIC", SampleStatus::Caustic,
             "|J| below the threshold or a sign change of the Jacobian")
      .value("MESH_UNDETERMINED", SampleStatus::MeshUndetermined,
             "the mesh determines no Jacobian at the sample")
      .value("TOTAL_REFLECTION", SampleStatus::TotalReflection,
             "total internal reflection at an interface")
      .value("OUTSIDE_STOP", SampleStatus::OutsideStop,
             "the ray was vignetted or the sample lies outside the stop")
      .value("RAY_LOST", SampleStatus::RayLost,
             "the ray was lost by the trace (missed a surface, no convergence, impossible event)");

  nb::enum_<Domain>(m, "Domain", "Domain of the lateral coordinates of a field.")
      .value("SPACE", Domain::Space, "points in mm, gradient in 1/mm, Hessian in 1/mm^2")
      .value("FREQUENCY", Domain::Frequency,
             "points in 1/mm (transverse k), gradient in mm, Hessian in mm^2");

  nb::class_<GridlessField>(
      m, "GridlessField",
      "Hybrid field U exp(i psi) on a point cloud (ADR 0059, point 3): one sample per point; "
      "lengths in mm, phases in rad. Arrays are read-only copies.")
      .def("__len__", [](const GridlessField& f) { return f.size(); })
      .def_prop_ro(
          "points", [](const GridlessField& f) { return points2(f.points); },
          nb::rv_policy::reference, "(N, 2) sample positions: mm (space) or 1/mm (frequency).")
      .def_prop_ro(
          "phase", [](const GridlessField& f) { return owned<double>(f.phase, {f.phase.size()}); },
          nb::rv_policy::reference, "(N,) psi in rad.")
      .def_prop_ro(
          "gradient", [](const GridlessField& f) { return points2(f.gradient); },
          nb::rv_policy::reference, "(N, 2) grad psi: 1/mm (space) or mm (frequency).")
      .def_prop_ro(
          "hessian", [](const GridlessField& f) { return matrices2(f.hessian); },
          nb::rv_policy::reference, "(N, 2, 2) Hessian of psi: 1/mm^2 (space) or mm^2.")
      .def_prop_ro(
          "amplitude",
          [](const GridlessField& f) { return vectors3(f.amplitude, {f.amplitude.size(), 3}); },
          nb::rv_policy::reference, "(N, 3) complex residual field U (E_x, E_y, E_z).")
      .def_prop_ro(
          "status",
          [](const GridlessField& f) {
            std::vector<std::uint8_t> s;
            s.reserve(f.status.size());
            for (const SampleStatus x : f.status) s.push_back(static_cast<std::uint8_t>(x));
            return owned<std::uint8_t>(std::move(s), {f.status.size()});
          },
          nb::rv_policy::reference, "(N,) SampleStatus values as uint8.")
      .def_ro("wavelength_um", &GridlessField::wavelength_um, "Vacuum wavelength in um.")
      .def_ro("refractive_index", &GridlessField::refractive_index, "Absolute index of the medium.")
      .def_ro("domain", &GridlessField::domain, "Meaning of the lateral coordinates.");

  nb::class_<GriddedField>(
      m, "GriddedField",
      "Field on an n x n lattice (ADR 0059, point 3): sample (r, c) at p = lattice @ u, u the "
      "point (c, r) of the centred grid with step `step`; the physical field is values "
      "exp(i/2 p^T curvature p). Arrays are read-only copies.")
      .def_ro("step", &GriddedField::step, "Step of the centred grid: mm (space) or 1/mm.")
      .def_ro("n", &GriddedField::n, "Samples per axis.")
      .def_prop_ro(
          "x",
          [](const GriddedField& f) {
            return owned<double>(field::centered_grid(f.n, f.step), {f.n});
          },
          nb::rv_policy::reference,
          "(n,) coordinates of the centred grid, (i - n // 2) step, for rows and columns.")
      .def_prop_ro(
          "values", [](const GriddedField& f) { return vectors3(f.values, {f.n, f.n, 3}); },
          nb::rv_policy::reference, "(n, n, 3) complex field, rows y, columns x.")
      .def_prop_ro(
          "curvature", [](const GriddedField& f) { return matrix2(f.curvature); },
          nb::rv_policy::reference, "(2, 2) carrier C: 1/mm^2 (space) or mm^2 (frequency).")
      .def_prop_ro(
          "lattice", [](const GriddedField& f) { return matrix2(f.lattice); },
          nb::rv_policy::reference, "(2, 2) lattice map L from u to p.")
      .def_ro("wavelength_um", &GriddedField::wavelength_um, "Vacuum wavelength in um.")
      .def_ro("refractive_index", &GriddedField::refractive_index, "Absolute index of the medium.")
      .def_ro("domain", &GriddedField::domain, "Meaning of the lateral coordinates.");

  nb::class_<CloudJacobian>(m, "CloudJacobian",
                            "Jacobian of a ray map on an unstructured cloud (mesh_jacobian, "
                            "#466): one entry per meshed ray. Arrays are read-only copies.")
      .def_prop_ro(
          "triangles",
          [](const CloudJacobian& j) {
            std::vector<std::uint64_t> t;
            t.reserve(3 * j.triangles.size());
            for (const auto& tri : j.triangles) t.insert(t.end(), tri.begin(), tri.end());
            return owned<std::uint64_t>(std::move(t), {j.triangles.size(), 3});
          },
          nb::rv_policy::reference, "(M, 3) counter-clockwise triangles of the start points.")
      .def_prop_ro(
          "area_ratio",
          [](const CloudJacobian& j) { return owned<double>(j.area_ratio, {j.area_ratio.size()}); },
          nb::rv_policy::reference, "Start-area-weighted mean of dA_2/dA_1 per node.")
      .def_prop_ro(
          "matrix", [](const CloudJacobian& j) { return matrices2(j.matrix); },
          nb::rv_policy::reference, "(N, 2, 2) d rho_2 / d rho_1; NaN where invalid.")
      .def_prop_ro(
          "determinant",
          [](const CloudJacobian& j) {
            return owned<double>(j.determinant, {j.determinant.size()});
          },
          nb::rv_policy::reference, "J = det d rho_2 / d rho_1, signed; NaN where invalid.")
      .def_prop_ro(
          "maslov",
          [](const CloudJacobian& j) {
            std::vector<std::int32_t> v(j.maslov.begin(), j.maslov.end());
            return owned<std::int32_t>(std::move(v), {j.maslov.size()});
          },
          nb::rv_policy::reference, "Maslov index per node (0 where invalid).")
      .def_prop_ro(
          "caustic",
          [](const CloudJacobian& j) {
            std::vector<std::uint8_t> v(j.caustic.begin(), j.caustic.end());
            return owned<std::uint8_t>(std::move(v), {j.caustic.size()});
          },
          nb::rv_policy::reference, "1 where |J| is small or J changes sign to a neighbour.")
      .def_prop_ro(
          "valid",
          [](const CloudJacobian& j) {
            std::vector<std::uint8_t> v(j.valid.begin(), j.valid.end());
            return owned<std::uint8_t>(std::move(v), {j.valid.size()});
          },
          nb::rv_policy::reference, "1 where the fit determines the derivatives.");

  nb::class_<RayField>(m, "RayField",
                       "Field from traced rays (#467): one sample per ray, the indices of the "
                       "rays that arrived and the Jacobian of their mesh.")
      .def_ro("field", &RayField::field, "Field on the output plane, one sample per ray.")
      .def_prop_ro(
          "meshed",
          [](const RayField& r) {
            std::vector<std::uint64_t> v(r.meshed.begin(), r.meshed.end());
            return owned<std::uint64_t>(std::move(v), {r.meshed.size()});
          },
          nb::rv_policy::reference, "Indices of the rays that arrived, increasing.")
      .def_ro("jacobian", &RayField::jacobian, "Jacobian over the rays that arrived.")
      .def_ro("warnings", &RayField::warnings, "field.maslov_mirrors for a path with a mirror.");

  nb::class_<DebyePsf>(m, "DebyePsf",
                       "Vector PSF of the axial field by the Debye integral (ADR 0059, point "
                       "7; #468): the field in the image plane and the Strehl ratio.")
      .def_ro("field", &DebyePsf::field,
              "Field in the image plane, centred on the axis, constant phase k f included.")
      .def_ro("strehl", &DebyePsf::strehl,
              "Strehl ratio: sum |E_c|^2 at the centre against the same cloud with the exact "
              "spherical phase.")
      .def_ro("z_image", &DebyePsf::z_image, "Global z of the image plane, mm.")
      .def_ro("exit_z", &DebyePsf::exit_z, "Global z of the exit plane, mm.")
      .def_ro("sin_max", &DebyePsf::sin_max, "Sine of the marginal-ray angle.")
      .def_ro("fresnel_number", &DebyePsf::fresnel_number, "N_F = a^2 / (lambda f).")
      .def_ro("warnings", &DebyePsf::warnings, "field.maslov_mirrors, field.debye_small_fresnel.");

  m.def(
      "field_operator",
      [](const nb::ndarray<const Cx, nb::shape<3, 3>, nb::c_contig, nb::device::cpu>& prt,
         double weight, const std::array<double, 3>& direction_in,
         const std::array<double, 3>& direction_out, double n_in, double n_out, double area_ratio,
         int maslov, const std::array<double, 3>& normal_in,
         const std::array<double, 3>& normal_out) {
        field::FieldOperatorInput in;
        for (std::size_t r = 0; r < 3; ++r) {
          for (std::size_t c = 0; c < 3; ++c) {
            in.prt(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = prt(r, c);
          }
        }
        in.weight = weight;
        in.direction_in = vec3(direction_in);
        in.direction_out = vec3(direction_out);
        in.n_in = n_in;
        in.n_out = n_out;
        in.area_ratio = area_ratio;
        in.maslov = maslov;
        in.normal_in = vec3(normal_in);
        in.normal_out = vec3(normal_out);
        const math::CMat3 op = field::field_operator(in);
        std::vector<Cx> v;
        v.reserve(9);
        for (Eigen::Index r = 0; r < 3; ++r) {
          for (Eigen::Index c = 0; c < 3; ++c) v.push_back(op(r, c));
        }
        return owned<Cx>(std::move(v), {3, 3});
      },
      "prt"_a, "weight"_a, "direction_in"_a, "direction_out"_a, "n_in"_a, "n_out"_a, "area_ratio"_a,
      "maslov"_a, "normal_in"_a, "normal_out"_a, nb::rv_policy::reference,
      "Field amplitude operator M of one ray (Fieldtracing ADR 0004).");

  m.def(
      "trace_field",
      [](const compile::CompiledSystem& s, const PathArg& path,
         const trace::PupilSampling& sampling, double z_plane, std::uint16_t field_index,
         const std::optional<std::array<Cx, 3>>& jones, std::optional<double> max_edge_mm,
         double min_quality, double caustic_threshold) {
        field::TraceFieldOptions o;
        o.field = field_index;
        if (jones) o.jones = cvec3(*jones);
        o.mesh.max_edge_mm = max_edge_mm;
        o.mesh.min_quality = min_quality;
        o.mesh.caustic_threshold = caustic_threshold;
        const compile::PathId id = path_id(s, path);
        return released(std::nullopt,
                        [&] { return field::trace_field(s, id, sampling, z_plane, o); });
      },
      "system"_a, "path"_a, "sampling"_a, "z_plane"_a, "field"_a, "jones"_a.none(),
      "max_edge_mm"_a.none(), "min_quality"_a, "caustic_threshold"_a,
      "Field on the plane z = z_plane from the rays of `sampling` (#467).");

  m.def(
      "debye_psf",
      [](const compile::CompiledSystem& s, const PathArg& path, double exit_z, int rings,
         std::size_t n, std::size_t pad, const std::optional<std::array<Cx, 3>>& jones,
         std::optional<double> max_edge_mm, double min_quality, double caustic_threshold) {
        field::DebyePsfOptions o;
        o.rings = rings;
        o.n = n;
        o.pad = pad;
        if (jones) o.jones = cvec3(*jones);
        o.mesh.max_edge_mm = max_edge_mm;
        o.mesh.min_quality = min_quality;
        o.mesh.caustic_threshold = caustic_threshold;
        const compile::PathId id = path_id(s, path);
        return released(std::nullopt, [&] { return field::debye_psf(s, id, exit_z, o); });
      },
      "system"_a, "path"_a, "exit_z"_a, "rings"_a, "n"_a, "pad"_a, "jones"_a.none(),
      "max_edge_mm"_a.none(), "min_quality"_a, "caustic_threshold"_a,
      "Vector PSF of field 0 by the Debye integral (#468).");

  // planner (#471 part B; decision on #471: plan_propagation with FieldPlan, C++ for the rest)
  nb::class_<field::Situation>(m, "Situation",
                               "Figures of merit of one step (paper section 7.1; #471).")
      .def_ro("fresnel_min", &field::Situation::fresnel_min,
              "Smallest local Fresnel number |h| L_U^2 over the illuminated samples.")
      .def_ro("fresnel_max", &field::Situation::fresnel_max,
              "Largest local Fresnel number |h| L_U^2 over the illuminated samples.")
      .def_ro("edge_ratio", &field::Situation::edge_ratio,
              "Largest edge-wave ratio w / (sqrt(2 pi) d_e); 0 without a stop.")
      .def_ro("target_fresnel", &field::Situation::target_fresnel,
              "Local Fresnel number in the target plane |h_2| L_U^2 |J|; small near a caustic.")
      .def_ro("fresnel_number", &field::Situation::fresnel_number,
              "Fresnel number of the aperture N_F = F_max / (2 pi).")
      .def_ro("fft_samples", &field::Situation::fft_samples,
              "Samples per direction of a direct FFT.")
      .def_ro("sft_samples", &field::Situation::sft_samples, "Samples per direction of the SFT.")
      .def_ro("interface", &field::Situation::interface, "True for a surface.")
      .def_ro("curvature_radius_mm", &field::Situation::curvature_radius_mm,
              "Smallest curvature radius of surface and wavefront, mm (interface).")
      .def_ro("wavelength_mm", &field::Situation::wavelength_mm,
              "Wavelength in the medium, mm (interface).");

  nb::class_<field::Plan>(m, "FieldPlan",
                          "Plan of one step (ADR 0059, point 8; #471): method, reason, figures, "
                          "error budget, parameters and warnings.")
      .def_prop_ro(
          "method", [](const field::Plan& p) { return std::string(field::method_name(p.method)); },
          "Chosen building block: lpia, rigorous, geometric, sft, fft, mixed, debye or "
          "rayleigh_sommerfeld.")
      .def_ro("reason", &field::Plan::reason, "The deciding figures in words.")
      .def_ro("situation", &field::Plan::situation, "The figures of merit.")
      .def_ro("budget", &field::Plan::budget,
              "Predicted relative errors per source (table tab:errors).")
      .def("predicted_error", &field::Plan::predicted_error, "Sum of the budget terms.")
      .def_ro("parameters", &field::Plan::parameters,
              "Numerical parameters; the names carry the unit.")
      .def_ro("warnings", &field::Plan::warnings, "field.axis_zone, field.no_chain.");

  nb::class_<field::chain::Aperture>(m, "Aperture", "A stop in the plane of the field (#471).")
      .def_prop_ro(
          "shape",
          [](const field::chain::Aperture& a) -> std::string {
            switch (a.shape) {
              case field::chain::Aperture::Shape::Circular:
                return "circular";
              case field::chain::Aperture::Shape::Rectangular:
                return "rectangular";
              case field::chain::Aperture::Shape::Custom:
                break;
            }
            return "custom";
          },
          "circular, rectangular or custom.")
      .def_ro("size_mm", &field::chain::Aperture::size_mm,
              "Radius of a circle or smaller half width of a rectangle, mm.")
      .def(
          "inside",
          [](const field::chain::Aperture& a, double x, double y) { return a.inside(x, y); }, "x"_a,
          "y"_a, "True if (x, y) in mm transmits.")
      .def(
          "edge_distance",
          [](const field::chain::Aperture& a, double x, double y) { return a.edge_distance(x, y); },
          "x"_a, "y"_a, "Distance of (x, y) to the edge, mm.");

  m.def("circular_aperture", &field::chain::circular_aperture, "radius"_a, "inner_radius"_a,
        "Circular stop of `radius` mm with an optional central obscuration.");
  m.def("rectangular_aperture", &field::chain::rectangular_aperture, "half_x"_a, "half_y"_a,
        "Rectangular stop |x| <= half_x, |y| <= half_y in mm.");

  m.def(
      "plan_propagation",
      [](const GridlessField& f, double distance, const std::optional<field::chain::Aperture>& stop,
         double tolerance, std::optional<double> length_u, std::optional<std::size_t> focus_samples,
         std::optional<double> focus_window, const std::optional<std::string>& method) {
        field::PlanOptions o;
        o.stop = stop;
        o.tolerance = tolerance;
        o.length_u = length_u;
        o.focus_samples = focus_samples;
        o.focus_window = focus_window;
        if (method) o.method = method_of(*method);
        field::Plan plan =
            released(std::nullopt, [&] { return field::plan_propagation(f, distance, o); });
        // Python does not run the plan: drop the operators, which hold a copy of the stop and
        // with it the Python functions of a custom stop (a reference cycle otherwise, #473)
        plan.operators.clear();
        return plan;
      },
      "field"_a, "distance"_a, "stop"_a.none(), "tolerance"_a, "length_u"_a.none(),
      "focus_samples"_a.none(), "focus_window"_a.none(), "method"_a.none(),
      "Plan stop + propagation of a space cloud to the plane at `distance` mm (#471).");

  // operators and hybrid field tracing (#473 part B; decisions on #473: all operators of
  // rtt::field::chain with Python callbacks, trace_field_from, trace_system_field)
  m.def(
      "gridless_field",
      [](const DoubleArray& points, const DoubleArray& phase, const DoubleArray& gradient,
         const DoubleArray& hessian, const ComplexArray& amplitude, double wavelength_um,
         double refractive_index, Domain domain,
         const std::optional<nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu>>&
             status) {
        const std::size_t n = points.ndim() == 2 ? points.shape(0) : 0;
        require_shape(points, {n, 2}, "points");
        require_shape(phase, {n}, "phase");
        require_shape(gradient, {n, 2}, "gradient");
        require_shape(hessian, {n, 2, 2}, "hessian");
        require_shape(amplitude, {n, 3}, "amplitude");
        GridlessField f;
        f.wavelength_um = wavelength_um;
        f.refractive_index = refractive_index;
        f.domain = domain;
        const double* p = points.data();
        const double* g = gradient.data();
        const double* h = hessian.data();
        const Cx* a = amplitude.data();
        for (std::size_t i = 0; i < n; ++i) {
          f.points.emplace_back(p[2 * i], p[2 * i + 1]);
          f.phase.push_back(phase.data()[i]);
          f.gradient.emplace_back(g[2 * i], g[2 * i + 1]);
          field::Mat2 m2;
          m2 << h[4 * i], h[4 * i + 1], h[4 * i + 2], h[4 * i + 3];
          f.hessian.push_back(m2);
          f.amplitude.emplace_back(a[3 * i], a[3 * i + 1], a[3 * i + 2]);
        }
        if (status) {
          require_shape(*status, {n}, "status");
          for (std::size_t i = 0; i < n; ++i) {
            const std::uint8_t v = status->data()[i];
            if (v > static_cast<std::uint8_t>(SampleStatus::RayLost)) {
              throw std::invalid_argument("gridless_field: unknown status value");
            }
            f.status.push_back(static_cast<SampleStatus>(v));
          }
        } else {
          f.status.assign(n, SampleStatus::Ok);
        }
        field::validate(f);
        return f;
      },
      "points"_a, "phase"_a, "gradient"_a, "hessian"_a, "amplitude"_a, "wavelength_um"_a,
      "refractive_index"_a, "domain"_a, "status"_a.none(),
      "A GridlessField from arrays (copied); validated (#473).");

  m.def(
      "custom_aperture",
      [](nb::callable inside, nb::callable edge_distance) {
        const Callable in = keep(std::move(inside));
        const Callable edge = keep(std::move(edge_distance));
        field::chain::Aperture a;
        a.inside = [in](double x, double y) { return call_bool(in, x, y); };
        a.edge_distance = [edge](double x, double y) { return call_float(edge, x, y); };
        return a;
      },
      "inside"_a, "edge_distance"_a,
      "A stop from Python functions inside(x, y) -> bool and edge_distance(x, y) -> mm (#473).");

  nb::class_<field::chain::LogEntry>(m, "LogEntry",
                                     "Protocol entry of one operator (#471): name, figures of "
                                     "merit (the names carry the unit) and warnings.")
      .def_ro("op", &field::chain::LogEntry::op, "Operator name, e.g. sft.")
      .def_ro("metrics", &field::chain::LogEntry::metrics, "Figures of merit.")
      .def_ro("warnings", &field::chain::LogEntry::warnings, "Validity warnings (producer field).");

  nb::class_<field::chain::Step>(m, "Step", "Result of one operator: the field and its entry.")
      .def_ro("field", &field::chain::Step::field, "GridlessField or GriddedField.")
      .def_ro("entry", &field::chain::Step::entry, "The protocol entry.");

  using FieldArg = field::chain::Field;
  m.def(
      "chain_geometric_propagation",
      [](const FieldArg& f, double distance_mm, const std::string& jacobian,
         std::optional<double> length_u, double min_fresnel, std::optional<double> max_edge_mm,
         double min_quality, double caustic_threshold) {
        field::chain::GeometricStepOptions o;
        if (jacobian == "mesh") {
          o.jacobian = field::chain::JacobianSource::Mesh;
        } else if (jacobian != "hessian") {
          throw std::invalid_argument("geometric_propagation: jacobian must be hessian or mesh");
        }
        o.length_u = length_u;
        o.min_fresnel = min_fresnel;
        o.mesh = mesh_options(max_edge_mm, min_quality, caustic_threshold);
        return released(std::nullopt,
                        [&] { return field::chain::geometric_propagation(f, distance_mm, o); });
      },
      "field"_a, "distance_mm"_a, "jacobian"_a, "length_u"_a.none(), "min_fresnel"_a,
      "max_edge_mm"_a.none(), "min_quality"_a, "caustic_threshold"_a,
      "Geometric propagation by a plane distance (#471).");
  m.def(
      "chain_lpia_surface",
      [](const FieldArg& f, double n2, nb::callable sag, nb::callable sag_gradient, double z_out,
         std::optional<double> max_edge_mm, double min_quality, double caustic_threshold) {
        const Callable s = keep(std::move(sag));
        const Callable sg = keep(std::move(sag_gradient));
        const field::Sag sag_fn = [s](double x, double y) { return call_float(s, x, y); };
        const field::SagGradient grad_fn = [sg](double x, double y) {
          const nb::gil_scoped_acquire gil;
          const auto g = nb::cast<std::array<double, 2>>((*sg)(x, y));
          return field::Vec2(g[0], g[1]);
        };
        const field::MeshOptions mesh = mesh_options(max_edge_mm, min_quality, caustic_threshold);
        return released(std::nullopt, [&] {
          return field::chain::lpia_surface(f, n2, sag_fn, grad_fn, z_out, mesh);
        });
      },
      "field"_a, "n2"_a, "sag"_a, "sag_gradient"_a, "z_out"_a, "max_edge_mm"_a.none(),
      "min_quality"_a, "caustic_threshold"_a, "LPIA through one surface (#471).");
  m.def(
      "chain_aperture",
      [](const FieldArg& f, const field::chain::Aperture& stop, double tolerance,
         std::size_t oversample) {
        return released(std::nullopt,
                        [&] { return field::chain::aperture(f, stop, tolerance, oversample); });
      },
      "field"_a, "stop"_a, "tolerance"_a, "oversample"_a, "Applies a stop (#471).");
  m.def(
      "chain_pft",
      [](const FieldArg& f, bool inverse, std::optional<double> length_u, double min_fresnel) {
        field::PftOptions o;
        o.length_u = length_u;
        o.min_fresnel = min_fresnel;
        return released(std::nullopt, [&] {
          return inverse ? field::chain::inverse_pft(f, o) : field::chain::pft(f, o);
        });
      },
      "field"_a, "inverse"_a, "length_u"_a.none(), "min_fresnel"_a,
      "Pointwise Fourier transform or its inverse (#471).");
  m.def(
      "chain_angular_spectrum",
      [](const FieldArg& f, double dz) {
        return released(std::nullopt, [&] { return field::chain::angular_spectrum(f, dz); });
      },
      "field"_a, "dz"_a, "Angular-spectrum propagation by dz mm (#471).");
  m.def(
      "chain_sft",
      [](const FieldArg& f, bool inverse, double q_min) {
        field::SftOptions o;
        o.q_min = q_min;
        return released(std::nullopt, [&] {
          return inverse ? field::chain::inverse_sft(f) : field::chain::sft(f, o);
        });
      },
      "field"_a, "inverse"_a, "q_min"_a,
      "Semi-analytical Fourier transform or its inverse (#471).");
  m.def(
      "chain_fft",
      [](const FieldArg& f, bool inverse) {
        return released(std::nullopt, [&] {
          return inverse ? field::chain::inverse_fft(f) : field::chain::fft(f);
        });
      },
      "field"_a, "inverse"_a, "FFT of a plain grid or its inverse (#471).");
  m.def(
      "chain_resample",
      [](const FieldArg& f, std::size_t n, double step, const std::array<double, 4>& curvature) {
        field::Mat2 c;
        c << curvature[0], curvature[1], curvature[2], curvature[3];
        return released(std::nullopt, [&] { return field::chain::resample(f, n, step, c); });
      },
      "field"_a, "n"_a, "step"_a, "curvature"_a,
      "Resamples a cloud on a grid with a carrier (#471).");
  m.def(
      "chain_debye",
      [](const FieldArg& f, double distance_mm, double sin_max, std::size_t n, std::size_t pad) {
        field::DebyeOptions o;
        o.n = n;
        o.pad = pad;
        return released(std::nullopt,
                        [&] { return field::chain::debye(f, distance_mm, sin_max, o); });
      },
      "field"_a, "distance_mm"_a, "sin_max"_a, "n"_a, "pad"_a,
      "Debye integral from an exit-plane cloud (#471).");
  m.def(
      "chain_rayleigh_sommerfeld",
      [](const FieldArg& f, double distance_mm, std::size_t n_out, double step_out) {
        return released(std::nullopt, [&] {
          return field::chain::rayleigh_sommerfeld(f, distance_mm, n_out, step_out);
        });
      },
      "field"_a, "distance_mm"_a, "n_out"_a, "step_out"_a,
      "Rayleigh-Sommerfeld integral of a plain grid (#471).");

  m.def(
      "trace_field_from",
      [](const GridlessField& f, double z_in, const compile::CompiledSystem& s, const PathArg& path,
         double z_out, std::optional<double> max_edge_mm, double min_quality,
         double caustic_threshold) {
        field::PathFieldOptions o;
        o.mesh = mesh_options(max_edge_mm, min_quality, caustic_threshold);
        const compile::PathId id = path_id(s, path);
        return released(std::nullopt,
                        [&] { return field::trace_field_from(f, z_in, s, id, z_out, o); });
      },
      "field"_a, "z_in"_a, "system"_a, "path"_a, "z_out"_a, "max_edge_mm"_a.none(), "min_quality"_a,
      "caustic_threshold"_a,
      "Field on z_out from a field on z_in traced as rays along a path (#473).");

  nb::class_<field::SystemField>(m, "SystemField",
                                 "Field behind an intermediate stop (#473): the field on the "
                                 "target plane, how it got there and the warnings.")
      .def_ro("front", &field::SystemField::front, "Field on the stop plane (stop not applied).")
      .def_ro("plan", &field::SystemField::plan,
              "FieldPlan of stop + propagation if no surface follows the stop, else None.")
      .def_ro("edge_ratio", &field::SystemField::edge_ratio,
              "Largest edge-wave ratio of the switch back to rays (surfaces behind the stop).")
      .def_ro("rays", &field::SystemField::rays,
              "True if the rays continue behind the stop through the back path.")
      .def_ro("back", &field::SystemField::back, "RayField behind the stop (if rays), else None.")
      .def_ro("field", &field::SystemField::field,
              "Field on the target plane: GridlessField (rays) or the plan's output.")
      .def_ro("log", &field::SystemField::log, "Protocol entries (stop, operators).")
      .def_ro("warnings", &field::SystemField::warnings,
              "field.maslov_mirrors, the plan's and the log's warnings.");

  m.def(
      "trace_system_field",
      [](const compile::CompiledSystem& s, const PathArg& front,
         const trace::PupilSampling& sampling, double z_stop, const field::chain::Aperture& stop,
         const PathArg& back, double z_target, std::uint16_t field_index,
         const std::optional<std::array<Cx, 3>>& jones, double tolerance,
         std::optional<double> length_u, std::optional<std::size_t> focus_samples,
         std::optional<double> focus_window, const std::optional<std::string>& method,
         std::optional<double> max_edge_mm, double min_quality, double caustic_threshold) {
        field::SystemFieldOptions o;
        if (method) o.plan.method = method_of(*method);
        o.trace.field = field_index;
        if (jones) o.trace.jones = cvec3(*jones);
        o.trace.mesh = mesh_options(max_edge_mm, min_quality, caustic_threshold);
        o.back.mesh = o.trace.mesh;
        o.plan.tolerance = tolerance;
        o.plan.length_u = length_u;
        o.plan.focus_samples = focus_samples;
        o.plan.focus_window = focus_window;
        const compile::PathId front_id = path_id(s, front);
        const compile::PathId back_id = path_id(s, back);
        field::SystemField r = released(std::nullopt, [&] {
          return field::trace_system_field(s, front_id, sampling, z_stop, stop, back_id, z_target,
                                           o);
        });
        if (r.plan) r.plan->operators.clear();  // as plan_propagation: no stop copy stays (#473)
        return r;
      },
      "system"_a, "front"_a, "sampling"_a, "z_stop"_a, "stop"_a, "back"_a, "z_target"_a, "field"_a,
      "jones"_a.none(), "tolerance"_a, "length_u"_a.none(), "focus_samples"_a.none(),
      "focus_window"_a.none(), "method"_a.none(), "max_edge_mm"_a.none(), "min_quality"_a,
      "caustic_threshold"_a,
      "Field behind an intermediate stop: rays or the plan's operators (#473).");
}

}  // namespace rtt::py
