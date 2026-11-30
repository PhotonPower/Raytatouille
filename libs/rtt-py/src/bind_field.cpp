// Field tracing (rtt-field, ADR 0059, point 10; #469) for Python: the field types, the field
// operator of one ray, the field from traced rays and the vector Debye PSF. Arrays are read-only
// NumPy copies (results, ADR 0002); raytatouille.field wraps the functions (system, path name,
// warnings).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "bindings.hpp"
#include "rtt/field/fourier.hpp"
#include "rtt/field/rays.hpp"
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
}

}  // namespace rtt::py
