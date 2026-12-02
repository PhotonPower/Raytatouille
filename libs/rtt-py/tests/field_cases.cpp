// Field tracing cases of rtt_py_reference (#469): the same calls as CASES in
// test_bitwise_field.py, every result written as named .npy arrays (the Python side flattens with
// the same names).

#include "field_cases.hpp"

#include <oneapi/tbb/task_arena.h>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "npy_writer.hpp"
#include "rtt/compile/compiled_system.hpp"
#include "rtt/field/chain.hpp"
#include "rtt/field/rays.hpp"
#include "rtt/field/selection.hpp"
#include "rtt/field/system.hpp"
#include "rtt/field/types.hpp"
#include "rtt/io/json_io.hpp"
#include "rtt/material/material.hpp"
#include "rtt/math/types.hpp"
#include "rtt/trace/sources.hpp"

namespace rtt::py::reference {
namespace {

namespace fs = std::filesystem;
using compile::CompiledSystem;
using compile::PathId;
using Cx = std::complex<double>;

/// Writes the arrays of one case as <out>/<case>.<name>.npy.
class Writer {
 public:
  Writer(fs::path out, std::string name) : out_(std::move(out)), name_(std::move(name)) {}
  void f8(const std::string& array, const std::vector<double>& v) const {
    write_column<double>(file(array), "<f8", std::span<const double>(v));
  }
  void u8(const std::string& array, const std::vector<std::uint64_t>& v) const {
    write_column<std::uint64_t>(file(array), "<u8", std::span<const std::uint64_t>(v));
  }
  void c16(const std::string& array, const std::vector<Cx>& v) const {
    write_column<Cx>(file(array), "<c16", std::span<const Cx>(v));
  }

 private:
  [[nodiscard]] fs::path file(const std::string& array) const {
    return out_ / (name_ + "." + array + ".npy");
  }
  fs::path out_;
  std::string name_;
};

CompiledSystem load(const fs::path& reference_dir, const std::string& name) {
  const rtt::material::MaterialLibrary lib;
  return compile::compile(io::load_system(reference_dir / name), lib);
}

std::vector<Cx> flat(const std::vector<field::CVec3>& v) {
  std::vector<Cx> out;
  out.reserve(3 * v.size());
  for (const field::CVec3& e : v) out.insert(out.end(), {e(0), e(1), e(2)});
  return out;
}

// Flattening; names as flatten_*() in test_bitwise_field.py.

void write_gridless(const Writer& w, const field::GridlessField& f) {
  std::vector<double> points;
  std::vector<double> gradient;
  std::vector<double> hessian;
  std::vector<std::uint64_t> status;
  for (std::size_t i = 0; i < f.size(); ++i) {
    points.insert(points.end(), {f.points[i].x(), f.points[i].y()});
    gradient.insert(gradient.end(), {f.gradient[i].x(), f.gradient[i].y()});
    const field::Mat2& h = f.hessian[i];
    hessian.insert(hessian.end(), {h(0, 0), h(0, 1), h(1, 0), h(1, 1)});
    status.push_back(static_cast<std::uint64_t>(f.status[i]));
  }
  w.f8("points", points);
  w.f8("phase", f.phase);
  w.f8("gradient", gradient);
  w.f8("hessian", hessian);
  w.c16("amplitude", flat(f.amplitude));
  w.u8("status", status);
  w.f8("scalars", {f.wavelength_um, f.refractive_index});
}

void write_ray_field(const Writer& w, const field::RayField& r) {
  write_gridless(w, r.field);
  w.u8("meshed", {r.meshed.begin(), r.meshed.end()});
  w.f8("determinant", r.jacobian.determinant);
  w.f8("area_ratio", r.jacobian.area_ratio);
  std::vector<double> matrix;
  matrix.reserve(4 * r.jacobian.matrix.size());
  for (const field::Mat2& m : r.jacobian.matrix) {
    matrix.insert(matrix.end(), {m(0, 0), m(0, 1), m(1, 0), m(1, 1)});
  }
  w.f8("matrix", matrix);
  std::vector<std::uint64_t> triangles;
  triangles.reserve(3 * r.jacobian.triangles.size());
  for (const auto& t : r.jacobian.triangles) triangles.insert(triangles.end(), t.begin(), t.end());
  w.u8("triangles", triangles);
  std::vector<std::uint64_t> maslov;
  maslov.reserve(r.jacobian.maslov.size());
  for (const int m : r.jacobian.maslov) maslov.push_back(static_cast<std::uint64_t>(m));
  w.u8("maslov", maslov);
  w.u8("warnings", {r.warnings.size()});
}

void write_psf(const Writer& w, const field::DebyePsf& p) {
  w.c16("values", flat(p.field.values));
  w.f8("scalars", {p.strehl, p.z_image, p.exit_z, p.sin_max, p.fresnel_number, p.field.step});
  w.u8("ints", {p.field.n, p.warnings.size()});
}

void write_plan(const Writer& w, const field::Plan& p) {
  const field::Situation& s = p.situation;
  w.f8("situation", {s.fresnel_min, s.fresnel_max, s.edge_ratio, s.target_fresnel, s.fresnel_number,
                     s.fft_samples, s.sft_samples, s.interface ? 1.0 : 0.0, s.curvature_radius_mm,
                     s.wavelength_mm});
  std::vector<double> budget;
  budget.reserve(p.budget.size() + 1);
  for (const auto& [name, value] : p.budget) budget.push_back(value);
  budget.push_back(p.predicted_error());
  w.f8("budget", budget);
  std::vector<double> parameters;
  parameters.reserve(p.parameters.size());
  for (const auto& [name, value] : p.parameters) parameters.push_back(value);
  w.f8("parameters", parameters);
  w.u8("ints", {static_cast<std::uint64_t>(p.method), p.warnings.size()});
}

void write_gridded(const Writer& w, const field::GriddedField& g) {
  w.c16("values", flat(g.values));
  const field::Mat2& c = g.curvature;
  const field::Mat2& l = g.lattice;
  w.f8("grid", {g.step, c(0, 0), c(0, 1), c(1, 0), c(1, 1), l(0, 0), l(0, 1), l(1, 0), l(1, 1),
                g.wavelength_um, g.refractive_index});
  w.u8("ints", {g.n, static_cast<std::uint64_t>(g.domain)});
}

// trace_system_field (#473): the field on the target plane and the decision
void write_system(const Writer& w, const field::SystemField& r) {
  if (const auto* g = std::get_if<field::GridlessField>(&r.field)) {
    write_gridless(w, *g);
  } else {
    write_gridded(w, std::get<field::GriddedField>(r.field));
  }
  w.f8("decision", {r.edge_ratio, r.plan ? r.plan->predicted_error() : 0.0});
  w.u8("counts", {r.rays ? 1U : 0U, r.log.size(), r.warnings.size()});
}

}  // namespace

void run_field_cases(const fs::path& reference_dir, const fs::path& out, int threads) {
  const auto w = [&](const std::string& name) { return Writer(out, name); };
  const CompiledSystem lens = load(reference_dir, "m6/planoconvex_f10.rtt.json");
  const CompiledSystem mirror = load(reference_dir, "m6/paraboloid_f10.rtt.json");
  oneapi::tbb::task_arena arena(threads);
  arena.execute([&] {
    field::DebyePsfOptions po;
    po.rings = 12;
    po.n = 32;
    po.pad = 2;
    write_psf(w("planoconvex_psf"), field::debye_psf(lens, PathId{0}, 10.0, po));
    field::TraceFieldOptions to;
    to.jones = field::CVec3(Cx(0.0, 0.0), Cx(1.0, 0.0), Cx(0.0, 0.0));
    write_ray_field(w("planoconvex_trace_field"),
                    field::trace_field(lens, PathId{0}, trace::HexapolarPupil{8}, 50.0, to));
    write_ray_field(w("paraboloid_trace_field"),
                    field::trace_field(mirror, PathId{0}, trace::HexapolarPupil{4}, -80.0));
    // one tilted ray through a weakly absorbing, rotating element (as test_rays.cpp)
    field::FieldOperatorInput in;
    in.prt << Cx(0.9, 0.1), Cx(0.05, 0.0), Cx(0.0, 0.02), Cx(-0.04, 0.0), Cx(0.95, -0.03),
        Cx(0.01, 0.0), Cx(0.0, 0.0), Cx(0.02, 0.01), Cx(1.0, 0.0);
    in.weight = 0.8;
    in.direction_in = math::Vec3(0.0, 0.0, 1.0);
    in.direction_out = math::Vec3(0.1, -0.2, 1.0).normalized();
    in.n_in = 1.0;
    in.n_out = 1.5;
    in.area_ratio = 0.25;
    in.maslov = 2;
    const math::CMat3 op = field::field_operator(in);
    std::vector<Cx> v;
    for (Eigen::Index r = 0; r < 3; ++r) {
      for (Eigen::Index c = 0; c < 3; ++c) v.push_back(op(r, c));
    }
    w("field_operator").c16("values", v);
    // the plan of a stop and a propagation (#471)
    const field::RayField ray_field =
        field::trace_field(lens, PathId{0}, trace::HexapolarPupil{12}, 10.0);
    field::PlanOptions plan;
    plan.stop = field::chain::rectangular_aperture(3.0, 2.0);
    write_plan(w("planoconvex_plan"), field::plan_propagation(ray_field.field, 5.0, plan));
    // hybrid field tracing through two lenses with an intermediate stop (#473): rays continue
    // behind a wide stop; a stop in the beam with free space behind (the plan's operators)
    const CompiledSystem two = load(reference_dir, "m11/two_lenses_stop.rtt.json");
    const auto path = [&](const char* name) {
      const auto id = two.find_path(name);
      if (!id) throw std::runtime_error(std::string("no path ") + name);
      return *id;
    };
    write_system(
        w("two_lenses_rays"),
        field::trace_system_field(two, path("front"), trace::GridPupil{15}, 30.0,
                                  field::chain::circular_aperture(6.5), path("back"), 70.0));
    write_system(w("two_lenses_wave"),
                 field::trace_system_field(two, path("front"), trace::GridPupil{31}, 30.0,
                                           field::chain::rectangular_aperture(1.5, 1.5),
                                           path("free"), 40.0));
  });
}

}  // namespace rtt::py::reference
