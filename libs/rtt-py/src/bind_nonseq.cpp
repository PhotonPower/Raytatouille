// Non-sequential trace (ADR 0057, point 10; Nachtrag PR 6): the result NonseqResult with its
// detector fields, power balance, face table and ray path report, and the run from the section
// "nonsequential" (rtt/nonseq/setup.hpp). The fields are read-only NumPy copies.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "bindings.hpp"
#include "rtt/compile/compiled_system.hpp"
#include "rtt/io/result_names.hpp"
#include "rtt/model/nonsequential.hpp"
#include "rtt/model/path.hpp"
#include "rtt/nonseq/scene.hpp"
#include "rtt/nonseq/setup.hpp"
#include "rtt/nonseq/trace.hpp"
#include "rtt/trace/run_control.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace rtt::py {
namespace {

using nonseq::Balance;
using nonseq::DetectorField;
using nonseq::FaceInfo;
using nonseq::FaceKind;
using nonseq::NonseqResult;
using nonseq::PathEnd;
using nonseq::PathEndpoint;
using nonseq::PathReport;
using nonseq::RayPath;

/// The kind of a path step that is not an EventKind: scattering in the volume of a body
/// (ADR 0062, point 3). Python: raytatouille.nonseq.VolumeStepKind.
enum class VolumeStepKind : std::uint8_t { VolumeScatter };

template <typename T, std::size_t D>
using Array = nb::ndarray<nb::numpy, const T, nb::ndim<D>, nb::c_contig>;

/// Read-only NumPy array of the given shape that owns `values` (row-major).
template <typename T, std::size_t D>
Array<T, D> owned(std::vector<T> values, const std::array<std::size_t, D>& shape) {
  auto data = std::make_unique<std::vector<T>>(std::move(values));
  const T* const first = data->data();
  // The capsule owns the vector from here on and frees it with the array.
  const nb::capsule owner = owning_capsule(std::move(data));
  return {first, D, shape.data(), owner};
}

/// The face table as columns (Python NonseqFaces).
struct Faces {
  std::vector<FaceInfo> points;
};

/// The balance as arrays over sources x wavelengths (x faces) (Python NonseqBalance).
struct BalanceTable {
  std::vector<Balance> balance;  ///< source-major, as NonseqResult::balance
  std::size_t sources = 0;
  std::size_t wavelengths = 0;
  std::size_t faces = 0;
  std::size_t volume_bodies = 0;  ///< NonseqResult::volume_bodies.size()

  /// (sources, wavelengths) of get(balance).
  template <typename Get>
  [[nodiscard]] Array<double, 2> scalar(Get get) const {
    std::vector<double> v;
    v.reserve(balance.size());
    for (const Balance& b : balance) v.push_back(get(b));
    return owned<double, 2>(std::move(v), {sources, wavelengths});
  }
  /// (sources, wavelengths, bodies) of the per-body vector get(balance), bodies >= 0 (ADR 0062).
  template <typename Get>
  [[nodiscard]] Array<double, 3> per_body(Get get) const {
    std::vector<double> v;
    v.reserve(balance.size() * volume_bodies);
    for (const Balance& b : balance) {
      const std::vector<double>& x = get(b);
      v.insert(v.end(), x.begin(), x.end());
    }
    return owned<double, 3>(std::move(v), {sources, wavelengths, volume_bodies});
  }
  /// (sources, wavelengths, faces) of the per-face vector get(balance).
  template <typename Get>
  [[nodiscard]] Array<double, 3> per_face(Get get) const {
    std::vector<double> v;
    v.reserve(balance.size() * faces);
    for (const Balance& b : balance) {
      const std::vector<double>& x = get(b);
      v.insert(v.end(), x.begin(), x.end());
    }
    return owned<double, 3>(std::move(v), {sources, wavelengths, faces});
  }
};

BalanceTable balance_table(const NonseqResult& r) {
  const std::size_t wls = r.wavelengths_um.size();
  return {r.balance, wls == 0 ? 0 : r.balance.size() / wls, wls, r.faces.size(),
          r.volume_bodies.size()};
}

/// Cells per wavelength of a field: (wavelengths, rows, cols).
std::array<std::size_t, 3> field_shape(const DetectorField& f) {
  const std::size_t cells = std::size_t{f.rows} * f.cols;
  return {cells == 0 ? 0 : f.value.size() / cells, f.rows, f.cols};
}

}  // namespace

void bind_nonseq(nb::module_& m) {
  // Names from rtt/io/result_names.hpp, shared with the C++ result writer (ADR 0052).
  nb::enum_<FaceKind>(m, "FaceKind",
                      "Kind of a face of the non-sequential scene (ADR 0057, point 2).")
      .value(io::result_name(FaceKind::Body).data(), FaceKind::Body,
             "Surface of a lens or plate (a body).")
      .value(io::result_name(FaceKind::Mantle).data(), FaceKind::Mantle,
             "Generated mantle of a segment over the aperture rim.")
      .value(io::result_name(FaceKind::Shoulder).data(), FaceKind::Shoulder,
             "Generated flat ring between unequal circular rims of a segment.")
      .value(io::result_name(FaceKind::Thin).data(), FaceKind::Thin, "Surface of a thin element.")
      .value(io::result_name(FaceKind::Mirror).data(), FaceKind::Mirror,
             "Surface of a mirror; the back absorbs.")
      .value(io::result_name(FaceKind::Stop).data(), FaceKind::Stop,
             "Surface of a stop with its absorbing screen.")
      .value(io::result_name(FaceKind::Detector).data(), FaceKind::Detector,
             "Surface of a detector element.")
      .value(io::result_name(FaceKind::Mesh).data(), FaceKind::Mesh,
             "A triangle mesh body (ADR 0061): one face for all its triangles.");
  nb::enum_<VolumeStepKind>(m, "VolumeStepKind",
                            "Kind of a path step that is not an EventKind (ADR 0062, point 3).")
      .value(io::kVolumeScatterStep.data(), VolumeStepKind::VolumeScatter,
             "Scattering in the volume of a body (volume_scatter), between two faces; all such "
             "events between two faces are one step.");
  nb::enum_<PathEnd>(m, "PathEnd", "How a non-sequential ray path ends (ADR 0057, point 8).")
      .value(io::result_name(PathEnd::Detected).data(), PathEnd::Detected,
             "Absorbed by a detector face.")
      .value(io::result_name(PathEnd::Absorbed).data(), PathEnd::Absorbed, "Absorbed at a face.")
      .value(io::result_name(PathEnd::Escaped).data(), PathEnd::Escaped, "Hit no face any more.")
      .value(io::result_name(PathEnd::Cut).data(), PathEnd::Cut,
             "Ended by max_depth or min_relative_power.")
      .value(io::result_name(PathEnd::NotModelled).data(), PathEnd::NotModelled,
             "TIR inside a crystal, no convergence or no possible event.")
      .value(io::result_name(PathEnd::Roulette).data(), PathEnd::Roulette,
             "Killed by the Russian roulette (ADR 0060, point 5).");

  auto faces = columns<Faces>(
      m, "NonseqFaces",
      "The faces of the non-sequential scene (ADR 0057, Nachtrag PR 6): the face index of the "
      "balance and of the ray path report is the index into these columns.");
  faces
      .def_prop_ro(
          "kind",
          [](const Faces& t) {
            std::vector<FaceKind> v;
            v.reserve(t.points.size());
            for (const FaceInfo& f : t.points) v.push_back(f.kind);
            return v;
          },
          "FaceKind per face.")
      .def_prop_ro(
          "surface_id",
          [](const Faces& t) {
            std::vector<std::optional<std::string>> v;
            v.reserve(t.points.size());
            for (const FaceInfo& f : t.points) {
              v.push_back(f.kind == FaceKind::Mesh ? std::nullopt
                                                   : std::optional<std::string>(f.surface_id));
            }
            return v;
          },
          "Id of the surface (for a mantle or ring shoulder: the first surface of its segment); "
          "None for a mesh.")
      .def_prop_ro(
          "element",
          [](const Faces& t) {
            std::vector<std::optional<std::string>> v;
            v.reserve(t.points.size());
            for (const FaceInfo& f : t.points) {
              v.push_back(f.kind == FaceKind::Mesh ? std::nullopt
                                                   : std::optional<std::string>(f.element));
            }
            return v;
          },
          "Name of the owning element; None for a mesh.")
      .def_prop_ro(
          "mesh",
          [](const Faces& t) {
            std::vector<std::optional<std::string>> v;
            v.reserve(t.points.size());
            for (const FaceInfo& f : t.points) {
              v.push_back(f.kind == FaceKind::Mesh ? std::optional<std::string>(f.mesh_name)
                                                   : std::nullopt);
            }
            return v;
          },
          "Name of the mesh (nonsequential.meshes, ADR 0061) for a mesh face; None otherwise.");
  column<std::uint32_t>(
      faces, "surface", [](const FaceInfo& f) { return f.surface; },
      "Index of that surface in the compiled system; 4294967295 (2^32 - 1) for a mesh (copy).");
  column<std::uint32_t>(
      faces, "segment", [](const FaceInfo& f) { return f.segment; },
      "Segment j of a mantle or ring shoulder; 0 otherwise (copy).");

  nb::class_<DetectorField>(
      m, "NonseqDetectorField",
      "Field of one detector of a non-sequential trace (ADR 0057, point 7). The arrays have the "
      "shape (wavelengths, rows, cols), the wavelength axis as NonseqResult.wavelengths_um. "
      "Irradiance: rows along local y, columns along local x of the detector surface; intensity: "
      "rows in theta, columns in phi.")
      .def_ro("name", &DetectorField::name, "Name of the detector in the section.")
      .def_ro("kind", &DetectorField::kind, "DetectorKind.")
      .def_prop_ro(
          "value", [](const DetectorField& f) { return owned<double, 3>(f.value, field_shape(f)); },
          nb::rv_policy::reference,
          "Irradiance in W/mm^2 or intensity in W/sr per cell, summed over the sources "
          "(read-only NumPy copy).")
      .def_prop_ro(
          "hits",
          [](const DetectorField& f) { return owned<std::uint64_t, 3>(f.hits, field_shape(f)); },
          nb::rv_policy::reference, "Number of rays (branches) counted per cell (copy).")
      .def_prop_ro(
          "weights",
          [](const DetectorField& f) { return owned<double, 3>(f.weights, field_shape(f)); },
          nb::rv_policy::reference, "Sum of the weights (ADR 0021) per cell (copy).")
      .def_prop_ro(
          "cell_size",
          [](const DetectorField& f) {
            return owned<double, 1>(f.cell_size, {f.cell_size.size()});
          },
          nb::rv_policy::reference,
          "Irradiance: one entry, the pixel area in mm^2; intensity: the solid angle of a cell "
          "in sr per row (copy).")
      .def_prop_ro(
          "row_edges",
          [](const DetectorField& f) {
            return owned<double, 1>(f.row_edges, {f.row_edges.size()});
          },
          nb::rv_policy::reference,
          "rows + 1 boundaries: local y in mm (irradiance) or theta in rad (intensity) (copy).")
      .def_prop_ro(
          "col_edges",
          [](const DetectorField& f) {
            return owned<double, 1>(f.col_edges, {f.col_edges.size()});
          },
          nb::rv_policy::reference,
          "cols + 1 boundaries: local x in mm (irradiance) or phi in rad (intensity) (copy).");

  nb::class_<BalanceTable>(
      m, "NonseqBalance",
      "Power balance of a non-sequential trace in W (ADR 0057, point 8), arrays (sources, "
      "wavelengths) or (sources, wavelengths, faces), faces as NonseqResult.faces: source = "
      "detected + absorbed (summed over the faces) + volume + escaped + cut + not_modelled + "
      "roulette + target up to rounding; passed and scattered are flows per face, not part of the "
      "sum.")
      .def_prop_ro(
          "source",
          [](const BalanceTable& t) { return t.scalar([](const Balance& b) { return b.source; }); },
          nb::rv_policy::reference, "Power of the start rays (copy).")
      .def_prop_ro(
          "detected",
          [](const BalanceTable& t) {
            return t.per_face(
                [](const Balance& b) -> const std::vector<double>& { return b.detected; });
          },
          nb::rv_policy::reference, "Absorbed by each absorbing detector face (copy).")
      .def_prop_ro(
          "absorbed",
          [](const BalanceTable& t) {
            return t.per_face(
                [](const Balance& b) -> const std::vector<double>& { return b.absorbed; });
          },
          nb::rv_policy::reference,
          "Absorbed at each face, including the loss of its events (copy).")
      .def_prop_ro(
          "volume",
          [](const BalanceTable& t) { return t.scalar([](const Balance& b) { return b.volume; }); },
          nb::rv_policy::reference, "Absorbed in the media along the paths (copy).")
      .def_prop_ro(
          "escaped",
          [](const BalanceTable& t) {
            return t.scalar([](const Balance& b) { return b.escaped; });
          },
          nb::rv_policy::reference, "Rays that hit no face any more (copy).")
      .def_prop_ro(
          "cut",
          [](const BalanceTable& t) { return t.scalar([](const Balance& b) { return b.cut; }); },
          nb::rv_policy::reference, "Branches ended by max_depth or min_relative_power (copy).")
      .def_prop_ro(
          "not_modelled",
          [](const BalanceTable& t) {
            return t.scalar([](const Balance& b) { return b.not_modelled; });
          },
          nb::rv_policy::reference,
          "TIR inside a crystal, no convergence, impossible events (copy).")
      .def_prop_ro(
          "roulette",
          [](const BalanceTable& t) {
            return t.scalar([](const Balance& b) { return b.roulette; });
          },
          nb::rv_policy::reference,
          "Russian roulette (ADR 0060, point 5), with sign: killed minus gained (copy).")
      .def_prop_ro(
          "target",
          [](const BalanceTable& t) { return t.scalar([](const Balance& b) { return b.target; }); },
          nb::rv_policy::reference,
          "Target aid (ADR 0060, point 4), with sign: nominal minus MIS power of the scattered "
          "samples (copy).")
      .def_prop_ro(
          "passed",
          [](const BalanceTable& t) {
            return t.per_face(
                [](const Balance& b) -> const std::vector<double>& { return b.passed; });
          },
          nb::rv_policy::reference,
          "Through each transparent detector, both directions; not part of the sum (copy).")
      .def_prop_ro(
          "scattered",
          [](const BalanceTable& t) {
            return t.per_face(
                [](const Balance& b) -> const std::vector<double>& { return b.scattered; });
          },
          nb::rv_policy::reference,
          "Leaving each face as scattered rays (ADR 0060, point 7); not part of the sum (copy).")
      .def_prop_ro(
          "volume_scattered",
          [](const BalanceTable& t) {
            return t.per_body(
                [](const Balance& b) -> const std::vector<double>& { return b.volume_scattered; });
          },
          nb::rv_policy::reference,
          "Scattered in the volume of each body of NonseqResult.volume_bodies (ADR 0062, point 3), "
          "array (sources, wavelengths, bodies); a flux like scattered, not part of the sum, and "
          "not the absorption `volume` (copy).");

  nb::class_<RayPath>(m, "NonseqRayPath",
                      "Branches of one source with the same events and the same end "
                      "(ADR 0057, point 8).")
      .def_prop_ro(
          "faces",
          [](const RayPath& p) {
            return read_only_array<std::uint32_t>(p.steps,
                                                  [](const nonseq::PathStep& s) { return s.face; });
          },
          nb::rv_policy::reference, "Face of each event, index into NonseqResult.faces (copy).")
      .def_prop_ro(
          "kinds",
          [](const RayPath& p) {
            std::vector<std::variant<model::EventKind, VolumeStepKind>> v;
            v.reserve(p.steps.size());
            for (const nonseq::PathStep& s : p.steps) {
              if (s.volume) {
                v.emplace_back(VolumeStepKind::VolumeScatter);
              } else {
                v.emplace_back(s.kind);
              }
            }
            return v;
          },
          "EventKind of each event; VolumeStepKind.VOLUME_SCATTER for a step in the volume of a "
          "body (ADR 0062, point 3), whose face is 2**32 - 1.")
      .def_prop_ro(
          "orders",
          [](const RayPath& p) {
            return read_only_array<std::int32_t>(p.steps,
                                                 [](const nonseq::PathStep& s) { return s.order; });
          },
          nb::rv_policy::reference, "Diffraction order of each event; 0 without (copy).")
      .def_prop_ro(
          "scattered",
          [](const RayPath& p) {
            const std::size_t n = p.steps.size();
            auto data = std::make_unique<bool[]>(n);
            for (std::size_t i = 0; i < n; ++i) data[i] = p.steps[i].scattered;
            const std::size_t shape[1] = {n};
            const bool* values = data.get();
            // The capsule owns the copy from here on and frees it with the array.
            const nb::capsule owner(data.get(), [](void* q) noexcept {
              const std::unique_ptr<bool[]> owned(static_cast<bool*>(q));
            });
            static_cast<void>(data.release());
            return ReadOnlyArray<bool>(values, 1, shape, owner);
          },
          nb::rv_policy::reference,
          "True for an event that left as a scattered ray (ADR 0060, point 7; copy).")
      .def_ro("rays", &RayPath::rays, "Branches that took this path.")
      .def_ro("power", &RayPath::power, "Power at the end in W, over the source's wavelengths.")
      .def_ro("share", &RayPath::share, "power / power of the source.");

  nb::class_<PathEndpoint>(m, "NonseqPathEndpoint",
                           "The paths ending at one end point, by power descending.")
      .def_ro("end", &PathEndpoint::end, "PathEnd.")
      .def_prop_ro(
          "face",
          [](const PathEndpoint& e) -> std::optional<std::uint32_t> {
            if (e.face == nonseq::kNoFace) return std::nullopt;
            return e.face;
          },
          "Face of DETECTED, ABSORBED and NOT_MODELLED at a face (index into "
          "NonseqResult.faces); None otherwise.")
      .def_ro("power", &PathEndpoint::power, "W of all paths to this end point, listed or not.")
      .def_ro("rays", &PathEndpoint::rays, "Branches of all paths to this end point.")
      .def_ro("paths", &PathEndpoint::paths,
              "Paths with share >= report_min_share, by power descending.");

  nb::class_<PathReport>(m, "NonseqPathReport",
                         "Ray path report of one source (ADR 0057, point 8): end points by "
                         "power descending.")
      .def_ro("source", &PathReport::source,
              "Power of the source in W over its wavelengths (of the start rays traced).")
      .def_ro("endpoints", &PathReport::endpoints, "End points by power descending.");

  nb::class_<NonseqResult>(
      m, "NonseqResult",
      "Result of rt.nonseq.trace (ADR 0057, point 10): detector fields, power balance, face "
      "table and ray path report. Read-only copies.")
      .def_ro("sources", &NonseqResult::sources, "Names of the sources, order of the section.")
      .def_prop_ro(
          "wavelengths_um",
          [](const NonseqResult& r) {
            return owned<double, 1>(r.wavelengths_um, {r.wavelengths_um.size()});
          },
          nb::rv_policy::reference, "Wavelengths of the system in um (copy).")
      .def_prop_ro(
          "faces", [](const NonseqResult& r) { return Faces{r.faces}; },
          "The faces of the scene (NonseqFaces).")
      .def_ro("volume_bodies", &NonseqResult::volume_bodies,
              "Names of the bodies that scatter in their volume (ADR 0062, point 3): the "
              "entries of nonsequential.bodies, then those of meshes; the order of "
              "NonseqBalance.volume_scattered. Empty without volume_scatter.")
      .def_ro("detectors", &NonseqResult::detectors,
              "Fields in the order of the detectors of the section.")
      .def_prop_ro(
          "balance", [](const NonseqResult& r) { return balance_table(r); },
          "Power balance per source and wavelength (NonseqBalance).")
      .def_ro("paths", &NonseqResult::paths, "Ray path report per source.")
      .def_ro("rays", &NonseqResult::rays, "Start rays traced (each wavelength counts).")
      .def_ro("events", &NonseqResult::events, "Events executed (every branch counts its own).")
      .def_ro("cancelled", &NonseqResult::cancelled,
              "True if the run was cancelled: the result holds the finished blocks of 4096 start "
              "rays.");

  m.def(
      "nonseq_trace",
      [](const compile::CompiledSystem& system, const model::Nonsequential& section,
         std::optional<int> threads, const std::optional<trace::CancelToken>& cancel,
         const std::optional<nb::callable>& progress) {
        const trace::RunControl control = run_control(cancel, progress);
        return released(threads, [&] { return nonseq::trace(system, section, control); });
      },
      "system"_a, "section"_a, "threads"_a.none(), "cancel"_a.none(), "progress"_a.none(),
      "Runs the section `section` on `system` (rtt::nonseq::trace); use rt.nonseq.trace.");
}

}  // namespace rtt::py
