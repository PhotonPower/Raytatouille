#include "rtt/nonseq/trace.hpp"

#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "rtt/coating/transfer_matrix.hpp"
#include "rtt/diagnostics/codes.hpp"
#include "rtt/math/philox.hpp"
#include "rtt/math/units.hpp"
#include "rtt/model/path.hpp"
#include "rtt/model/surface.hpp"
#include "rtt/nonseq/scatter.hpp"
#include "rtt/nonseq/volume.hpp"
#include "rtt/trace/apply_event.hpp"

namespace rtt::nonseq {

double Balance::sinks() const noexcept {
  double s = volume + escaped + cut + not_modelled + roulette + target;
  for (const double d : detected) s += d;
  for (const double a : absorbed) s += a;
  return s;
}

namespace {

using compile::CompiledSurface;
using compile::CrystalMode;
using model::EventKind;
using trace::RayState;

/// Crystal data of `medium` at wavelength `wl` (ADR 0026, point 3), as rtt-trace fills it for a
/// compiled event; none for an isotropic medium.
std::optional<trace::CrystalSide> crystal_side(const compile::CompiledMedium& medium,
                                               std::uint16_t wl) noexcept {
  if (!medium.is_crystal()) return std::nullopt;
  return trace::CrystalSide{medium.index[wl].real(), medium.index_extraordinary[wl],
                            medium.optic_axis.value_or(math::Vec3::UnitZ())};
}

/// One candidate branch of an event.
struct Candidate {
  EventKind kind = EventKind::Refract;
  int order = 0;
};

/// A ray in flight: its state, the mode it entered a crystal with and its depth.
struct Branch {
  RayState ray;
  CrystalMode mode = CrystalMode::None;
  std::uint32_t last_face = kNoFace;
  std::uint32_t depth = 0;
  std::uint32_t volume_events = 0;  ///< scattering events in volumes so far (kMaxVolumeEvents)
  std::vector<PathStep> steps;      ///< events so far, only with TraceOptions::path_report
};

/// One branch of an event after the split into specular and scattered parts (ADR 0060, point 3):
/// candidate `cand` with `weight`; a scattered option draws its direction.
struct Option {
  std::size_t cand = 0;
  bool scattered = false;
  double weight = 0.0;
};

/// The model on the side of a candidate kind (ADR 0060, point 1): `reflect` for Reflect,
/// `transmit` for Refract and Transmit; none otherwise (crystal modes: compile rejects scatter
/// at crystal elements, scatter.crystal).
const model::ScatterModel* scatter_model(const CompiledSurface& s, EventKind kind) noexcept {
  if (!s.scatter) return nullptr;
  const model::SurfaceScatter& sc = *s.scatter;
  if (kind == EventKind::Reflect) return sc.reflect ? &*sc.reflect : nullptr;
  if (kind == EventKind::Refract || kind == EventKind::Transmit)
    return sc.transmit ? &*sc.transmit : nullptr;
  return nullptr;
}

/// A unit vector perpendicular to the unit vector k.
math::Vec3 perpendicular(const math::Vec3& k) noexcept {
  const math::Vec3 helper = std::abs(k.x()) < 0.9 ? math::Vec3::UnitX() : math::Vec3::UnitY();
  return k.cross(helper).normalized();
}

/// The frame of the direction cosines at a hit for one specular branch (ADR 0060, point 2;
/// Nachtrag PR 2): n_s the unit normal turned into the half space of the specular direction, t1 the
/// local x axis of the surface projected into the tangent plane (the local y axis if x is nearly
/// normal), t2 = n x t1 with n the normal of the face orientation, so that the frame does not
/// depend on the side (for a plane surface the local x and y axes); beta_0 the direction cosines
/// of the specular direction along t1 and t2.
struct ScatterFrame {
  math::Vec3 t1 = math::Vec3::UnitX();
  math::Vec3 t2 = math::Vec3::UnitY();
  math::Vec3 n = math::Vec3::UnitZ();
  std::array<double, 2> beta0{};
};

ScatterFrame scatter_frame(const RayState& specular,
                           const SceneHit& hit,
                           const CompiledSurface& s) noexcept {
  ScatterFrame f;
  f.n = specular.dir.dot(hit.normal) >= 0.0 ? hit.normal : math::Vec3(-hit.normal);
  const math::Mat3& axes = s.to_global.rotation();
  math::Vec3 t1 = axes.col(0) - axes.col(0).dot(f.n) * f.n;
  if (!(t1.norm() > 1e-6)) t1 = axes.col(1) - axes.col(1).dot(f.n) * f.n;
  f.t1 = t1.normalized();
  f.t2 = hit.normal.cross(f.t1);
  f.beta0 = {specular.dir.dot(f.t1), specular.dir.dot(f.t2)};
  return f;
}

/// The ray `base` turned to the direction k as an unpolarized scattered ray (ADR 0060, point 2;
/// ADR 0062, point 2): P is the real rotation with P k_0 = k (trace::rotation_between, through
/// -k_0 if k_0 . k < 0), so ||P_T||^2 / 2 = 1 and the weight is the power factor s (ADR 0021).
RayState unpolarized_ray(const RayState& base,
                         const math::Vec3& k0,
                         const math::Vec3& k,
                         double weight) noexcept {
  // pos, last_surface, opl and q stay those of `base`; the non-sequential tracer uses neither the
  // optical path nor Q.
  RayState out = base;
  out.dir = k;
  out.wave = k;
  out.mode_index = 0.0;
  out.status = trace::RayStatus::Alive;
  math::Mat3 p;
  if (k0.dot(k) >= 0.0) {
    p = trace::rotation_between(k0, k);
  } else {
    // The half turn about a unit axis a perpendicular to k_0 maps k_0 to -k_0: 2 a a^T - I, by
    // elements (GCC 13 -O3 with Eigen 5.0.1 reports -Wnull-dereference for the outer product).
    const math::Vec3 a = perpendicular(k0);
    math::Mat3 half_turn;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) half_turn(r, c) = 2.0 * a[r] * a[c] - (r == c ? 1.0 : 0.0);
    }
    p = trace::rotation_between(-k0, k) * half_turn;
  }
  out.prt = p.cast<math::Complex>();
  out.weight = weight;
  return out;
}

/// The scattered ray of the specular result `specular` in the direction (alpha, beta, gamma) of
/// the frame f (ADR 0060, points 2 and 3), gamma >= 0 along n_s, unpolarized as above.
RayState scattered_ray(const RayState& specular,
                       const ScatterFrame& f,
                       const math::Vec3& k0,
                       double weight,
                       double alpha,
                       double beta,
                       double gamma) noexcept {
  const math::Vec3 k = (alpha * f.t1 + beta * f.t2 + gamma * f.n).normalized();
  return unpolarized_ray(specular, k0, k, weight);
}

/// The direction cosines (alpha, beta, gamma) of a scattered direction for (u1, u2) in [0, 1)^2
/// (ADR 0060, point 2): Lambert by Malley (PBRT 4ed, §A.5.3) with the polar disc of §A.5.1,
/// rho = sqrt(u1), phi = 2 pi u2, gamma = sqrt(1 - u1); Gauss and ABg from their radial
/// distribution about beta_0 inside the unit circle (RadialScatter::sample), gamma =
/// sqrt(1 - alpha^2 - beta^2).
std::array<double, 3> scatter_direction(const RadialScatter* radial,
                                        const ScatterFrame& f,
                                        double u1,
                                        double u2) noexcept {
  if (radial != nullptr) {
    const std::array<double, 2> p = radial->sample(f.beta0, u1, u2);
    return {p[0], p[1], std::sqrt(std::max(0.0, 1.0 - p[0] * p[0] - p[1] * p[1]))};
  }
  const double rho = std::sqrt(u1);
  const double phi = 2.0 * std::numbers::pi * u2;
  return {rho * std::cos(phi), rho * std::sin(phi), std::sqrt(1.0 - u1)};
}

/// A table model at one event (ADR 0060, point 6): the sampler at the wavelength, the mix of the
/// neighbouring incidences, its TIS and the azimuth psi of beta_0 that turns an isotropic table
/// (its +alpha axis in the plane of incidence, decision 9 on #459).
struct TableEvent {
  const BsdfSampler* sampler = nullptr;
  BsdfSampler::Mix mix;
  double tis = 0.0;
  double cos_psi = 1.0;
  double sin_psi = 0.0;
};

/// The target aid of a face (ADR 0060, point 4): a sphere in global coordinates and the fraction
/// q of the directions drawn from the cone towards it.
struct TargetAid {
  math::Vec3 centre = math::Vec3::Zero();  ///< mm, global
  double radius = 0.0;                     ///< mm, > 0
  double q = 0.5;                          ///< in (0, 1)
};

/// Read-only data of a run, shared by all blocks.
struct Run {
  const compile::CompiledSystem& system;
  const Scene& scene;
  const TraceOptions& options;
  std::size_t wavelengths = 0;
  /// Coating stacks seen from the substrate (ADR 0019), per coating and wavelength, prepared
  /// once so that the loop does not allocate.
  std::vector<std::vector<std::vector<coating::Layer<double>>>> reversed;
  /// Per face with ideal_anti_reflection or ideal_beam_splitter: a copy of its surface with
  /// Fresnel interaction, for the reflection at TIR (ADR 0057, Nachtrag PR 3, b); none otherwise.
  std::vector<std::optional<CompiledSurface>> fresnel_twin;
  /// Irradiance detectors (index into the detectors of trace()) per face.
  std::vector<std::vector<std::uint32_t>> irradiance_of_face;
  /// Intensity detectors (index into the detectors of trace()).
  std::vector<std::uint32_t> intensity;
  std::span<const Detector> detectors;
  /// Half widths (x, y) of the rectangle of each irradiance detector, mm (0 for others).
  std::vector<std::array<double, 2>> half_width;
  /// Per face with a scatter target (ADR 0060, point 4): the target sphere and q; none otherwise.
  std::vector<std::optional<TargetAid>> target;
  /// Samplers of the BSDF tables per system wavelength (ADR 0060, point 6).
  std::map<const compile::CompiledBsdf*, std::vector<BsdfSampler>> samplers;
  /// Per face: the samplers of its reflect and transmit tables (into `samplers`), or null.
  std::vector<std::array<const std::vector<BsdfSampler>*, 2>> face_samplers;
  /// Per body of Scene::volume_bodies(): mu_s in 1/mm and the Henyey-Greenstein g (ADR 0062).
  std::vector<std::array<double, 2>> volume;
};

/// One count of a detector cell; cell = (wavelength * rows + row) * cols + col.
struct CellCount {
  std::uint32_t detector = 0;
  std::uint64_t cell = 0;
  double power = 0.0;
  double weight = 0.0;
};

/// FNV-1a, 64 bit (Fowler, Noll, Vo; offset basis 14695981039346656037, prime 1099511628211),
/// over the bytes of `value`, least significant first (independent of the platform).
template <typename T>
void fnv1a(std::uint64_t& h, T value) noexcept {
  auto v = static_cast<std::uint64_t>(value);
  for (std::size_t k = 0; k < sizeof(T); ++k) {
    h ^= (v >> (8 * k)) & 0xffU;
    h *= 1099511628211ULL;
  }
}

/// Paths of one source: equal (end, face, steps) are merged; the FNV-1a hash finds candidates,
/// which are compared in full (ADR 0057, point 8).
class PathTable {
 public:
  struct Entry {
    PathEnd end = PathEnd::Escaped;
    std::uint32_t face = kNoFace;
    std::vector<PathStep> steps;
    std::uint64_t rays = 0;
    double power = 0.0;
  };

  void add(PathEnd end,
           std::uint32_t face,
           const std::vector<PathStep>& steps,
           double power,
           std::uint64_t rays) {
    std::uint64_t h = 14695981039346656037ULL;
    fnv1a(h, static_cast<std::uint8_t>(end));
    fnv1a(h, face);
    for (const PathStep& st : steps) {
      fnv1a(h, st.face);
      fnv1a(h, static_cast<std::uint8_t>(st.kind));
      fnv1a(h, static_cast<std::uint32_t>(st.order));
      fnv1a(h, static_cast<std::uint8_t>(st.scattered));
      fnv1a(h, static_cast<std::uint8_t>(st.volume));
    }
    std::vector<std::uint32_t>& slots = index_[h];
    for (const std::uint32_t k : slots) {
      Entry& e = entries_[k];
      if (e.end == end && e.face == face && e.steps == steps) {
        e.rays += rays;
        e.power += power;
        return;
      }
    }
    slots.push_back(static_cast<std::uint32_t>(entries_.size()));
    entries_.push_back({end, face, steps, rays, power});
  }

  [[nodiscard]] const std::vector<Entry>& entries() const noexcept { return entries_; }

 private:
  std::vector<Entry> entries_;
  std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> index_;
};

/// Sums of one block.
struct Partial {
  std::vector<Balance> balance;
  std::vector<CellCount> cells;
  std::vector<DetectorHit> hits;
  std::vector<PathTable> paths;  ///< per source
  std::uint64_t rays = 0;
  std::uint64_t events = 0;
  bool done = false;
};

/// Where a start ray's results go.
struct Sink {
  Balance& balance;
  Partial& partial;
  std::uint32_t source = 0;
  std::uint64_t index = 0;
};

Balance empty_balance(std::size_t faces, std::size_t volumes) {
  Balance b;
  b.volume_scattered.assign(volumes, 0.0);
  b.detected.assign(faces, 0.0);
  b.absorbed.assign(faces, 0.0);
  b.passed.assign(faces, 0.0);
  b.scattered.assign(faces, 0.0);
  return b;
}

/// The candidates of ADR 0057, point 4, for a hit on `face` that is not absorbing. `inside` is
/// the crystal of the medium before (exit or pass inside), `entering` the crystal beyond.
void candidates(const Face& face,
                const CompiledSurface& s,
                bool same_medium,
                bool inside,
                bool entering,
                std::vector<Candidate>& out) {
  out.clear();
  std::array<EventKind, 2> kinds{};
  std::size_t n = 0;
  if (face.kind == FaceKind::Mirror) {
    kinds[n++] = EventKind::Reflect;
  } else if (inside) {
    // Inside a crystal only the exit (ADR 0057, Nachtrag Review PR 1, b); a cemented surface
    // between segments of the same crystal is passed.
    kinds[n++] = same_medium ? EventKind::Transmit : EventKind::Refract;
  } else if (entering) {
    kinds[n++] = EventKind::Ordinary;
    kinds[n++] = EventKind::Extraordinary;
  } else {
    std::visit(
        [&](const auto& interaction) {
          using I = std::remove_cvref_t<decltype(interaction)>;
          if constexpr (std::is_same_v<I, model::IdealMirror>) {
            kinds[n++] = EventKind::Reflect;
          } else if constexpr (std::is_same_v<I, model::IdealBeamSplitter>) {
            kinds[n++] =
                same_medium ? EventKind::Transmit : EventKind::Refract;  // Nachtrag PR 3, a
            kinds[n++] = EventKind::Reflect;
          } else if constexpr (std::is_same_v<I, model::IdealPolarizer> ||
                               std::is_same_v<I, model::IdealRetarder> ||
                               std::is_same_v<I, model::IdealLens> ||
                               std::is_same_v<I, model::IdealCylinderLens>) {
            kinds[n++] = EventKind::Transmit;
          } else {
            // Fresnel, CoatingRef, IdealAntiReflection (Absorber is handled before).
            if (same_medium) {
              kinds[n++] = EventKind::Transmit;
            } else {
              kinds[n++] = EventKind::Refract;
              kinds[n++] = EventKind::Reflect;
            }
          }
        },
        s.interaction);
  }
  // Diffraction orders (ADR 0057, point 4; #450, point 7): every listed order with every kind;
  // without efficiencies only order 0.
  if (!s.phase_functions.empty() && s.diffraction_efficiency && !inside && !entering) {
    for (std::size_t k = 0; k < n; ++k) {
      for (const model::DiffractionEfficiency& e : *s.diffraction_efficiency) {
        out.push_back({kinds[k], e.order});
      }
    }
    return;
  }
  for (std::size_t k = 0; k < n; ++k) out.push_back({kinds[k], 0});
}

/// Counts a hit on irradiance detector `d` (ADR 0057, point 7): pixel of the local point in the
/// rectangle (points on the rim within kApertureTolerance go to the edge pixel).
void count_irradiance(const Run& run,
                      std::uint32_t d,
                      const SceneHit& hit,
                      const math::Vec3& direction,
                      std::uint16_t wl,
                      double power,
                      double weight,
                      Sink& sink) {
  const auto& det = std::get<IrradianceDetector>(run.detectors[d]);
  const double hx = run.half_width[d][0];
  const double hy = run.half_width[d][1];
  const auto bin = [](double v, double half, std::uint32_t n) {
    const double f = std::floor((v + half) / (2.0 * half) * n);
    return static_cast<std::uint32_t>(std::clamp(f, 0.0, static_cast<double>(n - 1)));
  };
  const std::uint32_t col = bin(hit.local.point.x(), hx, det.nx);
  const std::uint32_t row = bin(hit.local.point.y(), hy, det.ny);
  const std::uint64_t cell = (static_cast<std::uint64_t>(wl) * det.ny + row) * det.nx + col;
  sink.partial.cells.push_back({d, cell, power, weight});
  if (run.options.record_hits) {
    sink.partial.hits.push_back({d, sink.source, sink.index, wl, hit.point, direction, power});
  }
}

/// Counts an escaped ray on every intensity detector (ADR 0057, point 7; Nachtrag PR 4, h).
void count_escaped(
    const Run& run, const RayState& ray, std::uint16_t wl, double power, Partial& partial) {
  for (const std::uint32_t d : run.intensity) {
    const auto& det = std::get<IntensityDetector>(run.detectors[d]);
    const math::Vec3 v = det.pose.rotation().transpose() * ray.dir;
    const double theta = std::atan2(std::hypot(v.x(), v.y()), v.z());
    if (theta > det.max_angle) continue;
    double phi = std::atan2(v.y(), v.x());
    if (phi < 0.0) phi += 2.0 * std::numbers::pi;
    const auto row = static_cast<std::uint32_t>(
        std::min(std::floor(theta / det.max_angle * det.n_theta), det.n_theta - 1.0));
    const auto col = static_cast<std::uint32_t>(
        std::min(std::floor(phi / (2.0 * std::numbers::pi) * det.n_phi), det.n_phi - 1.0));
    const std::uint64_t cell =
        (static_cast<std::uint64_t>(wl) * det.n_theta + row) * det.n_phi + col;
    partial.cells.push_back({d, cell, power, ray.weight});
  }
}

/// Traces one start ray with all its branches into `b`.
void trace_ray(const Run& run, const StartRay& start, Sink& sink) {
  Balance& b = sink.balance;
  std::uint64_t& events = sink.partial.events;
  const std::uint32_t source = sink.source;
  const std::uint64_t index = sink.index;
  const bool report = run.options.path_report;
  const auto& faces = run.scene.faces();
  const auto& media = run.system.media();
  const std::uint16_t wl = start.wavelength;
  const double p0 = start.power;
  const TraceOptions& o = run.options;
  const math::PhiloxKey key{static_cast<std::uint32_t>(o.seed),
                            static_cast<std::uint32_t>(o.seed >> 32)};
  // Counter of ADR 0057, point 5, with the wavelength in the first word (Nachtrag Review PR 1,
  // c); values 0-2 are reserved for the start ray (PR 4). j runs over all branches of the start
  // ray, and each counter value gives two numbers (ADR 0060, point 3).
  std::uint32_t j = 0;
  std::array<std::uint32_t, 4> words{};
  bool second = false;
  const auto begin_event = [&] { second = false; };
  const auto next = [&] {
    if (second) {
      second = false;
      return math::uniform53(words[2], words[3]);
    }
    const math::PhiloxCounter counter{(source << 16) | wl, static_cast<std::uint32_t>(index),
                                      static_cast<std::uint32_t>(index >> 32), 3 + j};
    words = math::philox4x32_10(counter, key);
    ++j;
    second = true;
    return math::uniform53(words[0], words[1]);
  };

  // Russian roulette (ADR 0060, point 5; PBRT 4ed, §2.2.4) after the cut: false if killed.
  const std::optional<double>& threshold = o.roulette_threshold;
  const auto roulette = [&](double& weight) {
    if (!threshold.has_value() || !(weight < *threshold)) return true;
    const double t = *threshold;
    if (next() < weight / t) {
      b.roulette -= p0 * (t - weight);
      weight = t;
      return true;
    }
    b.roulette += p0 * weight;
    return false;
  };

  std::vector<Branch> stack;
  std::vector<Candidate> cands;
  std::vector<RayState> results;
  std::vector<Option> options;
  std::vector<Branch> children;
  std::vector<ScatterFrame> frames;
  std::vector<std::optional<RadialScatter>> radial;
  std::vector<std::optional<TableEvent>> tables;
  std::vector<const model::ScatterModel*> models;
  std::vector<double> tis_of;
  std::vector<double> killed;  ///< per child: the power the roulette killed, else 0
  std::vector<bool> dead;      ///< per child: killed by the roulette
  Branch first;
  first.ray.pos = start.position;
  first.ray.dir = start.direction.normalized();
  const math::Vec3 k0 = first.ray.dir;  // P k_0 = k (ADR 0021)
  first.ray.wave = first.ray.dir;
  first.ray.last_surface = trace::kNoSurface;
  stack.push_back(first);

  while (!stack.empty()) {
    Branch br = std::move(stack.back());
    stack.pop_back();
    const auto finish = [&](PathEnd end, std::uint32_t face, double power) {
      if (report) sink.partial.paths[source].add(end, face, br.steps, power, 1);
    };
    for (;;) {
      const SceneHit hit = run.scene.closest_hit(br.ray, br.last_face);
      if (hit.status == geom::HitStatus::Missed) {
        const double power = p0 * br.ray.weight;
        b.escaped += power;
        count_escaped(run, br.ray, wl, power, sink.partial);
        finish(PathEnd::Escaped, kNoFace, power);
        break;
      }
      if (hit.status != geom::HitStatus::Hit) {
        b.not_modelled += p0 * br.ray.weight;
        finish(PathEnd::NotModelled, kNoFace, p0 * br.ray.weight);
        break;
      }
      if (hit.volume_before != kNoFace) {
        // The piece runs in a body that scatters in its volume (ADR 0062, point 2): the free path
        // from mu_s alone (the absorption of the index acts separately), the first number of a
        // new counter value; the ray scatters if it ends before the next hit.
        const auto& [mu_s, g] = run.volume[hit.volume_before];
        begin_event();
        const double path = free_path(mu_s, next());
        if (path < hit.local.t) {
          const std::complex<double> n_medium = media[hit.medium_before].index[wl];
          RayState moved = br.ray;
          moved.pos = br.ray.pos + path * br.ray.dir;
          moved.opl += n_medium.real() * path;
          if (n_medium.imag() != 0.0) {
            // Byrnes, arXiv:1603.02720v5, Eqs. (1), (2): as move_to_hit(), over the length `path`
            moved.weight *= std::exp(-4.0 * std::numbers::pi * n_medium.imag() * path /
                                     math::um_to_mm(run.system.wavelengths_um()[wl]));
          }
          b.volume += p0 * (br.ray.weight - moved.weight);
          // cos(theta) and the azimuth: both numbers of a new counter value (ADR 0062, point 2)
          begin_event();
          const double u1 = next();
          const double u2 = next();
          const math::Vec3 k =
              deflect(br.ray.dir, henyey_greenstein_cosine(g, u1), 2.0 * std::numbers::pi * u2);
          b.volume_scattered[hit.volume_before] += p0 * moved.weight;
          br.ray = unpolarized_ray(moved, k0, k, moved.weight);
          br.last_face = kNoFace;  // the ray stands in the volume, not on a face
          ++br.volume_events;
          if (report && (br.steps.empty() || !br.steps.back().volume)) {
            br.steps.push_back(PathStep{kNoFace, EventKind::Refract, 0, false, true});
          }
          const double w_out = br.ray.weight;
          // the cut by min_relative_power, the limit of the events, then the roulette
          if (!(w_out > 0.0) || w_out < o.min_relative_power ||
              br.volume_events >= kMaxVolumeEvents) {
            b.cut += p0 * w_out;
            finish(PathEnd::Cut, kNoFace, p0 * w_out);
            break;
          }
          begin_event();
          if (!roulette(br.ray.weight)) {  // killed: Balance::roulette holds it
            finish(PathEnd::Roulette, kNoFace, p0 * w_out);
            break;
          }
          continue;
        }
      }
      const Face& face = faces[hit.face];
      const CompiledSurface& s = run.scene.surfaces()[face.surface];
      // Media from the side the ray arrives from (ADR 0057, point 2).
      const std::uint32_t m_before = hit.medium_before;
      const std::uint32_t m_beyond = hit.medium_beyond;
      trace::EventMedia base;
      base.before = media[m_before].index[wl];
      base.beyond = media[m_beyond].index[wl];
      base.after = base.before;
      base.wavelength_um = run.system.wavelengths_um()[wl];
      base.crystal_before = crystal_side(media[m_before], wl);
      base.crystal_mode = base.crystal_before ? br.mode : CrystalMode::None;

      const RayState moved = trace::move_to_hit(br.ray, s, hit.local, hit.face, base);
      b.volume += p0 * (br.ray.weight - moved.weight);
      const double w_in = moved.weight;
      const auto absorb = [&] {
        b.absorbed[hit.face] += p0 * w_in;
        finish(PathEnd::Absorbed, hit.face, p0 * w_in);
      };

      if (hit.region == HitRegion::Absorbed) {
        absorb();
        break;
      }
      if (face.kind == FaceKind::Detector) {
        // Irradiance detectors count from both sides (ADR 0057, point 7); a Detector face
        // without one counts only in the balance (Nachtrag PR 4, c).
        for (const std::uint32_t d : run.irradiance_of_face[hit.face]) {
          count_irradiance(run, d, hit, br.ray.dir, wl, p0 * w_in, w_in, sink);
        }
        if (!face.transparent) {
          b.detected[hit.face] += p0 * w_in;
          finish(PathEnd::Detected, hit.face, p0 * w_in);
          break;
        }
        b.passed[hit.face] += p0 * w_in;
        br.ray = moved;
        br.last_face = hit.face;
        continue;
      }
      // The back of a mirror absorbs: the front is the side a ray with d . z_local > 0 comes
      // from, the -z side (ADR 0057, point 2).
      if ((face.kind == FaceKind::Mirror && hit.from_positive) ||
          std::holds_alternative<model::Absorber>(s.interaction)) {
        absorb();
        break;
      }
      const bool same = m_before == m_beyond;
      const bool inside = media[m_before].is_crystal();
      const bool entering = !inside && !same && media[m_beyond].is_crystal();
      candidates(face, s, same, inside, entering, cands);
      // Fresnel, coatings and ideal_anti_reflection between equal media: a pass without event
      // (ADR 0057, point 4); a diffraction order still makes an event.
      const bool interface = std::holds_alternative<model::Fresnel>(s.interaction) ||
                             std::holds_alternative<model::CoatingRef>(s.interaction) ||
                             std::holds_alternative<model::IdealAntiReflection>(s.interaction);
      const bool orders = !s.phase_functions.empty() && s.diffraction_efficiency.has_value();
      // With a transmit model the face scatters there (decision 3 on #459).
      const bool transmit_model = s.scatter && s.scatter->transmit;
      if (interface && same && !inside && !orders && face.kind != FaceKind::Mirror &&
          !transmit_model && cands.size() == 1 && cands[0].kind == EventKind::Transmit &&
          cands[0].order == 0) {
        br.ray = moved;
        br.last_face = hit.face;
        continue;
      }

      results.clear();
      double total = 0.0;
      bool any_possible = false;
      bool tir = false;
      for (const Candidate& c : cands) {
        trace::EventMedia m = base;
        const bool crossing = c.kind == EventKind::Refract || c.kind == EventKind::Ordinary ||
                              c.kind == EventKind::Extraordinary;
        m.after = crossing ? base.beyond : base.before;
        // A mirror reflects against its substrate, or as an ideal conductor without one.
        if (face.kind == FaceKind::Mirror) {
          m.beyond = face.substrate ? media[*face.substrate].index[wl] : base.before;
        }
        // Into a crystal, and the pass between two segments of the same crystal (both sides).
        if (crossing || (inside && same)) m.crystal_after = crystal_side(media[m_beyond], wl);
        if (s.coating) {
          const bool from_inside = m_before == s.coating->substrate_medium;
          const auto& cs = run.system.coatings()[s.coating->coating];
          m.layers =
              from_inside
                  ? std::span<const coating::Layer<double>>(run.reversed[s.coating->coating][wl])
                  : std::span<const coating::Layer<double>>(cs.layers[wl]);
        }
        RayState r = trace::apply_event(br.ray, s, hit.local, hit.face, c.kind, c.order, m);
        if (!inside && c.kind == EventKind::Refract && r.status == trace::RayStatus::Tir)
          tir = true;
        if (r.status != trace::RayStatus::EventImpossible) any_possible = true;
        if (inside && r.status == trace::RayStatus::Tir) {
          // TIR inside a crystal is not modelled (ADR 0057, Nachtrag Review PR 1, b).
          results.clear();
          total = 0.0;
          any_possible = false;
          break;
        }
        if (r.status != trace::RayStatus::Alive || !(r.weight > 0.0)) r.weight = 0.0;
        total += r.weight;
        results.push_back(r);
      }
      // TIR at an ideal anti-reflection or beam-splitter surface reflects like a Fresnel surface,
      // fully (ADR 0057, Nachtrag PR 3, b): the idealisation holds only below the critical angle.
      if (tir && run.fresnel_twin[hit.face] && results.size() == cands.size()) {
        total = 0.0;
        for (std::size_t i = 0; i < cands.size(); ++i) {
          if (cands[i].kind == EventKind::Reflect) {
            RayState r = trace::apply_event(br.ray, *run.fresnel_twin[hit.face], hit.local,
                                            hit.face, EventKind::Reflect, cands[i].order, base);
            if (r.status != trace::RayStatus::Alive || !(r.weight > 0.0)) r.weight = 0.0;
            results[i] = r;
          }
          total += results[i].weight;
        }
      }
      ++events;
      if (!any_possible) {
        b.not_modelled += p0 * w_in;
        finish(PathEnd::NotModelled, hit.face, p0 * w_in);
        break;
      }
      b.absorbed[hit.face] += p0 * (w_in - total);  // loss of the event
      if (!(total > 0.0)) {
        finish(PathEnd::Absorbed, hit.face, p0 * w_in);
        break;
      }

      // Split each branch with a model on its side into specular and scattered (ADR 0060,
      // point 3); without scattering the options are the candidates with their weights.
      // TIS: Lambert rho (NBS 160, Eq. (C4)); Gauss and ABg the integral of f over the unit circle
      // for the beta_0 of this branch (RadialScatter, decision "Integral je theta_i").
      options.clear();
      frames.resize(results.size());
      radial.assign(results.size(), std::nullopt);
      tables.assign(results.size(), std::nullopt);
      models.assign(results.size(), nullptr);
      tis_of.assign(results.size(), 0.0);
      for (std::size_t i = 0; i < results.size(); ++i) {
        const double w = results[i].weight;
        const model::ScatterModel* m = scatter_model(s, cands[i].kind);
        models[i] = m;
        double tis = 0.0;
        if (m != nullptr && w > 0.0) {
          frames[i] = scatter_frame(results[i], hit, s);
          if (const auto* lambert = std::get_if<model::LambertScatter>(m)) {
            tis = lambert->rho;
          } else if (std::holds_alternative<model::TableScatter>(*m)) {
            // the table of this side at the wavelength; theta_i from the incident direction,
            // the azimuth of beta_0 in the frame (anisotropic) or for the turn (isotropic)
            const std::vector<BsdfSampler>* per_wavelength =
                run.face_samplers[hit.face][cands[i].kind == EventKind::Reflect ? 0 : 1];
            const BsdfSampler& sampler = (*per_wavelength)[wl];
            const std::array<double, 2>& b0 = frames[i].beta0;
            const double theta = std::acos(std::min(1.0, std::abs(br.ray.dir.dot(hit.normal))));
            const double norm = std::hypot(b0[0], b0[1]);
            TableEvent te;
            te.sampler = &sampler;
            te.mix = sampler.mix(theta, std::atan2(b0[1], b0[0]));
            if (sampler.isotropic() && norm > 0.0) {
              te.cos_psi = b0[0] / norm;
              te.sin_psi = b0[1] / norm;
            }
            for (std::size_t k = 0; k < te.mix.count; ++k) {
              te.tis += te.mix.weight[k] * sampler.tis(te.mix.incidence[k]);
            }
            tis = std::min(te.tis, 1.0);
            tables[i] = te;
          } else {
            const double b0 = std::hypot(frames[i].beta0[0], frames[i].beta0[1]);
            // at most 1: the grid may exceed a TIS of exactly 1 by rounding (validate keeps the
            // models at or below 1, decision 5 on #459)
            tis = std::min(radial[i].emplace(*m, b0).tis(), 1.0);
          }
        }
        tis_of[i] = tis;
        if (tis > 0.0) {
          options.push_back({i, false, w * (1.0 - tis)});
          options.push_back({i, true, w * tis});
        } else {
          options.push_back({i, false, w});
        }
      }

      const std::uint32_t depth = br.depth + 1;
      const auto next_mode = [&](EventKind k) {
        if (k == EventKind::Ordinary) return CrystalMode::Ordinary;
        if (k == EventKind::Extraordinary) return CrystalMode::Extraordinary;
        if (inside && k == EventKind::Refract) return CrystalMode::None;
        return br.mode;
      };
      const auto cut = [&](double weight) {
        return depth > o.max_depth || weight < o.min_relative_power;
      };
      const auto step = [&](const Option& opt) {
        return PathStep{hit.face, cands[opt.cand].kind, cands[opt.cand].order, opt.scattered};
      };
      // A scattered sample of option `opt` with the nominal weight w TIS / n (Monte Carlo: W).
      // With a target outside its sphere (ADR 0060, point 4) the technique is drawn first and the
      // MIS weight replaces the nominal one; the difference goes to Balance::target (decision 6
      // on #459). A weight of 0 (a cone direction behind the surface) ends the sample.
      const auto scatter_sample = [&](const Option& opt, double nominal) {
        const std::size_t c = opt.cand;
        const ScatterFrame& f = frames[c];
        const std::optional<RadialScatter>& rad = radial[c];
        const std::optional<TargetAid>& aid = run.target[hit.face];
        double q = 0.0;
        math::Vec3 axis = math::Vec3::UnitZ();
        double one_minus_cos = 0.0;  // 1 - cos theta_max of the cone
        if (aid.has_value()) {
          const TargetAid& ta = *aid;
          const math::Vec3 to = ta.centre - hit.point;
          const double dist = to.norm();
          if (dist > ta.radius) {  // inside the sphere: only the model (decision 7 on #459)
            q = ta.q;
            axis = to / dist;
            const double sn = ta.radius / dist;
            one_minus_cos = sn * sn / (1.0 + std::sqrt(1.0 - sn * sn));
          }
        }
        std::array<double, 3> d{};
        if (q > 0.0 && next() < q) {
          // uniform in the cone (PBRT 4ed, §A.5.4): cos theta = 1 - u1 (1 - cos theta_max)
          const double u1 = next();
          const double u2 = next();
          const double omc = u1 * one_minus_cos;
          const double sin_t = std::sqrt(std::max(0.0, omc * (2.0 - omc)));
          const double phi = 2.0 * std::numbers::pi * u2;
          const math::Vec3 e1 = perpendicular(axis);
          const math::Vec3 e2 = axis.cross(e1);
          const math::Vec3 w =
              sin_t * std::cos(phi) * e1 + sin_t * std::sin(phi) * e2 + (1.0 - omc) * axis;
          d = {w.dot(f.t1), w.dot(f.t2), w.dot(f.n)};
        } else if (const std::optional<TableEvent>& te = tables[c]; te.has_value()) {
          // the neighbour j with t_j TIS_j / sum t_k TIS_k (ADR 0060, point 6, "stochastisch
          // mischen"), then a point of its distribution, turned for an isotropic table
          const TableEvent& t = *te;
          const double pick = next() * t.tis;
          std::size_t neighbour = 0;
          double cum = 0.0;
          for (std::size_t k = 0; k < t.mix.count; ++k) {
            const double mass = t.mix.weight[k] * t.sampler->tis(t.mix.incidence[k]);
            if (!(mass > 0.0)) continue;
            cum += mass;
            neighbour = k;
            if (pick < cum) break;
          }
          const double u1 = next();
          const double u2 = next();
          const std::array<double, 2> p = t.sampler->sample(t.mix.incidence[neighbour], u1, u2);
          const double a = p[0] * t.cos_psi - p[1] * t.sin_psi;
          const double bb = p[0] * t.sin_psi + p[1] * t.cos_psi;
          d = {a, bb, std::sqrt(std::max(0.0, 1.0 - a * a - bb * bb))};
        } else {
          const double u1 = next();
          const double u2 = next();
          d = scatter_direction(rad.has_value() ? &*rad : nullptr, f, u1, u2);
        }
        double weight = nominal;
        if (q > 0.0) {
          // w f cos theta_s / (q p_cone + (1 - q) p_model), p_model = f cos theta_s / TIS per
          // solid angle (ADR 0060, point 4; PBRT 4ed, Eq. (2.16), balance heuristic).
          const double cos_s = d[2];
          double fv = 0.0;
          if (cos_s > 0.0) {
            if (const std::optional<TableEvent>& te = tables[c]; te.has_value()) {
              // f of the mix: sum t_j f_j at the table coordinates (turned back)
              const TableEvent& t = *te;
              const double a = d[0] * t.cos_psi + d[1] * t.sin_psi;
              const double bb = -d[0] * t.sin_psi + d[1] * t.cos_psi;
              for (std::size_t k = 0; k < t.mix.count; ++k) {
                fv += t.mix.weight[k] * t.sampler->value(t.mix.incidence[k], a, bb);
              }
            } else {
              fv = scatter_bsdf(*models[c], std::hypot(d[0] - f.beta0[0], d[1] - f.beta0[1]));
            }
          }
          const double tis = tis_of[c];
          const double p_model = fv * cos_s / tis;
          const math::Vec3 w = d[0] * f.t1 + d[1] * f.t2 + d[2] * f.n;
          const double p_cone =
              1.0 - w.dot(axis) / w.norm() <= one_minus_cos * (1.0 + 1e-12) + 1e-15
                  ? 1.0 / (2.0 * std::numbers::pi * one_minus_cos)
                  : 0.0;
          const double den = q * p_cone + (1.0 - q) * p_model;
          weight = cos_s > 0.0 && den > 0.0 ? nominal / tis * fv * cos_s / den : 0.0;
          b.target += p0 * (nominal - weight);
        }
        if (!(weight > 0.0)) {  // weight 0: no ray
          RayState none;
          none.weight = 0.0;
          return none;
        }
        b.scattered[hit.face] += p0 * weight;
        return scattered_ray(results[c], f, k0, weight, d[0], d[1], d[2]);
      };
      begin_event();
      if (o.splitting == Splitting::MonteCarlo) {
        // Branch i with p_i = w_i / W; the ray keeps P_i and gets the weight W (Nachtrag Review
        // PR 1, a; PBRT 4ed, Eq. (2.16) with one sample, §9.5).
        const double u = next() * total;
        std::size_t pick = options.size();
        double cum = 0.0;
        for (std::size_t i = 0; i < options.size(); ++i) {
          if (!(options[i].weight > 0.0)) continue;
          cum += options[i].weight;
          pick = i;
          if (u < cum) break;
        }
        const Option& opt = options[pick];
        if (opt.scattered) {
          br.ray = scatter_sample(opt, total);
        } else {
          br.ray = results[opt.cand];
          br.ray.weight = total;
        }
        br.mode = next_mode(cands[opt.cand].kind);
        br.last_face = hit.face;
        br.depth = depth;
        if (report) br.steps.push_back(step(opt));
        const double w_out = br.ray.weight;
        if (!(w_out > 0.0))
          break;  // a target sample behind the surface: Balance::target holds
                  // it; no path, as with full splitting
        if (cut(w_out)) {
          b.cut += p0 * w_out;
          finish(PathEnd::Cut, kNoFace, p0 * w_out);
          break;
        }
        if (!roulette(br.ray.weight)) {  // killed: Balance::roulette holds it
          finish(PathEnd::Roulette, kNoFace, p0 * w_out);
          break;
        }
        continue;
      }
      // Full splitting: the branches in the order of the options, a scattered option as
      // scatter_rays samples of weight w TIS / n (ADR 0060, point 3), drawn in this order; then
      // pushed in reverse so that the first runs first.
      children.clear();
      killed.clear();
      dead.clear();
      for (const Option& opt : options) {
        if (!(opt.weight > 0.0)) continue;
        const std::uint32_t samples = opt.scattered ? o.scatter_rays : 1;
        for (std::uint32_t k = 0; k < samples; ++k) {
          Branch nb;
          if (opt.scattered) {
            nb.ray = scatter_sample(opt, opt.weight / samples);
            if (!(nb.ray.weight > 0.0)) continue;  // Balance::target holds it
          } else {
            nb.ray = results[opt.cand];
            nb.ray.weight = opt.weight;
          }
          // the roulette in the forward order of the draws; the cut comes first
          const double w_before = nb.ray.weight;
          const bool survives = cut(w_before) || roulette(nb.ray.weight);
          killed.push_back(survives ? 0.0 : p0 * w_before);
          dead.push_back(!survives);
          nb.mode = next_mode(cands[opt.cand].kind);
          nb.last_face = hit.face;
          nb.depth = depth;
          if (report) {
            nb.steps.reserve(br.steps.size() + 1);
            nb.steps = br.steps;
            nb.steps.push_back(step(opt));
          }
          children.push_back(std::move(nb));
        }
      }
      for (std::size_t i = children.size(); i-- > 0;) {
        Branch& nb = children[i];
        if (cut(nb.ray.weight)) {
          b.cut += p0 * nb.ray.weight;
          if (report)
            sink.partial.paths[source].add(PathEnd::Cut, kNoFace, nb.steps, p0 * nb.ray.weight, 1);
          continue;
        }
        if (dead[i]) {  // Balance::roulette holds it
          if (report)
            sink.partial.paths[source].add(PathEnd::Roulette, kNoFace, nb.steps, killed[i], 1);
          continue;
        }
        stack.push_back(std::move(nb));
      }
      break;
    }
  }
}

/// One input source: generated (Source) or an explicit list (RaySource).
struct Input {
  const Source* generated = nullptr;
  const RaySource* list = nullptr;
  std::vector<std::uint16_t> wavelengths;  ///< generated: the wavelengths in run order
  std::vector<double> ray_power;           ///< generated: Phi_lambda / M per wavelength slot
  std::uint64_t m = 0;                     ///< generated: start rays per wavelength
  std::uint64_t count = 0;                 ///< start rays in total
};

void check_options(const TraceOptions& options) {
  if (options.max_depth == 0) throw std::invalid_argument("nonseq::trace: max_depth must be > 0");
  if (!(std::isfinite(options.min_relative_power) && options.min_relative_power >= 0.0)) {
    throw std::invalid_argument("nonseq::trace: min_relative_power must be finite and >= 0");
  }
  if (!(options.report_min_share >= 0.0 && options.report_min_share <= 1.0)) {
    throw std::invalid_argument("nonseq::trace: report_min_share must be in [0, 1]");
  }
  if (options.scatter_rays == 0)
    throw std::invalid_argument("nonseq::trace: scatter_rays must be > 0");
  if (const std::optional<double>& t = options.roulette_threshold;
      t.has_value() && !(std::isfinite(*t) && *t > 0.0)) {
    throw std::invalid_argument("nonseq::trace: the roulette threshold must be finite and > 0");
  }
}

/// Boundaries of n pixels over [-half, half]: half (2 k - n) / n for k = 0 ... n; the quotient is
/// exactly -1 and 1 at the ends, so the ends are exactly -half and half.
std::vector<double> pixel_edges(double half, std::uint32_t n) {
  std::vector<double> edges;
  edges.reserve(std::size_t{n} + 1);
  for (std::uint32_t k = 0; k <= n; ++k) {
    edges.push_back(half * ((2.0 * k - static_cast<double>(n)) / n));
  }
  return edges;
}

/// The face table of the result (ADR 0057, Nachtrag PR 6).
std::vector<FaceInfo> face_table(const compile::CompiledSystem& system, const Scene& scene) {
  std::vector<FaceInfo> table;
  table.reserve(scene.faces().size());
  for (const Face& f : scene.faces()) {
    if (f.kind == FaceKind::Mesh) {
      // no system surface and no element (ADR 0061, point 7)
      table.push_back(
          {f.kind, kNoFace, {}, {}, 0, f.mesh, scene.surfaces()[f.surface].element_name});
      continue;
    }
    const CompiledSurface& s = system.surfaces()[f.system_surface];
    table.push_back({f.kind,
                     f.system_surface,
                     s.id.str(),
                     system.elements()[f.element].name,
                     f.segment,
                     kNoFace,
                     {}});
  }
  return table;
}

/// Checks the detectors (ADR 0057, point 7; Nachtrag PR 4, b) and returns the empty fields.
std::vector<DetectorField> prepare_detectors(const compile::CompiledSystem& system,
                                             const Scene& scene,
                                             std::span<const Detector> detectors,
                                             std::size_t wls) {
  std::vector<model::Diagnostic> errors;
  const auto report = [&](diagnostics::DiagnosticCode code, std::string location,
                          std::string message) {
    errors.push_back(
        {code.severity(), std::move(location), std::move(message), std::string(code.str())});
  };
  std::vector<DetectorField> fields;
  for (const Detector& detector : detectors) {
    DetectorField f;
    if (const auto* irr = std::get_if<IrradianceDetector>(&detector)) {
      if (irr->face >= scene.faces().size() ||
          scene.faces()[irr->face].kind != FaceKind::Detector) {
        throw std::invalid_argument("nonseq::trace: irradiance detector on a face of no Detector");
      }
      if (irr->nx == 0 || irr->ny == 0)
        throw std::invalid_argument("nonseq::trace: detector with 0 pixels");
      if (std::uint64_t{irr->nx} * irr->ny > kMaxDetectorCells)
        throw std::invalid_argument("nonseq::trace: detector with more than 2^24 pixels");
      const CompiledSurface& s = scene.surfaces()[scene.faces()[irr->face].surface];
      const std::string& loc = system.surfaces()[scene.faces()[irr->face].system_surface].location;
      const auto* rect =
          s.aperture ? std::get_if<model::RectangularAperture>(&*s.aperture) : nullptr;
      if (rect == nullptr) {
        report("nonseq.detector_aperture", loc + "/aperture",
               "an irradiance detector needs a rectangular aperture");
      }
      if (!std::holds_alternative<geom::Plane<double>>(s.shape)) {
        report("nonseq.detector_shape", loc + "/shape",
               "an irradiance detector needs a plane surface without terms");
      }
      f.kind = DetectorKind::Irradiance;
      f.rows = irr->ny;
      f.cols = irr->nx;
      if (rect != nullptr) {
        // A_pixel = (2 h_x / n_x)(2 h_y / n_y).
        f.cell_size = {(2.0 * rect->half_width_x.value / irr->nx) *
                       (2.0 * rect->half_width_y.value / irr->ny)};
        f.row_edges = pixel_edges(rect->half_width_y.value, irr->ny);
        f.col_edges = pixel_edges(rect->half_width_x.value, irr->nx);
      }
    } else {
      const auto& in = std::get<IntensityDetector>(detector);
      if (!(in.max_angle > 0.0 && in.max_angle <= std::numbers::pi))
        throw std::invalid_argument("nonseq::trace: intensity max_angle must be in (0, pi]");
      if (in.n_theta == 0 || in.n_phi == 0)
        throw std::invalid_argument("nonseq::trace: detector with 0 cells");
      if (std::uint64_t{in.n_theta} * in.n_phi > kMaxDetectorCells)
        throw std::invalid_argument("nonseq::trace: detector with more than 2^24 cells");
      if (!in.pose.rotation().allFinite())
        throw std::invalid_argument("nonseq::trace: intensity detector pose not finite");
      f.kind = DetectorKind::Intensity;
      f.rows = in.n_theta;
      f.cols = in.n_phi;
      for (std::uint32_t k = 0; k <= in.n_theta; ++k) {
        f.row_edges.push_back(in.max_angle * (static_cast<double>(k) / in.n_theta));
      }
      for (std::uint32_t k = 0; k <= in.n_phi; ++k) {
        f.col_edges.push_back(2.0 * std::numbers::pi * (static_cast<double>(k) / in.n_phi));
      }
      // Delta Omega = Delta phi (cos theta_1 - cos theta_2) (NBS TN 910-1, Eq. (A2-9)), as
      // 2 Delta phi sin((theta_2 - theta_1)/2) sin((theta_1 + theta_2)/2) against
      // cancellation (ADR 0057, point 7).
      const double dt = in.max_angle / in.n_theta;
      const double dp = 2.0 * std::numbers::pi / in.n_phi;
      for (std::uint32_t r = 0; r < in.n_theta; ++r) {
        const double t1 = r * dt;
        const double t2 = (r + 1) * dt;
        f.cell_size.push_back(2.0 * dp * std::sin(0.5 * (t2 - t1)) * std::sin(0.5 * (t1 + t2)));
      }
    }
    const std::size_t cells = wls * f.rows * f.cols;
    f.value.assign(cells, 0.0);
    f.hits.assign(cells, 0);
    f.weights.assign(cells, 0.0);
    fields.push_back(std::move(f));
  }
  if (!errors.empty()) throw SceneError(std::move(errors));
  return fields;
}

/// The report of one source from its merged table (ADR 0057, point 8; Nachtrag PR 4, d).
PathReport make_report(const PathTable& table, double source, double min_share) {
  PathReport rep;
  rep.source = source;
  std::vector<const PathTable::Entry*> entries;
  for (const PathTable::Entry& e : table.entries()) entries.push_back(&e);
  // By end point, then power descending, then the steps (a total order: deterministic).
  const auto step_key = [](const PathStep& st) {
    return std::tuple(st.face, static_cast<int>(st.kind), st.order, st.scattered, st.volume);
  };
  std::sort(entries.begin(), entries.end(), [&](const auto* a, const auto* b) {
    if (a->end != b->end) return a->end < b->end;
    if (a->face != b->face) return a->face < b->face;
    if (a->power != b->power) return a->power > b->power;
    return std::lexicographical_compare(
        a->steps.begin(), a->steps.end(), b->steps.begin(), b->steps.end(),
        [&](const PathStep& x, const PathStep& y) { return step_key(x) < step_key(y); });
  });
  for (const PathTable::Entry* e : entries) {
    if (rep.endpoints.empty() || rep.endpoints.back().end != e->end ||
        rep.endpoints.back().face != e->face) {
      rep.endpoints.push_back({e->end, e->face, 0.0, 0, {}});
    }
    PathEndpoint& ep = rep.endpoints.back();
    ep.power += e->power;
    ep.rays += e->rays;
    const double share = source > 0.0 ? e->power / source : 0.0;
    if (share >= min_share) ep.paths.push_back({e->steps, e->rays, e->power, share});
  }
  std::stable_sort(rep.endpoints.begin(), rep.endpoints.end(),
                   [](const PathEndpoint& a, const PathEndpoint& b) { return a.power > b.power; });
  return rep;
}

/// Blocks summed per wave: bounds the memory of the block results; the sums run in block order
/// for every wave size, so it does not change the result.
constexpr std::size_t kWave = 64;

NonseqResult run_trace(const compile::CompiledSystem& system,
                       const Scene& scene,
                       std::vector<Input> inputs,
                       std::span<const Detector> detectors,
                       const TraceOptions& options,
                       const trace::RunControl& control) {
  const std::size_t wls = system.wavelengths_um().size();
  const std::size_t faces = scene.faces().size();
  const std::size_t volumes = scene.volume_bodies().size();
  NonseqResult result;
  result.wavelengths_um = system.wavelengths_um();
  result.faces = face_table(system, scene);
  for (const VolumeBody& body : scene.volume_bodies()) result.volume_bodies.push_back(body.name);
  result.detectors = prepare_detectors(system, scene, detectors, wls);

  // At most 2^62 start rays in total, so that the offsets cannot overflow.
  constexpr std::uint64_t kMaxTotal = std::uint64_t{1} << 62;
  std::vector<std::uint64_t> offsets{0};
  for (const Input& in : inputs) {
    if (in.count > kMaxTotal - offsets.back())
      throw std::invalid_argument("nonseq::trace: more than 2^62 start rays in total");
    offsets.push_back(offsets.back() + in.count);
  }
  const std::uint64_t total = offsets.back();

  Run run{system, scene, options, wls, {}, {}, {}, {}, detectors, {}, {}, {}, {}, {}};
  for (const VolumeBody& body : scene.volume_bodies()) {
    run.volume.push_back(
        {body.scatter.mu_s, std::get<model::HenyeyGreenstein>(body.scatter.phase).g});
  }
  run.reversed.resize(system.coatings().size());
  for (std::size_t c = 0; c < system.coatings().size(); ++c) {
    for (const auto& layers : system.coatings()[c].layers) {
      run.reversed[c].emplace_back(layers.rbegin(), layers.rend());
    }
  }
  run.fresnel_twin.resize(faces);
  run.target.resize(faces);
  run.face_samplers.assign(faces, {nullptr, nullptr});
  for (std::size_t f = 0; f < faces; ++f) {
    const CompiledSurface& s = scene.surfaces()[scene.faces()[f].surface];
    if (s.scatter && s.scatter->target) {
      // The target sphere (ADR 0060, point 4): as given, or about the box of the faces of the
      // element (centre and half diagonal of the union of their global boxes).
      const model::SurfaceScatter& sc = *s.scatter;
      const model::ScatterTarget& tg = *sc.target;
      TargetAid aid;
      aid.q = sc.q.value_or(0.5);
      if (const auto* sphere = std::get_if<model::ScatterTargetSphere>(&tg)) {
        aid.centre = math::Vec3(sphere->centre[0], sphere->centre[1], sphere->centre[2]);
        aid.radius = sphere->radius;
      } else {
        const std::string& name = std::get<model::ScatterTargetElement>(tg).element;
        Aabb box;
        for (std::size_t g = 0; g < faces; ++g) {
          const Face& other = scene.faces()[g];
          if (other.kind != FaceKind::Mesh && system.elements()[other.element].name == name &&
              scene.bounds()[g].finite()) {
            box.lo = box.lo.cwiseMin(scene.bounds()[g].lo);
            box.hi = box.hi.cwiseMax(scene.bounds()[g].hi);
          }
        }
        if (!box.finite()) {
          throw std::invalid_argument("nonseq::trace: surface '" + s.id.str() + "': target '" +
                                      name + "' has no face with a finite box in the scene");
        }
        aid.centre = 0.5 * (box.lo + box.hi);
        aid.radius = 0.5 * (box.hi - box.lo).norm();
      }
      run.target[f] = aid;
    }
    // Samplers of the tables per system wavelength (ADR 0060, point 6).
    for (const compile::CompiledBsdf* table : {s.reflect_table.get(), s.transmit_table.get()}) {
      if (table == nullptr || run.samplers.contains(table)) continue;
      std::vector<BsdfSampler> per_wavelength;
      for (std::size_t w = 0; w < wls; ++w) per_wavelength.emplace_back(*table, w);
      run.samplers.emplace(table, std::move(per_wavelength));
    }
    if (s.scatter) {
      // a table model needs its compiled table (compile resolves it, scatter.table_unknown)
      const model::SurfaceScatter& sc = *s.scatter;
      const auto is_table = [](const std::optional<model::ScatterModel>& m) {
        return m.has_value() && std::holds_alternative<model::TableScatter>(m.value());
      };
      if ((is_table(sc.reflect) && !s.reflect_table) ||
          (is_table(sc.transmit) && !s.transmit_table)) {
        throw std::invalid_argument("nonseq::trace: surface '" + s.id.str() +
                                    "': a table model without its compiled table");
      }
    }
    run.face_samplers[f] = {s.reflect_table ? &run.samplers.at(s.reflect_table.get()) : nullptr,
                            s.transmit_table ? &run.samplers.at(s.transmit_table.get()) : nullptr};
    if (std::holds_alternative<model::IdealAntiReflection>(s.interaction) ||
        std::holds_alternative<model::IdealBeamSplitter>(s.interaction)) {
      CompiledSurface twin = s;
      twin.interaction = model::Fresnel{};
      run.fresnel_twin[f] = std::move(twin);
    }
  }
  run.irradiance_of_face.resize(faces);
  run.half_width.assign(detectors.size(), {0.0, 0.0});
  for (std::uint32_t d = 0; d < detectors.size(); ++d) {
    if (const auto* irr = std::get_if<IrradianceDetector>(&detectors[d])) {
      run.irradiance_of_face[irr->face].push_back(d);
      // prepare_detectors() checked the rectangular aperture.
      const CompiledSurface& s = scene.surfaces()[scene.faces()[irr->face].surface];
      if (s.aperture) {
        const auto& aperture = *s.aperture;
        const auto& rect = std::get<model::RectangularAperture>(aperture);
        run.half_width[d] = {rect.half_width_x.value, rect.half_width_y.value};
      }
    } else {
      run.intensity.push_back(d);
    }
  }

  const std::size_t blocks =
      static_cast<std::size_t>((total + kNonseqBlockSize - 1) / kNonseqBlockSize);
  trace::RunMonitor monitor(control, static_cast<std::size_t>(total), "nonsequential trace");
  std::vector<Partial> partials;
  const auto run_block = [&](std::size_t blk, Partial& p) {
    if (monitor.stop()) return;
    p.balance.assign(inputs.size() * wls, empty_balance(faces, volumes));
    if (options.path_report) p.paths.assign(inputs.size(), PathTable{});
    const std::uint64_t begin = blk * kNonseqBlockSize;
    const std::uint64_t end = std::min<std::uint64_t>(begin + kNonseqBlockSize, total);
    auto src = static_cast<std::size_t>(std::upper_bound(offsets.begin(), offsets.end(), begin) -
                                        offsets.begin() - 1);
    for (std::uint64_t g = begin; g < end; ++g) {
      while (g >= offsets[src + 1]) ++src;
      const Input& in = inputs[src];
      const std::uint64_t local = g - offsets[src];
      StartRay start;
      std::uint64_t index = local;
      if (in.generated != nullptr) {
        // Wavelength-major: every wavelength runs the same M start rays (Nachtrag PR 4, g).
        const auto slot = static_cast<std::size_t>(local / in.m);
        index = local % in.m;
        const SourceRay sr =
            source_ray(*in.generated, static_cast<std::uint32_t>(src), index, options.seed);
        start = {sr.position, sr.direction, in.ray_power[slot], in.wavelengths[slot]};
      } else {
        start = in.list->rays[static_cast<std::size_t>(local)];
      }
      Balance& bal = p.balance[src * wls + start.wavelength];
      bal.source += start.power;
      Sink sink{bal, p, static_cast<std::uint32_t>(src), index};
      trace_ray(run, start, sink);
      ++p.rays;
    }
    p.done = true;
    monitor.add(static_cast<std::size_t>(end - begin));
  };

  result.balance.assign(inputs.size() * wls, empty_balance(faces, volumes));
  std::vector<PathTable> tables(options.path_report ? inputs.size() : 0);
  for (std::size_t wave = 0; wave < blocks; wave += kWave) {
    const std::size_t n = std::min(kWave, blocks - wave);
    partials.assign(n, Partial{});
    oneapi::tbb::parallel_for(oneapi::tbb::blocked_range<std::size_t>(0, n, 1),
                              [&](const oneapi::tbb::blocked_range<std::size_t>& range) {
                                for (std::size_t k = range.begin(); k != range.end(); ++k) {
                                  run_block(wave + k, partials[k]);
                                }
                              });
    // Sum in block order (rule 7).
    for (const Partial& p : partials) {
      if (!p.done) continue;
      result.rays += p.rays;
      result.events += p.events;
      for (std::size_t k = 0; k < p.balance.size(); ++k) {
        Balance& r = result.balance[k];
        const Balance& q = p.balance[k];
        r.source += q.source;
        r.volume += q.volume;
        r.escaped += q.escaped;
        r.cut += q.cut;
        r.not_modelled += q.not_modelled;
        r.roulette += q.roulette;
        r.target += q.target;
        for (std::size_t f = 0; f < faces; ++f) {
          r.detected[f] += q.detected[f];
          r.absorbed[f] += q.absorbed[f];
          r.passed[f] += q.passed[f];
          r.scattered[f] += q.scattered[f];
        }
        for (std::size_t v = 0; v < volumes; ++v) r.volume_scattered[v] += q.volume_scattered[v];
      }
      for (const CellCount& c : p.cells) {
        DetectorField& f = result.detectors[c.detector];
        f.value[c.cell] += c.power;
        f.hits[c.cell] += 1;
        f.weights[c.cell] += c.weight;
      }
      result.hits.insert(result.hits.end(), p.hits.begin(), p.hits.end());
      for (std::size_t s = 0; s < p.paths.size(); ++s) {
        for (const PathTable::Entry& e : p.paths[s].entries()) {
          tables[s].add(e.end, e.face, e.steps, e.power, e.rays);
        }
      }
    }
    if (monitor.stop()) break;  // cancelled: no later block starts
  }
  try {
    monitor.finish();
  } catch (const trace::Cancelled&) {
    result.cancelled = true;
  }
  // Power sums to E = sum(Phi) / A_pixel and I = sum(Phi) / Delta Omega.
  for (std::size_t d = 0; d < detectors.size(); ++d) {
    DetectorField& f = result.detectors[d];
    const bool irradiance = std::holds_alternative<IrradianceDetector>(detectors[d]);
    for (std::size_t c = 0; c < f.value.size(); ++c) {
      f.value[c] /= irradiance ? f.cell_size[0] : f.cell_size[(c / f.cols) % f.rows];
    }
  }
  for (std::size_t s = 0; s < tables.size(); ++s) {
    double source = 0.0;
    for (std::size_t w = 0; w < wls; ++w) source += result.balance[s * wls + w].source;
    result.paths.push_back(make_report(tables[s], source, options.report_min_share));
  }
  return result;
}

}  // namespace

NonseqResult trace(const compile::CompiledSystem& system,
                   const Scene& scene,
                   std::span<const Source> sources,
                   std::span<const Detector> detectors,
                   const TraceOptions& options,
                   const trace::RunControl& control) {
  const std::size_t wls = system.wavelengths_um().size();
  if (sources.size() > 0xffff)
    throw std::invalid_argument("nonseq::trace: more than 65535 sources");
  check_options(options);
  const std::vector<double>& g = system.wavelength_weights();
  std::vector<Input> inputs;
  for (const Source& src : sources) {
    check_source(src, wls);
    Input in;
    in.generated = &src;
    if (src.wavelengths.empty()) {
      for (std::size_t w = 0; w < wls; ++w) in.wavelengths.push_back(static_cast<std::uint16_t>(w));
    } else {
      in.wavelengths = src.wavelengths;
    }
    double gsum = 0.0;
    for (const std::uint16_t w : in.wavelengths) gsum += g[w];
    if (!(gsum > 0.0))
      throw std::invalid_argument("nonseq::trace: the source wavelengths have weight 0");
    in.m = source_ray_count(src);
    // Phi_lambda / M with Phi_lambda = Phi g_lambda / sum(g) (Nachtrag PR 4, g).
    for (const std::uint16_t w : in.wavelengths) {
      in.ray_power.push_back(src.power * g[w] / gsum / static_cast<double>(in.m));
    }
    in.count = in.m * in.wavelengths.size();
    inputs.push_back(std::move(in));
  }
  return run_trace(system, scene, std::move(inputs), detectors, options, control);
}

NonseqResult trace(const compile::CompiledSystem& system,
                   const Scene& scene,
                   std::span<const RaySource> sources,
                   std::span<const Detector> detectors,
                   const TraceOptions& options,
                   const trace::RunControl& control) {
  const std::size_t wls = system.wavelengths_um().size();
  if (sources.size() > 0xffff)
    throw std::invalid_argument("nonseq::trace: more than 65535 sources");
  check_options(options);
  std::vector<Input> inputs;
  for (const RaySource& src : sources) {
    for (const StartRay& r : src.rays) {
      if (r.wavelength >= wls)
        throw std::invalid_argument("nonseq::trace: wavelength out of range");
      if (!(std::isfinite(r.power) && r.power >= 0.0)) {
        throw std::invalid_argument("nonseq::trace: power negative or not finite");
      }
      if (!r.direction.allFinite() || !(r.direction.norm() > 0.0) || !r.position.allFinite()) {
        throw std::invalid_argument("nonseq::trace: direction zero, or ray not finite");
      }
    }
    Input in;
    in.list = &src;
    in.count = src.rays.size();
    inputs.push_back(std::move(in));
  }
  return run_trace(system, scene, std::move(inputs), detectors, options, control);
}

std::optional<model::Path> to_sequential_path(const compile::CompiledSystem& system,
                                              const Scene& scene,
                                              const PathEndpoint& end,
                                              const RayPath& path,
                                              std::string name) {
  model::Path out;
  out.name = std::move(name);
  const auto surface_of = [&](std::uint32_t f) -> std::optional<model::SurfaceId> {
    const Face& face = scene.faces().at(f);
    if (face.kind == FaceKind::Mantle || face.kind == FaceKind::Shoulder ||
        face.kind == FaceKind::Mesh) {
      return std::nullopt;  // no sequential path over a mesh (ADR 0061, point 7)
    }
    return system.surfaces()[face.system_surface].id;
  };
  for (const PathStep& st : path.steps) {
    // no sequential event scatters (ADR 0060, point 7; ADR 0062, point 3)
    if (st.scattered || st.volume) return std::nullopt;
    const auto id = surface_of(st.face);
    if (!id) return std::nullopt;
    out.events.push_back({*id, st.kind, st.order});
  }
  if (end.end == PathEnd::Detected) {
    const auto id = surface_of(end.face);
    if (!id) return std::nullopt;
    out.events.push_back({*id, model::EventKind::Transmit, 0});
  }
  return out;
}

NonseqResult trace(const compile::CompiledSystem& system,
                   const Scene& scene,
                   std::span<const RaySource> sources,
                   const TraceOptions& options,
                   const trace::RunControl& control) {
  return trace(system, scene, sources, std::span<const Detector>{}, options, control);
}

}  // namespace rtt::nonseq
