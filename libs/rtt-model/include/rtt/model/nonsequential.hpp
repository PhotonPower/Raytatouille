#pragma once

/// @file nonsequential.hpp
/// Section "nonsequential" of the file (schema 0.14, ADR 0057, point 9; decisions 13 and 14 on
/// #450): sources, detectors and options of the non-sequential tracer. Pure data; rtt-nonseq
/// turns it into its sources, detectors and scene options. Sequential paths and analyses ignore
/// the section.
///
/// Conventions: lengths in mm, angles in degree (suffix _deg), power in W. A pose is local ->
/// frame of `relative_to` (the global frame without it), with the formula of model::Pose; its
/// numbers are plain values, no Params (validate: nonsequential.pose_param).

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "rtt/model/element.hpp"
#include "rtt/model/ids.hpp"
#include "rtt/model/pose.hpp"
#include "rtt/model/surface.hpp"

namespace rtt::model {

/// Largest number of cells of one detector (n_x n_y or n_theta n_phi), 2^24, e.g. 4096 x 4096
/// pixels (ADR 0057, Nachtrag PR 5, i; validate: nonsequential.bins_invalid).
inline constexpr std::uint64_t kMaxDetectorCells = std::uint64_t{1} << 24U;

/// How a ray continues at a hit with several branches (ADR 0057, point 4).
enum class NonseqSplitting : std::uint8_t {
  MonteCarlo,  ///< one branch, chosen by its weight (the default)
  Full,        ///< every branch with weight > 0
};

/// How the start rays of a source sample their unit square (ADR 0057, point 6).
enum class SourceSampling : std::uint8_t {
  Random,  ///< Philox-4x32-10 with the seed of the section (the default)
  Grid,    ///< cell centres of a regular grid
};

/// Emitting disc about the local origin in the plane z = 0 (file: {"type": "circular"}).
struct SourceCircle {
  double radius = 0.0;  ///< mm, finite and > 0
  bool operator==(const SourceCircle&) const = default;
};

/// Emitting rectangle |x| <= half_width_x, |y| <= half_width_y in the plane z = 0 (file:
/// {"type": "rectangular"}).
struct SourceRectangle {
  double half_width_x = 0.0;  ///< mm, finite and > 0
  double half_width_y = 0.0;  ///< mm, finite and > 0
  bool operator==(const SourceRectangle&) const = default;
};

/// Shape of an extended source, written like an aperture (decision 13 on #450).
using SourceShape = std::variant<SourceCircle, SourceRectangle>;

/// Kind of a source (file key "kind", ADR 0057, point 6).
enum class SourceKind : std::uint8_t {
  /// Point at the local origin, directions uniform in the cone theta <= max_angle_deg (default
  /// 180) about the local +z axis.
  Point,
  /// Direction along the local +z axis, positions uniform over the shape.
  Collimated,
  /// Positions uniform over the shape, directions cosine-weighted about the local +z axis up to
  /// theta <= max_angle_deg (default 90).
  Lambert,
};

/// A source (ADR 0057, point 6).
struct NonseqSource {
  std::string name;  ///< not empty, unique among the sources
  SourceKind kind = SourceKind::Point;
  /// Local source coordinates -> frame of `relative_to`; plain numbers, reference Absolute.
  Pose pose;
  /// JSON pointer of a node of the tree (e.g. "/root/children/0"), whose global frame the pose
  /// is relative to (ADR 0057, point 6); none: the global frame.
  std::optional<std::string> relative_to;
  /// Collimated and Lambert: required; Point: none (validate: nonsequential.shape_invalid).
  std::optional<SourceShape> shape;
  /// Point: (0, 180], none = 180; Lambert: (0, 90], none = 90; Collimated: none
  /// (validate: nonsequential.angle_invalid).
  std::optional<double> max_angle_deg;
  double power = 0.0;      ///< W, finite and > 0
  std::uint64_t rays = 0;  ///< start rays per wavelength, in [1, 2^40]
  SourceSampling sampling = SourceSampling::Random;
  /// Indices of System::wavelengths, distinct; empty: all.
  std::vector<std::uint16_t> wavelengths;
  bool operator==(const NonseqSource&) const = default;
};

/// Irradiance detector on the surface of a Detector element with a rectangular aperture
/// (ADR 0057, point 7; file: "kind": "irradiance").
struct IrradianceDetectorSpec {
  std::string name;  ///< not empty, unique among the detectors
  SurfaceId surface;
  /// n_x, n_y along local x and y, each > 0, n_x n_y <= kMaxDetectorCells.
  std::array<std::uint32_t, 2> pixels{1, 1};
  /// Counts and lets the ray pass instead of absorbing it (decision 10 on #450).
  bool transparent = false;
  bool operator==(const IrradianceDetectorSpec&) const = default;
};

/// Polar intensity detector in the far field (ADR 0057, point 7; file: "kind": "intensity"):
/// theta from the local +z axis of the pose, phi from its local +x axis.
struct IntensityDetectorSpec {
  std::string name;  ///< not empty, unique among the detectors
  Pose pose;         ///< only the rotation counts; plain numbers, reference Absolute
  std::optional<std::string> relative_to;  ///< as NonseqSource::relative_to
  double theta_max_deg = 90.0;             ///< degree, in (0, 180]
  /// n_theta, n_phi, each > 0, n_theta n_phi <= kMaxDetectorCells.
  std::array<std::uint32_t, 2> bins{1, 1};
  bool operator==(const IntensityDetectorSpec&) const = default;
};

using NonseqDetector = std::variant<IrradianceDetectorSpec, IntensityDetectorSpec>;

/// Interaction of the generated mantle of a body (ADR 0057, point 2).
enum class RimInteraction : std::uint8_t {
  Fresnel,  ///< the default
  Absorber,
};

/// Henyey-Greenstein phase function (file: {"type": "henyey_greenstein", "g": ...}; ADR 0062,
/// point 1). Density of cos(theta) with theta the deflection angle between the old and the new
/// direction: p(cos theta) = (1 - g^2) / (2 (1 + g^2 - 2 g cos theta)^(3/2)), [MCML] Eq. (3.18).
struct HenyeyGreenstein {
  /// Mean cosine <cos theta>, dimensionless, in (-1, 1); g > 0 scatters forward, g = 0
  /// isotropically (validate: nonsequential.volume_scatter_invalid).
  double g = 0.0;
  bool operator==(const HenyeyGreenstein&) const = default;
};

/// Phase function of the volume scattering; more alternatives (tabulated, Mie) may follow
/// (ADR 0062, point 1).
using VolumePhase = std::variant<HenyeyGreenstein>;

/// Scattering in the volume of a body (schema 0.18, ADR 0062, point 1). The free path is drawn
/// from mu_s alone, the direction from the phase function; absorption stays with the complex
/// index of the material. Only the non-sequential tracer sees it.
struct VolumeScatter {
  /// Scattering coefficient in 1/mm, finite and > 0, the same for all wavelengths
  /// (validate: nonsequential.volume_scatter_invalid).
  double mu_s = 0.0;
  VolumePhase phase = HenyeyGreenstein{};
  bool operator==(const VolumeScatter&) const = default;
};

/// Options of one body: a Lens or Plate element by name.
struct NonseqBody {
  std::string element;
  RimInteraction rim = RimInteraction::Fresnel;
  /// Scattering in the volume of the body, in all its segments alike (ADR 0062, point 1); none:
  /// the body does not scatter in its volume. Not for a crystal body.
  std::optional<VolumeScatter> volume_scatter{};  // NOLINT(readability-redundant-member-init)
  bool operator==(const NonseqBody&) const = default;
};

/// Options of one Stop element by name.
struct NonseqStop {
  std::string element;
  double screen_scale = 2.0;  ///< outer size of the screen / aperture size, finite and > 1
  bool operator==(const NonseqStop&) const = default;
};

/// Largest number of triangles of one mesh, 2^21 (ADR 0061, point 2; validate:
/// nonsequential.mesh_size).
inline constexpr std::size_t kMaxNonseqMeshTriangles = std::size_t{1} << 21U;

/// A closed triangle mesh body of the non-sequential tracer (schema 0.17, ADR 0061, point 2):
/// its material inside, the environment outside. Only the non-sequential tracer sees it;
/// sequential paths, paraxial optics, layout and analyses ignore it (ADR 0061, point 4).
struct NonseqMesh {
  std::string name;  ///< not empty, unique among the meshes
  /// Local mesh coordinates -> frame of `relative_to`; plain numbers, reference Absolute; no
  /// tolerances (ADR 0061, point 2).
  Pose pose;
  std::optional<std::string> relative_to;  ///< as NonseqSource::relative_to
  /// Material reference as for elements (e.g. "SCHOTT:N-BK7"); required for Fresnel and
  /// CoatingRef, without effect for Absorber and IdealMirror.
  std::optional<std::string> material;
  /// A uniaxial crystal written as the material object of an element (ADR 0026); always an
  /// error (validate: nonsequential.mesh_crystal, ADR 0061, point 2, decision on #460).
  std::optional<CrystalMaterial> crystal{};  // NOLINT(readability-redundant-member-init)
  /// Fresnel (the default), Absorber, IdealMirror or CoatingRef (ADR 0061, point 2; file form as
  /// at a surface, decision on #460).
  Interaction interaction = Fresnel{};
  /// Surface scattering as at a surface (ADR 0060; decision on #460).
  std::optional<SurfaceScatter> scatter{};  // NOLINT(readability-redundant-member-init)
  /// Scattering in the volume of the mesh (schema 0.18, ADR 0062, point 1); none: off.
  std::optional<VolumeScatter> volume_scatter{};  // NOLINT(readability-redundant-member-init)
  /// Vertices x0, y0, z0, x1, ... in mm in the local frame; the length is a multiple of 3.
  std::vector<double> nodes;
  /// Triangles i0, j0, k0, i1, ... as 0-based vertex indices, counter-clockwise seen from
  /// outside; the length is a multiple of 3, at most 3 kMaxNonseqMeshTriangles entries.
  std::vector<std::uint32_t> triangles;
  bool operator==(const NonseqMesh&) const = default;
};

/// The section "nonsequential" (ADR 0057, point 9).
struct Nonsequential {
  NonseqSplitting splitting = NonseqSplitting::MonteCarlo;
  std::uint64_t seed = 0;            ///< in [0, 2^53 - 1] for the file
  std::uint32_t max_depth = 64;      ///< > 0
  double min_relative_power = 1e-6;  ///< finite and >= 0
  double report_min_share = 1e-4;    ///< in [0, 1]
  /// Samples per scattered branch with splitting "full" (ADR 0060, point 3), > 0.
  std::uint32_t scatter_rays = 1;
  /// Russian roulette below this weight, relative to the start weight like min_relative_power
  /// (ADR 0060, point 5); none: off. Dimensionless, finite and > 0.
  std::optional<double> roulette_threshold{};  // NOLINT(readability-redundant-member-init)
  std::vector<NonseqSource> sources;
  std::vector<NonseqDetector> detectors;
  std::vector<NonseqBody> bodies;  ///< at most one entry per element
  std::vector<NonseqStop> stops;   ///< at most one entry per element
  std::vector<NonseqMesh> meshes;  ///< triangle mesh bodies (schema 0.17, ADR 0061)
  bool operator==(const Nonsequential&) const = default;
};

}  // namespace rtt::model
