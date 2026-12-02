#pragma once

/// @file rays.hpp
/// Field amplitudes from traced rays (ADR 0059, points 2 and 7; #467; Fieldtracing
/// `fieldtracing.rtt_bridge` and its ADR 0004).
///
/// Raytatouille traces with a power-normalised polarization ray-tracing matrix P and a weight
/// (ADR 0021): every interface contributes sqrt(c) T_q on the transverse plane, with the field
/// transmission operator T_q = t_s s s^T + t_p p_out p_in^T (Convention A) and the power factor
/// c = n_2 cos theta_t / (n_1 cos theta_i) (Byrnes, arXiv:1603.02720v5, Eqs. (6), (21), (22), real
/// indices). Flux conservation n |U|^2 cos gamma dA along a ray tube then gives the field on
/// planes over any sequence of interfaces (Fieldtracing ADR 0004; the factors sqrt(n_1 / n_2) per
/// interface telescope to sqrt(n_in / n_out)):
///
///     U_out = sqrt(s n_in cos gamma_in / (n_out cos gamma_out |J|)) exp(-i pi mu / 2) P_T U_in,
///
/// P_T = (I - k k^T) P, s = weight / (||P_T||_F^2 / 2) the polarization-independent power factor,
/// gamma the angle between ray and plane normal, J = dA_out / dA_in the area ratio of the ray
/// tube and mu the Maslov index (mesh.hpp; the phase factor and the counting rule are derived in
/// docs/quellen.md from the stationary phase, Stamnes, PHYS 261 Part 2, Eq. (0.8.12), and the
/// leading term of the Rayleigh-Sommerfeld kernel, BSc Optics Eq. (6.13)). Only for interfaces
/// between non-absorbing media (c_s = c_p); volume absorption is allowed, it is part of s.
///
/// Units as everywhere: lengths in mm, wavelengths in µm, phases in rad, wave numbers in 1/mm,
/// global coordinates with the optical axis +z; refractive indices absolute (Ciddor air).

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "rtt/compile/compiled_system.hpp"
#include "rtt/field/mesh.hpp"
#include "rtt/field/types.hpp"
#include "rtt/math/types.hpp"
#include "rtt/model/validate.hpp"
#include "rtt/trace/ray_batch.hpp"
#include "rtt/trace/sources.hpp"

namespace rtt::field {

/// P_T = (I - k k^T) P: the accumulated P restricted to the transverse plane of the final
/// direction (ADR 0021; equal to P - k k_0^T because P k_0 = k).
/// @param prt power-normalised P of a ray, global coordinates
/// @param direction_out final unit direction k of the ray
/// @return P_T, dimensionless
[[nodiscard]] math::CMat3 transverse_prt(const math::CMat3& prt,
                                         const math::Vec3& direction_out) noexcept;

/// s = weight / (||P_T||_F^2 / 2), the polarization-independent power factor of a ray (volume
/// absorption, absorbers, diffraction efficiency; <= 1), dimensionless. 0 if P_T = 0 (blocked).
/// @param prt power-normalised P of the ray
/// @param weight weight of the ray (power of an unpolarized unit source, ADR 0021)
/// @param direction_out final unit direction of the ray
[[nodiscard]] double absorption_factor(const math::CMat3& prt,
                                       double weight,
                                       const math::Vec3& direction_out) noexcept;

/// Ray data of the field operator of one ray. Directions are unit vectors in global coordinates.
struct FieldOperatorInput {
  math::CMat3 prt = math::CMat3::Identity();       ///< power-normalised P (RayBatch::prt_matrix)
  double weight = 1.0;                             ///< weight of the ray (ADR 0021)
  math::Vec3 direction_in = math::Vec3::UnitZ();   ///< unit direction at the input plane
  math::Vec3 direction_out = math::Vec3::UnitZ();  ///< unit direction at the output plane
  double n_in = 1.0;   ///< absolute refractive index of the input medium
  double n_out = 1.0;  ///< absolute refractive index of the output medium
  /// J = dA_out / dA_in of the ray tube on the two planes, dimensionless; the sign is ignored.
  double area_ratio = 1.0;
  /// Maslov index mu, the caustics between the planes (mesh_jacobian); only mu mod 4 counts.
  int maslov = 0;
  math::Vec3 normal_in = math::Vec3::UnitZ();   ///< unit normal of the input plane
  math::Vec3 normal_out = math::Vec3::UnitZ();  ///< unit normal of the output plane
};

/// Field amplitude operator M with U_out = M U_in on the two planes (Fieldtracing ADR 0004):
/// M = sqrt(s n_in cos gamma_in / (n_out cos gamma_out |J|)) exp(-i pi mu / 2) P_T, with
/// cos gamma = |k . normal|. The phase factor is exact: 1, -i, -1, i for mu mod 4 = 0, 1, 2, 3.
/// For a transverse input U_in (perpendicular to direction_in) the output is transverse to
/// direction_out. Dimensionless. J = 0 (a caustic) gives non-finite entries.
/// @throws std::invalid_argument if n_in or n_out is not finite and > 0, or area_ratio is NaN
[[nodiscard]] math::CMat3 field_operator(const FieldOperatorInput& ray);

/// Options of `field_from_rays`.
struct RayFieldOptions {
  double wavelength_um = 0.0;  ///< vacuum wavelength of the rays in µm
  double n_in = 1.0;           ///< absolute refractive index of object space
  double n_out = 1.0;          ///< absolute refractive index of image space
  double z_plane = 0.0;        ///< global z of the output plane in mm
  /// Polarization of the input wave; projected perpendicular to its direction and normalised.
  CVec3 jones = CVec3(1.0, 0.0, 0.0);
  double amplitude_in = 1.0;  ///< field amplitude of the input wave (same unit as the output)
  MeshOptions mesh;           ///< mesh of the start points in the input wavefront plane
};

/// Field from rays: one sample per ray, and the mesh of the rays that arrived.
struct RayField {
  /// Field on the plane z = z_plane in the space domain, one sample per ray in batch order.
  /// Rays that did not arrive have NaN columns and the status of their loss.
  GridlessField field;
  /// Indices of the rays that arrived (in increasing order); entry j of `jacobian` belongs to
  /// ray meshed[j].
  std::vector<std::size_t> meshed;
  /// Jacobian of the ray map from the input wavefront plane to the output plane over the rays
  /// that arrived (mesh_jacobian).
  CloudJacobian jacobian;
  /// Diagnostics of `trace_field`: field.maslov_mirrors (location /paths/i) if the path has a
  /// Reflect event (decision on #467). Empty from `field_from_rays`, which does not know the path.
  std::vector<model::Diagnostic> warnings;
};

/// Field on the plane z = z_plane from the rays of a plane input wave (Fieldtracing
/// `rtt_bridge.field_from_rays`; paper, sections 1.3 and 3.4).
///
/// The rays start on the input wavefront, a plane perpendicular to the common start direction
/// k_0 through the start points, with OPL zero there (Raytatouille's start rays of a field at
/// infinity) and field U_in = amplitude_in * jones. Each ray that arrived is extended in a
/// straight line in image space (index n_out) to z_plane, also backwards:
/// - point: landing point (x, y) on the plane, mm;
/// - phase psi = k_0 (OPL + n_out t), k_0 = 2 pi / lambda_vac, t the extension in mm;
/// - gradient grad psi = k_0 n_out (k_x, k_y), 1/mm;
/// - amplitude U = M U_in with `field_operator`, J and mu from `mesh_jacobian` of the start
///   points in coordinates of the wavefront plane (basis e_1 = x projected, or y if the
///   direction is within 0.9 of x; e_2 = k_0 x e_1);
/// - Hessian (d grad psi / d rho_1) (d rho_2 / d rho_1)^-1, both fitted on the mesh, 1/mm².
///
/// The Maslov index counts the negative eigenvalues of the map through the whole system. It is
/// wrong for a path with mirrors that flip or turn the image by 180 degrees without a caustic
/// (three fold mirrors, K mirror, Pechan prism) and for two line foci of the same direction (only
/// mu mod 2 per eigenvalue is seen); docs/quellen.md, row "Maslov-Index und Phasenfaktor".
///
/// Status of a ray that arrived: Ok, Caustic (flag of mesh_jacobian; the values are kept) or
/// MeshUndetermined (the fit leaves J open; amplitude and Hessian NaN). A ray that did not
/// arrive gets NaN columns and the status (maintainer's decision on #467): OutsideStop for
/// Vignetted, Absorbed and for weight 0 (the light is blocked), TotalReflection for Tir,
/// Evanescent for Evanescent, RayLost for Missed, NoConvergence, EventImpossible and for a ray
/// parallel to the plane. A ray arrived if its status is Alive, its weight is > 0 and it reaches
/// the plane.
/// @param start the rays before the trace (positions on the input wavefront, directions k_0)
/// @param end the same rays after the trace (any surface in image space)
/// @param options wavelength, indices, plane, polarization and mesh options
/// @return field with refractive_index n_out and wavelength_um of the options
/// @throws std::invalid_argument if the batches differ in size, the wavelength or an index is
///         not finite and > 0, z_plane or amplitude_in is not finite, the start directions of the
///         rays that arrived differ by more than 1e-9 (not a plane wave), jones has no part
///         perpendicular to k_0 (below 1e-12 |jones|), or as `mesh_jacobian` (e.g. fewer than 3
///         rays arrived)
[[nodiscard]] RayField field_from_rays(const trace::RayBatch& start,
                                       const trace::RayBatch& end,
                                       const RayFieldOptions& options);

/// Options of `trace_field_from`.
struct PathFieldOptions {
  MeshOptions mesh;  ///< mesh of the start points in the input plane
};

/// Field on the plane z = z_out from a field on the plane z = z_in traced as rays along `path`
/// (#473, paper eq. system_chain; decision on #473: the rest of the system is a second path of
/// the model, traced by trace::SequentialTracer). Every usable sample (status Ok or Caustic,
/// finite columns) becomes a ray at (x, y, z_in) with the direction (grad psi / k, k_z > 0), k =
/// k_0 n the wave number of the field; it is traced at the system wavelength of the field and
/// extended to z_out like `field_from_rays`. The output sample has the phase psi_in + k_0 (OPL +
/// n_out t), the gradient from the final direction and the amplitude M U_in with the field
/// operator M of `field_operator` (normal_in = +z, J and mu from `mesh_jacobian` of the start
/// points on z = z_in, so the input field carries the Maslov phases before it). Statuses of the
/// output: as `field_from_rays`; a sample that cannot start a ray keeps its status (RayLost for an
/// Ok sample with a non-finite point, phase, gradient or amplitude; the Hessian is not needed), a
/// sample with |grad psi| >= k gets Evanescent, and a Caustic sample stays Caustic. As in
/// `field_from_rays` the rays are extended to z_out also backwards (a virtual field if z_out lies
/// before the last surface). U_in should be transverse to its ray; a longitudinal part is removed
/// by P_T at the end.
///
/// Every path of rtt-compile starts in the medium of object space: the field must lie in that
/// medium (its refractive index must equal the real part of the one before the first event of
/// the path, relative 1e-12).
/// @param field cloud in the space domain on the plane z = z_in (mm, rad, 1/mm, 1/mm²)
/// @param z_in global z of the input plane in mm
/// @param system compiled system
/// @param path path with the events from z_in on
/// @param z_out global z of the output plane in mm
/// @param options mesh options
/// @return field with the refractive index after the last event of the path
/// @throws std::invalid_argument if the field is not valid or not in the space domain, z_in or
///         z_out is not finite, the path has no events, the wavelength of the field is not a
///         system wavelength, its refractive index differs from the medium in which the path
///         starts, or as `mesh_jacobian` (e.g. fewer than 3 rays arrived); std::out_of_range for a
///         path that does not belong to the system
[[nodiscard]] RayField trace_field_from(const GridlessField& field,
                                        double z_in,
                                        const compile::CompiledSystem& system,
                                        compile::PathId path,
                                        double z_out,
                                        const PathFieldOptions& options = {});

/// Options of `trace_field`.
struct TraceFieldOptions {
  std::uint16_t field = 0;     ///< index into CompiledSystem::fields().points
  std::optional<CVec3> jones;  ///< input polarization; x projected perpendicular to k_0 if empty
  MeshOptions mesh;            ///< as RayFieldOptions::mesh
};

/// Traces the rays of `sampling` for one field at the reference wavelength along `path`
/// (trace::make_rays with real aiming, trace::SequentialTracer) and returns
/// `field_from_rays` on the plane z = z_plane, with the absolute object and image indices of
/// paraxial::first_order and amplitude 1 (Fieldtracing `rtt_bridge.trace_field`). The field must
/// be at infinity (a plane input wave). A path with a Reflect event gets the warning
/// field.maslov_mirrors: the Maslov count takes a reflection without caustic (an image flip or a
/// turn by 180 degrees) for a caustic, so the absolute phase of the field may be wrong by a
/// constant factor -i, -1 or i; intensities are right (decision on #467).
/// @param system compiled system
/// @param path path to trace
/// @param sampling pupil sampling, e.g. trace::GridPupil or trace::HexapolarPupil
/// @param z_plane global z of the output plane in mm
/// @param options field index, polarization and mesh options
/// @throws as trace::make_rays, trace::SequentialTracer::trace, paraxial::first_order (e.g.
///         paraxial::ParaxialError for a path that is not rotationally symmetric) and
///         `field_from_rays`
[[nodiscard]] RayField trace_field(const compile::CompiledSystem& system,
                                   compile::PathId path,
                                   const trace::PupilSampling& sampling,
                                   double z_plane,
                                   const TraceFieldOptions& options = {});

/// Options of `debye_psf`.
struct DebyePsfOptions {
  int rings = 40;              ///< rings of trace::HexapolarPupil (rim included), >= 1
  std::size_t n = 128;         ///< samples across the k-disc (DebyeOptions::n)
  std::size_t pad = 4;         ///< zero-padding factor (DebyeOptions::pad)
  std::optional<CVec3> jones;  ///< input polarization, as TraceFieldOptions::jones
  MeshOptions mesh;            ///< as TraceFieldOptions::mesh
};

/// Vector PSF of the axial field by the Debye integral (ADR 0059, point 7; Fieldtracing
/// `rtt_bridge.debye_psf`).
struct DebyePsf {
  /// Field in the image plane z = z_image (global), centred on the axis, space domain, n pad
  /// samples per axis, the constant phase k f included (DebyeField::field).
  GriddedField field;
  /// Strehl ratio: sum_c |E_c|^2 at the centre of the grid divided by the same for the same cloud
  /// with the exact spherical phase (aberration removed, same amplitudes); dimensionless.
  double strehl = 0.0;
  double z_image = 0.0;         ///< global z of the image plane: the chief ray on the image surface
  double exit_z = 0.0;          ///< global z of the exit plane, as given
  double sin_max = 0.0;         ///< a / sqrt(a^2 + f^2), a the largest radius of a used sample
  double fresnel_number = 0.0;  ///< DebyeField::fresnel_number
  /// field.maslov_mirrors (from `trace_field`) and field.debye_small_fresnel (location
  /// /paths/i).
  std::vector<model::Diagnostic> warnings;
};

/// Vector PSF of field 0 at the reference wavelength (Fieldtracing `rtt_bridge.debye_psf`):
/// `trace_field` with trace::HexapolarPupil(rings) gives the field on the exit plane z = exit_z in
/// image space, and `debye` integrates it onto the image plane at the distance f = z_image -
/// exit_z, with the reference sphere centred on the axis there. The image plane is where the chief
/// ray (trace::SinglePupilPoint, real aiming) meets the image surface. The Strehl ratio divides by
/// the same integral over the same samples with the phase replaced by the exact sphere. The
/// reference sphere lies on the axis, so the result is meaningful for an axial field only.
/// @param system compiled system; field 0 must be at infinity (as `trace_field`)
/// @param path path to trace
/// @param exit_z global z of the exit plane in image space, mm; before the image plane
/// @param options rings, sampling of the Debye integral, polarization and mesh options
/// @throws std::invalid_argument if rings < 1, exit_z is not finite, the chief ray does not
///         arrive, z_image - exit_z is not > 0 (also for an image space that runs towards -z,
///         e.g. behind a single mirror), or as `trace_field` and `debye`
[[nodiscard]] DebyePsf debye_psf(const compile::CompiledSystem& system,
                                 compile::PathId path,
                                 double exit_z,
                                 const DebyePsfOptions& options = {});

}  // namespace rtt::field
