#pragma once

/// @file types.hpp
/// Common types of rtt-field (ADR 0059, point 3; API sketch of Fieldtracing,
/// `rtt/field/types.hpp`).
///
/// A field is held in the hybrid form U exp(i psi): a smooth residual field U (three complex
/// components) and an analytic phase psi (ADR 0059, point 4). Units as everywhere in Raytatouille:
/// lengths in mm, wavelengths in µm, angles and phases in rad, wave numbers in 1/mm. Coordinates
/// are lateral (x, y) in a plane z = const; in the frequency domain the same slots hold the
/// transverse wave vector (k_x, k_y) in 1/mm. The frame of the plane is set by the building
/// block that produces the field.

#include <Eigen/Core>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rtt::field {

using Complex = std::complex<double>;        ///< Complex amplitude.
using Vec2 = Eigen::Vector2d;                ///< Lateral point (mm) or transverse k (1/mm).
using Mat2 = Eigen::Matrix2d;                ///< 2x2 real matrix (Hessian, lattice, carrier).
using CVec3 = Eigen::Matrix<Complex, 3, 1>;  ///< Field vector (E_x, E_y, E_z).

/// Domain of the lateral coordinates of a field.
enum class Domain : std::uint8_t {
  Space,      ///< points in mm, gradient in 1/mm, Hessian in 1/mm²
  Frequency,  ///< points in 1/mm (transverse k), gradient in mm, Hessian in mm²
};

/// Status of one sample (ADR 0009: no exceptions in loops; ADR 0059, point 5).
enum class SampleStatus : std::uint8_t {
  Ok = 0,            ///< valid sample
  Evanescent,        ///< no propagating wave for this transverse k
  Caustic,           ///< |J| below the threshold or a sign change of the Jacobian
  MeshUndetermined,  ///< the mesh determines no Jacobian at the sample
  TotalReflection,   ///< total internal reflection at an interface
  OutsideStop,       ///< the ray was vignetted or the sample lies outside the stop
  /// the ray was lost by the trace (missed a surface, no convergence, impossible event; #467)
  RayLost,
};

/// Hybrid field U exp(i psi) on a point cloud, structure of arrays (ADR 0005; ADR 0059, point 3).
/// Every column has one entry per sample; `validate` checks the sizes.
struct GridlessField {
  std::vector<Vec2> points;          ///< sample positions: mm (Space) or 1/mm (Frequency)
  std::vector<double> phase;         ///< psi in rad
  std::vector<Vec2> gradient;        ///< grad psi: 1/mm (Space) or mm (Frequency)
  std::vector<Mat2> hessian;         ///< Hessian of psi: 1/mm² (Space) or mm² (Frequency)
  std::vector<CVec3> amplitude;      ///< residual field U, transverse to the local wave vector
  std::vector<SampleStatus> status;  ///< status of each sample
  double wavelength_um = 0.0;        ///< vacuum wavelength in µm
  double refractive_index = 1.0;     ///< absolute index of the medium (Ciddor air as elsewhere)
  Domain domain = Domain::Space;     ///< meaning of the lateral coordinates

  /// Number of samples (the size of `points`).
  [[nodiscard]] std::size_t size() const noexcept { return points.size(); }
};

/// Field on an n x n lattice with an analytic carrier phase: sample (r, c) lies at p = L u, u the
/// point (c, r) of the centred grid with step `step` (defined with the Fourier building blocks,
/// #465), and the physical field is values exp(i/2 p^T C p) (ADR 0059, point 3).
struct GriddedField {
  /// Step of u: mm (Space) or 1/mm (Frequency) for L = I; with a lattice, the unit of p divided
  /// by the unit of L.
  double step = 0.0;
  std::size_t n = 0;              ///< samples per axis
  std::vector<CVec3> values;      ///< n * n samples, row-major (rows y, columns x)
  Mat2 curvature = Mat2::Zero();  ///< carrier C: 1/mm² (Space) or mm² (Frequency)
  /// Lattice map L from u to p: dimensionless for a plain grid; after an SFT, which produces the
  /// lattice k = C rho', it carries the unit of C (1/mm²).
  Mat2 lattice = Mat2::Identity();
  double wavelength_um = 0.0;     ///< vacuum wavelength in µm
  double refractive_index = 1.0;  ///< absolute index of the medium
  Domain domain = Domain::Space;  ///< meaning of the lateral coordinates
};

/// Checks a gridless field at the API boundary (ADR 0009).
/// @throws std::invalid_argument if a column differs in size from `points`, the wavelength is
///         not finite and > 0, or the refractive index is not finite and > 0
void validate(const GridlessField& field);

/// Checks a gridded field at the API boundary (ADR 0009).
/// @throws std::invalid_argument if n is 0, values.size() != n * n, the step is not finite and
///         > 0, the lattice is singular or not finite, the curvature is not finite or not
///         symmetric within 8 u max|C_ij| (only the symmetric part enters p^T C p; the tolerance
///         admits rounding from fits and products), or the wavelength or refractive index is not
///         finite and > 0
void validate(const GriddedField& field);

}  // namespace rtt::field
