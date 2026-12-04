#pragma once

/// @file bsdf.hpp
/// Tabulated BSDFs from JSON catalogue files and the BsdfLibrary that resolves the references
/// "CATALOG:NAME" of the scattering model `table` (ADR 0060, point 6; #459 PR 5). The library
/// lives next to the coating catalogues, so that rtt-compile needs no new dependency.
///
/// A catalogue file (schema/raytatouille-bsdf.schema.json, format "raytatouille-bsdf"):
///
///     {
///       "format": "raytatouille-bsdf", "schema_version": "0.1.0", "catalog": "DEMO",
///       "bsdfs": [
///         {"name": "GROUND", "description": "...",
///          "theta_i_deg": [0, 30, 60, 85], "wavelengths_um": [0.5, 0.6],
///          "cells": 64, "theta_s_max_deg": 90,
///          "bsdf": {"dtype": "float64", "shape": [4, 2, 64, 64], "values": [...]},
///          "standard_error": {...}, "specular": {...}, "provenance": {...}}
///       ]
///     }
///
/// Axes and units:
/// - theta_i_deg: angles of incidence in degree, ascending, in [0, 90); phi_i_deg (optional, for
///   anisotropic roughness): azimuths of incidence in degree, ascending, in [0, 360). Without
///   phi_i the table is isotropic, and its +alpha axis lies in the plane of incidence (along the
///   tangential part of the specular direction, decision 9 on #459); with phi_i alpha and beta
///   are the local axes of the surface and phi_i the azimuth of the specular direction in them.
/// - wavelengths_um: vacuum wavelengths in um, ascending, > 0.
/// - cells: n cells per axis of an equidistant grid over [-1, 1]^2 in the direction cosines
///   (alpha, beta) of the scattered direction (Krywonos 2011, Eq. (14)); cell (r, c) covers
///   alpha in [-1 + 2c/n, -1 + 2(c+1)/n] and beta in [-1 + 2r/n, -1 + 2(r+1)/n]. A cell value
///   holds for the part of the cell inside the circle of radius sin(theta_s_max) (the cone of
///   validity, theta_s_max_deg in (0, 90]); outside it the BSDF is 0.
/// - bsdf: the diffuse BSDF in 1/sr (BSDF = ARS / cos theta_s, Schroeder 2011, Sec. 2.2) as an
///   array {dtype "float64", shape, values in C order} as in the result format (ADR 0023): shape
///   [n_phi, n_theta, n_wavelengths, n, n], without phi_i [n_theta, n_wavelengths, n, n]; values
///   finite and >= 0.
/// - standard_error (optional): the standard error of each cell, same shape, >= 0.
/// - specular (optional): the measured specular fraction per incidence and wavelength, shape
///   [n_phi, n_theta, n_wavelengths] or [n_theta, n_wavelengths], in [0, 1].
/// - provenance (optional): solver, version, realizations, sigma_um, correlation_length_um,
///   material.
/// - Strict parser as for system files (ADR 0008).

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace rtt::coating {

/// Value of "format" in a BSDF catalogue.
inline constexpr std::string_view kBsdfCatalogFormat = "raytatouille-bsdf";
/// Version of the BSDF catalogue format read by this library (start version as ADR 0019).
inline constexpr std::string_view kBsdfCatalogSchemaVersion = "0.1.0";
/// Largest number of cells per axis.
inline constexpr std::uint32_t kMaxBsdfCells = 1024;

/// Where a table comes from (all optional).
struct BsdfProvenance {
  std::string solver;                           ///< e.g. "SpeckleBem"
  std::string version;                          ///< version of the solver
  std::optional<std::uint64_t> realizations;    ///< number N of surface realizations
  std::optional<double> sigma_um;               ///< rms roughness, um
  std::optional<double> correlation_length_um;  ///< um
  std::string material;                         ///< free text
  bool operator==(const BsdfProvenance&) const = default;
};

/// One tabulated BSDF (see the file description above for axes, units and layout).
struct BsdfTable {
  std::string name;                    ///< name within the catalogue
  std::string description;             ///< free text, may be empty
  std::vector<double> theta_i_deg;     ///< ascending, in [0, 90), at least one
  std::vector<double> phi_i_deg;       ///< ascending, in [0, 360); empty: isotropic
  std::vector<double> wavelengths_um;  ///< ascending, > 0, at least one
  std::uint32_t cells = 0;             ///< n per axis, 1 ... kMaxBsdfCells
  double theta_s_max_deg = 90.0;       ///< in (0, 90]
  /// 1/sr, C order [phi][theta][wavelength][row = beta][column = alpha], max(1, n_phi) n_theta
  /// n_wavelengths n^2 values.
  std::vector<double> bsdf;
  std::vector<double> standard_error;  ///< 1/sr, same layout, or empty
  std::vector<double> specular;        ///< [phi][theta][wavelength], in [0, 1], or empty
  BsdfProvenance provenance;
  bool operator==(const BsdfTable&) const = default;

  /// Number of azimuths, 1 for an isotropic table.
  [[nodiscard]] std::size_t phi_count() const noexcept {
    return phi_i_deg.empty() ? 1 : phi_i_deg.size();
  }
};

/// Contents of one catalogue file.
struct BsdfCatalog {
  std::string name;  ///< catalogue name, the prefix of references
  std::vector<BsdfTable> bsdfs;
};

/// Error in a BSDF catalogue. what() names the file and the JSON pointer.
class BsdfCatalogError : public std::runtime_error {
 public:
  BsdfCatalogError(std::string file, std::string pointer, const std::string& message);
  [[nodiscard]] const std::string& file() const noexcept { return file_; }
  /// JSON pointer to the offending value; empty for the whole file (I/O, syntax).
  [[nodiscard]] const std::string& pointer() const noexcept { return pointer_; }

 private:
  std::string file_;
  std::string pointer_;
};

/// A reference that the BsdfLibrary cannot resolve.
class UnknownBsdf : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/// Checks a table built in code like the parser does.
/// @throws std::invalid_argument naming the rule that is broken
void check_bsdf_table(const BsdfTable& table);

/// Parses a catalogue from JSON text.
/// @throws BsdfCatalogError for syntax errors, unknown or missing keys, wrong types, a wrong
///         format or schema version, empty, duplicate or ':'-containing names, and every rule of
///         check_bsdf_table (with the pointer of the value)
[[nodiscard]] BsdfCatalog parse_bsdf_catalog(std::string_view json_text,
                                             const std::string& file = "");

/// Reads a catalogue file.
/// @throws BsdfCatalogError as parse_bsdf_catalog(), or if the file cannot be read
[[nodiscard]] BsdfCatalog load_bsdf_catalog(const std::filesystem::path& file);

/// Resolves references "CATALOG:NAME" to tables. Thread-safe.
class BsdfLibrary {
 public:
  BsdfLibrary() = default;

  /// Registers the tables of a catalogue built in code, checked like a parsed file.
  /// @throws std::invalid_argument for a bad catalogue name, a catalogue already registered, a
  ///         duplicate table name or a table that check_bsdf_table rejects; nothing is added then
  void add(const BsdfCatalog& catalog);

  /// Loads catalogue files: a .json file, or the *.json files of a directory (case-insensitive,
  /// not recursive) in sorted order. All or nothing.
  /// @throws BsdfCatalogError for a malformed file
  /// @throws std::invalid_argument if the path has no .json file or a catalogue name is already
  ///         registered (also twice in one directory)
  void add_catalog(const std::filesystem::path& path);

  /// The table for a reference, never null; kept alive independently of the library.
  /// @throws UnknownBsdf if the reference is malformed or unknown
  [[nodiscard]] std::shared_ptr<const BsdfTable> resolve(std::string_view reference) const;

  /// The table for a reference, or null if it is unknown.
  [[nodiscard]] std::shared_ptr<const BsdfTable> find(std::string_view reference) const;

 private:
  mutable std::mutex mutex_;
  std::set<std::string, std::less<>> catalogs_;
  std::map<std::string, std::shared_ptr<const BsdfTable>, std::less<>> tables_;
};

}  // namespace rtt::coating
