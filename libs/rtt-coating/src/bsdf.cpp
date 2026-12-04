#include "rtt/coating/bsdf.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rtt/json/strict.hpp"

namespace rtt::coating {
namespace {

using Json = nlohmann::json;

std::string at(const std::string& base, std::size_t i) {
  return base + "/" + std::to_string(i);
}

/// The first rule of the format a table breaks: (pointer relative to the table, message).
std::optional<std::pair<std::string, std::string>> table_problem(const BsdfTable& t) {
  using P = std::pair<std::string, std::string>;
  if (t.name.empty() || t.name.find(':') != std::string::npos)
    return P{"/name", "the name must not be empty or contain ':'"};
  const auto ascending = [](const std::vector<double>& v, double lo, double hi,
                            bool hi_open) -> std::optional<std::size_t> {
    for (std::size_t k = 0; k < v.size(); ++k) {
      const double x = v[k];
      if (!std::isfinite(x) || x < lo || x > hi || (hi_open && x == hi)) return k;
      if (k > 0 && !(x > v[k - 1])) return k;
    }
    return std::nullopt;
  };
  if (t.theta_i_deg.empty()) return P{"/theta_i_deg", "at least one angle of incidence"};
  if (const auto k = ascending(t.theta_i_deg, 0.0, 90.0, true))
    return P{at("/theta_i_deg", *k), "angles ascending in [0, 90) degree"};
  if (const auto k = ascending(t.phi_i_deg, 0.0, 360.0, true))
    return P{at("/phi_i_deg", *k), "azimuths ascending in [0, 360) degree"};
  if (t.wavelengths_um.empty()) return P{"/wavelengths_um", "at least one wavelength"};
  for (std::size_t k = 0; k < t.wavelengths_um.size(); ++k) {
    if (!(std::isfinite(t.wavelengths_um[k]) && t.wavelengths_um[k] > 0.0) ||
        (k > 0 && !(t.wavelengths_um[k] > t.wavelengths_um[k - 1]))) {
      return P{at("/wavelengths_um", k), "wavelengths ascending, finite and > 0 um"};
    }
  }
  if (t.cells == 0 || t.cells > kMaxBsdfCells)
    return P{"/cells", "cells must be in [1, " + std::to_string(kMaxBsdfCells) + "]"};
  if (!(std::isfinite(t.theta_s_max_deg) && t.theta_s_max_deg > 0.0 && t.theta_s_max_deg <= 90.0))
    return P{"/theta_s_max_deg", "theta_s_max_deg must be in (0, 90]"};
  const std::size_t incidences = t.phi_count() * t.theta_i_deg.size() * t.wavelengths_um.size();
  const std::size_t values = incidences * t.cells * t.cells;
  if (t.bsdf.size() != values)
    return P{"/bsdf/values", "expected " + std::to_string(values) + " values"};
  for (std::size_t k = 0; k < t.bsdf.size(); ++k) {
    if (!(std::isfinite(t.bsdf[k]) && t.bsdf[k] >= 0.0))
      return P{at("/bsdf/values", k), "a BSDF value must be finite and >= 0"};
  }
  if (!t.standard_error.empty()) {
    if (t.standard_error.size() != values)
      return P{"/standard_error/values", "expected " + std::to_string(values) + " values"};
    for (std::size_t k = 0; k < values; ++k) {
      if (!(std::isfinite(t.standard_error[k]) && t.standard_error[k] >= 0.0))
        return P{at("/standard_error/values", k), "a standard error must be finite and >= 0"};
    }
  }
  if (!t.specular.empty()) {
    if (t.specular.size() != incidences)
      return P{"/specular/values", "expected " + std::to_string(incidences) + " values"};
    for (std::size_t k = 0; k < incidences; ++k) {
      if (!(std::isfinite(t.specular[k]) && t.specular[k] >= 0.0 && t.specular[k] <= 1.0))
        return P{at("/specular/values", k), "a specular fraction must be in [0, 1]"};
    }
  }
  const BsdfProvenance& p = t.provenance;
  if (p.sigma_um && !(std::isfinite(*p.sigma_um) && *p.sigma_um >= 0.0))
    return P{"/provenance/sigma_um", "expected a finite number >= 0"};
  if (p.correlation_length_um &&
      !(std::isfinite(*p.correlation_length_um) && *p.correlation_length_um >= 0.0))
    return P{"/provenance/correlation_length_um", "expected a finite number >= 0"};
  return std::nullopt;
}

/// Strict reader of one catalogue (ADR 0008).
class Reader {
 public:
  explicit Reader(std::string file) : file_(std::move(file)) {}

  [[noreturn]] void fail(const std::string& pointer, const std::string& message) const {
    throw BsdfCatalogError(file_, pointer, message);
  }

  void object(const Json& j,
              const std::string& pointer,
              std::initializer_list<std::string_view> allowed) const {
    if (!j.is_object()) fail(pointer, "expected an object");
    for (const auto& item : j.items()) {
      if (std::find(allowed.begin(), allowed.end(), item.key()) == allowed.end()) {
        fail(pointer + "/" + rtt::json::pointer_token(item.key()),
             "unknown key '" + item.key() + "'");
      }
    }
  }

  [[nodiscard]] const Json& required(const Json& j,
                                     const std::string& pointer,
                                     const std::string& key) const {
    const auto it = j.find(key);
    if (it == j.end()) fail(pointer, "missing key '" + key + "'");
    return *it;
  }

  [[nodiscard]] std::string string(const Json& j, const std::string& pointer) const {
    if (!j.is_string()) fail(pointer, "expected a string");
    return j.get<std::string>();
  }

  [[nodiscard]] std::string name(const Json& j, const std::string& pointer) const {
    std::string text = string(j, pointer);
    if (text.empty()) fail(pointer, "empty name");
    if (text.find(':') != std::string::npos) {
      fail(pointer, "'" + text + "' contains ':' (references are CATALOG:NAME)");
    }
    return text;
  }

  [[nodiscard]] double number(const Json& j, const std::string& pointer) const {
    if (!j.is_number()) fail(pointer, "expected a number");
    return j.get<double>();
  }

  [[nodiscard]] std::vector<double> numbers(const Json& j, const std::string& pointer) const {
    if (!j.is_array()) fail(pointer, "expected an array");
    std::vector<double> out;
    out.reserve(j.size());
    for (std::size_t k = 0; k < j.size(); ++k) out.push_back(number(j[k], at(pointer, k)));
    return out;
  }

  /// An array {dtype "float64", shape, values} whose shape must equal `shape`.
  [[nodiscard]] std::vector<double> array(const Json& j,
                                          const std::string& pointer,
                                          const std::vector<std::size_t>& shape) const {
    object(j, pointer, {"dtype", "shape", "values"});
    if (string(required(j, pointer, "dtype"), pointer + "/dtype") != "float64") {
      fail(pointer + "/dtype", "expected 'float64'");
    }
    const Json& s = required(j, pointer, "shape");
    if (!s.is_array()) fail(pointer + "/shape", "expected an array");
    std::vector<std::size_t> got;
    for (std::size_t k = 0; k < s.size(); ++k) {
      if (!s[k].is_number_unsigned()) fail(at(pointer + "/shape", k), "expected a count");
      got.push_back(s[k].get<std::size_t>());
    }
    if (got != shape) {
      std::string text = "expected the shape [";
      for (std::size_t k = 0; k < shape.size(); ++k)
        text += (k ? ", " : "") + std::to_string(shape[k]);
      fail(pointer + "/shape", text + "]");
    }
    return numbers(required(j, pointer, "values"), pointer + "/values");
  }

 private:
  std::string file_;
};

BsdfProvenance read_provenance(const Reader& r, const Json& j, const std::string& pointer) {
  r.object(j, pointer,
           {"solver", "version", "realizations", "sigma_um", "correlation_length_um", "material"});
  BsdfProvenance p;
  if (j.contains("solver")) p.solver = r.string(j.at("solver"), pointer + "/solver");
  if (j.contains("version")) p.version = r.string(j.at("version"), pointer + "/version");
  if (j.contains("material")) p.material = r.string(j.at("material"), pointer + "/material");
  if (j.contains("realizations")) {
    if (!j.at("realizations").is_number_unsigned())
      r.fail(pointer + "/realizations", "expected a count");
    p.realizations = j.at("realizations").get<std::uint64_t>();
  }
  if (j.contains("sigma_um")) p.sigma_um = r.number(j.at("sigma_um"), pointer + "/sigma_um");
  if (j.contains("correlation_length_um")) {
    p.correlation_length_um =
        r.number(j.at("correlation_length_um"), pointer + "/correlation_length_um");
  }
  return p;
}

BsdfTable read_table(const Reader& r, const Json& j, const std::string& pointer) {
  r.object(j, pointer,
           {"name", "description", "theta_i_deg", "phi_i_deg", "wavelengths_um", "cells",
            "theta_s_max_deg", "bsdf", "standard_error", "specular", "provenance"});
  BsdfTable t;
  t.name = r.name(r.required(j, pointer, "name"), pointer + "/name");
  if (j.contains("description"))
    t.description = r.string(j.at("description"), pointer + "/description");
  t.theta_i_deg = r.numbers(r.required(j, pointer, "theta_i_deg"), pointer + "/theta_i_deg");
  if (j.contains("phi_i_deg")) {
    t.phi_i_deg = r.numbers(j.at("phi_i_deg"), pointer + "/phi_i_deg");
    if (t.phi_i_deg.empty()) r.fail(pointer + "/phi_i_deg", "at least one azimuth if given");
  }
  t.wavelengths_um =
      r.numbers(r.required(j, pointer, "wavelengths_um"), pointer + "/wavelengths_um");
  const Json& cells = r.required(j, pointer, "cells");
  if (!cells.is_number_unsigned() || cells.get<std::uint64_t>() == 0 ||
      cells.get<std::uint64_t>() > kMaxBsdfCells) {
    r.fail(pointer + "/cells", "cells must be in [1, " + std::to_string(kMaxBsdfCells) + "]");
  }
  t.cells = cells.get<std::uint32_t>();
  if (j.contains("theta_s_max_deg"))
    t.theta_s_max_deg = r.number(j.at("theta_s_max_deg"), pointer + "/theta_s_max_deg");
  // Shapes: [n_phi,] n_theta, n_wavelengths (, n, n).
  std::vector<std::size_t> incidence;
  if (!t.phi_i_deg.empty()) incidence.push_back(t.phi_i_deg.size());
  incidence.push_back(t.theta_i_deg.size());
  incidence.push_back(t.wavelengths_um.size());
  std::vector<std::size_t> full = incidence;
  full.push_back(t.cells);
  full.push_back(t.cells);
  t.bsdf = r.array(r.required(j, pointer, "bsdf"), pointer + "/bsdf", full);
  if (j.contains("standard_error"))
    t.standard_error = r.array(j.at("standard_error"), pointer + "/standard_error", full);
  if (j.contains("specular"))
    t.specular = r.array(j.at("specular"), pointer + "/specular", incidence);
  if (j.contains("provenance"))
    t.provenance = read_provenance(r, j.at("provenance"), pointer + "/provenance");
  if (const auto problem = table_problem(t)) r.fail(pointer + problem->first, problem->second);
  return t;
}

void check_catalog(const BsdfCatalog& catalog) {
  const auto bad = [&](const std::string& message) {
    throw std::invalid_argument("BsdfLibrary: catalog '" + catalog.name + "': " + message);
  };
  if (catalog.name.empty() || catalog.name.find(':') != std::string::npos)
    bad("the catalog name must not be empty or contain ':'");
  std::set<std::string, std::less<>> names;
  for (const BsdfTable& t : catalog.bsdfs) {
    if (!names.insert(t.name).second) bad("table '" + t.name + "': duplicate name");
    try {
      check_bsdf_table(t);
    } catch (const std::invalid_argument& e) {
      bad(e.what());
    }
  }
}

}  // namespace

BsdfCatalogError::BsdfCatalogError(std::string file,
                                   std::string pointer,
                                   const std::string& message)
    : std::runtime_error((file.empty() ? std::string("BSDF catalog") : file) + ": " +
                         (pointer.empty() ? std::string("/") : pointer) + ": " + message),
      file_(std::move(file)),
      pointer_(std::move(pointer)) {}

void check_bsdf_table(const BsdfTable& table) {
  if (const auto problem = table_problem(table)) {
    throw std::invalid_argument("table '" + table.name + "': " + problem->first + ": " +
                                problem->second);
  }
}

BsdfCatalog parse_bsdf_catalog(std::string_view json_text, const std::string& file) {
  const Reader r(file);
  Json j;
  try {
    j = rtt::json::parse_strict(json_text);
  } catch (const rtt::json::StrictParseError& e) {
    r.fail(e.pointer(), e.message());
  }
  r.object(j, "", {"format", "schema_version", "catalog", "bsdfs"});
  if (r.string(r.required(j, "", "format"), "/format") != kBsdfCatalogFormat) {
    r.fail("/format", "expected '" + std::string(kBsdfCatalogFormat) + "'");
  }
  if (r.string(r.required(j, "", "schema_version"), "/schema_version") !=
      kBsdfCatalogSchemaVersion) {
    r.fail("/schema_version",
           "unsupported version, this library reads " + std::string(kBsdfCatalogSchemaVersion));
  }
  BsdfCatalog catalog;
  catalog.name = r.name(r.required(j, "", "catalog"), "/catalog");
  const Json& tables = r.required(j, "", "bsdfs");
  if (!tables.is_array()) r.fail("/bsdfs", "expected an array");
  for (std::size_t i = 0; i < tables.size(); ++i) {
    BsdfTable t = read_table(r, tables[i], at("/bsdfs", i));
    for (const BsdfTable& other : catalog.bsdfs) {
      if (other.name == t.name)
        r.fail(at("/bsdfs", i) + "/name", "duplicate table name '" + t.name + "'");
    }
    catalog.bsdfs.push_back(std::move(t));
  }
  return catalog;
}

BsdfCatalog load_bsdf_catalog(const std::filesystem::path& file) {
  const std::ifstream in(file, std::ios::binary);
  if (!in) throw BsdfCatalogError(file.string(), "", "cannot open the file");
  std::ostringstream text;
  text << in.rdbuf();
  return parse_bsdf_catalog(text.str(), file.string());
}

void BsdfLibrary::add(const BsdfCatalog& catalog) {
  check_catalog(catalog);
  const std::scoped_lock lock(mutex_);
  if (catalogs_.contains(catalog.name)) {
    throw std::invalid_argument("BsdfLibrary::add: catalog " + catalog.name + " is already loaded");
  }
  catalogs_.insert(catalog.name);
  for (const BsdfTable& t : catalog.bsdfs) {
    tables_.emplace(catalog.name + ":" + t.name, std::make_shared<const BsdfTable>(t));
  }
}

void BsdfLibrary::add_catalog(const std::filesystem::path& path) {
  namespace fs = std::filesystem;
  std::vector<fs::path> files;
  if (fs::is_directory(path)) {
    for (const auto& entry : fs::directory_iterator(path)) {
      std::string ext = entry.path().extension().string();
      for (char& c : ext) c = static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
      if (entry.is_regular_file() && ext == ".json") files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
      throw std::invalid_argument("BsdfLibrary::add_catalog: no .json file in " + path.string());
    }
  } else {
    files.push_back(path);
  }
  std::vector<BsdfCatalog> catalogs;
  for (const fs::path& file : files) {
    BsdfCatalog catalog = load_bsdf_catalog(file);
    for (const BsdfCatalog& other : catalogs) {
      if (other.name == catalog.name) {
        throw std::invalid_argument("BsdfLibrary::add_catalog: catalog " + catalog.name +
                                    " is defined twice (" + file.string() + ")");
      }
    }
    catalogs.push_back(std::move(catalog));
  }
  const std::scoped_lock lock(mutex_);
  for (const BsdfCatalog& catalog : catalogs) {
    if (catalogs_.contains(catalog.name)) {
      throw std::invalid_argument("BsdfLibrary::add_catalog: catalog " + catalog.name +
                                  " is already loaded");
    }
  }
  for (const BsdfCatalog& catalog : catalogs) {
    catalogs_.insert(catalog.name);
    for (const BsdfTable& t : catalog.bsdfs) {
      tables_.emplace(catalog.name + ":" + t.name, std::make_shared<const BsdfTable>(t));
    }
  }
}

std::shared_ptr<const BsdfTable> BsdfLibrary::find(std::string_view reference) const {
  const std::scoped_lock lock(mutex_);
  const auto it = tables_.find(reference);
  return it == tables_.end() ? nullptr : it->second;
}

std::shared_ptr<const BsdfTable> BsdfLibrary::resolve(std::string_view reference) const {
  if (auto t = find(reference)) return t;
  const std::string text = "unknown BSDF reference '" + std::string(reference) + "': ";
  const auto colon = reference.find(':');
  if (colon == std::string_view::npos) throw UnknownBsdf(text + "expected CATALOG:NAME");
  const std::string_view catalog = reference.substr(0, colon);
  const std::scoped_lock lock(mutex_);
  if (catalogs_.contains(catalog)) {
    throw UnknownBsdf(text + "table '" + std::string(reference.substr(colon + 1)) +
                      "' not found in catalog " + std::string(catalog));
  }
  throw UnknownBsdf(text + "catalog " + std::string(catalog) +
                    " not loaded (use BsdfLibrary::add_catalog)");
}

}  // namespace rtt::coating
