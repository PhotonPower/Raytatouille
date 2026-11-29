#pragma once

// Reader for the reference files of Fieldtracing (ADR 0059, point 9): tests/reference/field/
// *.result.json, envelope and encoding of the result format (ADR 0023), type FieldReference.
// Test support only; not part of the library.
//
// Encoding (ADR 0023): an array is {"dtype", "shape", "values"} with the values flat in C order;
// complex values are [re, im]; NaN and +-inf in floating-point arrays are the strings "NaN",
// "Infinity", "-Infinity"; a non-finite scalar is {"float": ...}, a complex scalar
// {"complex": [re, im]}.

#include <complex>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace rtt::field::test {

/// Element type of an encoded array.
enum class Dtype : std::uint8_t { Float64, Complex128, Int64 };

/// A decoded array. Exactly one of the value vectors is filled, according to `dtype`.
struct Array {
  Dtype dtype = Dtype::Float64;
  std::vector<std::size_t> shape;
  std::vector<double> real;                   ///< float64
  std::vector<std::complex<double>> complex;  ///< complex128
  std::vector<std::int64_t> integer;          ///< int64

  /// Number of elements (product of the shape; 1 for shape []).
  [[nodiscard]] std::size_t size() const noexcept;
};

/// Tolerance of a comparison; a missing bound is empty.
struct Tolerance {
  std::optional<double> rel;
  std::optional<double> abs;
};

/// Error in a reference file, with the JSON pointer of the offending value.
class ReferenceError : public std::runtime_error {
 public:
  ReferenceError(const std::string& pointer, const std::string& message)
      : std::runtime_error((pointer.empty() ? std::string("/") : pointer) + ": " + message) {}
};

/// One reference case. Sections stay JSON; arrays are decoded on demand with `decode_array`.
struct FieldReference {
  std::string schema_version;
  std::string case_name;  ///< "case", the stem of the file
  std::string description;
  std::string source;
  nlohmann::json parameters;
  nlohmann::json inputs;
  nlohmann::json expected;
  nlohmann::json reference;  ///< null or an object
  Tolerance tolerance;
  Tolerance reference_tolerance;
};

/// True if `j` is meant as an encoded array: an object with the reserved key "dtype".
[[nodiscard]] bool is_array(const nlohmann::json& j);

/// Decodes an encoded array.
/// @throws ReferenceError with `pointer` for an unknown dtype, a bad shape, a value count other
///         than the product of the shape, or a value of the wrong kind
[[nodiscard]] Array decode_array(const nlohmann::json& j, const std::string& pointer);

/// Decodes a float scalar: a JSON number or {"float": number | "NaN" | "Infinity" | "-Infinity"}.
/// @throws ReferenceError otherwise
[[nodiscard]] double decode_float(const nlohmann::json& j, const std::string& pointer);

/// Decodes a complex scalar {"complex": [re, im]}; re and im as float elements.
/// @throws ReferenceError otherwise
[[nodiscard]] std::complex<double> decode_complex(const nlohmann::json& j,
                                                  const std::string& pointer);

/// Parses the text of a reference file (strict parser of rtt-json, ADR 0020).
/// @throws ReferenceError for a wrong envelope (format, type, schema_version 0.1.x), a missing or
///         mistyped key of "data", or a parse error
[[nodiscard]] FieldReference parse_field_reference(std::string_view text);

/// Reads and parses a reference file.
/// @throws ReferenceError as parse_field_reference, or if the file cannot be read
[[nodiscard]] FieldReference load_field_reference(const std::filesystem::path& file);

}  // namespace rtt::field::test
