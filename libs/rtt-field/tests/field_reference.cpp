#include "field_reference.hpp"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <utility>

#include "rtt/json/strict.hpp"

namespace rtt::field::test {

using Json = nlohmann::json;

std::size_t Array::size() const noexcept {
  std::size_t n = 1;
  for (const std::size_t s : shape) n *= s;
  return n;
}

namespace {

// A float64 element: a number or one of the strings for non-finite values (ADR 0023).
double element(const Json& v, const std::string& pointer) {
  if (v.is_number()) return v.get<double>();
  if (v.is_string()) {
    const auto& s = v.get_ref<const std::string&>();
    if (s == "NaN") return std::numeric_limits<double>::quiet_NaN();
    if (s == "Infinity") return std::numeric_limits<double>::infinity();
    if (s == "-Infinity") return -std::numeric_limits<double>::infinity();
  }
  throw ReferenceError(pointer, "expected a number, \"NaN\", \"Infinity\" or \"-Infinity\"");
}

const Json& member(const Json& object, const char* key, const std::string& pointer) {
  const auto it = object.find(key);
  if (it == object.end()) throw ReferenceError(pointer, std::string("missing key \"") + key + "\"");
  return *it;
}

std::string text(const Json& object, const char* key, const std::string& pointer) {
  const Json& v = member(object, key, pointer);
  if (!v.is_string()) throw ReferenceError(pointer + "/" + key, "expected a string");
  return v.get<std::string>();
}

Json object_or_null(const Json& object, const char* key, const std::string& pointer) {
  const Json& v = member(object, key, pointer);
  if (!v.is_object() && !v.is_null()) {
    throw ReferenceError(pointer + "/" + key, "expected an object or null");
  }
  return v;
}

Tolerance tolerance(const Json& object, const char* key, const std::string& pointer) {
  const std::string p = pointer + "/" + key;
  const Json& v = member(object, key, pointer);
  if (!v.is_object()) throw ReferenceError(p, "expected an object");
  Tolerance t;
  if (const auto it = v.find("rel"); it != v.end()) t.rel = decode_float(*it, p + "/rel");
  if (const auto it = v.find("abs"); it != v.end()) t.abs = decode_float(*it, p + "/abs");
  return t;
}

}  // namespace

bool is_array(const Json& j) {
  // "dtype" is reserved for arrays (ADR 0023): an object with it is an array, and decode_array
  // rejects it if the other keys do not fit.
  return j.is_object() && j.contains("dtype");
}

Array decode_array(const Json& j, const std::string& pointer) {
  if (!j.is_object() || j.size() != 3 || !j.contains("dtype") || !j.contains("shape") ||
      !j.contains("values")) {
    throw ReferenceError(pointer, "expected {\"dtype\", \"shape\", \"values\"}");
  }
  Array a;
  const Json& dtype = j.at("dtype");
  if (dtype == "float64") {
    a.dtype = Dtype::Float64;
  } else if (dtype == "complex128") {
    a.dtype = Dtype::Complex128;
  } else if (dtype == "int64") {
    a.dtype = Dtype::Int64;
  } else {
    throw ReferenceError(pointer + "/dtype", "unknown dtype");
  }
  const Json& shape = j.at("shape");
  if (!shape.is_array()) throw ReferenceError(pointer + "/shape", "expected an array");
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (!shape[i].is_number_unsigned()) {
      throw ReferenceError(pointer + "/shape/" + std::to_string(i), "expected a count >= 0");
    }
    a.shape.push_back(shape[i].get<std::size_t>());
  }
  const Json& values = j.at("values");
  const std::string vp = pointer + "/values";
  if (!values.is_array()) throw ReferenceError(vp, "expected an array");
  if (values.size() != a.size()) {
    throw ReferenceError(vp, "expected " + std::to_string(a.size()) +
                                 " values (product of the "
                                 "shape), found " +
                                 std::to_string(values.size()));
  }
  for (std::size_t i = 0; i < values.size(); ++i) {
    const std::string ip = vp + "/" + std::to_string(i);
    const Json& v = values[i];
    switch (a.dtype) {
      case Dtype::Float64:
        a.real.push_back(element(v, ip));
        break;
      case Dtype::Complex128:
        if (!v.is_array() || v.size() != 2) throw ReferenceError(ip, "expected [re, im]");
        a.complex.emplace_back(element(v[0], ip + "/0"), element(v[1], ip + "/1"));
        break;
      case Dtype::Int64:
        // number_unsigned above INT64_MAX lies outside the dtype (ADR 0023, point 6)
        if (!v.is_number_integer() ||
            (v.is_number_unsigned() &&
             v.get<std::uint64_t>() >
                 static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))) {
          throw ReferenceError(ip, "expected an integer in the range of int64");
        }
        a.integer.push_back(v.get<std::int64_t>());
        break;
    }
  }
  return a;
}

double decode_float(const Json& j, const std::string& pointer) {
  if (j.is_number()) return j.get<double>();
  if (j.is_object() && j.size() == 1 && j.contains("float")) {
    return element(j.at("float"), pointer + "/float");
  }
  throw ReferenceError(pointer, "expected a number or {\"float\": ...}");
}

std::complex<double> decode_complex(const Json& j, const std::string& pointer) {
  if (j.is_object() && j.size() == 1 && j.contains("complex")) {
    const Json& v = j.at("complex");
    const std::string p = pointer + "/complex";
    if (v.is_array() && v.size() == 2) return {element(v[0], p + "/0"), element(v[1], p + "/1")};
    throw ReferenceError(p, "expected [re, im]");
  }
  throw ReferenceError(pointer, "expected {\"complex\": [re, im]}");
}

FieldReference parse_field_reference(std::string_view text_in) {
  Json doc;
  try {
    doc = rtt::json::parse_strict(text_in);
  } catch (const rtt::json::StrictParseError& e) {
    throw ReferenceError(e.pointer(), e.message());
  }
  if (!doc.is_object()) throw ReferenceError("", "expected an object");
  if (text(doc, "format", "") != "raytatouille-result") {
    throw ReferenceError("/format", "expected \"raytatouille-result\"");
  }
  if (text(doc, "type", "") != "FieldReference") {
    throw ReferenceError("/type", "expected \"FieldReference\"");
  }
  FieldReference r;
  r.schema_version = text(doc, "schema_version", "");
  // ADR 0023: within 0.1.x a reader accepts every patch version.
  if (r.schema_version.rfind("0.1.", 0) != 0) {
    throw ReferenceError("/schema_version", "expected 0.1.x");
  }
  // Through the iterator: binding member()'s result with a temporary pointer string trips GCC's
  // -Wdangling-reference (AGENTS.md).
  const auto data_it = doc.find("data");
  if (data_it == doc.end()) throw ReferenceError("", "missing key \"data\"");
  const Json& data = *data_it;
  if (!data.is_object()) throw ReferenceError("/data", "expected an object");
  r.case_name = text(data, "case", "/data");
  r.description = text(data, "description", "/data");
  r.source = text(data, "source", "/data");
  r.parameters = object_or_null(data, "parameters", "/data");
  r.inputs = object_or_null(data, "inputs", "/data");
  r.expected = object_or_null(data, "expected", "/data");
  r.reference = object_or_null(data, "reference", "/data");
  r.tolerance = tolerance(data, "tolerance", "/data");
  r.reference_tolerance = tolerance(data, "reference_tolerance", "/data");
  return r;
}

FieldReference load_field_reference(const std::filesystem::path& file) {
  const std::ifstream in(file, std::ios::binary);
  if (!in) throw ReferenceError("", "cannot read " + file.string());
  std::ostringstream buffer;
  buffer << in.rdbuf();
  return parse_field_reference(buffer.str());
}

}  // namespace rtt::field::test
