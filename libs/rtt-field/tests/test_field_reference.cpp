// Reader for the reference files of Fieldtracing (ADR 0059, point 9; tests/reference/field/,
// taken over from PhotonPower/Fieldtracing@26be0ed, see tests/reference/field/README.md).

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <set>
#include <string>
#include <vector>

#include "field_reference.hpp"

using rtt::field::test::Array;
using rtt::field::test::decode_array;
using rtt::field::test::decode_complex;
using rtt::field::test::decode_float;
using rtt::field::test::Dtype;
using rtt::field::test::FieldReference;
using rtt::field::test::is_array;
using rtt::field::test::load_field_reference;
using rtt::field::test::parse_field_reference;
using rtt::field::test::ReferenceError;
using Json = nlohmann::json;

namespace {

const std::filesystem::path kDir = std::filesystem::path(RTT_REFERENCE_DIR) / "field";

std::vector<std::filesystem::path> reference_files() {
  std::vector<std::filesystem::path> files;
  for (const auto& e : std::filesystem::directory_iterator(kDir)) {
    const std::string name = e.path().filename().string();
    if (name.size() > 12 && name.ends_with(".result.json")) files.push_back(e.path());
  }
  std::sort(files.begin(), files.end());
  return files;
}

// Decodes every array below `j`, through objects and lists.
void decode_all(const Json& j, const std::string& pointer, std::vector<Array>& out) {
  if (is_array(j)) {
    out.push_back(decode_array(j, pointer));
    return;
  }
  if (j.is_array()) {
    for (std::size_t i = 0; i < j.size(); ++i) {
      std::string child = pointer;
      child += '/';
      child += std::to_string(i);
      decode_all(j[i], child, out);
    }
    return;
  }
  if (j.is_object()) {
    for (const auto& [key, value] : j.items()) {
      std::string child = pointer;
      child += '/';
      child += key;
      decode_all(value, child, out);
    }
  }
}

std::string envelope(const std::string& data) {
  return R"({"format": "raytatouille-result", "schema_version": "0.1.13", "type": "FieldReference", "data": )" +
         data + "}";
}

std::string minimal_data(const std::string& expected) {
  return R"({"case": "c", "description": "d", "source": "s", "parameters": {}, "inputs": {},
             "expected": )" +
         expected + R"(, "tolerance": {"rel": 1e-12, "abs": 1e-14}, "reference": null,
             "reference_tolerance": {}})";
}

}  // namespace

TEST_CASE("every reference file of Fieldtracing is read and all its arrays decode",
          "[field][reference]") {
  const std::vector<std::filesystem::path> files = reference_files();
  REQUIRE(files.size() == 13);  // the cases of Fieldtracing reference/README.md
  std::set<Dtype> dtypes;
  std::size_t infinities = 0;
  for (const auto& file : files) {
    INFO(file.filename().string());
    const FieldReference r = load_field_reference(file);
    const std::string stem = file.filename().string().substr(
        0, file.filename().string().size() - std::string(".result.json").size());
    CHECK(r.case_name == stem);
    CHECK(r.schema_version.rfind("0.1.", 0) == 0);
    CHECK_FALSE(r.description.empty());
    CHECK_FALSE(r.source.empty());
    std::vector<Array> arrays;
    decode_all(r.parameters, "/data/parameters", arrays);
    decode_all(r.inputs, "/data/inputs", arrays);
    decode_all(r.expected, "/data/expected", arrays);
    decode_all(r.reference, "/data/reference", arrays);
    CHECK_FALSE(arrays.empty());
    for (const Array& a : arrays) {
      dtypes.insert(a.dtype);
      CHECK(a.real.size() + a.complex.size() + a.integer.size() == a.size());
      infinities += static_cast<std::size_t>(
          std::count_if(a.real.begin(), a.real.end(), [](double v) { return std::isinf(v); }));
    }
    CHECK((r.tolerance.rel.has_value() || r.tolerance.abs.has_value()));
  }
  // Content guard: all three dtypes and the string encoding of +inf occur in the files.
  CHECK(dtypes == std::set<Dtype>{Dtype::Float64, Dtype::Complex128, Dtype::Int64});
  CHECK(infinities > 0);
}

TEST_CASE("debye_airy: shapes and values as in the file", "[field][reference]") {
  const FieldReference r = load_field_reference(kDir / "debye_airy.result.json");
  CHECK(r.parameters.at("n") == 64);
  CHECK(decode_float(r.parameters.at("f_mm"), "/f_mm") == 2.0);
  const Array x = decode_array(r.inputs.at("x_mm"), "/data/inputs/x_mm");
  REQUIRE(x.dtype == Dtype::Float64);
  REQUIRE(x.shape == std::vector<std::size_t>{8});
  CHECK(x.real[1] == 0.00036328125);
  const Array field = decode_array(r.expected.at("field"), "/data/expected/field");
  REQUIRE(field.dtype == Dtype::Complex128);
  REQUIRE(field.complex.size() == 8);
  CHECK(field.complex[0] == std::complex<double>(0.0, -3141.844432882414));
  CHECK(r.tolerance.rel == 1e-12);
  CHECK(r.tolerance.abs == 1e-14);
}

TEST_CASE("decoding: non-finite strings, scalars, shapes", "[field][reference]") {
  const Array a = decode_array(
      Json::parse(
          R"({"dtype": "float64", "shape": [2, 2], "values": [1, "NaN", "Infinity", "-Infinity"]})"),
      "/a");
  REQUIRE(a.real.size() == 4);
  CHECK(a.real[0] == 1.0);
  CHECK(std::isnan(a.real[1]));
  CHECK(a.real[2] == std::numeric_limits<double>::infinity());
  CHECK(a.real[3] == -std::numeric_limits<double>::infinity());

  const Array scalar =
      decode_array(Json::parse(R"({"dtype": "int64", "shape": [], "values": [7]})"), "/s");
  CHECK(scalar.size() == 1);
  CHECK(scalar.integer == std::vector<std::int64_t>{7});

  const Array empty =
      decode_array(Json::parse(R"({"dtype": "complex128", "shape": [0, 3], "values": []})"), "/e");
  CHECK(empty.size() == 0);

  CHECK(decode_float(Json::parse("2.5"), "/f") == 2.5);
  CHECK(std::isnan(decode_float(Json::parse(R"({"float": "NaN"})"), "/f")));
  CHECK(decode_float(Json::parse(R"({"float": "-Infinity"})"), "/f") ==
        -std::numeric_limits<double>::infinity());
}

TEST_CASE("decoding errors carry the JSON pointer", "[field][reference]") {
  const auto message = [](const Json& j) {
    try {
      (void)decode_array(j, "/x");
    } catch (const ReferenceError& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  CHECK(message(Json::parse(R"({"dtype": "float32", "shape": [1], "values": [1]})"))
            .rfind("/x/dtype", 0) == 0);
  CHECK(message(Json::parse(R"({"dtype": "float64", "shape": [3], "values": [1, 2]})"))
            .rfind("/x/values", 0) == 0);
  CHECK(message(Json::parse(R"({"dtype": "float64", "shape": [-1], "values": []})"))
            .rfind("/x/shape/0", 0) == 0);
  CHECK(message(Json::parse(R"({"dtype": "complex128", "shape": [1], "values": [[1]]})"))
            .rfind("/x/values/0", 0) == 0);
  CHECK(message(Json::parse(R"({"dtype": "int64", "shape": [1], "values": [1.5]})"))
            .rfind("/x/values/0", 0) == 0);
  CHECK(message(Json::parse(R"({"dtype": "float64", "shape": [1], "values": ["inf"]})"))
            .rfind("/x/values/0", 0) == 0);
  CHECK(message(Json::parse(R"({"dtype": "float64", "shape": [1]})")).rfind("/x", 0) == 0);
  CHECK_THROWS_AS(decode_float(Json::parse(R"("NaN")"), "/f"), ReferenceError);
  // int64 beyond its range, extra keys next to the reserved "dtype", complex scalars
  CHECK(message(Json::parse(R"({"dtype": "int64", "shape": [1], "values": [9223372036854775808]})"))
            .rfind("/x/values/0", 0) == 0);
  CHECK(message(Json::parse(R"({"dtype": "float64", "shape": [1], "values": [1], "unit": "mm"})"))
            .rfind("/x", 0) == 0);
  CHECK(
      is_array(Json::parse(R"({"dtype": "float64", "shape": [1], "values": [1], "unit": "mm"})")));
  CHECK(decode_complex(Json::parse(R"({"complex": [1.5, "-Infinity"]})"), "/c") ==
        std::complex<double>(1.5, -std::numeric_limits<double>::infinity()));
  CHECK_THROWS_AS(decode_complex(Json::parse(R"({"complex": [1.5]})"), "/c"), ReferenceError);
  CHECK_THROWS_AS(decode_complex(Json::parse("1.5"), "/c"), ReferenceError);
}

TEST_CASE("envelope and data keys are checked", "[field][reference]") {
  const std::string arr = R"({"v": {"dtype": "float64", "shape": [1], "values": [1.0]}})";
  const FieldReference ok = parse_field_reference(envelope(minimal_data(arr)));
  CHECK(ok.reference.is_null());
  CHECK_FALSE(ok.reference_tolerance.rel.has_value());

  CHECK_THROWS_AS(
      parse_field_reference(
          R"({"format": "other", "schema_version": "0.1.13", "type": "FieldReference", "data": {}})"),
      ReferenceError);
  CHECK_THROWS_AS(
      parse_field_reference(
          R"({"format": "raytatouille-result", "schema_version": "0.2.0", "type": "FieldReference", "data": {}})"),
      ReferenceError);
  CHECK_THROWS_AS(
      parse_field_reference(
          R"({"format": "raytatouille-result", "schema_version": "0.1.13", "type": "Psf", "data": {}})"),
      ReferenceError);
  // missing key
  CHECK_THROWS_AS(parse_field_reference(envelope(R"({"case": "c"})")), ReferenceError);
  // duplicate key (strict parser, ADR 0020)
  CHECK_THROWS_AS(parse_field_reference(envelope(R"({"case": "c", "case": "d"})")), ReferenceError);
  // syntax error
  CHECK_THROWS_AS(parse_field_reference("{"), ReferenceError);
  CHECK_THROWS_AS(load_field_reference(kDir / "missing.result.json"), ReferenceError);
}
