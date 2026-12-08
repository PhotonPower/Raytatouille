// Changing a system with JSON Patch on its edit form, with inverse patches (ADR 0024, #82).

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "rtt/diagnostics/codes.hpp"
#include "rtt/io/edit.hpp"
#include "rtt/io/json_io.hpp"
#include "rtt/model/validate.hpp"
#include "test_support.hpp"

namespace fs = std::filesystem;
using nlohmann::json;
using rtt::io::apply_patch;
using rtt::io::EditCheck;
using rtt::io::EditError;
using rtt::io::PatchResult;
using rtt::model::System;

namespace {

std::vector<fs::path> reference_files() {
  std::vector<fs::path> files;
  for (const auto& entry : fs::recursive_directory_iterator(RTT_REFERENCE_DIR)) {
    const std::string name = entry.path().filename().string();
    if (entry.is_regular_file() && name.ends_with(".rtt.json")) files.push_back(entry.path());
  }
  std::sort(files.begin(), files.end());
  return files;
}

std::string read_text(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  std::ostringstream s;
  s << in.rdbuf();
  return s.str();
}

System load(const std::string& relative) {
  return rtt::io::load_system(fs::path(RTT_REFERENCE_DIR) / relative);
}

/// Applies the patch, undoes it with the inverse (StructureOnly) and checks that the canonical
/// JSON is bit for bit the original (acceptance criterion of #82). `changes`: whether the patch
/// changes the model; if it does, the result must differ from the input, so that an empty or
/// wrong inverse cannot pass.
PatchResult applied_and_undone(const System& s, const std::string& patch, bool changes = true) {
  INFO("patch " << patch);
  const PatchResult r = apply_patch(s, patch);
  INFO("inverse " << r.inverse);
  CHECK((rtt::io::to_json(r.system) != rtt::io::to_json(s)) == changes);
  CHECK(json::parse(r.inverse) != json::array());
  const PatchResult back = apply_patch(r.system, r.inverse, EditCheck::StructureOnly);
  REQUIRE(rtt::io::to_json(back.system) == rtt::io::to_json(s));
  return r;
}

bool identity_pose(const System& s, std::size_t child) {
  return std::visit([](const auto& n) { return n.pose.is_identity(); },
                    s.root.children[child].value);
}

// ---- Keys of the edit form (ADR 0024 point 3): every value written, every Param an object ----

using Keys = std::set<std::string>;

/// `o` has exactly the keys `keys` plus those of `optional` it has.
void has_keys(const json& o, Keys keys, const Keys& optional, const std::string& where) {
  INFO(where);
  REQUIRE(o.is_object());
  Keys have;
  for (const auto& item : o.items()) have.insert(item.key());
  for (const std::string& k : optional) {
    if (have.contains(k)) keys.insert(k);
  }
  CHECK(have == keys);
}

void param(const json& p, const std::string& where) {
  // A bound Param is only the reference (ADR 0029, point 3); an unbound one has value and
  // variable, bounds if set.
  if (p.is_object() && p.contains("param")) {
    has_keys(p, {"param"}, {}, where);
    return;
  }
  has_keys(p, {"value", "variable"}, {"min", "max"}, where);
}

void params(const json& list, const std::string& where) {
  REQUIRE(list.is_array());
  for (std::size_t i = 0; i < list.size(); ++i) param(list[i], where + "/" + std::to_string(i));
}

void pose(const json& p, const std::string& where) {
  has_keys(p, {"reference", "order", "position", "rotation_deg", "pivot"}, {}, where);
  params(p["position"], where + "/position");
  params(p["rotation_deg"], where + "/rotation_deg");
  CHECK(p["pivot"].size() == 3);
}

/// A variant object: its keys by "type". Where `params_inside` is set (shapes and phases; not
/// apertures, whose values are plain numbers), radius, conic, normalization_radius and
/// lines_per_mm hold a Param and coefficients a list of Params; lines_per_mm of a chirped grating
/// is a list of Params (ADR 0058).
void variant(const json& o,
             const std::map<std::string, Keys>& by_type,
             const std::string& where,
             bool params_inside = true) {
  INFO(where);
  REQUIRE(o.contains("type"));
  const std::string type = o["type"].get<std::string>();
  const auto it = by_type.find(type);
  REQUIRE(it != by_type.end());
  // object_distance of an ideal lens is an optional member: written only when set (ADR 0031).
  const bool ideal_lens = type == "ideal_lens" || type == "ideal_cylinder_lens";
  has_keys(o, it->second, ideal_lens ? Keys{"object_distance"} : Keys{}, where);
  if (!params_inside) return;
  for (const char* k : {"radius", "conic", "normalization_radius", "lines_per_mm", "focal_length",
                        "object_distance"}) {
    // lines_per_mm of a chirped grating is a list of Params (ADR 0058).
    if (o.contains(k) && type == "chirped_grating" && std::string_view(k) == "lines_per_mm") {
      params(o[k], where + "/" + k);
    } else if (o.contains(k)) {
      param(o[k], where + "/" + k);
    }
  }
  if (o.contains("coefficients")) params(o["coefficients"], where + "/coefficients");
}

void surface_keys(const json& s, const std::string& at) {
  has_keys(s, {"id", "pose", "shape", "obscurations", "phases", "interaction"},
           {"aperture", "scatter"}, at);
  pose(s["pose"], at + "/pose");
  has_keys(s["shape"], {"base", "terms"}, {}, at + "/shape");
  variant(s["shape"]["base"],
          {{"plane", {"type"}},
           {"conic", {"type", "radius", "conic"}},
           {"even_asphere", {"type", "radius", "conic", "coefficients"}},
           {"biconic", {"type", "radius_x", "radius_y", "conic_x", "conic_y"}},
           {"toroid", {"type", "radius", "conic", "coefficients", "radius_of_rotation"}},
           {"cylinder", {"type", "radius", "conic", "coefficients"}},
           {"odd_asphere", {"type", "curvature", "conic", "coefficients"}},
           {"axicon", {"type", "angle_deg"}},
           {"qcon", {"type", "curvature", "conic", "normalization_radius", "coefficients"}},
           {"qbfs", {"type", "curvature", "conic", "normalization_radius", "coefficients"}}},
          at + "/shape/base");
  for (const json& t : s["shape"]["terms"]) {
    variant(t,
            {{"zernike_sag", {"type", "normalization_radius", "coefficients"}},
             {"zernike_fringe_sag", {"type", "normalization_radius", "coefficients"}},
             {"xy_polynomial", {"type", "normalization_radius", "coefficients"}},
             {"grid_sag",
              {"type", "nx", "ny", "spacing_x", "spacing_y", "decenter_x", "decenter_y", "sag",
               "dz_dx", "dz_dy", "d2z_dxdy"}}},
            at + "/shape/terms");
  }
  if (s.contains("aperture")) {
    variant(s["aperture"],
            {{"circular", {"type", "radius", "inner_radius"}},
             {"rectangular", {"type", "half_width_x", "half_width_y"}},
             {"elliptical", {"type", "semi_axis_x", "semi_axis_y"}},
             {"regular_polygon", {"type", "sides", "circumradius", "rotation_deg"}},
             {"polygon", {"type", "vertices"}}},
            at + "/aperture", false);
  }
  for (const json& ob : s["obscurations"]) {  // ADR 0050, point 3
    variant(ob,
            {{"circular", {"type", "radius", "decenter_x", "decenter_y"}},
             {"rectangular",
              {"type", "half_width_x", "half_width_y", "decenter_x", "decenter_y", "rotation_deg"}},
             {"elliptical",
              {"type", "semi_axis_x", "semi_axis_y", "decenter_x", "decenter_y", "rotation_deg"}}},
            at + "/obscurations");
  }
  for (const json& ph : s["phases"]) {
    variant(ph,
            {{"linear_grating", {"type", "lines_per_mm", "orientation_deg"}},
             {"radial_phase", {"type", "normalization_radius", "coefficients"}},
             {"chirped_grating",  // ADR 0058
              {"type", "lines_per_mm", "normalization_radius", "orientation_deg"}}},
            at + "/phases");
  }
  variant(s["interaction"],
          {{"fresnel", {"type"}},
           {"ideal_mirror", {"type"}},
           {"ideal_anti_reflection", {"type"}},
           {"absorber", {"type"}},
           {"ideal_beam_splitter", {"type", "reflectance_s", "reflectance_p"}},
           {"coating", {"type", "name"}},
           {"ideal_polarizer", {"type", "transmission_axis", "extinction_ratio"}},
           {"ideal_retarder", {"type", "fast_axis", "retardance_waves"}},
           {"ideal_lens", {"type", "focal_length"}},
           {"ideal_cylinder_lens", {"type", "focal_length", "axis_deg"}}},
          at + "/interaction");
  if (s.contains("scatter")) {  // ADR 0060, point 1: every key optional, plain numbers
    const json& sc = s["scatter"];
    has_keys(sc, {}, {"reflect", "transmit", "target", "q"}, at + "/scatter");
    const std::map<std::string, Keys> models = {{"lambert", {"type", "rho"}},
                                                {"gauss", {"type", "tis", "sigma"}},
                                                {"abg", {"type", "a", "b", "g"}},
                                                {"table", {"type", "name"}}};
    for (const char* side : {"reflect", "transmit"}) {
      if (!sc.contains(side)) continue;
      variant(sc[side], models, at + "/scatter/" + side, false);
      for (const auto& item : sc[side].items()) {
        if (item.key() != "type" && item.key() != "name") CHECK(item.value().is_number());
      }
    }
    if (sc.contains("target")) {
      const json& t = sc["target"];
      CHECK(t.size() == 1);
      if (t.contains("sphere")) {
        has_keys(t["sphere"], {"centre", "radius"}, {}, at + "/scatter/target/sphere");
      } else {
        has_keys(t, {"element"}, {}, at + "/scatter/target");
      }
    }
  }
}

void node_keys(const json& n, const std::string& where) {
  if (n["type"] == "assembly") {
    has_keys(n, {"type", "name", "active", "pose", "children"}, {}, where);
    for (std::size_t i = 0; i < n["children"].size(); ++i) {
      node_keys(n["children"][i], where + "/children/" + std::to_string(i));
    }
  } else {
    has_keys(n, {"type", "name", "active", "pose", "surfaces"}, {"material", "optic_axis"}, where);
    for (std::size_t i = 0; i < n["surfaces"].size(); ++i) {
      surface_keys(n["surfaces"][i], where + "/surfaces/" + std::to_string(i));
    }
  }
  pose(n["pose"], where + "/pose");
}

void edit_form_keys(const json& e) {
  has_keys(e,
           {"schema_version", "name", "units", "environment", "object", "wavelengths", "aperture",
            "fields", "parameters", "root", "paths", "optimization", "tolerances"},
           {"configurations", "nonsequential"}, "");
  // The section nonsequential (ADR 0057, point 9; #450): only if present; then every value,
  // the poses as plain numbers (decision 14), shape, max_angle_deg and relative_to as given.
  if (e.contains("nonsequential")) {
    const json& n = e["nonsequential"];
    has_keys(n,
             {"splitting", "seed", "max_depth", "min_relative_power", "report_min_share",
              "scatter_rays", "sources", "detectors", "bodies", "stops", "meshes"},
             {"roulette"}, "/nonsequential");
    // ADR 0060, point 5: only if switched on, then with its threshold
    if (n.contains("roulette"))
      has_keys(n["roulette"], {"threshold"}, {}, "/nonsequential/roulette");
    const auto plain_pose = [](const json& p, const std::string& where) {
      has_keys(p, {"order", "position", "rotation_deg", "pivot"}, {}, where);
      for (const char* key : {"position", "rotation_deg", "pivot"}) {
        for (const json& v : p[key]) CHECK(v.is_number());
      }
    };
    for (const json& src : n["sources"]) {
      has_keys(src, {"name", "kind", "pose", "power", "rays", "sampling", "wavelengths"},
               {"shape", "max_angle_deg", "relative_to"}, "/nonsequential/sources");
      plain_pose(src["pose"], "/nonsequential/sources/pose");
    }
    for (const json& d : n["detectors"]) {
      if (d["kind"] == "irradiance") {
        has_keys(d, {"name", "kind", "surface", "pixels", "transparent"}, {},
                 "/nonsequential/detectors");
      } else {
        has_keys(d, {"name", "kind", "pose", "theta_max_deg", "bins"}, {"relative_to"},
                 "/nonsequential/detectors");
        plain_pose(d["pose"], "/nonsequential/detectors/pose");
      }
    }
    // ADR 0062, point 1 (schema 0.18): volume_scatter only as given
    for (const json& b : n["bodies"]) {
      has_keys(b, {"element", "rim"}, {"volume_scatter"}, "/nonsequential/bodies");
    }
    for (const json& st : n["stops"]) {
      has_keys(st, {"element", "screen_scale"}, {}, "/nonsequential/stops");
    }
    // ADR 0061, point 2 (schema 0.17): the pose plain, interaction always, the lists complete;
    // relative_to, material and scatter as given
    for (const json& m : n["meshes"]) {
      has_keys(m, {"name", "pose", "interaction", "nodes", "triangles"},
               {"relative_to", "material", "scatter", "volume_scatter"}, "/nonsequential/meshes");
      plain_pose(m["pose"], "/nonsequential/meshes/pose");
    }
  }
  // The merit function (ADR 0030; #162 part B): both lists always, every value of an entry,
  // the optional selections only if set.
  has_keys(e["optimization"], {"operands", "generators"}, {}, "/optimization");
  const Keys common = {"type", "target", "weight"};
  const auto with = [&](Keys k) {
    k.insert(common.begin(), common.end());
    return k;
  };
  const Keys first_order = with({"path"});
  const std::map<std::string, Keys> operands = {
      {"efl", first_order},
      {"bfl", first_order},
      {"image_fnumber", first_order},
      {"magnification", first_order},
      {"ray_x", with({"path", "surface", "field", "px", "py"})},
      {"ray_y", with({"path", "surface", "field", "px", "py"})},
      {"spot_rms", with({"path", "field", "polychromatic", "reference", "rings"})},
      {"opd_rms", with({"path", "field", "grid"})},
      {"param_value", with({"parameter"})}};
  for (const json& o : e["optimization"]["operands"]) {
    REQUIRE(o.contains("type"));
    const std::string type = o["type"].get<std::string>();
    REQUIRE(operands.contains(type));
    // An exact constraint has "constraint" instead of "weight" (ADR 0056, point 6).
    Keys required = operands.at(type);
    if (o.contains("constraint")) {
      required.erase("weight");
      required.insert("constraint");
    }
    has_keys(o, required, {"configuration", "wavelength", "occurrence"}, "/optimization/operands");
  }
  const std::map<std::string, Keys> generators = {
      {"rms_spot", {"type", "path", "reference", "rings", "arms", "weight"}},
      {"rms_wavefront", {"type", "path", "rings", "arms", "weight"}}};
  for (const json& g : e["optimization"]["generators"]) {
    REQUIRE(g.contains("type"));
    const std::string type = g["type"].get<std::string>();
    REQUIRE(generators.contains(type));
    has_keys(g, generators.at(type), {"configuration", "fields", "wavelengths"},
             "/optimization/generators");
  }
  // The tolerance set (ADR 0035; #253): the class and the lists always, compensator_merit and
  // monte_carlo only if set; every value of an entry, anchor, param and segment as given.
  const json& t = e["tolerances"];
  has_keys(t, {"class", "overrides", "items", "compensators", "criteria"},
           {"compensator_merit", "monte_carlo"}, "/tolerances");
  const Keys anchors = {"surface", "node", "parameter", "param", "segment"};
  Keys item_keys = anchors;
  item_keys.insert("term");  // the Noll index of the kind zernike (ADR 0051, point 7)
  for (const json& item : t["items"]) {
    has_keys(item, {"id", "kind", "limit", "distribution"}, item_keys, "/tolerances/items");
  }
  for (const json& o : t["overrides"]) {
    if (o.contains("class")) {
      has_keys(o, {"node", "class"}, {}, "/tolerances/overrides");
    } else if (o.contains("pivot")) {
      has_keys(o, {"pivot"}, {"surface", "node"}, "/tolerances/overrides");
    } else {
      has_keys(o, {"kind", "limit", "distribution"}, {"surface", "node", "segment"},
               "/tolerances/overrides");
    }
  }
  for (const json& k : t["compensators"]) {
    has_keys(k, {"travel_min", "travel_max"}, anchors, "/tolerances/compensators");
  }
  for (const json& k : t["criteria"]) {
    has_keys(k, {"id", "operand"}, {"min", "max", "max_change"}, "/tolerances/criteria");
  }
  has_keys(e["environment"], {"temperature_c", "pressure_atm", "medium"}, {}, "/environment");
  // medium: ADR 0037, reference: ADR 0038
  has_keys(e["object"], {"at_infinity", "distance", "slope"}, {"medium", "reference"}, "/object");
  param(e["object"]["distance"], "/object/distance");
  for (const json& w : e["wavelengths"]) {
    has_keys(w, {"um", "weight", "reference"}, {}, "/wavelengths");
  }
  has_keys(e["aperture"], {"type", "value"}, {"stop", "reading"}, "/aperture");  // ADR 0039, 0040
  param(e["aperture"]["value"], "/aperture/value");
  has_keys(e["fields"], {"type", "points"}, {}, "/fields");
  for (const json& f : e["fields"]["points"]) has_keys(f, {"x", "y", "weight"}, {}, "/points");
  if (e.contains("configurations")) {  // only if there are any (an empty one is not readable)
    for (const json& c : e["configurations"]) has_keys(c, {"name"}, {}, "/configurations");
  }
  // A row: name, exactly one form, always variable (ADR 0029, point 3), bounds if set.
  for (const json& r : e["parameters"]) {
    const int forms = static_cast<int>(r.contains("value")) +
                      static_cast<int>(r.contains("values")) +
                      static_cast<int>(r.contains("expression"));
    CHECK(forms == 1);
    has_keys(r, {"name", "variable"}, {"value", "values", "expression", "min", "max"},
             "/parameters");
  }
  node_keys(e["root"], "/root");
  for (const json& p : e["paths"]) {
    has_keys(p, {"name", "events"}, {}, "/paths");
    if (p["events"].is_array()) {
      for (const json& ev : p["events"]) has_keys(ev, {"surface", "kind", "order"}, {}, "/events");
    } else {
      CHECK(p["events"] == "auto");
    }
  }
}

EditError edit_error(const System& s,
                     const std::string& patch,
                     EditCheck check = EditCheck::NoNewErrors) {
  const System before = s;
  try {
    (void)apply_patch(s, patch, check);
  } catch (const EditError& e) {
    // The input is never changed (a NaN temperature compares unequal to itself).
    if (!std::isnan(s.environment.temperature_c)) REQUIRE(s == before);
    return e;
  }
  FAIL("no EditError for " << patch);
  return EditError("", "", std::nullopt, {}, "");
}

/// Every JSON object below `j` (depth first) with its pointer.
void objects(const json& j,
             const std::string& ptr,
             std::vector<std::pair<std::string, json>>& out) {
  if (j.is_object()) {
    out.emplace_back(ptr, j);
    for (const auto& item : j.items()) objects(item.value(), ptr + "/" + item.key(), out);
  } else if (j.is_array()) {
    for (std::size_t i = 0; i < j.size(); ++i) objects(j[i], ptr + "/" + std::to_string(i), out);
  }
}

bool is_param_object(const json& j) {
  return j.is_object() && j.contains("value") && j["value"].is_number() && j.contains("variable") &&
         j["variable"].is_boolean();
}

}  // namespace

TEST_CASE("the edit form reads back to the same system for every reference system", "[io][edit]") {
  for (const fs::path& file : reference_files()) {
    INFO(file.string());
    const std::string text = read_text(file);
    const System s = rtt::io::parse_system(text);
    const std::string edit = rtt::io::to_edit_json(s);
    const System again = rtt::io::parse_system(edit);
    REQUIRE(again == s);
    REQUIRE(rtt::io::to_json(again) == text);
    // Every pointer into the canonical file exists in the edit form.
    std::vector<std::pair<std::string, json>> canonical;
    objects(json::parse(text), "", canonical);
    const json e = json::parse(edit);
    for (const auto& [ptr, obj] : canonical) {
      for (const auto& item : obj.items()) {
        INFO(ptr << "/" << item.key());
        CHECK(e.contains(json::json_pointer(ptr + "/" + item.key())));
      }
    }
  }
}

TEST_CASE("the edit form has every key of every object in every reference system", "[io][edit]") {
  for (const fs::path& file : reference_files()) {
    INFO(file.string());
    edit_form_keys(json::parse(rtt::io::to_edit_json(rtt::io::load_system(file))));
  }
}

TEST_CASE("the edit form writes every value", "[io][edit]") {
  const json e = json::parse(rtt::io::to_edit_json(load("m0/singlet.rtt.json")));
  for (const char* key :
       {"name", "environment", "object", "wavelengths", "aperture", "fields", "root", "paths"}) {
    CHECK(e.contains(key));
  }
  CHECK(e["environment"].size() == 3);
  CHECK(e["object"].contains("distance"));
  CHECK(is_param_object(e["object"]["distance"]));
  CHECK(is_param_object(e["aperture"]["value"]));
  CHECK(e["fields"].contains("type"));
  for (const json& w : e["wavelengths"]) CHECK((w.contains("weight") && w.contains("reference")));
  for (const json& p : e["fields"]["points"]) CHECK(p.size() == 3);
  CHECK(e["root"].contains("pose"));
  for (const json& node : e["root"]["children"]) {
    CHECK(node.contains("pose"));
    for (const json& p : node["pose"]["position"]) CHECK(is_param_object(p));
    CHECK(node["pose"]["pivot"].size() == 3);
    for (const json& s : node["surfaces"]) {
      for (const char* key : {"pose", "shape", "phases", "interaction"}) CHECK(s.contains(key));
      CHECK(s["shape"].contains("base"));
      CHECK(s["shape"].contains("terms"));
    }
  }
  const json lens = e["root"]["children"][1];
  REQUIRE(lens["name"] == "L1");
  CHECK(lens["surfaces"][0]["shape"]["base"].contains("conic"));
  CHECK(is_param_object(lens["surfaces"][0]["shape"]["base"]["radius"]));
  const json events = e["paths"][0]["events"];
  CHECK((events == "auto" || (events[0].contains("kind") && events[0].contains("order"))));
  // A bound Param is only its reference; an unset optional member is missing. (Until 0.3 this
  // value carried the pickup "2 * 3"; since #165 it is bound to the table row A_S2_Z.)
  const json tour = json::parse(rtt::io::to_edit_json(load("m0/feature_tour.rtt.json")));
  const json z = tour["root"]["children"][2]["surfaces"][1]["pose"]["position"][2];
  CHECK(z == json::parse(R"({"param": "A_S2_Z"})"));
  CHECK(!tour["root"]["children"][5]["surfaces"][0].contains("aperture"));
  CHECK(!tour["root"]["children"][5].contains("material"));
}

TEST_CASE("the acceptance patches are undone bit for bit on every reference system", "[io][edit]") {
  for (const fs::path& file : reference_files()) {
    INFO(file.string());
    const System s = rtt::io::load_system(file);
    const json e = json::parse(rtt::io::to_edit_json(s));
    const std::string value = json(e["aperture"]["value"]["value"].get<double>() + 1.0).dump();
    // A Param object replaced by a number (drops variable and bounds).
    applied_and_undone(s,
                       R"([{"op": "replace", "path": "/aperture/value", "value": )" + value + "}]");
    // A move into an ancestor of its source.
    applied_and_undone(
        s, R"([{"op": "replace", "path": "/aperture/value/value", "value": )" + value + R"(},
                              {"op": "move", "from": "/aperture/value/value",
                               "path": "/aperture/value"}])");
    // A member with its default value removed (the reader restores the default: no change).
    applied_and_undone(s, R"([{"op": "remove", "path": "/root/pose"}])",
                       !s.root.pose.is_identity());
    // Append with "-", and a move to "-" of the same array.
    applied_and_undone(s, R"([{"op": "add", "path": "/fields/points/-",
                              "value": {"x": 0.0, "y": 0.5}}])");
    applied_and_undone(s, R"([{"op": "move", "from": "/wavelengths/0", "path": "/wavelengths/-"}])",
                       s.wavelengths.size() >= 2);
    // copy, and several operations in one patch.
    applied_and_undone(
        s, R"([{"op": "copy", "from": "/fields/points/0", "path": "/fields/points/0"}])");
    applied_and_undone(s, R"([{"op": "replace", "path": "/name", "value": "changed"},
                              {"op": "add", "path": "/fields/points/0", "value": {"y": 0.25}},
                              {"op": "remove", "path": "/root/pose"},
                              {"op": "test", "path": "/name", "value": "changed"}])");
    // A move onto an existing member.
    if (s.root.children.size() >= 2) {
      applied_and_undone(s, R"([{"op": "move", "from": "/root/children/0/pose",
                                "path": "/root/children/1/pose"}])",
                         !(identity_pose(s, 0) && identity_pose(s, 1)));
    }
    // A move onto an existing member whose way back shifts array indices (second review of
    // ADR 0024): after removing point 0, point 1 is the former point 2.
    System three = s;
    while (three.fields.points.size() < 3) {
      three =
          apply_patch(three, R"([{"op": "add", "path": "/fields/points/-", "value": {"y": 0.1}}])")
              .system;
    }
    applied_and_undone(three, R"([{"op": "replace", "path": "/fields/points/0", "value": 0.5},
                                  {"op": "move", "from": "/fields/points/0",
                                   "path": "/fields/points/1/y"}])");
  }
}

TEST_CASE("a repair is accepted and undone; a new error is rejected", "[io][edit]") {
  const System singlet = load("m0/singlet.rtt.json");
  // A broken state, reached with StructureOnly (as an undo could).
  const System broken =
      apply_patch(singlet, R"([{"op": "replace", "path": "/wavelengths/0/um", "value": -1.0}])",
                  EditCheck::StructureOnly)
          .system;
  REQUIRE(rtt::model::has_errors(rtt::model::validate(broken)));
  // The repair is accepted; its undo restores the broken state bit for bit.
  const PatchResult repaired = applied_and_undone(
      broken, R"([{"op": "replace", "path": "/wavelengths/0/um", "value": 0.4861}])");
  CHECK_FALSE(rtt::model::has_errors(repaired.diagnostics));
  // Its inverse adds the error back, so it needs StructureOnly (why undo does not use the check).
  CHECK_THROWS_AS(apply_patch(repaired.system, repaired.inverse), EditError);
  // Another error of the same code instead of the repaired one is accepted (ADR 0024 point 4,
  // limit): the number of errors per code does not grow.
  CHECK_NOTHROW(apply_patch(broken, R"([
      {"op": "replace", "path": "/wavelengths/0/um", "value": 0.5},
      {"op": "replace", "path": "/wavelengths/1/um", "value": -2.0}])"));
  // A new error is rejected with the code and place of validate().
  const std::string duplicate = R"([{"op": "replace", "path": "/root/children/1/surfaces/1/id",
                                     "value": "L1.S1"}])";
  const EditError e = edit_error(singlet, duplicate);
  CHECK(e.code() == "surface.id_duplicate");
  CHECK(!e.op_index().has_value());
  const System dup = apply_patch(singlet, duplicate, EditCheck::StructureOnly).system;
  std::vector<rtt::model::Diagnostic> expected;
  for (const auto& d : rtt::model::validate(dup)) {
    if (d.code == "surface.id_duplicate") expected.push_back(d);
  }
  REQUIRE(!expected.empty());
  CHECK(e.location() == expected.front().location);
  CHECK(e.diagnostics().size() == expected.size());
}

TEST_CASE("an empty System is editable", "[io][edit]") {
  const System empty{};
  REQUIRE(rtt::model::has_errors(rtt::model::validate(empty)));
  const PatchResult r = applied_and_undone(
      empty, R"([{"op": "add", "path": "/wavelengths/-", "value": {"um": 0.55, "reference": true}},
                 {"op": "replace", "path": "/root/name", "value": "system"}])");
  CHECK(r.system.wavelengths.size() == 1);
  CHECK(r.system.root.name == "system");
}

TEST_CASE("every edit error has its code, place and operation", "[io][edit]") {
  const System s = load("m0/singlet.rtt.json");
  std::set<std::string> seen;
  const auto check = [&](const EditError& e, const std::string& code, const std::string& location,
                         std::optional<std::size_t> op) {
    INFO(e.what());
    CHECK(e.code() == code);
    CHECK(e.location() == location);
    CHECK(e.op_index() == op);
    REQUIRE(rtt::diagnostics::find_code(e.code()) != nullptr);
    seen.insert(e.code());
  };
  check(edit_error(s, R"({"op": "remove", "path": "/name"})"), "edit.patch_invalid", "",
        std::nullopt);
  check(edit_error(s, R"([{"op": "add", "path": "/name", "value": 1, "op": "remove"}])"),
        "edit.patch_invalid", "", std::nullopt);  // RFC 6902 A.13: duplicate key
  check(
      edit_error(s, R"([{"op": "test", "path": "/name"}, {"op": "frobnicate", "path": "/name"}])"),
      "edit.patch_invalid", "/name", 0);  // test without value
  check(edit_error(s, R"([{"op": "remove", "path": "/root/children/9"}])"), "edit.path_not_found",
        "/root/children/9", 0);
  check(edit_error(s, R"([{"op": "replace", "path": "/name", "value": "x"},
                          {"op": "replace", "path": "/schema_version", "value": "0.1.0"}])"),
        "edit.read_only", "/schema_version", 1);
  check(edit_error(s, R"([{"op": "remove", "path": "/units/length"}])"), "edit.read_only",
        "/units/length", 0);
  check(edit_error(s, R"([{"op": "move", "from": "/units", "path": "/name"}])"), "edit.read_only",
        "/units", 0);
  check(edit_error(s, R"([{"op": "replace", "path": "", "value": {}}])"), "edit.read_only", "", 0);
  check(edit_error(s, R"([{"op": "test", "path": "/name", "value": "other"}])"), "edit.test_failed",
        "/name", 0);
  // The strict reader rejects the result: a wrong type, a key that does not fit the variant.
  check(edit_error(s, R"([{"op": "replace", "path": "/name", "value": 5}])"), "edit.invalid_value",
        "/name", std::nullopt);
  check(edit_error(s, R"([{"op": "replace", "path": "/root/children/1/surfaces/0/shape/base/type",
                           "value": "plane"}])"),
        "edit.invalid_value", "/root/children/1/surfaces/0/shape/base/conic",
        std::nullopt);  // the first key a plane does not have, in key order
  // A key with "~" and "/" is masked in the reader's pointer (RFC 6901).
  check(edit_error(s, R"([{"op": "add", "path": "/environment/a~1b~0", "value": 1}])"),
        "edit.invalid_value", "/environment/a~1b~0", std::nullopt);
  // The input system cannot be written.
  System nan = s;
  nan.environment.temperature_c = std::numeric_limits<double>::quiet_NaN();
  check(edit_error(nan, R"([{"op": "test", "path": "/name", "value": "x"}])"),
        "edit.base_not_representable", "", std::nullopt);
  // Reading /schema_version with test is allowed.
  // (Built outside the macro: MSVC's preprocessor rejected this raw string followed by a string
  // with an escaped quote inside a macro argument.)
  const std::string read_version =
      R"([{"op": "test", "path": "/schema_version", "value": ")" + s.schema_version + "\"}]";
  CHECK_NOTHROW(apply_patch(s, read_version));

  // Every registered code of the producer "edit" has a case here.
  for (const auto& info : rtt::diagnostics::kCodes) {
    if (info.producer != "edit") continue;
    INFO(info.code);
    CHECK(seen.contains(std::string(info.code)));
    CHECK(info.severity == rtt::diagnostics::Severity::Error);
  }
}

TEST_CASE("an integer outside int in a patch is an invalid value (#35)", "[io][edit]") {
  // The strict reader rejects it (read_int); before #35 E it became 0 without an error.
  const System s = load("m2/cooke_triplet.rtt.json");
  const EditError e = edit_error(
      s, R"([{"op": "replace", "path": "/paths/0/events/0/order", "value": 4294967296}])");
  CHECK(e.code() == "edit.invalid_value");
  CHECK(e.location() == "/paths/0/events/0/order");
  CHECK_THAT(std::string(e.what()), Catch::Matchers::ContainsSubstring("out of range"));
}

TEST_CASE("a failing operation leaves the system unchanged", "[io][edit]") {
  const System s = load("m2/cooke_triplet.rtt.json");
  const EditError e = edit_error(s, R"([{"op": "replace", "path": "/name", "value": "x"},
                                        {"op": "remove", "path": "/paths/7"}])");
  CHECK(e.op_index() == 1);
  CHECK(e.code() == "edit.path_not_found");
}

TEST_CASE("cost of a patch on large systems", "[io][edit][.benchmark]") {
  const System lens = load("m2/cooke_triplet.rtt.json");
  for (const std::size_t copies : {500U, 2500U}) {
    System big = lens;
    const auto& first = std::get<rtt::model::Element>(lens.root.children[0].value);
    big.root.children.clear();
    big.paths = {rtt::model::Path{"main", true, {}}};
    for (std::size_t i = 0; i < copies; ++i) {
      rtt::model::Element e = first;
      e.name = "L" + std::to_string(i);
      for (std::size_t k = 0; k < e.surfaces.size(); ++k) {
        e.surfaces[k].id = rtt::model::SurfaceId(e.name + ".S" + std::to_string(k));
      }
      big.root.children.push_back(rtt::model::Node{e});
    }
    const auto t0 = std::chrono::steady_clock::now();
    const std::string edit = rtt::io::to_edit_json(big);
    const auto t1 = std::chrono::steady_clock::now();
    const PatchResult r =
        apply_patch(big, R"([{"op": "replace", "path": "/root/children/0/name", "value": "X"}])");
    const auto t2 = std::chrono::steady_clock::now();
    const auto ms = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    WARN(2 * copies << " surfaces: edit form " << edit.size() / 1024 << " KiB, to_edit_json "
                    << ms(t0, t1) << " ms, apply_patch " << ms(t1, t2) << " ms");
    CHECK(r.system.root.children.size() == copies);
  }
}
