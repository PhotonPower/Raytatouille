#pragma once

/// @file result_names.hpp
/// Names of the enums in the result format (ADR 0023; ADR 0052, point 1): the C++ result writer
/// (result_json.hpp) and the Python binding take them from here, so that both spell every member
/// the same way. Python writes an enum as its member name (raytatouille.results, to_dict).

#include <array>
#include <cstddef>
#include <string_view>

#include "rtt/diagnostics/codes.hpp"
#include "rtt/model/path.hpp"
#include "rtt/nonseq/scene.hpp"
#include "rtt/nonseq/trace.hpp"
#include "rtt/optim/levenberg_marquardt.hpp"
#include "rtt/trace/ray_batch.hpp"

namespace rtt::io {

/// Name of a status of the Levenberg-Marquardt run (Python: raytatouille.OptimStatus).
[[nodiscard]] constexpr std::string_view result_name(optim::LmStatus s) noexcept {
  switch (s) {
    case optim::LmStatus::ConvergedGradient:
      return "CONVERGED_GRADIENT";
    case optim::LmStatus::ConvergedStep:
      return "CONVERGED_STEP";
    case optim::LmStatus::ConvergedMerit:
      return "CONVERGED_MERIT";
    case optim::LmStatus::MaxIterations:
      return "MAX_ITERATIONS";
    case optim::LmStatus::Cancelled:
      return "CANCELLED";
    case optim::LmStatus::Failed:
      return "FAILED";
  }
  return "?";
}

/// Name of a severity (Python: raytatouille.Severity).
[[nodiscard]] constexpr std::string_view result_name(diagnostics::Severity s) noexcept {
  switch (s) {
    case diagnostics::Severity::Error:
      return "ERROR";
    case diagnostics::Severity::Warning:
      return "WARNING";
  }
  return "?";
}

/// Name of a ray status (Python: raytatouille.RayStatus); in the results the status is a uint8
/// value, the names serve the CSV of the command line (ADR 0052, point 5).
[[nodiscard]] constexpr std::string_view result_name(trace::RayStatus s) noexcept {
  switch (s) {
    case trace::RayStatus::Alive:
      return "ALIVE";
    case trace::RayStatus::Missed:
      return "MISSED";
    case trace::RayStatus::Vignetted:
      return "VIGNETTED";
    case trace::RayStatus::Tir:
      return "TIR";
    case trace::RayStatus::NoConvergence:
      return "NO_CONVERGENCE";
    case trace::RayStatus::Absorbed:
      return "ABSORBED";
    case trace::RayStatus::EventImpossible:
      return "EVENT_IMPOSSIBLE";
    case trace::RayStatus::Evanescent:
      return "EVANESCENT";
  }
  return "?";
}

/// Name of an event kind (Python: raytatouille.EventKind); in the ray path report of
/// NonseqResult (ADR 0057, Nachtrag PR 6).
[[nodiscard]] constexpr std::string_view result_name(model::EventKind k) noexcept {
  switch (k) {
    case model::EventKind::Refract:
      return "REFRACT";
    case model::EventKind::Reflect:
      return "REFLECT";
    case model::EventKind::Transmit:
      return "TRANSMIT";
    case model::EventKind::Ordinary:
      return "ORDINARY";
    case model::EventKind::Extraordinary:
      return "EXTRAORDINARY";
  }
  return "?";
}

/// Kind of a volume step in the ray path report of NonseqResult (ADR 0062, point 3; result format
/// 0.1.32): scattering in the volume of a body, not an EventKind. Python:
/// raytatouille.nonseq.VolumeStepKind.VOLUME_SCATTER.
inline constexpr std::string_view kVolumeScatterStep = "VOLUME_SCATTER";

/// Name of the kind of a face of the non-sequential scene (Python: raytatouille.FaceKind).
[[nodiscard]] constexpr std::string_view result_name(nonseq::FaceKind k) noexcept {
  switch (k) {
    case nonseq::FaceKind::Body:
      return "BODY";
    case nonseq::FaceKind::Mantle:
      return "MANTLE";
    case nonseq::FaceKind::Shoulder:
      return "SHOULDER";
    case nonseq::FaceKind::Thin:
      return "THIN";
    case nonseq::FaceKind::Mirror:
      return "MIRROR";
    case nonseq::FaceKind::Stop:
      return "STOP";
    case nonseq::FaceKind::Detector:
      return "DETECTOR";
    case nonseq::FaceKind::Mesh:
      return "MESH";
  }
  return "?";
}

/// Name of the end of a ray path (Python: raytatouille.PathEnd).
[[nodiscard]] constexpr std::string_view result_name(nonseq::PathEnd e) noexcept {
  switch (e) {
    case nonseq::PathEnd::Detected:
      return "DETECTED";
    case nonseq::PathEnd::Absorbed:
      return "ABSORBED";
    case nonseq::PathEnd::Escaped:
      return "ESCAPED";
    case nonseq::PathEnd::Cut:
      return "CUT";
    case nonseq::PathEnd::NotModelled:
      return "NOT_MODELLED";
    case nonseq::PathEnd::Roulette:
      return "ROULETTE";
  }
  return "?";
}

/// Name of the kind of a detector (Python: raytatouille.DetectorKind, also the kind of the
/// detector classes of the model).
[[nodiscard]] constexpr std::string_view result_name(nonseq::DetectorKind k) noexcept {
  switch (k) {
    case nonseq::DetectorKind::Irradiance:
      return "IRRADIANCE";
    case nonseq::DetectorKind::Intensity:
      return "INTENSITY";
  }
  return "?";
}

}  // namespace rtt::io
