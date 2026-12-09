#pragma once

/// @file setup.hpp
/// From the section "nonsequential" of the model (schema 0.14, ADR 0057, points 9 and 10) to the
/// scene options, sources, detectors and options of trace(), and the run in one call.
///
/// Conventions: the model gives angles in degree and poses relative to the global frame of the
/// node at `relative_to` (NodeFrame::to_global of the compiled configuration, so a perturbation
/// or a configuration that moves the node moves the source too); trace() works in rad and global
/// coordinates.

#include <vector>

#include "rtt/compile/compiled_system.hpp"
#include "rtt/model/nonsequential.hpp"
#include "rtt/nonseq/scene.hpp"
#include "rtt/nonseq/source.hpp"
#include "rtt/nonseq/trace.hpp"
#include "rtt/trace/run_control.hpp"

namespace rtt::nonseq {

/// Sources, detectors and options of one run, in the order of the section.
struct NonseqInput {
  std::vector<Source> sources;
  std::vector<Detector> detectors;
  TraceOptions options;
};

/// Scene options of the section: the mantles of the bodies with rim "absorber" absorb, the
/// detector elements with a transparent irradiance detector let rays pass, each stop entry
/// sets the screen of its Stop element, and the meshes of CompiledSystem::meshes() become the
/// SceneOptions::meshes with their medium, global frame, interaction, coating and scattering
/// (ADR 0061, points 4 and 5); the bodies and meshes with `volume_scatter` become
/// SceneOptions::volume_scatters and SceneMesh::volume_scatter (ADR 0062, point 1).
/// @throws std::invalid_argument for a body or stop entry that names no element of `system`
[[nodiscard]] SceneOptions scene_options(const compile::CompiledSystem& system,
                                         const model::Nonsequential& section);

/// Sources, detectors and options of the section (ADR 0057, points 6, 7 and 9):
/// - pose: global = to_global(relative_to) * model::to_isometry(pose), with the identity without
///   relative_to; angles deg -> rad (the limits 90 and 180 deg map to exactly pi/2 and pi);
/// - an irradiance detector counts on the Detector face of its surface;
/// - splitting, seed, max_depth, min_relative_power, report_min_share and scatter_rays as given.
/// @param scene built from `system` with scene_options()
/// @throws std::invalid_argument for a relative_to without a frame in `system` or a detector
///         surface without a Detector face in `scene` (both found by model::validate)
[[nodiscard]] NonseqInput make_input(const compile::CompiledSystem& system,
                                     const Scene& scene,
                                     const model::Nonsequential& section);

/// The run of ADR 0057, point 10: builds the scene with scene_options(), the input with
/// make_input() and calls trace(). Fields, balance and report are in the order of the section;
/// NonseqResult::sources and DetectorField::name hold the names of the section.
/// @throws SceneError from Scene::build() and trace(), std::invalid_argument from the functions
///         above and from trace(), and whatever the progress callback throws
[[nodiscard]] NonseqResult trace(const compile::CompiledSystem& system,
                                 const model::Nonsequential& section,
                                 const trace::RunControl& control = {});

}  // namespace rtt::nonseq
