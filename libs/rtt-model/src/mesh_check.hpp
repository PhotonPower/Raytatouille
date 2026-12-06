#pragma once

/// @file mesh_check.hpp
/// Private: the checks of a triangle mesh of the section "nonsequential" (ADR 0061, point 3):
/// lists, indices, finite vertices, size, degenerate triangles, closedness, consistent
/// orientation, and the sign of the volume of every component against its nesting depth.

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "rtt/diagnostics/codes.hpp"

namespace rtt::model::detail {

/// Receives one finding: the code, the JSON pointer below the mesh (e.g. "/triangles/12") and
/// the message.
using MeshReport =
    std::function<void(diagnostics::DiagnosticCode, const std::string&, const std::string&)>;

/// Checks the flat lists of one mesh (nodes x0, y0, z0, ... in mm; triangles i0, j0, k0, ...,
/// counter-clockwise seen from outside). The stages run in order and stop at the first stage
/// with a finding:
/// 1. lists and size: the lengths are multiples of 3, at least one triangle, at most 2^21
///    (nonsequential.mesh_list, nonsequential.mesh_size);
/// 2. vertices finite (nonsequential.mesh_node) and indices in range (nonsequential.mesh_index);
/// 3. no triangle with a repeated vertex index or an exactly vanishing cross product
///    (nonsequential.mesh_degenerate);
/// 4. every undirected edge exactly twice (nonsequential.mesh_open) and every directed edge at
///    most once (nonsequential.mesh_orientation);
/// 5. the components (triangles joined by shared edges): a volume V = (1/6) sum v0 . (v1 x v2)
///    beyond its rounding, |V| > 64 eps sum |v0 . (v1 x v2)| / 6 (nonsequential.mesh_degenerate),
///    whose sign is (-1)^d, d the number of other components that enclose the centroid of one of
///    its triangles by the generalized winding number (Jacobson et al. 2013, Eqs. (5) and (6),
///    with the solid angle of van Oosterom and Strackee 1983; |w| > 1/2); outside positive, a
///    cavity negative (nonsequential.mesh_nesting). A uniform grid over the component boxes
///    limits the candidates; a component whose box overlaps many others (deep nesting of many
///    shells) costs its triangle count for each of them.
/// Self-intersection is not checked (ADR 0061, point 3).
void check_mesh(const std::vector<double>& nodes,
                const std::vector<std::uint32_t>& triangles,
                const MeshReport& report);

}  // namespace rtt::model::detail
