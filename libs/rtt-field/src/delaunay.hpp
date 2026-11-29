#pragma once

/// @file delaunay.hpp
/// Internal Delaunay triangulation of rtt-field (#466; ADR 0059, addendum #285: own
/// implementation, no dependency): Bowyer-Watson with floating-point predicates behind an error
/// filter. Not part of the public API; `triangulate` in mesh.hpp builds on it.

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include "rtt/field/types.hpp"

namespace rtt::field::detail {

/// Sign of the orientation of (a, b, c): +1 counter-clockwise, -1 clockwise, 0 collinear or not
/// decidable within the rounding bound (Shewchuk, "Robust Adaptive Floating-Point Geometric
/// Predicates", 1996, §5.1: ORIENT2D, the 2D form of Eq. (2)).
[[nodiscard]] int orient(const Vec2& a, const Vec2& b, const Vec2& c) noexcept;

/// Sign of the incircle test: +1 if d lies inside the circle through a, b, c (counter-clockwise),
/// -1 outside, 0 on the circle or not decidable within the rounding bound (Shewchuk 1996, §5.1,
/// INCIRCLE, Eq. (4)).
[[nodiscard]] int incircle(const Vec2& a, const Vec2& b, const Vec2& c, const Vec2& d) noexcept;

/// Delaunay triangulation of the points, counter-clockwise triangles of point indices. Points are
/// inserted in input order (deterministic); an exact duplicate of an earlier point, or one that
/// the predicates cannot tell from a vertex, gets no triangle. Where the predicates cannot decide
/// (co-circular or nearly co-circular points, as on a regular grid), the result is a valid
/// triangulation that is Delaunay up to the rounding bound. Hull triangles with a circumradius
/// beyond about 99 extents (shape quality below 0.01) may be missing.
/// @throws std::invalid_argument if fewer than 3 points, a coordinate is not finite, or all
///         points are collinear
/// @throws std::logic_error if the cavity boundary is not closed (an internal error)
[[nodiscard]] std::vector<std::array<std::size_t, 3>> delaunay(std::span<const Vec2> points);

}  // namespace rtt::field::detail
