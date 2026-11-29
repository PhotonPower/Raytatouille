#include "delaunay.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace rtt::field::detail {

namespace {

constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();
constexpr double kU = 0x1p-53;  // unit roundoff of double

// Error filters (estimated in #466 with the rounding model fl(x o y) = (x o y)(1 + delta),
// |delta| <= u; coarse, without the tighter constants of Shewchuk's long paper):
// - orient: each difference carries one rounding, each product one more, so each product term is
//   within 3u (+O(u^2)) of its exact value and the final subtraction adds u (|l| + |r|): together
//   below 4u (|l| + |r|) (1 + O(u)); the filter takes 8u.
// - incircle: the lifts adx^2 + ady^2 are within 4u relative, each 2x2 minor within
//   4u (|p| + |q|) absolute, each lift times minor within 9u lift (|p| + |q|), and the two
//   additions add at most 2u times the permanent: together below 11u times the permanent
//   (1 + O(u)); the filter takes 16u. The permanent itself is computed with a few roundings,
//   which the reserve covers.
// Results inside the bound are reported as 0 (undecided); the triangulation treats them as
// "not inside" (incircle) and checks the cavity for star shape (orient), so it stays valid.
constexpr double kOrientBound = 8.0 * kU;
constexpr double kIncircleBound = 16.0 * kU;

struct Triangle {
  std::array<std::size_t, 3> v{};                     // vertices, counter-clockwise
  std::array<std::size_t, 3> n{kNone, kNone, kNone};  // n[e]: neighbour across (v[e], v[e+1])
  bool alive = true;
};

}  // namespace

int orient(const Vec2& a, const Vec2& b, const Vec2& c) noexcept {
  // det [a - c; b - c] (Shewchuk 1996, §5.1, ORIENT2D as the 2D form of Eq. (2)).
  const double left = (a.x() - c.x()) * (b.y() - c.y());
  const double right = (a.y() - c.y()) * (b.x() - c.x());
  const double det = left - right;
  const double bound = kOrientBound * (std::abs(left) + std::abs(right));
  if (det > bound) return 1;
  if (-det > bound) return -1;
  return 0;
}

int incircle(const Vec2& a, const Vec2& b, const Vec2& c, const Vec2& d) noexcept {
  // Shewchuk 1996, §5.1, Eq. (4): the 3x3 determinant of the rows (p_x - d_x, p_y - d_y,
  // (p_x - d_x)^2 + (p_y - d_y)^2) for p = a, b, c, expanded along the lift column.
  const double adx = a.x() - d.x();
  const double ady = a.y() - d.y();
  const double bdx = b.x() - d.x();
  const double bdy = b.y() - d.y();
  const double cdx = c.x() - d.x();
  const double cdy = c.y() - d.y();
  const double bdxcdy = bdx * cdy;
  const double cdxbdy = cdx * bdy;
  const double cdxady = cdx * ady;
  const double adxcdy = adx * cdy;
  const double adxbdy = adx * bdy;
  const double bdxady = bdx * ady;
  const double alift = adx * adx + ady * ady;
  const double blift = bdx * bdx + bdy * bdy;
  const double clift = cdx * cdx + cdy * cdy;
  const double det =
      alift * (bdxcdy - cdxbdy) + blift * (cdxady - adxcdy) + clift * (adxbdy - bdxady);
  const double permanent = (std::abs(bdxcdy) + std::abs(cdxbdy)) * alift +
                           (std::abs(cdxady) + std::abs(adxcdy)) * blift +
                           (std::abs(adxbdy) + std::abs(bdxady)) * clift;
  const double bound = kIncircleBound * permanent;
  if (det > bound) return 1;
  if (-det > bound) return -1;
  return 0;
}

std::vector<std::array<std::size_t, 3>> delaunay(std::span<const Vec2> input) {
  const std::size_t count = input.size();
  if (count < 3) throw std::invalid_argument("triangulate: at least 3 points are required");
  double xmin = std::numeric_limits<double>::infinity();
  double xmax = -xmin;
  double ymin = xmin;
  double ymax = -xmin;
  for (const Vec2& p : input) {
    if (!p.allFinite()) throw std::invalid_argument("triangulate: points must be finite");
    xmin = std::min(xmin, p.x());
    xmax = std::max(xmax, p.x());
    ymin = std::min(ymin, p.y());
    ymax = std::max(ymax, p.y());
  }
  const double extent = std::max(xmax - xmin, ymax - ymin);
  if (!(extent > 0.0)) throw std::invalid_argument("triangulate: all points coincide");

  // Points plus the three vertices of a super-triangle far outside: its incircle has radius
  // 100 extents and its vertices lie at 200 extents from the centre, outside the circumcircle of
  // every triangle with circumradius up to about 99 extents. Hull triangles lost to the
  // super-triangle are therefore slivers (shape quality q <= (sqrt(6)/3) E/R below 0.01), which
  // `triangulate` peels anyway for min_quality >= 0.01.
  std::vector<Vec2> pts(input.begin(), input.end());
  const Vec2 centre{0.5 * (xmin + xmax), 0.5 * (ymin + ymax)};
  const double s = 100.0 * extent;
  const double r3 = std::numbers::sqrt3;
  pts.push_back(centre + s * Vec2{0.0, 2.0});
  pts.push_back(centre + s * Vec2{-r3, -1.0});
  pts.push_back(centre + s * Vec2{r3, -1.0});

  std::vector<Triangle> tris;
  tris.push_back(Triangle{{count, count + 1, count + 2}, {kNone, kNone, kNone}, true});
  std::size_t last = 0;

  // Per triangle: 1 while in the current cavity; reset through `touched` after each insertion.
  std::vector<std::uint8_t> in;
  std::vector<std::uint8_t> reached;
  std::vector<std::size_t> touched;
  std::vector<std::size_t> by_start(pts.size(), kNone);  // new triangle whose edge starts here
  std::vector<std::size_t> cavity;
  std::vector<std::size_t> stack;

  const auto locate = [&](const Vec2& p) {
    std::size_t t = last;
    for (std::size_t step = 0; step <= tris.size() + 8; ++step) {
      const Triangle& tri = tris[t];
      bool moved = false;
      for (std::size_t e = 0; e < 3; ++e) {
        if (orient(pts[tri.v[e]], pts[tri.v[(e + 1) % 3]], p) < 0 && tri.n[e] != kNone) {
          t = tri.n[e];
          moved = true;
          break;
        }
      }
      if (!moved) return t;
    }
    // The visibility walk ends on Delaunay triangulations; with undecided predicates it could
    // cycle, so fall back to a scan.
    for (std::size_t i = 0; i < tris.size(); ++i) {
      if (!tris[i].alive) continue;
      const Triangle& tri = tris[i];
      if (orient(pts[tri.v[0]], pts[tri.v[1]], p) >= 0 &&
          orient(pts[tri.v[1]], pts[tri.v[2]], p) >= 0 &&
          orient(pts[tri.v[2]], pts[tri.v[0]], p) >= 0) {
        return i;
      }
    }
    return last;  // not reached: the super-triangle contains every point
  };

  for (std::size_t i = 0; i < count; ++i) {
    const Vec2& p = pts[i];
    const std::size_t seed = locate(p);
    const Triangle& st = tris[seed];
    if (pts[st.v[0]] == p || pts[st.v[1]] == p || pts[st.v[2]] == p) continue;  // duplicate

    in.resize(tris.size(), 0);
    reached.resize(tris.size(), 0);
    touched.clear();
    const auto add = [&](std::size_t t) {
      in[t] = 1;
      touched.push_back(t);
      stack.push_back(t);
    };
    // Seed, and the neighbour across an edge that p lies on (undecided orientation).
    std::vector<std::size_t> forced{seed};
    for (std::size_t e = 0; e < 3; ++e) {
      if (st.n[e] != kNone && orient(pts[st.v[e]], pts[st.v[(e + 1) % 3]], p) == 0) {
        forced.push_back(st.n[e]);
      }
    }
    stack.clear();
    for (const std::size_t f : forced) add(f);
    while (!stack.empty()) {
      const std::size_t t = stack.back();
      stack.pop_back();
      for (const std::size_t nb : tris[t].n) {
        if (nb == kNone || in[nb] != 0) continue;
        const Triangle& nt = tris[nb];
        if (incircle(pts[nt.v[0]], pts[nt.v[1]], pts[nt.v[2]], p) > 0) add(nb);
      }
    }
    // Star shape: every boundary edge must see p strictly on its left; otherwise drop the
    // triangle that owns the edge (never a forced one) and keep the part connected to the seed.
    for (;;) {
      cavity.clear();
      stack.assign(1, seed);
      reached[seed] = 1;
      while (!stack.empty()) {
        const std::size_t t = stack.back();
        stack.pop_back();
        cavity.push_back(t);
        for (const std::size_t nb : tris[t].n) {
          if (nb != kNone && in[nb] != 0 && reached[nb] == 0) {
            reached[nb] = 1;
            stack.push_back(nb);
          }
        }
      }
      for (const std::size_t t : touched) {
        if (reached[t] == 0) in[t] = 0;  // cut off from the seed
        reached[t] = 0;
      }
      std::size_t bad = kNone;
      for (const std::size_t t : cavity) {
        const Triangle& tri = tris[t];
        for (std::size_t e = 0; e < 3; ++e) {
          const std::size_t nb = tri.n[e];
          if (nb != kNone && in[nb] != 0) continue;
          if (orient(pts[tri.v[e]], pts[tri.v[(e + 1) % 3]], p) <= 0 &&
              std::find(forced.begin(), forced.end(), t) == forced.end()) {
            bad = t;
            break;
          }
        }
        if (bad != kNone) break;
      }
      if (bad == kNone) break;
      in[bad] = 0;
    }
    // A forced triangle with a boundary edge that does not see p strictly on its left means p is
    // numerically on top of a vertex (a near-duplicate): skip it like an exact duplicate instead
    // of creating triangles of zero or negative area.
    bool near_duplicate = false;
    for (const std::size_t f : forced) {
      const Triangle& tri = tris[f];
      for (std::size_t e = 0; e < 3; ++e) {
        const std::size_t nb = tri.n[e];
        if (nb != kNone && in[nb] != 0) continue;
        if (orient(pts[tri.v[e]], pts[tri.v[(e + 1) % 3]], p) <= 0) near_duplicate = true;
      }
    }
    if (near_duplicate) {
      for (const std::size_t t : touched) in[t] = 0;
      continue;
    }

    // Fan of new triangles (a, b, p) over the boundary edges (a, b) of the cavity.
    const std::size_t first_new = tris.size();
    for (const std::size_t t : cavity) {
      for (std::size_t e = 0; e < 3; ++e) {
        const std::size_t nb = tris[t].n[e];
        if (nb != kNone && in[nb] != 0) continue;
        const std::size_t a = tris[t].v[e];
        const std::size_t b = tris[t].v[(e + 1) % 3];
        const std::size_t created = tris.size();
        tris.push_back(Triangle{{a, b, i}, {nb, kNone, kNone}, true});
        if (nb != kNone) {
          for (std::size_t& back : tris[nb].n) {
            if (back == t) back = created;
          }
        }
        by_start[a] = created;
      }
    }
    for (std::size_t t = first_new; t < tris.size(); ++t) {
      // Edge (b, p) of (a, b, p) is edge (p, b) of the new triangle that starts at b; the
      // boundary of a star-shaped cavity is one closed loop, so that triangle exists.
      const std::size_t u = by_start[tris[t].v[1]];
      if (u == kNone) throw std::logic_error("triangulate: cavity boundary is not closed");
      tris[t].n[1] = u;
      tris[u].n[2] = t;
    }
    for (std::size_t t = first_new; t < tris.size(); ++t) by_start[tris[t].v[0]] = kNone;
    for (const std::size_t t : cavity) tris[t].alive = false;
    for (const std::size_t t : touched) in[t] = 0;
    last = tris.size() - 1;
  }

  std::vector<std::array<std::size_t, 3>> out;
  for (const Triangle& t : tris) {
    if (t.alive && t.v[0] < count && t.v[1] < count && t.v[2] < count) out.push_back(t.v);
  }
  if (out.empty()) throw std::invalid_argument("triangulate: all points are collinear");
  return out;
}

}  // namespace rtt::field::detail
