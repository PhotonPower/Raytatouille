// Sampling of the scattering in the volume (ADR 0062, point 2 and acceptance case 6): the free
// path, the Henyey-Greenstein deflection in the stable form against [MCML] Eq. (3.19), its mean
// cosine, and the new direction.

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>

#include "rtt/math/philox.hpp"
#include "rtt/math/types.hpp"
#include "rtt/nonseq/volume.hpp"

using rtt::math::Vec3;
using namespace rtt::nonseq;

namespace {

constexpr double kPi = std::numbers::pi;

}  // namespace

TEST_CASE("volume: the free path is -ln(1 - xi) / mu_s with P{s >= x} = exp(-mu_s x)",
          "[nonseq][volume]") {
  // [MCML] Eqs. (3.7), (3.9a). xi = 0 gives s = 0 (finite), and s grows monotonically.
  CHECK(free_path(0.5, 0.0) == 0.0);
  CHECK(std::abs(free_path(2.0, 1.0 - std::exp(-3.0)) - 1.5) < 1e-14);  // exp(-mu_s s) = exp(-3)
  double previous = -1.0;
  for (int k = 0; k < 1000; ++k) {
    const double s = free_path(0.25, k / 1000.0);
    CHECK(s > previous);
    previous = s;
  }
  // Mean free path 1 / mu_s: the midpoint rule over xi; the integrand -ln(1 - xi) has a
  // logarithmic singularity at 1, so the error is of the order ln(N) / N (tolerance 1e-4).
  constexpr int kN = 1000000;
  double mean = 0.0;
  for (int k = 0; k < kN; ++k) mean += free_path(4.0, (k + 0.5) / kN);
  mean /= kN;
  CHECK(std::abs(mean - 0.25) < 1e-4 * 0.25);
}

TEST_CASE("volume: the stable Henyey-Greenstein cosine equals [MCML] Eq. (3.19)",
          "[nonseq][volume]") {
  // The algebraic identity of ADR 0062 ("Hergeleitet"); the rounding of Eq. (3.19) itself is at
  // most 1e-16 / |g| times the condition of its two terms, so for |g| >= 0.3 the two agree to
  // 1e-9 also at g = 0.99, where 1 - g + 2 g xi >= 0.01.
  for (const double g : {-0.99, -0.9, -0.5, -0.3, 0.3, 0.5, 0.9, 0.99}) {
    for (int k = 0; k <= 200; ++k) {
      const double xi = std::min(k / 200.0, 1.0 - 1e-12);
      INFO("g = " << g << ", xi = " << xi);
      CHECK(std::abs(henyey_greenstein_cosine(g, xi) - henyey_greenstein_cosine_mcml(g, xi)) <
            1e-9);
    }
  }
}

TEST_CASE("volume: the stable form is continuous at g = 0", "[nonseq][volume]") {
  // g = 0 is isotropic: cos theta = 2 xi - 1. For small g the exact value differs from that by
  // O(g) (the derivative in g is bounded by 4 for |g| <= 0.01), where Eq. (3.19) itself would
  // lose all digits (a cancellation of 1e-16 / g, at g = 1e-14 an error of 1e-2).
  for (int k = 0; k <= 100; ++k) {
    const double xi = k / 101.0;
    CHECK(henyey_greenstein_cosine(0.0, xi) == 2.0 * xi - 1.0);
    for (const double g : {1e-14, -1e-14, 1e-9, -1e-9, 1e-5, -1e-5}) {
      INFO("g = " << g << ", xi = " << xi);
      CHECK(std::abs(henyey_greenstein_cosine(g, xi) - (2.0 * xi - 1.0)) <= 4.0 * std::abs(g));
    }
  }
}

TEST_CASE("volume: the Henyey-Greenstein cosine is in [-1, 1] and increases with xi",
          "[nonseq][volume]") {
  for (const double g : {-0.99, -0.5, 0.0, 1e-12, 0.5, 0.99}) {
    double previous = -2.0;
    for (int k = 0; k < 2000; ++k) {
      const double c = henyey_greenstein_cosine(g, k / 2000.0);
      INFO("g = " << g << ", k = " << k);
      CHECK(c >= -1.0);
      CHECK(c <= 1.0);
      CHECK(c >= previous);
      previous = c;
    }
  }
  CHECK(henyey_greenstein_cosine(0.7, 0.0) == -1.0);  // the end points: xi = 0 gives cos = -1
}

TEST_CASE("ADR 0062, case 6: the mean cosine is g, with Philox draws within 4 sigma",
          "[nonseq][volume][acceptance]") {
  // <cos theta> = g ([MCML], text after Eq. (3.18); PBRT 4ed, Eq. (11.19)). The Legendre moments
  // of the Henyey-Greenstein function are g^l, so E[cos^2] = (1 + 2 g^2) / 3 and
  // Var(cos) = (1 - g^2) / 3 (E[P_2] = g^2 with P_2 = (3 cos^2 - 1) / 2); sigma of the mean of N
  // draws is sqrt((1 - g^2) / (3 N)). Counter values are consecutive, the key fixed.
  constexpr std::uint32_t kN = 1000000;
  const rtt::math::PhiloxKey key{20260608U, 494U};
  for (const double g : {0.0, -0.3, 0.3, -0.9, 0.9, -0.99, 0.99}) {
    double sum = 0.0;
    double sum_mcml = 0.0;
    for (std::uint32_t i = 0; i < kN; ++i) {
      const auto words = rtt::math::philox4x32_10({i, 0U, 0U, 0U}, key);
      const double xi = rtt::math::uniform53(words[0], words[1]);
      sum += henyey_greenstein_cosine(g, xi);
      sum_mcml += henyey_greenstein_cosine_mcml(g, xi);
    }
    const double sigma = std::sqrt((1.0 - g * g) / (3.0 * kN));
    INFO("g = " << g << ", mean " << sum / kN << ", sigma " << sigma);
    CHECK(std::abs(sum / kN - g) < 4.0 * sigma);
    // the same draws through Eq. (3.19) literally (g = 0 has no cancellation)
    CHECK(std::abs(sum / kN - sum_mcml / kN) < 1e-9);
  }
}

TEST_CASE("volume: deflect() gives a unit vector at the angle theta about k", "[nonseq][volume]") {
  const std::array<Vec3, 5> ks{Vec3(0.0, 0.0, 1.0), Vec3(0.0, 0.0, -1.0), Vec3(1.0, 0.0, 0.0),
                               Vec3(0.0, 1.0, 0.0), Vec3(1.0, 2.0, -3.0).normalized()};
  for (const Vec3& k : ks) {
    for (const double c : {-1.0, -0.6, 0.0, 0.3, 0.999999, 1.0}) {
      for (const double psi : {0.0, 1.0, 2.5, 4.0, 6.0}) {
        const Vec3 d = deflect(k, c, psi);
        INFO("c = " << c << ", psi = " << psi);
        CHECK(std::abs(d.norm() - 1.0) < 1e-14);
        CHECK(std::abs(d.dot(k) - c) < 1e-14);
      }
    }
  }
  // The azimuth runs around k: psi and psi + pi give opposite transverse parts.
  const Vec3 k(0.0, 0.0, 1.0);
  const Vec3 a = deflect(k, 0.5, 0.7);
  const Vec3 b = deflect(k, 0.5, 0.7 + kPi);
  CHECK((a + b - 2.0 * 0.5 * k).norm() < 1e-14);
  CHECK((a - b).norm() > 1.0);  // guard: not the same vector
}
