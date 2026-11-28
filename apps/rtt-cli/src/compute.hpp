#pragma once

// rtt trace, rtt analyze, rtt optimize and rtt nonseq (ADR 0052, points 2 to 5; ADR 0057),
// part of rtt::cli::run.

#include <ostream>
#include <string>
#include <vector>

#include "rtt/trace/run_control.hpp"

namespace rtt::cli {

/// rtt trace ..., rtt analyze <kind> ..., rtt optimize ... or rtt nonseq ... with the arguments
/// including the command; `cancel` stops the computation (exit 130). The exit code of ADR 0052,
/// point 4.
[[nodiscard]] int run_compute(const std::vector<std::string>& args,
                              std::ostream& out,
                              std::ostream& err,
                              const trace::CancelToken& cancel);

}  // namespace rtt::cli
