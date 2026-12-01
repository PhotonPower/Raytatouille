#include <nanobind/nanobind.h>

#include "bindings.hpp"

NB_MODULE(_core, m) {
  m.doc() =
      "C++ core of raytatouille (ADR 0002). Use the package raytatouille; this module is "
      "private. Units: lengths in mm, wavelengths in um (vacuum), angles in degree where the "
      "name ends in _deg, temperature in degC, pressure in atm.";
  rtt::py::register_errors(m);
  rtt::py::bind_model(m);
  rtt::py::bind_edit(m);
  rtt::py::bind_compile(m);
  rtt::py::bind_paraxial(m);
  rtt::py::bind_trace(m);
  rtt::py::bind_analysis(m);
  rtt::py::bind_pupil(m);
  rtt::py::bind_jones(m);
  rtt::py::bind_psf(m);
  rtt::py::bind_field(m);
  rtt::py::bind_irradiance(m);
  rtt::py::bind_nonseq(m);
  rtt::py::bind_paths(m);
  rtt::py::bind_reports(m);
  rtt::py::bind_optim(m);
  rtt::py::bind_tolerance(m);
  rtt::py::bind_polar(m);
  rtt::py::bind_layout(m);
  rtt::py::bind_design(m);
  rtt::py::bind_result_methods(m);  // after all result classes
}
