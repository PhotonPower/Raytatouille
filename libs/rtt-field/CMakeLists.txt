# Field tracing (ADR 0059), layer Auswertung next to rtt-analysis and independent of it.
# One file per line, sorted: parallel PRs then add lines at different places and do not
# conflict in these lists.
add_library(rtt_field
  src/chain.cpp
  src/cloud.cpp
  src/delaunay.cpp
  src/edge.cpp
  src/erfc_diagonal.cpp
  src/fft.cpp
  src/field.cpp
  src/focus.cpp
  src/fourier.cpp
  src/geometric.cpp
  src/lpia.cpp
  src/mesh.cpp
  src/pft.cpp
  src/plan.cpp
  src/propagation.cpp
  src/rays.cpp
  src/selection.cpp
  src/sft.cpp
  src/simplex.cpp
  src/system.cpp
  src/types.cpp)
add_library(rtt::field ALIAS rtt_field)
target_include_directories(rtt_field PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(rtt_field PUBLIC rtt::trace rtt::compile rtt::math
  PRIVATE rtt::diagnostics rtt::paraxial rtt::pocketfft)
rtt_target_defaults(rtt_field LIBRARY)

if(RTT_BUILD_TESTS)
  # rtt::json only reads the reference files of Fieldtracing in the tests (ADR 0059, point 9);
  # rtt::io loads the reference systems, and rtt::analysis gives the OPD that the phase of the
  # field from rays is checked against (#467). Neither is a dependency of the library.
  rtt_add_test(rtt_field_tests
    SOURCES
      tests/field_reference.cpp
      tests/test_chain.cpp
      tests/test_cloud.cpp
      tests/test_debye_cloud.cpp
      tests/test_debye_psf.cpp
      tests/test_edge.cpp
      tests/test_fft.cpp
      tests/test_field.cpp
      tests/test_focus.cpp
      tests/test_field_reference.cpp
      tests/test_fourier.cpp
      tests/test_geometric.cpp
      tests/test_lpia.cpp
      tests/test_mesh.cpp
      tests/test_pft.cpp
      tests/test_plan.cpp
      tests/test_propagation.cpp
      tests/test_rays.cpp
      tests/test_selection.cpp
      tests/test_sft.cpp
      tests/test_system.cpp
      tests/test_types.cpp
    LIBS rtt::field rtt::json rtt::io rtt::analysis rtt::material)
  # the internal simplex (src/simplex.hpp) is tested directly against textbook answers (#471),
  # erfc on the diagonal (src/erfc_diagonal.hpp) against the Fresnel integrals (#472)
  target_include_directories(rtt_field_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
endif()
