# Field tracing (ADR 0059), layer Auswertung next to rtt-analysis and independent of it.
# One file per line, sorted: parallel PRs then add lines at different places and do not
# conflict in these lists.
add_library(rtt_field
  src/delaunay.cpp
  src/fft.cpp
  src/fourier.cpp
  src/mesh.cpp
  src/propagation.cpp
  src/types.cpp)
add_library(rtt::field ALIAS rtt_field)
target_include_directories(rtt_field PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(rtt_field PUBLIC rtt::math PRIVATE rtt::pocketfft)
rtt_target_defaults(rtt_field LIBRARY)

if(RTT_BUILD_TESTS)
  # rtt::json only reads the reference files of Fieldtracing in the tests (ADR 0059, point 9).
  rtt_add_test(rtt_field_tests
    SOURCES
      tests/field_reference.cpp
      tests/test_fft.cpp
      tests/test_field_reference.cpp
      tests/test_fourier.cpp
      tests/test_mesh.cpp
      tests/test_propagation.cpp
      tests/test_types.cpp
    LIBS rtt::field rtt::json)
endif()
