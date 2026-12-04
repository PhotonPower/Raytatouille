add_library(rtt_coating
  src/transfer_matrix.cpp src/thickness.cpp src/ideal.cpp src/tabulated.cpp src/catalog.cpp
  src/bsdf.cpp)
add_library(rtt::coating ALIAS rtt_coating)
target_include_directories(rtt_coating PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
# Layer physics (docs/architecture.md): only rtt-math and rtt-json; indices are passed in, no
# rtt-material.
# nlohmann-json via rtt-json reads the coating and BSDF catalogues (ADR 0019, ADR 0020, ADR 0060).
target_link_libraries(rtt_coating PUBLIC rtt::math PRIVATE rtt::json nlohmann_json::nlohmann_json)
rtt_target_defaults(rtt_coating LIBRARY)

if(RTT_BUILD_TESTS)
  rtt_add_test(rtt_coating_tests
    SOURCES tests/test_transfer_matrix.cpp tests/test_coatings.cpp tests/test_catalog.cpp
            tests/test_bsdf_catalog.cpp
    LIBS rtt::coating rtt::polar)  # rtt-polar only in the tests: zero layers = Fresnel (#56)
  target_compile_definitions(rtt_coating_tests PRIVATE
    RTT_CATALOG_DIR="${PROJECT_SOURCE_DIR}/tests/catalogs")
endif()
