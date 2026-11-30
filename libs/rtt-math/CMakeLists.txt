add_library(rtt_math src/isometry.cpp src/philox.cpp src/quadrature.cpp src/zernike.cpp)
add_library(rtt::math ALIAS rtt_math)
target_include_directories(rtt_math PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(rtt_math PUBLIC Eigen3::Eigen)
rtt_target_defaults(rtt_math LIBRARY)

if(RTT_BUILD_TESTS)
  rtt_add_test(rtt_math_tests
    SOURCES tests/test_units.cpp tests/test_isometry.cpp tests/test_complex.cpp
            tests/test_bessel.cpp tests/test_fp_contract.cpp tests/test_zernike.cpp
            tests/test_philox.cpp tests/test_quadrature.cpp
    LIBS rtt::math)
endif()
