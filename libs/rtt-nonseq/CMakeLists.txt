# Non-sequential ray tracing (ADR 0057): scene with bodies and generated mantles, BVH,
# sources, trace core, and the run from the section "nonsequential" of the model.
add_library(rtt_nonseq src/bvh.cpp src/mesh.cpp src/scatter.cpp src/scene.cpp src/setup.cpp src/source.cpp
  src/trace.cpp src/volume.cpp)
add_library(rtt::nonseq ALIAS rtt_nonseq)
target_include_directories(rtt_nonseq PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(rtt_nonseq PUBLIC rtt::trace rtt::compile rtt::geom rtt::math rtt::model
  rtt::diagnostics PRIVATE TBB::tbb)
rtt_target_defaults(rtt_nonseq LIBRARY)

if(RTT_BUILD_TESTS)
  rtt_add_test(rtt_nonseq_tests
    SOURCES tests/test_bvh.cpp tests/test_detector.cpp tests/test_scene.cpp tests/test_setup.cpp
            tests/test_source.cpp tests/test_trace.cpp tests/test_m9_acceptance.cpp
            tests/test_scatter.cpp tests/test_scatter_models.cpp
            tests/test_scatter_tables.cpp tests/test_mesh.cpp
            tests/test_mesh_scene.cpp tests/test_volume.cpp tests/test_volume_trace.cpp
    # rtt::io loads the reference systems m9/ in the tests and rtt::io_results writes the results
    # for the comparison of thread counts; the library depends on neither.
    LIBS rtt::nonseq rtt::trace rtt::io rtt::io_results rtt::model_test_support TBB::tbb)
endif()
