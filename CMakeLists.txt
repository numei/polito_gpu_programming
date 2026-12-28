cmake_minimum_required(VERSION 3.18)
project(polito_gpu_programming LANGUAGES CXX)

option(LBVH_ENABLE_CUDA "Build the CUDA LBVH construction library and optional GPU tests" OFF)
if(LBVH_ENABLE_CUDA)
    enable_language(CUDA)
endif()

add_library(lbvh
    src/build.cpp
    src/dataset.cpp
    src/query.cpp
    src/validate.cpp
)
target_include_directories(lbvh PUBLIC include)
target_compile_features(lbvh PUBLIC cxx_std_17)

if(LBVH_ENABLE_CUDA)
    add_library(lbvh_c1 src/build_c1.cu)
    target_link_libraries(lbvh_c1 PUBLIC lbvh)
    target_compile_features(lbvh_c1 PUBLIC cuda_std_17)
endif()

add_executable(lbvh_cpu apps/lbvh_cpu.cpp)
target_link_libraries(lbvh_cpu PRIVATE lbvh)

include(CTest)
if(BUILD_TESTING)
    foreach(name IN ITEMS types dataset build query validate pipeline)
        add_executable(${name}_test tests/${name}_test.cpp)
        target_link_libraries(${name}_test PRIVATE lbvh)
        add_test(NAME ${name} COMMAND ${name}_test)
    endforeach()
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/Testing/cli")
    add_test(NAME cli COMMAND ${CMAKE_COMMAND} -DAPP=$<TARGET_FILE:lbvh_cpu>
             -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_test.cmake
             WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/Testing/cli")
    if(LBVH_ENABLE_CUDA)
        add_executable(device_tree_test tests/device_tree_test.cu)
        target_link_libraries(device_tree_test PRIVATE lbvh)
        set_target_properties(device_tree_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
        add_test(NAME device_tree COMMAND device_tree_test)

        add_executable(build_c1_test tests/build_c1_test.cu)
        target_link_libraries(build_c1_test PRIVATE lbvh_c1)
        add_test(NAME build_c1 COMMAND build_c1_test)
    endif()
endif()
