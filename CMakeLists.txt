cmake_minimum_required(VERSION 3.24)
project(glimmer385 LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

# Exclusively target Strix Halo Radeon 8050S (gfx1151) + Zen 5 host
set(CMAKE_HIP_ARCHITECTURES "gfx1151" CACHE STRING "Target GPU architecture" FORCE)

if(NOT DEFINED ROCM_PATH)
    set(ROCM_PATH "/opt/rocm")
endif()

list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")

find_package(hip REQUIRED)
find_package(Threads REQUIRED)
find_library(HSA_RUNTIME_LIB hsa-runtime64 PATHS "${ROCM_PATH}/lib" REQUIRED)

add_library(glimmer385_common INTERFACE)
target_include_directories(glimmer385_common INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${ROCM_PATH}/include"
    "${ROCM_PATH}/include/hsa"
)
target_compile_options(glimmer385_common INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=znver5 -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wall -Wextra>
)
target_link_libraries(glimmer385_common INTERFACE hip::host "${HSA_RUNTIME_LIB}" Threads::Threads)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/CMakeLists.txt")
    add_subdirectory(src)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/CMakeLists.txt")
    add_subdirectory(benchmarks)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    enable_testing()
    add_subdirectory(tests)
endif()
