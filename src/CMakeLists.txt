add_library(glimmer385_gpu STATIC
    gpu/w4a8_kernels.hip
)
target_link_libraries(glimmer385_gpu PUBLIC glimmer385_common)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/npu/CMakeLists.txt")
    add_subdirectory(npu)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/model/CMakeLists.txt")
    add_subdirectory(model)
endif()
