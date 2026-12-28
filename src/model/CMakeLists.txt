add_library(glimmer385_model STATIC
    g385_loader.cpp
)
target_link_libraries(glimmer385_model PUBLIC glimmer385_common glimmer385_npu)

add_executable(test_g385_loader
    test_g385_loader.cpp
)
target_link_libraries(test_g385_loader PRIVATE glimmer385_model glimmer385_gpu glimmer385_npu)
