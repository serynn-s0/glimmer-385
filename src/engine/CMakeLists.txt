add_library(glimmer385_engine STATIC
    tokenizer.cpp
    engine.hip
    hybrid_prefill_adapter.cpp
)
target_link_libraries(glimmer385_engine PUBLIC glimmer385_model glimmer385_gpu glimmer385_npu glimmer385_hybrid)

add_executable(glimmer-cli
    ../cli/main.cpp
)
target_link_libraries(glimmer-cli PRIVATE glimmer385_engine)

add_executable(glimmer-server
    ../cli/server.cpp
)
target_link_libraries(glimmer-server PRIVATE glimmer385_engine glimmer385_hybrid glimmer385_model glimmer385_npu)
