set(TARGET llama-app)

add_executable(${TARGET} llama.cpp)
set_target_properties(${TARGET} PROPERTIES OUTPUT_NAME llama)

target_link_libraries(${TARGET} PRIVATE
    llama-server-impl
    llama-cli-impl
    llama-completion-impl
    llama-bench-impl
    llama-batched-bench-impl
    llama-fit-params-impl
    llama-quantize-impl
    llama-perplexity-impl
)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

# Automatically add all files from the 'licenses' directory
file(GLOB EXTRA_LICENSES "${CMAKE_SOURCE_DIR}/licenses/LICENSE-*")

foreach(FILE_PATH ${EXTRA_LICENSES})
    get_filename_component(FILE_NAME "${FILE_PATH}" NAME)
    string(REGEX REPLACE "^LICENSE-" "" NAME "${FILE_NAME}")
    license_add_file("${NAME}" "${FILE_PATH}")
endforeach()

license_generate(${TARGET})

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()

# ── Distributed speculative decoding proxy ─────────────────────────
# GPU draft model → proxy orchestrator → CPU target model
# Issue: https://github.com/ggml-org/llama.cpp/issues/23982

set(DISTRIBUTED_SPEC_PROXY distributed-spec-proxy)

add_executable(${DISTRIBUTED_SPEC_PROXY}
    distributed-spec-proxy.cpp
)
set_target_properties(${DISTRIBUTED_SPEC_PROXY} PROPERTIES
    OUTPUT_NAME distributed-spec-proxy
)
target_compile_features(${DISTRIBUTED_SPEC_PROXY} PRIVATE cxx_std_17)

# Future: link against llama-server-impl when proxy becomes real
# target_link_libraries(${DISTRIBUTED_SPEC_PROXY} PRIVATE
#     llama-server-impl
#     llama-completion-impl
# )

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${DISTRIBUTED_SPEC_PROXY} RUNTIME)
endif()
