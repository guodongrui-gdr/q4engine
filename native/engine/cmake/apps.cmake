# Q4Engine Applications Layer (layer 5):
#   q4_cli, q4_serve, q4_bench (model-agnostic entry points).

get_filename_component(Q4_APPS_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
get_filename_component(Q4_APPS_ENGINE_DIR "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

include("${CMAKE_CURRENT_LIST_DIR}/helpers.cmake")

if(NOT TARGET q4_engine_core)
  include("${CMAKE_CURRENT_LIST_DIR}/core.cmake")
endif()

if(NOT TARGET q4_engine_tokenizer)
  include("${CMAKE_CURRENT_LIST_DIR}/tokenizer.cmake")
endif()

if(NOT TARGET q4_engine_weights)
  include("${CMAKE_CURRENT_LIST_DIR}/models.cmake")
endif()

add_library(q4_apps_common STATIC
  "${Q4_APPS_ENGINE_DIR}/apps/common_cli.cpp"
)
q4_apply_common_options(q4_apps_common)
target_include_directories(q4_apps_common PUBLIC
  "${Q4_APPS_ROOT}/native"
  "${Q4_APPS_ENGINE_DIR}"
)
target_link_libraries(q4_apps_common PUBLIC
  q4_engine_core
)

function(q4_configure_app_target target)
  target_compile_definitions(${target} PRIVATE Q4_PROJECT_VERSION="${PROJECT_VERSION}")
  q4_apply_common_options(${target})
  target_include_directories(${target} PRIVATE
    "${Q4_APPS_ROOT}/native"
    "${Q4_APPS_ENGINE_DIR}"
  )
  target_link_libraries(${target} PRIVATE
    q4_apps_common
    q4_engine_tokenizer
    q4_engine_weights
  )
endfunction()

add_executable(q4_cli "${Q4_APPS_ENGINE_DIR}/apps/cli.cpp")
q4_configure_app_target(q4_cli)

add_executable(q4_serve "${Q4_APPS_ENGINE_DIR}/apps/serve.cpp")
q4_configure_app_target(q4_serve)

add_executable(q4_weight_io EXCLUDE_FROM_ALL "${Q4_APPS_ENGINE_DIR}/apps/weight_io.cpp")
q4_apply_common_options(q4_weight_io)
target_link_libraries(q4_weight_io PRIVATE q4_engine_core)

add_executable(q4_bench
  "${Q4_APPS_ENGINE_DIR}/apps/bench.cpp"
  "${Q4_APPS_ENGINE_DIR}/apps/bench_common.cpp"
  "${Q4_APPS_ENGINE_DIR}/apps/bench_suite_core.cpp"
  "${Q4_APPS_ENGINE_DIR}/apps/bench_suite_spec.cpp"
  "${Q4_APPS_ENGINE_DIR}/apps/bench_suite_muse.cpp"
  "${Q4_APPS_ENGINE_DIR}/apps/bench_suite_hy41.cpp"
  "${Q4_APPS_ENGINE_DIR}/apps/bench_suite_gptoss.cpp"
)
q4_configure_app_target(q4_bench)

# Link all registered SM120 model backend plugins into the app binaries when Q4_CUDA is ON.
# engine_apps_test intentionally remains CPU-only to test the unlinked factory guard.
get_property(_q4_model_backends GLOBAL PROPERTY Q4_MODEL_BACKEND_TARGETS)
if(Q4_CUDA AND _q4_model_backends)
  foreach(_q4_app IN ITEMS q4_cli q4_serve q4_bench)
    target_link_libraries(${_q4_app} PRIVATE ${_q4_model_backends})
    target_compile_definitions(${_q4_app} PRIVATE Q4_ENGINE_LINK_CUDA=1)
  endforeach()
  unset(_q4_app)
endif()
unset(_q4_model_backends)

if(BUILD_TESTING)
  add_executable(engine_apps_test "${Q4_APPS_ROOT}/tests/native/engine_apps_test.cpp")
  q4_configure_app_target(engine_apps_test)
  target_compile_definitions(engine_apps_test PRIVATE
    Q4_CLI_BIN="$<TARGET_FILE:q4_cli>"
    Q4_SERVE_BIN="$<TARGET_FILE:q4_serve>"
    Q4_BENCH_BIN="$<TARGET_FILE:q4_bench>"
  )
  add_dependencies(engine_apps_test q4_cli q4_serve q4_bench)
  add_test(NAME engine_apps_test COMMAND engine_apps_test)

  add_executable(engine_extensibility_test
    "${Q4_APPS_ROOT}/tests/native/engine_extensibility_test.cpp"
  )
  q4_apply_common_options(engine_extensibility_test)
  target_include_directories(engine_extensibility_test PRIVATE
    "${Q4_APPS_ROOT}/native"
    "${Q4_APPS_ENGINE_DIR}"
  )
  target_link_libraries(engine_extensibility_test PRIVATE
    q4_engine_tokenizer
    q4_engine_weights
  )
  add_test(NAME engine_extensibility_test COMMAND engine_extensibility_test)
endif()

unset(Q4_APPS_ENGINE_DIR)
unset(Q4_APPS_ROOT)
