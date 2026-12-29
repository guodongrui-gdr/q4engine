# Q4Engine Core Runtime Layer (layer 1):
#   model_spec, model_registry, fast_loader, arena, dtype, weight_budget,
#   session, scheduler, spec_drafter, server, app_backend.
# Zero dependencies on ops/, tokenizer/, models/*, or apps/.

get_filename_component(Q4_CORE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
get_filename_component(Q4_CORE_ENGINE_DIR "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(Q4_CORE_TESTS_DIR "${Q4_CORE_ROOT}/tests/native")

include("${CMAKE_CURRENT_LIST_DIR}/helpers.cmake")
find_package(Threads REQUIRED)

set(Q4_CORE_SOURCES
  "${Q4_CORE_ENGINE_DIR}/core/json.cpp"
  "${Q4_CORE_ENGINE_DIR}/core/model_spec.cpp"
  "${Q4_CORE_ENGINE_DIR}/core/image_decode.cpp"
  "${Q4_CORE_ENGINE_DIR}/core/fast_loader.cu"
  "${Q4_CORE_ENGINE_DIR}/core/session.cpp"
  "${Q4_CORE_ENGINE_DIR}/core/scheduler.cpp"
  "${Q4_CORE_ENGINE_DIR}/core/http_codec.cpp"
  "${Q4_CORE_ENGINE_DIR}/core/request_trace.cpp"
  "${Q4_CORE_ENGINE_DIR}/core/server.cpp"
  "${Q4_CORE_ENGINE_DIR}/core/kv_tier/l2_host_tier.cpp"
  "${Q4_CORE_ENGINE_DIR}/core/kv_tier/l4_remote_tier.cpp"
  "${Q4_CORE_ENGINE_DIR}/core/kv_tier/coordinator.cpp"
)

set_source_files_properties("${Q4_CORE_ENGINE_DIR}/core/fast_loader.cu" PROPERTIES
  LANGUAGE CXX
)

add_library(q4_engine_core STATIC ${Q4_CORE_SOURCES})
q4_apply_common_options(q4_engine_core)

if(Q4_CUDA)
  target_compile_definitions(q4_engine_core PUBLIC Q4_ENGINE_WITH_CUDA=1)
  target_link_libraries(q4_engine_core PUBLIC
    q4_model
    Threads::Threads
    CUDA::cudart
  )
else()
  target_link_libraries(q4_engine_core PUBLIC
    q4_model
    Threads::Threads
  )
endif()

target_include_directories(q4_engine_core PUBLIC
  "${Q4_CORE_ROOT}/native"
  "${Q4_CORE_ENGINE_DIR}"
)

# Expose the runtime target under both names.
if(NOT TARGET q4_engine_runtime)
  add_library(q4_engine_runtime INTERFACE)
  target_link_libraries(q4_engine_runtime INTERFACE q4_engine_core)
endif()

unset(Q4_CORE_SOURCES)
unset(Q4_CORE_ENGINE_DIR)

if(BUILD_TESTING)
  add_executable(engine_runtime_test "${Q4_CORE_TESTS_DIR}/engine_runtime_test.cpp")
  q4_apply_common_options(engine_runtime_test)
  target_link_libraries(engine_runtime_test PRIVATE q4_engine_core)
  add_test(NAME engine_runtime_test COMMAND engine_runtime_test)

  add_executable(engine_kv_tier_test "${Q4_CORE_TESTS_DIR}/engine_kv_tier_test.cpp")
  q4_apply_common_options(engine_kv_tier_test)
  target_link_libraries(engine_kv_tier_test PRIVATE q4_engine_core)
  add_test(NAME engine_kv_tier_test COMMAND engine_kv_tier_test)

  add_executable(engine_core_utils_test "${Q4_CORE_TESTS_DIR}/engine_core_utils_test.cpp")
  q4_apply_common_options(engine_core_utils_test)
  target_link_libraries(engine_core_utils_test PRIVATE q4_engine_core)
  add_test(NAME engine_core_utils_test COMMAND engine_core_utils_test)

  add_executable(engine_console_test "${Q4_CORE_TESTS_DIR}/test_console_engine.cpp")
  q4_apply_common_options(engine_console_test)
  target_link_libraries(engine_console_test PRIVATE q4_engine_core)
  add_test(NAME engine_console_test COMMAND engine_console_test)
endif()

unset(Q4_CORE_TESTS_DIR)
unset(Q4_CORE_ROOT)
