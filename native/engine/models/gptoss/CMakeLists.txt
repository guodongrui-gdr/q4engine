# Q4Engine OpenAI gpt-oss (MXFP4 MoE + Alternating SWA-128 / Global GQA) Model Plugin (layer 4):
# Defines gpt-oss weights, full 36-layer gpt-oss engine, and registered
# CUDA backend plugin target.

get_filename_component(Q4_GPTOSS_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../.." ABSOLUTE)
get_filename_component(Q4_GPTOSS_DIR "${CMAKE_CURRENT_LIST_DIR}" ABSOLUTE)
set(Q4_GPTOSS_TESTS_DIR "${Q4_GPTOSS_ROOT}/tests/native")

include("${Q4_GPTOSS_ROOT}/native/engine/cmake/helpers.cmake")

set(Q4_GPTOSS_MODEL_DIR ""
  CACHE PATH "Path to gpt-oss-120b model directory")

if(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
  set(Q4_GPTOSS_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
else()
  set(Q4_GPTOSS_CUDA_ARCHITECTURES "120-real")
endif()

function(_q4_gptoss_add_lib target src)
  add_library(${target} STATIC "${src}")
  if(NOT Q4_CUDA)
    set_source_files_properties("${src}" PROPERTIES LANGUAGE CXX)
  endif()
  q4_apply_common_options(${target})
  if(Q4_CUDA)
    set_target_properties(${target} PROPERTIES
      CUDA_ARCHITECTURES "${Q4_GPTOSS_CUDA_ARCHITECTURES}"
    )
    target_compile_definitions(${target} PUBLIC Q4_ENGINE_WITH_CUDA=1)
  endif()
  target_include_directories(${target} PUBLIC "${Q4_GPTOSS_ROOT}/native")
endfunction()

function(_q4_gptoss_add_cpu_test target src)
  add_executable(${target} "${src}")
  q4_apply_common_options(${target})
  target_include_directories(${target} PRIVATE "${Q4_GPTOSS_ROOT}/native")
endfunction()

function(_q4_gptoss_add_gpu_test target src)
  add_executable(${target} "${src}")
  q4_apply_common_options(${target})
  set_target_properties(${target} PROPERTIES
    CUDA_ARCHITECTURES "${Q4_GPTOSS_CUDA_ARCHITECTURES}"
  )
  target_include_directories(${target} PRIVATE
    "${Q4_GPTOSS_ROOT}/native"
    "${Q4_GPTOSS_ROOT}/native/engine"
  )
  target_compile_definitions(${target} PRIVATE Q4_ENGINE_WITH_CUDA=1)
endfunction()

# ------------------------------------------------------------------------------
# Model plugin static libraries
# ------------------------------------------------------------------------------
_q4_gptoss_add_lib(q4_engine_gptoss_weights "${Q4_GPTOSS_DIR}/weights.cu")
target_link_libraries(q4_engine_gptoss_weights PUBLIC q4_engine_core)
if(Q4_CUDA)
  target_link_libraries(q4_engine_gptoss_weights PUBLIC CUDA::cublas)
endif()

_q4_gptoss_add_lib(q4_engine_gptoss "${Q4_GPTOSS_DIR}/engine.cu")
target_link_libraries(q4_engine_gptoss PUBLIC
  q4_engine_gptoss_weights
  q4_engine_ops
)

set_source_files_properties("${Q4_GPTOSS_DIR}/cuda_backend.cu" PROPERTIES LANGUAGE CXX)
add_library(q4_engine_gptoss_backend STATIC "${Q4_GPTOSS_DIR}/cuda_backend.cu")
q4_apply_common_options(q4_engine_gptoss_backend)
target_include_directories(q4_engine_gptoss_backend PUBLIC
  "${Q4_GPTOSS_ROOT}/native"
  "${Q4_GPTOSS_ROOT}/native/engine"
)
target_link_libraries(q4_engine_gptoss_backend PUBLIC q4_engine_gptoss)
if(Q4_CUDA)
  target_compile_definitions(q4_engine_gptoss_backend PUBLIC
    Q4_ENGINE_WITH_CUDA=1
    Q4_ENGINE_LINK_CUDA=1
  )
endif()

set_property(GLOBAL APPEND PROPERTY Q4_MODEL_BACKEND_TARGETS q4_engine_gptoss_backend)

# ------------------------------------------------------------------------------
# Pure-CPU unit tests (registered when present; auto-labeled cpu by engine CMakeLists)
# ------------------------------------------------------------------------------
if(BUILD_TESTING)
  if(EXISTS "${Q4_GPTOSS_TESTS_DIR}/engine_gptoss_weights_test.cpp")
    _q4_gptoss_add_cpu_test(engine_gptoss_weights_test
      "${Q4_GPTOSS_TESTS_DIR}/engine_gptoss_weights_test.cpp")
    target_link_libraries(engine_gptoss_weights_test PRIVATE q4_engine_gptoss_weights)
    if(Q4_GPTOSS_MODEL_DIR AND EXISTS "${Q4_GPTOSS_MODEL_DIR}/model.safetensors.index.json")
      add_test(NAME engine_gptoss_weights_test
        COMMAND engine_gptoss_weights_test "${Q4_GPTOSS_MODEL_DIR}")
    else()
      add_test(NAME engine_gptoss_weights_test COMMAND engine_gptoss_weights_test)
    endif()
  endif()

  if(EXISTS "${Q4_GPTOSS_TESTS_DIR}/engine_gptoss_test.cpp")
    _q4_gptoss_add_cpu_test(engine_gptoss_test
      "${Q4_GPTOSS_TESTS_DIR}/engine_gptoss_test.cpp")
    target_link_libraries(engine_gptoss_test PRIVATE q4_engine_gptoss)
    add_test(NAME engine_gptoss_test COMMAND engine_gptoss_test)
  endif()

  if(EXISTS "${Q4_GPTOSS_TESTS_DIR}/engine_gptoss_backend_test.cpp")
    _q4_gptoss_add_cpu_test(engine_gptoss_backend_test
      "${Q4_GPTOSS_TESTS_DIR}/engine_gptoss_backend_test.cpp")
    target_include_directories(engine_gptoss_backend_test PRIVATE "${Q4_GPTOSS_ROOT}/native/engine")
    # The dry-run budget dispatcher also references the Qwen4 fallback estimator.
    target_link_libraries(engine_gptoss_backend_test PRIVATE
      q4_engine_gptoss_backend
      q4_engine_weights
    )
    add_test(NAME engine_gptoss_backend_test COMMAND engine_gptoss_backend_test)
  endif()
endif()

# ------------------------------------------------------------------------------
# GPU tests (registered when present; auto-labeled gpu by engine CMakeLists)
# ------------------------------------------------------------------------------
if(Q4_CUDA AND BUILD_TESTING AND EXISTS "${Q4_GPTOSS_TESTS_DIR}/engine_gptoss_gpu_test.cu")
  _q4_gptoss_add_gpu_test(engine_gptoss_gpu_test
    "${Q4_GPTOSS_TESTS_DIR}/engine_gptoss_gpu_test.cu")
  target_link_libraries(engine_gptoss_gpu_test PRIVATE
    q4_engine_gptoss_backend
    q4_engine_ops
    q4_engine_weights
  )
  if(Q4_GPTOSS_MODEL_DIR AND EXISTS "${Q4_GPTOSS_MODEL_DIR}/model.safetensors.index.json")
    add_test(NAME engine_gptoss_gpu_test
      COMMAND engine_gptoss_gpu_test "${Q4_GPTOSS_MODEL_DIR}")
  else()
    add_test(NAME engine_gptoss_gpu_test COMMAND engine_gptoss_gpu_test)
  endif()
endif()

unset(Q4_GPTOSS_CUDA_ARCHITECTURES)
unset(Q4_GPTOSS_TESTS_DIR)
unset(Q4_GPTOSS_DIR)
unset(Q4_GPTOSS_ROOT)
