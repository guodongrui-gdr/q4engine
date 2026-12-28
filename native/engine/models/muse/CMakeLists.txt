# Q4Engine Muse Glimmer 1.5 30B (NVFP4 + DFlash2-16) Model Plugin (layer 4):
# Defines Muse weights, DFlash2-16 drafter, full Muse engine, and registered
# CUDA backend plugin target.

get_filename_component(Q4_MUSE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../.." ABSOLUTE)
get_filename_component(Q4_MUSE_DIR "${CMAKE_CURRENT_LIST_DIR}" ABSOLUTE)
set(Q4_MUSE_TESTS_DIR "${Q4_MUSE_ROOT}/tests/native")

include("${Q4_MUSE_ROOT}/native/engine/cmake/helpers.cmake")

set(Q4_MUSE_MODEL_DIR ""
  CACHE PATH "Path to Muse-Glimmer-1.5-30B-NVFP4 model directory")
set(Q4_MUSE_DFLASH2_MODEL_DIR ""
  CACHE PATH "Path to Muse-Glimmer-1.5-30B-NVFP4-assistant model directory")

if(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
  set(Q4_MUSE_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
else()
  set(Q4_MUSE_CUDA_ARCHITECTURES "120-real")
endif()

function(_q4_muse_add_lib target src)
  add_library(${target} STATIC "${src}")
  if(NOT Q4_CUDA)
    set_source_files_properties("${src}" PROPERTIES LANGUAGE CXX)
  endif()
  q4_apply_common_options(${target})
  if(Q4_CUDA)
    set_target_properties(${target} PROPERTIES
      CUDA_ARCHITECTURES "${Q4_MUSE_CUDA_ARCHITECTURES}"
    )
    target_compile_definitions(${target} PUBLIC Q4_ENGINE_WITH_CUDA=1)
  endif()
  target_include_directories(${target} PUBLIC "${Q4_MUSE_ROOT}/native")
endfunction()

function(_q4_muse_add_cpu_test target src)
  add_executable(${target} "${src}")
  q4_apply_common_options(${target})
  target_include_directories(${target} PRIVATE "${Q4_MUSE_ROOT}/native")
endfunction()

function(_q4_muse_add_gpu_test target src)
  add_executable(${target} "${src}")
  q4_apply_common_options(${target})
  set_target_properties(${target} PROPERTIES
    CUDA_ARCHITECTURES "${Q4_MUSE_CUDA_ARCHITECTURES}"
  )
  target_include_directories(${target} PRIVATE "${Q4_MUSE_ROOT}/native")
  target_compile_definitions(${target} PRIVATE Q4_ENGINE_WITH_CUDA=1)
endfunction()

# ------------------------------------------------------------------------------
# Model plugin static libraries
# ------------------------------------------------------------------------------
_q4_muse_add_lib(q4_engine_muse_weights "${Q4_MUSE_DIR}/weights.cu")
target_link_libraries(q4_engine_muse_weights PUBLIC q4_engine_core)
if(Q4_CUDA)
  target_link_libraries(q4_engine_muse_weights PUBLIC CUDA::cublas)
endif()

_q4_muse_add_lib(q4_engine_muse_dflash2 "${Q4_MUSE_DIR}/dflash2.cu")
target_compile_definitions(q4_engine_muse_dflash2 PUBLIC Q4_MUSE_HAS_DFLASH2=1)
target_link_libraries(q4_engine_muse_dflash2 PUBLIC
  q4_engine_muse_weights
  q4_engine_ops
)

_q4_muse_add_lib(q4_engine_muse "${Q4_MUSE_DIR}/engine.cu")
target_compile_definitions(q4_engine_muse PUBLIC Q4_MUSE_HAS_DFLASH2=1)
target_link_libraries(q4_engine_muse PUBLIC q4_engine_muse_dflash2)

set_source_files_properties("${Q4_MUSE_DIR}/cuda_backend.cu" PROPERTIES LANGUAGE CXX)
add_library(q4_engine_muse_backend STATIC "${Q4_MUSE_DIR}/cuda_backend.cu")
q4_apply_common_options(q4_engine_muse_backend)
target_include_directories(q4_engine_muse_backend PUBLIC
  "${Q4_MUSE_ROOT}/native"
  "${Q4_MUSE_ROOT}/native/engine"
)
target_link_libraries(q4_engine_muse_backend PUBLIC q4_engine_muse)
if(Q4_CUDA)
  target_compile_definitions(q4_engine_muse_backend PUBLIC
    Q4_ENGINE_WITH_CUDA=1
    Q4_ENGINE_LINK_CUDA=1
  )
endif()

set_property(GLOBAL APPEND PROPERTY Q4_MODEL_BACKEND_TARGETS q4_engine_muse_backend)

# ------------------------------------------------------------------------------
# Pure-CPU unit tests
# ------------------------------------------------------------------------------
if(BUILD_TESTING)
  _q4_muse_add_cpu_test(engine_muse_weights_test
    "${Q4_MUSE_TESTS_DIR}/engine_muse_weights_test.cpp")
  target_link_libraries(engine_muse_weights_test PRIVATE q4_engine_muse_weights)
  if(Q4_MUSE_MODEL_DIR AND EXISTS "${Q4_MUSE_MODEL_DIR}/model.safetensors.index.json")
    add_test(NAME engine_muse_weights_test
      COMMAND engine_muse_weights_test "${Q4_MUSE_MODEL_DIR}")
  else()
    add_test(NAME engine_muse_weights_test COMMAND engine_muse_weights_test)
  endif()

  _q4_muse_add_cpu_test(engine_muse_dflash2_test
    "${Q4_MUSE_TESTS_DIR}/engine_muse_dflash2_test.cpp")
  target_link_libraries(engine_muse_dflash2_test PRIVATE q4_engine_muse_dflash2)
  if(Q4_MUSE_DFLASH2_MODEL_DIR AND EXISTS "${Q4_MUSE_DFLASH2_MODEL_DIR}/model.safetensors")
    add_test(NAME engine_muse_dflash2_test
      COMMAND engine_muse_dflash2_test "${Q4_MUSE_DFLASH2_MODEL_DIR}")
  else()
    add_test(NAME engine_muse_dflash2_test COMMAND engine_muse_dflash2_test)
  endif()

  _q4_muse_add_cpu_test(engine_muse_test "${Q4_MUSE_TESTS_DIR}/engine_muse_test.cpp")
  target_link_libraries(engine_muse_test PRIVATE q4_engine_muse)
  add_test(NAME engine_muse_test COMMAND engine_muse_test)

  _q4_muse_add_cpu_test(engine_muse_backend_test
    "${Q4_MUSE_TESTS_DIR}/engine_muse_backend_test.cpp")
  target_include_directories(engine_muse_backend_test PRIVATE "${Q4_MUSE_ROOT}/native/engine")
  # The dry-run budget dispatcher also references the Qwen4 fallback estimator.
  target_link_libraries(engine_muse_backend_test PRIVATE
    q4_engine_muse_backend
    q4_engine_weights
  )
  add_test(NAME engine_muse_backend_test COMMAND engine_muse_backend_test)
endif()

# ------------------------------------------------------------------------------
# GPU tests
# ------------------------------------------------------------------------------
if(Q4_CUDA AND BUILD_TESTING)
  _q4_muse_add_gpu_test(engine_muse_weights_gpu_test
    "${Q4_MUSE_TESTS_DIR}/engine_muse_weights_gpu_test.cu")
  target_link_libraries(engine_muse_weights_gpu_test PRIVATE q4_engine_muse_weights)
  if(Q4_MUSE_MODEL_DIR AND EXISTS "${Q4_MUSE_MODEL_DIR}/model.safetensors.index.json" AND
     Q4_MUSE_DFLASH2_MODEL_DIR AND EXISTS "${Q4_MUSE_DFLASH2_MODEL_DIR}/model.safetensors")
    add_test(NAME engine_muse_weights_gpu_test
      COMMAND engine_muse_weights_gpu_test "${Q4_MUSE_MODEL_DIR}" "${Q4_MUSE_DFLASH2_MODEL_DIR}")
  else()
    add_test(NAME engine_muse_weights_gpu_test COMMAND engine_muse_weights_gpu_test)
  endif()

  _q4_muse_add_gpu_test(engine_muse_dflash2_gpu_test
    "${Q4_MUSE_TESTS_DIR}/engine_muse_dflash2_gpu_test.cu")
  target_link_libraries(engine_muse_dflash2_gpu_test PRIVATE q4_engine_muse_dflash2)
  if(Q4_MUSE_DFLASH2_MODEL_DIR AND EXISTS "${Q4_MUSE_DFLASH2_MODEL_DIR}/model.safetensors")
    add_test(NAME engine_muse_dflash2_gpu_test
      COMMAND engine_muse_dflash2_gpu_test "${Q4_MUSE_DFLASH2_MODEL_DIR}")
  else()
    add_test(NAME engine_muse_dflash2_gpu_test COMMAND engine_muse_dflash2_gpu_test)
  endif()

  _q4_muse_add_gpu_test(engine_muse_gpu_test "${Q4_MUSE_TESTS_DIR}/engine_muse_gpu_test.cu")
  target_link_libraries(engine_muse_gpu_test PRIVATE q4_engine_muse_backend)
  add_test(NAME engine_muse_gpu_test COMMAND engine_muse_gpu_test)
endif()

unset(Q4_MUSE_CUDA_ARCHITECTURES)
unset(Q4_MUSE_TESTS_DIR)
unset(Q4_MUSE_DIR)
unset(Q4_MUSE_ROOT)
