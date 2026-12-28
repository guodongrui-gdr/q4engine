# Q4Engine Hy4.1-flash-INT4 (Multimodal + 16-bit Native BF16 Engram + DFly2.1) Model Plugin (layer 4):
# Defines Hy4.1 weights, Engram lookup, SigLIP2 vision encoder, SM120 operators
# (iHC, FP8 128x128 linear, INT4 LatentMoE, MLA/SWA/IndexPool), DFly2.1 drafter,
# full 42-layer Hy4.1 engine, and registered CUDA backend plugin target.

get_filename_component(Q4_HY41_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../.." ABSOLUTE)
get_filename_component(Q4_HY41_DIR "${CMAKE_CURRENT_LIST_DIR}" ABSOLUTE)
set(Q4_HY41_TESTS_DIR "${Q4_HY41_ROOT}/tests/native")

include("${Q4_HY41_ROOT}/native/engine/cmake/helpers.cmake")

set(Q4_HY41_MODEL_DIR ""
  CACHE PATH "Path to Hy4.1-flash-INT4 model directory")

if(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
  set(Q4_HY41_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
else()
  set(Q4_HY41_CUDA_ARCHITECTURES "120-real")
endif()

function(_q4_hy41_add_lib target)
  add_library(${target} STATIC ${ARGN})
  if(NOT Q4_CUDA)
    foreach(_src IN LISTS ARGN)
      set_source_files_properties("${_src}" PROPERTIES LANGUAGE CXX)
    endforeach()
    unset(_src)
  endif()
  q4_apply_common_options(${target})
  if(Q4_CUDA)
    set_target_properties(${target} PROPERTIES
      CUDA_ARCHITECTURES "${Q4_HY41_CUDA_ARCHITECTURES}"
    )
    target_compile_definitions(${target} PUBLIC Q4_ENGINE_WITH_CUDA=1)
  endif()
  target_include_directories(${target} PUBLIC "${Q4_HY41_ROOT}/native")
endfunction()

function(_q4_hy41_add_cpu_test target src)
  add_executable(${target} "${src}")
  q4_apply_common_options(${target})
  target_include_directories(${target} PRIVATE
    "${Q4_HY41_ROOT}/native"
    "${Q4_HY41_ROOT}/native/engine"
  )
endfunction()

function(_q4_hy41_add_gpu_test target src)
  add_executable(${target} "${src}")
  q4_apply_common_options(${target})
  set_target_properties(${target} PROPERTIES
    CUDA_ARCHITECTURES "${Q4_HY41_CUDA_ARCHITECTURES}"
  )
  target_include_directories(${target} PRIVATE
    "${Q4_HY41_ROOT}/native"
    "${Q4_HY41_ROOT}/native/engine"
  )
  target_compile_definitions(${target} PRIVATE Q4_ENGINE_WITH_CUDA=1)
endfunction()

# ------------------------------------------------------------------------------
# Model plugin static libraries
# ------------------------------------------------------------------------------
_q4_hy41_add_lib(q4_engine_hy41_weights "${Q4_HY41_DIR}/weights.cu")
target_link_libraries(q4_engine_hy41_weights PUBLIC q4_engine_core)
if(Q4_CUDA)
  target_link_libraries(q4_engine_hy41_weights PUBLIC CUDA::cublas)
endif()

_q4_hy41_add_lib(q4_engine_hy41_ops
  "${Q4_HY41_DIR}/ihc.cu"
  "${Q4_HY41_DIR}/fp8_linear.cu"
  "${Q4_HY41_DIR}/moe.cu"
  "${Q4_HY41_DIR}/mla_attn.cu"
)
target_link_libraries(q4_engine_hy41_ops PUBLIC
  q4_engine_core
  q4_engine_ops
)
if(Q4_CUDA)
  target_link_libraries(q4_engine_hy41_ops PUBLIC CUDA::cublas)
endif()

_q4_hy41_add_lib(q4_engine_hy41_engram "${Q4_HY41_DIR}/engram.cu")
target_link_libraries(q4_engine_hy41_engram PUBLIC
  q4_engine_hy41_weights
  q4_engine_ops
)

_q4_hy41_add_lib(q4_engine_hy41_vision "${Q4_HY41_DIR}/vision.cu")
target_link_libraries(q4_engine_hy41_vision PUBLIC
  q4_engine_hy41_weights
  q4_engine_ops
)

_q4_hy41_add_lib(q4_engine_hy41_dfly2 "${Q4_HY41_DIR}/dfly2.cu")
target_link_libraries(q4_engine_hy41_dfly2 PUBLIC
  q4_engine_hy41_weights
  q4_engine_hy41_ops
)

_q4_hy41_add_lib(q4_engine_hy41 "${Q4_HY41_DIR}/engine.cu")
target_link_libraries(q4_engine_hy41 PUBLIC
  q4_engine_hy41_weights
  q4_engine_hy41_ops
  q4_engine_hy41_engram
  q4_engine_hy41_vision
  q4_engine_hy41_dfly2
)

set_source_files_properties("${Q4_HY41_DIR}/cuda_backend.cu" PROPERTIES LANGUAGE CXX)
add_library(q4_engine_hy41_backend STATIC "${Q4_HY41_DIR}/cuda_backend.cu")
q4_apply_common_options(q4_engine_hy41_backend)
target_include_directories(q4_engine_hy41_backend PUBLIC
  "${Q4_HY41_ROOT}/native"
  "${Q4_HY41_ROOT}/native/engine"
)
target_link_libraries(q4_engine_hy41_backend PUBLIC q4_engine_hy41)
if(Q4_CUDA)
  target_compile_definitions(q4_engine_hy41_backend PUBLIC
    Q4_ENGINE_WITH_CUDA=1
    Q4_ENGINE_LINK_CUDA=1
  )
endif()

set_property(GLOBAL APPEND PROPERTY Q4_MODEL_BACKEND_TARGETS q4_engine_hy41_backend)

# ------------------------------------------------------------------------------
# Pure-CPU and GPU unit tests (registered when present)
# ------------------------------------------------------------------------------
if(BUILD_TESTING AND EXISTS "${Q4_HY41_TESTS_DIR}/engine_hy41_test.cpp")
  _q4_hy41_add_cpu_test(engine_hy41_test "${Q4_HY41_TESTS_DIR}/engine_hy41_test.cpp")
  target_link_libraries(engine_hy41_test PRIVATE
    q4_engine_hy41_backend
    q4_engine_tokenizer
    q4_engine_core
    q4_engine_weights
  )
  if(Q4_HY41_MODEL_DIR AND EXISTS "${Q4_HY41_MODEL_DIR}/model.safetensors.index.json")
    add_test(NAME engine_hy41_test COMMAND engine_hy41_test "${Q4_HY41_MODEL_DIR}")
  else()
    add_test(NAME engine_hy41_test COMMAND engine_hy41_test)
  endif()
endif()

if(Q4_CUDA AND BUILD_TESTING AND EXISTS "${Q4_HY41_TESTS_DIR}/engine_hy41_gpu_test.cu")
  _q4_hy41_add_gpu_test(engine_hy41_gpu_test "${Q4_HY41_TESTS_DIR}/engine_hy41_gpu_test.cu")
  target_link_libraries(engine_hy41_gpu_test PRIVATE
    q4_engine_hy41_backend
    q4_engine_tokenizer
    q4_engine_core
    q4_engine_weights
    CUDA::cublas
  )
  if(Q4_HY41_MODEL_DIR AND EXISTS "${Q4_HY41_MODEL_DIR}/model.safetensors.index.json")
    add_test(NAME engine_hy41_gpu_test COMMAND engine_hy41_gpu_test "${Q4_HY41_MODEL_DIR}")
  else()
    add_test(NAME engine_hy41_gpu_test COMMAND engine_hy41_gpu_test)
  endif()
endif()

unset(Q4_HY41_CUDA_ARCHITECTURES)
unset(Q4_HY41_TESTS_DIR)
unset(Q4_HY41_DIR)
unset(Q4_HY41_ROOT)
