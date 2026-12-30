# Q4Engine native SM120 C++20/CUDA 5-layer engine modules:
#   1. core      - model_spec, model_registry, fast_loader, session, scheduler, server
#   2. ops       - shared SM120 primitives (gemm, sampler)
#   3. tokenizer - generic BPE tokenizer (Qwen4 + O200k) and ChatAdapterRegistry
#   4. models    - pluggable architecture backends (qwen4, muse, hy41, gptoss)
#   5. apps      - model-agnostic q4_cli, q4_serve, q4_bench
# Included from the root CMakeLists.txt after Q4_CUDA, BUILD_TESTING, CUDAToolkit,
# q4_model, and q4_ple are configured.

set(Q4_ENGINE_CMAKE_DIR "${CMAKE_CURRENT_LIST_DIR}/cmake")

include("${Q4_ENGINE_CMAKE_DIR}/helpers.cmake")
include("${Q4_ENGINE_CMAKE_DIR}/core.cmake")
include("${Q4_ENGINE_CMAKE_DIR}/ops.cmake")
include("${Q4_ENGINE_CMAKE_DIR}/tokenizer.cmake")
include("${Q4_ENGINE_CMAKE_DIR}/models.cmake")
include("${Q4_ENGINE_CMAKE_DIR}/audit.cmake")
include("${Q4_ENGINE_CMAKE_DIR}/apps.cmake")

# Convenience aggregate target without duplicating any module target names.
if(NOT TARGET engine_all)
  add_custom_target(engine_all)
  foreach(_q4_engine_tgt IN ITEMS
    q4_engine_core
    q4_engine_ops
    q4_engine_tokenizer
    q4_engine_runtime
    q4_engine_weights
    q4_engine_qwen4_hc
    q4_engine_hc_gemm
    q4_engine_moe
    q4_engine_gdn
    q4_engine_qsa
    q4_engine_mtp
    q4_engine_dflash2
    q4_engine
    q4_engine_cuda_backend
    q4_engine_muse_weights
    q4_engine_muse_dflash2
    q4_engine_muse
    q4_engine_muse_backend
    q4_engine_hy41_weights
    q4_engine_hy41_ops
    q4_engine_hy41_engram
    q4_engine_hy41_vision
    q4_engine_hy41_dfly2
    q4_engine_hy41
    q4_engine_hy41_backend
    q4_engine_gptoss_weights
    q4_engine_gptoss
    q4_engine_gptoss_backend
    q4_apps_common
    q4_cli
    q4_serve
    q4_weight_io
    q4_bench
  )
    if(TARGET "${_q4_engine_tgt}")
      add_dependencies(engine_all "${_q4_engine_tgt}")
    endif()
  endforeach()
  unset(_q4_engine_tgt)
endif()

# Modules register tests in this directory using the executable target name.
# Build every registered test without executing it, including on incremental
# builds after the static libraries change.
if(BUILD_TESTING)
  add_custom_target(engine_cpu_tests)
  add_custom_target(engine_test_all)
  add_dependencies(engine_test_all engine_cpu_tests)
  add_dependencies(engine_all engine_test_all)
  if(Q4_CUDA)
    add_custom_target(engine_gpu_tests)
    add_dependencies(engine_test_all engine_gpu_tests)
  endif()
  get_property(_q4_tests DIRECTORY PROPERTY TESTS)
  foreach(_q4_test IN LISTS _q4_tests)
    if(NOT _q4_test MATCHES "^engine_.*_test$")
      continue()
    endif()
    if(_q4_test MATCHES "_gpu_test$")
      if(TARGET "${_q4_test}" AND TARGET engine_gpu_tests)
        add_dependencies(engine_gpu_tests "${_q4_test}")
      endif()
      set_property(TEST "${_q4_test}" APPEND PROPERTY LABELS gpu)
      set_tests_properties("${_q4_test}" PROPERTIES
        SKIP_RETURN_CODE 77
        RESOURCE_LOCK gpu
        TIMEOUT 600
      )
    else()
      if(TARGET "${_q4_test}")
        add_dependencies(engine_cpu_tests "${_q4_test}")
      endif()
      set_property(TEST "${_q4_test}" APPEND PROPERTY LABELS cpu)
      set_tests_properties("${_q4_test}" PROPERTIES
        SKIP_RETURN_CODE 77
        ENVIRONMENT "${Q4_CPU_TEST_ENV}"
      )
      if(_q4_test STREQUAL "engine_math_audit_test")
        set_tests_properties("${_q4_test}" PROPERTIES TIMEOUT 600)
      else()
        set_tests_properties("${_q4_test}" PROPERTIES TIMEOUT 300)
      endif()
    endif()
  endforeach()
  unset(_q4_tests)
endif()

unset(Q4_ENGINE_CMAKE_DIR)
