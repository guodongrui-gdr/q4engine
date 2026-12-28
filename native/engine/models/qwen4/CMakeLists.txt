# Q4Engine Qwen4-35B-A3B-FP8 Model Plugin (layer 4):
# Defines Qwen4 weights, HyperConnection, MoE, GDN, QSA, MTP, optional DFlash2,
# full Qwen4 engine, and the registered CUDA backend plugin target.

get_filename_component(Q4_QWEN4_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../.." ABSOLUTE)
get_filename_component(Q4_QWEN4_DIR "${CMAKE_CURRENT_LIST_DIR}" ABSOLUTE)
set(Q4_QWEN4_TESTS_DIR "${Q4_QWEN4_ROOT}/tests/native")
set(Q4_QWEN4_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
if(NOT Q4_QWEN4_CUDA_ARCHITECTURES)
  set(Q4_QWEN4_CUDA_ARCHITECTURES 120-real)
endif()

include("${Q4_QWEN4_ROOT}/native/engine/cmake/helpers.cmake")

set(Q4_MODEL_DIR ""
  CACHE PATH "Path to Qwen4-35B-A3B-FP8 model directory")
set(Q4_MODEL_INDEX ""
  CACHE FILEPATH "Optional Qwen4 weights index TSV for checkpoint tests")
set(Q4_DFLASH2_MODEL_DIR ""
  CACHE PATH "Path to Qwen4-35B-A3B-Dflash2 model directory")

# ------------------------------------------------------------------------------
# q4_engine_weights
# ------------------------------------------------------------------------------
add_library(q4_engine_weights STATIC "${Q4_QWEN4_DIR}/weights.cu")
if(Q4_CUDA)
  q4_apply_common_options(q4_engine_weights)
  set_target_properties(q4_engine_weights PROPERTIES
    CUDA_ARCHITECTURES "${Q4_QWEN4_CUDA_ARCHITECTURES}"
  )
  target_include_directories(q4_engine_weights PUBLIC "${Q4_QWEN4_ROOT}/native")
  target_compile_definitions(q4_engine_weights PUBLIC Q4_ENGINE_WITH_CUDA=1)
  target_link_libraries(q4_engine_weights PUBLIC
    q4_engine_core
    q4_ple
    CUDA::cublas
  )
else()
  set_source_files_properties("${Q4_QWEN4_DIR}/weights.cu" PROPERTIES LANGUAGE CXX)
  q4_apply_common_options(q4_engine_weights)
  target_include_directories(q4_engine_weights PUBLIC "${Q4_QWEN4_ROOT}/native")
  target_link_libraries(q4_engine_weights PUBLIC
    q4_engine_core
    q4_ple
  )
endif()

if(BUILD_TESTING)
  add_executable(engine_weights_test "${Q4_QWEN4_TESTS_DIR}/engine_weights_test.cpp")
  q4_apply_common_options(engine_weights_test)
  target_link_libraries(engine_weights_test PRIVATE q4_engine_weights)
  if(Q4_MODEL_DIR AND EXISTS "${Q4_MODEL_DIR}/model.safetensors.index.json")
    add_test(NAME engine_weights_test
      COMMAND engine_weights_test "${Q4_MODEL_DIR}" "${Q4_MODEL_INDEX}")
  else()
    add_test(NAME engine_weights_test COMMAND engine_weights_test)
  endif()
endif()

# ------------------------------------------------------------------------------
# q4_engine_qwen4_hc & q4_engine_hc_gemm
# ------------------------------------------------------------------------------
if(Q4_CUDA)
  add_library(q4_engine_qwen4_hc STATIC "${Q4_QWEN4_DIR}/hc.cu")
  q4_apply_common_options(q4_engine_qwen4_hc)
  set_target_properties(q4_engine_qwen4_hc PROPERTIES
    CUDA_ARCHITECTURES "${Q4_QWEN4_CUDA_ARCHITECTURES}"
  )
  target_include_directories(q4_engine_qwen4_hc PUBLIC "${Q4_QWEN4_ROOT}/native")
  target_compile_definitions(q4_engine_qwen4_hc PUBLIC Q4_ENGINE_WITH_CUDA=1)
  target_link_libraries(q4_engine_qwen4_hc PUBLIC q4_engine_ops)
endif()

add_library(q4_engine_hc_gemm INTERFACE)
target_link_libraries(q4_engine_hc_gemm INTERFACE q4_engine_ops)
if(Q4_CUDA)
  target_link_libraries(q4_engine_hc_gemm INTERFACE q4_engine_qwen4_hc)
endif()

if(BUILD_TESTING)
  add_executable(engine_hc_gemm_test "${Q4_QWEN4_TESTS_DIR}/engine_hc_gemm_test.cpp")
  q4_apply_common_options(engine_hc_gemm_test)
  target_include_directories(engine_hc_gemm_test PRIVATE "${Q4_QWEN4_ROOT}/native")
  add_test(NAME engine_hc_gemm_test COMMAND engine_hc_gemm_test)
endif()

if(Q4_CUDA AND BUILD_TESTING)
  add_executable(engine_hc_gpu_test "${Q4_QWEN4_TESTS_DIR}/engine_hc_gpu_test.cu")
  q4_apply_common_options(engine_hc_gpu_test)
  set_target_properties(engine_hc_gpu_test PROPERTIES
    CUDA_ARCHITECTURES "${Q4_QWEN4_CUDA_ARCHITECTURES}"
  )
  target_include_directories(engine_hc_gpu_test PRIVATE "${Q4_QWEN4_ROOT}/native")
  target_link_libraries(engine_hc_gpu_test PRIVATE q4_engine_hc_gemm)
  add_test(NAME engine_hc_gpu_test COMMAND engine_hc_gpu_test)
endif()

# ------------------------------------------------------------------------------
# q4_engine_moe
# ------------------------------------------------------------------------------
if(Q4_CUDA)
  add_library(q4_engine_moe STATIC "${Q4_QWEN4_DIR}/moe.cu")
  q4_apply_common_options(q4_engine_moe)
  set_target_properties(q4_engine_moe PROPERTIES
    CUDA_ARCHITECTURES "${Q4_QWEN4_CUDA_ARCHITECTURES}"
  )
  target_include_directories(q4_engine_moe PUBLIC "${Q4_QWEN4_ROOT}/native")
  target_compile_definitions(q4_engine_moe PUBLIC Q4_MOE_CUDA)
  target_link_libraries(q4_engine_moe PUBLIC CUDA::cudart CUDA::cublas)
endif()

if(BUILD_TESTING)
  add_executable(engine_moe_test "${Q4_QWEN4_TESTS_DIR}/engine_moe_test.cpp")
  q4_apply_common_options(engine_moe_test)
  target_include_directories(engine_moe_test PRIVATE "${Q4_QWEN4_ROOT}/native")
  add_test(NAME engine_moe_test COMMAND engine_moe_test)
endif()

if(Q4_CUDA AND BUILD_TESTING)
  add_executable(engine_moe_gpu_test "${Q4_QWEN4_TESTS_DIR}/engine_moe_gpu_test.cu")
  q4_apply_common_options(engine_moe_gpu_test)
  set_target_properties(engine_moe_gpu_test PROPERTIES
    CUDA_ARCHITECTURES "${Q4_QWEN4_CUDA_ARCHITECTURES}"
  )
  target_include_directories(engine_moe_gpu_test PRIVATE "${Q4_QWEN4_ROOT}/native")
  target_link_libraries(engine_moe_gpu_test PRIVATE q4_engine_moe)
  add_test(NAME engine_moe_gpu_test COMMAND engine_moe_gpu_test)
endif()

# ------------------------------------------------------------------------------
# q4_engine_gdn
# ------------------------------------------------------------------------------
if(Q4_CUDA)
  add_library(q4_engine_gdn STATIC "${Q4_QWEN4_DIR}/gdn.cu")
  q4_apply_common_options(q4_engine_gdn)
  set_target_properties(q4_engine_gdn PROPERTIES
    CUDA_ARCHITECTURES "${Q4_QWEN4_CUDA_ARCHITECTURES}"
  )
  target_include_directories(q4_engine_gdn PUBLIC "${Q4_QWEN4_ROOT}/native")
  target_link_libraries(q4_engine_gdn PUBLIC CUDA::cudart)
endif()

if(BUILD_TESTING)
  add_executable(engine_gdn_test "${Q4_QWEN4_TESTS_DIR}/engine_gdn_test.cpp")
  q4_apply_common_options(engine_gdn_test)
  target_include_directories(engine_gdn_test PRIVATE "${Q4_QWEN4_ROOT}/native")
  target_compile_definitions(engine_gdn_test PRIVATE Q4_GDN_CPU_ONLY)
  add_test(NAME engine_gdn_test COMMAND engine_gdn_test)
endif()

if(Q4_CUDA AND BUILD_TESTING)
  add_executable(engine_gdn_gpu_test "${Q4_QWEN4_TESTS_DIR}/engine_gdn_gpu_test.cu")
  q4_apply_common_options(engine_gdn_gpu_test)
  set_target_properties(engine_gdn_gpu_test PROPERTIES
    CUDA_ARCHITECTURES "${Q4_QWEN4_CUDA_ARCHITECTURES}"
  )
  target_include_directories(engine_gdn_gpu_test PRIVATE "${Q4_QWEN4_ROOT}/native")
  target_link_libraries(engine_gdn_gpu_test PRIVATE q4_engine_gdn)
  add_test(NAME engine_gdn_gpu_test COMMAND engine_gdn_gpu_test)
endif()

# ------------------------------------------------------------------------------
# q4_engine_qsa
# ------------------------------------------------------------------------------
if(Q4_CUDA)
  add_library(q4_engine_qsa STATIC "${Q4_QWEN4_DIR}/qsa.cu")
  q4_apply_common_options(q4_engine_qsa)
  set_target_properties(q4_engine_qsa PROPERTIES
    CUDA_ARCHITECTURES "${Q4_QWEN4_CUDA_ARCHITECTURES}"
  )
  target_include_directories(q4_engine_qsa PUBLIC "${Q4_QWEN4_ROOT}/native")
  target_compile_features(q4_engine_qsa PUBLIC cxx_std_20)
  target_link_libraries(q4_engine_qsa PUBLIC CUDA::cudart)
endif()

if(BUILD_TESTING)
  add_executable(engine_qsa_test "${Q4_QWEN4_TESTS_DIR}/engine_qsa_test.cpp")
  q4_apply_common_options(engine_qsa_test)
  target_include_directories(engine_qsa_test PRIVATE "${Q4_QWEN4_ROOT}/native")
  add_test(NAME engine_qsa_test COMMAND engine_qsa_test)
endif()

if(Q4_CUDA AND BUILD_TESTING)
  add_executable(engine_qsa_gpu_test "${Q4_QWEN4_TESTS_DIR}/engine_qsa_gpu_test.cu")
  q4_apply_common_options(engine_qsa_gpu_test)
  set_target_properties(engine_qsa_gpu_test PROPERTIES
    CUDA_ARCHITECTURES "${Q4_QWEN4_CUDA_ARCHITECTURES}"
  )
  target_include_directories(engine_qsa_gpu_test PRIVATE "${Q4_QWEN4_ROOT}/native")
  target_link_libraries(engine_qsa_gpu_test PRIVATE q4_engine_qsa)
  add_test(NAME engine_qsa_gpu_test COMMAND engine_qsa_gpu_test)
endif()

# ------------------------------------------------------------------------------
# q4_engine_mtp
# ------------------------------------------------------------------------------
add_library(q4_engine_mtp STATIC "${Q4_QWEN4_DIR}/mtp.cu")
if(Q4_CUDA)
  q4_apply_common_options(q4_engine_mtp)
  set_target_properties(q4_engine_mtp PROPERTIES
    CUDA_ARCHITECTURES "${Q4_QWEN4_CUDA_ARCHITECTURES}"
  )
  target_include_directories(q4_engine_mtp PUBLIC "${Q4_QWEN4_ROOT}/native")
  target_compile_definitions(q4_engine_mtp PUBLIC Q4_ENGINE_WITH_CUDA=1)
  target_link_libraries(q4_engine_mtp PUBLIC
    q4_engine_weights
    q4_engine_moe
    q4_engine_hc_gemm
    q4_engine_qsa
  )
else()
  set_source_files_properties("${Q4_QWEN4_DIR}/mtp.cu" PROPERTIES LANGUAGE CXX)
  q4_apply_common_options(q4_engine_mtp)
  target_include_directories(q4_engine_mtp PUBLIC "${Q4_QWEN4_ROOT}/native")
  target_link_libraries(q4_engine_mtp PUBLIC q4_engine_weights)
endif()

if(BUILD_TESTING)
  add_executable(engine_mtp_test "${Q4_QWEN4_TESTS_DIR}/engine_mtp_test.cpp")
  q4_apply_common_options(engine_mtp_test)
  target_include_directories(engine_mtp_test PRIVATE "${Q4_QWEN4_ROOT}/native")
  target_link_libraries(engine_mtp_test PRIVATE q4_engine_mtp)
  if(Q4_MODEL_DIR AND EXISTS "${Q4_MODEL_DIR}/model.safetensors.index.json")
    add_test(NAME engine_mtp_test
      COMMAND engine_mtp_test "${Q4_MODEL_DIR}" "${Q4_MODEL_INDEX}")
  else()
    add_test(NAME engine_mtp_test COMMAND engine_mtp_test)
  endif()
endif()

if(Q4_CUDA AND BUILD_TESTING)
  add_executable(engine_mtp_gpu_test "${Q4_QWEN4_TESTS_DIR}/engine_mtp_gpu_test.cu")
  q4_apply_common_options(engine_mtp_gpu_test)
  set_target_properties(engine_mtp_gpu_test PROPERTIES
    CUDA_ARCHITECTURES "${Q4_QWEN4_CUDA_ARCHITECTURES}"
  )
  target_include_directories(engine_mtp_gpu_test PRIVATE "${Q4_QWEN4_ROOT}/native")
  target_link_libraries(engine_mtp_gpu_test PRIVATE q4_engine)
  add_test(NAME engine_mtp_gpu_test COMMAND engine_mtp_gpu_test)
endif()

# ------------------------------------------------------------------------------
# q4_engine_dflash2 (optional)
# ------------------------------------------------------------------------------
if(EXISTS "${Q4_QWEN4_DIR}/dflash2.cu")
  add_library(q4_engine_dflash2 STATIC "${Q4_QWEN4_DIR}/dflash2.cu")
  if(Q4_CUDA)
    q4_apply_common_options(q4_engine_dflash2)
    set_target_properties(q4_engine_dflash2 PROPERTIES
      CUDA_ARCHITECTURES "${Q4_QWEN4_CUDA_ARCHITECTURES}"
    )
    target_include_directories(q4_engine_dflash2 PUBLIC "${Q4_QWEN4_ROOT}/native")
    target_compile_definitions(q4_engine_dflash2 PUBLIC Q4_ENGINE_WITH_CUDA=1)
    target_link_libraries(q4_engine_dflash2 PUBLIC
      q4_engine_weights
      q4_engine_hc_gemm
    )
  else()
    set_source_files_properties("${Q4_QWEN4_DIR}/dflash2.cu" PROPERTIES LANGUAGE CXX)
    q4_apply_common_options(q4_engine_dflash2)
    target_include_directories(q4_engine_dflash2 PUBLIC "${Q4_QWEN4_ROOT}/native")
    target_link_libraries(q4_engine_dflash2 PUBLIC q4_engine_weights)
  endif()

  if(BUILD_TESTING)
    add_executable(engine_dflash2_test "${Q4_QWEN4_TESTS_DIR}/engine_dflash2_test.cpp")
    q4_apply_common_options(engine_dflash2_test)
    target_include_directories(engine_dflash2_test PRIVATE "${Q4_QWEN4_ROOT}/native")
    target_link_libraries(engine_dflash2_test PRIVATE q4_engine_dflash2)
    if(Q4_DFLASH2_MODEL_DIR AND EXISTS "${Q4_DFLASH2_MODEL_DIR}/model.safetensors")
      add_test(NAME engine_dflash2_test
        COMMAND engine_dflash2_test "${Q4_DFLASH2_MODEL_DIR}")
    else()
      add_test(NAME engine_dflash2_test COMMAND engine_dflash2_test)
    endif()
  endif()

  if(Q4_CUDA AND BUILD_TESTING)
    add_executable(engine_dflash2_gpu_test "${Q4_QWEN4_TESTS_DIR}/engine_dflash2_gpu_test.cpp")
    q4_apply_common_options(engine_dflash2_gpu_test)
    target_include_directories(engine_dflash2_gpu_test PRIVATE "${Q4_QWEN4_ROOT}/native")
    target_compile_definitions(engine_dflash2_gpu_test PRIVATE Q4_ENGINE_WITH_CUDA=1)
    target_link_libraries(engine_dflash2_gpu_test PRIVATE q4_engine_dflash2)
    if(Q4_DFLASH2_MODEL_DIR AND EXISTS "${Q4_DFLASH2_MODEL_DIR}/model.safetensors")
      add_test(NAME engine_dflash2_gpu_test
        COMMAND engine_dflash2_gpu_test "${Q4_DFLASH2_MODEL_DIR}")
    else()
      add_test(NAME engine_dflash2_gpu_test COMMAND engine_dflash2_gpu_test)
    endif()
  endif()
endif()

# ------------------------------------------------------------------------------
# q4_engine
# ------------------------------------------------------------------------------
if(Q4_CUDA)
  add_library(q4_engine STATIC
    "${Q4_QWEN4_DIR}/engine.cu"
    "${Q4_QWEN4_DIR}/engine_state_copy.cu"
    "${Q4_QWEN4_DIR}/engine_mtp.cu"
    "${Q4_QWEN4_DIR}/engine_dflash2.cu"
  )
  q4_apply_common_options(q4_engine)
  set_target_properties(q4_engine PROPERTIES
    CUDA_ARCHITECTURES "${Q4_QWEN4_CUDA_ARCHITECTURES}"
  )
  target_include_directories(q4_engine PUBLIC "${Q4_QWEN4_ROOT}/native")
  target_compile_definitions(q4_engine PUBLIC Q4_ENGINE_WITH_CUDA=1)
  target_link_libraries(q4_engine PUBLIC
    q4_engine_weights
    q4_engine_moe
    q4_engine_hc_gemm
    q4_engine_gdn
    q4_engine_qsa
    q4_engine_mtp
  )
  if(TARGET q4_engine_dflash2)
    target_link_libraries(q4_engine PUBLIC q4_engine_dflash2)
    target_compile_definitions(q4_engine PUBLIC Q4_ENGINE_HAS_DFLASH2=1)
    if(BUILD_TESTING)
      # Keep test-only DFlash2 verify launcher strictly out of production q4_engine.
      add_library(q4_engine_dflash2_verify_test STATIC
        "${Q4_QWEN4_DIR}/engine_dflash2_verify_test.cu")
      q4_apply_common_options(q4_engine_dflash2_verify_test)
      set_target_properties(q4_engine_dflash2_verify_test PROPERTIES
        CUDA_ARCHITECTURES "${Q4_QWEN4_CUDA_ARCHITECTURES}"
      )
      target_include_directories(q4_engine_dflash2_verify_test PRIVATE "${Q4_QWEN4_ROOT}/native")
      target_link_libraries(q4_engine_dflash2_verify_test PRIVATE q4_engine)
      target_link_libraries(engine_dflash2_gpu_test PRIVATE
        q4_engine_dflash2_verify_test
        q4_engine
      )
      # LABELS/TIMEOUT/RESOURCE_LOCK/SKIP_RETURN_CODE are applied by the unified test loop.
      add_test(NAME engine_dflash2_verify_gpu_test COMMAND engine_dflash2_gpu_test --verify-only)
    endif()
  endif()
else()
  add_library(q4_engine STATIC "${Q4_QWEN4_DIR}/engine.cu")
  set_source_files_properties("${Q4_QWEN4_DIR}/engine.cu" PROPERTIES LANGUAGE CXX)
  q4_apply_common_options(q4_engine)
  target_include_directories(q4_engine PUBLIC "${Q4_QWEN4_ROOT}/native")
  target_link_libraries(q4_engine PUBLIC
    q4_engine_weights
    q4_engine_mtp
  )
  if(TARGET q4_engine_dflash2)
    target_link_libraries(q4_engine PUBLIC q4_engine_dflash2)
    target_compile_definitions(q4_engine PUBLIC Q4_ENGINE_HAS_DFLASH2=1)
  endif()
endif()

if(BUILD_TESTING)
  add_executable(engine_e2e_test "${Q4_QWEN4_TESTS_DIR}/engine_e2e_test.cpp")
  q4_apply_common_options(engine_e2e_test)
  target_include_directories(engine_e2e_test PRIVATE "${Q4_QWEN4_ROOT}/native")
  target_link_libraries(engine_e2e_test PRIVATE q4_engine)
  add_test(NAME engine_e2e_test COMMAND engine_e2e_test)
endif()

# ------------------------------------------------------------------------------
# q4_engine_cuda_backend (registered plugin target)
# ------------------------------------------------------------------------------
set_source_files_properties("${Q4_QWEN4_DIR}/cuda_backend.cu" PROPERTIES LANGUAGE CXX)
add_library(q4_engine_cuda_backend STATIC
  "${Q4_QWEN4_DIR}/cuda_backend.cu"
  "${Q4_QWEN4_DIR}/cuda_backend_worker.cpp"
  "${Q4_QWEN4_DIR}/cuda_backend_spec.cpp"
)
q4_apply_common_options(q4_engine_cuda_backend)
target_include_directories(q4_engine_cuda_backend PUBLIC
  "${Q4_QWEN4_ROOT}/native"
  "${Q4_QWEN4_ROOT}/native/engine"
)
if(Q4_CUDA)
  target_compile_definitions(q4_engine_cuda_backend PUBLIC
    Q4_ENGINE_WITH_CUDA=1
    Q4_ENGINE_LINK_CUDA=1
  )
endif()
target_link_libraries(q4_engine_cuda_backend PUBLIC q4_engine)

set_property(GLOBAL APPEND PROPERTY Q4_MODEL_BACKEND_TARGETS q4_engine_cuda_backend)

if(BUILD_TESTING)
  add_executable(engine_cuda_backend_test
    "${Q4_QWEN4_TESTS_DIR}/engine_cuda_backend_test.cpp")
  q4_apply_common_options(engine_cuda_backend_test)
  target_include_directories(engine_cuda_backend_test PRIVATE
    "${Q4_QWEN4_ROOT}/native"
    "${Q4_QWEN4_ROOT}/native/engine"
  )
  target_link_libraries(engine_cuda_backend_test PRIVATE q4_engine_cuda_backend)
  add_test(NAME engine_cuda_backend_test COMMAND engine_cuda_backend_test)
endif()

unset(Q4_QWEN4_CUDA_ARCHITECTURES)
unset(Q4_QWEN4_TESTS_DIR)
unset(Q4_QWEN4_DIR)
unset(Q4_QWEN4_ROOT)
