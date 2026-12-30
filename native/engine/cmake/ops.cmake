# Q4Engine Shared SM120 Ops Layer (layer 2):
#   gemm_{bf16,bf16_tc,lmhead_fused}.cu, sampler.cu,
#   nvfp4_{w4a16_fp16mma,mxf4_smallm,w4a16,w4a4}.cu,
#   paged_gqa_{rmsnorm,prep,prefill,decode}.cu,
#   moe_routing.cu, mxfp4_moe.cu
#   (architecture-agnostic primitives shared across model plugins).

get_filename_component(Q4_OPS_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
get_filename_component(Q4_OPS_ENGINE_DIR "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(Q4_OPS_TESTS_DIR "${Q4_OPS_ROOT}/tests/native")

include("${CMAKE_CURRENT_LIST_DIR}/helpers.cmake")

if(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
  set(Q4_OPS_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
else()
  set(Q4_OPS_CUDA_ARCHITECTURES "120-real")
endif()

# NVFP4 kernels in q4_engine_ops require SM120 architecture-accelerated instructions (120a-real)
# when targeting SM120. Respect any other user-specified CMAKE_CUDA_ARCHITECTURES value.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES
   OR "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL ""
   OR "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "120-real"
   OR "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "120")
  set(Q4_OPS_NVFP4_CUDA_ARCHITECTURES "120a-real")
else()
  set(Q4_OPS_NVFP4_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
endif()

if(Q4_CUDA)
  add_library(q4_engine_ops STATIC
    "${Q4_OPS_ENGINE_DIR}/ops/gemm_bf16.cu"
    "${Q4_OPS_ENGINE_DIR}/ops/gemm_bf16_tc.cu"
    "${Q4_OPS_ENGINE_DIR}/ops/gemm_lmhead_fused.cu"
    "${Q4_OPS_ENGINE_DIR}/ops/sampler.cu"
    "${Q4_OPS_ENGINE_DIR}/ops/nvfp4_w4a16_fp16mma.cu"
    "${Q4_OPS_ENGINE_DIR}/ops/nvfp4_mxf4_smallm.cu"
    "${Q4_OPS_ENGINE_DIR}/ops/nvfp4_w4a16.cu"
    "${Q4_OPS_ENGINE_DIR}/ops/nvfp4_w4a4.cu"
    "${Q4_OPS_ENGINE_DIR}/ops/paged_gqa_rmsnorm.cu"
    "${Q4_OPS_ENGINE_DIR}/ops/paged_gqa_prep.cu"
    "${Q4_OPS_ENGINE_DIR}/ops/paged_gqa_prefill.cu"
    "${Q4_OPS_ENGINE_DIR}/ops/paged_gqa_decode.cu"
    "${Q4_OPS_ENGINE_DIR}/ops/moe_routing.cu"
    "${Q4_OPS_ENGINE_DIR}/ops/mxfp4_moe.cu"
  )
  q4_apply_common_options(q4_engine_ops)
  set_target_properties(q4_engine_ops PROPERTIES
    CUDA_ARCHITECTURES "${Q4_OPS_NVFP4_CUDA_ARCHITECTURES}"
  )
  target_include_directories(q4_engine_ops PUBLIC "${Q4_OPS_ROOT}/native")
  target_compile_definitions(q4_engine_ops PUBLIC Q4_ENGINE_WITH_CUDA=1)
  target_link_libraries(q4_engine_ops PUBLIC
    CUDA::cublas
    CUDA::cublasLt
    CUDA::cudart
  )
else()
  add_library(q4_engine_ops INTERFACE)
  target_include_directories(q4_engine_ops INTERFACE "${Q4_OPS_ROOT}/native")
endif()

if(BUILD_TESTING AND EXISTS "${Q4_OPS_TESTS_DIR}/engine_nvfp4_test.cpp")
  add_executable(engine_nvfp4_test "${Q4_OPS_TESTS_DIR}/engine_nvfp4_test.cpp")
  q4_apply_common_options(engine_nvfp4_test)
  target_include_directories(engine_nvfp4_test PRIVATE "${Q4_OPS_ROOT}/native")
  add_test(NAME engine_nvfp4_test COMMAND engine_nvfp4_test)
endif()

if(Q4_CUDA AND BUILD_TESTING AND EXISTS "${Q4_OPS_TESTS_DIR}/engine_nvfp4_gpu_test.cu")
  add_executable(engine_nvfp4_gpu_test "${Q4_OPS_TESTS_DIR}/engine_nvfp4_gpu_test.cu")
  q4_apply_common_options(engine_nvfp4_gpu_test)
  set_target_properties(engine_nvfp4_gpu_test PROPERTIES
    CUDA_ARCHITECTURES "${Q4_OPS_NVFP4_CUDA_ARCHITECTURES}"
  )
  target_include_directories(engine_nvfp4_gpu_test PRIVATE "${Q4_OPS_ROOT}/native")
  target_link_libraries(engine_nvfp4_gpu_test PRIVATE q4_engine_ops)
  add_test(NAME engine_nvfp4_gpu_test COMMAND engine_nvfp4_gpu_test)
endif()

if(BUILD_TESTING AND EXISTS "${Q4_OPS_TESTS_DIR}/engine_gqa_test.cpp")
  add_executable(engine_gqa_test "${Q4_OPS_TESTS_DIR}/engine_gqa_test.cpp")
  q4_apply_common_options(engine_gqa_test)
  target_include_directories(engine_gqa_test PRIVATE "${Q4_OPS_ROOT}/native")
  add_test(NAME engine_gqa_test COMMAND engine_gqa_test)
endif()

if(Q4_CUDA AND BUILD_TESTING AND EXISTS "${Q4_OPS_TESTS_DIR}/engine_gqa_gpu_test.cu")
  add_executable(engine_gqa_gpu_test "${Q4_OPS_TESTS_DIR}/engine_gqa_gpu_test.cu")
  q4_apply_common_options(engine_gqa_gpu_test)
  set_target_properties(engine_gqa_gpu_test PROPERTIES
    CUDA_ARCHITECTURES "${Q4_OPS_CUDA_ARCHITECTURES}"
  )
  target_include_directories(engine_gqa_gpu_test PRIVATE "${Q4_OPS_ROOT}/native")
  target_link_libraries(engine_gqa_gpu_test PRIVATE q4_engine_ops)
  add_test(NAME engine_gqa_gpu_test COMMAND engine_gqa_gpu_test)
endif()

if(BUILD_TESTING AND EXISTS "${Q4_OPS_TESTS_DIR}/engine_moe_routing_test.cpp")
  add_executable(engine_moe_routing_test "${Q4_OPS_TESTS_DIR}/engine_moe_routing_test.cpp")
  q4_apply_common_options(engine_moe_routing_test)
  target_include_directories(engine_moe_routing_test PRIVATE "${Q4_OPS_ROOT}/native")
  add_test(NAME engine_moe_routing_test COMMAND engine_moe_routing_test)
endif()

if(BUILD_TESTING AND EXISTS "${Q4_OPS_TESTS_DIR}/engine_mxfp4_moe_test.cpp")
  add_executable(engine_mxfp4_moe_test "${Q4_OPS_TESTS_DIR}/engine_mxfp4_moe_test.cpp")
  q4_apply_common_options(engine_mxfp4_moe_test)
  target_include_directories(engine_mxfp4_moe_test PRIVATE "${Q4_OPS_ROOT}/native")
  add_test(NAME engine_mxfp4_moe_test COMMAND engine_mxfp4_moe_test)
endif()

unset(Q4_OPS_NVFP4_CUDA_ARCHITECTURES)
unset(Q4_OPS_CUDA_ARCHITECTURES)
unset(Q4_OPS_TESTS_DIR)
unset(Q4_OPS_ENGINE_DIR)
unset(Q4_OPS_ROOT)
