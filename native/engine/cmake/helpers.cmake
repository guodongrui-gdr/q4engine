# Shared CMake helper utilities for Q4Engine.
# Provides warning flags, C++20/CUDA20 baseline options, and test env defaults.

include_guard(GLOBAL)

set(Q4_CPU_TEST_ENV "CUDA_VISIBLE_DEVICES=;OPENBLAS_NUM_THREADS=1;OMP_NUM_THREADS=1")

if(NOT TARGET q4_compiler_warnings)
  add_library(q4_compiler_warnings INTERFACE)
  target_compile_options(q4_compiler_warnings INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Wno-unused-function,-Wno-unknown-pragmas,-Wno-deprecated-declarations>
  )
endif()

# Apply common compiler warnings and C++20 (plus CUDA20 when enabled) settings.
function(q4_apply_common_options target)
  target_link_libraries(${target} PRIVATE q4_compiler_warnings)
  target_compile_features(${target} PRIVATE cxx_std_20)
  set_target_properties(${target} PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
  )
  if(Q4_CUDA)
    set_target_properties(${target} PROPERTIES
      CUDA_STANDARD 20
      CUDA_STANDARD_REQUIRED ON
    )
  endif()
endfunction()
