# CPU-only mathematical cross-check test for Q4Engine pre-boot kernel audit.
# 仅在 CPU 上运行（CUDA_VISIBLE_DEVICES=），不接触 GPU 或线上生产服务。
# engine_math_audit_test.cpp is intentionally compiled with 3 disjoint part
# macros (Q4_AUDIT_PART_{CORE,QSA,ENGINE}) to avoid header symbol collisions
# without modifying production headers, plus one entry source file defining main().

include("${CMAKE_CURRENT_LIST_DIR}/helpers.cmake")

if(NOT TARGET engine_math_audit_test)
  set(_q4_audit_src "${PROJECT_SOURCE_DIR}/tests/native/engine_math_audit_test.cpp")
  set(_q4_audit_objs "")
  foreach(_q4_part IN ITEMS core qsa engine)
    string(TOUPPER "${_q4_part}" _q4_part_upper)
    set(_q4_obj_tgt "q4_audit_${_q4_part}")
    add_library("${_q4_obj_tgt}" OBJECT "${_q4_audit_src}")
    target_compile_definitions("${_q4_obj_tgt}" PRIVATE "Q4_AUDIT_PART_${_q4_part_upper}=1")
    target_include_directories("${_q4_obj_tgt}" PRIVATE "${PROJECT_SOURCE_DIR}/native")
    q4_apply_common_options("${_q4_obj_tgt}")
    list(APPEND _q4_audit_objs "$<TARGET_OBJECTS:${_q4_obj_tgt}>")
  endforeach()
  unset(_q4_part_upper)
  unset(_q4_obj_tgt)
  unset(_q4_part)

  add_executable(engine_math_audit_test
    "${_q4_audit_src}"
    ${_q4_audit_objs}
  )
  unset(_q4_audit_objs)
  unset(_q4_audit_src)

  target_include_directories(engine_math_audit_test PRIVATE "${PROJECT_SOURCE_DIR}/native")
  q4_apply_common_options(engine_math_audit_test)
  if(TARGET q4_engine)
    target_link_libraries(engine_math_audit_test PRIVATE q4_engine)
  elseif(TARGET q4_engine_weights)
    target_link_libraries(engine_math_audit_test PRIVATE q4_engine_weights)
  elseif(TARGET q4_engine_core)
    target_link_libraries(engine_math_audit_test PRIVATE q4_engine_core)
  endif()
  target_link_libraries(engine_math_audit_test PRIVATE m)

  if(BUILD_TESTING)
    add_test(NAME engine_math_audit_test COMMAND engine_math_audit_test)
  endif()
endif()
