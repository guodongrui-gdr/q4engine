# Q4Engine Generic Tokenizer & Chat Adapter Layer (layer 3):
#   tokenizer.cpp (Qwen4 + O200k BPE), chat_adapter.cpp (ChatAdapterRegistry).

get_filename_component(Q4_TOKENIZER_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
get_filename_component(Q4_TOKENIZER_ENGINE_DIR "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

include("${CMAKE_CURRENT_LIST_DIR}/helpers.cmake")

if(NOT TARGET q4_engine_core)
  include("${CMAKE_CURRENT_LIST_DIR}/core.cmake")
endif()

add_library(q4_engine_tokenizer STATIC
  "${Q4_TOKENIZER_ENGINE_DIR}/tokenizer/tokenizer.cpp"
  "${Q4_TOKENIZER_ENGINE_DIR}/tokenizer/chat_adapter.cpp"
)
q4_apply_common_options(q4_engine_tokenizer)
target_include_directories(q4_engine_tokenizer PUBLIC
  "${Q4_TOKENIZER_ROOT}/native"
  "${Q4_TOKENIZER_ENGINE_DIR}"
)
target_link_libraries(q4_engine_tokenizer PUBLIC q4_engine_core)

if(BUILD_TESTING)
  add_executable(engine_tokenizer_test "${Q4_TOKENIZER_ROOT}/tests/native/engine_tokenizer_test.cpp")
  q4_apply_common_options(engine_tokenizer_test)
  target_link_libraries(engine_tokenizer_test PRIVATE q4_engine_tokenizer)
  add_test(NAME engine_tokenizer_test COMMAND engine_tokenizer_test)
endif()

unset(Q4_TOKENIZER_ENGINE_DIR)
unset(Q4_TOKENIZER_ROOT)
