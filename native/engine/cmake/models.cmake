# Q4Engine Model Plugins Layer (layer 4):
# Each model architecture registers its backend target via:
#   set_property(GLOBAL APPEND PROPERTY Q4_MODEL_BACKEND_TARGETS <target>)

get_filename_component(Q4_MODELS_DIR "${CMAKE_CURRENT_LIST_DIR}/../models" ABSOLUTE)

include("${Q4_MODELS_DIR}/qwen4/CMakeLists.txt")
include("${Q4_MODELS_DIR}/muse/CMakeLists.txt")
include("${Q4_MODELS_DIR}/hy41/CMakeLists.txt")
include("${Q4_MODELS_DIR}/gptoss/CMakeLists.txt")

unset(Q4_MODELS_DIR)
