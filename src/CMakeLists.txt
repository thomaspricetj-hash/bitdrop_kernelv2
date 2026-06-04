# ============================================================
# BitDrop v2 - Core Library Build (STATIC LIB)
# ============================================================

project(bitdrop_core LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF)

set(BITDROP_ROOT_DIR "${CMAKE_SOURCE_DIR}")

include_directories("${BITDROP_ROOT_DIR}/include")
include_directories("${BITDROP_ROOT_DIR}/src")

# ------------------------------------------------------------
# Core CUDA/C++ sources (NO headers here)
# ------------------------------------------------------------
set(BITDROP_SOURCES
    "${BITDROP_ROOT_DIR}/src/bitdrop_kernel_soa.cu"
    "${BITDROP_ROOT_DIR}/src/bitdrop_decompress_kernel_soa.cu"
    "${BITDROP_ROOT_DIR}/src/bitdrop_cache_manager.cu"
    "${BITDROP_ROOT_DIR}/src/bitdrop_host_api.cu"
    "${BITDROP_ROOT_DIR}/src/bitdrop_collapse_kernel_soa.cu"
    "${BITDROP_ROOT_DIR}/src/bitdrop_expand_kernel_soa.cu"
)

add_library(bitdrop_lib STATIC ${BITDROP_SOURCES})

# Export symbols inside this library
target_compile_definitions(bitdrop_lib PRIVATE BITDROP_EXPORTS)

target_include_directories(bitdrop_lib PUBLIC
    "${BITDROP_ROOT_DIR}/include"
    "${BITDROP_ROOT_DIR}/src"
)

target_link_libraries(bitdrop_lib PUBLIC CUDA::cudart)








