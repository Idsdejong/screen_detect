# FindTensorRT.cmake
# Locates NVIDIA TensorRT headers and libraries.
#
# Inputs (set before calling find_package):
#   TensorRT_ROOT  - Root of the TensorRT installation (or set env TENSORRT_ROOT)
#
# Outputs:
#   TensorRT_FOUND          - TRUE if TensorRT was found
#   TensorRT_INCLUDE_DIRS   - Include directories
#   TensorRT_LIBRARIES      - Libraries to link
#   TensorRT_VERSION        - Version string (major.minor.patch)
#
# Imported targets:
#   TensorRT::nvinfer
#   TensorRT::nvinfer_plugin
#   TensorRT::nvonnxparser

# Determine search root
if(NOT TensorRT_ROOT)
    if(DEFINED ENV{TENSORRT_ROOT})
        set(TensorRT_ROOT "$ENV{TENSORRT_ROOT}")
    endif()
endif()

# Find include directory
find_path(TensorRT_INCLUDE_DIR
    NAMES NvInfer.h
    HINTS
        ${TensorRT_ROOT}/include
    PATH_SUFFIXES include
)

# Extract version from NvInferVersion.h.
#
# TensorRT 10.16+ Enterprise defines numeric values in TRT_*_ENTERPRISE macros
# and aliases NV_TENSORRT_* to them — so we cannot match a literal digit after
# NV_TENSORRT_MAJOR. We read all relevant #define lines and try each style:
#   1) TRT_MAJOR_ENTERPRISE / TRT_MINOR_ENTERPRISE / TRT_PATCH_ENTERPRISE
#   2) NV_TENSORRT_MAJOR / MINOR / PATCH with a direct numeric literal (older)
#   3) Fallback: parse the version from the TensorRT_ROOT path string.
if(TensorRT_INCLUDE_DIR AND EXISTS "${TensorRT_INCLUDE_DIR}/NvInferVersion.h")
    file(STRINGS "${TensorRT_INCLUDE_DIR}/NvInferVersion.h" _trt_ver_lines
        REGEX "^#define (TRT_(MAJOR|MINOR|PATCH)_ENTERPRISE|NV_TENSORRT_(MAJOR|MINOR|PATCH))[ \t]+[0-9]+")

    foreach(_line IN LISTS _trt_ver_lines)
        if(_line MATCHES "^#define TRT_MAJOR_ENTERPRISE[ \t]+([0-9]+)")
            set(TensorRT_VERSION_MAJOR "${CMAKE_MATCH_1}")
        elseif(_line MATCHES "^#define TRT_MINOR_ENTERPRISE[ \t]+([0-9]+)")
            set(TensorRT_VERSION_MINOR "${CMAKE_MATCH_1}")
        elseif(_line MATCHES "^#define TRT_PATCH_ENTERPRISE[ \t]+([0-9]+)")
            set(TensorRT_VERSION_PATCH "${CMAKE_MATCH_1}")
        elseif(NOT TensorRT_VERSION_MAJOR AND _line MATCHES "^#define NV_TENSORRT_MAJOR[ \t]+([0-9]+)")
            set(TensorRT_VERSION_MAJOR "${CMAKE_MATCH_1}")
        elseif(NOT TensorRT_VERSION_MINOR AND _line MATCHES "^#define NV_TENSORRT_MINOR[ \t]+([0-9]+)")
            set(TensorRT_VERSION_MINOR "${CMAKE_MATCH_1}")
        elseif(NOT TensorRT_VERSION_PATCH AND _line MATCHES "^#define NV_TENSORRT_PATCH[ \t]+([0-9]+)")
            set(TensorRT_VERSION_PATCH "${CMAKE_MATCH_1}")
        endif()
    endforeach()
endif()

# Path fallback: e.g., C:/TensorRT-10.16.0.72 → 10.16.0
if(NOT TensorRT_VERSION_MAJOR AND TensorRT_ROOT)
    string(REGEX MATCH "TensorRT[^/\\\\]*[/-]([0-9]+)\\.([0-9]+)\\.([0-9]+)" _m "${TensorRT_ROOT}")
    if(_m)
        set(TensorRT_VERSION_MAJOR "${CMAKE_MATCH_1}")
        set(TensorRT_VERSION_MINOR "${CMAKE_MATCH_2}")
        set(TensorRT_VERSION_PATCH "${CMAKE_MATCH_3}")
    endif()
endif()

set(TensorRT_VERSION "${TensorRT_VERSION_MAJOR}.${TensorRT_VERSION_MINOR}.${TensorRT_VERSION_PATCH}")

# Find libraries
# Use NO_DEFAULT_PATH so we only search TensorRT_ROOT, never stale system paths.
# Use NO_CACHE (CMake 3.21+) so results are never written to CMakeCache.txt —
# this prevents stale entries from other projects overriding our search.
find_library(TensorRT_nvinfer_LIBRARY
    NAMES nvinfer_10 nvinfer          # TRT 10.x uses _10 suffix; older uses bare name
    HINTS ${TensorRT_ROOT}/lib
    NO_DEFAULT_PATH
    NO_CACHE
)

find_library(TensorRT_nvinfer_plugin_LIBRARY
    NAMES nvinfer_plugin_10 nvinfer_plugin
    HINTS ${TensorRT_ROOT}/lib
    NO_DEFAULT_PATH
    NO_CACHE
)

find_library(TensorRT_nvonnxparser_LIBRARY
    NAMES nvonnxparser_10 nvonnxparser
    HINTS ${TensorRT_ROOT}/lib
    NO_DEFAULT_PATH
    NO_CACHE
)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(TensorRT
    REQUIRED_VARS
        TensorRT_INCLUDE_DIR
        TensorRT_nvinfer_LIBRARY
        TensorRT_nvinfer_plugin_LIBRARY
        TensorRT_nvonnxparser_LIBRARY
    VERSION_VAR
        TensorRT_VERSION
)

if(TensorRT_FOUND)
    set(TensorRT_INCLUDE_DIRS ${TensorRT_INCLUDE_DIR})
    set(TensorRT_LIBRARIES
        ${TensorRT_nvinfer_LIBRARY}
        ${TensorRT_nvinfer_plugin_LIBRARY}
        ${TensorRT_nvonnxparser_LIBRARY}
    )

    # Imported targets
    if(NOT TARGET TensorRT::nvinfer)
        add_library(TensorRT::nvinfer UNKNOWN IMPORTED)
        set_target_properties(TensorRT::nvinfer PROPERTIES
            IMPORTED_LOCATION "${TensorRT_nvinfer_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${TensorRT_INCLUDE_DIR}"
        )
    endif()

    if(NOT TARGET TensorRT::nvinfer_plugin)
        add_library(TensorRT::nvinfer_plugin UNKNOWN IMPORTED)
        set_target_properties(TensorRT::nvinfer_plugin PROPERTIES
            IMPORTED_LOCATION "${TensorRT_nvinfer_plugin_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${TensorRT_INCLUDE_DIR}"
        )
    endif()

    if(NOT TARGET TensorRT::nvonnxparser)
        add_library(TensorRT::nvonnxparser UNKNOWN IMPORTED)
        set_target_properties(TensorRT::nvonnxparser PROPERTIES
            IMPORTED_LOCATION "${TensorRT_nvonnxparser_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${TensorRT_INCLUDE_DIR}"
        )
    endif()
endif()

mark_as_advanced(
    TensorRT_INCLUDE_DIR
    TensorRT_nvinfer_LIBRARY
    TensorRT_nvinfer_plugin_LIBRARY
    TensorRT_nvonnxparser_LIBRARY
)
