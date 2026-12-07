cmake_minimum_required(VERSION 3.18)
project(leapp_warp_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
foreach(CONFIG IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${CONFIG} "${CMAKE_BINARY_DIR}")
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CONFIG} "${CMAKE_BINARY_DIR}")
endforeach()

option(LEAPP_WARP_BUILD_ONNX "Build ONNX Runtime custom op" ON)
option(LEAPP_WARP_BUILD_TORCH "Build PyTorch dispatcher extension" ON)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import os, warp; print(os.path.dirname(warp.__file__))"
    OUTPUT_VARIABLE WARP_PACKAGE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
)

set(WARP_NATIVE_DIR "${WARP_PACKAGE_DIR}/native")
set(WARP_BIN_DIR "${WARP_PACKAGE_DIR}/bin")
if(WIN32)
    set(WARP_SHARED_LIBRARY "${WARP_BIN_DIR}/warp.dll")
    set(WARP_IMPORT_LIBRARY "${WARP_BIN_DIR}/warp.lib" CACHE FILEPATH "Warp import library")
elseif(APPLE)
    set(WARP_SHARED_LIBRARY "${WARP_BIN_DIR}/libwarp.dylib")
else()
    set(WARP_SHARED_LIBRARY "${WARP_BIN_DIR}/warp.so")
endif()

if(NOT EXISTS "${WARP_SHARED_LIBRARY}")
    message(FATAL_ERROR "Warp shared library not found: ${WARP_SHARED_LIBRARY}")
endif()
if(NOT EXISTS "${WARP_NATIVE_DIR}/apic.h")
    message(FATAL_ERROR "Warp APIC header not found: ${WARP_NATIVE_DIR}/apic.h. Install a Warp build with APIC support (Warp 1.13+ expected).")
endif()

add_library(warp_native SHARED IMPORTED)
set_target_properties(warp_native PROPERTIES
    IMPORTED_LOCATION "${WARP_SHARED_LIBRARY}"
)
if(WIN32)
    if(NOT EXISTS "${WARP_IMPORT_LIBRARY}")
        message(FATAL_ERROR "Warp import library not found: ${WARP_IMPORT_LIBRARY}. Set WARP_IMPORT_LIBRARY to a valid warp.lib.")
    endif()
    set_target_properties(warp_native PROPERTIES
        IMPORTED_IMPLIB "${WARP_IMPORT_LIBRARY}"
    )
endif()

set(LEAPP_WARP_CORE_SOURCES
    core/runtime_metadata.cc
    core/temp_bundle.cc
    core/tensor_view.cc
    core/warp_apic_runner.cc
    core/wrpb_archive.cc
)

add_library(leapp_warp_runtime_core STATIC ${LEAPP_WARP_CORE_SOURCES})
target_include_directories(leapp_warp_runtime_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/core"
    "${WARP_NATIVE_DIR}"
)
target_link_libraries(leapp_warp_runtime_core PUBLIC warp_native CUDA::cudart Threads::Threads)
target_compile_definitions(leapp_warp_runtime_core PRIVATE LEAPP_WARP_INCLUDE_DIR="${WARP_NATIVE_DIR}")
set_target_properties(leapp_warp_runtime_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(LEAPP_WARP_BUILD_ONNX)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c "import os, onnxruntime; print(os.path.dirname(onnxruntime.__file__))"
        OUTPUT_VARIABLE ONNXRUNTIME_PACKAGE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY
    )
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c "import onnxruntime; print(onnxruntime.__version__)"
        OUTPUT_VARIABLE ONNXRUNTIME_VERSION
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY
    )

    set(ORT_CAPI_DIR "${ONNXRUNTIME_PACKAGE_DIR}/capi")
    if(WIN32)
        set(ORT_SHARED_LIBRARY "${ORT_CAPI_DIR}/onnxruntime.dll")
    elseif(APPLE)
        set(ORT_SHARED_LIBRARY "${ORT_CAPI_DIR}/libonnxruntime.${ONNXRUNTIME_VERSION}.dylib")
    else()
        set(ORT_SHARED_LIBRARY "${ORT_CAPI_DIR}/libonnxruntime.so.${ONNXRUNTIME_VERSION}")
    endif()
    if(NOT EXISTS "${ORT_SHARED_LIBRARY}")
        message(FATAL_ERROR "ONNX Runtime shared library not found: ${ORT_SHARED_LIBRARY}")
    endif()

    set(ORT_INCLUDE_DIR "$ENV{LEAPP_ONNXRUNTIME_INCLUDE_DIR}" CACHE PATH
        "Directory containing public headers matching the installed ONNX Runtime")
    if(NOT ORT_INCLUDE_DIR)
        set(ORT_SDK_DIR "${CMAKE_BINARY_DIR}/onnxruntime_sdk")
        set(ORT_INCLUDE_DIR "${ORT_SDK_DIR}/build/native/include")
        if(NOT EXISTS "${ORT_INCLUDE_DIR}/onnxruntime_c_api.h")
            # ORT's Python wheels omit the C API headers needed by this adapter.
            # Fetching individual headers from raw.githubusercontent.com/microsoft/
            # onnxruntime/v<VERSION>/include/onnxruntime/core/session/ returned 404
            # for CI's ORT 1.26.0. Microsoft's version-matched NuGet release supplies
            # the complete public header set, including headers split out in newer
            # versions, without installing its runtime binaries or requiring .NET.
            # This download runs only for ONNX builds without supplied local headers
            # (ORT_INCLUDE_DIR / LEAPP_ONNXRUNTIME_INCLUDE_DIR) or extracted headers.
            # Tradeoff: the whole archive downloads (~132 MB for 1.26.0); only headers
            # are extracted and the archive is deleted. Return to individual GitHub
            # downloads once complete, matching headers are available at those URLs
            # for every ORT version used by CI and both CI build/replay suites pass.
            # Headers from a different release must not be used to bypass a 404.
            set(ORT_PACKAGE "${CMAKE_BINARY_DIR}/onnxruntime.nupkg")
            file(DOWNLOAD
                "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ONNXRUNTIME_VERSION}/microsoft.ml.onnxruntime.${ONNXRUNTIME_VERSION}.nupkg"
                "${ORT_PACKAGE}"
                STATUS ORT_DOWNLOAD_STATUS
                TLS_VERIFY ON
            )
            list(GET ORT_DOWNLOAD_STATUS 0 ORT_DOWNLOAD_CODE)
            list(GET ORT_DOWNLOAD_STATUS 1 ORT_DOWNLOAD_MESSAGE)
            if(NOT ORT_DOWNLOAD_CODE EQUAL 0)
                message(FATAL_ERROR
                    "Failed to download ONNX Runtime ${ONNXRUNTIME_VERSION} headers: ${ORT_DOWNLOAD_MESSAGE}. "
                    "Set LEAPP_ONNXRUNTIME_INCLUDE_DIR to matching local headers for an offline build.")
            endif()
            file(ARCHIVE_EXTRACT INPUT "${ORT_PACKAGE}" DESTINATION "${ORT_SDK_DIR}"
                PATTERNS "build/native/include/*")
            file(REMOVE "${ORT_PACKAGE}")
        endif()
    endif()
    if(NOT EXISTS "${ORT_INCLUDE_DIR}/onnxruntime_c_api.h")
        message(FATAL_ERROR "ONNX Runtime C API header not found in ${ORT_INCLUDE_DIR}")
    endif()

    add_library(leapp_wrp_onnx_custom_op SHARED onnx/ort_wrp_runner_op.cc)
    target_include_directories(leapp_wrp_onnx_custom_op PRIVATE "${ORT_INCLUDE_DIR}")
    target_link_libraries(leapp_wrp_onnx_custom_op PRIVATE leapp_warp_runtime_core)
    if(NOT WIN32)
        set_target_properties(leapp_wrp_onnx_custom_op PROPERTIES
            BUILD_RPATH "${WARP_BIN_DIR};${CUDAToolkit_LIBRARY_DIR}"
            INSTALL_RPATH "${WARP_BIN_DIR};${CUDAToolkit_LIBRARY_DIR}"
        )
    endif()
endif()

if(LEAPP_WARP_BUILD_TORCH)
    if(NOT CMAKE_CUDA_COMPILER)
        set(CMAKE_CUDA_COMPILER "${CUDAToolkit_NVCC_EXECUTABLE}" CACHE FILEPATH "CUDA compiler" FORCE)
    endif()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures for Torch-enabled builds")
    endif()
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c "import torch; print(torch.utils.cmake_prefix_path)"
        OUTPUT_VARIABLE TORCH_CMAKE_PREFIX_PATH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY
    )
    list(APPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX_PATH}")
    find_package(Torch 2.7 REQUIRED)
    add_library(leapp_wrp_torch_custom_op SHARED torch/torch_warp_runner_op.cc)
    if(Torch_VERSION VERSION_GREATER_EQUAL "2.13")
        target_compile_features(leapp_wrp_torch_custom_op PRIVATE cxx_std_20)
    endif()
    target_link_libraries(leapp_wrp_torch_custom_op PRIVATE leapp_warp_runtime_core "${TORCH_LIBRARIES}")
    target_include_directories(leapp_wrp_torch_custom_op PRIVATE "${TORCH_INCLUDE_DIRS}")
    if(NOT WIN32)
        set_target_properties(leapp_wrp_torch_custom_op PROPERTIES
            BUILD_RPATH "${WARP_BIN_DIR};${CUDAToolkit_LIBRARY_DIR}"
            INSTALL_RPATH "${WARP_BIN_DIR};${CUDAToolkit_LIBRARY_DIR}"
        )
    endif()
endif()
