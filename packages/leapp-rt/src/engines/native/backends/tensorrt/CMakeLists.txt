# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)
project(leapp_native_tensorrt LANGUAGES CXX)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "The native TensorRT backend currently requires Linux")
endif()
set(TENSORRT_ROOT "$ENV{TENSORRT_ROOT}" CACHE PATH "TensorRT installation with include/ and lib/")
find_package(CUDAToolkit REQUIRED)
find_path(TENSORRT_INCLUDE_DIR NvInferRuntime.h
  HINTS "${TENSORRT_ROOT}/include" "${TENSORRT_ROOT}/include/${CMAKE_LIBRARY_ARCHITECTURE}"
  REQUIRED)
find_library(TENSORRT_LIBRARY nvinfer
  HINTS "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/lib/${CMAKE_LIBRARY_ARCHITECTURE}"
  REQUIRED)
find_library(TENSORRT_PLUGIN_LIBRARY nvinfer_plugin
  HINTS "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/lib/${CMAKE_LIBRARY_ARCHITECTURE}"
  REQUIRED)
add_subdirectory(../cxx native-backend-sdk)
add_library(leapp_tensorrt_backend SHARED plugin.cc)
target_include_directories(leapp_tensorrt_backend PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(leapp_tensorrt_backend PRIVATE
  lrt::native_backend CUDA::cudart "${TENSORRT_LIBRARY}" "${TENSORRT_PLUGIN_LIBRARY}")
target_include_directories(leapp_tensorrt_backend SYSTEM PRIVATE "${TENSORRT_INCLUDE_DIR}")
target_compile_features(leapp_tensorrt_backend PRIVATE cxx_std_20)
target_compile_options(leapp_tensorrt_backend PRIVATE -Wall -Wextra -Wno-unused-parameter)
target_link_options(leapp_tensorrt_backend PRIVATE "LINKER:--no-undefined")
# Temporary workaround for a reload crash in TensorRT 10.3.0.26 and 11.5.0.63.
# If libnvinfer stays loaded, unloading libnvinfer_plugin leaves dangling plugin
# creators. Remove this flag once supported versions can safely reopen a session.
target_link_options(leapp_tensorrt_backend PRIVATE "LINKER:-z,nodelete")
set_target_properties(leapp_tensorrt_backend PROPERTIES
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
  BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "$ORIGIN;$ORIGIN/lib")
install(TARGETS leapp_tensorrt_backend LIBRARY DESTINATION tensorrt)

# The identity test needs a CUDA 13 GPU host. Keep the driver dependency
# out of plugin builds, including builds on GPU-less packaging runners.
if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13 AND TARGET CUDA::cuda_driver)
  add_executable(tensorrt_stream_test EXCLUDE_FROM_ALL stream_test.cc)
  target_include_directories(tensorrt_stream_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
  target_link_options(tensorrt_stream_test PRIVATE
    "LINKER:--wrap=cudaGetDriverEntryPointByVersion")
  target_link_libraries(tensorrt_stream_test PRIVATE
    lrt::native_backend CUDA::cudart CUDA::cuda_driver)
endif()
