# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.28)
project(leapp_native_executorch LANGUAGES CXX)
set(EXECUTORCH_ROOT "$ENV{EXECUTORCH_ROOT}" CACHE PATH "ExecuTorch SDK package directory")
option(LEAPP_EXECUTORCH_CUDA "Enable ExecuTorch CUDA delegate and device I/O" OFF)
find_package(executorch 1.6 CONFIG REQUIRED COMPONENTS runtime kernels_optimized backend_xnnpack
  PATHS "${EXECUTORCH_ROOT}/share/cmake" NO_DEFAULT_PATH)
add_subdirectory(../cxx native-backend-sdk)
add_library(leapp_executorch_backend SHARED plugin.cc)
target_link_libraries(leapp_executorch_backend PRIVATE
  lrt::native_backend executorch::runtime executorch::kernels_optimized executorch::backend_xnnpack)
target_compile_features(leapp_executorch_backend PRIVATE cxx_std_20)
target_compile_options(leapp_executorch_backend PRIVATE -Wall -Wextra -Wno-unused-parameter)
target_link_options(leapp_executorch_backend PRIVATE "LINKER:--no-undefined")
set_target_properties(leapp_executorch_backend PROPERTIES
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
  BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "$ORIGIN;$ORIGIN/lib;${EXECUTORCH_RUNTIME_LIBRARY_DIR}")
if(LEAPP_EXECUTORCH_CUDA)
  find_package(CUDAToolkit 13 REQUIRED)
  target_compile_definitions(leapp_executorch_backend PRIVATE LEAPP_EXECUTORCH_CUDA)
  target_link_libraries(leapp_executorch_backend PRIVATE
    executorch::backend_cuda executorch::extension_cuda CUDA::cudart)
  set_property(TARGET leapp_executorch_backend APPEND PROPERTY INSTALL_RPATH
    "${CUDAToolkit_LIBRARY_DIR}" "${EXECUTORCH_ROOT}/backends/cuda")
endif()
install(TARGETS leapp_executorch_backend LIBRARY DESTINATION executorch)
