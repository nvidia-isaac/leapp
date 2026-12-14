# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)
project(leapp_native_aoti LANGUAGES CXX)
add_subdirectory(../torch torch)

set(AOTI_LOADER_HEADER "${TORCH_ROOT}/include/torch/csrc/inductor/aoti_package/model_package_loader.h")
if(NOT EXISTS "${AOTI_LOADER_HEADER}")
  message(FATAL_ERROR "Missing AOTInductor package loader header: ${AOTI_LOADER_HEADER}")
endif()

add_library(leapp_aoti_backend SHARED model.cc)
set_target_properties(leapp_aoti_backend PROPERTIES
  OUTPUT_NAME leapp_aoti_backend
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
  BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "$ORIGIN;$ORIGIN/lib")
target_link_libraries(leapp_aoti_backend PRIVATE
  leapp_native_torch ${CMAKE_DL_LIBS})
target_compile_definitions(leapp_aoti_backend PRIVATE
  LEAPP_TORCH_BACKEND=aoti)
install(TARGETS leapp_aoti_backend LIBRARY DESTINATION aoti)

include(../torch/builtin_ops.cmake)
leapp_link_builtin_torch_ops(leapp_aoti_backend)
