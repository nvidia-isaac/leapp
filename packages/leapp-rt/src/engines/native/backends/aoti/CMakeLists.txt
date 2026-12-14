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
  LEAPP_TORCH_BACKEND=aoti LEAPP_WARP_BUILTIN)
install(TARGETS leapp_aoti_backend LIBRARY DESTINATION aoti)

set(OPERATORS "${CMAKE_CURRENT_SOURCE_DIR}/../../../../operators")
get_filename_component(TOKENIZER "${OPERATORS}/tokenizer" REALPATH)
find_program(CARGO_EXECUTABLE cargo REQUIRED)
# Name the target explicitly so CARGO_BUILD_TARGET or a Cargo build.target
# cannot move the archive: the configure-time CARGO_BUILD_TARGET, else the host.
set(TEXT_TARGET "$ENV{CARGO_BUILD_TARGET}")
if(NOT TEXT_TARGET)
  get_filename_component(CARGO_BIN "${CARGO_EXECUTABLE}" DIRECTORY)
  find_program(RUSTC_EXECUTABLE rustc HINTS "${CARGO_BIN}" REQUIRED)
  execute_process(COMMAND "${RUSTC_EXECUTABLE}" -vV OUTPUT_VARIABLE RUSTC_VERSION
                  COMMAND_ERROR_IS_FATAL ANY)
  string(REGEX MATCH "host: ([^\n]+)" _ "${RUSTC_VERSION}")
  set(TEXT_TARGET "${CMAKE_MATCH_1}")
endif()
set(TEXT_ARCHIVE "${CMAKE_CURRENT_BINARY_DIR}/cargo/${TEXT_TARGET}/release/libleapp_text_runtime.a")
add_custom_command(OUTPUT "${TEXT_ARCHIVE}"
  COMMAND "${CMAKE_COMMAND}" -E env --unset=MAKEFLAGS --unset=MFLAGS
          "${CARGO_EXECUTABLE}" rustc --lib --release --locked --crate-type staticlib
          --features standalone --target "${TEXT_TARGET}"
          --manifest-path "${TOKENIZER}/Cargo.toml"
          --target-dir "${CMAKE_CURRENT_BINARY_DIR}/cargo"
  DEPENDS "${TOKENIZER}/Cargo.toml" "${TOKENIZER}/Cargo.lock"
          "${TOKENIZER}/src/lib.rs"
  VERBATIM)
add_custom_target(leapp_tokenizer_archive DEPENDS "${TEXT_ARCHIVE}")
add_dependencies(leapp_aoti_backend leapp_tokenizer_archive)
# Link custom Torch operator adapters directly into the AOTI plugin so their
# Torch schemas and kernels are available when AOTI dlopens model.so.
target_sources(leapp_aoti_backend PRIVATE
  "${TOKENIZER}/torch/torch_tokenizer.cc"
  "${OPERATORS}/warp/torch/torch_warp_runner_op.cc"
  "${OPERATORS}/warp/core/runtime_metadata.cc"
  "${OPERATORS}/warp/core/temp_bundle.cc"
  "${OPERATORS}/warp/core/tensor_view.cc"
  "${OPERATORS}/warp/core/warp_apic_runner.cc"
  "${OPERATORS}/warp/core/wrpb_archive.cc")
target_link_libraries(leapp_aoti_backend PRIVATE "${TEXT_ARCHIVE}")
target_link_options(leapp_aoti_backend PRIVATE "LINKER:--exclude-libs,libleapp_text_runtime.a")
