# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)
project(leapp_native_nativert LANGUAGES CXX)
add_subdirectory(../torch torch)
set(PYTORCH_SOURCE "$ENV{PYTORCH_SOURCE}" CACHE PATH "PyTorch source with submodules, matching LibTorch")
set(NATIVERT_LIBRARY "$ENV{NATIVERT_LIBRARY}" CACHE FILEPATH "NativeRT implementation built for this LibTorch distribution")
foreach(required IN ITEMS
    "${PYTORCH_SOURCE}/version.txt"
    "${PYTORCH_SOURCE}/torch/nativert/executor/Executor.h"
    "${PYTORCH_SOURCE}/third_party/nlohmann/include/nlohmann/json.hpp"
    "${PYTORCH_SOURCE}/third_party/concurrentqueue/moodycamel/concurrentqueue.h"
    "${TORCH_ROOT}/include/torch/headeronly/version.h"
    "${NATIVERT_LIBRARY}")
  if(NOT EXISTS "${required}")
    message(FATAL_ERROR "Missing NativeRT dependency: ${required}")
  endif()
endforeach()
include("${CMAKE_CURRENT_LIST_DIR}/../../../triton/backends/torch/nativert/torch_version.cmake")
leapp_check_nativert_torch_version("${PYTORCH_SOURCE}" "${TORCH_ROOT}")
add_library(leapp_nativert_backend SHARED model.cc)
# The dependency already uses libleapp_nativert.so; keep the adapter distinct.
set_target_properties(leapp_nativert_backend PROPERTIES
  OUTPUT_NAME leapp_nativert_backend
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
  BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "$ORIGIN;$ORIGIN/lib")
target_link_libraries(leapp_nativert_backend PRIVATE
  leapp_native_torch "${NATIVERT_LIBRARY}" ${CMAKE_DL_LIBS})
target_compile_definitions(leapp_nativert_backend PRIVATE
  FMT_HEADER_ONLY LEAPP_TORCH_BACKEND=nativert)
target_include_directories(leapp_nativert_backend PRIVATE
  "${PYTORCH_SOURCE}"
  "${PYTORCH_SOURCE}/third_party/nlohmann/include"
  "${PYTORCH_SOURCE}/third_party/concurrentqueue")
install(TARGETS leapp_nativert_backend LIBRARY DESTINATION nativert)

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
add_dependencies(leapp_nativert_backend leapp_tokenizer_archive)
# Link each PT2 adapter directly into NativeRT so its Torch schema and device kernels
# are available when the backend loads. A C++ adapter can call a Rust kernel through its C ABI.
target_sources(leapp_nativert_backend PRIVATE
  "${TOKENIZER}/torch/torch_tokenizer.cc"
  "${OPERATORS}/warp/torch/torch_warp_runner_op.cc"
  "${OPERATORS}/warp/core/runtime_metadata.cc"
  "${OPERATORS}/warp/core/temp_bundle.cc"
  "${OPERATORS}/warp/core/tensor_view.cc"
  "${OPERATORS}/warp/core/warp_apic_runner.cc"
  "${OPERATORS}/warp/core/wrpb_archive.cc")
target_compile_definitions(leapp_nativert_backend PRIVATE LEAPP_WARP_BUILTIN)
target_link_libraries(leapp_nativert_backend PRIVATE "${TEXT_ARCHIVE}")
target_link_options(leapp_nativert_backend PRIVATE "LINKER:--exclude-libs,libleapp_text_runtime.a")
