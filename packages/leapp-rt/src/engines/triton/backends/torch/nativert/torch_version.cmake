# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# NativeRT is compiled from PyTorch sources against LibTorch's internal C++ API,
# so the sources and LibTorch must come from the same release. Any release from
# the minimum onward is accepted; the minimum is the oldest validated release.
set(LEAPP_NATIVERT_MIN_TORCH_VERSION 2.12.1)
# NativeRT internals have no stability guarantee. Releases newer than the newest
# tested minor release still build, with a warning. Bump this with CI's PyTorch.
set(LEAPP_NATIVERT_NEWEST_TESTED_TORCH_VERSION 2.15)

function(leapp_check_nativert_torch_version pytorch_source torch_root)
  file(READ "${pytorch_source}/version.txt" source_version)
  # Source checkouts report e.g. 2.15.0a0 or 2.15.0a0+git1234567.
  string(REGEX MATCH "^[0-9]+\\.[0-9]+\\.[0-9]+" source_version "${source_version}")
  file(READ "${torch_root}/include/torch/headeronly/version.h" header)
  set(parts)
  foreach(part IN ITEMS MAJOR MINOR PATCH)
    if(NOT header MATCHES "#define TORCH_VERSION_${part} ([0-9]+)")
      message(FATAL_ERROR "Cannot read TORCH_VERSION_${part} from ${torch_root}")
    endif()
    list(APPEND parts "${CMAKE_MATCH_1}")
  endforeach()
  list(JOIN parts "." torch_version)
  if(NOT source_version)
    message(FATAL_ERROR "Cannot read the PyTorch version from ${pytorch_source}/version.txt")
  endif()
  if(NOT source_version VERSION_EQUAL torch_version)
    message(FATAL_ERROR "PyTorch source ${source_version} does not match LibTorch "
      "${torch_version}; NativeRT must be built from the matching PyTorch source")
  endif()
  if(torch_version VERSION_LESS LEAPP_NATIVERT_MIN_TORCH_VERSION)
    message(FATAL_ERROR "NativeRT requires LibTorch ${LEAPP_NATIVERT_MIN_TORCH_VERSION} "
      "or newer; found ${torch_version}")
  endif()
  list(GET parts 0 major)
  list(GET parts 1 minor)
  if("${major}.${minor}" VERSION_GREATER LEAPP_NATIVERT_NEWEST_TESTED_TORCH_VERSION)
    message(WARNING "LibTorch ${torch_version} is newer than the newest tested release "
      "(${LEAPP_NATIVERT_NEWEST_TESTED_TORCH_VERSION}); NativeRT internals may have changed")
  endif()
endfunction()
