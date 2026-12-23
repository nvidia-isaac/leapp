#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Run from any directory in the checkout. Rehearsals only move a local tag;
# production builds must already be checked out at the actual release tag.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
case "${REHEARSAL:-false}" in
  true)
    version=$(python3 -c 'import tomllib; print(tomllib.load(open("packages/leapp-rt/Cargo.toml", "rb"))["package"]["version"])')
    tag="runtime-v$version"
    git tag --force "$tag" HEAD
    ;;
  false)
    tag=${RELEASE_TAG:?Set RELEASE_TAG for production release builds}
    [[ "$tag" == runtime-v* ]] || { echo "Not a runtime release tag: $tag" >&2; exit 1; }
    [[ "$(git rev-parse "refs/tags/$tag^{commit}")" == "$(git rev-parse HEAD)" ]] || {
      echo "Release tag $tag does not identify the checked-out commit" >&2
      exit 1
    }
    ;;
  *) echo "REHEARSAL must be true or false" >&2; exit 1 ;;
esac
python3 packages/leapp-rt/packaging/check_release.py --tag "$tag"
