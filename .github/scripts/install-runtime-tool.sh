#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Keep release binaries pinned and verified.
set -euo pipefail
archive=true
case "${1:-}" in
  bazel)
    url=https://releases.bazel.build/8.4.2/release/bazel-8.4.2-linux-x86_64
    checksum=4dc8e99dfa802e252dac176d08201fd15c542ae78c448c8a89974b6f387c282c
    archive=false
    ;;
  buildifier)
    url=https://github.com/bazelbuild/buildtools/releases/download/v8.2.1/buildifier-linux-amd64
    checksum=6ceb7b0ab7cf66fceccc56a027d21d9cc557a7f34af37d2101edb56b92fcfa1a
    archive=false
    ;;
  pixi)
    architecture=$(uname -m)
    case "$architecture" in
      x86_64) checksum=f09fcce2b8a2a11d2db5a63863a19ce6c52822083262ea6769c2d6464588b743 ;;
      aarch64) checksum=64022dc6abbdf64d7b4d1ab76b922d62b96ff46596348c3c29df7421e20bb5e3 ;;
      *) echo "Unsupported Pixi architecture: $architecture" >&2; exit 2 ;;
    esac
    url="https://github.com/prefix-dev/pixi/releases/download/v0.84.0/pixi-$architecture-unknown-linux-musl.tar.gz"
    strip_components=0
    ;;
  cargo-deny)
    url=https://github.com/EmbarkStudios/cargo-deny/releases/download/0.20.2/cargo-deny-0.20.2-x86_64-unknown-linux-musl.tar.gz
    checksum=9f12ed4c49936e09b48bf862b595cde2fe64fcbd9d74dfacac6131ca824c8d5f
    strip_components=1
    ;;
  *) echo "Usage: $0 {bazel|buildifier|pixi|cargo-deny}" >&2; exit 2 ;;
esac

download=$(mktemp -d "$RUNNER_TEMP/leapp-tool-XXXXXX")
trap 'rm -rf "$download"' EXIT
curl --fail --location --silent --show-error --retry 3 "$url" -o "$download/tool"
printf '%s  %s\n' "$checksum" "$download/tool" | sha256sum --check
bin_dir="${LEAPP_CI_ROOT:-$RUNNER_TEMP/leapp-runtime-tools}/bin"
mkdir -p "$bin_dir"
if "$archive"; then
  tar -xzf "$download/tool" -C "$download" --strip-components="$strip_components"
else
  mv "$download/tool" "$download/$1"
fi
install -m 755 "$download/$1" "$bin_dir/$1"
echo "$bin_dir" >> "$GITHUB_PATH"
"$bin_dir/$1" --version
