#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

from pathlib import Path
import os
import shutil
import subprocess
import sys
from textwrap import dedent
from types import SimpleNamespace

import pytest

from leapp import build_operators, native_runtime, text_runtime, warp_runtime
from leapp.leapp_graph.custom_operator_registry.warp_operator.bundle import (
    build_archive,
)

_BUILD_SCRIPT = build_operators


@pytest.mark.skipif(sys.platform != "linux", reason="Linux shared-library regression")
def test_persistent_bundle_cache_with_torch(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++17 compiler required")
    core = _BUILD_SCRIPT._warp_sources() / "core"
    wrapper = tmp_path / "cache.cc"
    wrapper.write_text(
        '#include "temp_bundle.h"\n'
        'extern "C" bool extract_cache(const std::uint8_t* data, std::size_t size) {\n'
        "    return leapp::warp_runtime::ExtractToPersistentCache(\n"
        "        std::string(64, 'a'), data, size).has_value();\n"
        "}\n"
    )
    library = tmp_path / "cache.so"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-shared",
            "-fPIC",
            f"-I{core}",
            str(wrapper),
            str(core / "temp_bundle.cc"),
            str(core / "wrpb_archive.cc"),
            "-o",
            str(library),
        ],
        check=True,
    )
    bundle = tmp_path / "bundle.wrpb"
    bundle.write_bytes(
        build_archive(
            [("capture.wrp", b"capture"), ("modules/kernel.cubin", b"module")]
        )
    )
    # Torch 2.7 exports filesystem symbols that can corrupt a directory iterator
    # built with a newer libstdc++. Exercise extraction after loading Torch.
    subprocess.run(
        [
            sys.executable,
            "-c",
            dedent("""
                import ctypes
                from pathlib import Path
                import resource
                import sys
                import torch

                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
                runtime = ctypes.CDLL(sys.argv[1])
                runtime.extract_cache.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                runtime.extract_cache.restype = ctypes.c_bool
                data = Path(sys.argv[2]).read_bytes()
                cache = Path(sys.argv[3]) / ('a' * 64)
                for _ in range(3):
                    assert runtime.extract_cache(data, len(data))
                    assert (cache / 'capture.wrp').read_bytes() == b'capture'
                    assert (cache / 'modules/kernel.cubin').read_bytes() == b'module'
                    (cache / 'capture.wrp').unlink()
                    (cache / 'modules/kernel.cubin').write_bytes(b'corrupt')
                    guest = cache / 'modules/apic_guest.so'
                    if guest.exists():
                        assert guest.read_bytes() == b'guest'
                    guest.write_bytes(b'guest')
                assert list(cache.parent.iterdir()) == [cache]
            """),
            str(library),
            str(bundle),
            str(tmp_path / "cache"),
        ],
        env={**os.environ, "LEAPP_WARP_APIC_CACHE_DIR": str(tmp_path / "cache")},
        check=True,
    )


@pytest.mark.parametrize("cuda_output,ptx_target_arch", [(None, None), ("cubin", 90)])
def test_import_preserves_warp_compiler_settings(cuda_output, ptx_target_arch):
    pytest.importorskip("warp")
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import warp as wp; "
            f"wp.config.cuda_output = {cuda_output!r}; "
            f"wp.config.ptx_target_arch = {ptx_target_arch!r}; "
            "import leapp; "
            f"assert wp.config.cuda_output == {cuda_output!r}; "
            f"assert wp.config.ptx_target_arch == {ptx_target_arch!r}",
        ],
        check=True,
    )


def _create_build_resources(tmp_path, windows=False):
    warp_dir = tmp_path / "warp"
    (warp_dir / "bin").mkdir(parents=True)
    (warp_dir / "native").mkdir()
    (warp_dir / "bin" / ("warp.dll" if windows else "warp.so")).touch()
    (warp_dir / "native" / "apic.h").touch()

    ort_dir = tmp_path / "onnxruntime"
    (ort_dir / "capi").mkdir(parents=True)
    ort_library = "onnxruntime.dll" if windows else "libonnxruntime.so.1.2.3"
    (ort_dir / "capi" / ort_library).touch()

    torch_dir = tmp_path / "torch"
    (torch_dir / "share" / "cmake" / "Torch").mkdir(parents=True)
    (torch_dir / "share" / "cmake" / "Torch" / "TorchConfig.cmake").touch()

    modules = {
        "warp": SimpleNamespace(__file__=str(warp_dir / "__init__.py")),
        "onnxruntime": SimpleNamespace(
            __file__=str(ort_dir / "__init__.py"),
            __version__="1.2.3",
        ),
        "torch": SimpleNamespace(
            utils=SimpleNamespace(cmake_prefix_path=str(torch_dir / "share" / "cmake"))
        ),
    }
    return modules


def test_cache_directory_respects_xdg_cache_home(tmp_path, monkeypatch):
    monkeypatch.delenv(native_runtime.BUILD_DIR_ENVIRONMENT, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    assert warp_runtime.warp_runtime_build_dir() == (
        tmp_path / "leapp" / "warp-runtime" / "build"
    )


def test_windows_cache_and_artifact_names(tmp_path, monkeypatch):
    monkeypatch.delenv(native_runtime.BUILD_DIR_ENVIRONMENT, raising=False)
    monkeypatch.setattr(native_runtime.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    assert warp_runtime.warp_runtime_build_dir() == (
        tmp_path / "leapp" / "warp-runtime" / "build"
    )
    assert {
        backend: path.name
        for backend, path in warp_runtime.warp_runtime_artifact_paths().items()
    } == {
        "onnx": "leapp_wrp_onnx_custom_op.dll",
        "pt2": "leapp_wrp_torch_custom_op.dll",
    }


def test_environment_override_wins_over_cached_artifact(tmp_path, monkeypatch):
    monkeypatch.delenv(native_runtime.BUILD_DIR_ENVIRONMENT, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cache_library = (
        warp_runtime.warp_runtime_build_dir() / "libleapp_wrp_onnx_custom_op.so"
    )
    cache_library.parent.mkdir(parents=True)
    cache_library.touch()
    override = tmp_path / "override.so"
    override.touch()
    monkeypatch.setenv("LEAPP_WARP_ONNX_CUSTOM_OP_LIBRARY", str(override))

    assert warp_runtime.resolve_warp_runtime_library("onnx") == override


def test_missing_environment_override_does_not_fall_back(tmp_path, monkeypatch):
    monkeypatch.delenv(native_runtime.BUILD_DIR_ENVIRONMENT, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cached_library = (
        warp_runtime.warp_runtime_build_dir() / "libleapp_wrp_torch_custom_op.so"
    )
    cached_library.parent.mkdir(parents=True)
    cached_library.touch()
    missing_override = tmp_path / "missing.so"
    monkeypatch.setenv("LEAPP_WARP_PT2_CUSTOM_OP_LIBRARY", str(missing_override))

    with pytest.raises(FileNotFoundError, match="LEAPP_WARP_PT2_CUSTOM_OP_LIBRARY"):
        warp_runtime.resolve_warp_runtime_library("pt2")


@pytest.mark.parametrize(
    ("missing_resource", "message"),
    [
        ("warp/bin/warp.so", "native library was not found"),
        (
            "onnxruntime/capi/libonnxruntime.so.1.2.3",
            "shared library was not found",
        ),
        (
            "torch/share/cmake/Torch/TorchConfig.cmake",
            "CMake resources were not found",
        ),
    ],
)
def test_build_preflight_reports_missing_native_resources(
    tmp_path, monkeypatch, missing_resource, message
):
    modules = _create_build_resources(tmp_path)
    (tmp_path / missing_resource).unlink()
    monkeypatch.setattr(
        _BUILD_SCRIPT.importlib,
        "import_module",
        lambda name: modules[name],
    )
    monkeypatch.setattr(
        _BUILD_SCRIPT.shutil,
        "which",
        lambda name: f"/usr/bin/{name}",
    )
    monkeypatch.setattr(
        _BUILD_SCRIPT,
        "_find_nvcc",
        lambda: Path("/usr/local/cuda/bin/nvcc"),
    )

    with pytest.raises(RuntimeError, match=message):
        _BUILD_SCRIPT._validate_build_resources()


def test_missing_warp_dependency_recommends_cuda_extra(monkeypatch):
    def missing_module(name):
        raise ImportError(name)

    monkeypatch.setattr(_BUILD_SCRIPT.importlib, "import_module", missing_module)
    monkeypatch.setattr(
        _BUILD_SCRIPT.shutil,
        "which",
        lambda name: "/usr/bin/cmake" if name == "cmake" else None,
    )

    with pytest.raises(RuntimeError, match="never installs dependencies") as exc_info:
        _BUILD_SCRIPT._validate_build_resources()

    message = str(exc_info.value)
    assert "leapp[warp-cu12]" in message
    assert "leapp[warp-cu13]" in message


def test_windows_preflight_reports_missing_warp_import_library(tmp_path, monkeypatch):
    modules = _create_build_resources(tmp_path, windows=True)
    monkeypatch.setattr(_BUILD_SCRIPT.sys, "platform", "win32")
    monkeypatch.delenv("LEAPP_WARP_IMPORT_LIBRARY", raising=False)
    monkeypatch.setattr(
        _BUILD_SCRIPT.importlib,
        "import_module",
        lambda name: modules[name],
    )
    monkeypatch.setattr(
        _BUILD_SCRIPT.shutil,
        "which",
        lambda name: f"C:/{name}.exe",
    )

    with pytest.raises(RuntimeError, match="LEAPP_WARP_IMPORT_LIBRARY"):
        _BUILD_SCRIPT._validate_build_resources()


def test_build_configures_both_adapters(tmp_path, monkeypatch):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "CMakeLists.txt").touch()
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    stale_file = build_dir / "stale"
    stale_file.touch()
    commands = []

    def run(command, check):
        commands.append(command)
        if "--build" in command:
            for path in warp_runtime.warp_runtime_artifact_paths(build_dir).values():
                path.touch()

    monkeypatch.setattr(_BUILD_SCRIPT, "_warp_sources", lambda: source_dir)
    monkeypatch.setattr(
        _BUILD_SCRIPT,
        "_validate_build_resources",
        lambda: (Path("/usr/local/cuda/bin/nvcc"), None),
    )
    monkeypatch.setattr(_BUILD_SCRIPT.subprocess, "run", run)

    artifacts = _BUILD_SCRIPT.build_warp_runtime(build_dir)

    assert len(commands) == 2
    assert "-DLEAPP_WARP_BUILD_ONNX=ON" in commands[0]
    assert "-DLEAPP_WARP_BUILD_TORCH=ON" in commands[0]
    assert set(artifacts) == {"onnx", "pt2"}
    assert not stale_file.exists()


def test_discovery_reports_cache_and_missing_artifacts(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(native_runtime.BUILD_DIR_ENVIRONMENT, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("LEAPP_WARP_ONNX_CUSTOM_OP_LIBRARY", raising=False)
    monkeypatch.delenv("LEAPP_WARP_PT2_CUSTOM_OP_LIBRARY", raising=False)
    onnx_library = (
        warp_runtime.warp_runtime_build_dir() / "libleapp_wrp_onnx_custom_op.so"
    )
    onnx_library.parent.mkdir(parents=True)
    onnx_library.touch()

    assert not _BUILD_SCRIPT.show_status("warp")
    output = capsys.readouterr().out
    assert f"warp onnx: {onnx_library} (built)" in output
    assert "warp pt2:" in output
    assert "(missing)" in output


def test_build_root_locates_every_operator(tmp_path, monkeypatch):
    """One root serves the build and runtime lookup, as InferenceManager uses it."""
    monkeypatch.setenv(native_runtime.BUILD_DIR_ENVIRONMENT, str(tmp_path))
    resolvers = {
        "warp": warp_runtime.resolve_warp_runtime_library,
        "tokenizer": text_runtime.resolve_library,
    }
    for name, operator in build_operators.OPERATORS.items():
        for backend, path in operator.artifacts(None).items():
            monkeypatch.delenv(operator.environments[backend], raising=False)
            assert path.is_relative_to(tmp_path / name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            assert resolvers[name](backend).resolve() == path.resolve()


def test_default_build_skips_unavailable_operators(tmp_path, monkeypatch, capsys):
    built = []

    def operator(reason):
        return build_operators.Operator(
            lambda build_dir: built.append(build_dir) or {},
            lambda build_dir: {},
            {},
            lambda: reason,
        )

    monkeypatch.setattr(
        build_operators,
        "OPERATORS",
        {"ready": operator(None), "absent": operator("not installed")},
    )
    assert build_operators.main(["--build-dir", str(tmp_path)]) == 0
    assert built == [tmp_path / "ready"]
    assert "Skipped absent: not installed." in capsys.readouterr().out
    # A named operator is built even when a default build would skip it.
    assert build_operators.main(["absent"]) == 0
    assert built[-1] is None


def test_deprecated_warp_command_builds_into_the_given_directory(
    tmp_path, monkeypatch, capsys
):
    calls = []
    monkeypatch.setattr(
        build_operators,
        "build",
        lambda name, build_dir: calls.append((name, build_dir)) or {},
    )

    assert build_operators.deprecated_warp_main(["--build-dir", str(tmp_path)]) == 0
    assert calls == [("warp", tmp_path)]
    assert "deprecated" in capsys.readouterr().err
