# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise packaging boundaries without downloading deployment SDKs."""

import base64
import contextlib
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import unittest
from email import message_from_bytes
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packaging"))
import check_release
import consumer
import sdk

LINUX_CC = sys.platform == "linux" and shutil.which("cc")
INSTALLER = check_release.ROOT / "scripts/leapp-install-onnx-tensorrt"


def write(path, text=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def compile_shared(path, source="int value(void) { return 1; }", *flags):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "cc",
            "-shared",
            "-fPIC",
            "-x",
            "c",
            "-",
            "-o",
            path,
            f"-Wl,-soname,{path.name}",
            *flags,
        ],
        input=source,
        text=True,
        check=True,
    )


def write_build(root, paths, **settings):
    metadata = {
        "version": "0.1.0",
        "source_sha256": "test",
        "glibc": "2.39",
        "l4t": None,
        "tools": {},
        "onnx_cuda": False,
        **settings,
    }
    write(root / "build.json", json.dumps(metadata))
    write(root / "sdk.json", json.dumps(paths))


def bundle(backend):
    return SimpleNamespace(
        model_names=lambda: ["node"], model_parameters=lambda _: {"backend": backend}
    )


class PackagingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def isolate_discovery(self):
        """Load Python discovery without an installed LEAPP or ambient SDKs."""
        path = check_release.ROOT / "bindings/python/python/lrt/_backends.py"
        package = ModuleType("packaging_test_lrt")
        package.__path__ = [str(path.parent)]
        self.enterContext(patch.dict(sys.modules, {package.__name__: package}))
        spec = importlib.util.spec_from_file_location(
            "packaging_test_lrt._backends", path
        )
        backends = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(backends)
        backends._onnx.installed.cache_clear()
        backends._onnx._dependencies.cache_clear()
        self.enterContext(
            patch.object(
                backends._onnx,
                "distribution",
                side_effect=importlib.metadata.PackageNotFoundError,
            )
        )
        self.enterContext(patch.dict(os.environ, clear=True))
        self.enterContext(patch.object(sys, "prefix", str(self.root)))

        def find_fixture(name):
            directory = self.root / name
            if directory.is_dir():
                return SimpleNamespace(submodule_search_locations=[str(directory)])
            return None

        self.enterContext(patch.object(backends, "find_spec", side_effect=find_fixture))
        return backends

    @unittest.skipUnless(LINUX_CC, "Linux cc")
    def test_private_onnx_wheel_and_native_archive_relocate(self):
        import onnx_backend

        source = self.root / "sdk"
        compile_shared(source / "libonnxruntime.so.1.32.0")
        notices = [
            write(source / "LICENSE", "ORT license"),
            write(source / "ThirdPartyNotices.txt", "Dependency notices"),
        ]
        output = self.root / "artifacts"
        origin = "https://example.test/ort.tgz#sha256=" + "a" * 64

        def build_conda(*args):
            recipe = Path(args[args.index("--recipe") + 1])
            self.assertEqual(list(recipe.parent.iterdir()), [recipe])
            self.assertNotEqual(recipe.parent, output)
            self.assertIn("leapp-backend-onnx", recipe.read_text())

        with patch.object(onnx_backend, "run", side_effect=build_conda) as build:
            report = onnx_backend.package(
                source, output, "cpu", notices, origin, conda=True
            )
        build.assert_called_once()
        with ZipFile(output / report["wheel"]) as wheel:
            metadata = message_from_bytes(
                wheel.read("leapp_rt_onnx_cpu-0.1.0.dist-info/METADATA")
            )
            self.assertEqual(metadata.get_all("Requires-Dist"), ["leapp-rt==0.1.0"])
            self.assertEqual(metadata["License-Expression"], "MIT")
            self.assertEqual(len(metadata.get_all("License-File")), 2)
            wheel.extractall(self.root / "first prefix")
        first = self.root / "first prefix"
        relocated = self.root / "relocated prefix"
        first.rename(relocated)
        shutil.rmtree(source)
        script = "import ctypes,sys; assert ctypes.CDLL(sys.argv[1]).value() == 1"
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                script,
                relocated / "_leapp_rt_onnx_cpu/lib/libonnxruntime.so",
            ],
            env={},
            check=True,
        )
        with tarfile.open(output / report["archive"]) as archive:
            archive.extractall(self.root / "native", filter="data")
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                script,
                self.root
                / "native/lib/leapp/native-backends/onnxruntime/libonnxruntime.so",
            ],
            env={},
            check=True,
        )
        self.assertIn(
            "leapp-backend-onnx", (output / report["conda_recipe"]).read_text()
        )
        self.assertEqual(list(output.glob(".onnx-*")), [])

    @unittest.skipUnless(LINUX_CC, "Linux cc")
    def test_private_gpu_onnx_rejects_missing_and_wrong_providers(self):
        import onnx_backend

        for stack, cuda, trt in [("cuda12", "12", "10"), ("cuda13", "13", "11")]:
            with self.subTest(stack=stack):
                root = self.root / stack
                version = onnx_backend.STACKS[stack].get(
                    "ort_version", onnx_backend.CONFIG["ort_version"]
                )
                compile_shared(root / f"libonnxruntime.so.{version}")
                with self.assertRaisesRegex(RuntimeError, "Missing.*shared"):
                    onnx_backend.libraries(root, stack)
                compile_shared(root / "libonnxruntime_providers_shared.so")
                with self.assertRaisesRegex(RuntimeError, "Missing.*cuda"):
                    onnx_backend.libraries(root, stack)
                compile_shared(root / f"libcudart.so.{cuda}")
                compile_shared(
                    root / "libonnxruntime_providers_cuda.so",
                    "int value(void); int load(void) { return value(); }",
                    f"-L{root}",
                    f"-l:libcudart.so.{cuda}",
                )
                with self.assertRaisesRegex(RuntimeError, "Missing.*tensorrt"):
                    onnx_backend.libraries(root, stack)
                provider = root / "libonnxruntime_providers_tensorrt.so"
                compile_shared(provider)
                with self.assertRaisesRegex(RuntimeError, f"libnvinfer.so.{trt}"):
                    onnx_backend.libraries(root, stack)
                for name in (f"libnvinfer.so.{trt}", f"libnvonnxparser.so.{trt}"):
                    compile_shared(root / name)
                compile_shared(
                    provider,
                    "int value(void); int load(void) { return value(); }",
                    f"-L{root}",
                    "-Wl,--no-as-needed",
                    f"-l:libnvinfer.so.{trt}",
                    f"-l:libnvonnxparser.so.{trt}",
                )
                self.assertEqual(len(onnx_backend.libraries(root, stack)), 4)
                compile_shared(root / "libonnxruntime_providers_cuda.so")
                with self.assertRaisesRegex(RuntimeError, f"libcudart.so.{cuda}"):
                    onnx_backend.libraries(root, stack)

    def test_private_onnx_selection_and_explicit_override(self):
        backends = self.isolate_discovery()
        private = backends._onnx
        installed = {}

        def lookup(name):
            if name == "leapp-rt":
                return SimpleNamespace(version="0.1.0")
            if name not in installed:
                raise importlib.metadata.PackageNotFoundError(name)
            return SimpleNamespace(locate_file=lambda relative: self.root / relative)

        self.enterContext(patch.object(private, "distribution", side_effect=lookup))
        installed["leapp-rt-onnx-cpu"] = True
        library = write(self.root / "_leapp_rt_onnx_cpu/lib/libonnxruntime.so")
        # A previously installed helper or automatic native plugin directory
        # must not silently replace the newly selected pip stack.
        write(self.root / "share/leapp/onnx-tensorrt/current/lib/libonnxruntime.so")
        (self.root / "lib/leapp/native-backends").mkdir(parents=True)
        write(
            library.parent.parent / "manifest.json",
            json.dumps(
                {
                    "stack": "cpu",
                    "version": "0.1.0",
                    "architecture": __import__("platform").machine(),
                    "glibc": "2.28",
                }
            ),
        )
        with patch.object(
            private.ctypes, "CDLL", side_effect=AssertionError("CPU must not load CUDA")
        ):
            backends.configure(bundle("onnx"))
        self.assertEqual(os.environ["ORT_DYLIB_PATH"], str(library))
        with self.assertRaisesRegex(RuntimeError, "CPU-only ORT"):
            backends.configure(bundle("onnx"), cuda=True)
        del os.environ["ORT_DYLIB_PATH"]
        backends._discover.cache_clear()
        private.installed.cache_clear()
        installed["leapp-rt-onnx-cuda13"] = True
        # Broken ONNX installations do not block unrelated backend sessions.
        backends.configure(bundle("trt"))
        with self.assertRaisesRegex(RuntimeError, "Conflicting ORT"):
            backends.configure(bundle("onnx"))
        os.environ["ORT_DYLIB_PATH"] = "/external/libonnxruntime.so"
        backends._discover.cache_clear()
        backends.configure(bundle("onnx"), cuda=True)
        self.assertEqual(os.environ["ORT_DYLIB_PATH"], "/external/libonnxruntime.so")
        os.environ.pop("ORT_DYLIB_PATH")
        os.environ["LEAPP_NATIVE_BACKENDS"] = "/external/plugins"
        backends._discover.cache_clear()
        backends.configure(bundle("onnx"), cuda=True)
        self.assertNotIn("ORT_DYLIB_PATH", os.environ)

    def test_private_server_onnx_rejects_jetson_but_cpu_is_supported(self):
        private = self.isolate_discovery()._onnx
        release = Path("/etc/nv_tegra_release")
        is_file = Path.is_file
        self.enterContext(
            patch.object(Path, "is_file", lambda path: path == release or is_file(path))
        )
        self.enterContext(
            patch.object(private.platform, "libc_ver", return_value=("glibc", "2.39"))
        )
        self.enterContext(
            patch.object(
                private, "distribution", return_value=SimpleNamespace(version="0.1.0")
            )
        )
        for stack in ("cpu", "cuda13"):
            with self.subTest(stack=stack):
                library = write(self.root / stack / "lib/libonnxruntime.so")
                write(
                    library.parent.parent / "manifest.json",
                    json.dumps(
                        {
                            "stack": stack,
                            "version": "0.1.0",
                            "architecture": private.platform.machine(),
                            "glibc": "2.28",
                        }
                    ),
                )
                with patch.object(
                    private,
                    "installed",
                    return_value=(stack, library.parent.parent, None),
                ):
                    if stack == "cpu":
                        self.assertTrue(private.configure())
                    else:
                        with self.assertRaisesRegex(
                            RuntimeError, "not supported on Jetson"
                        ):
                            private.configure()

    @unittest.skipUnless(LINUX_CC and shutil.which("git"), "Linux compiler and git")
    def test_ort_source_build_validates_sdk_and_preserves_output_path(self):
        import onnx_backend

        source = self.root / "source"
        source.mkdir()
        write(
            source / "build.sh",
            '#!/bin/sh\nwhile [ "$#" -gt 0 ]; do\n if [ "$1" = --build_dir ]; then shift; directory=$1; fi\n shift\ndone\nmkdir -p "$directory/Release"\n',
        )
        subprocess.run(["git", "init", "-q", source], check=True)
        subprocess.run(["git", "-C", source, "add", "build.sh"], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                source,
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-qm",
                "fixture",
            ],
            check=True,
        )
        revision = subprocess.check_output(
            ["git", "-C", source, "rev-parse", "HEAD"], text=True
        ).strip()
        cuda = self.root / "cuda"
        nvcc = write(
            cuda / "bin/nvcc",
            '#!/bin/sh\nprintf "Cuda compilation tools, release 13.2, V13.2.86\\n"\n',
        )
        nvcc.chmod(0o755)
        sdk_root = self.root / "tensorrt"
        write(
            sdk_root / "include/NvInferVersion.h",
            "#define NV_TENSORRT_MAJOR 11\n#define NV_TENSORRT_MINOR 5\n#define NV_TENSORRT_PATCH 0\n#define NV_TENSORRT_BUILD 63\n",
        )
        with patch.dict(onnx_backend.CONFIG, ort_revision=revision):
            output = self.root / "output with spaces"
            result = onnx_backend.build(
                source, output, "cuda13", cuda, self.root, sdk_root
            )
            self.assertEqual(result, output / "Release")
            self.assertTrue(result.is_dir())
            nvcc.write_text('#!/bin/sh\nprintf "release 12.6\\n"\n')
            with self.assertRaisesRegex(RuntimeError, "requires CUDA 13.2"):
                onnx_backend.build(source, output, "cuda13", cuda, self.root, sdk_root)

    def test_private_gpu_dependency_errors_are_actionable(self):
        backends = self.isolate_discovery()
        private = backends._onnx

        def missing(name):
            raise importlib.metadata.PackageNotFoundError(name)

        with (
            patch.object(private, "distribution", side_effect=missing),
            self.assertRaisesRegex(RuntimeError, "needs nvidia-cuda-runtime==13.2.86"),
        ):
            private._dependencies("cuda13")

        def wrong_version(name):
            if name == "nvidia-cudnn-cu12":
                return missing(name)
            return SimpleNamespace(version="13.0.0")

        with (
            patch.object(private, "distribution", side_effect=wrong_version),
            self.assertRaisesRegex(RuntimeError, "installed 13.0.0"),
        ):
            private._dependencies("cuda13")
        with (
            patch.object(
                private, "distribution", return_value=SimpleNamespace(version="9.3.0")
            ),
            self.assertRaisesRegex(RuntimeError, "separate environments"),
        ):
            private._dependencies("cuda13")

    @unittest.skipUnless(LINUX_CC, "Linux cc")
    def test_native_cuda12_includes_linux_tensorrt_and_its_license(self):
        import onnx_backend

        config = onnx_backend.STACKS["cuda12"]
        libraries = self.root / "tensorrt_libs"
        for name in [
            "libnvinfer.so.10",
            "libnvinfer_plugin.so.10",
            "libnvonnxparser.so.10",
            "libnvinfer_builder_resource.so.10.3.0",
            "libnvinfer_builder_resource_win.so.10.3.0",
        ]:
            compile_shared(libraries / name)
        notice = write(
            self.root / "trt.dist-info/LICENSE.txt", "NVIDIA TensorRT notice"
        )
        dist = SimpleNamespace(
            version="10.3.0",
            files=[notice.relative_to(self.root)],
            locate_file=lambda relative: self.root / relative,
        )
        destination = self.root / "native/lib"
        destination.mkdir(parents=True)
        notices = self.root / "native/notices"
        notices.mkdir()
        with patch.object(onnx_backend, "distribution", return_value=dist):
            records = onnx_backend.bundle_tensorrt(
                destination, notices, config, sdk.native_platform(), "2.28"
            )
        self.assertEqual(len(records), 4)
        self.assertTrue(
            (destination / "libnvinfer_builder_resource.so.10.3.0").is_file()
        )
        self.assertFalse(
            (destination / "libnvinfer_builder_resource_win.so.10.3.0").exists()
        )
        self.assertEqual(next(notices.iterdir()).read_text(), "NVIDIA TensorRT notice")
        self.assertFalse(
            any(
                "libnvinfer " in requirement
                for requirement in onnx_backend.native_requirements(config)
            )
        )

    def test_release_staging_keeps_extras_and_includes_plugins(self):
        from wheels import BUNDLED_NAMESPACE, PLUGINS, stage_for_maturin

        manifest = check_release.ROOT / "bindings/python/pyproject.toml"
        pyproject = write(self.root / "pyproject.toml", manifest.read_text())
        project = tomllib.loads(pyproject.read_text())["project"]

        def stage(backend, root, *_):
            write(root / "backends" / backend / PLUGINS[backend])
            return backend, set(), {"NOTICE": manifest}

        with patch("wheels.stage_plugin", side_effect=stage):
            stage_for_maturin(
                self.root,
                {"version": project["version"], "glibc": "2.39"},
                "test",
                dict.fromkeys(PLUGINS),
                {},
                {"cuda": "13.0"},
            )

        bundled = tomllib.loads(pyproject.read_text())["project"]
        self.assertEqual(
            bundled["optional-dependencies"], project["optional-dependencies"]
        )
        self.assertEqual(bundled["license"], "Apache-2.0")
        self.assertIn("backend-licenses/**/*", bundled["license-files"])
        destination = self.root / "wheel-data/platlib" / BUNDLED_NAMESPACE
        for backend, plugin in PLUGINS.items():
            self.assertTrue((destination / "backends" / backend / plugin).is_file())
            self.assertTrue(
                (self.root / "backend-licenses" / backend / "NOTICE").is_file()
            )

    @unittest.skipUnless(LINUX_CC, "Linux cc")
    def test_wheel_set_rejects_unmapped_dependencies_and_abi_drift(self):
        from wheels import build_wheels

        root = self.root
        torch = root / "torch"
        write(torch / "LICENSE", "Torch notice")
        write(torch / "third_party/llvm-openmp/LICENSE.txt", "LLVM notice")
        versions = {"cuda": "13.0", "tensorrt": "11.5.0.63", "torch": "2.15.0"}
        write_build(
            root,
            {"torch": str(torch)},
            versions=versions,
            platform=sdk.native_platform(),
            glibc="2.28",
            l4t="38.4",
            runtime_release=True,
            engines=["native"],
            backends=["torchscript", "tensorrt"],
        )
        plugins = root / "stage"
        compile_shared(
            plugins
            / "leapp-backend-torchscript/lib/leapp/native-backends/torchscript/libleapp_torchscript.so"
        )
        plugin = (
            plugins
            / "leapp-backend-tensorrt/lib/leapp/native-backends/tensorrt/libleapp_tensorrt_backend.so"
        )
        source = "int value(void); int load(void) { return value(); }"
        compile_shared(root / "libnvinfer.so.11")
        compile_shared(plugin, source, f"-L{root}", "-l:libnvinfer.so.11")

        self.enterContext(patch("wheels.inspect_sdk", return_value=versions))
        output = root / "wheels"
        packages = build_wheels(root, output)["packages"]
        package = packages["leapp-rt-tensorrt-cuda13"]
        self.assertEqual(
            package["dependencies"],
            ["leapp-rt==0.1.0", "tensorrt-cu13-libs>=11.5.0.63,<12"],
        )
        machine = {"linux-64": "x86_64", "linux-aarch64": "aarch64"}[
            sdk.native_platform()
        ]
        self.assertTrue(
            package["archive"].endswith(f"-py3-none-manylinux_2_28_{machine}.whl")
        )
        for backend, expected_notices in (
            ("tensorrt", []),
            ("torchscript", ["Torch notice", "LLVM notice"]),
        ):
            package = packages[f"leapp-rt-{backend}-cuda13"]
            with (
                self.subTest(backend=backend),
                ZipFile(output / package["archive"]) as wheel,
            ):
                metadata = next(
                    name for name in wheel.namelist() if name.endswith("/METADATA")
                )
                manifest = f"_leapp_rt_backends/metadata/leapp-rt-{backend}-cuda13.json"
                manifest = json.loads(wheel.read(manifest))
                self.assertIsNone(manifest["l4t"])
                dist = metadata.removesuffix("METADATA")
                fields = message_from_bytes(wheel.read(metadata))
                # Discovery checks these for bundled plugins, which have no
                # Requires-Dist of their own.
                self.assertCountEqual(
                    manifest["requirements"],
                    [
                        requirement
                        for requirement in fields.get_all("Requires-Dist")
                        if not requirement.startswith("leapp-rt")
                    ],
                )
                self.assertEqual(fields["License-Expression"], "Apache-2.0")
                notices = fields.get_all("License-File")
                self.assertIn("LEAPP-LICENSE", notices)
                self.assertCountEqual(
                    [
                        wheel.read(dist + "licenses/" + name).decode()
                        for name in notices
                        if name != "LEAPP-LICENSE"
                    ],
                    expected_notices,
                )
                binaries = [
                    name
                    for name in wheel.namelist()
                    if name.endswith(".so") or ".so." in name
                ]
                self.assertEqual(len(binaries), 1)
                self.assertTrue(
                    binaries[0].startswith(f"_leapp_rt_backends/backends/{backend}/")
                )

        symbols = write(root / "symbols.ver", "GLIBCXX_3.4.29 { global: value; };")
        compile_shared(root / "libunmapped.so.1")
        compile_shared(
            root / "libstdc++.so.6",
            "int value(void) { return 1; }",
            f"-Wl,--version-script={symbols}",
        )
        for library, error in (
            ("libunmapped.so.1", "none of its required PyPI packages provide"),
            ("libstdc++.so.6", "GLIBCXX_3.4.29"),
        ):
            with self.subTest(library=library):
                compile_shared(plugin, source, f"-L{root}", f"-l:{library}")
                rejected = root / "rejected"
                with self.assertRaisesRegex(RuntimeError, error):
                    build_wheels(root, rejected)
                # TorchScript builds first. A later failure can leave no partial set.
                self.assertEqual(list(rejected.iterdir()), [])

    @unittest.skipUnless(LINUX_CC, "Linux cc")
    def test_wheel_dependencies_from_another_prefix(self):
        vendor = self.root / "vendor"
        relative = "tensorrt_libs/libnvinfer.so.11"
        library = vendor / relative
        compile_shared(library)
        site = self.root / "app"
        namespace = site / "_leapp_rt_backends"
        plugin = namespace / "backends/tensorrt/libleapp_tensorrt_backend.so"
        compile_shared(
            plugin,
            "int value(void); int load(void) { return value(); }",
            f"-L{library.parent}",
            "-l:libnvinfer.so.11",
        )
        write(
            site / "leapp_rt-0.1.0.dist-info/METADATA",
            "Name: leapp-rt\nVersion: 0.1.0\n",
        )
        write(
            vendor / "tensorrt_cu13_libs-11.5.0.dist-info/METADATA",
            "Name: tensorrt-cu13-libs\nVersion: 11.5.0\n",
        )
        write(
            namespace / "metadata/tensorrt.json",
            json.dumps(
                {
                    "package": "leapp-rt-tensorrt-cuda13",
                    "version": "0.1.0",
                    "platform": sdk.native_platform(),
                    "glibc": "2.28",
                    "build": "test",
                    "external_libraries": {relative: "tensorrt-cu13-libs"},
                }
            ),
        )
        # Exercise the discovery path used by Session.open in a fresh process.
        script = """
import ctypes
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path[:0] = sys.argv[1:]
import types
package = types.ModuleType("packaging_test_lrt")
package.__path__ = [sys.argv[-1]]
sys.modules[package.__name__] = package
from packaging_test_lrt import _backends

bundle = SimpleNamespace(
    model_names=lambda: ["node"], model_parameters=lambda _: {"backend": "trt"}
)
_backends.configure(bundle, cuda=True)
path = Path(os.environ["LEAPP_NATIVE_BACKENDS"]) / "tensorrt/libleapp_tensorrt_backend.so"
assert ctypes.CDLL(str(path)).load() == 1
"""
        bindings = check_release.ROOT / "bindings/python/python/lrt"
        subprocess.run(
            [sys.executable, "-I", "-c", script, site, vendor, bindings],
            env={},
            check=True,
        )

    def test_pip_discovery_rejects_overwritten_onnxruntime(self):
        backends = self.isolate_discovery()
        site = self.root
        library = "onnxruntime/capi/libonnxruntime.so.1.32.0"
        nvidia = site / "nvidia"
        runtime = write(nvidia / "cu13/lib/libcudart.so.13")
        load = self.enterContext(patch.object(backends.ctypes, "CDLL"))
        distributions = {}
        for name, contents in (("onnxruntime", "cpu"), ("onnxruntime-gpu", "gpu")):
            dist = site / (name.replace("-", "_") + "-1.32.0.dist-info")
            write(dist / "METADATA", f"Name: {name}\nVersion: 1.32.0\n")
            digest = (
                base64.urlsafe_b64encode(hashlib.sha256(contents.encode()).digest())
                .decode()
                .rstrip("=")
            )
            record = f"{library},sha256={digest},3\n"
            if name.endswith("-gpu"):
                write(site / backends.CUDA_PROVIDER)
                record += f"{backends.CUDA_PROVIDER},,0\n"
            write(dist / "RECORD", record)
            distributions[name] = importlib.metadata.PathDistribution(dist)

        self.enterContext(
            patch.object(
                backends, "distribution", side_effect=distributions.__getitem__
            )
        )
        packages = {"onnxruntime": list(distributions)}
        self.enterContext(
            patch.object(backends, "packages_distributions", return_value=packages)
        )
        for contents, error in (
            ("gpu", ""),
            ("cpu", "replaced the CUDA build"),
            ("mix", "files are now mixed"),
        ):
            with self.subTest(contents=contents):
                write(site / library, contents)
                backends._discover.cache_clear()
                os.environ.pop("ORT_DYLIB_PATH", None)
                if error:
                    backends.configure(bundle("jit"))
                    with self.assertRaisesRegex(RuntimeError, error):
                        backends.configure(bundle("onnx"))
                else:
                    backends.configure(bundle("onnx"))
                    self.assertEqual(os.environ["ORT_DYLIB_PATH"], str(site / library))
                    load.assert_not_called()
                    backends.configure(bundle("onnx"), cuda=True)
                    load.assert_called_once_with(str(runtime))
        packages["onnxruntime"] = ["onnxruntime-gpu"]
        (site / library).unlink()
        backends._discover.cache_clear()
        with self.assertRaisesRegex(RuntimeError, "libraries are missing"):
            backends.configure(bundle("onnx"))

    def test_backend_discovery_scopes_cpu_torch_and_rejects_mixed_builds(self):
        backends = self.isolate_discovery()
        root = self.root / "_leapp_rt_backends"
        item = {
            "package": "leapp-rt-torchscript-cuda13",
            "version": "0.1.0",
            "build": "one",
            "platform": "linux-64",
            "glibc": "2.28",
        }
        write(root / "metadata/torchscript.json", json.dumps(item))
        self.enterContext(
            patch.object(
                backends,
                "version",
                side_effect={"leapp-rt": "0.1.0", "torch": "2.15.0+cpu"}.__getitem__,
            )
        )
        self.enterContext(
            patch.object(backends.platform, "machine", return_value="x86_64")
        )
        self.enterContext(
            patch.object(backends.platform, "libc_ver", return_value=("glibc", "2.39"))
        )
        self.enterContext(
            patch.object(backends, "packages_distributions", return_value={})
        )

        backends.configure(bundle("onnx"))
        with self.assertRaisesRegex(RuntimeError, "CPU-only.*torch==2.15.0") as caught:
            backends.configure(bundle("jit"))
        self.assertNotIn("--no-deps", str(caught.exception))

        write(self.root / "torch/lib/libtorch_cuda.so")
        other_prefix = self.root / "vendor"
        (other_prefix / "nvidia").mkdir(parents=True)
        os.environ.clear()
        backends._discover.cache_clear()
        with (
            patch.object(sys, "path", [str(self.root), str(other_prefix)]),
            patch.object(backends, "import_module") as imported,
        ):
            backends.configure(bundle("onnx"))
            imported.assert_not_called()
            backends.configure(bundle("jit"))
            backends.configure(bundle("jit"))
            imported.assert_called_once_with("torch")

        os.environ.clear()
        write(root / "metadata/nativert.json", json.dumps({**item, "build": "two"}))
        backends._discover.cache_clear()
        with self.assertRaisesRegex(RuntimeError, "different builds"):
            backends.configure(bundle("onnx"))

        bundled = self.root / "_leapp_rt_bundled_backends"
        write(bundled / "metadata/torchscript.json", json.dumps(item))
        self.enterContext(
            patch.object(backends, "__file__", str(self.root / "lrt/_backends.py"))
        )
        backends.configure(bundle("onnx"))
        self.assertEqual(os.environ["LEAPP_NATIVE_BACKENDS"], str(bundled / "backends"))

        # Release wheels bundle every plugin whether or not its extra is
        # installed, so discovery checks the extra's packages before loading.
        installed = {"leapp-rt": "0.1.0", "torch": "2.7.1+cu126"}

        def version(name):
            if name not in installed:
                raise backends.PackageNotFoundError(name)
            return installed[name]

        self.enterContext(patch.object(backends, "version", side_effect=version))
        cuda = "nvidia-cuda-runtime>=13,<14"
        for backend, requirement in (
            ("torchscript", "torch>=2.15.0,<2.16"),
            ("tensorrt", "tensorrt-cu13-libs>=11.5.0.63,<12"),
        ):
            write(
                bundled / f"metadata/{backend}.json",
                json.dumps(
                    {
                        **item,
                        "package": f"leapp-rt-{backend}-cuda13",
                        "requirements": [requirement, cuda],
                    }
                ),
            )
        os.environ.clear()
        backends._discover.cache_clear()
        backends.configure(bundle("onnx"))
        # No extra installed: the core keeps its $CONDA_PREFIX and /opt defaults.
        self.assertNotIn("LEAPP_NATIVE_BACKENDS", os.environ)
        with self.assertRaisesRegex(
            RuntimeError,
            r"torch>=2\.15\.0,<2\.16 \(installed 2\.7\.1\+cu126\), "
            r"nvidia-cuda-runtime>=13,<14 \(not installed\)\. .*"
            r"pip install 'leapp-rt\[torchscript\]'",
        ):
            backends.configure(bundle("jit"))

        installed.update({"torch": "2.15.0+cu130", "nvidia-cuda-runtime": "13.0.96"})
        os.environ.clear()
        backends._discover.cache_clear()
        backends.configure(bundle("jit"))
        self.assertEqual(os.environ["LEAPP_NATIVE_BACKENDS"], str(bundled / "backends"))
        with self.assertRaisesRegex(
            RuntimeError,
            r"tensorrt-cu13-libs>=11\.5\.0\.63,<12 \(not installed\)\. .*"
            r"--extra-index-url https://pypi\.nvidia\.com 'leapp-rt\[tensorrt\]'",
        ):
            backends.configure(bundle("trt"))
        for have, specifier, expected in (
            ("2.15.0+cu130", "==2.15.0", True),
            ("2.16.0", ">=2.15.0,<2.16", False),
            ("11.5.0.7", ">=11.5.0.63,<12", False),
            ("13", ">=13,<14", True),
        ):
            with self.subTest(have=have, specifier=specifier):
                self.assertIs(backends._satisfies(have, specifier), expected)

    def test_managed_onnx_sdk_discovery(self):
        backends = self.isolate_discovery()
        prefix = self.root
        alias = prefix / "linked prefix"
        alias.symlink_to(prefix)
        self.enterContext(patch.object(sys, "prefix", str(alias)))
        plugins = prefix / "lib/leapp/native-backends"
        sdk = prefix / "share/leapp/onnx-tensorrt/current"
        plugins.mkdir(parents=True)
        sdk.mkdir(parents=True)
        ort = str(sdk / "lib/libonnxruntime.so")
        warp = prefix / "warp"
        write(warp / "bin/warp.so")
        write(prefix / "lib/leapp/vendor/warp.so")
        for overrides, expected in (
            (
                {},
                {
                    "LEAPP_NATIVE_BACKENDS": str(plugins),
                    "ORT_DYLIB_PATH": ort,
                    "CUDA_ROOT": str(sdk),
                },
            ),
            (
                {
                    "LEAPP_NATIVE_BACKENDS": str(alias / plugins.relative_to(prefix)),
                    "CUDA_ROOT": "/explicit/cuda",
                },
                {"ORT_DYLIB_PATH": ort},
            ),
            ({"LEAPP_NATIVE_BACKENDS": "/explicit/plugins"}, {}),
            (
                {"CONDA_PREFIX": str(prefix)},
                {
                    "LEAPP_NATIVE_BACKENDS": str(plugins),
                    "ORT_DYLIB_PATH": ort,
                    "CUDA_ROOT": str(sdk),
                },
            ),
            ({"ORT_DYLIB_PATH": "/explicit/ort", "WARP_ROOT": "/explicit/warp"}, {}),
        ):
            with (
                self.subTest(overrides=overrides),
                patch.dict(os.environ, overrides, clear=True),
            ):
                backends._discover.cache_clear()
                backends.configure(bundle("onnx"), cuda=True)
                # The prefix bundles Warp, so the native loader resolves it.
                self.assertEqual(dict(os.environ), {**expected, **overrides})

        # Without a bundled SDK the Warp wheel applies, activated or not, and
        # an empty WARP_ROOT counts as unset.
        (prefix / "lib/leapp/vendor/warp.so").unlink()
        backends._warp_root.cache_clear()
        for overrides in ({}, {"CONDA_PREFIX": str(prefix)}, {"WARP_ROOT": ""}):
            with (
                self.subTest(overrides=overrides),
                patch.dict(os.environ, overrides, clear=True),
            ):
                backends.configure(bundle("onnx"), cuda=True)
                self.assertEqual(os.environ["WARP_ROOT"], str(warp))

        write(plugins / "onnxruntime/manifest.json", "{}")
        for overrides in ({}, {"LEAPP_NATIVE_BACKENDS": str(plugins)}):
            with (
                self.subTest(native_package=overrides),
                patch.dict(os.environ, overrides, clear=True),
            ):
                backends._discover.cache_clear()
                backends.configure(bundle("onnx"), cuda=True)
                self.assertEqual(os.environ["LEAPP_NATIVE_BACKENDS"], str(plugins))
                self.assertNotIn("ORT_DYLIB_PATH", os.environ)
                self.assertNotIn("CUDA_ROOT", os.environ)

    def test_conda_json_notice_comes_from_owning_package(self):
        from payloads import triton_json_notices

        prefix = self.root / "site-packages"
        config = write(prefix / "share/cmake/nlohmann_json/nlohmann_jsonConfig.cmake")
        write(
            prefix / "cmake.dist-info/licenses/LICENSE", "Unrelated CMake tool notice"
        )
        cache = write(
            self.root / "CMakeCache.txt", f"nlohmann_json_DIR:PATH={config.parent}\n"
        )
        extracted = self.root / "extracted"
        write(
            prefix / "conda-meta/nlohmann_json.json",
            json.dumps(
                {
                    "files": [str(config.relative_to(prefix))],
                    "link": {"source": str(extracted)},
                }
            ),
        )
        with patch.dict(os.environ, NLOHMANN_JSON_LICENSE=""):
            with self.assertRaisesRegex(RuntimeError, "NLOHMANN_JSON_LICENSE"):
                triton_json_notices(cache)
            notice = write(
                extracted / "info/licenses/LICENSE.MIT", "Owning package notice"
            )
            self.assertEqual(triton_json_notices(cache), [notice])
        override = write(self.root / "override.LICENSE", "Explicit notice")
        with patch.dict(os.environ, NLOHMANN_JSON_LICENSE=str(override)):
            self.assertEqual(triton_json_notices(cache), [override])

    def test_conda_nativert_packages_the_matching_source_notices(self):
        import channel
        import yaml

        root = self.root
        source = root / "pytorch"
        version = write(source / "version.txt", "2.15.0a0\n")
        notices = [
            write(source / name, name)
            for name in (
                "LICENSE",
                "third_party/llvm-openmp/LICENSE.txt",
                "third_party/nlohmann/LICENSE.MIT",
                "third_party/fmt/LICENSE",
                "third_party/concurrentqueue/moodycamel/LICENSE.md",
            )
        ]
        name = "leapp-libs-nativert"
        (root / "stage" / name).mkdir(parents=True)
        versions = {"torch": "2.15.0"}
        write_build(
            root,
            {"torch": str(root / "libtorch"), "pytorch_source": str(source)},
            versions=versions,
            backends=["nativert"],
            platform="linux-aarch64",
        )
        self.enterContext(patch("payloads.inspect_sdk", return_value=versions))
        self.enterContext(
            patch.object(sys, "argv", ["channel", "--input", str(root), "--stage-only"])
        )
        channel.main()
        recipes = root / "recipes"
        recipe = yaml.safe_load((recipes / f"{name}.yaml").read_text())
        self.assertEqual(recipe["context"]["license"], "Apache-2.0")
        with tarfile.open(recipes / f"{name}.tar") as archive:
            contents = [
                archive.extractfile(entry).read().decode()
                for entry in archive
                if entry.isfile()
                and entry.name.startswith(f"share/licenses/{name}/")
                and not entry.name.endswith("/LEAPP-LICENSE")
            ]
        self.assertCountEqual(contents, [path.read_text() for path in notices])
        notices[-1].unlink()
        with self.assertRaisesRegex(
            RuntimeError, "Missing .*nativert notice .*moodycamel"
        ):
            channel.main()
        version.write_text("2.12.1\n")
        with self.assertRaisesRegex(RuntimeError, "Missing .*nativert notice LICENSE"):
            channel.main()

    def test_release_rejects_version_drift(self):
        version = check_release.check_versions()
        with self.assertRaisesRegex(RuntimeError, "Release tag"):
            check_release.check_versions(tag="runtime-v999.0.0")

        consumers = [
            ("bindings/python/pyproject.toml", "Python project must be"),
            ("bindings/cxx/CMakeLists.txt", "CMake project must be"),
            ("Cargo.lock", "Cargo.lock: leapp-rt must be"),
        ]
        for name in [*check_release.MANIFESTS, *(name for name, _ in consumers)]:
            path = check_release.ROOT / name
            write(self.root / name, path.read_text())
        for name, error in consumers:
            with self.subTest(manifest=name):
                path = self.root / name
                original = path.read_text()
                path.write_text(original.replace(version, "999.0.0"))
                try:
                    with self.assertRaisesRegex(RuntimeError, error):
                        check_release.check_versions(self.root)
                finally:
                    path.write_text(original)

    def test_release_upload_requires_both_architectures_and_all_sources(self):
        version = "0.1.0"
        distributions = self.root / "distributions"
        distributions.mkdir()
        names = [
            "leapp-rt-0.1.0.crate",
            "leapp_rt-0.1.0.tar.gz",
            "leapp_rt-bazel-0.1.0.tar.gz",
            "leapp_rt-0.1.0-cp311-abi3-manylinux_2_39_x86_64.whl",
            "leapp_rt-0.1.0-cp311-abi3-manylinux_2_39_aarch64.whl",
        ]
        for name in names:
            write(distributions / name, name)
        for name in names:
            with self.subTest(missing=name):
                (distributions / name).unlink()
                with self.assertRaisesRegex(RuntimeError, "missing="):
                    check_release.check_distributions(distributions, version)
                write(distributions / name, name)
        extra = write(distributions / "old.whl", "wrong release")
        with self.assertRaisesRegex(RuntimeError, "unexpected=.*old.whl"):
            check_release.check_distributions(distributions, version)
        extra.unlink()
        for _ in range(2):
            check_release.check_distributions(distributions, version)
            sums = (distributions / "SHA256SUMS").read_text().splitlines()
            self.assertEqual(len(sums), len(names))
            for line in sums:
                digest, name = line.split("  ")
                self.assertEqual(
                    digest,
                    hashlib.sha256((distributions / name).read_bytes()).hexdigest(),
                )

        self.check_draft_upload(
            "runtime-v0.1.0", "LEAPP Runtime 0.1.0", [*names, "SHA256SUMS"]
        )
        capture = self.root / "upload.json"

        # Replay the assembly shell with a local Python sink to check which
        # files its real glob forwards to Twine. Bazel tarballs are not sdists.
        command = write(
            self.root / "bin/python",
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "if sys.argv[1:4] == ['-m', 'twine', 'check']:\n"
            "    Path(os.environ['UPLOAD_CAPTURE']).write_text(json.dumps(sys.argv[4:]))\n",
        )
        command.chmod(0o755)
        workflow = yaml.safe_load(
            (
                check_release.ROOT.parents[1] / ".github/workflows/runtime-build.yml"
            ).read_text()
        )
        assembly = next(
            step["run"]
            for step in workflow["jobs"]["assemble"]["steps"]
            if step.get("name") == "Check complete distribution set"
        )
        subprocess.run(
            ["bash", "-e", "-c", assembly],
            cwd=self.root,
            env={
                **os.environ,
                "PATH": str(command.parent) + os.pathsep + os.environ["PATH"],
                "UPLOAD_CAPTURE": str(capture),
            },
            check=True,
        )
        self.assertEqual(
            set(json.loads(capture.read_text())),
            {
                f"distributions/{name}"
                for name in names
                if name.endswith(".whl") or name == "leapp_rt-0.1.0.tar.gz"
            },
        )

    def test_release_workflows_only_draft_after_tag_builds(self):
        workflows = check_release.ROOT.parents[1] / ".github/workflows"
        for wrapper, package, tags in [
            ("publish.yml", "exporter", ["v*", "release-v*"]),
            ("runtime-release.yml", "runtime", ["runtime-v*"]),
        ]:
            with self.subTest(wrapper=wrapper):
                source = yaml.load(
                    (workflows / wrapper).read_text(), Loader=yaml.BaseLoader
                )
                self.assertEqual(source["on"], {"push": {"tags": tags}})
                self.assertEqual(source["permissions"], {"contents": "read"})
                build = source["jobs"]["build"]
                self.assertEqual(
                    build["if"], "github.event.created && !github.event.deleted"
                )
                self.assertEqual(
                    build["uses"], f"./.github/workflows/{package}-build.yml"
                )
                self.assertEqual(
                    build["with"], {"release-tag": "${{ github.ref_name }}"}
                )
                draft = source["jobs"]["draft"]
                self.assertEqual(draft["needs"], "build")
                self.assertEqual(draft["uses"], "./.github/workflows/release-draft.yml")
                self.assertEqual(draft["permissions"], {"contents": "write"})
                self.assertEqual(
                    draft["with"]["artifact"], f"{package}-release-artifacts"
                )

    def check_draft_upload(self, tag, title, payload):
        # Run the actual upload shell with a local gh function. The first upload
        # fails after creating the draft. A retry must leave edited notes alone.
        workflow = check_release.ROOT.parents[1] / ".github/workflows/release-draft.yml"
        steps = yaml.safe_load(workflow.read_text())["jobs"]["draft"]["steps"]
        directory = self.root / tag
        for name in payload:
            write(directory / "distributions" / name, name)
        fake_gh = r"""
gh() {
  case "$1 $2" in
    "api repos/test/repo/commits/refs/tags/$RELEASE_TAG")
      echo "$REVISION" ;;
    "api --paginate")
      [[ "$3" == "repos/test/repo/releases?per_page=100" ]] || return 8
      echo '[{"tag_name":"unrelated","draft":false}]'
      cat releases.json ;;
    "release create")
      printf '%s\n' "$*" >> mutations
      printf '[{"tag_name":"%s","draft":true}]' "$RELEASE_TAG" > releases.json ;;
    "release view") echo "$IS_DRAFT" ;;
    "release upload")
      printf '%s\n' "$*" >> mutations
      return "$UPLOAD_EXIT" ;;
    *) return 9 ;;
  esac
}
"""
        releases = write(directory / "releases.json", "[]")

        def run(*, revision="validated", draft="true", upload_exit=0, expected=0):
            mutations = write(directory / "mutations")
            result = subprocess.run(
                ["bash", "-e", "-c", fake_gh + steps[-1]["run"]],
                cwd=directory,
                env={
                    "PATH": os.environ["PATH"],
                    "GH_REPO": "test/repo",
                    "GITHUB_SHA": "validated",
                    "RELEASE_TAG": tag,
                    "REVISION": revision,
                    "IS_DRAFT": draft,
                    "UPLOAD_EXIT": str(upload_exit),
                },
                capture_output=True,
                text=True,
                check=False,
            )
            if expected is None:
                self.assertNotEqual(result.returncode, 0, result.stderr)
            else:
                self.assertEqual(result.returncode, expected, result.stderr)
            return mutations.read_text().splitlines()

        self.assertEqual(run(revision="moved", expected=1), [])
        releases.unlink()
        self.assertEqual(run(expected=None), [])
        releases.write_text("[]")
        create, upload = run(upload_exit=7, expected=7)
        latest = " --latest=false" if tag.startswith("runtime-v") else ""
        self.assertEqual(
            create.strip(),
            f"release create {tag} --draft --verify-tag --target validated{latest} --title {title} --notes",
        )
        self.assertEqual(
            upload.split(),
            [
                "release",
                "upload",
                tag,
                *sorted(f"distributions/{name}" for name in payload),
                "--clobber",
            ],
        )
        self.assertEqual(run(), [upload])
        self.assertEqual(run(draft="false", expected=1), [])
        releases.write_text(json.dumps([{"tag_name": tag, "draft": False}]))
        self.assertEqual(run(expected=None), [])
        releases.write_text(json.dumps([{"tag_name": tag, "draft": True}] * 2))
        self.assertEqual(run(expected=None), [])

    def test_exporter_draft_upload(self):
        for tag in ("v0.9.0", "release-v0.9.0"):
            with self.subTest(tag=tag):
                self.check_draft_upload(
                    tag,
                    "LEAPP 0.9.0",
                    ["leapp-0.9.0-py3-none-any.whl", "leapp-0.9.0.tar.gz"],
                )

    def test_release_rehearsal_gate_rejects_failed_cancelled_and_skipped_builds(self):
        workflows = check_release.ROOT.parents[1] / ".github/workflows"
        workflow = yaml.safe_load((workflows / "release-rehearsal.yml").read_text())
        # Any source branch, including a fork, can trigger the relevant builders.
        changes = workflow["jobs"]["changes"]
        for builder in ("exporter", "runtime"):
            self.assertEqual(workflow["jobs"][builder]["needs"], "changes")
            self.assertEqual(
                changes["outputs"][builder],
                "${{ steps.changes.outputs." + builder + " }}",
            )
        self.assertEqual(
            workflow["jobs"]["exporter"]["if"],
            "needs.changes.outputs.exporter == 'true' || needs.changes.outputs.runtime == 'true'",
        )
        self.assertEqual(
            workflow["jobs"]["runtime"]["if"], "needs.changes.outputs.runtime == 'true'"
        )
        ci = yaml.safe_load((workflows / "ci.yml").read_text())
        ci_filter = ci["jobs"]["runtime-changes"]["steps"][0]["with"]["filters"]
        filters = yaml.safe_load(changes["steps"][0]["with"]["filters"])

        # Rehearsal omits documentation even inside package directories.
        for path in yaml.safe_load(ci_filter)["runtime"]:
            if path.endswith("/**"):
                path += "/!(*.md|*.rst)"
            self.assertIn(path, filters["runtime"])
        self.assertIn(".github/scripts/runtime-bazel-archive.sh", filters["runtime"])
        self.assertLessEqual(
            {
                "leapp/**/!(*.md|*.rst)",
                "packages/leapp-visualization/**/!(*.md|*.rst)",
                "pyproject.toml",
                "uv.lock",
                "MANIFEST.in",
                ".github/workflows/exporter-build.yml",
                ".github/workflows/publish.yml",
            },
            set(filters["exporter"]),
        )
        gate = workflow["jobs"]["required"]["steps"][0]["run"]
        for exporter, runtime, detection, exporter_result, runtime_result, succeeds in [
            ("false", "true", "success", "success", "success", True),
            ("true", "true", "success", "success", "success", True),
            ("true", "true", "success", "failure", "success", False),
            ("false", "true", "success", "skipped", "success", False),
            ("false", "true", "success", "success", "cancelled", False),
            ("false", "true", "success", "success", "skipped", False),
            ("false", "true", "success", "success", None, False),
            ("true", "false", "success", "success", "skipped", True),
            ("true", "false", "success", "failure", "skipped", False),
            ("true", "false", "success", "skipped", "skipped", False),
            ("true", "false", "success", None, "skipped", False),
            ("false", "false", "success", "skipped", "skipped", True),
            ("false", "false", "failure", None, None, False),
            ("false", "false", "cancelled", None, None, False),
            ("false", "false", "skipped", None, None, False),
            (None, "false", "success", None, None, False),
            ("false", None, "success", None, None, False),
            ("", "false", "success", None, None, False),
            ("false", "unexpected", "success", None, None, False),
        ]:
            outputs = {"exporter": exporter, "runtime": runtime}
            results = {"exporter": exporter_result, "runtime": runtime_result}
            with self.subTest(outputs=outputs, detection=detection, results=results):
                needs = {
                    name: {"result": value}
                    for name, value in results.items()
                    if value is not None
                }
                needs["changes"] = {"result": detection, "outputs": outputs}
                result = subprocess.run(
                    ["bash", "-e", "-c", gate],
                    check=False,
                    env={**os.environ, "BUILD_RESULTS": json.dumps(needs)},
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode == 0, succeeds, result.stderr)

    def test_release_tag_preparation_keeps_production_strict(self):
        runtime = self.root / "packages/leapp-rt"
        for name in [
            *check_release.MANIFESTS,
            "bindings/python/pyproject.toml",
            "bindings/cxx/CMakeLists.txt",
            "Cargo.lock",
            "packaging/check_release.py",
        ]:
            write(runtime / name, (check_release.ROOT / name).read_text())
        script = (
            check_release.ROOT.parents[1] / ".github/scripts/runtime-release-tag.sh"
        )

        def git(*args):
            return subprocess.check_output(
                [
                    "git",
                    "-c",
                    "commit.gpgsign=false",
                    "-c",
                    "user.name=Release test",
                    "-c",
                    "user.email=release-test@example.invalid",
                    *args,
                ],
                cwd=self.root,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()

        def prepare(rehearsal, tag=""):
            return subprocess.run(
                ["bash", str(script)],
                cwd=self.root,
                env={**os.environ, "REHEARSAL": rehearsal, "RELEASE_TAG": tag},
                capture_output=True,
                text=True,
            )

        git("init", "--quiet")
        git("add", ".")
        git("commit", "--quiet", "-s", "-m", "Release fixture")
        tag = f"runtime-v{check_release.check_versions()}"
        git("tag", tag)
        git("commit", "--quiet", "--allow-empty", "-s", "-m", "Candidate")
        self.assertNotEqual(prepare("false", tag).returncode, 0)
        self.assertNotEqual(prepare("false").returncode, 0)
        self.assertNotEqual(prepare("invalid").returncode, 0)
        result = prepare("true")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(git("rev-parse", tag), git("rev-parse", "HEAD"))
        self.assertEqual(git("status", "--porcelain"), "")
        self.assertEqual(git("remote"), "")
        result = prepare("false", tag)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_loaded_libraries_in_prefix_with_spaces(self):
        from check_packages import loaded_libraries

        prefix = Path("/opt/LEAPP application")
        paths = [str(prefix / "lib/libtorch.so"), "/usr/lib/libm.so.6"]
        header = "00001000-00002000 r-xp 00000000 08:01 123"
        maps = "\n".join(
            f"{header}   {path}" for path in [*paths, paths[0], "[heap]", ""]
        )
        with patch.object(Path, "read_text", return_value=maps):
            self.assertEqual(loaded_libraries(prefix), sorted(paths))
        with (
            patch.object(
                Path,
                "read_text",
                return_value=maps + f"\n{header}   /host SDK/libtorch.so",
            ),
            self.assertRaisesRegex(AssertionError, "/host SDK/libtorch.so"),
        ):
            loaded_libraries(prefix)

    def test_crate_payload_limits(self):
        for name, size, valid in (
            ("src/lib.rs", 1, True),
            ("tests/fixtures/pipeline.yaml", 1, True),
            ("src/model.onnx", 1, False),
            ("tests/fixtures/export.yaml", 1, False),
            ("tests/fixtures/pipeline.yaml", 65537, False),
        ):
            with (
                self.subTest(name=name, size=size),
                tempfile.TemporaryDirectory() as directory,
            ):
                path = Path(directory) / "core.crate"
                with tarfile.open(path, "w:gz") as archive:
                    member = tarfile.TarInfo(f"leapp-rt-0.1.0/{name}")
                    member.size = size
                    archive.addfile(member, io.BytesIO(b"x" * size))
                if valid:
                    with contextlib.redirect_stdout(io.StringIO()):
                        check_release.check_crate(path, "0.1.0")
                    with patch.object(check_release, "MAX_CRATE_BYTES", 1):
                        with self.assertRaisesRegex(RuntimeError, "limit"):
                            check_release.check_crate(path, "0.1.0")
                else:
                    with self.assertRaises(RuntimeError):
                        check_release.check_crate(path, "0.1.0")

    def test_wheel_rejects_missing_notices_and_sdk_binaries(self):
        for problem, message in (
            ("notices", "Missing or stale wheel license"),
            ("bundled", "Unexpected wheel binaries"),
            ("helper", "non-executable ORT TensorRT helper"),
            ("linked", "Unexpected wheel shared-library dependencies"),
        ):
            with (
                self.subTest(problem=problem),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                wheel = root / "core.whl"
                with ZipFile(wheel, "w") as archive:
                    archive.writestr(
                        "lrt/_native.cpython-312-x86_64-linux-gnu.so", b"\x7fELF"
                    )
                    for name in ("LICENSE-LEAPP", "THIRD-PARTY-NOTICES.txt"):
                        if problem == "notices" and name == "THIRD-PARTY-NOTICES.txt":
                            continue
                        archive.writestr(
                            f"leapp_rt-0.1.0.dist-info/licenses/{name}",
                            (
                                check_release.ROOT / "bindings/python" / name
                            ).read_bytes(),
                        )
                    if problem != "helper":
                        helper = (
                            check_release.ROOT / "scripts/leapp-install-onnx-tensorrt"
                        )
                        archive.write(
                            helper, f"leapp_rt-0.1.0.data/scripts/{helper.name}"
                        )
                    if problem == "bundled":
                        archive.writestr("leapp_rt.libs/backend.bin", b"\x7fELF")
                with (
                    patch.object(
                        check_release.subprocess,
                        "check_output",
                        return_value="(NEEDED) Shared library: [libonnxruntime.so.1]",
                    ),
                    self.assertRaisesRegex(RuntimeError, message),
                ):
                    check_release.check_wheel(wheel, root / "reports")

    @unittest.skipUnless(LINUX_CC, "Linux cc")
    def test_relocation_removes_legacy_and_modern_search_paths(self):
        from payloads import relocate

        root = self.root
        library = root / "libanswer.so"
        compile_shared(library, "int answer(void) { return 42; }")
        for new_dtags in ("--disable-new-dtags", "--enable-new-dtags"):
            with self.subTest(linker_flag=new_dtags):
                program = root / new_dtags / "program"
                program.parent.mkdir()
                subprocess.run(
                    [
                        "cc",
                        "-x",
                        "c",
                        "-",
                        f"-L{root}",
                        "-lanswer",
                        f"-Wl,-rpath,{root},{new_dtags}",
                        "-o",
                        program,
                    ],
                    input="int answer(void); int main(void) { return answer() != 42; }",
                    text=True,
                    check=True,
                )
                mode = program.stat().st_mode
                relocate(program, "$ORIGIN/vendor")
                self.assertEqual(program.stat().st_mode, mode)
                dynamic = subprocess.check_output(["readelf", "-d", program], text=True)
                self.assertIn("(RUNPATH)", dynamic)
                self.assertNotIn("(RPATH)", dynamic)
                self.assertNotIn(str(root), dynamic)
                vendor = program.parent / "vendor"
                vendor.mkdir()
                shutil.copy2(library, vendor)
                subprocess.run([program], env={}, check=True)

    def test_native_target_and_binary_baseline(self):
        with patch.object(sys, "platform", "linux"):
            for machine, target in (
                ("x86_64", "linux-64"),
                ("aarch64", "linux-aarch64"),
            ):
                with patch.object(sdk.platform, "machine", return_value=machine):
                    self.assertEqual(sdk.native_platform(), target)
        with patch.object(sys, "platform", "darwin"):
            with self.assertRaisesRegex(RuntimeError, "Build natively"):
                sdk.native_platform()

        library = self.root / "test.so"
        header = bytearray(20)
        header[:6] = b"\x7fELF\x02\x01"
        header[18:20] = (183).to_bytes(2, "little")
        library.write_bytes(header)
        with patch.object(
            sdk.subprocess, "check_output", return_value="Name: GLIBC_2.38"
        ):
            sdk.verify_binary(library, "linux-aarch64", "2.39")
            with self.assertRaisesRegex(RuntimeError, "above declared baseline"):
                sdk.verify_binary(library, "linux-aarch64", "2.37")
            with self.assertRaisesRegex(RuntimeError, "not a 64-bit linux-64"):
                sdk.verify_binary(library, "linux-64", "2.39")

    def test_jetson_release_and_consumer_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            release = root / "nv_tegra_release"
            self.assertIsNone(sdk.jetson_release(release))
            release.write_text("# R39 (release), REVISION: 2.1, GCID: 123\n")
            self.assertEqual(sdk.jetson_release(release), "39.2.1")
            report = {
                "l4t": "39.2.1",
                "platform": "linux-aarch64",
                "glibc": "2.39",
                "version": "0.1.0",
                "build": "habc_0",
                "versions": {"cuda": "13.2"},
                "engines": ["native"],
                "packages": {"leapp-rt-cxx": {}, "leapp-rt-environment": {}},
            }
            (root / "packages.json").write_text(json.dumps(report))
            output = root / "consumer"
            args = [
                "consumer.py",
                "--channel",
                str(root),
                "--output",
                str(output),
                "--binding",
                "cxx",
                "--core-source",
                "channel",
            ]
            with patch.object(sys, "argv", args):
                for actual in (None, "39.1.0"):
                    with patch.object(consumer, "jetson_release", return_value=actual):
                        with (
                            contextlib.redirect_stderr(io.StringIO()),
                            self.assertRaises(SystemExit),
                        ):
                            consumer.main()
                        self.assertFalse(output.exists())
                with patch.object(consumer, "jetson_release", return_value="39.2.1"):
                    with contextlib.redirect_stdout(io.StringIO()):
                        consumer.main()
                manifest = (output / "pixi.toml").read_text()
                self.assertIn('platform = "linux-aarch64", glibc = "2.39"', manifest)
                self.assertIn('build = "habc_0"', manifest)

    @unittest.skipUnless(LINUX_CC, "Linux cc")
    def test_sdk_versions_with_unselected_backends(self):
        root = self.root
        compile_shared(
            root / "lib/libcudart.so",
            "int cudaRuntimeGetVersion(int *version) { *version = 13020; return 0; }",
        )
        supported = write(root / "TRITON_VERSION", "2.69.0\n")
        paths = {
            "triton": str(root),
            "cuda": str(root),
            "torch": None,
            "tensorrt": None,
        }
        self.assertEqual(
            sdk.inspect_sdk(paths, []), {"triton": "2.69.0", "cuda": "13.2"}
        )
        supported.write_text("0.0.0\n")
        with self.assertRaisesRegex(RuntimeError, "requires Triton"):
            sdk.inspect_sdk(paths, [])

    @unittest.skipUnless(LINUX_CC, "Linux cc")
    def test_installer_startup_and_deactivation(self):
        prefix = self.root / "app with spaces"
        subprocess.run(
            [sys.executable, "-m", "venv", "--without-pip", prefix], check=True
        )
        (site,) = prefix.glob("lib/python*/site-packages")
        project = prefix / "share/leapp/onnx-tensorrt/ort-1.32.0-200-cuda134-v2"
        sdk = project / ".pixi/envs/default"
        lib = sdk / "lib"
        provider = "libonnxruntime_providers_tensorrt.so"
        for library in (
            "libonnxruntime.so.1.32.0",
            "libonnxruntime.so",
            "libcudart.so.13",
            "libnvinfer_plugin.so.11",
            provider,
        ):
            write(lib / library)
        (project.parent / "current").symlink_to(sdk.relative_to(project.parent))
        write(
            project / "provider.sha256",
            f"{hashlib.sha256(b'').hexdigest()}  {provider}\n",
        )
        cxx = sdk / "leapp-cxx-runtime"
        cxx.mkdir()
        for name in ("libgcc_s.so.1", "libstdc++.so.6"):
            compile_shared(lib / name)
            (cxx / name).symlink_to("../lib/" + name)
        write(
            self.root / "ldd",
            """#!/bin/sh
for name in libnvinfer.so.11 libnvonnxparser.so.11; do
    echo "$name => $FIXTURE_LIB/$name"
done
""",
        ).chmod(0o755)
        env = {"PATH": f"{self.root}:{os.environ['PATH']}", "FIXTURE_LIB": str(lib)}
        command = [INSTALLER, "--prefix", prefix]

        def reject(message):
            result = subprocess.run(command, env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(message, result.stderr)

        plugin = lib / "libnvinfer_plugin.so.11"
        plugin.unlink()
        reject("Missing TensorRT standard plugins")
        plugin.touch()

        pth = write(site / "00_leapp_ort_cxx.pth", "# caller-owned\n")
        reject("different contents")
        self.assertEqual(pth.read_text(), "# caller-owned\n")
        for name in ("_leapp_ort_cxx.py", "00_leapp_ort_cxx.start"):
            self.assertFalse((site / name).exists())
        pth.unlink()
        subprocess.run(command, env=env, check=True)
        stamp = pth.stat().st_mtime_ns
        subprocess.run(command, env=env, check=True)
        self.assertEqual(pth.stat().st_mtime_ns, stamp)
        maps = subprocess.check_output(
            [prefix / "bin/python", "-IBc", "print(open('/proc/self/maps').read())"],
            env=env,
            text=True,
        )
        for name in ("libgcc_s.so.1", "libstdc++.so.6"):
            self.assertIn(str(lib / name), maps)

        # Reuse the checked SDK to exercise the Pixi path without a download.
        (prefix / "pyvenv.cfg").unlink()
        (prefix / "conda-meta").mkdir()
        cache = write(self.root / ".pixi/activation-env-v0/activation_default.json")
        env.update(
            CONDA_PREFIX=str(prefix),
            PIXI_PROJECT_ROOT=str(self.root),
            PIXI_ENVIRONMENT_NAME="default",
        )
        activation = write(
            prefix / "etc/conda/activate.d/leapp-ort-cxx.sh", "# caller-owned\n"
        )
        reject("different contents")
        self.assertEqual(activation.read_text(), "# caller-owned\n")
        self.assertFalse(list(cxx.glob("leapp-ort-*")))
        self.assertTrue(cache.exists())
        activation.unlink()
        subprocess.run(command, env=env, check=True)
        self.assertFalse(cache.exists())
        deactivation = prefix / "etc/conda/deactivate.d/leapp-ort-cxx-deactivate.sh"
        for shell in ("bash", "zsh", "dash"):
            with self.subTest(shell=shell):
                executable = shutil.which(shell)
                if not executable:
                    self.skipTest(f"{shell} unavailable")
                subprocess.run(
                    [
                        executable,
                        "-euc",
                        """
                    LD_LIBRARY_PATH='/two dirs;/original::/last;'
                    LD_PRELOAD=leapp-ort-libstdc++.so.6:libm.so.6
                    . "$1"
                    first=$LD_PRELOAD
                    . "$1"
                    test "$LD_PRELOAD" = "$first"
                    case "$first" in leapp-ort-libgcc_s.so.1:*) ;; *) exit 1 ;; esac
                    LD_LIBRARY_PATH="/later;$LD_LIBRARY_PATH"
                    LD_PRELOAD="libdl.so.2 $LD_PRELOAD::libm.so.6"
                    . "$2"
                    test "$LD_LIBRARY_PATH" = '/later;/two dirs;/original::/last;'
                    test "$LD_PRELOAD" = libdl.so.2:leapp-ort-libstdc++.so.6:libm.so.6:libm.so.6
                    test -z "${_LEAPP_ORT_CXX_ADDED+x}"

                    . "$1"
                    managed=${LD_LIBRARY_PATH%%:*}
                    LD_LIBRARY_PATH=":;$managed;/other:$managed"
                    . "$2"
                    test "$LD_LIBRARY_PATH" = ":;/other:$managed"

                    unset LD_PRELOAD LD_LIBRARY_PATH
                    . "$1"
                    . "$2"
                    test -z "${LD_PRELOAD+x}${LD_LIBRARY_PATH+x}"
                    """,
                        "test",
                        activation,
                        deactivation,
                    ],
                    env=env,
                    check=True,
                )

    @unittest.skipUnless(sys.platform == "linux" and shutil.which("bash"), "Linux bash")
    def test_installer_rolls_back_failed_setup(self):
        prefix = self.root / "app"
        sdk = prefix / "share/leapp/onnx-tensorrt"
        old = sdk / "old-sdk"
        old.mkdir(parents=True)
        (sdk / "current").symlink_to(old.name)
        existing = write(prefix / "lib/libonnxruntime.so", "existing ORT")
        pixi = write(self.root / "pixi", '#!/bin/bash\nexit "$SOLVER_STATUS"\n')
        curl = write(self.root / "curl", '#!/bin/bash\necho invalid > "${!#}"\n')
        for command in (pixi, curl):
            command.chmod(0o755)
        env = {"PATH": f"{self.root}:{os.environ['PATH']}"}
        venv = write(prefix / "pyvenv.cfg")
        installed = prefix / "bin" / INSTALLER.name
        installed.parent.mkdir()
        shutil.copy2(INSTALLER, installed)
        for command, outer, status in (
            (INSTALLER, prefix, "1"),
            (installed, self.root, "0"),
        ):
            with self.subTest(command=command):
                if command == installed:
                    venv.unlink()
                    (prefix / "conda-meta").mkdir()
                result = subprocess.run(
                    [command],
                    env={**env, "VIRTUAL_ENV": str(outer), "SOLVER_STATUS": status},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(result.returncode, 0)
                if status == "0":
                    self.assertIn("Checksum mismatch", result.stderr)
                self.assertEqual(existing.read_text(), "existing ORT")
                self.assertEqual((sdk / "current").resolve(), old)
                self.assertCountEqual(sdk.iterdir(), [old, sdk / "current"])

    @unittest.skipUnless(LINUX_CC, "Linux cc")
    def test_conda_onnx_packages_require_tensorrt_builder_libraries(self):
        from payloads import prepare_payloads

        root = self.root
        lib = root / "sdk"
        ort = lib / "libonnxruntime.so"
        provider = lib / "libonnxruntime_providers_tensorrt.so"
        adapter = lib / "libtriton_onnxruntime.so"
        write(lib / "LICENSE", "SDK notice\n")
        for library in (
            ort,
            adapter,
            lib / "libonnxruntime_providers_shared.so",
            lib / "libonnxruntime_providers_cuda.so",
            lib / "libnvinfer.so.10",
            lib / "libnvonnxparser.so.10",
        ):
            compile_shared(library)
        compile_shared(
            provider,
            "int value(void); int load(void) { return value(); }",
            f"-L{lib}",
            "-Wl,--no-as-needed",
            "-l:libnvinfer.so.10",
            "-l:libnvonnxparser.so.10",
        )

        stage = root / "stage"
        cpu, gpu = "leapp-triton-onnx", "leapp-triton-onnx-cuda"
        dest = stage / cpu / "lib/leapp/triton-backends/onnxruntime"
        dest.mkdir(parents=True)
        shutil.copy2(adapter, dest)
        helper = stage / "leapp-backend-onnx/bin/leapp-install-onnx-tensorrt-native"
        helper.parents[1].mkdir()
        versions = {"cuda": "13.2"}
        write_build(
            root,
            {"onnx": str(ort), "tensorrt": str(lib)},
            platform=sdk.native_platform(),
            versions=versions,
            backends=["onnx"],
            onnx_cuda=True,
        )
        with (
            patch("payloads.inspect_sdk", return_value=versions),
            patch.dict(os.environ, LD_LIBRARY_PATH=str(lib)),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "Missing TensorRT plugin library"
            ):
                prepare_payloads(root)
            compile_shared(lib / "libplugin_support.so")
            compile_shared(
                lib / "libnvinfer_plugin.so.10",
                "int value(void); int load(void) { return value(); }",
                f"-L{lib}",
                "-l:libplugin_support.so",
            )
            with self.assertRaisesRegex(
                RuntimeError, "Missing TensorRT builder resources"
            ):
                prepare_payloads(root)
            kernel = lib / "libnvinfer_builder_resource_test.so.10.1"
            compile_shared(kernel)
            soname = lib / "libnvinfer_builder_resource_test.so.10"
            soname.symlink_to(kernel.name)
            info, staged, dependencies, _ = prepare_payloads(root)
            packaged_helper = staged / helper.relative_to(stage)
            self.assertEqual(packaged_helper.read_bytes(), INSTALLER.read_bytes())
            write(helper, "# updated installer\n")
            updated, *_ = prepare_payloads(root)
            self.assertNotEqual(info["build"], updated["build"])
            self.assertEqual(packaged_helper.read_bytes(), helper.read_bytes())

        builder = "leapp-libs-tensorrt-builder"
        location = Path("lib/leapp/vendor")
        self.assertTrue(
            {builder, "leapp-libs-tensorrt", "leapp-libs-tensorrt-parser"}
            <= dependencies[gpu]
        )
        self.assertIn("leapp-libs-system", dependencies["leapp-libs-tensorrt"])
        self.assertNotIn(builder, dependencies[cpu])
        self.assertTrue((staged / gpu / location / provider.name).is_file())
        self.assertFalse((staged / cpu / location / provider.name).exists())
        kernels = staged / builder / location
        self.assertTrue((kernels / soname.name).samefile(kernels / kernel.name))


if __name__ == "__main__":
    unittest.main()
