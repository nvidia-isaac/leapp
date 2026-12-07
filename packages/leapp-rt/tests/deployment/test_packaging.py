# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Packaging checks without model SDKs or a GPU; ELF tests need Linux and cc."""

import base64
import contextlib
import email
import hashlib
import io
import importlib.metadata
import importlib.util
import os
from types import SimpleNamespace
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import tarfile
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packaging"))
import check_release
import consumer
import sdk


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


def write_torch_notices(root):
    names = [
        "LICENSE",
        "third_party/llvm-openmp/LICENSE.txt",
        "third_party/nlohmann/LICENSE.MIT",
        "third_party/fmt/LICENSE",
        "third_party/concurrentqueue/moodycamel/LICENSE.md",
    ]
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    return names


def write_build(work, paths, **settings):
    info = {
        "version": "0.1.0",
        "source_sha256": "test",
        "tools": {},
        "glibc": "2.39",
        "l4t": None,
        **settings,
    }
    (work / "build.json").write_text(json.dumps(info))
    (work / "sdk.json").write_text(json.dumps(paths))


def stage_channel(work):
    import channel

    with patch.object(sys, "argv", ["channel", "--input", str(work), "--stage-only"]):
        channel.main()
    return json.loads((work / "channel/packages.json").read_text())


class PackagingTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux" and shutil.which("cc"), "Linux cc")
    def test_backend_wheels_require_a_package_for_every_linked_library(self):
        """Wheels hold only LEAPP's plugins. Every library a plugin needs maps to
        a required PyPI package, found through a RUNPATH into its site-packages
        directory; packaging stops on a library no required package provides."""
        from payloads import torch_notices
        from wheels import build_wheels, payload

        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory).resolve()
            sdk_root = work / "sdk"
            (sdk_root / "lib").mkdir(parents=True)
            source = work / "pytorch"
            notices = write_torch_notices(source)
            (source / "version.txt").write_text("2.15.0a0\n")
            with patch.dict(os.environ, PYTORCH_SOURCE=str(source)):
                # Standalone LibTorch SDKs may omit the third-party notices.
                self.assertEqual(
                    torch_notices(
                        {"torch": str(sdk_root)}, "2.15.0", "leapp-backend-torchscript"
                    ),
                    [source / name for name in notices[:2]],
                )
                with self.assertRaisesRegex(RuntimeError, "PyTorch 2.12.1"):
                    torch_notices(
                        {"torch": str(sdk_root)}, "2.12.1", "leapp-backend-torchscript"
                    )

            link = [f"-L{sdk_root / 'lib'}", f"-Wl,-rpath,{sdk_root / 'lib'}"]

            def shared(output, code, *libraries, ldflags=()):
                compile_shared(
                    output, code, *link, *(f"-l:{name}" for name in libraries), *ldflags
                )

            for name in ("libcudart.so.13", "libnvinfer.so.11", "libtorch.so"):
                symbol = re.sub(r"\W", "_", name)
                shared(sdk_root / "lib" / name, f"int {symbol}(void) {{ return 1; }}")
            shared(
                sdk_root / "lib/libnvinfer_plugin.so.11",
                "int libnvinfer_so_11(void); int plugin(void) { return libnvinfer_so_11(); }",
                "libnvinfer.so.11",
            )
            uses = "int libcudart_so_13(void); int libtorch_so(void);\n"

            def plugin(name, filename):
                return (
                    work
                    / f"stage/leapp-backend-{name}/lib/leapp/native-backends/{name}/{filename}"
                )

            adapter = plugin("tensorrt", "libleapp_tensorrt_backend.so")
            shared(
                adapter,
                "int plugin(void); int libnvinfer_so_11(void); int libcudart_so_13(void);\n"
                "int load(void) { return plugin() + libnvinfer_so_11() + libcudart_so_13(); }",
                "libnvinfer.so.11",
                "libnvinfer_plugin.so.11",
                "libcudart.so.13",
            )
            shared(
                plugin("torchscript", "libleapp_torchscript.so"),
                uses + "int load(void) { return libtorch_so() + libcudart_so_13(); }",
                "libtorch.so",
                "libcudart.so.13",
            )
            nativert = work / "stage/leapp-libs-nativert/lib/libleapp_nativert.so"
            shared(
                nativert,
                uses + "int run(void) { return libtorch_so(); }",
                "libtorch.so",
            )
            shutil.copy2(nativert, sdk_root / "lib")
            shared(
                plugin("nativert", "libleapp_nativert_backend.so"),
                uses + "int run(void);\n"
                "int load(void) { return run() + libtorch_so() + libcudart_so_13(); }",
                "libleapp_nativert.so",
                "libtorch.so",
                "libcudart.so.13",
            )
            (work / "stage/leapp-backend-onnx").mkdir(parents=True)
            versions = {"cuda": "13.0", "tensorrt": "11.5.0.63", "torch": "2.15.0"}
            paths = {name: str(sdk_root) for name in ("cuda", "torch", "tensorrt")}
            write_build(
                work,
                {**paths, "pytorch_source": str(source)},
                versions=versions,
                platform=sdk.native_platform(),
                runtime_release=True,
                glibc="2.28",
                l4t="38.4",
                engines=["native"],
                onnx_cuda=True,
                onnx_tensorrt=False,
                backends=["onnx", "torchscript", "nativert", "tensorrt"],
            )
            with patch("wheels.inspect_sdk", return_value=versions):
                report = build_wheels(work, work / "wheels")
            packages = report["packages"]
            cuda = "nvidia-cuda-runtime>=13,<14"
            # The same ranges as the conda-forge feedstock.
            torch = "torch>=2.15.0,<2.16"
            self.assertEqual(
                {name: package["dependencies"] for name, package in packages.items()},
                {
                    "leapp-rt-tensorrt-cuda13": [
                        "leapp-rt==0.1.0",
                        cuda,
                        "tensorrt-cu13-libs>=11.5.0.63,<12",
                    ],
                    "leapp-rt-torchscript-cuda13": ["leapp-rt==0.1.0", cuda, torch],
                    "leapp-rt-nativert-cuda13": [
                        "leapp-rt==0.1.0",
                        cuda,
                        "torch==2.15.0",
                    ],
                },
            )
            sibling = "$ORIGIN/../../.."
            runpaths = {
                "backends/tensorrt/libleapp_tensorrt_backend.so": f"$ORIGIN:{sibling}/tensorrt_libs:{sibling}/nvidia/cu13/lib",
                "backends/torchscript/libleapp_torchscript.so": f"$ORIGIN:{sibling}/torch/lib:{sibling}/nvidia/cu13/lib",
                "backends/nativert/libleapp_nativert_backend.so": f"$ORIGIN:$ORIGIN/../../lib:{sibling}/torch/lib:{sibling}/nvidia/cu13/lib",
                "lib/libleapp_nativert.so": "$ORIGIN:$ORIGIN/../../torch/lib",
            }
            found = {}
            for package in packages.values():
                self.assertIn(
                    f"-py3-none-manylinux_2_28_{platform.machine()}.whl",
                    package["archive"],
                )
                with ZipFile(work / "wheels" / package["archive"]) as archive:
                    names = archive.namelist()
                    # License-File is relative to dist-info/licenses (PEP 639).
                    metadata = next(
                        n for n in names if n.endswith(".dist-info/METADATA")
                    )
                    files = email.message_from_bytes(archive.read(metadata)).get_all(
                        "License-File"
                    )
                    self.assertIn("LEAPP-LICENSE", files)
                    if "nativert" in metadata:
                        self.assertEqual(
                            {
                                archive.read(
                                    metadata.replace("METADATA", f"licenses/{value}")
                                ).decode()
                                for value in files
                                if value != "LEAPP-LICENSE"
                            },
                            set(notices),
                        )
                    for value in files:
                        self.assertIn(
                            metadata.replace("METADATA", f"licenses/{value}"), names
                        )
                    manifest = next(
                        n for n in names if n.startswith("_leapp_rt_backends/metadata/")
                    )
                    self.assertIsNone(json.loads(archive.read(manifest))["l4t"])
                    for name in names:
                        if re.search(r"\.so(\.\d+)*$", name):
                            elf_path = work / "check.so"
                            elf_path.write_bytes(archive.read(name))
                            dynamic = subprocess.check_output(
                                ["readelf", "-d", elf_path], text=True
                            )
                            self.assertNotIn(str(sdk_root), dynamic)
                            found[name.removeprefix("_leapp_rt_backends/")] = re.search(
                                r"runpath: \[(.*)\]", dynamic
                            )[1]
            # Only LEAPP's own binaries, each finding its libraries in PyPI packages.
            self.assertEqual(found, runpaths)

            # Exercise the runtime linker in a fresh process with the LEAPP
            # wheel in one prefix and the vendor wheels in another.
            plugin_site, vendor_site = work / "venv", work / "system"
            with ZipFile(
                work / "wheels" / packages["leapp-rt-tensorrt-cuda13"]["archive"]
            ) as archive:
                archive.extractall(plugin_site)
            self.install(plugin_site, "leapp-rt", {}, version="0.1.0")
            for name, directory, libraries in (
                ("nvidia-cuda-runtime", "nvidia/cu13/lib", ["libcudart.so.13"]),
                (
                    "tensorrt-cu13-libs",
                    "tensorrt_libs",
                    ["libnvinfer.so.11", "libnvinfer_plugin.so.11"],
                ),
            ):
                target = vendor_site / directory
                target.mkdir(parents=True)
                self.install(
                    vendor_site,
                    name,
                    {
                        target / lib: (sdk_root / "lib" / lib).read_bytes()
                        for lib in libraries
                    },
                )
            (sdk_root / "lib").rename(sdk_root / "hidden")
            script = """
import ctypes, os, sys
from pathlib import Path
from types import SimpleNamespace

sys.path[:0] = sys.argv[1:]
import _backends
bundle = SimpleNamespace(model_names=lambda: ["node"], model_parameters=lambda node: {"backend": "trt"})
_backends.configure(bundle, True)
plugin = Path(os.environ["LEAPP_NATIVE_BACKENDS"]) / "tensorrt/libleapp_tensorrt_backend.so"
assert ctypes.CDLL(str(plugin)).load() == 3
maps = Path("/proc/self/maps").read_text()
for lib in Path(sys.argv[2]).rglob("*.so.*"):
    assert str(lib) in maps, lib
"""
            env = {
                key: value
                for key, value in os.environ.items()
                if key
                not in {
                    "LD_LIBRARY_PATH",
                    "LD_PRELOAD",
                    "LEAPP_NATIVE_BACKENDS",
                    "ORT_DYLIB_PATH",
                }
            }
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    script,
                    str(plugin_site),
                    str(vendor_site),
                    str(check_release.ROOT / "bindings/python/python/lrt"),
                ],
                env=env,
                check=True,
            )
            (sdk_root / "hidden").rename(sdk_root / "lib")

            # A previous build can stop after compiling the support library.
            for library, _ in payload(work / "stage", "nativert"):
                library.rename(library.with_suffix(".hidden"))
                with self.assertRaisesRegex(RuntimeError, library.name):
                    payload(work / "stage", "nativert")
                library.with_suffix(".hidden").rename(library)

            for relative in notices:
                notice = source / relative
                notice.unlink()
                with (
                    patch("wheels.inspect_sdk", return_value=versions),
                    self.assertRaisesRegex(RuntimeError, relative),
                ):
                    build_wheels(work, work / "missing-notice")
                notice.write_text(relative)

            # The host C++ runtime may have a sufficient SONAME and still
            # lack a symbol required by a plugin built with a newer compiler.
            version_script = work / "symbols.ver"
            version_script.write_text("GLIBCXX_3.4.29 { global: cpp_symbol; };")
            shared(
                sdk_root / "lib/libstdc++.so.6",
                "int cpp_symbol(void) { return 1; }",
                ldflags=[f"-Wl,--version-script={version_script}"],
            )
            shared(
                adapter,
                "int cpp_symbol(void); int load(void) { return cpp_symbol(); }",
                "libstdc++.so.6",
            )
            with (
                patch("wheels.inspect_sdk", return_value=versions),
                self.assertRaisesRegex(RuntimeError, "GLIBCXX_3.4.29"),
            ):
                build_wheels(work, work / "abi")
            self.assertEqual(list((work / "abi").iterdir()), [])

            vendor = sdk_root / "lib/libvendor.so.1"
            shared(vendor, "int vendor(void) { return 1; }")
            shared(
                adapter,
                "int vendor(void); int load(void) { return vendor(); }",
                "libvendor.so.1",
            )
            with (
                patch("wheels.inspect_sdk", return_value=versions),
                self.assertRaisesRegex(
                    RuntimeError,
                    "needs libvendor.so.1, which none of its required PyPI packages provide",
                ),
            ):
                build_wheels(work, work / "rejected")
            # TensorRT is packaged last; the wheels written before it are discarded.
            self.assertEqual(list((work / "rejected").iterdir()), [])

    def test_pip_discovery_preserves_overrides_and_scopes_problems(self):
        """Plugin wheels must come from one build. A CPU-only torch is reported
        only for bundles using Torch, even after an earlier session set the
        defaults; settings present at the first session skip discovery."""
        backends = self.load_discovery()
        with tempfile.TemporaryDirectory() as directory:
            site = Path(directory)
            root = site / "_leapp_rt_backends"
            (root / "backends/torchscript").mkdir(parents=True)
            (root / "metadata").mkdir()
            (site / "torch/lib").mkdir(parents=True)
            (site / "torch/lib/libtorch_cuda.so").touch()
            (site / "nvidia/cu13/lib").mkdir(parents=True)
            (site / "nvidia/cu13/lib/libcudart.so.13").touch()
            item = {
                "package": "leapp-rt-torchscript-cuda13",
                "version": "0.1.0",
                "build": "one",
                "glibc": "2.28",
                "l4t": None,
                "platform": "linux-64",
            }
            (root / "metadata/torchscript.json").write_text(json.dumps(item))
            with self.discovery(backends, site, {}):
                backends.configure(self.bundle("jit-script"))
                self.assertEqual(
                    dict(os.environ),
                    {
                        "LEAPP_NATIVE_BACKENDS": str(root / "backends"),
                        "CUDA_ROOT": str(site / "nvidia/cu13"),
                    },
                )
            with self.discovery(
                backends, site, {}, {"LEAPP_NATIVE_BACKENDS": "/explicit"}
            ):
                backends.configure(self.bundle("jit"))
                self.assertEqual(
                    dict(os.environ), {"LEAPP_NATIVE_BACKENDS": "/explicit"}
                )
            other = site / "other-prefix"
            (other / "nvidia").mkdir(parents=True)
            with (
                self.discovery(backends, site, {}),
                patch.object(sys, "path", [str(site), str(other)]),
                patch.object(backends, "import_module") as imported,
            ):
                backends.configure(self.bundle("onnx"))
                imported.assert_not_called()
                backends.configure(self.bundle("jit"))
                backends.configure(self.bundle("jit"))
                imported.assert_called_once_with("torch")
            (site / "torch/lib/libtorch_cuda.so").unlink()
            with self.discovery(backends, site, {}):
                backends.configure(self.bundle("onnx"))
                self.assertIn("LEAPP_NATIVE_BACKENDS", os.environ)
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"torch 2\.15\.0\+cpu is CPU-only.*'torch==2\.15\.0'",
                ) as caught:
                    backends.configure(self.bundle("onnx", "jit-trace"))
                self.assertNotIn("--no-deps", str(caught.exception))
            (root / "metadata/cuda.json").write_text(
                json.dumps({**item, "build": "two"})
            )
            with self.discovery(backends, site, {}):
                with self.assertRaisesRegex(RuntimeError, "different builds"):
                    backends.configure(self.bundle("onnx"))
                self.assertEqual(dict(os.environ), {})

    def test_pip_discovery_selects_one_onnxruntime_package(self):
        """onnxruntime and onnxruntime-gpu share one folder; discovery loads an
        intact package, preloads CUDA for ONNX bundles only, and otherwise names
        the problem and its fix for ONNX bundles without blocking Torch ones."""
        backends = self.load_discovery()
        replaced = (
            r"onnxruntime replaced the CUDA build's files.*For CUDA, run: pip "
            r"uninstall -y onnxruntime && pip install --force-reinstall --no-deps "
            r"onnxruntime-gpu\."
        )
        for order, expected in (
            (["onnxruntime"], None),
            (["onnxruntime-gpu"], None),
            (["onnxruntime", "onnxruntime-gpu"], None),
            (["onnxruntime-gpu", "onnxruntime"], replaced),
            (["onnxruntime", "onnxruntime-gpu", "mixed"], "their files are now mixed"),
            # Uninstalling one package removes files the other installed too.
            (
                ["onnxruntime-gpu", "removed"],
                r"onnxruntime-gpu's ONNX Runtime libraries are missing.*"
                r"--force-reinstall --no-deps onnxruntime-gpu$",
            ),
        ):
            with (
                self.subTest(installed=order),
                tempfile.TemporaryDirectory() as directory,
            ):
                site = Path(directory)
                (site / "nvidia/cu13/lib").mkdir(parents=True)
                (site / "nvidia/cudnn/lib").mkdir(parents=True)
                for path in backends.ONNX_CUDA:
                    (site / "nvidia" / path).touch()
                library = site / "onnxruntime/capi/libonnxruntime.so.1.32.0"
                library.parent.mkdir(parents=True)
                for name in order:
                    if name == "mixed":
                        # Same size as both builds; only the hash tells them apart.
                        library.write_bytes(b"mix")
                        continue
                    if name == "removed":
                        library.unlink()
                        continue
                    files = {library: b"gpu" if name.endswith("gpu") else b"cpu"}
                    if name.endswith("gpu"):
                        files[library.with_name("libonnxruntime_providers_cuda.so")] = (
                            b"cuda"
                        )
                    self.install(site, name, files)
                packages = {"onnxruntime": [n for n in order if n.startswith("onnx")]}
                with self.discovery(backends, site, packages) as cdll:
                    backends.configure(self.bundle("jit"))
                    self.assertEqual(cdll.call_count, 0)
                    if expected:
                        with self.assertRaisesRegex(RuntimeError, expected):
                            backends.configure(self.bundle("onnx-dynamo"))
                        self.assertNotIn("ORT_DYLIB_PATH", os.environ)
                        continue
                    backends.configure(self.bundle("onnx-dynamo"))
                    self.assertEqual(os.environ["ORT_DYLIB_PATH"], str(library))
                    cdll.assert_not_called()
                    backends.configure(self.bundle("onnx-dynamo"), cuda=True)
                    gpu = order[-1] == "onnxruntime-gpu"
                    self.assertEqual(
                        [call.args[0] for call in cdll.call_args_list],
                        [str(site / "nvidia" / path) for path in backends.ONNX_CUDA]
                        if gpu
                        else [],
                    )

    @staticmethod
    def bundle(*backends):
        """A bundle whose nodes use these backend names."""
        nodes = {f"node{i}": backend for i, backend in enumerate(backends)}
        return SimpleNamespace(
            model_names=lambda: list(nodes),
            model_parameters=lambda node: {"backend": nodes[node]},
        )

    @staticmethod
    def load_discovery():
        path = check_release.ROOT / "bindings/python/python/lrt/_backends.py"
        spec = importlib.util.spec_from_file_location("pip_backends", path)
        backends = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(backends)
        return backends

    @staticmethod
    def install(site, name, files, version="1.32.0"):
        """Write files and a dist-info RECORD as pip would."""
        dist = site / f"{name.replace('-', '_')}-{version}.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
        )
        rows = []
        for path, data in files.items():
            path.write_bytes(data)
            checksum = (
                base64.urlsafe_b64encode(hashlib.sha256(data).digest())
                .decode()
                .rstrip("=")
            )
            rows.append(f"{path.relative_to(site)},sha256={checksum},{len(data)}\n")
        (dist / "RECORD").write_text("".join(rows))

    @staticmethod
    @contextlib.contextmanager
    def discovery(backends, site, packages, environ=None):
        """Run discovery against site as the only site-packages directory."""

        def find_spec(name):
            path = site / name
            return (
                SimpleNamespace(submodule_search_locations=[str(path)])
                if path.is_dir()
                else None
            )

        def distribution(name):
            return next(
                importlib.metadata.Distribution.discover(name=name, path=[str(site)])
            )

        versions = {"leapp-rt": "0.1.0", "torch": "2.15.0+cpu"}
        backends._discover.cache_clear()
        backends._preload.cache_clear()
        backends._prepare_torch.cache_clear()
        with (
            patch.object(backends, "find_spec", side_effect=find_spec),
            patch.object(backends, "packages_distributions", return_value=packages),
            patch.object(backends, "distribution", side_effect=distribution),
            patch.object(backends, "version", side_effect=versions.__getitem__),
            patch.object(backends.platform, "machine", return_value="x86_64"),
            patch.object(backends.platform, "libc_ver", return_value=("glibc", "2.39")),
            patch.object(backends.ctypes, "CDLL") as cdll,
            patch.dict(os.environ, environ or {}, clear=True),
        ):
            yield cdll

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

    def test_conda_torch_notices(self):
        import payloads
        import yaml

        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory).resolve()
            torch = work / "torch"
            notices = write_torch_notices(torch)
            site = work / "site-packages"
            json_sdk = site / "CMake SDK"
            unrelated = site / "cmake-4.1.dist-info/licenses/LICENSE"
            unrelated.parent.mkdir(parents=True)
            unrelated.write_text("CMake tool license")
            cmake_dir = json_sdk / "share/cmake/nlohmann_json"
            cmake_dir.mkdir(parents=True)
            (cmake_dir / "nlohmann_jsonConfig.cmake").touch()
            json_license = json_sdk / "share/licenses/nlohmann_json/LICENSE.MIT"
            json_license.parent.mkdir(parents=True)
            json_license.write_text("Triton nlohmann/json notice")
            for target in ("jit", "pt2"):
                cache = work / f"build-triton-{target}/CMakeCache.txt"
                cache.parent.mkdir()
                cache.write_text(f"nlohmann_json_DIR:PATH={cmake_dir}\n")
            components = {
                "leapp-backend-torchscript",
                "leapp-triton-torchscript",
                "leapp-backend-nativert",
                "leapp-triton-nativert",
                "leapp-libs-nativert",
                "leapp-warp-native-nativert",
                "leapp-warp-triton-nativert",
            }
            for component in components | {"leapp-libs-triton"}:
                (work / "stage" / component).mkdir(parents=True)
            versions = {"torch": "2.15.0"}
            write_build(
                work,
                {"torch": str(torch)},
                versions=versions,
                platform="linux-aarch64",
                backends=["torchscript", "nativert"],
                onnx_cuda=False,
            )
            with (
                patch.object(payloads, "inspect_sdk", return_value=versions),
                patch.dict(os.environ, PYTORCH_SOURCE="", NLOHMANN_JSON_LICENSE=""),
            ):
                before = stage_channel(work)["build"]
                for name in components:
                    with self.subTest(component=name):
                        recipe = yaml.safe_load(
                            (work / "recipes" / f"{name}.yaml").read_text()
                        )
                        license = "Apache-2.0 AND BSD-3-Clause AND NCSA AND (Apache-2.0 WITH LLVM-exception)"
                        expected = notices[:2]
                        if name == "leapp-triton-torchscript":
                            license += " AND MIT"
                        if name.endswith("-nativert") and not name.startswith(
                            "leapp-warp-"
                        ):
                            license += " AND MIT AND (BSD-2-Clause OR BSL-1.0)"
                            expected = notices
                        if name.startswith("leapp-triton-"):
                            expected = [*expected, "Triton nlohmann/json notice"]
                        self.assertEqual(recipe["context"]["license"], license)
                        with tarfile.open(work / "recipes" / f"{name}.tar") as archive:
                            contents = [
                                archive.extractfile(entry).read().decode()
                                for entry in archive.getmembers()
                                if entry.isfile()
                                and entry.name.startswith(f"share/licenses/{name}/")
                                and not entry.name.endswith("/LEAPP-LICENSE")
                            ]
                        self.assertCountEqual(contents, expected)
                (torch / "LICENSE").write_text("revised notice")
                after, *_ = payloads.prepare_payloads(work)
                self.assertNotEqual(before, after["build"])
                # A typical conda-forge install keeps the notice in the owning
                # package cache instead of the active Pixi prefix.
                pkg_cache = work / "cache/nlohmann_json-3.12.0-test"
                cached = pkg_cache / "info/licenses/LICENSE.MIT"
                cached.parent.mkdir(parents=True)
                json_license.rename(cached)
                record = json_sdk / "conda-meta/nlohmann_json-3.12.0-test.json"
                record.parent.mkdir()
                record.write_text(
                    json.dumps(
                        {
                            "files": [
                                "share/cmake/nlohmann_json/nlohmann_jsonConfig.cmake"
                            ],
                            "link": {"source": str(pkg_cache)},
                        }
                    )
                )
                self.assertEqual(payloads.triton_json_notices(cache), [cached])
                cached.unlink()
                with self.assertRaisesRegex(RuntimeError, "NLOHMANN_JSON_LICENSE"):
                    stage_channel(work)
                with patch.dict(
                    os.environ, NLOHMANN_JSON_LICENSE=str(torch / notices[2])
                ):
                    stage_channel(work)
                json_license.write_text("Triton nlohmann/json notice")
                (torch / notices[-1]).unlink()
                with self.assertRaisesRegex(
                    RuntimeError, r"Missing leapp-.*nativert notice"
                ):
                    stage_channel(work)

    def test_release_version_drift(self):
        version = check_release.check_versions()
        with self.assertRaisesRegex(RuntimeError, "Release tag"):
            check_release.check_versions(tag="runtime-v9.9.9")
        files = [
            *check_release.MANIFESTS,
            "bindings/python/pyproject.toml",
            "bindings/cxx/CMakeLists.txt",
            "Cargo.lock",
        ]
        for changed in files:
            with (
                self.subTest(changed=changed),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                for name in files:
                    destination = root / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(check_release.ROOT / name, destination)
                manifest = root / changed
                manifest.write_text(manifest.read_text().replace(version, "9.9.9"))
                with self.assertRaises(RuntimeError):
                    check_release.check_versions(root)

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

    @unittest.skipUnless(sys.platform == "linux" and shutil.which("cc"), "Linux cc")
    def test_relocation(self):
        from payloads import relocate

        for tag in ("rpath", "runpath"):
            with self.subTest(tag=tag), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                library = root / "libanswer.so"
                compile_shared(library, "int answer(void) { return 42; }")
                program = root / "program"
                subprocess.run(
                    [
                        "cc",
                        "-x",
                        "c",
                        "-",
                        "-L",
                        str(root),
                        "-lanswer",
                        f"-Wl,-rpath,{root}",
                        "-Wl,--disable-new-dtags"
                        if tag == "rpath"
                        else "-Wl,--enable-new-dtags",
                        "-o",
                        str(program),
                    ],
                    input="int answer(void); int main(void) { return answer() != 42; }",
                    text=True,
                    check=True,
                )
                mode = program.stat().st_mode
                relocate(program, "$ORIGIN/vendor")
                dynamic = subprocess.check_output(["readelf", "-d", program], text=True)
                self.assertIn("(RUNPATH)", dynamic)
                self.assertNotIn("(RPATH)", dynamic)
                self.assertNotIn(str(root), dynamic)
                moved = root / "moved"
                (moved / "vendor").mkdir(parents=True)
                library.rename(moved / "vendor" / library.name)
                program = program.rename(moved / program.name)
                self.assertEqual(program.stat().st_mode, mode)
                subprocess.run([program], check=True)

    def test_native_target(self):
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

    def test_binary_architecture_and_glibc_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "test.so"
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

    def test_sdk_reads_versions_without_unselected_backends(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "lib").mkdir()
            (root / "lib/libcudart.so").touch()
            (root / "TRITON_VERSION").write_text("2.69.0\n")
            paths = {
                "cuda": str(root),
                "triton": str(root),
                "torch": None,
                "tensorrt": None,
            }
            cuda = Mock()

            def version(result):
                result._obj.value = 13020
                return 0

            cuda.cudaRuntimeGetVersion.side_effect = version
            with patch.object(sdk.ctypes, "CDLL", return_value=cuda) as load:
                versions = sdk.inspect_sdk(paths, [])
                self.assertEqual(versions, {"triton": "2.69.0", "cuda": "13.2"})
                load.assert_called_once_with(str(root / "lib/libcudart.so"))
            (root / "TRITON_VERSION").write_text("0.0.0\n")
            with self.assertRaisesRegex(RuntimeError, "requires Triton"):
                sdk.inspect_sdk(paths, [])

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

    def test_managed_onnx_sdk_discovery(self):
        backends = self.load_discovery()
        with tempfile.TemporaryDirectory() as folder:
            prefix = Path(folder).resolve()
            # The interpreter can be reached through a symlinked tempdir or environment.
            alias = prefix / "linked-prefix"
            alias.symlink_to(prefix, target_is_directory=True)
            packaged = prefix / "lib/leapp/native-backends"
            sdk = prefix / "share/leapp/onnx-tensorrt/current"
            (sdk / "lib").mkdir(parents=True)
            managed = {
                "ORT_DYLIB_PATH": str(sdk / "lib/libonnxruntime.so"),
                "CUDA_ROOT": str(sdk),
            }
            for original, expected in (
                ({}, managed),
                ({"CUDA_ROOT": "/other"}, {**managed, "CUDA_ROOT": "/other"}),
                (
                    {"LEAPP_NATIVE_BACKENDS": str(alias / "lib/leapp/native-backends")},
                    managed,
                ),
                ({"LEAPP_NATIVE_BACKENDS": "/plugins"}, {}),
                (
                    {
                        "ORT_DYLIB_PATH": "/explicit/ort",
                        "LEAPP_NATIVE_BACKENDS": "/plugins",
                    },
                    {},
                ),
            ):
                with (
                    self.subTest(original=original),
                    self.discovery(backends, prefix, {}, original),
                    patch.object(sys, "prefix", str(alias)),
                    patch.object(backends, "_onnxruntime", side_effect=AssertionError),
                ):
                    backends.configure(self.bundle("onnx"), cuda=True)
                    self.assertEqual(dict(os.environ), {**original, **expected})

            packaged.mkdir(parents=True)
            for installed in (True, False):
                if not installed:
                    shutil.rmtree(sdk)
                with (
                    self.subTest(managed=installed),
                    self.discovery(backends, prefix, {}),
                    patch.object(sys, "prefix", str(alias)),
                    patch.object(backends, "_onnxruntime", side_effect=AssertionError),
                ):
                    backends.configure(self.bundle("onnx"))
                    self.assertEqual(
                        dict(os.environ),
                        {
                            "LEAPP_NATIVE_BACKENDS": str(packaged),
                            **(managed if installed else {}),
                        },
                    )

    @unittest.skipUnless(sys.platform == "linux" and shutil.which("cc"), "Linux cc")
    def test_existing_sdk_gets_startup_hooks_offline(self):
        script = check_release.ROOT / "scripts/leapp-install-onnx-tensorrt"
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder).resolve()
            prefix = base / "app with spaces"
            subprocess.run(
                [sys.executable, "-m", "venv", "--without-pip", prefix], check=True
            )
            python = prefix / "bin/python"
            (site,) = prefix.glob("lib/python*/site-packages")
            project = prefix / "share/leapp/onnx-tensorrt/ort-1.32.0-200-cuda134-v2"
            sdk = project / ".pixi/envs/default"
            lib = sdk / "lib"
            lib.mkdir(parents=True)
            (project.parent / "current").symlink_to(sdk.relative_to(project.parent))
            for filename in (
                "libonnxruntime.so.1.32.0",
                "libonnxruntime.so",
                "libcudart.so.13",
                "libnvinfer_plugin.so.11",
            ):
                (lib / filename).touch()
            provider = lib / "libonnxruntime_providers_tensorrt.so"
            provider.touch()
            (project / "provider.sha256").write_text(
                f"{hashlib.sha256(b'').hexdigest()}  {provider.name}\n"
            )
            (sdk / "leapp-cxx-runtime").mkdir()
            for name in ("libgcc_s.so.1", "libstdc++.so.6"):
                compile_shared(lib / name)
                (sdk / "leapp-cxx-runtime" / name).symlink_to("../lib/" + name)
            fake_ldd = base / "ldd"
            fake_ldd.write_text(
                '#!/bin/sh\nfor n in libnvinfer.so.11 libnvonnxparser.so.11; do echo "$n => $FIXTURE_LIB/$n"; done\n'
            )
            fake_ldd.chmod(0o755)
            env = {"PATH": f"{base}:{os.environ['PATH']}", "FIXTURE_LIB": str(lib)}
            pth = site / "00_leapp_ort_cxx.pth"
            module = site / "_leapp_ort_cxx.py"
            start = pth.with_suffix(".start")
            pth.write_text("# own file\n")
            cmd = [script, "--prefix", prefix]
            plugin = lib / "libnvinfer_plugin.so.11"
            plugin.unlink()
            missing = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("Missing TensorRT standard plugins", missing.stderr)
            plugin.touch()
            result = subprocess.run(
                cmd, env=env, capture_output=True, text=True, check=False
            )
            self.assertIn("different contents", result.stderr)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(pth.read_text(), "# own file\n")
            self.assertFalse(module.exists())
            self.assertFalse(start.exists())
            self.assertTrue(provider.is_file())
            pth.unlink()
            subprocess.run(cmd, env=env, check=True)
            stamp = pth.stat().st_mtime_ns
            subprocess.run(cmd, env=env, check=True)
            self.assertEqual(pth.stat().st_mtime_ns, stamp)
            maps = subprocess.check_output(
                [python, "-IBc", "print(open('/proc/self/maps').read())"],
                env=env,
                text=True,
            )
            self.assertIn(str(lib / "libstdc++.so.6"), maps)
            self.assertIn(str(lib / "libgcc_s.so.1"), maps)

            # Exercise the native-only upgrade against the same checked SDK.
            (prefix / "pyvenv.cfg").unlink()
            (prefix / "conda-meta").mkdir()
            cache = base / ".pixi/activation-env-v0/activation_default.json"
            cache.parent.mkdir(parents=True)
            cache.touch()
            env.update(
                CONDA_PREFIX=str(prefix),
                PIXI_PROJECT_ROOT=str(base),
                PIXI_ENVIRONMENT_NAME="default",
            )
            foreign = prefix / "etc/conda/activate.d/leapp-ort-cxx.sh"
            foreign.parent.mkdir(parents=True)
            foreign.write_text("# caller-owned\n")
            failed = subprocess.run(
                cmd, env=env, capture_output=True, text=True, check=False
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("different contents", failed.stderr)
            self.assertFalse(list((sdk / "leapp-cxx-runtime").glob("leapp-ort-*")))
            self.assertTrue(cache.exists())
            self.assertEqual(foreign.read_text(), "# caller-owned\n")
            foreign.unlink()
            subprocess.run(cmd, env=env, check=True)
            self.assertFalse(cache.exists())
            activation = prefix / "etc/conda/activate.d/leapp-ort-cxx.sh"
            deactivation = prefix / "etc/conda/deactivate.d/leapp-ort-cxx-deactivate.sh"
            for shell in ("bash", "zsh", "dash"):
                executable = shutil.which(shell)
                with self.subTest(shell=shell):
                    if not executable:
                        self.skipTest(f"{shell} unavailable")
                    subprocess.run(
                        [
                            executable,
                            "-euc",
                            """
                            . "$1"
                            first=$LD_PRELOAD
                            . "$1"
                            test "$LD_PRELOAD" = "$first"
                            test "$first" = leapp-ort-libgcc_s.so.1:leapp-ort-libstdc++.so.6:libm.so.6
                            LD_LIBRARY_PATH="/later:$LD_LIBRARY_PATH"
                            LD_PRELOAD="libdl.so.2 $LD_PRELOAD::libm.so.6"
                            . "$2"
                            test "$LD_LIBRARY_PATH" = /later:/original
                            test "$LD_PRELOAD" = libdl.so.2:libm.so.6:libm.so.6
                            test -z "${_LEAPP_ORT_CXX_ADDED+x}"

                            # glibc also splits the library search path at semicolons.
                            original="/two dirs;/other::/last;"
                            LD_LIBRARY_PATH="$original"
                            . "$1"
                            LD_LIBRARY_PATH="/later;$LD_LIBRARY_PATH"
                            . "$2"
                            test "$LD_LIBRARY_PATH" = "/later;$original"

                            # Preserve an independently added copy and empty entries.
                            . "$1"
                            managed=${LD_LIBRARY_PATH%%:*}
                            LD_LIBRARY_PATH=":;$managed;/other:$managed"
                            . "$2"
                            test "$LD_LIBRARY_PATH" = ":;/other:$managed"

                            # A caller can preload one of the aliases independently.
                            LD_PRELOAD=leapp-ort-libstdc++.so.6:libm.so.6
                            . "$1"
                            LD_PRELOAD="libdl.so.2:$LD_PRELOAD"
                            . "$2"
                            test "$LD_PRELOAD" = libdl.so.2:leapp-ort-libstdc++.so.6:libm.so.6

                            unset LD_LIBRARY_PATH LD_PRELOAD
                            . "$1"
                            . "$2"
                            test -z "${LD_LIBRARY_PATH+x}${LD_PRELOAD+x}"
                            """,
                            "test",
                            activation,
                            deactivation,
                        ],
                        env={
                            **env,
                            "LD_PRELOAD": "libm.so.6",
                            "LD_LIBRARY_PATH": "/original",
                        },
                        check=True,
                    )

    @unittest.skipUnless(sys.platform == "linux" and shutil.which("bash"), "Linux bash")
    def test_failed_helper_keeps_user_files_and_previous_sdk(self):
        script = check_release.ROOT / "scripts/leapp-install-onnx-tensorrt"
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            prefix = base / "app with spaces"
            root = prefix / "share/leapp/onnx-tensorrt"
            old = root / "old-sdk"
            old.mkdir(parents=True)
            (root / "current").symlink_to(old.name)
            existing = prefix / "lib/libonnxruntime.so"
            existing.parent.mkdir()
            existing.write_bytes(b"existing ORT")
            bin_dir = base / "bin"
            bin_dir.mkdir()
            # No network requests in unit tests. Simulate solve failure and a
            # successful solve followed by a download with the wrong digest.
            for name, body in {
                "pixi": 'cp "${!#}" "$MANIFEST"\nexit "$PIXI_STATUS"',
                "curl": 'echo invalid > "${!#}"',
            }.items():
                path = bin_dir / name
                path.write_text("#!/usr/bin/env bash\n" + body + "\n")
                path.chmod(0o755)
            env = {
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "MANIFEST": str(base / "manifest"),
            }
            for marker, activate in (
                ("pyvenv.cfg", "VIRTUAL_ENV"),
                ("conda-meta", "CONDA_PREFIX"),
            ):
                if marker == "conda-meta":
                    (prefix / marker).mkdir()
                else:
                    (prefix / marker).touch()
                for status in ("1", "0"):
                    with self.subTest(activate=activate, status=status):
                        result = subprocess.run(
                            [script],
                            check=False,
                            env={**env, activate: str(prefix), "PIXI_STATUS": status},
                            capture_output=True,
                            text=True,
                        )
                        self.assertNotEqual(result.returncode, 0)
                        if status == "0":
                            self.assertIn("Checksum mismatch", result.stderr)
                        self.assertEqual(existing.read_bytes(), b"existing ORT")
                        self.assertEqual(
                            sorted(p.name for p in root.iterdir()),
                            ["current", "old-sdk"],
                        )
                        self.assertEqual((root / "current").resolve(), old)
                        self.assertIn("*_200_cuda134", (base / "manifest").read_text())
                if marker == "pyvenv.cfg":
                    (prefix / marker).unlink()
            # Pixi preserves outer VIRTUAL_ENV. Its own installed command must
            # choose its owning prefix before inherited activation variables.
            (prefix / "bin").mkdir()
            installed = Path(shutil.copy2(script, prefix / "bin" / script.name))
            result = subprocess.run(
                [installed],
                env={**env, "VIRTUAL_ENV": str(base), "PIXI_STATUS": "0"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertIn("Checksum mismatch", result.stderr)
            result = subprocess.run(
                [script, "--prefix", base],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(
                "Activate a pip virtualenv or Pixi environment", result.stderr
            )

    @unittest.skipUnless(sys.platform == "linux" and shutil.which("cc"), "Linux cc")
    def test_triton_onnx_cuda_package_dependencies(self):
        """Check the CPU/GPU package split and dependencies loaded dynamically by TensorRT.
        GPU CI installs the generated channel and opens the real provider in a clean process."""
        import build
        import payloads
        import tomllib

        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory).resolve()
            sdk_root = work / "sdk"
            ort = sdk_root / "backends/onnxruntime"
            vendor = sdk_root / "lib"
            ort.mkdir(parents=True)
            vendor.mkdir()
            (sdk_root / "LICENSE").write_text("SDK notice\n")
            (work / "stage/leapp-backend-onnx").mkdir(parents=True)
            adapter = "libtriton_onnxruntime.so"
            target = (
                work / "stage/leapp-triton-onnx/lib/leapp/triton-backends/onnxruntime"
            )
            target.mkdir(parents=True)

            for path in (
                vendor / "libtritonserver.so",
                vendor / "libcudart.so",
                ort / "libonnxruntime.so.1",
                ort / "libonnxruntime_providers_shared.so",
                ort / "libonnxruntime_providers_cuda.so",
            ):
                compile_shared(path)
            (ort / "libonnxruntime.so").symlink_to("libonnxruntime.so.1")
            compile_shared(
                ort / adapter,
                "int value(void); int load(void) {return value();}",
                f"-L{ort}",
                "-lonnxruntime",
            )
            shutil.copy2(ort / adapter, target)
            compile_shared(vendor / "libnvinfer.so.10")
            compile_shared(vendor / "libnvonnxparser.so.10")
            provider = ort / "libonnxruntime_providers_tensorrt.so"
            with patch.dict(
                os.environ, TRITON_ROOT=str(sdk_root), CUDA_ROOT=str(sdk_root)
            ):
                self.assertEqual(
                    build.select_sdk(["onnx"], ["triton"])["onnx"],
                    str(ort / "libonnxruntime.so"),
                )
                with self.assertRaisesRegex(
                    RuntimeError, "Missing Triton ONNX TensorRT provider"
                ):
                    build.select_sdk(["onnx"], ["triton"], cuda=True)
                # Keep the real ELF dependencies that the packaging code discovers with ldd.
                compile_shared(
                    provider,
                    "int provider(void) {return 1;}",
                    f"-L{vendor}",
                    "-Wl,--no-as-needed",
                    "-l:libnvinfer.so.10",
                    "-l:libnvonnxparser.so.10",
                )
                sdk_paths = build.select_sdk(["onnx"], ["native", "triton"], cuda=True)
            versions = {"cuda": "13.2"}
            write_build(
                work,
                sdk_paths,
                versions=versions,
                platform=sdk.native_platform(),
                backends=["onnx"],
                engines=["native", "triton"],
                onnx_cuda=True,
            )
            with (
                patch.object(payloads, "inspect_sdk", return_value=versions),
                patch.dict(
                    os.environ, LD_LIBRARY_PATH=os.pathsep.join(map(str, [ort, vendor]))
                ),
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "Missing TensorRT plugin library"
                ):
                    payloads.prepare_payloads(work)
                compile_shared(vendor / "libplugin_support.so")
                compile_shared(
                    vendor / "libnvinfer_plugin.so.10",
                    "int value(void); int plugin(void) {return value();}",
                    f"-L{vendor}",
                    "-l:libplugin_support.so",
                )
                with self.assertRaisesRegex(
                    RuntimeError, "Missing TensorRT builder resources"
                ):
                    payloads.prepare_payloads(work)
                kernel = vendor / "libnvinfer_builder_resource_test.so.10.1"
                compile_shared(kernel)
                (vendor / "libnvinfer_builder_resource_test.so.10").symlink_to(
                    kernel.name
                )
                original = stage_channel(work)["build"]
                native_helper = Path(
                    "leapp-backend-onnx/bin/leapp-install-onnx-tensorrt-native"
                )
                self.assertEqual(
                    (work / "payloads" / native_helper).read_bytes(),
                    (build.ROOT / "scripts/leapp-install-onnx-tensorrt").read_bytes(),
                )
                helper = work / "stage" / native_helper
                helper.parent.mkdir(parents=True)
                helper.write_text("#!/bin/bash\n# compiled stage\n")
                report = stage_channel(work)
                self.assertNotEqual(original, report["build"])
                with tarfile.open(work / "recipes/leapp-backend-onnx.tar") as archive:
                    self.assertEqual(
                        archive.extractfile("bin/" + helper.name).read(),
                        helper.read_bytes(),
                    )
            packages = report["packages"]
            staged = work / "payloads"
            gpu = "leapp-triton-onnx-cuda"
            cpu = "leapp-triton-onnx"
            relative = Path("lib/leapp/vendor") / provider.name
            self.assertTrue((staged / gpu / relative).is_file())
            self.assertFalse((staged / cpu / relative).exists())
            builder = "leapp-libs-tensorrt-builder"
            gpu_deps = {spec.split()[0] for spec in packages[gpu]["dependencies"]}
            self.assertTrue(
                {builder, "leapp-libs-tensorrt", "leapp-libs-tensorrt-parser"}
                <= gpu_deps
            )
            self.assertNotIn(
                builder, {spec.split()[0] for spec in packages[cpu]["dependencies"]}
            )
            kernels = staged / builder / "lib/leapp/vendor"
            self.assertTrue(
                (kernels / "libnvinfer_builder_resource_test.so.10").samefile(
                    kernels / kernel.name
                )
            )
            system = "leapp-libs-system"
            self.assertTrue(
                (staged / system / "lib/leapp/vendor/libplugin_support.so").is_file()
            )
            self.assertIn(
                system,
                {
                    spec.split()[0]
                    for spec in packages["leapp-libs-tensorrt"]["dependencies"]
                },
            )

            # Single-engine GPU installs are exercised in CI. Also check the CPU
            # and mixed-engine manifests without emulating Pixi's package installer.
            for engines, cuda in [(["triton"], False), (["native", "triton"], True)]:
                prefix = work / ("-".join(engines))
                args = [
                    "consumer",
                    "--channel",
                    str(work / "channel"),
                    "--output",
                    str(prefix),
                    "--binding",
                    "none",
                    "--backends",
                    "onnx",
                    "--engines",
                    *engines,
                ]
                if cuda:
                    args.append("--cuda")
                with self.subTest(engines=engines), patch.object(sys, "argv", args):
                    consumer.main()
                    selected = tomllib.loads((prefix / "pixi.toml").read_text())[
                        "dependencies"
                    ]
                    self.assertEqual(gpu in selected, cuda)
                    self.assertEqual(cpu in selected, not cuda)
                    self.assertEqual(
                        "leapp-backend-onnx" in selected, "native" in engines
                    )


if __name__ == "__main__":
    unittest.main()
