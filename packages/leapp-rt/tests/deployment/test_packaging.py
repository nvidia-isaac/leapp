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


class PackagingTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux" and shutil.which("cc"), "Linux cc")
    def test_backend_wheels_require_a_package_for_every_linked_library(self):
        """Wheels hold only LEAPP's plugins. Every library a plugin needs maps to
        a required PyPI package, found through a RUNPATH into its site-packages
        directory; packaging stops on a library no required package provides."""
        from wheels import build_wheels

        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            sdk_root = work / "sdk"
            (sdk_root / "lib").mkdir(parents=True)
            (sdk_root / "LICENSE").write_text("PyTorch test license")
            link = [f"-L{sdk_root / 'lib'}", f"-Wl,-rpath,{sdk_root / 'lib'}"]

            def shared(output, code, *libraries):
                output.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    ["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", str(output)]
                    + [f"-Wl,-soname,{output.name}", *link]
                    + [f"-l:{library}" for library in libraries],
                    input=code,
                    text=True,
                    check=True,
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
            plugins = str(work / "stage/{}/lib/leapp/native-backends/{}/{}")
            shared(
                Path(
                    plugins.format(
                        "leapp-backend-tensorrt",
                        "tensorrt",
                        "libleapp_tensorrt_backend.so",
                    )
                ),
                "int plugin(void); int libnvinfer_so_11(void); int libcudart_so_13(void);\n"
                "int load(void) { return plugin() + libnvinfer_so_11() + libcudart_so_13(); }",
                "libnvinfer.so.11",
                "libnvinfer_plugin.so.11",
                "libcudart.so.13",
            )
            shared(
                Path(
                    plugins.format(
                        "leapp-backend-torchscript",
                        "torchscript",
                        "libleapp_torchscript.so",
                    )
                ),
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
                Path(
                    plugins.format(
                        "leapp-backend-nativert",
                        "nativert",
                        "libleapp_nativert_backend.so",
                    )
                ),
                uses + "int run(void);\n"
                "int load(void) { return run() + libtorch_so() + libcudart_so_13(); }",
                "libleapp_nativert.so",
                "libtorch.so",
                "libcudart.so.13",
            )
            (work / "stage/leapp-backend-onnx").mkdir(parents=True)
            info = {
                "version": "0.1.0",
                "runtime_release": True,
                "platform": sdk.native_platform(),
                "glibc": "2.28",
                # Jetson builds share the manylinux wheels with ARM servers.
                "l4t": "38.4",
                "engines": ["native"],
                "backends": ["onnx", "torchscript", "nativert", "tensorrt"],
                "onnx_cuda": True,
                "onnx_tensorrt": False,
                "versions": {
                    "cuda": "13.0",
                    "tensorrt": "11.5.0.63",
                    "torch": "2.15.0",
                },
                "tools": {},
                "source_sha256": "test",
            }
            (work / "build.json").write_text(json.dumps(info))
            (work / "sdk.json").write_text(
                json.dumps(
                    {
                        "cuda": str(sdk_root),
                        "torch": str(sdk_root),
                        "tensorrt": str(sdk_root),
                    }
                )
            )
            with patch("wheels.inspect_sdk", return_value=info["versions"]):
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

            vendor = sdk_root / "lib/libvendor.so.1"
            shared(vendor, "int vendor(void) { return 1; }")
            shared(
                Path(
                    plugins.format(
                        "leapp-backend-tensorrt",
                        "tensorrt",
                        "libleapp_tensorrt_backend.so",
                    )
                ),
                "int vendor(void); int load(void) { return vendor(); }",
                "libvendor.so.1",
            )
            with (
                patch("wheels.inspect_sdk", return_value=info["versions"]),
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
                "platform": sdk.native_platform(),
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
            (site / "torch/lib/libtorch_cuda.so").unlink()
            with self.discovery(backends, site, {}):
                backends.configure(self.bundle("onnx"))
                self.assertIn("LEAPP_NATIVE_BACKENDS", os.environ)
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"torch 2\.15\.0\+cpu is CPU-only.*'torch==2\.15\.0'",
                ):
                    backends.configure(self.bundle("onnx", "jit-trace"))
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
    def install(site, name, files):
        """Write files and a dist-info RECORD as pip would."""
        dist = site / f"{name.replace('-', '_')}-1.32.0.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.32.0\n"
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
        with (
            patch.object(backends, "find_spec", side_effect=find_spec),
            patch.object(backends, "packages_distributions", return_value=packages),
            patch.object(backends, "distribution", side_effect=distribution),
            patch.object(backends, "version", side_effect=versions.__getitem__),
            patch.object(backends.platform, "libc_ver", return_value=("glibc", "2.39")),
            patch.object(backends.ctypes, "CDLL") as cdll,
            patch.dict(os.environ, environ or {}, clear=True),
        ):
            yield cdll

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
                subprocess.run(
                    [
                        "cc",
                        "-x",
                        "c",
                        "-shared",
                        "-fPIC",
                        "-Wl,-soname,libanswer.so",
                        "-o",
                        str(library),
                        "-",
                    ],
                    input="int answer(void) { return 42; }",
                    text=True,
                    check=True,
                )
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

    @unittest.skipUnless(sys.platform == "linux" and shutil.which("bash"), "Linux bash")
    def test_onnx_tensorrt_install_keeps_target_on_failure(self):
        script = (
            Path(__file__).resolve().parents[2] / "scripts/leapp-install-onnx-tensorrt"
        )
        # Fake pixi and ldd: pixi writes the workspace's environment as
        # onnxruntime-ep-tensorrt would, and ldd reports the libraries.
        fake_pixi = """#!/usr/bin/env bash
set -eu
manifest=$3
cp "$manifest" "$LOG/manifest.toml"
[[ $FAKE != pixi-fails ]] || exit 1
env=$(dirname "$manifest")/.pixi/envs/default
mkdir -p "$env/bin" "$env/lib/python3.12/site-packages/onnxruntime/capi"
printf '#!/usr/bin/env bash\\necho "$@" > "$LOG/patchelf"\\n' > "$env/bin/patchelf"
chmod +x "$env/bin/patchelf"
if [[ $FAKE != no-provider ]]; then
  echo new > "$env/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime_providers_tensorrt.so"
fi
"""
        fake_ldd = """#!/usr/bin/env bash
echo "libonnxruntime_providers_shared.so => not found"
case $FAKE in
  missing-library) echo "libnvinfer.so.11 => not found" ;;
  system-tensorrt) echo "libnvinfer.so.11 => /usr/lib/libnvinfer.so.11 (0x1)" ;;
  *) echo "libnvinfer.so.11 => $CONDA_PREFIX/lib/libnvinfer.so.11 (0x1)" ;;
esac
"""
        cases = {
            "installed": ("h1_200_cuda134", None),
            "no-environment": (None, "Run this with pixi run"),
            "no-onnxruntime": ("", "onnxruntime-cpp is not installed"),
            "cpu-build": ("h1_200_cpu", "Install a CUDA build"),
            "pixi-fails": ("h1_200_cuda134", None),
            "no-provider": ("h1_200_cuda134", "has no TensorRT provider"),
            "missing-library": ("h1_200_cuda134", "missing libraries"),
            "system-tensorrt": ("h1_200_cuda134", "Install libnvinfer"),
        }
        for case, (build, error) in cases.items():
            with self.subTest(case), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                bin_dir, log, tmp = root / "bin", root / "log", root / "tmp"
                for path in (bin_dir, log, tmp, root / "prefix/conda-meta"):
                    path.mkdir(parents=True)
                for name, text in (("pixi", fake_pixi), ("ldd", fake_ldd)):
                    (bin_dir / name).write_text(text)
                    (bin_dir / name).chmod(0o755)
                prefix = root / "prefix"
                target = prefix / "lib/libonnxruntime_providers_tensorrt.so"
                target.parent.mkdir()
                target.write_text("old\n")
                if build:
                    meta = prefix / f"conda-meta/onnxruntime-cpp-1.32.0-{build}.json"
                    meta.write_text("{}")
                env = {
                    "PATH": f"{bin_dir}:{os.environ['PATH']}",
                    "TMPDIR": str(tmp),
                    "LOG": str(log),
                    "FAKE": case,
                }
                if build is not None:
                    env["CONDA_PREFIX"] = str(prefix)
                result = subprocess.run(
                    ["bash", str(script)], env=env, capture_output=True, text=True
                )
                # The temporary workspace and staged copy never outlive the run.
                self.assertEqual(list(tmp.iterdir()), [])
                self.assertEqual(
                    sorted(p.name for p in target.parent.iterdir()), [target.name]
                )
                if case == "installed":
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(target.read_text(), "new\n")
                    self.assertEqual(target.stat().st_mode & 0o777, 0o755)
                    # The staged name is per process, so concurrent runs differ.
                    self.assertRegex(
                        (log / "patchelf").read_text(),
                        rf"^--set-rpath \$ORIGIN {re.escape(str(target))}\.\d+\.partial\n$",
                    )
                    manifest = (log / "manifest.toml").read_text()
                    self.assertIn(
                        'onnxruntime-ep-tensorrt = { version = "==1.32.0", build = "*_200_cuda134" }',
                        manifest,
                    )
                    subdir = {"x86_64": "linux-64", "aarch64": "linux-aarch64"}
                    self.assertIn(f'subdir = "{subdir[os.uname().machine]}"', manifest)
                    continue
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(target.read_text(), "old\n")
                if error:
                    self.assertIn(error, result.stderr)


if __name__ == "__main__":
    unittest.main()
