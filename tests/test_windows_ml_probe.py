from __future__ import annotations

import enum
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend import onnx_model_info
from backend.onnx_model_info import (
    WINDOWS_ML_BOOTSTRAP_MODULE,
    WINDOWS_ML_BRIDGE_MODULE,
    _register_windows_ml_eps,
    _tiny_identity_onnx_bytes,
    collect_windows_ml_probe,
    read_onnx_opset_imports,
)


class _DeviceType(enum.Enum):
    # str() gives "_DeviceType.GPU", like onnxruntime's OrtHardwareDeviceType.
    CPU = 0
    GPU = 1
    NPU = 2


def _state(name):
    return types.SimpleNamespace(name=name)


class _Operation:
    """IAsyncOperation stand-in: get() blocks until the work is done."""

    def __init__(self, work=None, block=None):
        self._work = work
        self._block = block
        self.cancelled = False

    def get(self):
        if self._block is not None:
            self._block.wait()
        return self._work() if self._work else None

    def cancel(self):
        self.cancelled = True


class _Provider:
    """Shaped like the pywinrt projection: snake_case, enums with .name."""

    def __init__(self, name, ready, certification, library="", block=None):
        self.name = name
        self.ready_state = _state(ready)
        self.certification = _state(certification)
        self.library_path = library if ready == "READY" else ""
        self._library = library
        self._block = block
        self.ensure_calls = 0
        self.operation = None

    def ensure_ready_async(self):
        self.ensure_calls += 1

        def work():
            self.ready_state = _state("READY")
            self.library_path = self._library
            return types.SimpleNamespace(
                status=_state("SUCCESS"), diagnostic_text="")

        self.operation = _Operation(work, self._block)
        return self.operation


def _ml_module(providers):
    class Catalog:
        @staticmethod
        def get_default():
            return Catalog()

        def find_all_providers(self):
            return list(providers)

    return types.SimpleNamespace(ExecutionProviderCatalog=Catalog)


def _device(ep_name, device_type, description=""):
    return types.SimpleNamespace(
        ep_name=ep_name,
        device=types.SimpleNamespace(
            type=device_type, vendor="Vendor",
            metadata={"Description": description}),
    )


class _FakeOrt:
    def __init__(self):
        self.registered = []
        self._devices = [
            _device("CPUExecutionProvider", _DeviceType.CPU, "CPU"),
            _device("DmlExecutionProvider", _DeviceType.GPU, "Some GPU"),
        ]

    def get_available_providers(self):
        return ["DmlExecutionProvider", "CPUExecutionProvider"]

    def get_ep_devices(self):
        return list(self._devices)

    def register_execution_provider_library(self, name, path):
        self.registered.append((name, path))
        if name == "OpenVINOExecutionProvider":
            self._devices.append(
                _device(name, _DeviceType.NPU, "Some NPU"))

    class SessionOptions:
        def __init__(self):
            self.devices = []

        def add_provider_for_devices(self, devices, options):
            self.devices.extend(devices)

    class InferenceSession:
        def __init__(self, path, providers=None, sess_options=None):
            if sess_options is not None:
                self.providers = [d.ep_name for d in sess_options.devices]
                self.providers.append("CPUExecutionProvider")
            else:
                self.providers = list(providers)

        def get_providers(self):
            return self.providers

        def run(self, _names, inputs):
            return [np.array(inputs["x"], copy=True)]


class _Bootstrap:
    class InitializeOptions:
        NONE = "none"
        ON_NO_MATCH_SHOW_UI = "show-ui"

    calls = []

    @classmethod
    def initialize(cls, options=None):
        cls.calls.append(options)

        class Context:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        return Context()


class WindowsMlProbeTests(unittest.TestCase):
    def setUp(self):
        getattr(onnx_model_info, "_REGISTERED_EP_LIBRARIES", {}).clear()
        _Bootstrap.calls = []

    def test_tiny_identity_model_declares_supported_opset(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model = Path(tmpdir) / "identity.onnx"
            model.write_bytes(_tiny_identity_onnx_bytes())
            opsets = read_onnx_opset_imports(model)
        self.assertEqual([(item.domain, item.version) for item in opsets], [("", 13)])

    def test_probe_is_not_applicable_off_windows(self):
        status = collect_windows_ml_probe(platform_name="Linux")
        self.assertEqual(status["decision"], "not_applicable")
        self.assertFalse(status["smoke"]["attempted"])

    def test_probe_blocks_when_python_bridge_is_missing(self):
        status = collect_windows_ml_probe(
            platform_name="Windows",
            importer=lambda name: (_ for _ in ()).throw(ImportError(name)),
        )
        self.assertEqual(status["decision"], "blocked")
        self.assertIn("bridge", status["reason"].lower())
        self.assertFalse(status["pythonBridgeInstalled"])

    def _probe(self, providers, fake_ort):
        ml_module = _ml_module(providers)

        def importer(name):
            if name == WINDOWS_ML_BOOTSTRAP_MODULE:
                return _Bootstrap
            if name == WINDOWS_ML_BRIDGE_MODULE:
                return ml_module
            raise ImportError(name)

        return collect_windows_ml_probe(
            platform_name="Windows", importer=importer, ort_module=fake_ort)

    def test_probe_registers_catalog_providers_through_the_real_api(self):
        # The probe called GetDefault/RegisterCertifiedAsync, which the
        # pywinrt projection does not have, so nothing was ever registered
        # and every run read "candidate" off a CPU-only identity model.
        openvino = _Provider("OpenVINOExecutionProvider", "NOT_READY",
                             "CERTIFIED", r"C:\EP\openvino_plugin.dll")
        webgpu = _Provider("WebGpuExecutionProvider", "NOT_PRESENT",
                           "UNCERTIFIED", r"C:\EP\webgpu.dll")
        fake_ort = _FakeOrt()

        status = self._probe([openvino, webgpu], fake_ort)

        self.assertTrue(status["registeredCertifiedProviders"])
        self.assertEqual(status["registeredProviders"],
                         ["OpenVINOExecutionProvider"])
        self.assertEqual(fake_ort.registered, [
            ("OpenVINOExecutionProvider", r"C:\EP\openvino_plugin.dll")])
        self.assertEqual(webgpu.ensure_calls, 0)
        self.assertEqual(len(status["skippedProviders"]), 1)
        self.assertIn("WebGpuExecutionProvider", status["skippedProviders"][0])
        types_after = [(d["epName"], d["deviceType"])
                       for d in status["epDevicesAfterRegister"]]
        self.assertIn(("OpenVINOExecutionProvider", "NPU"), types_after)
        self.assertIn(("DmlExecutionProvider", "GPU"), types_after)

        self.assertEqual(status["decision"], "candidate")
        self.assertTrue(status["smoke"]["passed"])
        devices = {(d["epName"], d["deviceType"]): d
                   for d in status["smoke"]["devices"]}
        self.assertEqual(set(devices), {
            ("DmlExecutionProvider", "GPU"),
            ("OpenVINOExecutionProvider", "NPU"),
        })
        self.assertTrue(all(d["passed"] for d in devices.values()))
        self.assertIn("OpenVINOExecutionProvider (NPU)", status["reason"])
        self.assertEqual(status["errors"], [])

    def test_bootstrap_never_asks_to_show_ui(self):
        self._probe([], _FakeOrt())
        self.assertEqual(_Bootstrap.calls, ["none"])

    def test_a_second_probe_does_not_register_the_library_again(self):
        fake_ort = _FakeOrt()
        for _ in range(2):
            provider = _Provider("OpenVINOExecutionProvider", "NOT_READY",
                                 "CERTIFIED", r"C:\EP\openvino_plugin.dll")
            status = self._probe([provider], fake_ort)
            self.assertTrue(status["registeredCertifiedProviders"])
            self.assertEqual(status["registeredProviders"],
                             ["OpenVINOExecutionProvider"])
        self.assertEqual(len(fake_ort.registered), 1)

    def test_a_provider_that_never_gets_ready_times_out(self):
        never = threading.Event()
        stuck = _Provider("OpenVINOExecutionProvider", "NOT_READY",
                          "CERTIFIED", r"C:\EP\openvino_plugin.dll",
                          block=never)
        try:
            outcome = _register_windows_ml_eps(
                _ml_module([stuck]), _FakeOrt(), timeout=0.2)
        finally:
            never.set()
        self.assertEqual(outcome["registered"], [])
        self.assertEqual(len(outcome["errors"]), 1)
        self.assertIn("did not finish", outcome["errors"][0])
        self.assertTrue(stuck.operation.cancelled)


if __name__ == "__main__":
    unittest.main()
