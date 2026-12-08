"""Execution providers for the shared portable ONNX models."""
import ctypes
from pathlib import Path
import sys
from uuid import UUID

PROVIDERS = {"CPU": "CPUExecutionProvider", "DirectML": "DmlExecutionProvider",
             "CoreML": "CoreMLExecutionProvider", "CUDA": "CUDAExecutionProvider"}
# Wheels stay separate from the bundled CPU runtime. Only the selected worker imports one.
WHEELS = {
    "DirectML": (
        "https://files.pythonhosted.org/packages/88/ea/33814eb0ec96775eda4c1d30b0d86e91d7d2cd0d84c66d3915aef0e06fa3/"
        "onnxruntime_directml-1.24.4-cp312-cp312-win_amd64.whl",
        "f2ecb68b7b7b259d2ef3112ae760149f9b5a1e7c0fbb73d539da6250a648a614"),
    "CUDA": (
        "https://files.pythonhosted.org/packages/6c/d9/b7140a4f1615195938c7e358c0804bb84271f0d6886b5cbf105c6cb58aae/"
        "onnxruntime_gpu-1.23.2-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
        "4f2d1f720685d729b5258ec1b36dee1de381b8898189908c98cbeecdb2f2b5c2"),
}


def runtime_path(root, device):
    return root / "runtime" / Path(WHEELS[device][0]).stem


def has_nvidia():
    try:
        driver = (ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1"))
        count = ctypes.c_int()
        return driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
    except (AttributeError, OSError):
        return False


def has_directx12():
    # A null output pointer checks support without allocating a render device.
    device_id = (ctypes.c_ubyte * 16).from_buffer_copy(UUID("189819f1-1db6-4b57-be54-1821339b85f7").bytes_le)
    try:
        return ctypes.windll.d3d12.D3D12CreateDevice(None, 0xB000, ctypes.byref(device_id), None) >= 0
    except (AttributeError, OSError):
        return False


def device_choices():
    if sys.platform == "win32":
        devices = ("NVIDIA", "CPU") if has_nvidia() else ("CPU",)
        return (*devices, "DirectML") if has_directx12() else devices
    if sys.platform == "darwin":
        return ("CPU", "CoreML")
    return ("CPU", "CUDA") if has_nvidia() else ("CPU",)
