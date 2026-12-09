"""Minimal Cross-Platform (Windows + Linux/Colab/Kaggle/GCP) NVRTC + CUDA Driver API runner."""

from __future__ import annotations

import ctypes
import glob
import os
import sys
from typing import Any


def _load_cuda_libs():
    if sys.platform == "win32":
        for ver in ("v12.8", "v12.6", "v12.4", "v12.2", "v12.0", "v11.8"):
            cuda_bin = rf"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\{ver}\bin"
            if os.path.isdir(cuda_bin):
                os.add_dll_directory(cuda_bin)
        nvcuda = ctypes.WinDLL("nvcuda.dll")
        nvrtc = None
        for dll in ("nvrtc64_120_0.dll", "nvrtc64_112_0.dll"):
            try:
                nvrtc = ctypes.CDLL(dll)
                break
            except OSError:
                continue
        if nvrtc is None:
            raise OSError("Could not load nvrtc64_*.dll from CUDA Toolkit")
        return nvcuda, nvrtc
    else:
        nvcuda = None
        for so in ("libcuda.so.1", "libcuda.so"):
            try:
                nvcuda = ctypes.CDLL(so)
                break
            except OSError:
                continue
        if nvcuda is None:
            raise OSError("Could not load libcuda.so.1 (is an NVIDIA GPU runtime active?)")
        candidates = [
            "libnvrtc.so",
            "libnvrtc.so.12",
            "libnvrtc.so.11.2",
            "/usr/local/cuda/lib64/libnvrtc.so",
        ]
        candidates.extend(sorted(glob.glob("/usr/local/cuda*/lib64/libnvrtc.so*"), reverse=True))
        candidates.extend(sorted(glob.glob("/usr/lib/x86_64-linux-gnu/libnvrtc.so*"), reverse=True))
        try:
            import nvidia.cuda_nvrtc as _cn  # type: ignore
            for p in getattr(_cn, "__path__", []):
                candidates.extend(sorted(glob.glob(os.path.join(p, "lib", "libnvrtc.so*")), reverse=True))
        except Exception:
            pass
        nvrtc = None
        for so in candidates:
            try:
                nvrtc = ctypes.CDLL(so)
                break
            except OSError:
                continue
        if nvrtc is None:
            raise OSError("Could not load libnvrtc.so (install nvidia-cuda-nvrtc-cu12 or CUDA toolkit)")
        return nvcuda, nvrtc


_nvcuda, _nvrtc = _load_cuda_libs()


class CudaError(RuntimeError):
    """Raised when a CUDA Driver API or NVRTC call fails."""


def _check_cu(code: int, msg: str = "") -> None:
    if code != 0:
        err_str = ctypes.c_char_p()
        _nvcuda.cuGetErrorString(code, ctypes.byref(err_str))
        detail = err_str.value.decode("utf-8", errors="replace") if err_str.value else str(code)
        raise CudaError(f"CUDA error {code} ({detail}): {msg}")


def _check_nvrtc(code: int, msg: str = "") -> None:
    if code != 0:
        _nvrtc.nvrtcGetErrorString.restype = ctypes.c_char_p
        detail = _nvrtc.nvrtcGetErrorString(code).decode("utf-8", errors="replace")
        raise CudaError(f"NVRTC error {code} ({detail}): {msg}")


class CudaContext:
    """Manages a single CUDA device context, compiled modules, and device buffers."""

    def __init__(self, device_id: int = 0) -> None:
        _check_cu(_nvcuda.cuInit(0), "cuInit")
        self.dev = ctypes.c_int()
        _check_cu(_nvcuda.cuDeviceGet(ctypes.byref(self.dev), device_id), "cuDeviceGet")
        self.ctx = ctypes.c_void_p()
        _check_cu(_nvcuda.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, self.dev), "cuCtxCreate")

        maj = ctypes.c_int()
        min_ = ctypes.c_int()
        _check_cu(_nvcuda.cuDeviceGetAttribute(ctypes.byref(maj), 75, self.dev), "major")
        _check_cu(_nvcuda.cuDeviceGetAttribute(ctypes.byref(min_), 76, self.dev), "minor")
        self.cc_major = maj.value
        self.cc_minor = min_.value
        self.arch = f"compute_{self.cc_major}{self.cc_minor}"

        name_buf = ctypes.create_string_buffer(128)
        _check_cu(_nvcuda.cuDeviceGetName(name_buf, 128, self.dev), "name")
        self.device_name = name_buf.value.decode("utf-8", errors="replace")
        # Detect INT8 Tensor Core support: Ampere+ (sm_80+) always; Turing (sm_75) except GTX 16xx (TU116/117)
        self.has_imma_sm80 = self.cc_major >= 8
        self.has_imma_sm75 = (self.cc_major == 7 and self.cc_minor == 5 and "GTX 16" not in self.device_name.upper())

    def close(self) -> None:
        if getattr(self, "ctx", None):
            _nvcuda.cuCtxDestroy_v2(self.ctx)
            self.ctx = None

    def compile_ptx(self, source: str, name: str = "kernel.cu", arch: str | None = None) -> bytes:
        prog = ctypes.c_void_p()
        src_b = source.encode("utf-8")
        name_b = name.encode("utf-8")
        _check_nvrtc(
            _nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_b, name_b, 0, None, None),
            "nvrtcCreateProgram",
        )
        try:
            target_arch = arch or self.arch
            opts = [
                f"--gpu-architecture={target_arch}".encode("utf-8"),
                b"--use_fast_math",
            ]
            opts_arr = (ctypes.c_char_p * len(opts))(*opts)
            rc = _nvrtc.nvrtcCompileProgram(prog, len(opts), opts_arr)

            log_size = ctypes.c_size_t()
            _check_nvrtc(_nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size)), "logSize")
            log_text = ""
            if log_size.value > 1:
                buf = ctypes.create_string_buffer(log_size.value)
                _check_nvrtc(_nvrtc.nvrtcGetProgramLog(prog, buf), "getLog")
                log_text = buf.value.decode("utf-8", errors="replace")
            if rc != 0:
                raise CudaError(f"NVRTC compile failed ({rc}):\n{log_text}")

            ptx_size = ctypes.c_size_t()
            _check_nvrtc(_nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size)), "ptxSize")
            ptx_buf = ctypes.create_string_buffer(ptx_size.value)
            _check_nvrtc(_nvrtc.nvrtcGetPTX(prog, ptx_buf), "getPTX")
            return ptx_buf.raw
        finally:
            _nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    def load_module(self, ptx: bytes) -> ctypes.c_void_p:
        mod = ctypes.c_void_p()
        ptx_buf = ctypes.create_string_buffer(ptx)
        _check_cu(_nvcuda.cuModuleLoadData(ctypes.byref(mod), ptx_buf), "cuModuleLoadData")
        return mod

    def get_function(self, mod: ctypes.c_void_p, func_name: str) -> ctypes.c_void_p:
        fn = ctypes.c_void_p()
        _check_cu(
            _nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, func_name.encode("utf-8")),
            f"cuModuleGetFunction({func_name})",
        )
        return fn

    def alloc(self, nbytes: int) -> ctypes.c_uint64:
        ptr = ctypes.c_uint64()
        _check_cu(_nvcuda.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(max(nbytes, 4))), "cuMemAlloc")
        return ptr

    def free(self, ptr: ctypes.c_uint64) -> None:
        if ptr and ptr.value:
            _check_cu(_nvcuda.cuMemFree_v2(ptr), "cuMemFree")
            ptr.value = 0

    def memset_zero(self, ptr: ctypes.c_uint64, nbytes: int) -> None:
        _check_cu(_nvcuda.cuMemsetD8_v2(ptr, 0, ctypes.c_size_t(nbytes)), "cuMemsetD8")

    def memcpy_htod(self, dst_ptr: ctypes.c_uint64, data: Any, nbytes: int) -> None:
        _check_cu(
            _nvcuda.cuMemcpyHtoD_v2(dst_ptr, ctypes.c_void_p(data), ctypes.c_size_t(nbytes)),
            "cuMemcpyHtoD",
        )

    def memcpy_dtoh(self, dst_addr: int, src_ptr: ctypes.c_uint64, nbytes: int) -> None:
        _check_cu(
            _nvcuda.cuMemcpyDtoH_v2(ctypes.c_void_p(dst_addr), src_ptr, ctypes.c_size_t(nbytes)),
            "cuMemcpyDtoH",
        )

    def memcpy_dtod(self, dst_ptr: ctypes.c_uint64, src_ptr: ctypes.c_uint64, nbytes: int) -> None:
        _check_cu(
            _nvcuda.cuMemcpyDtoD_v2(dst_ptr, src_ptr, ctypes.c_size_t(nbytes)),
            "cuMemcpyDtoD",
        )

    def launch(
        self,
        fn: ctypes.c_void_p,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[Any],
        shared_mem: int = 0,
    ) -> None:
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
        _check_cu(
            _nvcuda.cuLaunchKernel(
                fn,
                grid[0], grid[1], grid[2],
                block[0], block[1], block[2],
                shared_mem,
                None,
                ptrs,
                None,
            ),
            "cuLaunchKernel",
        )

    def sync(self) -> None:
        _check_cu(_nvcuda.cuCtxSynchronize(), "cuCtxSynchronize")
