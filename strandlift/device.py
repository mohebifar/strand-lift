"""Small NVRTC binding. PyTorch owns all allocations, streams and graphs."""

import ctypes as C
import os
import sys
from functools import lru_cache
from pathlib import Path

import torch

ptr, integer, scalar = C.c_void_p, C.c_int, C.c_float


def _check(rc):
    if rc:
        raise RuntimeError(f"CUDA/NVRTC returned status {rc}")


class Kernels:
    def __init__(self):
        torch.empty(
            1, device="cuda"
        )  # Make PyTorch's primary context current for the driver.
        major, minor = torch.cuda.get_device_capability()
        if major < 8:
            raise RuntimeError("Tensor core kernels require compute capability >= 8.0")
        if sys.platform == "win32":
            self.driver = C.WinDLL("nvcuda.dll")
            folder = Path(os.environ["CUDA_PATH"]) / "bin"
            self._path = os.add_dll_directory(str(folder))
            rtc = C.WinDLL(str(next(folder.glob("nvrtc64_[0-9]*_0.dll"))))
        else:
            self.driver = C.CDLL("libcuda.so.1")
            rtc = C.CDLL("libnvrtc.so")
        root = Path(__file__).with_name("cuda")
        code = b"\n".join(
            (root / f"{name}.cuh").read_bytes()
            for name in ("fields", "rods", "predict", "full")
        )
        program = ptr()
        _check(
            rtc.nvrtcCreateProgram(
                C.byref(program), code, b"strandlift.cu", 0, None, None
            )
        )
        opts = (C.c_char_p * 2)(
            f"--gpu-architecture=sm_{major}{minor}".encode(), b"--std=c++17"
        )
        try:
            rc = rtc.nvrtcCompileProgram(program, len(opts), opts)
            n = C.c_size_t()
            if rc:
                _check(rtc.nvrtcGetProgramLogSize(program, C.byref(n)))
                log = C.create_string_buffer(n.value)
                _check(rtc.nvrtcGetProgramLog(program, log))
                raise RuntimeError(log.value.decode(errors="replace"))
            _check(rtc.nvrtcGetCUBINSize(program, C.byref(n)))
            cubin = C.create_string_buffer(n.value)
            _check(rtc.nvrtcGetCUBIN(program, cubin))
        finally:
            rtc.nvrtcDestroyProgram(C.byref(program))
        self.module = ptr()
        _check(self.driver.cuModuleLoadData(C.byref(self.module), cubin))
        self.functions = {}

    def __call__(self, name, threads, *args):
        if name not in self.functions:
            fn = ptr()
            _check(
                self.driver.cuModuleGetFunction(C.byref(fn), self.module, name.encode())
            )
            self.functions[name] = fn

        def cast(arg):
            if isinstance(arg, torch.Tensor):
                if not arg.is_cuda or not arg.is_contiguous():
                    raise ValueError("Kernels require contiguous CUDA storage")
                return ptr(arg.data_ptr())
            if isinstance(arg, int):
                return integer(arg)
            if isinstance(arg, float):
                return scalar(arg)
            return arg

        params = [cast(v) for v in args]
        addresses = (ptr * len(params))(*(C.addressof(v) for v in params))
        stream = ptr(torch.cuda.current_stream().cuda_stream)
        _check(
            self.driver.cuLaunchKernel(
                self.functions[name],
                (threads + 127) // 128,
                1,
                1,
                128,
                1,
                1,
                0,
                stream,
                addresses,
                None,
            )
        )


@lru_cache(None)
def _load(index):
    return Kernels()


class Fields:
    """All coordinates in head-local metres. +Z is up and -Y is forward."""

    cells = 80 * 56 * 64
    grid_size = 77 * 64 * 84

    def __init__(self, n, vertices, triangles):
        self.n = n
        self.launch = _load(torch.cuda.current_device())
        self.vertices = (
            torch.as_tensor(vertices, device="cuda", dtype=torch.float32)
            .contiguous()
            .clone()
        )
        self.tri = torch.as_tensor(
            triangles, device="cuda", dtype=torch.int32
        ).contiguous()
        if (
            self.vertices.ndim != 2
            or self.vertices.shape[1] != 3
            or not torch.isfinite(self.vertices).all()
        ):
            raise ValueError("Expected V x 3 vertices")
        if self.tri.ndim != 2 or self.tri.shape[1] != 3 or not len(self.tri):
            raise ValueError("Expected F x 3 triangle indices")
        if self.tri.min().item() < 0 or self.tri.max().item() >= len(vertices):
            raise ValueError("Triangle index out of range")
        self.skin = torch.empty(self.grid_size, device="cuda", dtype=torch.int32)
        self.pressure, self.drag, self.density = torch.empty(
            (3, self.cells, 4), dtype=torch.float32, device="cuda"
        ).unbind()
        self.target = 43.5 * (n / 3000) * (80 / 48) ** 3

    def build(self):
        self.skin.fill_(-1)
        self.launch(
            "skinDistance",
            len(self.tri) * 32,
            len(self.tri),
            self.tri,
            self.vertices,
            self.skin,
        )
        self.launch("compressSkin", 77 * 84, self.skin, self.pressure)
        self.launch("normals13", self.grid_size, self.pressure, self.skin)

    def couple(self):
        self.launch("smoothX", self.cells, self.pressure, self.density)
        self.launch("smooth", self.cells, self.density, self.drag, 80)
        self.launch("smooth", self.cells, self.drag, self.density, self.cells // 64)
        self.launch(
            "forces",
            self.cells,
            self.density,
            self.pressure,
            self.drag,
            self.target,
            0.11,
            10.0,
        )

    def record(self, fn):
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            fn()
        return graph
