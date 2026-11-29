"""Small ctypes interface for the OpenCL operations used by the optional GPU solver."""

import ctypes as c
from ctypes.util import find_library
import os


ptr = c.c_void_p
ulong = c.c_ulonglong
uint = c.c_uint
size = c.c_size_t
status = c.c_int

if os.name == "nt":
    lib = c.WinDLL("OpenCL.dll")
else:
    library = find_library("OpenCL")
    if library is None:
        raise RuntimeError("The optional GPU solver requires an OpenCL implementation.")
    lib = c.CDLL(library)


def _bind(name, result, *arguments):
    fn = getattr(lib, name)
    fn.restype = result
    fn.argtypes = arguments
    return fn


platforms = _bind("clGetPlatformIDs", status, uint, ptr, ptr)
devices = _bind("clGetDeviceIDs", status, ptr, ulong, uint, ptr, ptr)
device_info = _bind("clGetDeviceInfo", status, ptr, uint, size, ptr, ptr)
create_context = _bind("clCreateContext", ptr, ptr, uint, ptr, ptr, ptr, ptr)
create_queue = _bind("clCreateCommandQueue", ptr, ptr, ptr, ulong, ptr)
create_program = _bind("clCreateProgramWithSource", ptr, ptr, uint, ptr, ptr, ptr)
build_program = _bind("clBuildProgram", status, ptr, uint, ptr, c.c_char_p, ptr, ptr)
build_info = _bind("clGetProgramBuildInfo", status, ptr, ptr, uint, size, ptr, ptr)
create_kernel = _bind("clCreateKernel", ptr, ptr, c.c_char_p, ptr)
create_buffer = _bind("clCreateBuffer", ptr, ptr, ulong, size, ptr, ptr)
buffer_write = _bind("clEnqueueWriteBuffer", status, ptr, ptr, uint, size, size, ptr, uint, ptr, ptr)
buffer_read = _bind("clEnqueueReadBuffer", status, ptr, ptr, uint, size, size, ptr, uint, ptr, ptr)
kernel_arg = _bind("clSetKernelArg", status, ptr, uint, size, ptr)
enqueue = _bind("clEnqueueNDRangeKernel", status, ptr, ptr, uint, ptr, ptr, ptr, uint, ptr, ptr)
finish = _bind("clFinish", status, ptr)
release_buffer = _bind("clReleaseMemObject", status, ptr)
release_queue = _bind("clReleaseCommandQueue", status, ptr)
release_program = _bind("clReleaseProgram", status, ptr)
release_kernel = _bind("clReleaseKernel", status, ptr)
release_context = _bind("clReleaseContext", status, ptr)


def ck(code, operation="OpenCL"):
    if code != 0:
        raise RuntimeError(f"{operation} returned OpenCL status {code}")


def _info(device, key, text=True):
    length = size()
    ck(device_info(device, key, 0, None, c.byref(length)), "clGetDeviceInfo")
    buf = c.create_string_buffer(length.value)
    ck(device_info(device, key, length, buf, None), "clGetDeviceInfo")
    return buf.value.decode() if text else int.from_bytes(buf.raw, "little")


def _gpu():
    count = uint()
    ck(platforms(0, None, c.byref(count)), "clGetPlatformIDs")
    platform_ids = (ptr * count.value)()
    ck(platforms(count, platform_ids, None), "clGetPlatformIDs")
    candidates = []
    for platform_id in platform_ids:
        rc = devices(platform_id, 4, 0, None, c.byref(count))  # CL_DEVICE_TYPE_GPU
        if rc == -1:  # CL_DEVICE_NOT_FOUND
            continue
        ck(rc, "clGetDeviceIDs")
        device_ids = (ptr * count.value)()
        ck(devices(platform_id, 4, count, device_ids, None), "clGetDeviceIDs")
        for device_id in device_ids:
            if "cl_khr_fp64" in _info(device_id, 0x1030).split() and _info(device_id, 0x1032, False):
                candidates.append((_info(device_id, 0x102b), ptr(device_id)))
    if not candidates:
        raise RuntimeError("No OpenCL GPU advertises double-precision arithmetic.")
    # Prefer the benchmarked Arc device on multi-adapter systems.
    return next((d for name, d in candidates if "arc" in name.lower()), candidates[0][1])


class Device:
    """Own an in-order command queue and the context resources of one worker."""

    def __init__(self):
        self.dev = _gpu()
        self.buffers, self.programs, self.kernels = [], [], []
        error = status()
        self.ctx = create_context(None, 1, c.byref(self.dev), None, None, c.byref(error))
        ck(error.value, "clCreateContext")
        self.q = create_queue(self.ctx, self.dev, 0, c.byref(error))
        if error.value:
            release_context(self.ctx)
            ck(error.value, "clCreateCommandQueue")

    def info(self, key, text=True):
        return _info(self.dev, key, text)

    def program(self, source, flags=b"-cl-std=CL1.2"):
        strings = (c.c_char_p * 1)(source.encode())
        error = status()
        program = create_program(self.ctx, 1, strings, None, c.byref(error))
        ck(error.value, "clCreateProgramWithSource")
        self.programs.append(program)
        rc = build_program(program, 1, c.byref(self.dev), flags, None, None)
        if rc:
            length = size()
            ck(build_info(program, self.dev, 0x1183, 0, None, c.byref(length)), "build log length")
            log = c.create_string_buffer(length.value)
            ck(build_info(program, self.dev, 0x1183, length, log, None), "build log")
            raise RuntimeError(f"OpenCL build failed ({rc}): {log.value.decode(errors='replace')}")
        return program

    def kernel(self, program, name):
        error = status()
        kernel = create_kernel(program, name.encode(), c.byref(error))
        ck(error.value, name)
        self.kernels.append(kernel)
        return kernel

    def buf(self, nbytes, flags=1, host=None):
        error = status()
        buf = create_buffer(self.ctx, flags, int(nbytes), host, c.byref(error))
        ck(error.value, "clCreateBuffer")
        self.buffers.append(buf)
        return buf

    def write(self, buf, array):
        if not array.flags.c_contiguous:
            raise ValueError("An OpenCL write requires C-contiguous input.")
        ck(buffer_write(self.q, buf, 1, 0, array.nbytes, array.ctypes.data, 0, None, None),
           "clEnqueueWriteBuffer")

    def read(self, buf, array):
        if not array.flags.c_contiguous or not array.flags.writeable:
            raise ValueError("An OpenCL read requires a writable C-contiguous array.")
        ck(buffer_read(self.q, buf, 1, 0, array.nbytes, array.ctypes.data, 0, None, None),
           "clEnqueueReadBuffer")

    def run(self, kernel, arguments, dims, local=None):
        for i, argument in enumerate(arguments):
            ck(kernel_arg(kernel, i, c.sizeof(argument), c.byref(argument)), "clSetKernelArg")
        shape = (size * len(dims))(*dims)
        group = (size * len(dims))(*local) if local else None
        ck(enqueue(self.q, kernel, len(dims), None, shape, group, 0, None, None),
           "clEnqueueNDRangeKernel")

    def close(self):
        if not self.ctx:
            return
        finish(self.q)
        for buf in self.buffers:
            release_buffer(buf)
        for kernel in self.kernels:
            release_kernel(kernel)
        for program in self.programs:
            release_program(program)
        release_queue(self.q)
        release_context(self.ctx)
        self.buffers.clear()
        self.kernels.clear()
        self.programs.clear()
        self.q = self.ctx = None
