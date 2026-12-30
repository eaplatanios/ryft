"""Call the Ryft square kernel on tensors owned by PyTorch.

Expose one compatible GPU with `CUDA_VISIBLE_DEVICES` and set `RYFT_TORCH_LIBRARY` to the path to `libryft_torch.so`.
The commands at the top of `test_square.py` build that library and run the example.
"""

import ctypes
import os
from functools import cache

import torch


@cache
def _kernel():
    kernel = ctypes.CDLL(os.environ["RYFT_TORCH_LIBRARY"]).ryft_square
    kernel.argtypes = (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_size_t,
    )
    kernel.restype = ctypes.c_int32
    return kernel


def _pointer(tensor, name):
    if type(tensor) is not torch.Tensor or tensor.dtype != torch.float32:
        raise TypeError(f"{name} must be a float32 torch.Tensor")
    if tensor.device != torch.device("cuda", 0):
        raise ValueError(f"{name} must be on cuda:0")
    if tensor.is_nested or tensor.layout != torch.strided or tensor.shape != (512,) or not tensor.is_contiguous():
        raise ValueError(f"{name} must be a contiguous vector of 512 elements")
    if tensor.is_neg() or tensor.is_conj():
        raise ValueError(f"{name} cannot be a negative or conjugate view")
    if tensor.requires_grad or torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None:
        raise ValueError(f"{name} cannot participate in automatic differentiation")
    if (tensor.storage_offset() + tensor.numel()) * tensor.element_size() > tensor.untyped_storage().nbytes():
        raise ValueError(f"{name} extends beyond its storage")

    pointer = tensor.data_ptr()
    if not pointer or pointer % 256:
        raise ValueError(f"{name} must have a non-null, 256-byte aligned data pointer")
    return pointer


def square(x: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """Square a contiguous float32 CUDA vector of length 512, optionally in place with `out=x`.

    Both tensors must be ready for use on the current PyTorch stream. If another stream produced either
    tensor, wait for it on the current stream before calling this function. Keep exclusive access to the
    storage until the call returns. The native call waits for completion, so PyTorch can then reuse the
    storage on the original allocation stream.
    """
    source = _pointer(x, "x")
    if torch.cuda.device_count() != 1 or torch.cuda.is_current_stream_capturing():
        raise RuntimeError("square requires a single visible GPU and execution outside CUDA graph capture")

    supplied = out is not None
    if not supplied:
        out = torch.empty_like(x)
    destination = _pointer(out, "out")
    if 0 < abs(destination - source) < x.numel() * x.element_size():
        raise ValueError("x and out must be disjoint or coincide exactly")
    in_place = source == destination
    if not torch.is_inference_mode_enabled() and (out.is_inference() or (in_place and x.is_inference())):
        raise ValueError("cannot write an inference tensor outside inference mode")

    kernel = _kernel()
    error = ctypes.create_string_buffer(1024)

    # The CUDA 13 PJRT plugin rejects foreign streams. Wait for producers and any earlier uses of
    # recycled output storage before handing the pointers to PJRT.
    torch.cuda.current_stream(x.device).synchronize()

    # Distinct tensors at the same address can have independent version counters. Even a failed native
    # call may have written to the output, so mark each affected counter once when the borrow ends.
    version = x._version if in_place and not x.is_inference() else None
    try:
        status = kernel(source, destination, x.numel(), x.device.index, error, len(error))
        if status:
            raise RuntimeError(error.value.decode("utf-8", errors="replace"))
    except BaseException:
        # Native failures and interrupts delivered as ctypes returns can leave work on PJRT's streams.
        torch.cuda.synchronize(x.device)
        raise
    finally:
        if supplied:
            torch.autograd.graph.increment_version(out)
            if version is not None and x._version == version:
                torch.autograd.graph.increment_version(x)
    return out
