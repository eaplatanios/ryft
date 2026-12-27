"""Exercise the PyTorch example with one compatible GPU visible and RYFT_TORCH_LIBRARY set."""

import unittest
import weakref
from unittest.mock import patch

import torch

from square import square


class SquareTest(unittest.TestCase):
    def test_invalid_input(self):
        with self.assertRaisesRegex(TypeError, "torch.Tensor"):
            square([0.0] * 512)
        with self.assertRaisesRegex(ValueError, "cuda:0"):
            square(torch.zeros(512, device="cpu"))


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class CudaSquareTest(unittest.TestCase):
    def test_fresh_output(self):
        x = torch.arange(-256, 256, device="cuda", dtype=torch.float32)
        expected = x.square()
        version = x._version
        result = square(x)
        self.assertNotEqual(result.data_ptr(), x.data_ptr())
        self.assertEqual(x._version, version)
        reference = weakref.ref(x)
        del x
        self.assertIsNone(reference())
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_disjoint_views(self):
        storage = torch.arange(1152, device="cuda", dtype=torch.float32)
        x, out = storage[64:576], storage[576:1088]
        expected = storage.clone()
        expected[576:1088] = x.square()
        version = out._version
        self.assertIs(square(x, out=out), out)
        self.assertEqual(out._version, version + 1)
        torch.testing.assert_close(storage, expected, rtol=0, atol=0)

    def test_in_place(self):
        x = torch.full((512,), 2.0, device="cuda")
        for out in (x, x.view_as(x), torch.from_dlpack(x)):
            expected = x.square()
            versions = x._version, out._version
            self.assertIs(square(x, out=out), out)
            self.assertEqual((x._version, out._version), tuple(v + 1 for v in versions))
            torch.testing.assert_close(x, expected, rtol=0, atol=0)

    def test_stream_ordering(self):
        for stream in (torch.cuda.default_stream(), torch.cuda.Stream()):
            with self.subTest(stream=stream), torch.cuda.stream(stream):
                x = torch.empty(512, device="cuda")
                out = torch.empty_like(x)
                for value in (2.0, 3.0, 4.0):
                    # Delay the producer and the last use of the output without blocking the host.
                    torch.cuda._sleep(5_000_000)
                    x.fill_(value)
                    out.fill_(-1)
                    result = square(x, out=out)
                    torch.testing.assert_close(result, torch.full_like(x, value**2), rtol=0, atol=0)

    def test_invalid_buffers(self):
        storage = torch.ones(1024, device="cuda")
        x = storage[:512]
        truncated = torch.empty_like(x)
        truncated.untyped_storage().resize_(0)
        for invalid, message in (
            (x.cpu(), "cuda:0"),
            (x.half(), "float32"),
            (x.view(2, 256), "contiguous"),
            (storage[::2], "contiguous"),
            (storage[4:516], "aligned"),
            (truncated, "storage"),
            (torch._neg_view(x), "negative"),
            (x.detach().requires_grad_(), "differentiation"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex((ValueError, TypeError), message):
                    square(invalid)
                with self.assertRaisesRegex((ValueError, TypeError), message):
                    square(x, out=invalid)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            square(x, out=storage[64:576])
        with torch.inference_mode():
            out = torch.empty_like(x)
        with self.assertRaisesRegex(ValueError, "inference"):
            square(x, out=out)
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(x, torch.ones_like(x))
            with self.assertRaisesRegex(ValueError, "differentiation"):
                square(dual)

    def test_native_failure(self):
        def fail(source, destination, elements, device, error, capacity):
            error.value = b"execution failed"
            return 1

        def interrupt(*args):
            raise KeyboardInterrupt("interrupted")

        x = torch.ones(512, device="cuda")
        for kernel, error, message in (
            (fail, RuntimeError, "execution failed"),
            (interrupt, KeyboardInterrupt, "interrupted"),
        ):
            version = x._version
            with patch("square._kernel", return_value=kernel), patch("torch.cuda.synchronize") as synchronize:
                with self.assertRaisesRegex(error, message):
                    square(x, out=x)
                synchronize.assert_called_once_with(x.device)
            self.assertEqual(x._version, version + 1)
        torch.testing.assert_close(square(x), x)


if __name__ == "__main__":
    unittest.main()
