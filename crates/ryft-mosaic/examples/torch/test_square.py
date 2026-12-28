"""Check the PyTorch example on a CUDA device.

These tests need a GPU and a CUDA build of PyTorch, so CI does not run them. Run them by hand after changing the example
or the APIs that it uses. On Linux, set `PJRT_PLUGIN_CUDA_13_LIB` to the CUDA 13 PJRT plugin, make sure that PyTorch
loads the CUDA runtime version that the plugin expects, and run these commands from the repository root:

    cargo build --release -p ryft-mosaic --features xla,ryft-pjrt/cuda-13 --example ryft_torch
    export RYFT_TORCH_LIBRARY="$PWD/target/release/examples/libryft_torch.so"
    CUDA_VISIBLE_DEVICES=0 python crates/ryft-mosaic/examples/torch/test_square.py
"""

import unittest

import torch

from square import square


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class SquareTest(unittest.TestCase):
    def test_fresh_output(self):
        x = torch.arange(-256, 256, device="cuda", dtype=torch.float32)
        result = square(x)
        self.assertNotEqual(result.data_ptr(), x.data_ptr())
        torch.testing.assert_close(result, x.square(), rtol=0, atol=0)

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
        version = x._version
        self.assertIs(square(x, out=x), x)
        self.assertEqual(x._version, version + 1)
        torch.testing.assert_close(x, torch.full_like(x, 4.0), rtol=0, atol=0)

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
        for invalid, message in (
            (x.cpu(), "cuda:0"),
            (x.half(), "float32"),
            (x.view(2, 256), "contiguous"),
            (storage[::2], "contiguous"),
            (storage[4:516], "aligned"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex((ValueError, TypeError), message):
                    square(invalid)
                with self.assertRaisesRegex((ValueError, TypeError), message):
                    square(x, out=invalid)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            square(x, out=storage[64:576])


if __name__ == "__main__":
    unittest.main()
