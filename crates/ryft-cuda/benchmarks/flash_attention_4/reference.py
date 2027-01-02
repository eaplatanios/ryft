"""Generate the shared causal inputs or replay FlashAttention-4 on an existing case."""

import argparse
import os
import time
from importlib.metadata import version
from pathlib import Path

import torch


def generate(case, tokens):
    case.mkdir(parents=True, exist_ok=True)
    scale = 128**-0.25
    inputs = [("q", 32, scale), ("k", 8, scale), ("v", 8, 0.25), ("dy", 32, 0.25)]
    for seed, (name, heads, std) in enumerate(inputs, start=1):
        generator = torch.Generator("cuda").manual_seed(seed)
        values = torch.randn(tokens, heads, 128, generator=generator, device="cuda") * std
        with (case / f"{name}.bin").open("xb") as file:
            values.bfloat16().view(torch.uint8).cpu().numpy().tofile(file)


def benchmark(case, tokens):
    if version("flash-attn-4") != "4.0.0b45":
        raise RuntimeError("This comparison requires flash-attn-4==4.0.0b45")
    from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd

    print("flash-attn-4", version("flash-attn-4"), "torch", torch.__version__, flush=True)

    def load(name, heads):
        shape = torch.Size((1, tokens, heads, 128))
        data = torch.from_file(str(case / f"{name}.bin"), size=shape.numel(), dtype=torch.bfloat16)
        return data.view(shape).cuda()

    q, k, v, dy = load("q", 32), load("k", 8), load("v", 8), load("dy", 32)

    def joint():
        options = dict(softmax_scale=1.0, causal=True)
        o, lse, *_ = _flash_attn_fwd(q, k, v, return_lse=True, **options)
        dq, dk, dv = _flash_attn_bwd(q, k, v, o, dy, lse, deterministic=False, **options)
        return o, dq, dk, dv

    # Compile before capture. Keep all four outputs alive for the lifetime of the graph.
    joint()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = joint()

    deadline = time.perf_counter() + float(os.environ.get("WARM_UP", "1"))
    while time.perf_counter() < deadline:
        graph.replay()
        torch.cuda.synchronize()
    for _ in range(int(os.environ.get("CALLS", "48"))):
        graph.replay()
        torch.cuda.synchronize()

    for name, output in zip(("o", "dq", "dk", "dv"), outputs):
        width = 4 if name in ("dq", "o") else 1
        sample = torch.cat([output[0, :, :width], output[0, :, -width:]], dim=1)
        sample.contiguous().view(torch.uint8).cpu().numpy().tofile(case / f"flash-{name}.bin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="create inputs and exit")
    args = parser.parse_args()
    case = Path(os.environ["CASE"])
    if case.name not in {f"m4-c128-h32-{n}" for n in (2048, 8192, 32768)}:
        parser.error("expected CASE=m4-c128-h32-{2048,8192,32768}")
    (generate if args.generate else benchmark)(case, int(case.name.split("-")[-1]))
