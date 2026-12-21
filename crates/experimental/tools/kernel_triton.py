"""Independent Triton kernels and the CUDA PyTorch matrix product control."""

from time import perf_counter_ns as clock

import torch
import triton
import triton.language as tl


@triton.jit
def product(left, right, output, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    cols = tl.program_id(1) * 32 + tl.arange(0, 32)
    acc = tl.full((32, 32), 0.0, tl.float32)
    for start in range(0, K, 32):
        depth = start + tl.arange(0, 32)
        a = tl.load(left + rows[:, None] * K + depth[None, :],
                    (rows[:, None] < M) & (depth[None, :] < K), 0.0)
        b = tl.load(right + depth[:, None] * N + cols[None, :],
                    (depth[:, None] < K) & (cols[None, :] < N), 0.0)
        acc = tl.dot(a, b, acc=acc, input_precision="ieee")
    tl.store(output + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def routed(vector, weights, routes, output):
    route = tl.program_id(0)
    base = tl.load(routes + route).to(tl.int32) * 1024
    r = tl.arange(0, 32)
    x = tl.load(vector + r)
    w = tl.load(weights + base + r[:, None] * 32 + r[None, :])
    tl.store(output + route * 32 + r, tl.sum(w * x[None, :], axis=1))


@triton.jit
def attention(queries, keys, values, table, lengths, output, HEADS: tl.constexpr, PAGES: tl.constexpr,
              SLOTS: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    channels, tokens = tl.arange(0, 128), tl.arange(0, 16)
    index = (row * HEADS + head) * 128 + channels
    query = tl.load(queries + index).to(tl.float32)
    length = tl.load(lengths + row).to(tl.int32)
    maximum = tl.full((), -3.4028234663852886e38, tl.float32)
    norm = tl.full((), 0.0, tl.float32)
    acc = tl.full((128,), 0.0, tl.float32)
    for slot in tl.static_range(SLOTS):
        page = tl.load(table + row * SLOTS + slot).to(tl.int32)
        tile = ((head // 4 * PAGES + page) * 16 + tokens[:, None]) * 128 + channels[None, :]
        live = slot * 16 + tokens < length
        key = tl.load(keys + tile).to(tl.float32)
        value = tl.load(values + tile, live[:, None], 0.0).to(tl.float32)
        scores = tl.sum(key * query[None, :], axis=1) * 0.08838834764831845
        scores = tl.where(live, scores, -3.4028234663852886e38)
        next_max = tl.maximum(maximum, tl.max(scores, axis=0))
        scale = tl.exp(maximum - next_max)
        weights = tl.where(live, tl.exp(scores - next_max), 0.0)
        norm = norm * scale + tl.sum(weights, axis=0)
        rounded = weights.to(tl.bfloat16).to(tl.float32)
        acc = acc * scale + tl.sum(rounded[:, None] * value, axis=0)
        maximum = next_max
    tl.store(output + index, (acc / tl.maximum(norm, 1.0)).to(tl.bfloat16))


TYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "U32": torch.uint32}


def environment():
    torch.set_float32_matmul_precision("highest")
    return dict(torch=torch.__version__, triton=triton.__version__, device=torch.cuda.get_device_name())


def decode(array):
    return torch.frombuffer(bytearray.fromhex(array["hex"]), dtype=TYPES[array["dtype"]]).reshape(array["shape"])


def upload(host):
    result = [a.cuda(non_blocking=True) for a in host]
    torch.cuda.synchronize()
    return result


def read(array):
    return array.view(torch.uint8).cpu().numpy().tobytes()


def marker(size):
    if len(read(torch.zeros(size, dtype=torch.uint8).cuda())) != size:
        raise ValueError("trace marker size")


def autotune(records):
    """Exercise Triton's own search and reuse on both product shapes outside the timed comparison."""
    configs = [triton.Config({}, num_warps=w, num_stages=1) for w in (4, 8)]
    tuned = triton.autotune(configs=configs, key=["M", "K", "N"])(product)
    for name in ("product", "tail", "product", "tail"):
        data = records[name]["data"]
        left, right = upload([decode(a) for a in data["inputs"]])
        m, k = left.shape
        n = right.shape[1]
        output = torch.empty((m, n), dtype=left.dtype, device="cuda")
        tuned[(triton.cdiv(m, 32), triton.cdiv(n, 32))](left, right, output, m, k, n)
        if read(output) != bytes.fromhex(data["expected"]["hex"]):
            raise ValueError("autotuned product differs")
        print(name, tuned.best_config)


def prepare(name, variant, inputs, expected):
    shape = tuple(expected["shape"])
    dtype = TYPES[expected["dtype"]]
    if variant == "ordinary":
        def vendor(args):
            result = torch.mm(*args)
            torch.cuda.synchronize()
            return result

        return vendor, dict(compile_ns=None, artifact=None, reload_ns=None, workspace=None)
    if name in ("product", "tail"):
        grid = tuple(triton.cdiv(n, 32) for n in shape)
        kernel, constants = product, (shape[0], inputs[0].shape[1], shape[1])
    elif name == "routed":
        grid, kernel, constants = (shape[0],), routed, ()
    else:
        grid, kernel, constants = shape[:2], attention, (shape[1], inputs[1].shape[1], inputs[3].shape[2])
    options = dict(num_warps=4 if variant == "default" else 8, num_stages=1)
    output = torch.empty(shape, dtype=dtype, device="cuda")
    start = clock()
    compiled = kernel.warmup(*inputs, output, *constants, grid=grid, **options)
    elapsed = clock() - start

    def call(args):
        result = torch.empty(shape, dtype=dtype, device="cuda")
        kernel[grid](*args, result, *constants, **options)
        torch.cuda.synchronize()
        return result

    return call, dict(compile_ns=elapsed, artifact=len(compiled.asm["cubin"]), reload_ns=None,
                      workspace=compiled.metadata.shared, grid=grid, **options)
