"""Handwritten Pallas implementations of the comparison workloads on the JAX Triton backend."""

from time import perf_counter_ns as clock

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental import serialize_executable
from jax.experimental.pallas import triton as pt


def product(left, right, output):
    """Mask each tail independently and accumulate full precision products."""
    rows = pl.program_id(0) * 32 + jnp.arange(32)
    cols = pl.program_id(1) * 32 + jnp.arange(32)
    acc = jnp.zeros((32, 32), jnp.float32)
    for start in range(0, left.shape[1], 32):
        depth = start + jnp.arange(32)
        a = pt.load(left.at[rows[:, None], depth[None, :]],
                    mask=(rows[:, None] < left.shape[0]) & (depth[None, :] < left.shape[1]), other=0.0)
        b = pt.load(right.at[depth[:, None], cols[None, :]],
                    mask=(depth[:, None] < right.shape[0]) & (cols[None, :] < right.shape[1]), other=0.0)
        acc += pt.dot(a, b, allow_tf32=False)
    pt.store(output.at[rows[:, None], cols[None, :]], acc,
             mask=(rows[:, None] < left.shape[0]) & (cols[None, :] < right.shape[1]))


def routed(vector, weights, routes, output):
    route = pl.program_id(0)
    expert = routes[route].astype(jnp.int32)
    output[route, :] = jnp.sum(weights[expert, :, :] * vector[0, :][None, :], axis=1)


def attention(queries, keys, values, table, lengths, output):
    """One worker per head. The online update rounds only the weights used by the value product."""
    row, head = pl.program_id(0), pl.program_id(1)
    query = queries[row, head, :].astype(jnp.float32)
    length = lengths[row, 0].astype(jnp.int32)
    lowest = jnp.finfo(jnp.float32).min
    maximum = jnp.float32(lowest)
    norm = jnp.float32(0)
    acc = jnp.zeros(128, jnp.float32)
    for slot in range(table.shape[2]):
        page = table[row, 0, slot].astype(jnp.int32)
        live = slot * 16 + jnp.arange(16) < length
        key = keys[head // 4, page, :, :].astype(jnp.float32)
        value = values[head // 4, page, :, :].astype(jnp.float32)
        scores = jnp.sum(key * query[None, :], axis=1) * (128 ** -0.5)
        scores = jnp.where(live, scores, lowest)
        next_max = jnp.maximum(maximum, jnp.max(scores))
        scale = jnp.exp(maximum - next_max)
        weights = jnp.where(live, jnp.exp(scores - next_max), 0.0)
        norm = norm * scale + jnp.sum(weights)
        rounded = weights.astype(jnp.bfloat16).astype(jnp.float32)
        acc = acc * scale + jnp.sum(jnp.where(live[:, None], value, 0.0) * rounded[:, None], axis=0)
        maximum = next_max
    output[row, head, :] = (acc / jnp.maximum(norm, 1.0)).astype(jnp.bfloat16)


TYPES = {"BF16": jnp.bfloat16, "F32": jnp.float32, "U32": jnp.uint32}


def environment():
    jax.config.update("jax_enable_compilation_cache", False)
    device = jax.devices("gpu")[0]
    return dict(jax=jax.__version__, numpy=np.__version__, device=device.device_kind)


def decode(array):
    return np.frombuffer(bytes.fromhex(array["hex"]), TYPES[array["dtype"]]).reshape(array["shape"])


def upload(host):
    return jax.block_until_ready([jax.device_put(a, may_alias=False) for a in host])


def read(array):
    return np.asarray(array).tobytes()


def marker(size):
    if len(read(jax.device_put(np.zeros(size // 4, np.uint32), may_alias=False))) != size:
        raise ValueError("trace marker size")


def prepare(name, variant, inputs, expected):
    start = clock()
    shape = tuple(expected["shape"])
    if name in ("product", "tail"):
        kernel, grid = product, tuple((n + 31) // 32 for n in shape)
    elif name == "routed":
        kernel, grid = routed, (shape[0],)
    else:
        kernel, grid = attention, shape[:2]
    params = pt.CompilerParams(num_warps=4 if variant == "default" else 8, num_stages=1)
    fn = pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct(shape, TYPES[expected["dtype"]]),
                        grid=grid, compiler_params=params)
    executable = jax.jit(fn).lower(*inputs).compile()
    elapsed = clock() - start
    memory = executable.memory_analysis()
    start = clock()
    payload, in_tree, out_tree = serialize_executable.serialize(executable)
    executable = serialize_executable.deserialize_and_load(payload, in_tree, out_tree)
    report = dict(compile_ns=elapsed, workspace=memory.temp_size_in_bytes,
                  artifact=len(payload), reload_ns=clock() - start, grid=grid)
    return lambda args: executable(*args).block_until_ready(), report
