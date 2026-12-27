"""Tree attention with a deeper projection pipeline and conditional rescaling of the forward sum."""

import jax
import jax.numpy as jnp
from jax import lax, pallas as pl
from jax.pallas import mosaic_gpu as gpu

from case import visit_width


ROWS = 128
WINDOW_TILES = 256
LAYOUT = gpu.Layout.TCGEN05_TMEM_NATIVE


def _tile(shape, swizzle=128):
    transforms = (gpu.TilingTransform((8, swizzle // 2)), gpu.SwizzleTransform(swizzle))
    return gpu.SMEM(shape, jnp.bfloat16, transforms=transforms)


def _tree(kind, invariant, streamed, statistics, ends, tiles, counts):
    """Each block visits all columns for one tile of output rows and one query head."""
    forward = kind == "forward"
    reverse = kind in ("dk", "dv")
    paired = kind in ("dq", "dk")
    tokens, heads, channels = (streamed if reverse else invariant)[0].shape
    groups = (invariant if reverse else streamed)[0].shape[1]
    members = heads // groups
    windows = counts.shape[1]
    if channels not in (256, 512) or tokens % ROWS or heads % groups:
        raise ValueError("Expected complete 128-token tiles with 256 or 512 channels and evenly grouped heads")
    if counts.shape[0] != tokens // ROWS or tiles.shape != (tokens // ROWS, windows * WINDOW_TILES):
        raise ValueError("The visit tables do not match the output tiles")

    # A 512-channel contraction leaves room for only 128 output columns alongside the invariant matrix,
    # projections and update. Each block computes the full scores for its slice of the result.
    width = visit_width(kind, channels)
    stages = 3 if channels == 256 else 2
    output_width = 256 if channels == 256 else 128
    staging_width = channels if paired else 256
    side = statistics if reverse else (ends,)
    scratch = dict(
        staging=_tile((ROWS, staging_width)) if paired or channels == 512 else None,
        inputs=tuple(_tile((stages * width, channels), width * 2) for _ in streamed),
        # Each TMA destination starts on a 128-byte boundary, including the 16-column gradient visits.
        columns=tuple(gpu.SMEM((stages, max(width, 32)), x.dtype) for x in side),
        load=gpu.Barrier(),
        ready=gpu.Barrier(num_arrivals=2 + len(side), num_barriers=stages),
        projected=gpu.Barrier(orders_tensor_core=True),
        accumulated=gpu.Barrier(orders_tensor_core=True),
        left=gpu.TMEM((ROWS, channels), jnp.bfloat16, packed=True),
        projections=tuple(gpu.TMEM((ROWS, width), jnp.float32) for _ in invariant),
        update=gpu.TMEM((ROWS, width), jnp.bfloat16, packed=True),
        total=gpu.TMEM((ROWS, output_width), jnp.float32),
    )

    def kernel(matrices, sources, rows, data, slots, sizes, output, *saved,
               staging, inputs, columns, load, ready, projected, accumulated, left, projections, update, total):
        block = lax.axis_index("tile")
        head = lax.axis_index("head")
        part = lax.axis_index("part")
        destination = pl.ds(pl.multiple_of(part * output_width, output_width), output_width)
        group = lax.div(head, jnp.int32(members))
        row_head, column_head = (group, head) if reverse else (head, group)
        row = pl.ds(block * ROWS, ROWS)

        # With one projection, the first two 64-row slots are free during setup and the final store.
        if staging is None:
            staging = inputs[0].at[:ROWS, :]

        def tile(x, slot):
            return x.at[pl.ds(pl.multiple_of(slot * width, 8), width), :]

        for start in range(0, channels, staging_width):
            if start:
                # Finish every warp's wait before reusing the staging buffer and both barriers.
                gpu.commit_smem()
            segment = slice(start, start + staging_width)
            gpu.copy_gmem_to_smem(matrices[0].at[row, row_head, segment], staging, load)
            gpu.barrier_wait(load)
            gpu.async_copy_smem_to_tmem(staging, left.at[:, segment])
            gpu.tcgen05_commit_arrive(projected)
            gpu.barrier_wait(projected)

        if paired:
            gpu.commit_smem()
            # The first matrix is now in tensor memory. Reuse its staging buffer for the second projection.
            gpu.copy_gmem_to_smem(matrices[1].at[row, row_head, :], staging, load)
            gpu.barrier_wait(load)

        row_layout = LAYOUT.reduce(1)
        if reverse:
            subtree_ends = gpu.load(rows[0].at[row], layout=row_layout, optimized=False)
        else:
            scalars = tuple(gpu.load(x.at[head, row], layout=row_layout, optimized=False) for x in rows)
        row_index = block * ROWS + gpu.broadcasted_iota(jnp.int32, (ROWS, width), 0, layout=LAYOUT)
        offsets = gpu.broadcasted_iota(jnp.int32, (ROWS, width), 1, layout=LAYOUT)

        # Keep the sum resident and rescale it a strip at a time to bound register usage.
        strips = tuple(slice(i, i + 64) for i in range(0, output_width, 64))
        for strip in strips:
            gpu.async_store_tmem(total.at[:, strip], gpu.layout_cast(jnp.zeros((ROWS, 64), jnp.float32), LAYOUT))
        gpu.commit_tmem()
        state = ()
        if forward:
            state = (gpu.layout_cast(jnp.full((ROWS,), jnp.finfo(jnp.float32).min), row_layout),
                     gpu.layout_cast(jnp.zeros((ROWS,), jnp.float32), row_layout))

        def visit_window(window, state):
            count = sizes[block, window].astype(jnp.int32)

            def start(index):
                first = window * WINDOW_TILES
                return (first + slots[block, first + index].astype(jnp.int32)) * width

            def prefetch(index):
                slot = index % stages
                segment = pl.ds(start(index), width)
                barrier = ready.at[slot]
                for source, dest in zip(sources, inputs):
                    gpu.copy_gmem_to_smem(source.at[segment, column_head, :], tile(dest, slot), barrier)
                for source, dest in zip(data, columns):
                    source = source.at[head, segment] if reverse else source.at[segment]
                    gpu.copy_gmem_to_smem(source, dest.at[slot, :width], barrier)

            for i in range(stages - 1):
                pl.when(count > i)(lambda: prefetch(jnp.int32(i)))

            def visit(index, state):
                slot = index % stages
                future = index + stages - 1
                pl.when(future < count)(lambda: prefetch(future))
                gpu.barrier_wait(ready.at[slot])
                a, b = (tile(x, slot) for x in inputs)
                gpu.tcgen05_mma(projections[0], left, a.transpose((1, 0)), accumulate=False)
                if paired:
                    gpu.tcgen05_mma(projections[1], staging, b.transpose((1, 0)), accumulate=False)
                gpu.tcgen05_commit_arrive(projected)

                values = tuple(gpu.load(x.at[slot, :width], layout=LAYOUT.reduce(0), optimized=False) for x in columns)
                # Finish the shared reads before TMA reuses the slot in the next iteration.
                gpu.commit_smem()
                col_index = start(index) + offsets
                if reverse:
                    query, key, limit = col_index, row_index, subtree_ends[:, None]
                else:
                    query, key, limit = row_index, col_index, values[0][None, :]
                allowed = (key <= query) & (query.astype(jnp.uint32) < limit)
                gpu.barrier_wait(projected)
                scores = gpu.async_load_tmem(projections[0], layout=LAYOUT)
                scores = jnp.where(allowed, scores, jnp.finfo(jnp.float32).min)
                if forward:
                    old, norm = state
                    maximum = jnp.maximum(old, jnp.max(scores, axis=1))
                    weights = jnp.where(allowed, jnp.exp(scores - maximum[:, None]), 0.0)
                    decay = jnp.exp(old - maximum)
                    state = (maximum, norm * decay + jnp.sum(weights, axis=1))

                    # A tensor memory transfer is collective. Skip it only for a unanimous warpgroup.
                    @pl.when(jnp.max((decay != 1.0).astype(jnp.int32)) != 0)
                    def rescale():
                        for strip in strips:
                            current = gpu.async_load_tmem(total.at[:, strip], layout=LAYOUT)
                            gpu.wait_load_tmem()
                            gpu.async_store_tmem(total.at[:, strip], current * decay[:, None])
                else:
                    maximum, norm, *projection = values if reverse else (x[:, None] for x in scalars)
                    weights = jnp.where(allowed, jnp.exp(scores - maximum) / norm, 0.0)
                    if paired:
                        product = gpu.async_load_tmem(projections[1], layout=LAYOUT)
                        weights = weights * (product - projection[0])

                gpu.wait_load_tmem()
                gpu.async_store_tmem(update, weights.astype(jnp.bfloat16))
                gpu.commit_tmem()
                # A fast warp can issue the next projection while another still waits for this update.
                # Separate barriers prevent the projection from toggling the parity of the update barrier.
                source = a if paired else b
                gpu.tcgen05_mma(total, update, source.at[:, destination], accumulated)
                gpu.barrier_wait(accumulated)
                return state

            return lax.fori_loop(0, count, visit, state)

        state = lax.fori_loop(0, windows, visit_window, state)
        if forward:
            maximum, norm = state

            @pl.when(part == 0)
            def save():
                gpu.store(saved[0].at[head, row], maximum, optimized=False)
                gpu.store(saved[1].at[head, row], norm, optimized=False)

        for strip in strips:
            value = gpu.async_load_tmem(total.at[:, strip], layout=LAYOUT)
            if forward:
                value = value / norm[:, None]
            target = staging.at[:, strip] if channels == 256 else output.at[row, head, destination].at[:, strip]
            gpu.store(target, value.astype(jnp.bfloat16), optimized=False)

        if channels == 256:
            gpu.commit_smem()
            gpu.copy_smem_to_gmem(staging, output.at[row, head, :])
            gpu.wait_smem_to_gmem(0)

    result = jax.ShapeDtypeStruct((tokens, heads, channels), jnp.bfloat16)
    saved = jax.ShapeDtypeStruct((heads, tokens), jnp.float32)
    run = gpu.kernel(
        kernel,
        kernel_name=f"tree_{kind}",
        grid=(tokens // ROWS, heads, channels // output_width),
        grid_names=("tile", "head", "part"),
        out_type=(result, saved, saved) if forward else result,
        scratch_types=scratch,
    )
    output = run(invariant, streamed, (ends,) if reverse else statistics, side, tiles, counts)
    if reverse:
        parts = output.reshape(tokens, groups, members, channels)
        return parts.astype(jnp.float32).sum(axis=2).astype(jnp.bfloat16)
    return output


def forward(q, k, v, ends, tiles, counts):
    return _tree("forward", (q,), (k, v), (), ends, tiles, counts)


def dq(q, k, v, dy, maxima, normalizers, projection, ends, tiles, counts):
    return _tree("dq", (q, dy), (k, v), (maxima, normalizers, projection), ends, tiles, counts)


def dk(q, k, v, dy, maxima, normalizers, projection, ends, tiles, counts):
    return _tree("dk", (k, v), (q, dy), (maxima, normalizers, projection), ends, tiles, counts)


def dv(q, k, dy, maxima, normalizers, ends, tiles, counts):
    return _tree("dv", (k,), (q, dy), (maxima, normalizers), ends, tiles, counts)
