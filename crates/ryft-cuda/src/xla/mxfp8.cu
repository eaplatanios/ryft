// Each warp reads one 32 × 32 tile of a contiguous [1, M, N] matrix. Launch (ceil(N / 128), M / 32, 1)
// blocks of 128 threads. Both dimensions must be positive multiples of 32.
//
// Each thread keeps four rows of eight values in registers. Four neighboring threads span a row block,
// while eight threads at stride four span a column block. Both encodings keep input row order.
// Complete BF16 tiles use the separate kernel at the end of this file.

#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace {

using Byte = unsigned char;

// F32 and E8M0 use the same exponent bias. Subtracting the largest E4M3 exponent maps the block maximum
// into [256, 512). Adding 0x1fffff carries into the exponent exactly when the significand exceeds 1.75,
// so RoundUp doubles the scale only when the resulting magnitude would exceed 448.
__device__ unsigned scale(unsigned magnitude, unsigned round_up) {
    const unsigned exponent = (magnitude + (round_up ? 0x1fffff : 0)) >> 23;
    return magnitude >= 0x7f800000 ? 254 : max(9u, exponent) - 8;
}

// Only a block containing infinity uses the largest scale. Its reciprocal is the subnormal value 2^-127.
__device__ float reciprocal(unsigned code) {
    return __uint_as_float(max(0x00400000u, (254 - code) << 23));
}

// Input groups start at 16-byte boundaries. Each output group is one aligned four- or eight-byte store.
template<typename T, unsigned Count>
struct alignas(sizeof(T) * Count < 16 ? sizeof(T) * Count : 16) Group {
    T values[Count];
};

using Row = Group<unsigned short, 4>;

template<typename Input>
__device__ void pack(
    const Group<Input, 8>* __restrict__ input,
    Row* __restrict__ elements,
    Byte* __restrict__ scales,
    Row* __restrict__ column_elements,
    Byte* __restrict__ transposed_scales,
    unsigned rows,
    unsigned columns,
    unsigned round_up
) {
    const unsigned x = threadIdx.x % 4;
    const unsigned y = (threadIdx.x % 32) / 4;
    const size_t row = blockIdx.y * 32 + y * 4;
    const size_t column = blockIdx.x * 128 + (threadIdx.x / 32) * 32 + x * 8;
    if (column >= columns) return;

    float values[4][8];
    unsigned row_code = 0;
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const size_t index = (row + i) * (columns / 8) + column / 8;
        const auto group = input[index];
        unsigned maximum = 0;
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            values[i][j] = group.values[j];
            maximum = max(maximum, __float_as_uint(values[i][j]) & 0x7fffffff);
        }
        #pragma unroll
        for (unsigned step = 1; step < 4; step *= 2) {
            maximum = max(maximum, __shfl_xor_sync(0xffffffff, maximum, step));
        }

        const unsigned code = scale(maximum, round_up);
        if (x == i) row_code = code;
        const float factor = reciprocal(code);
        Row packed;
        #pragma unroll
        for (unsigned j = 0; j < 8; j += 2) {
            const float2 pair = {values[i][j] * factor, values[i][j + 1] * factor};
            packed.values[j / 2] = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
        }
        elements[index] = packed;
    }

    // All four warps compute a scale for each row. Combine adjacent bytes into one aligned store per row.
    // The width check ensures that no warp returned early and every scale row is four-byte aligned.
    if (columns % 128 == 0) {
        using RowScales = Group<Byte, 4>;
        __shared__ RowScales row_scales[32];
        const unsigned lane = threadIdx.x % 32;
        row_scales[lane].values[threadIdx.x / 32] = Byte(row_code);
        __syncthreads();

        if (threadIdx.x < 32) {
            reinterpret_cast<RowScales*>(scales)[(row + x) * (columns / 128) + column / 128] = row_scales[lane];
        }
    } else {
        scales[(row + x) * (columns / 32) + column / 32] = Byte(row_code);
    }

    // Both scale rules are monotone in the magnitude. Reduce the scale codes of two adjacent
    // columns in one shuffle per step, keeping one code in each half of the word.
    Row encoded[4];
    unsigned column_code = 0;
    #pragma unroll
    for (unsigned j = 0; j < 8; j += 2) {
        unsigned codes = 0;
        #pragma unroll
        for (unsigned k = 0; k < 2; ++k) {
            unsigned maximum = 0;
            #pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                maximum = max(maximum, __float_as_uint(values[i][j + k]) & 0x7fffffff);
            }
            codes |= scale(maximum, round_up) << (16 * k);
        }
        #pragma unroll
        for (unsigned step = 4; step < 32; step *= 2) {
            codes = __vimax3_u16x2(codes, __shfl_xor_sync(0xffffffff, codes, step), 0);
        }

        const unsigned left = codes & 0xff;
        const unsigned right = (codes >> 16) & 0xff;
        if (y == j) column_code = left;
        if (y == j + 1) column_code = right;
        const float x0 = reciprocal(left);
        const float x1 = reciprocal(right);
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const float2 pair = {values[i][j] * x0, values[i][j + 1] * x1};
            encoded[i].values[j / 2] = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        column_elements[(row + i) * (columns / 8) + column / 8] = encoded[i];
    }
    transposed_scales[(column + y) * (rows / 32) + row / 32] = Byte(column_code);
}

} // namespace

extern "C" __global__ void ryft_mxfp8_matrix_pair(
    const Group<float, 8>* input, Row* elements, Byte* scales, Row* column_elements,
    Byte* transposed_scales, unsigned rows, unsigned columns, unsigned round_up
) {
    pack(input, elements, scales, column_elements, transposed_scales, rows, columns, round_up);
}

extern "C" __global__ void ryft_mxfp8_matrix_pair_bf16(
    const Group<__nv_bfloat16, 8>* input, Row* elements, Byte* scales, Row* column_elements,
    Byte* transposed_scales, unsigned rows, unsigned columns, unsigned round_up
) {
    pack(input, elements, scales, column_elements, transposed_scales, rows, columns, round_up);
}

// Each subgroup has four local maxima per lane. Transfer the two maxima whose low
// index bit belongs to the peer, then exchange the remaining high bit. Each lane
// now owns the reduced pair indexed by its two subgroup bits.
template<unsigned Step>
__device__ __forceinline__ unsigned exchange(unsigned even, unsigned odd, unsigned lane) {
    const bool upper = (lane & Step) != 0;
    const unsigned peer = __shfl_xor_sync(0xffffffff, upper ? even : odd, Step);
    return __vimax3_u16x2(upper ? odd : even, peer, 0);
}

template<unsigned Step>
__device__ __forceinline__ unsigned reduce_four(const unsigned (&pairs)[4], unsigned lane) {
    const unsigned lo = exchange<Step>(pairs[0], pairs[1], lane);
    const unsigned hi = exchange<Step>(pairs[2], pairs[3], lane);
    return exchange<2 * Step>(lo, hi, lane);
}

// A 4 x 4 grid of warps owns both complete scale tiles. Each warp consumes a 32 x 32 square.
// The two arrays of element codes stay in input order. Shared memory collects only scales.

// A power-of-two rescaling of BF16 preserves every significant bit in the E4M3 range.
// The least nonzero E4M3 magnitude is 2^-9. Any value rounded into BF16 subnormal range
// lies strictly below half of that. Preserve the sign of zeros and saturate like the F32 path.
__device__ __forceinline__ unsigned short pack_pair(unsigned values, unsigned factors) {
    unsigned scaled;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(scaled) : "r"(values), "r"(factors));
    unsigned short result;
    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(result) : "r"(scaled));
    return result;
}

extern "C" __global__ void ryft_mxfp8_tiles_bf16(
    const Group<unsigned, 4>* __restrict__ input,
    Row* __restrict__ elements,
    Group<Group<Byte, 4>, 4>* __restrict__ row_scales,
    Row* __restrict__ column_elements,
    Group<Group<Byte, 4>, 4>* __restrict__ column_scales,
    unsigned rows,
    unsigned columns,
    unsigned round_up
) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned x = lane % 4;
    const unsigned y = lane / 4;
    const unsigned warp_row = threadIdx.x / 128;
    const unsigned warp_col = threadIdx.x / 32 % 4;
    const size_t row = size_t(blockIdx.y) * 128 + warp_row * 32 + y * 4;
    const size_t column = size_t(blockIdx.x) * 128 + warp_col * 32 + x * 8;
    const size_t stride = columns / 8;
    const size_t first = row * stride + column / 8;

    // Keep adjacent BF16 magnitudes in the halves of each word. Their unsigned order, after masking
    // sign bits, is the order of their exact F32 expansions including non-finite inputs.
    Group<unsigned, 4> values[4];
    unsigned row_pairs[4] = {};
    unsigned column_pairs[4] = {};
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        values[i] = input[first + i * stride];
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned pair = values[i].values[j] & 0x7fff7fff;
            row_pairs[i] = __vimax3_u16x2(row_pairs[i], pair, 0);
            column_pairs[j] = __vimax3_u16x2(column_pairs[j], pair, 0);
        }
    }

    const unsigned row_max = reduce_four<1>(row_pairs, lane);
    const unsigned row_code = scale(max(row_max >> 16, row_max & 65535u) << 16, round_up);
    const float factor = reciprocal(row_code);

    // Rows 2j and 2j+1 of the lane grid own complementary halves of column pair j.
    // Each owner publishes one scale byte at the original swizzled address.
    const unsigned half_max = reduce_four<8>(column_pairs, lane);
    const unsigned both = __vimax3_u16x2(half_max, __shfl_xor_sync(0xffffffff, half_max, 4), 0);
    const unsigned a = scale(both << 16, round_up);
    const unsigned b = scale(both & 0xffff0000u, round_up);
    const unsigned column_code = y & 1 ? b : a;
    const unsigned factors = (__float_as_uint(reciprocal(a)) >> 16) | __float_as_uint(reciprocal(b));

    unsigned column_factors[4];
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        column_factors[j] = __shfl_sync(0xffffffff, factors, x + 8 * j);
    }
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const float f = __shfl_sync(0xffffffff, factor, i, 4);
        const unsigned row_factors = (__float_as_uint(f) >> 16) | __float_as_uint(f);
        Row horizontal, vertical;
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned v = values[i].values[j];
            horizontal.values[j] = pack_pair(v, row_factors);
            vertical.values[j] = pack_pair(v, column_factors[j]);
        }
        elements[first + i * stride] = horizontal;
        column_elements[first + i * stride] = vertical;
    }

    // Each warp supplies one byte per row for its block of 32 contracted values. Store four quarters
    // as consecutive words in each thread. The column product exchanges the two grid coordinates.
    using Quad = Group<Byte, 4>;
    __shared__ Quad scales[2][4][32];
    scales[0][warp_row][lane].values[warp_col] = Byte(row_code);
    scales[1][warp_col][x * 8 + y].values[warp_row] = Byte(column_code);
    __syncthreads();
    if (threadIdx.x < 64) {
        const unsigned orientation = threadIdx.x / 32;
        Group<Quad, 4> words;
        #pragma unroll
        for (unsigned q = 0; q < 4; ++q) {
            words.values[q] = scales[orientation][q][lane];
        }
        if (orientation == 0) {
            const size_t tile = size_t(blockIdx.y) * (columns / 128) + blockIdx.x;
            row_scales[tile * 32 + lane] = words;
        } else {
            const size_t tile = size_t(blockIdx.x) * (rows / 128) + blockIdx.y;
            column_scales[tile * 32 + lane] = words;
        }
    }
}
