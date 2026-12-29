// Each warp reads one 32 × 32 tile of a contiguous [1, M, N] matrix. Launch (ceil(N / 128), M / 32, 1)
// blocks of 128 threads. Both dimensions must be positive multiples of 32.
//
// Each thread keeps four rows of eight values in registers. Four neighboring threads span a row block,
// while eight threads at stride four span a column block. For the transpose each thread writes its four
// consecutive row values together, so both orientations can be packed directly from registers.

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
using Column = Group<unsigned short, 2>;

template<typename Input>
__device__ void pack(
    const Group<Input, 8>* __restrict__ input,
    Row* __restrict__ elements,
    Byte* __restrict__ scales,
    Column* __restrict__ transposed_elements,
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

        #pragma unroll
        for (unsigned k = 0; k < 2; ++k) {
            const unsigned code = (codes >> (16 * k)) & 0xff;
            if (y == j + k) column_code = code;
            const float factor = reciprocal(code);
            Column packed;
            #pragma unroll
            for (unsigned i = 0; i < 4; i += 2) {
                const float2 pair = {values[i][j + k] * factor, values[i + 1][j + k] * factor};
                packed.values[i / 2] = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
            }
            transposed_elements[(column + j + k) * (rows / 4) + row / 4] = packed;
        }
    }
    transposed_scales[(column + y) * (rows / 32) + row / 32] = Byte(column_code);
}

} // namespace

extern "C" __global__ void ryft_mxfp8_pair(
    const Group<float, 8>* input, Row* elements, Byte* scales, Column* transposed_elements,
    Byte* transposed_scales, unsigned rows, unsigned columns, unsigned round_up
) {
    pack(input, elements, scales, transposed_elements, transposed_scales, rows, columns, round_up);
}

extern "C" __global__ void ryft_mxfp8_pair_bf16(
    const Group<__nv_bfloat16, 8>* input, Row* elements, Byte* scales, Column* transposed_elements,
    Byte* transposed_scales, unsigned rows, unsigned columns, unsigned round_up
) {
    pack(input, elements, scales, transposed_elements, transposed_scales, rows, columns, round_up);
}
