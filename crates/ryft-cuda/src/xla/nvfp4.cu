// Standard NVFP4 encoding of contiguous [1, M, N] matrices, with M and N positive multiples of 16.
// Launch (ceil(N / 128), M / 16, 1) blocks of 256 threads for packing one orientation and 128 for
// partial maxima and for packing both orientations. Each lane that packs one orientation encodes
// four columns of two adjacent rows, low coordinate first. The square tiles of the combined-scale
// recipe use the same launch.
// The entry points of the combined-scale recipe at the end of the file describe their own launches.

namespace {

using Byte = unsigned char;
using Counter = unsigned long long;

enum class Blocks { Rows, Columns, Tiles };

// ThreeFry-2x32 with the same key, counter and word order as Ryft's random_uniform([1, M, N]).
// The first even dimension is M, so one invocation produces both rows at a single column.
// Consecutive invocations use counters `stride` apart.
template<unsigned Count>
__device__ __forceinline__ void threefry(Counter key, Counter counter, Counter stride, uint2 (&words)[Count]) {
    const unsigned keys[] = {unsigned(key), unsigned(key >> 32), unsigned(key) ^ unsigned(key >> 32) ^ 0x1bd11bda};
    constexpr unsigned rotations[] = {13, 15, 26, 6, 17, 29, 16, 24};

    // Execute each round for every invocation before proceeding to the next round.
    #pragma unroll
    for (unsigned i = 0; i < Count; ++i) {
        const Counter value = counter + i * stride;
        words[i] = {unsigned(value) + keys[0], unsigned(value >> 32) + keys[1]};
    }
    #pragma unroll
    for (int block = 0; block < 5; ++block) {
        #pragma unroll
        for (int round = 0; round < 4; ++round) {
            const unsigned rotation = rotations[(block % 2) * 4 + round];
            #pragma unroll
            for (unsigned i = 0; i < Count; ++i) {
                unsigned y = words[i].y;
                words[i].x += y;
                words[i].y = __funnelshift_l(y, y, rotation) ^ words[i].x;
            }
        }
        #pragma unroll
        for (unsigned i = 0; i < Count; ++i) {
            words[i].x += keys[(block + 1) % 3];
            words[i].y += keys[(block + 2) % 3] + block + 1;
        }
    }
}

// A divisor with its correctly rounded reciprocal.
struct Divisor {
    float value, reciprocal;
};

// Correctly rounded quotient. One correction of the product with the reciprocal rounds like the
// division for every pair of significands and keeps the sign of a zero. The correction requires a
// non-zero numerator, the divisor and their quotient in [2^-100, 2^100). The division of such a
// quotient by a block scale meets the same requirement.
template<bool Fast>
__device__ __forceinline__ float divide(float a, const Divisor& b) {
    if constexpr (Fast) {
        const float q = __fmul_rn(a, b.reciprocal);
        return __fmaf_rn(-__fmaf_rn(q, b.value, -a), b.reciprocal, q);
    } else {
        return __fdiv_rn(a, b.value);
    }
}

// Two independent divisions with the same rounding and correction as the scalar form.
template<bool Fast>
__device__ __forceinline__ float2 divide(float2 a, const Divisor& b) {
    if constexpr (Fast) {
        const float2 reciprocal = {b.reciprocal, b.reciprocal};
        const float2 q = __fmul2_rn(a, reciprocal);
        const float2 error = __ffma2_rn(q, {b.value, b.value}, {-a.x, -a.y});
        return __ffma2_rn({-error.x, -error.y}, reciprocal, q);
    } else {
        return {__fdiv_rn(a.x, b.value), __fdiv_rn(a.y, b.value)};
    }
}

// Round the two block maxima to E4M3 after division by six. Decode the actual stored scales for
// the element divisions. Clamp before dividing so the numerator is always in range for the
// corrected product. Both endpoints are exact multiples of six. The lower bound also keeps
// the quotients of zero blocks defined.
__device__ __forceinline__ unsigned short scales(float& first, float& second) {
    constexpr Divisor six = {6.0f, 1.0f / 6.0f};
    const float a = divide<true>(fminf(fmaxf(first, 6.0f * 0x1p-9f), 2688.0f), six);
    const float b = divide<true>(fminf(fmaxf(second, 6.0f * 0x1p-9f), 2688.0f), six);
    unsigned short packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(b), "f"(a));
    asm("{ .reg .b32 pair; .reg .b16 lo, hi;\n"
        "  cvt.rn.f16x2.e4m3x2 pair, %2;\n"
        "  mov.b32 {lo, hi}, pair;\n"
        "  cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }"
        : "=f"(first), "=f"(second) : "h"(packed));
    return packed;
}

__device__ __forceinline__ unsigned short nearest(float4 values) {
    unsigned short packed;
    asm("{ .reg .b8 lo, hi;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 lo, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 hi, %4, %3;\n"
        "  mov.b16 %0, {lo, hi}; }"
        : "=h"(packed) : "f"(values.x), "f"(values.y), "f"(values.z), "f"(values.w));
    return packed;
}

__device__ __forceinline__ unsigned stochastic(float value, unsigned bits) {
    const float x = fminf(fmaxf(value, -6.0f), 6.0f);
    const int binade = max(0, int(__float_as_uint(fabsf(x)) >> 23) - 127);
    const float units = x * __uint_as_float(unsigned(128 - binade) << 23);

    // The top 24 bits scale exactly. Adding nonnegative noise also maps -0 to +0, so the signed
    // floor can be converted directly to an integer without losing a negative zero.
    const int rounded = __float2int_rd(__fmaf_rn(float(bits >> 8), 0x1p-24f, units));
    return ((unsigned(rounded) >> 28) & 8u) | unsigned(min(abs(rounded) + 2 * binade, 7));
}

// Packs four values with the conversion instruction for stochastic rounding, the first value in the
// low bits. A magnitude rounds away from zero when its 16 leading discarded bits and its 16 random
// bits carry. The first and third values take their low bytes from bits 0 to 7 and 8 to 15 of `bits`
// and their high bytes from bits 16 to 23 and 24 to 31. The second and fourth values read the same
// 16 bits in reverse order.
__device__ __forceinline__ unsigned stochastic(float a, float b, float c, float d, unsigned bits) {
    unsigned short packed;
    asm("cvt.rs.satfinite.e2m1x4.f32 %0, {%4, %3, %2, %1}, %5;"
        : "=h"(packed) : "f"(a), "f"(b), "f"(c), "f"(d), "r"(bits));
    return packed;
}

template<unsigned Width>
__device__ __forceinline__ float maximum(float value) {
    #pragma unroll
    for (unsigned mask = 1; mask < Width; mask *= 2) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, mask));
    }
    return value;
}

// Rearrange packed row pairs in registers so every lane writes one aligned word of the transpose.
__device__ __forceinline__ void store_transposed(
    Byte* elements, unsigned row, unsigned column, unsigned low, unsigned high
) {
    const unsigned lane = threadIdx.x % 32;

    // Pair adjacent rows in each byte, with columns 0 and 2 followed by 1 and 3.
    const unsigned even = (low & 0x0f0f) | ((high & 0x0f0f) << 4);
    const unsigned odd = ((low & 0xf0f0) >> 4) | (high & 0xf0f0);
    const unsigned pairs = even | (odd << 16);

    // Exchange row pairs four lanes apart, keeping even or odd columns. Then exchange
    // four-row groups eight lanes apart so each lane holds one column of eight rows.
    const unsigned adjacent = __shfl_xor_sync(0xffffffff, pairs, 4);
    const unsigned halves = __byte_perm(pairs, adjacent, lane & 4 ? 0x3726 : 0x5140);
    const unsigned other = __shfl_xor_sync(0xffffffff, halves, 8);
    const unsigned packed = __byte_perm(halves, other, lane & 8 ? 0x3276 : 0x5410);
    const Counter word = Counter(column + lane / 4 % 4) * (gridDim.y * 2) + row / 8;
    reinterpret_cast<unsigned*>(elements)[word] = packed;
}

// Returns the factor by which the combined-scale recipe multiplies the elements of a square tile whose
// maximum magnitude is `peak`, in a matrix whose maximum magnitude is `maximum`, and stores the tile's
// E4M3 scale. The encoding factor 2688 / `maximum` is bounded by the largest float and is 1 when the
// maximum or the factor is zero. The tile scale is the peak times the encoding factor and the float
// nearest to 1/6. The element factor is the reciprocal of the product of the decoded tile scale and the
// reciprocal of the encoding factor, bounded by the largest float.
__device__ __forceinline__ float combined_factor(float peak, float maximum, Byte& code) {
    const float largest = __uint_as_float(0x7f7fffffu);
    float encoding = fminf(__fdiv_rn(2688.0f, maximum), largest);
    if (maximum == 0.0f || encoding == 0.0f) encoding = 1.0f;
    const float multiplier = __fmul_rn(encoding, 1.0f / 6.0f);
    unsigned short pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(pair) : "f"(__fmul_rn(peak, multiplier)));
    code = Byte(pair);

    float decoded;
    asm("{ .reg .b32 pair; .reg .b16 lo, hi;\n"
        "  cvt.rn.f16x2.e4m3x2 pair, %1;\n"
        "  mov.b32 {lo, hi}, pair;\n"
        "  cvt.f32.f16 %0, lo; }"
        : "=f"(decoded) : "h"(pair));
    return fminf(largest, __frcp_rn(__fmul_rn(decoded, __frcp_rn(encoding))));
}

// With `Combined`, square tiles follow the combined-scale recipe and `global_scale` points to the
// maximum magnitude of the matrix instead of its global scale.
template<Blocks Layout, bool Stochastic, bool Combined = false>
__device__ __forceinline__ void encode(
    const float (&values)[4][2], const float* global_scale, const Counter* state, Byte* elements, Byte* block_scales,
    unsigned row, unsigned column, unsigned n, Byte* transposed_elements = nullptr
) {
    static_assert(!Combined || (Layout == Blocks::Tiles && !Stochastic));
    const unsigned lane = threadIdx.x % 32;
    const Counter index = Counter(row) * n + column;
    float x[4], y[4], scale[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] = Combined ? values[i][0] : __fdiv_rn(values[i][0], *global_scale);
        y[i] = Combined ? values[i][1] : __fdiv_rn(values[i][1], *global_scale);
    }

    if constexpr (Combined) {
        float peak = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) peak = fmaxf(peak, fmaxf(fabsf(x[i]), fabsf(y[i])));
        Byte code;
        const float factor = combined_factor(maximum<32>(peak), *global_scale, code);
        if (lane == 0) block_scales[Counter(row / 16) * (n / 16) + column / 16] = code;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] = __fmul_rn(x[i], factor);
            y[i] = __fmul_rn(y[i], factor);
        }
        const unsigned short low = nearest({x[0], x[1], x[2], x[3]});
        const unsigned short high = nearest({y[0], y[1], y[2], y[3]});
        *reinterpret_cast<unsigned short*>(elements + index / 2) = low;
        *reinterpret_cast<unsigned short*>(elements + (index + n) / 2) = high;
        if (transposed_elements != nullptr) store_transposed(transposed_elements, row, column, low, high);
        return;
    }

    if constexpr (Layout == Blocks::Columns) {
        // The eight groups of four lanes in a warp see the same columns in different row pairs.
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float value = fmaxf(fabsf(x[i]), fabsf(y[i]));
            #pragma unroll
            for (unsigned mask = 4; mask < 32; mask *= 2) {
                value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, mask));
            }
            scale[i] = value;
        }
        const unsigned low = scales(scale[0], scale[1]);
        const unsigned high = scales(scale[2], scale[3]);
        if (lane < 4) *reinterpret_cast<unsigned*>(block_scales + Counter(row / 16) * n + column) = low | (high << 16);
    } else {
        float first = 0.0f, second = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            first = fmaxf(first, fabsf(x[i]));
            second = fmaxf(second, fabsf(y[i]));
        }
        if constexpr (Layout == Blocks::Rows) {
            first = maximum<4>(first);
            second = maximum<4>(second);
            const unsigned short pair = scales(first, second);
            if (lane % 4 == 0) {
                block_scales[index / 16] = Byte(pair);
                block_scales[(index + n) / 16] = Byte(pair >> 8);
            }
        } else {
            first = second = maximum<32>(fmaxf(first, second));
            const unsigned short pair = scales(first, second);
            if (lane == 0) block_scales[Counter(row / 16) * (n / 16) + column / 16] = Byte(pair);
        }
        scale[0] = first;
        scale[1] = second;
    }

    uint2 words[4];
    if constexpr (Stochastic) threefry(state[0], state[1] + Counter(row / 2) * n + column, 1, words);
    unsigned short low = 0, high = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] = __fdiv_rn(x[i], scale[Layout == Blocks::Columns ? i : 0]);
        y[i] = __fdiv_rn(y[i], scale[Layout == Blocks::Columns ? i : 1]);
        if constexpr (Stochastic) {
            low |= stochastic(x[i], words[i].x) << (4 * i);
            high |= stochastic(y[i], words[i].y) << (4 * i);
        }
    }
    if constexpr (!Stochastic) {
        low = nearest({x[0], x[1], x[2], x[3]});
        high = nearest({y[0], y[1], y[2], y[3]});
    }
    *reinterpret_cast<unsigned short*>(elements + index / 2) = low;
    *reinterpret_cast<unsigned short*>(elements + (index + n) / 2) = high;
    if (transposed_elements != nullptr) store_transposed(transposed_elements, row, column, low, high);
}

template<Blocks Layout, bool Stochastic, bool Combined = false>
__device__ __forceinline__ void pack(
    const float* __restrict__ input, const float* global_scale, const Counter* state,
    Byte* __restrict__ elements, Byte* __restrict__ block_scales, unsigned n,
    Byte* __restrict__ transposed_elements = nullptr
) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned warp = threadIdx.x / 32;
    const unsigned row = blockIdx.y * 16 + 2 * (Layout == Blocks::Rows ? warp : lane / 4);
    const unsigned column = blockIdx.x * 128 + (Layout == Blocks::Rows ? lane * 4 : warp * 16 + lane % 4 * 4);
    if (column >= n) return;

    const Counter index = Counter(row) * n + column;
    const float4 a = *reinterpret_cast<const float4*>(input + index);
    const float4 b = *reinterpret_cast<const float4*>(input + index + n);
    const float values[4][2] = {{a.x, b.x}, {a.y, b.y}, {a.z, b.z}, {a.w, b.w}};
    encode<Layout, Stochastic, Combined>(
        values, global_scale, state, elements, block_scales, row, column, n, transposed_elements
    );
}

// Signed Hadamard transform of the 16 rows of one column. The butterflies proceed from the most
// significant bit of the row coordinate to the least significant. Adjacent rows have the same
// partners until the last exchange, so the first three stages can operate on pairs.
__device__ __forceinline__ void hadamard(float (&values)[16]) {
    float2 pairs[8];
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned signs = 0xd7e8u >> (2 * i);
        const float a = values[2 * i], b = values[2 * i + 1];
        pairs[i] = {signs & 1 ? -a : a, signs & 2 ? -b : b};
    }
    #pragma unroll
    for (unsigned stride = 4; stride != 0; stride /= 2) {
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            if (i & stride) continue;
            const float2 a = pairs[i], b = pairs[i + stride];
            pairs[i] = __fadd2_rn(a, b);
            pairs[i + stride] = __fadd2_rn(a, {-b.x, -b.y});
        }
    }

    // The core reduction starts at positive zero. Add that zero when normalizing the final
    // butterfly to canonicalize exact zeros and preserve the sign of underflowing products.
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const float2 pair = pairs[i];
        const float2 y = __ffma2_rn({pair.x + pair.y, pair.x - pair.y}, {0.25f, 0.25f}, {});
        values[2 * i] = y.x;
        values[2 * i + 1] = y.y;
    }
}

__device__ __forceinline__ float2 warp_maxima(float2 value) {
    // The bit representation of nonnegative magnitudes preserves their order.
    return {__uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(value.x))),
            __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(value.y)))};
}

// Range of the non-zero magnitudes that one thread divides by a global scale, as bit patterns.
struct Range {
    unsigned low = 0xffffffffu, high = 0;

    __device__ __forceinline__ void add(unsigned magnitude) {
        low = min(low, magnitude - 1);
        high = max(high, magnitude);
    }

    // Returns whether a numerator with `shift` significand bits, the divisor or a quotient can leave
    // the range of the corrected product. The sign bit of a negative divisor counts as its exponent.
    __device__ __forceinline__ bool irregular(float divisor, unsigned shift) const {
        const unsigned exponent = __float_as_uint(divisor) >> 23;
        if (exponent - 27 >= 200) return true;
        return low < (max(exponent, 126u) - 99 << shift) - 1 || high >= (min(exponent, 127u) + 100 << shift);
    }
};

// Packs eight columns of two adjacent rows. Every block of 16 columns spans two adjacent lanes.
template<bool Stochastic, bool Fast>
__device__ __forceinline__ void pack_rows(
    const unsigned (&raw)[2][4], const Divisor& global, const uint2 (&words)[8], unsigned short& stored,
    unsigned (&packed)[2]
) {
    float x[2][8], maxima[2] = {};
    #pragma unroll
    for (unsigned r = 0; r < 2; ++r) {
        #pragma unroll
        for (unsigned i = 0; i < 8; i += 2) {
            const unsigned bits = raw[r][i / 2];
            const float2 pair = {__uint_as_float(bits << 16), __uint_as_float(bits & 0xffff0000u)};
            const float2 v = divide<Fast>(pair, global);
            x[r][i] = v.x;
            x[r][i + 1] = v.y;
            maxima[r] = fmaxf(maxima[r], fmaxf(fabsf(v.x), fabsf(v.y)));
        }
        maxima[r] = fmaxf(maxima[r], __shfl_xor_sync(0xffffffff, maxima[r], 1));
    }
    stored = scales(maxima[0], maxima[1]);
    #pragma unroll
    for (unsigned r = 0; r < 2; ++r) {
        const Divisor block = {maxima[r], Fast ? __frcp_rn(maxima[r]) : 0.0f};
        packed[r] = 0;
        if constexpr (Stochastic) {
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                packed[r] |= stochastic(divide<Fast>(x[r][i], block), r ? words[i].y : words[i].x) << (4 * i);
            }
        } else {
            #pragma unroll
            for (unsigned i = 0; i < 8; i += 4) {
                const float2 a = divide<Fast>({x[r][i], x[r][i + 1]}, block);
                const float2 b = divide<Fast>({x[r][i + 2], x[r][i + 3]}, block);
                const float4 quotients = {a.x, a.y, b.x, b.y};
                packed[r] |= unsigned(nearest(quotients)) << (4 * i);
            }
        }
    }
}

// Packs the 16 transformed rows of one column.
template<bool Stochastic, bool Fast>
__device__ __forceinline__ void pack_column(
    const float (&transformed)[16], const Range& range, const Divisor& global, const uint2 (&words)[8],
    Byte& stored, Counter& packed
) {
    float values[16], maximum = 0.0f;
    #pragma unroll
    for (unsigned i = 0; i < 16; i += 2) {
        const float2 v = divide<Fast>({transformed[i], transformed[i + 1]}, global);
        values[i] = v.x;
        values[i + 1] = v.y;
        if constexpr (!Fast) maximum = fmaxf(maximum, fmaxf(fabsf(v.x), fabsf(v.y)));
    }

    // The range check already found the largest magnitude. Division by the positive global scale
    // preserves order for finite values. Keep the reduction of the quotients for exceptional inputs.
    if constexpr (Fast) maximum = divide<true>(__uint_as_float(range.high), global);
    float unused = maximum;
    stored = Byte(scales(maximum, unused));
    const Divisor block = {maximum, Fast ? __frcp_rn(maximum) : 0.0f};
    packed = 0;
    if constexpr (Stochastic) {
        #pragma unroll
        for (unsigned i = 0; i < 16; ++i) {
            const unsigned bits = i % 2 ? words[i / 2].y : words[i / 2].x;
            packed |= Counter(stochastic(divide<Fast>(values[i], block), bits)) << (4 * i);
        }
    } else {
        #pragma unroll
        for (unsigned i = 0; i < 16; i += 4) {
            const float2 a = divide<Fast>({values[i], values[i + 1]}, block);
            const float2 b = divide<Fast>({values[i + 2], values[i + 3]}, block);
            const float4 quotients = {a.x, a.y, b.x, b.y};
            packed |= Counter(nearest(quotients)) << (4 * i);
        }
    }
}

// Offset of the scale of `block` in `row` for a matrix with `blocks` blocks per row. The tiled order
// is the one in which cuBLASLt reads the scales of a matrix product: tiles of 128 rows and 4 blocks,
// ordered by rows and then by blocks, with the 32 rows of each quarter of a tile interleaved.
template<bool Tiled>
__device__ __forceinline__ Counter scale_offset(Counter row, Counter block, Counter blocks) {
    if constexpr (Tiled) {
        const Counter tile = (row / 128) * (blocks / 4) + block / 4;
        return tile * 512 + row % 32 * 16 + row % 128 / 32 * 4 + block % 4;
    } else {
        return row * blocks + block;
    }
}

// Each thread first packs eight columns of two adjacent rows. It then packs the 16 transformed rows
// of one column, which become one aligned word of the transpose. Idle tail lanes must participate
// in the exchanges and the vote of the first part.
template<bool Stochastic, bool Tiled>
__device__ __forceinline__ void pack_pair(
    const unsigned short* input, const float* scale, const float* transformed_scale, const Counter* state,
    Byte* elements, Byte* block_scales, Byte* transposed_elements, Byte* transposed_scales, unsigned n
) {
    // In a tiled launch, the column pass reads the values that the row pass keeps here instead of loading them again.
    // Compact launches have not been measured with this tile, so their column pass still reads the input directly.
    __shared__ __align__(16) unsigned short tile[16][128];
    const unsigned thread = threadIdx.x;

    // Idle lanes also enter pack_rows and read the words before the warp votes on the division.
    uint2 words[8] = {};
    {
        const unsigned row = blockIdx.y * 16 + 2 * (thread / 16);
        const unsigned column = blockIdx.x * 128 + thread % 16 * 8;
        const bool valid = Tiled || column < n;
        const Counter index = Counter(row) * n + column;
        const Divisor global = {*scale, __frcp_rn(*scale)};
        unsigned raw[2][4] = {};
        Range range;
        if (valid) {
            // Reduce two BF16 magnitudes at a time. As in Range::add, subtracting one wraps each
            // zero to the largest unsigned value so neither half counts toward the minimum.
            unsigned low = 0xffffffffu, high = 0;
            #pragma unroll
            for (unsigned r = 0; r < 2; ++r) {
                const uint4 loaded = *reinterpret_cast<const uint4*>(input + index + Counter(r) * n);
                if constexpr (Tiled) memcpy(&tile[row % 16 + r][column % 128], &loaded, sizeof(loaded));
                raw[r][0] = loaded.x, raw[r][1] = loaded.y, raw[r][2] = loaded.z, raw[r][3] = loaded.w;
                #pragma unroll
                for (unsigned i = 0; i < 4; i += 2) {
                    const unsigned a = raw[r][i] & 0x7fff7fff;
                    const unsigned b = raw[r][i + 1] & 0x7fff7fff;
                    high = __vimax3_u16x2(high, a, b);
                    low = __vimin3_u16x2(low, __vsub2(a, 0x10001), __vsub2(b, 0x10001));
                }
            }
            range.low = min(low & 0xffff, low >> 16);
            range.high = max(high & 0xffff, high >> 16);
            if constexpr (Stochastic) threefry(state[0], state[1] + Counter(row / 2) * n + column, 1, words);
        }

        // The lanes of a warp exchange block maxima, so they repeat the division together.
        unsigned short stored;
        unsigned packed[2];
        pack_rows<Stochastic, true>(raw, global, words, stored, packed);
        if (__any_sync(0xffffffff, range.irregular(global.value, 7))) {
            pack_rows<Stochastic, false>(raw, global, words, stored, packed);
        }
        if (valid) {
            #pragma unroll
            for (unsigned r = 0; r < 2; ++r) {
                if (thread % 2 == 0) {
                    block_scales[scale_offset<Tiled>(row + r, column / 16, n / 16)] = Byte(stored >> (8 * r));
                }
                *reinterpret_cast<unsigned*>(elements + (index + Counter(r) * n) / 2) = packed[r];
            }
        }
    }

    if constexpr (Tiled) __syncthreads();
    const unsigned column = blockIdx.x * 128 + thread;
    if (!Tiled && column >= n) return;
    const Counter index = Counter(blockIdx.y) * 16 * n + column;
    const Divisor global = {*transformed_scale, __frcp_rn(*transformed_scale)};
    float values[16];
    Range range;
    #pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        const unsigned bits = Tiled ? tile[i][thread] : input[index + Counter(i) * n];
        values[i] = __uint_as_float(bits << 16);
    }
    hadamard(values);
    #pragma unroll
    for (unsigned i = 0; i < 16; ++i) range.add(__float_as_uint(values[i]) & 0x7fffffffu);

    // Both draws use the original coordinates. The transformed draw skips the first M*N/2 pairs
    // and each invocation produces two adjacent rows of this column.
    if constexpr (Stochastic) {
        const Counter start = Counter(gridDim.y) * 8 * n;
        threefry(state[0], state[1] + start + Counter(blockIdx.y) * 8 * n + column, n, words);
    }
    Byte stored;
    Counter packed;
    if (range.irregular(global.value, 23)) {
        pack_column<Stochastic, false>(values, range, global, words, stored, packed);
    } else {
        pack_column<Stochastic, true>(values, range, global, words, stored, packed);
    }
    transposed_scales[scale_offset<Tiled>(column, blockIdx.y, gridDim.y)] = stored;
    reinterpret_cast<Counter*>(transposed_elements)[Counter(column) * gridDim.y + blockIdx.y] = packed;
}

// The current global scale is at least 2^-126 and a decoded block scale at least 2^-9. Their
// product remains representable even when its reciprocal overflows. Divide that block directly
// to keep small quotients and the sign of each zero.
template<unsigned Count>
__device__ __forceinline__ void scale_block(float (&values)[Count], float block, float global) {
    static_assert(Count % 2 == 0);
    const float product = __fmul_rn(block, global);
    const float reciprocal = __frcp_rn(product);
    if (isfinite(reciprocal)) {
        #pragma unroll
        for (unsigned i = 0; i < Count; i += 2) {
            const float2 y = __fmul2_rn({values[i], values[i + 1]}, {reciprocal, reciprocal});
            values[i] = y.x;
            values[i + 1] = y.y;
        }
    } else {
        #pragma unroll
        for (unsigned i = 0; i < Count; ++i) values[i] = __fdiv_rn(values[i], product);
    }
}

// The paired packer with the conversion instruction for stochastic rounding. The quotient of a block
// maximum is the maximum of the quotients, so the block scales match the divisions of the elements.
// Every word of random_bits([1, M, N / 4]) rounds four columns and every word of the
// following random_bits([1, M / 4, N]) rounds four transformed rows.
template<bool Tiled>
__device__ __forceinline__ void pack_pair_native(
    const unsigned short* input, const float* scale, const float* transformed_scale, const Counter* state,
    Byte* elements, Byte* block_scales, Byte* transposed_elements, Byte* transposed_scales, unsigned n
) {
    // In a tiled launch, the column pass reads the values that the row pass keeps here instead of loading them again.
    // Compact launches have not been measured with this tile, so their column pass still reads the input directly.
    __shared__ __align__(16) unsigned short tile[16][128];
    const unsigned thread = threadIdx.x;
    uint2 words[2];
    {
        const unsigned row = blockIdx.y * 16 + 2 * (thread / 16);
        const unsigned column = blockIdx.x * 128 + thread % 16 * 8;
        const bool valid = Tiled || column < n;
        const Counter index = Counter(row) * n + column;
        const float global = *scale;
        float x[2][8] = {}, maxima[2] = {};
        if (valid) {
            #pragma unroll
            for (unsigned r = 0; r < 2; ++r) {
                const uint4 loaded = *reinterpret_cast<const uint4*>(input + index + Counter(r) * n);
                if constexpr (Tiled) memcpy(&tile[row % 16 + r][column % 128], &loaded, sizeof(loaded));
                const unsigned raw[4] = {loaded.x, loaded.y, loaded.z, loaded.w};
                #pragma unroll
                for (unsigned i = 0; i < 8; ++i) {
                    x[r][i] = __uint_as_float((raw[i / 2] >> (16 * (i % 2))) << 16);
                    maxima[r] = fmaxf(maxima[r], fabsf(x[r][i]));
                }
            }
        }
        #pragma unroll
        for (unsigned r = 0; r < 2; ++r) {
            maxima[r] = __fdiv_rn(fmaxf(maxima[r], __shfl_xor_sync(0xffffffff, maxima[r], 1)), global);
        }
        const unsigned short stored = scales(maxima[0], maxima[1]);
        if (valid) {
            threefry(state[0], state[1] + Counter(row / 2) * (n / 4) + column / 4, 1, words);
            #pragma unroll
            for (unsigned r = 0; r < 2; ++r) {
                auto& y = x[r];
                scale_block(y, maxima[r], global);
                const unsigned packed = stochastic(y[0], y[1], y[2], y[3], r ? words[0].y : words[0].x)
                    | stochastic(y[4], y[5], y[6], y[7], r ? words[1].y : words[1].x) << 16;
                if (thread % 2 == 0) {
                    block_scales[scale_offset<Tiled>(row + r, column / 16, n / 16)] = Byte(stored >> (8 * r));
                }
                *reinterpret_cast<unsigned*>(elements + (index + Counter(r) * n) / 2) = packed;
            }
        }
    }

    if constexpr (Tiled) __syncthreads();
    const unsigned column = blockIdx.x * 128 + thread;
    if (!Tiled && column >= n) return;
    const Counter index = Counter(blockIdx.y) * 16 * n + column;
    const float global = *transformed_scale;
    float values[16], maximum = 0.0f;
    #pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        const unsigned bits = Tiled ? tile[i][thread] : input[index + Counter(i) * n];
        values[i] = __uint_as_float(bits << 16);
    }
    hadamard(values);
    #pragma unroll
    for (unsigned i = 0; i < 16; ++i) maximum = fmaxf(maximum, fabsf(values[i]));
    maximum = __fdiv_rn(maximum, global);
    float unused = maximum;
    const Byte stored = Byte(scales(maximum, unused));
    scale_block(values, maximum, global);

    // The second draw follows the M*N/8 invocations of the first. Each invocation produces two
    // adjacent groups of four rows of this column.
    const Counter start = Counter(gridDim.y) * 2 * n;
    threefry(state[0], state[1] + start + Counter(blockIdx.y) * 2 * n + column, n, words);
    Counter packed = 0;
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const float a = values[4 * i], b = values[4 * i + 1];
        const float c = values[4 * i + 2], d = values[4 * i + 3];
        packed |= Counter(stochastic(a, b, c, d, i % 2 ? words[i / 2].y : words[i / 2].x)) << (16 * i);
    }
    transposed_scales[scale_offset<Tiled>(column, blockIdx.y, gridDim.y)] = stored;
    reinterpret_cast<Counter*>(transposed_elements)[Counter(column) * gridDim.y + blockIdx.y] = packed;
}

// The combined-scale recipe of the entry points below reads the input through tensor maps and
// rounds each element with one multiplication by the reciprocal of the rounded product of its
// decoded block scale and the global scale. The global encoding factor is 2688 divided by the
// maximum magnitude of the matrix, and the block scale is the block maximum times that factor
// divided by six, rounded to E4M3. The transformed matrix is the signed Hadamard transform of
// each group of 16 rows, computed with tensor core products and rounded to BF16.

// Descriptor of a tensor map that the launcher passes by value. Only copy instructions read it.
struct alignas(64) TensorMap {
    Counter words[16];
};

__device__ __forceinline__ unsigned shared_address(const void* pointer) {
    return unsigned(__cvta_generic_to_shared(pointer));
}

// Each barrier below completes a single phase, so waiting for parity zero suffices.
__device__ __forceinline__ void initialize_barrier(Counter* barrier) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(shared_address(barrier)) : "memory");
}

__device__ __forceinline__ void wait_barrier(Counter* barrier) {
    unsigned complete;
    do {
        asm volatile(
            "{ .reg .pred done;\n"
            "  mbarrier.try_wait.parity.shared::cta.b64 done, [%1], 0;\n"
            "  selp.u32 %0, 1, 0, done; }"
            : "=r"(complete) : "r"(shared_address(barrier)) : "memory");
    } while (!complete);
}

__device__ __forceinline__ void arrive_barrier(Counter* barrier) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(shared_address(barrier)) : "memory");
}

// Announces the number of bytes that the copies completing on `barrier` will deliver.
__device__ __forceinline__ void expect_bytes(Counter* barrier, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(shared_address(barrier)), "r"(bytes) : "memory");
}

// Copies the tile of the rank-3 tensor map whose first element is at `column` and `row`.
__device__ __forceinline__ void copy_tile(
    const TensorMap* map, void* destination, Counter* barrier, unsigned column, unsigned row
) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3, %4}], [%5];"
        :: "r"(shared_address(destination)), "l"(map), "r"(column), "r"(row), "r"(0u),
           "r"(shared_address(barrier))
        : "memory");
}

// Sign bit of the coefficient that input row `k` of a group contributes to output row `j`. Row
// `k` of the Sylvester matrix is negated when bit `k` of 0xd7e8 is set.
__device__ __forceinline__ unsigned hadamard_sign(unsigned k, unsigned j) {
    unsigned parity = k & j;
    parity ^= parity >> 2;
    parity ^= parity >> 1;
    return ((parity ^ (0xd7e8u >> k)) & 1u) << 15;
}

// The BF16 coefficients of input rows `k` and `k + 1` for output row `j`, each a quarter in
// magnitude, with row `k` in the low half.
__device__ __forceinline__ unsigned hadamard_coefficients(unsigned k, unsigned j) {
    return (0x3e80u | hadamard_sign(k, j)) | ((0x3e80u | hadamard_sign(k + 1, j)) << 16);
}

// Index of chunk `chunk` (16 bytes) of row `row` in a tile of 128-byte rows with the 128-byte
// swizzle. The tile starts at an address that is a multiple of 1024.
__device__ __forceinline__ unsigned swizzled_chunk(unsigned row, unsigned chunk) {
    return row * 8 + (chunk ^ (row % 8));
}

// Folds the magnitudes of the two BF16 values of `word` into the two halves of `maxima`. Clearing the
// sign bits leaves patterns that order like unsigned integers.
__device__ __forceinline__ unsigned fold_magnitudes(unsigned maxima, unsigned word) {
    return __vmaxu2(maxima, word & 0x7fff7fffu);
}

// Rounds a pair of FP32 values to BF16, `low` in the low half.
__device__ __forceinline__ unsigned round_pair(float low, float high) {
    unsigned result;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(result) : "f"(high), "f"(low));
    return result;
}

// Accumulates the magnitudes of a swizzled 64 x 64 quarter tile and of its transform into the two
// halves of both words of `magnitudes`. Each warp covers 16 columns, and each of the four steps
// transposes 16 rows of them into the operand of one product.
__device__ __forceinline__ void accumulate_quarter(const uint4* quarter, unsigned (&magnitudes)[2]) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned first = swizzled_chunk(lane % 8 + 8 * (lane / 16), threadIdx.x / 32 * 2 + lane / 8 % 2);
    unsigned low[2], high[2];
    #pragma unroll
    for (unsigned half = 0; half < 2; ++half) {
        low[half] = hadamard_coefficients(lane % 4 * 2, lane / 4 + 8 * half);
        high[half] = hadamard_coefficients(lane % 4 * 2 + 8, lane / 4 + 8 * half);
    }

    #pragma unroll
    for (unsigned step = 0; step < 4; ++step) {
        unsigned a[4];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                     : "r"(shared_address(quarter + 128 * step + first))
                     : "memory");
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) magnitudes[0] = fold_magnitudes(magnitudes[0], a[i]);

        #pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
            float d[4];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
                         : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(low[half]), "r"(high[half]),
                           "f"(0.0f));
            magnitudes[1] = fold_magnitudes(magnitudes[1], round_pair(d[0], d[1]));
            magnitudes[1] = fold_magnitudes(magnitudes[1], round_pair(d[2], d[3]));
        }
    }
}

// Encoding factors of one matrix in both orientations. `multiplier` maps a block maximum to its
// block scale before rounding, and `factors[side][code]` multiplies the elements of a block whose
// scale has the E4M3 code `code`.
struct CombinedScales {
    float factors[2][256];
    float multiplier[2];
};

// Thread `thread` of 512 fills one entry. The first 256 threads cover the original matrix.
__device__ __forceinline__ void initialize_combined_scales(
    CombinedScales& scales, unsigned thread, float original_maximum, float transformed_maximum
) {
    const unsigned side = thread / 256, code = thread % 256;
    const float largest = __uint_as_float(0x7f7fffffu);
    const float peak = side ? transformed_maximum : original_maximum;
    float encoding = fminf(__fdiv_rn(2688.0f, peak), largest);
    if (peak == 0.0f || encoding == 0.0f) encoding = 1.0f;
    if (code == 0) scales.multiplier[side] = __fmul_rn(encoding, 1.0f / 6.0f);

    float decoded;
    asm("{ .reg .b32 pair; .reg .b16 lo, hi;\n"
        "  cvt.rn.f16x2.e4m3x2 pair, %1;\n"
        "  mov.b32 {lo, hi}, pair;\n"
        "  cvt.f32.f16 %0, lo; }"
        : "=f"(decoded) : "h"((unsigned short)(code * 257u)));
    scales.factors[side][code] = fminf(largest, __frcp_rn(__fmul_rn(decoded, __frcp_rn(encoding))));
}

// Returns one output block of the Philox-4x32 generator with ten rounds, as defined by Salmon et al.
// (2011). Each round multiplies the even counter words by two constants, mixes the 64-bit products
// with the odd words and the key, and then advances the key by two more constants.
__device__ __forceinline__ uint4 philox(uint2 key, uint4 counter) {
    #pragma unroll
    for (unsigned round = 0; round < 10; ++round) {
        const Counter even = Counter(counter.x) * 0xd2511f53u;
        const Counter odd = Counter(counter.z) * 0xcd9e8d57u;
        counter = make_uint4(
            unsigned(odd >> 32) ^ counter.y ^ key.x, unsigned(odd), unsigned(even >> 32) ^ counter.w ^ key.y,
            unsigned(even));
        key.x += 0x9e3779b9u;
        key.y += 0xbb67ae85u;
    }
    return counter;
}

// Random state of the stochastic combined-scale packer, whose blocks of 16 elements each read one
// Philox output block.
struct CombinedDraws {
    uint2 key;
    Counter offset;
    unsigned rows;
    unsigned columns;
};

// Philox counter of the block of 16 elements that starts at `row` and `column` of the original
// matrix, along its rows or, with `Transposed`, along its columns. The counter places these blocks
// where the library's packer draws them. Its low half is the offset plus the index of the block
// among the blocks of one launch thread, and its high half identifies that thread. Launch threads
// are numbered by tile, at 512 per tile, over strips of up to eight tiles of 128 rows. The row
// numbering of a tile starts one tile later than the column numbering.
template <bool Transposed>
__device__ __forceinline__ uint4 draw_counter(const CombinedDraws& draws, unsigned row, unsigned column) {
    const unsigned strip = row / 1024 * (draws.columns / 128) + column / 128;
    const unsigned tile = strip * min(draws.rows / 128, 8u) + row / 128 % 8 + (Transposed ? 0 : 1);
    const unsigned thread = Transposed ? 128 + column % 128 : 256 + 2 * (row % 128) + column / 64 % 2;
    const unsigned index = Transposed ? row / 16 % 8 : column / 16 % 4;
    const Counter low = draws.offset + index;
    const Counter high = Counter(tile) * 512 + thread + (low < draws.offset ? 1 : 0);
    return make_uint4(unsigned(low), unsigned(low >> 32), unsigned(high), unsigned(high >> 32));
}

// Encodes one block of 16 values of orientation `Side` to codes, the nearest ones or, with
// `Random`, stochastically rounded ones whose four words of randomness come from the Philox block
// at `counter`. Returns the packed codes with the first value in the low bits and stores the block
// scale.
template <unsigned Side, bool Random>
__device__ __forceinline__ Counter encode_combined(
    const float (&values)[16], const CombinedScales& scales, Byte& code, uint2 key, uint4 counter
) {
    float peak = 0.0f;
    #pragma unroll
    for (unsigned i = 0; i < 16; ++i) peak = fmaxf(peak, fabsf(values[i]));
    unsigned short pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(pair) : "f"(__fmul_rn(peak, scales.multiplier[Side])));
    code = Byte(pair);

    const float factor = scales.factors[Side][pair & 255];
    uint4 bits = {};
    if constexpr (Random) bits = philox(key, counter);
    const unsigned words[] = {bits.x, bits.y, bits.z, bits.w};
    Counter packed = 0;
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const float2 a = __fmul2_rn({values[4 * i], values[4 * i + 1]}, {factor, factor});
        const float2 b = __fmul2_rn({values[4 * i + 2], values[4 * i + 3]}, {factor, factor});
        const unsigned codes = Random ? stochastic(a.x, a.y, b.x, b.y, words[i]) : nearest({a.x, a.y, b.x, b.y});
        packed |= Counter(codes) << (16 * i);
    }
    return packed;
}

// Stores the codes of 64 consecutive elements of row `row`, starting at column `column`, with one
// 32-byte store, and their four block scales with one word in the tiled order.
__device__ __forceinline__ void store_sector(
    const Counter (&words)[4], const Byte (&codes)[4], unsigned row, unsigned column, unsigned width,
    Byte* elements, Byte* scales
) {
    Byte* destination = elements + (Counter(row) * width + column) / 2;
    asm volatile("st.global.L1::no_allocate.v8.u32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                 :: "l"(destination), "r"(unsigned(words[0])), "r"(unsigned(words[0] >> 32)),
                    "r"(unsigned(words[1])), "r"(unsigned(words[1] >> 32)), "r"(unsigned(words[2])),
                    "r"(unsigned(words[2] >> 32)), "r"(unsigned(words[3])), "r"(unsigned(words[3] >> 32))
                 : "memory");
    const unsigned packed =
        unsigned(codes[0]) | (unsigned(codes[1]) << 8) | (unsigned(codes[2]) << 16) | (unsigned(codes[3]) << 24);
    *reinterpret_cast<unsigned*>(scales + scale_offset<true>(row, column / 16, width / 16)) = packed;
}

// Loads 64 consecutive columns of tensor memory from the 32 rows of this warp, one row per thread.
__device__ __forceinline__ void load_columns(unsigned address, float (&values)[64]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x64.b32 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
        "}, [%64];\n"
        "tcgen05.wait::ld.sync.aligned;"
        : "=f"(values[0]), "=f"(values[1]), "=f"(values[2]), "=f"(values[3]), "=f"(values[4]), "=f"(values[5]),
        "=f"(values[6]), "=f"(values[7]), "=f"(values[8]), "=f"(values[9]), "=f"(values[10]), "=f"(values[11]),
        "=f"(values[12]), "=f"(values[13]), "=f"(values[14]), "=f"(values[15]), "=f"(values[16]), "=f"(values[17]),
        "=f"(values[18]), "=f"(values[19]), "=f"(values[20]), "=f"(values[21]), "=f"(values[22]), "=f"(values[23]),
        "=f"(values[24]), "=f"(values[25]), "=f"(values[26]), "=f"(values[27]), "=f"(values[28]), "=f"(values[29]),
        "=f"(values[30]), "=f"(values[31]), "=f"(values[32]), "=f"(values[33]), "=f"(values[34]), "=f"(values[35]),
        "=f"(values[36]), "=f"(values[37]), "=f"(values[38]), "=f"(values[39]), "=f"(values[40]), "=f"(values[41]),
        "=f"(values[42]), "=f"(values[43]), "=f"(values[44]), "=f"(values[45]), "=f"(values[46]), "=f"(values[47]),
        "=f"(values[48]), "=f"(values[49]), "=f"(values[50]), "=f"(values[51]), "=f"(values[52]), "=f"(values[53]),
        "=f"(values[54]), "=f"(values[55]), "=f"(values[56]), "=f"(values[57]), "=f"(values[58]), "=f"(values[59]),
        "=f"(values[60]), "=f"(values[61]), "=f"(values[62]), "=f"(values[63])
        : "r"(address)
        : "memory");
}

// Shared memory of the nearest pair packer. A block packs one strip of 128 columns over up to eight
// tiles of 128 rows. Tile `i` arrives in stage `i % 7`, so only the first stage is reused.
struct CombinedPairShared {
    uint4 stages[7][2048];
    uint4 basis[32];
    CombinedScales scales;
    Counter arrived[8];
    Counter transformed[8];
    Counter released[4];
    Counter first_rows_read;
    unsigned tensor_memory;
};

// Copies tile `tile` as two swizzled halves of 64 columns. Before the eighth tile overwrites the
// first stage, the row packers and the product of the first tile must have read it.
__device__ __forceinline__ void fetch_tile(
    const TensorMap* map, CombinedPairShared& shared, unsigned tile, unsigned row, unsigned column
) {
    if (tile == 7) {
        wait_barrier(&shared.first_rows_read);
        wait_barrier(&shared.transformed[0]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    uint4* stage = shared.stages[tile % 7];
    expect_bytes(&shared.arrived[tile], 32768);
    copy_tile(map, stage, &shared.arrived[tile], column, row);
    copy_tile(map, stage + 1024, &shared.arrived[tile], column + 64, row);
}

// Issues the products that transform tile `tile` into one of four slots of 128 tensor memory
// columns, after the columns of the tile four places earlier have been packed.
__device__ __forceinline__ void transform_tile(CombinedPairShared& shared, unsigned tile) {
    wait_barrier(&shared.arrived[tile]);
    if (tile >= 4) wait_barrier(&shared.released[tile - 4]);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    // Shared memory descriptors of the swizzled input stage and of the basis, and the instruction
    // descriptor of a BF16 product with FP32 accumulation.
    const unsigned destination = shared.tensor_memory + 128 * (tile % 4);
    const Counter input = (2ull << 61) | (1ull << 46) | (64ull << 32) | (1024ull << 16)
        | (shared_address(shared.stages[tile % 7]) >> 4);
    const Counter basis = (6ull << 61) | (1ull << 46) | (16ull << 32) | (shared_address(shared.basis) >> 4);
    constexpr unsigned instruction = (8u << 24) | (2u << 17) | (1u << 15) | (1u << 10) | (1u << 7) | (1u << 4);
    #pragma unroll
    for (unsigned group = 0; group < 8; ++group) {
        asm volatile("{ .reg .pred accumulate; setp.ne.u32 accumulate, 0, 0;\n"
                     "  tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, accumulate; }"
                     :: "r"(destination + 16 * group), "l"(input + 128 * group), "l"(basis), "r"(instruction)
                     : "memory");
    }
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(shared_address(&shared.transformed[tile])) : "memory");
}

// Packs the transformed columns of tile `tile` from tensor memory. Thread `t` of 128 reads the
// transform of column `t` and stores it as a row of the transpose. The four warps are the last four
// of the block, so each reads the 32 tensor memory rows that its position in a warpgroup selects.
template <bool Random>
__device__ __forceinline__ void pack_transformed_tile(
    CombinedPairShared& shared, unsigned tile, unsigned row, unsigned column, const CombinedDraws& draws,
    Byte* elements, Byte* scales
) {
    const unsigned t = threadIdx.x - 384;
    wait_barrier(&shared.transformed[tile]);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    #pragma unroll 1
    for (unsigned half = 0; half < 2; ++half) {
        float products[64];
        load_columns(shared.tensor_memory + 128 * (tile % 4) + 64 * half + ((t / 32) << 21), products);
        Counter words[4];
        Byte codes[4];
        #pragma unroll
        for (unsigned block = 0; block < 4; ++block) {
            float values[16];
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned pair = round_pair(products[16 * block + 2 * i], products[16 * block + 2 * i + 1]);
                values[2 * i] = __uint_as_float(pair << 16);
                values[2 * i + 1] = __uint_as_float(pair & 0xffff0000u);
            }
            const unsigned token = row + 64 * half + 16 * block;
            const uint4 counter = Random ? draw_counter<true>(draws, token, column + t) : uint4{};
            words[block] = encode_combined<1, Random>(values, shared.scales, codes[block], draws.key, counter);
        }
        store_sector(words, codes, column + t, row + 64 * half, draws.rows, elements, scales);
    }
    if (tile < 4) {
        asm volatile("tcgen05.fence::before_thread_sync;\n"
                     "bar.sync 1, 128;" ::: "memory");
        if (t == 0) arrive_barrier(&shared.released[tile]);
    }
}

// Packs the rows of tile `tile` from shared memory. Thread `t` of 256 packs 64 columns of row
// `t % 128`, in the half `t / 128`.
template <bool Random>
__device__ __forceinline__ void pack_row_tile(
    CombinedPairShared& shared, unsigned tile, unsigned row, unsigned column, const CombinedDraws& draws,
    Byte* elements, Byte* scales
) {
    const unsigned t = threadIdx.x - 128;
    const unsigned r = t % 128, half = t / 128;
    wait_barrier(&shared.arrived[tile]);
    uint4 chunks[8];
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) chunks[i] = shared.stages[tile % 7][1024 * half + swizzled_chunk(r, i)];
    if (tile == 0) {
        asm volatile("bar.sync 2, 256;" ::: "memory");
        if (t == 0) arrive_barrier(&shared.first_rows_read);
    }

    Counter words[4];
    Byte codes[4];
    #pragma unroll
    for (unsigned block = 0; block < 4; ++block) {
        float values[16];
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const uint4 chunk = chunks[2 * block + i];
            const unsigned pairs[] = {chunk.x, chunk.y, chunk.z, chunk.w};
            #pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                values[8 * i + j] = __uint_as_float((pairs[j / 2] >> (16 * (j % 2))) << 16);
            }
        }
        const uint4 counter = Random ? draw_counter<false>(draws, row + r, column + 64 * half + 16 * block) : uint4{};
        words[block] = encode_combined<0, Random>(values, shared.scales, codes[block], draws.key, counter);
    }
    store_sector(words, codes, row + r, column + 64 * half, draws.columns, elements, scales);
}

// Packs both orientations of one strip of up to eight tiles, as the combined-scale entry points
// below describe. With `Random`, `state` holds the seed and the offset of the Philox generator.
template <bool Random>
__device__ __forceinline__ void pair_combined(
    const TensorMap& map, const float* original_maximum, const float* transformed_maximum, const Counter* state,
    Byte* elements, Byte* scales, Byte* transposed_elements, Byte* transposed_scales, unsigned rows, unsigned columns
) {
    extern __shared__ __align__(1024) unsigned char storage[];
    CombinedPairShared& shared = *reinterpret_cast<CombinedPairShared*>(storage);
    const unsigned t = threadIdx.x;
    if (t < 32) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n"
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(shared_address(&shared.tensor_memory)) : "memory");
    }

    // The basis holds the coefficients of the transform in the 32-byte swizzle of the product.
    if (t < 128) {
        const unsigned j = t / 8, k = 2 * (t % 8);
        reinterpret_cast<unsigned*>(shared.basis + 2 * j + ((k / 8) ^ (j / 4 % 2)))[k / 2 % 4] =
            hadamard_coefficients(k, j);
    }
    if (t < 8) {
        initialize_barrier(&shared.arrived[t]);
        initialize_barrier(&shared.transformed[t]);
    }
    if (t < 4) initialize_barrier(&shared.released[t]);
    if (t == 0) initialize_barrier(&shared.first_rows_read);
    initialize_combined_scales(shared.scales, t, *original_maximum, *transformed_maximum);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    CombinedDraws draws = {{}, 0, rows, columns};
    if constexpr (Random) draws = {{unsigned(state[0]), unsigned(state[0] >> 32)}, state[1], rows, columns};
    const unsigned first_row = 1024 * blockIdx.y, column = 128 * blockIdx.x;
    const unsigned tiles = min(8u, (rows - first_row) / 128);
    // The first warpgroup only issues instructions and gives registers to the packers, which need
    // at least the 128 registers that the compiler assumes.
    if (t < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
        if (t == 0) {
            #pragma unroll 1
            for (unsigned i = 0; i < tiles; ++i) fetch_tile(&map, shared, i, first_row + 128 * i, column);
        }
        if (t == 32) {
            #pragma unroll 1
            for (unsigned i = 0; i < tiles; ++i) transform_tile(shared, i);
        }
    } else if (t < 384) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 144;" ::: "memory");
        #pragma unroll 1
        for (unsigned i = 0; i < tiles; ++i) {
            pack_row_tile<Random>(shared, i, first_row + 128 * i, column, draws, elements, scales);
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 176;" ::: "memory");
        #pragma unroll 1
        for (unsigned i = 0; i < tiles; ++i) {
            pack_transformed_tile<Random>(
                shared, i, first_row + 128 * i, column, draws, transposed_elements, transposed_scales);
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    __syncthreads();
    if (t < 32) {
        asm volatile("tcgen05.fence::after_thread_sync;\n"
                     "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;"
                     :: "r"(shared.tensor_memory) : "memory");
    }
}

} // namespace

extern "C" __global__ void ryft_nvfp4_rows(
    const float* input, const float* global_scale, Byte* elements, Byte* scales, unsigned n
) {
    pack<Blocks::Rows, false>(input, global_scale, nullptr, elements, scales, n);
}

extern "C" __global__ void ryft_nvfp4_columns(
    const float* input, const float* global_scale, Byte* elements, Byte* scales, unsigned n
) {
    pack<Blocks::Columns, false>(input, global_scale, nullptr, elements, scales, n);
}

extern "C" __global__ void ryft_nvfp4_tiles(
    const float* input, const float* global_scale, Byte* elements, Byte* scales, unsigned n
) {
    pack<Blocks::Tiles, false>(input, global_scale, nullptr, elements, scales, n);
}

extern "C" __global__ void ryft_nvfp4_tiles_transposed(
    const float* input, const float* global_scale, Byte* elements, Byte* scales, Byte* transposed_elements, unsigned n
) {
    pack<Blocks::Tiles, false>(input, global_scale, nullptr, elements, scales, n, transposed_elements);
}

// The combined-scale recipe's square tiles, whose second argument is the maximum magnitude of the matrix.
extern "C" __global__ void ryft_nvfp4_tiles_combined(
    const float* input, const float* maximum, Byte* elements, Byte* scales, unsigned n
) {
    pack<Blocks::Tiles, false, true>(input, maximum, nullptr, elements, scales, n);
}

extern "C" __global__ void ryft_nvfp4_tiles_transposed_combined(
    const float* input, const float* maximum, Byte* elements, Byte* scales, Byte* transposed_elements, unsigned n
) {
    pack<Blocks::Tiles, false, true>(input, maximum, nullptr, elements, scales, n, transposed_elements);
}

extern "C" __global__ void ryft_nvfp4_rows_stochastic(
    const float* input, const float* global_scale, const Counter* state, Byte* elements, Byte* scales,
    unsigned n
) {
    pack<Blocks::Rows, true>(input, global_scale, state, elements, scales, n);
}

extern "C" __global__ void ryft_nvfp4_columns_stochastic(
    const float* input, const float* global_scale, const Counter* state, Byte* elements, Byte* scales,
    unsigned n
) {
    pack<Blocks::Columns, true>(input, global_scale, state, elements, scales, n);
}

// Launch 128 threads over the same 16 x 128 tiles as the paired packer. Idle tail lanes must
// participate in the warp reductions and the barrier.
extern "C" __global__ void ryft_nvfp4_maxima(
    const unsigned short* input, float* original_maxima, float* transformed_maxima, unsigned n
) {
    const unsigned column = blockIdx.x * 128 + threadIdx.x;
    float2 value = {};
    if (column < n) {
        const Counter index = Counter(blockIdx.y) * 16 * n + column;
        float values[16];
        #pragma unroll
        for (unsigned i = 0; i < 16; ++i) {
            values[i] = __uint_as_float(unsigned(input[index + Counter(i) * n]) << 16);
            value.x = fmaxf(value.x, fabsf(values[i]));
        }
        hadamard(values);
        #pragma unroll
        for (unsigned i = 0; i < 16; ++i) value.y = fmaxf(value.y, fabsf(values[i]));
    }

    __shared__ float2 maxima[4];
    value = warp_maxima(value);
    if (threadIdx.x % 32 == 0) maxima[threadIdx.x / 32] = value;
    __syncthreads();
    if (threadIdx.x < 32) {
        value = warp_maxima(threadIdx.x < 4 ? maxima[threadIdx.x] : float2{});
        if (threadIdx.x == 0) {
            const Counter index = Counter(blockIdx.y) * gridDim.x + blockIdx.x;
            original_maxima[index] = value.x;
            transformed_maxima[index] = value.y;
        }
    }
}

extern "C" __global__ void ryft_nvfp4_pair(
    const unsigned short* input, const float* scale, const float* transformed_scale, Byte* elements, Byte* scales,
    Byte* transposed_elements, Byte* transposed_scales, unsigned n
) {
    pack_pair<false, false>(
        input, scale, transformed_scale, nullptr, elements, scales, transposed_elements, transposed_scales, n);
}

// The tiled entry points require complete tiles in both orientations (i.e., multiples of 128 rows and
// columns) and write both scale arrays in the order of a matrix product.
extern "C" __global__ void ryft_nvfp4_pair_tiled(
    const unsigned short* input, const float* scale, const float* transformed_scale, Byte* elements, Byte* scales,
    Byte* transposed_elements, Byte* transposed_scales, unsigned n
) {
    pack_pair<false, true>(
        input, scale, transformed_scale, nullptr, elements, scales, transposed_elements, transposed_scales, n);
}

extern "C" __global__ void ryft_nvfp4_pair_stochastic(
    const unsigned short* input, const float* scale, const float* transformed_scale, const Counter* state,
    Byte* elements, Byte* scales, Byte* transposed_elements, Byte* transposed_scales, unsigned n
) {
    pack_pair<true, false>(
        input, scale, transformed_scale, state, elements, scales, transposed_elements, transposed_scales, n);
}

extern "C" __global__ void ryft_nvfp4_pair_stochastic_native(
    const unsigned short* input, const float* scale, const float* transformed_scale, const Counter* state,
    Byte* elements, Byte* scales, Byte* transposed_elements, Byte* transposed_scales, unsigned n
) {
    pack_pair_native<false>(
        input, scale, transformed_scale, state, elements, scales, transposed_elements, transposed_scales, n);
}

extern "C" __global__ void ryft_nvfp4_pair_stochastic_native_tiled(
    const unsigned short* input, const float* scale, const float* transformed_scale, const Counter* state,
    Byte* elements, Byte* scales, Byte* transposed_elements, Byte* transposed_scales, unsigned n
) {
    pack_pair_native<true>(
        input, scale, transformed_scale, state, elements, scales, transposed_elements, transposed_scales, n);
}

// Launch (N / 128, M / 128, 1) blocks of 128 threads with 32,832 bytes of dynamic shared memory, with
// a rank-3 tensor map of [1, M, N] BF16 elements in tiles of 64 x 64 and the 128-byte swizzle.
// Each block writes the maximum magnitude of its tile and of the transform of its tile.
extern "C" __global__ void ryft_nvfp4_tile_maxima(
    const __grid_constant__ TensorMap map, float* original_maxima, float* transformed_maxima
) {
    // Each quarter of the tile has its own buffer and barrier, so all four copies are in flight at once
    // and no buffer is reused. Quarter `i` covers rows 64 * (i / 2) and columns 64 * (i % 2).
    extern __shared__ __align__(1024) uint4 quarters[];
    Counter* arrived = reinterpret_cast<Counter*>(quarters + 2048);
    unsigned* warp_maxima = reinterpret_cast<unsigned*>(arrived + 4);
    if (threadIdx.x == 0) {
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) initialize_barrier(arrived + i);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            expect_bytes(arrived + i, 8192);
            copy_tile(&map, quarters + 512 * i, arrived + i, 128 * blockIdx.x + 64 * (i % 2),
                      128 * blockIdx.y + 64 * (i / 2));
        }
    }
    __syncthreads();

    unsigned magnitudes[2] = {};
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        wait_barrier(arrived + i);
        accumulate_quarter(quarters + 512 * i, magnitudes);
    }

    // The larger half of each word, as the bits of an FP32 value, is the maximum of its thread.
    const unsigned warp = threadIdx.x / 32;
    #pragma unroll
    for (unsigned side = 0; side < 2; ++side) {
        const unsigned word = magnitudes[side];
        const unsigned value = __reduce_max_sync(0xffffffffu, max(word << 16, word & 0xffff0000u));
        if (threadIdx.x % 32 == 0) warp_maxima[4 * side + warp] = value;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned original = 0, transformed = 0;
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            original = max(original, warp_maxima[i]);
            transformed = max(transformed, warp_maxima[4 + i]);
        }
        const Counter tile = Counter(blockIdx.y) * gridDim.x + blockIdx.x;
        original_maxima[tile] = __uint_as_float(original);
        transformed_maxima[tile] = __uint_as_float(transformed);
    }
}

// Launch (N / 128, ceil(M / 1024), 1) blocks of 512 threads with sizeof(CombinedPairShared) bytes of
// dynamic shared memory, with a rank-3 tensor map of [1, M, N] BF16 elements in tiles of 64 columns
// and 128 rows and the 128-byte swizzle. M and N are multiples of 128, both element arrays are
// 32-byte aligned and both scale arrays use the tiled order. The maxima are those of the original
// and the transformed matrix. Warp 0 copies tiles, warp 1 issues the transform, warps 4 to 11 pack
// the rows and warps 12 to 15 pack the transformed columns.
extern "C" __global__ void __launch_bounds__(512, 1) ryft_nvfp4_pair_combined(
    const __grid_constant__ TensorMap map, const float* original_maximum, const float* transformed_maximum,
    Byte* elements, Byte* scales, Byte* transposed_elements, Byte* transposed_scales, unsigned rows,
    unsigned columns
) {
    pair_combined<false>(
        map, original_maximum, transformed_maximum, nullptr, elements, scales, transposed_elements,
        transposed_scales, rows, columns);
}

// Launch like ryft_nvfp4_pair_combined. The two words of `state` are the seed and the offset of the
// Philox generator, and both orientations round stochastically with its draws.
extern "C" __global__ void __launch_bounds__(512, 1) ryft_nvfp4_pair_combined_stochastic(
    const __grid_constant__ TensorMap map, const float* original_maximum, const float* transformed_maximum,
    const Counter* state, Byte* elements, Byte* scales, Byte* transposed_elements, Byte* transposed_scales,
    unsigned rows, unsigned columns
) {
    pair_combined<true>(
        map, original_maximum, transformed_maximum, state, elements, scales, transposed_elements,
        transposed_scales, rows, columns);
}
