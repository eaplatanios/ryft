// Compare independent worker assignments and copy windows on the same ragged channel statistics.
// This control measures the case for changing the kernel contract. It does not time the Ryft runtime.

#include <cuda_pipeline.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace {
constexpr int channels = 128;
constexpr int warmups = 8;
constexpr int samples = 40;
enum Policy { direct, cyclic, chunked, bucketed, tickets, pair, eight, continuous, policies };
constexpr const char* names[] = {"direct", "cyclic", "chunked", "bucketed", "tickets", "pair", "eight", "continuous"};

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s failed with %s\n", operation, cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CHECK(expr) check((expr), #expr)

// The claim owns only the task index. Each worker can finish independently. One extra claim retires each worker.
__device__ unsigned claim(unsigned* counter) {
    __shared__ unsigned task;
    __syncthreads();
    if (threadIdx.x == 0) task = atomicAdd(counter, 1u);
    __syncthreads();
    return task;
}

// Each thread owns two slots for its own channel. The final wait releases both slots at every window boundary.
template <int window>
__device__ void accumulate(const float* rows, int count, float& sum, float& squares) {
    __shared__ float slots[2][channels];
    const int lane = threadIdx.x;
    for (int first = 0; first < count; first += window) {
        const int end = min(first + window, count);
        __pipeline_memcpy_async(&slots[0][lane], &rows[first * channels + lane], sizeof(float));
        __pipeline_commit();
        int slot = 0;
        for (int next = first + 1; next < end; ++next) {
            __pipeline_memcpy_async(&slots[1 - slot][lane], &rows[next * channels + lane], sizeof(float));
            __pipeline_commit();
            __pipeline_wait_prior(1);
            const float value = slots[slot][lane];
            sum += value;
            squares += value * value;
            slot = 1 - slot;
        }
        __pipeline_wait_prior(0);
        const float value = slots[slot][lane];
        sum += value;
        squares += value * value;
    }
}

struct Buffers {
    int* offsets;
    int* order;
    float* rows;
    float2* output;
    unsigned* counter;
    unsigned* visits;
};

template <Policy policy, bool audit>
__global__ void statistics(Buffers data, unsigned tasks) {
    constexpr unsigned chunk = policy == chunked ? 2 : 1;
    unsigned position = policy == tickets ? claim(data.counter) : blockIdx.x * chunk;
    while (position < tasks) {
        for (unsigned offset = 0; offset < chunk && position + offset < tasks; ++offset) {
            const unsigned task = policy == bucketed ? data.order[position + offset] : position + offset;
            if (audit && threadIdx.x == 0) atomicAdd(data.visits + task, 1u);
            const int first = data.offsets[task];
            const int count = data.offsets[task + 1] - first;
            const float* rows = data.rows + first * channels;
            float sum = 0.0f, squares = 0.0f;
            if constexpr (policy >= pair) {
                accumulate<policy == pair ? 2 : policy == eight ? 8 : 256>(rows, count, sum, squares);
            } else {
                for (int row = 0; row < count; ++row) {
                    const float value = rows[row * channels + threadIdx.x];
                    sum += value;
                    squares += value * value;
                }
            }
            data.output[task * channels + threadIdx.x] = make_float2(sum, squares);
        }
        if constexpr (policy == direct || policy >= pair) break;
        position = policy == tickets ? claim(data.counter) : position + gridDim.x * chunk;
    }
}

// Long segments repeat periodically, creating long runs on selected cyclic workers. A changed generation shifts the
// costly rows to different owners. All integer sums and squares fit exactly in `F32`.
struct Input {
    std::vector<int> offsets{0};
    std::vector<float> rows;
    std::vector<float2> expected;

    Input(int tasks, int generation) : expected(tasks * channels) {
        for (int task = 0; task < tasks; ++task) {
            const int index = task + 13 * generation;
            const int count = index % 64 == 0 ? 255 : index % 16 == 0 ? 63 : index % 4 == 0 ? 15 : (index * 3) % 7;
            offsets.push_back(offsets.back() + count);
            for (int row = 0; row < count; ++row) {
                for (int channel = 0; channel < channels; ++channel) {
                    const int value = (index * 3 + row * 7 + channel * 11) % 61 - 30;
                    rows.push_back(static_cast<float>(value));
                    float2& result = expected[task * channels + channel];
                    result.x += value;
                    result.y += value * value;
                }
            }
        }
    }
};

template <typename T>
T* allocate(size_t count) {
    T* pointer;
    CHECK(cudaMalloc(&pointer, std::max<size_t>(1, count) * sizeof(T)));
    return pointer;
}

template <typename T>
void upload(T* destination, const std::vector<T>& values) {
    if (!values.empty()) {
        CHECK(cudaMemcpy(destination, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
}

template <bool audit>
void measure(int tasks, int workers, bool reverse, bool fresh) {
    using Clock = std::chrono::steady_clock;
    const Input inputs[] = {Input(tasks, 0), Input(tasks, 1)};
    Buffers data{allocate<int>(tasks + 1), allocate<int>(tasks),
                 allocate<float>(std::max(inputs[0].rows.size(), inputs[1].rows.size())),
                 allocate<float2>(tasks * channels), allocate<unsigned>(1), allocate<unsigned>(tasks)};
    std::vector<float2> actual(tasks * channels);
    std::vector<unsigned> visits(tasks);
    std::vector<int> order(tasks);
    const size_t bytes = actual.size() * sizeof(float2);
    const auto prepare = [&](const Input& input, bool bucket) {
        upload(data.offsets, input.offsets);
        upload(data.rows, input.rows);
        if (bucket) {
            std::iota(order.begin(), order.end(), 0);
            const auto& offsets = input.offsets;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                return offsets[a + 1] - offsets[a] > offsets[b + 1] - offsets[b];
            });
            upload(data.order, order);
        }
    };

    for (int round = audit ? 0 : -warmups; round < (audit ? 2 : samples); ++round) {
        const int generation = (round + warmups) % 2;
        const Input& input = inputs[generation];
        if (!fresh) prepare(input, true);
        for (int slot = 0; slot < policies; ++slot) {
            const int index = (slot + round + warmups) % policies;
            const Policy policy = static_cast<Policy>(reverse ? policies - 1 - index : index);
            if (audit) CHECK(cudaMemset(data.visits, 0, tasks * sizeof(unsigned)));
            CHECK(cudaMemset(data.output, 0xff, bytes));
            CHECK(cudaDeviceSynchronize());

            const auto start = Clock::now();
            if (fresh) prepare(input, policy == bucketed);
            if (policy == tickets) CHECK(cudaMemset(data.counter, 0, sizeof(unsigned)));
            const int blocks = policy == direct || policy >= pair ? std::max(tasks, 1) : workers;
            switch (policy) {
#define LAUNCH(name) case name: statistics<name, audit><<<blocks, channels>>>(data, tasks); break
                LAUNCH(direct);
                LAUNCH(cyclic);
                LAUNCH(chunked);
                LAUNCH(bucketed);
                LAUNCH(tickets);
                LAUNCH(pair);
                LAUNCH(eight);
                LAUNCH(continuous);
#undef LAUNCH
                default: std::abort();
            }
            CHECK(cudaGetLastError());
            CHECK(cudaDeviceSynchronize());
            if (fresh && tasks) CHECK(cudaMemcpy(actual.data(), data.output, bytes, cudaMemcpyDeviceToHost));
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();

            if (!fresh && tasks) CHECK(cudaMemcpy(actual.data(), data.output, bytes, cudaMemcpyDeviceToHost));
            if (tasks && std::memcmp(actual.data(), input.expected.data(), bytes) != 0) {
                std::fprintf(stderr, "incorrect output for %s at round %d\n", names[policy], round);
                std::exit(1);
            }
            if (audit) {
                if (tasks) {
                    CHECK(cudaMemcpy(visits.data(), data.visits, tasks * sizeof(unsigned), cudaMemcpyDeviceToHost));
                }
                if (!std::all_of(visits.begin(), visits.end(), [](unsigned count) { return count == 1; })) std::abort();
                if (policy == tickets) {
                    unsigned counter;
                    CHECK(cudaMemcpy(&counter, data.counter, sizeof(unsigned), cudaMemcpyDeviceToHost));
                    if (counter != static_cast<unsigned>(tasks + workers)) std::abort();
                }
            } else if (round >= 0) {
                std::printf("%d,%d,%s,%d,%d,%s,%lld\n", tasks, workers, fresh ? "fresh" : "resident", round,
                            generation, names[policy], static_cast<long long>(elapsed));
            }
        }
    }

    CHECK(cudaFree(data.visits));
    CHECK(cudaFree(data.counter));
    CHECK(cudaFree(data.output));
    CHECK(cudaFree(data.rows));
    CHECK(cudaFree(data.order));
    CHECK(cudaFree(data.offsets));
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 || (std::strcmp(argv[1], "forward") && std::strcmp(argv[1], "reverse"))) {
        std::fprintf(stderr, "usage: workers forward|reverse\n");
        return 1;
    }
    const bool reverse = std::strcmp(argv[1], "reverse") == 0;
    cudaDeviceProp device;
    CHECK(cudaGetDeviceProperties(&device, 0));
    if (device.major < 8) return 1;
    const int workers = 4 * device.multiProcessorCount;
    std::printf("tasks,workers,mode,round,generation,policy,elapsed_ns\n");
    measure<true>(0, workers, reverse, true);
    measure<true>(17, workers, reverse, true);
    for (int tasks : {workers + 13, 16 * workers + 13}) {
        measure<true>(tasks, workers, reverse, true);
        measure<false>(tasks, workers, reverse, false);
        measure<false>(tasks, workers, reverse, true);
    }
}
