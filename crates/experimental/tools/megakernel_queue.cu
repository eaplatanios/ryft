// Independent weighted value reductions. Keep the payload identical across schedules. This standalone CUDA
// experiment measures whether a returned ticket is worth adding to Ryft. See kernels/queue.rs for the model.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Index = unsigned;
constexpr Index width = 128;
constexpr Index page_size = 16;
static_assert(sizeof(Index) == 4);

void require(bool success, const char* message) {
    if (!success) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

void check(cudaError_t status) {
    require(status == cudaSuccess, cudaGetErrorString(status));
}

// Empty tasks and empty batches have real storage but no readable elements outside the active range.
template <typename T>
struct Buffer {
    T* data;
    size_t count;
    explicit Buffer(size_t count) : count(count) {
        check(cudaMalloc(&data, std::max(count, size_t{1}) * sizeof(T)));
    }
    explicit Buffer(const std::vector<T>& host) : Buffer(host.size()) {
        if (count) check(cudaMemcpy(data, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { check(cudaFree(data)); }
    std::vector<T> read() const {
        std::vector<T> host(count);
        if (count) check(cudaMemcpy(host.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
};

enum Policy { direct, cyclic, bucketed, chunked, queue, policies };
constexpr const char* names[] = {"direct", "cyclic", "bucketed", "chunked", "queue"};

struct Task {
    Index first;
    Index tokens;
};

struct Work {
    Index count;
    const Task* tasks;
    const Index* order;
    const __nv_bfloat16* weights;
    const __nv_bfloat16* values;
    float* output;
    Index* counter;
    Index* visits;
    Index* owners;
};

template <bool audit>
__device__ void reduce(Work work, Index id) {
    const Task task = work.tasks[id];
    const Index lane = threadIdx.x;
    float sum = 0;
    for (Index i = task.first; i < task.first + task.tokens; ++i) {
        sum = fmaf(float(work.weights[i]), float(work.values[i * width + lane]), sum);
    }
    work.output[id * width + lane] = sum;
    if (audit && lane == 0) {
        atomicAdd(work.visits + id, 1u);
        work.owners[id] = blockIdx.x;
    }
}

template <Policy policy, bool audit>
__global__ void run(Work work) {
    if constexpr (policy == queue) {
        // A device-scope relaxed fetch-add claims an index. The input tape is already immutable. No block
        // polls another block or reads a preceding task's result. Every block also takes one terminal ticket.
        __shared__ Index ticket;
        for (;;) {
            if (threadIdx.x == 0) ticket = atomicAdd(work.counter, 1u);
            __syncthreads();
            const Index id = ticket;
            if (id >= work.count) return;
            reduce<audit>(work, id);
            __syncthreads();
        }
    } else if constexpr (policy == direct) {
        if (blockIdx.x < work.count) reduce<audit>(work, blockIdx.x);
    } else {
        constexpr Index chunk = policy == chunked ? 2 : 1;
        for (Index position = blockIdx.x * chunk; position < work.count; position += gridDim.x * chunk) {
            reduce<audit>(work, policy == bucketed ? work.order[position] : position);
            if (chunk == 2 && position + 1 < work.count) reduce<audit>(work, position + 1);
        }
    }
}

using Kernel = void (*)(Work);
template <bool audit>
constexpr Kernel kernels[] = {
    run<direct, audit>, run<cyclic, audit>, run<bucketed, audit>, run<chunked, audit>, run<queue, audit>
};

template <bool audit>
void launch(int policy, Index blocks, Work work) {
    if (policy == queue) check(cudaMemsetAsync(work.counter, 0, sizeof(Index)));
    kernels<audit>[policy]<<<blocks, width>>>(work);
    check(cudaGetLastError());
}

// In the skewed and clustered cases one eighth of the splits have 32 pages, half are empty and the
// remainder have a partial page. Cyclic assignment concentrates the long splits when the stride aligns.
std::vector<Task> descriptors(const std::string& profile, Index count) {
    std::vector<Task> tasks;
    size_t first = 0;
    for (Index id = 0; id < count; ++id) {
        const Index rank = profile == "clustered" ? id * 8 / count : id % 8;
        const Index pages = profile == "full" ? 4 : (rank == 0 ? 32 : (rank < 4 ? 1 : 0));
        const Index tokens = pages * page_size - (pages == 1 ? 3 : 0);
        require(first + tokens <= std::numeric_limits<Index>::max() / width, "input index overflow");
        tasks.push_back({Index(first), tokens});
        first += tokens;
    }
    return tasks;
}

void compare(const char* profile, Index count, Index workers, const cudaDeviceProp& device, bool reverse, bool smoke) {
    const Index limit = std::numeric_limits<Index>::max();
    require(workers > 0 && workers <= (limit - count) / 2 && count <= limit / width, "invalid counter or stride");
    require(std::max(workers, count) <= Index(device.maxGridSize[0]) && width <= Index(device.maxThreadsPerBlock),
            "invalid launch geometry");
    const auto tasks = descriptors(profile, count);
    const size_t tokens = count ? tasks.back().first + tasks.back().tokens : 0;
    std::vector<__nv_bfloat16> weights(tokens), values(tokens * width);
    std::vector<float> expected(count * width, 0);
    // Dyadic weights and small integral values make each F32 sum exact. Offset the values by task and
    // channel so an erroneous permutation or a skipped tail cannot pass by comparing identical rows.
    for (Index id = 0; id < count; ++id) {
        for (Index offset = 0; offset < tasks[id].tokens; ++offset) {
            const Index i = tasks[id].first + offset;
            const float weight = float(1 + i % 7) / 8;
            weights[i] = weight;
            for (Index lane = 0; lane < width; ++lane) {
                const float value = float(int((id * 17 + offset * 31 + lane * 7) % 251) - 125);
                values[i * width + lane] = value;
                expected[id * width + lane] += weight * value;
            }
        }
    }
    Buffer<Task> input(tasks);
    Buffer<__nv_bfloat16> w(weights), v(values);
    Buffer<float> output(expected.size());
    Buffer<Index> counter(1), visits(count), owners(count), permutation(count);

    check(cudaDeviceSynchronize());
    const auto begin = Clock::now();
    std::vector<Index> order(count);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](Index a, Index b) { return tasks[a].tokens > tasks[b].tokens; });
    if (count) check(cudaMemcpy(permutation.data, order.data(), count * sizeof(Index), cudaMemcpyHostToDevice));
    check(cudaDeviceSynchronize());
    const auto plan_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
    Work work{count, input.data, permutation.data, w.data, v.data, output.data, counter.data, visits.data, owners.data};
    auto blocks = [&](int policy) { return policy == direct ? std::max(count, 1u) : workers; };
    auto validate = [&](int policy) {
        check(cudaDeviceSynchronize());
        if (policy == queue) require(counter.read()[0] == count + workers, "wrong number of terminal claims");
        require(output.read() == expected, "wrong weighted sum");
    };
    auto replay = [&](int policy) {
        // Neither stale output nor a previously exhausted queue may make a second invocation pass.
        check(cudaMemset(counter.data, 0xff, sizeof(Index)));
        for (int i = 0; i < 2; ++i) {
            check(cudaMemset(output.data, 0xff, expected.size() * sizeof(float)));
            launch<false>(policy, blocks(policy), work);
            validate(policy);
        }
    };

    for (int policy = 0; policy < policies; ++policy) {
        check(cudaMemset(output.data, 0xff, expected.size() * sizeof(float)));
        check(cudaMemset(visits.data, 0, count * sizeof(Index)));
        check(cudaMemset(owners.data, 0xff, count * sizeof(Index)));
        launch<true>(policy, blocks(policy), work);
        validate(policy);
        const auto owner = owners.read();
        for (auto n : visits.read()) require(n == 1, "duplicate or missed task");
        std::vector<Index> loads(blocks(policy)), assigned(blocks(policy));
        for (Index i = 0; i < count; ++i) {
            const Index id = policy == bucketed ? order[i] : i;
            require(owner[id] < blocks(policy), "invalid owner");
            const Index worker = (policy == chunked ? i / 2 : i) % blocks(policy);
            require(policy == queue || owner[id] == worker, "invalid static assignment");
            loads[owner[id]] += tasks[id].tokens;
            assigned[owner[id]]++;
        }
        std::printf("audit,%s,%u,%u,%s,%u,%zu,%td,%td,%u,%u,%lld\n", profile, count, workers, names[policy],
                    blocks(policy), tokens, std::count(assigned.begin(), assigned.end(), 0),
                    std::count(loads.begin(), loads.end(), 0), *std::max_element(loads.begin(), loads.end()),
                    policy == queue ? count + workers : 0, policy == bucketed ? (long long)plan_ns : 0);
        replay(policy);
    }
    if (smoke) return;

    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    // Rotate all five policies and alternate direction. Time reset and the block joins with each queue
    // invocation. The resident static plans are reusable. Their one-time preparation is recorded above.
    constexpr int batch = 8;
    for (int round = -10; round < 50; ++round) {
        for (int slot = 0; slot < policies; ++slot) {
            const int offset = ((round % 2 != 0) != reverse) ? policies - slot - 1 : slot;
            const int policy = (round + 10 + offset) % policies;
            check(cudaEventRecord(start));
            for (int i = 0; i < batch; ++i) launch<false>(policy, blocks(policy), work);
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            float elapsed;
            check(cudaEventElapsedTime(&elapsed, start, end));
            if (round >= 0) {
                std::printf("sample,%s,%u,%u,%s,%d,%d,%.1f\n", profile, count, workers, names[policy], round, slot,
                            elapsed * 1e6 / batch);
            }
        }
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    for (int policy = 0; policy < policies; ++policy) replay(policy);
}
}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc == 2 ? argv[1] : "";
    require(mode == "forward" || mode == "reverse" || mode == "smoke", "expected forward, reverse or smoke");
    cudaDeviceProp device;
    check(cudaGetDeviceProperties(&device, 0));
    std::printf("device,%s,%d,%d,%d\n", device.name, device.major, device.minor, device.multiProcessorCount);
    for (int policy = 0; policy < policies; ++policy) {
        cudaFuncAttributes attributes;
        int resident;
        check(cudaFuncGetAttributes(&attributes, kernels<false>[policy]));
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernels<false>[policy], width, 0));
        std::printf("resources,%s,%d,%zu,%zu,%d\n", names[policy], attributes.numRegs, attributes.sharedSizeBytes,
                    attributes.localSizeBytes, resident);
    }
    const bool reverse = mode == "reverse";
    const bool smoke = mode == "smoke";
    const Index sms = device.multiProcessorCount;
    compare("empty", 0, sms, device, reverse, true);
    compare("skewed", 17, sms * 16, device, reverse, smoke);
    for (Index count : {256u, 4097u}) {
        for (auto profile : {"full", "skewed", "clustered"}) {
            for (Index factor : {1u, 4u, 16u}) compare(profile, count, sms * factor, device, reverse, smoke);
        }
    }
    std::puts("verified");
}
