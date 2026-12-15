// Two ranks on one host. Every invocation completes before returning. All resident allocations belong to the rank that
// creates them. NCCL alone has access to the peer's storage.

#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <nccl.h>

#include <cstdio>
#include <cstdlib>

namespace {
void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s failed with %s\n", operation, cudaGetErrorString(status));
        std::exit(1);
    }
}

void check(ncclResult_t status, const char* operation) {
    if (status != ncclSuccess) {
        std::fprintf(stderr, "%s failed with %s\n", operation, ncclGetErrorString(status));
        std::exit(1);
    }
}

void check(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "%s failed with cuBLAS status %d\n", operation, static_cast<int>(status));
        std::exit(1);
    }
}

#define CHECK(expr) check((expr), #expr)

struct Rank {
    cudaStream_t communication;
    cudaStream_t compute;
    cudaEvent_t received;
    cublasHandle_t blas;
    void* left[2];
    void* right;
    unsigned short* gathered;
    float* product;
    size_t initial_free;
};

Rank ranks[2];
ncclComm_t communicators[2];
int width;
size_t count;

// cuBLAS column-major B^T A^T writes the row-major product directly, including its rank offset.
void product(Rank& rank, const void* left, int rows, size_t offset) {
    const float alpha = 1.0f, beta = 0.0f;
    CHECK(cublasGemmEx(rank.blas, CUBLAS_OP_N, CUBLAS_OP_N, width, rows, width,
                       &alpha, rank.right, CUDA_R_16BF, width, left, CUDA_R_16BF, width,
                       &beta, rank.product + offset, CUDA_R_32F, width,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
}  // namespace

extern "C" void initialize(int size, int* versions) {
    int devices = 0;
    CHECK(cudaGetDeviceCount(&devices));
    if (devices != 2 || size <= 0 || size > 8192) {
        std::fprintf(stderr, "expected two visible devices and a tile size in 1..8192\n");
        std::exit(1);
    }

    width = size;
    count = static_cast<size_t>(size) * size;
    for (int i = 0; i < 2; ++i) {
        CHECK(cudaSetDevice(i));
        auto& rank = ranks[i];
        size_t total;
        CHECK(cudaMemGetInfo(&rank.initial_free, &total));
        CHECK(cudaStreamCreateWithFlags(&rank.communication, cudaStreamNonBlocking));
        CHECK(cudaStreamCreateWithFlags(&rank.compute, cudaStreamNonBlocking));
        CHECK(cudaEventCreateWithFlags(&rank.received, cudaEventDisableTiming));
        CHECK(cublasCreate(&rank.blas));
        CHECK(cublasSetStream(rank.blas, rank.compute));

        for (auto& input : rank.left) CHECK(cudaMalloc(&input, 2 * count));
        CHECK(cudaMalloc(&rank.right, 2 * count));
        CHECK(cudaMalloc(reinterpret_cast<void**>(&rank.gathered), 4 * count));
        CHECK(cudaMalloc(reinterpret_cast<void**>(&rank.product), 8 * count));
    }

    CHECK(ncclCommInitAll(communicators, 2, nullptr));
    CHECK(ncclGetVersion(&versions[0]));
    CHECK(cudaRuntimeGetVersion(&versions[1]));
    CHECK(cudaDriverGetVersion(&versions[2]));
    CHECK(cudaSetDevice(1));
    CHECK(cublasGetVersion(ranks[1].blas, &versions[3]));
}

extern "C" void upload(int i, const void* first, const void* second, const void* right) {
    CHECK(cudaSetDevice(i));
    auto& rank = ranks[i];
    CHECK(cudaMemcpy(rank.left[0], first, 2 * count, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(rank.left[1], second, 2 * count, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(rank.right, right, 2 * count, cudaMemcpyHostToDevice));
    CHECK(cudaDeviceSynchronize());
}

// Scrub destinations between validation generations. All-ones patterns are NaNs in both formats.
extern "C" void poison() {
    for (int i = 0; i < 2; ++i) {
        CHECK(cudaSetDevice(i));
        CHECK(cudaMemset(ranks[i].gathered, 0xff, 4 * count));
        CHECK(cudaMemset(ranks[i].product, 0xff, 8 * count));
        CHECK(cudaDeviceSynchronize());
    }
}

// 0 = whole product, 1 = serialized rank tiles, 2 = local rank tile concurrent with the gather.
extern "C" void execute(int mode, int generation) {
    CHECK(ncclGroupStart());
    for (int i = 0; i < 2; ++i) {
        CHECK(cudaSetDevice(i));
        auto& rank = ranks[i];
        CHECK(ncclAllGather(rank.left[generation], rank.gathered, count, ncclBfloat16,
                            communicators[i], rank.communication));
    }
    CHECK(ncclGroupEnd());

    for (int i = 0; i < 2; ++i) {
        CHECK(cudaSetDevice(i));
        auto& rank = ranks[i];
        CHECK(cudaEventRecord(rank.received, rank.communication));
        if (mode != 2) CHECK(cudaStreamWaitEvent(rank.compute, rank.received, 0));

        if (mode == 0) {
            product(rank, rank.gathered, 2 * width, 0);
        } else {
            // The local tile is immutable and is shared for reading with the communication stream.
            product(rank, rank.left[generation], width, i * count);
            if (mode == 2) CHECK(cudaStreamWaitEvent(rank.compute, rank.received, 0));
            const size_t remote = (1 - i) * count;
            product(rank, rank.gathered + remote, width, remote);
        }
    }

    // Queue both ranks before synchronizing. Each compute stream has waited for its receive event, so successful
    // completion covers the gather, both output tiles and every outstanding input read.
    for (int i = 0; i < 2; ++i) {
        CHECK(cudaSetDevice(i));
        CHECK(cudaStreamSynchronize(ranks[i].compute));
    }
}

extern "C" long long download(int i, void* first, void* second, void* right, void* gathered, void* result) {
    CHECK(cudaSetDevice(i));
    auto& rank = ranks[i];
    CHECK(cudaMemcpy(first, rank.left[0], 2 * count, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(second, rank.left[1], 2 * count, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(right, rank.right, 2 * count, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(gathered, rank.gathered, 4 * count, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(result, rank.product, 8 * count, cudaMemcpyDeviceToHost));

    size_t available, total;
    CHECK(cudaMemGetInfo(&available, &total));
    return static_cast<long long>(rank.initial_free) - static_cast<long long>(available);
}

extern "C" void close_ranks() {
    // Both ranks have synchronized against their receive events before either communicator is destroyed.
    for (int i = 0; i < 2; ++i) {
        CHECK(cudaSetDevice(i));
        CHECK(ncclCommDestroy(communicators[i]));
    }
    for (int i = 0; i < 2; ++i) {
        CHECK(cudaSetDevice(i));
        auto& rank = ranks[i];
        CHECK(cublasDestroy(rank.blas));
        CHECK(cudaEventDestroy(rank.received));
        CHECK(cudaStreamDestroy(rank.compute));
        CHECK(cudaStreamDestroy(rank.communication));
        for (auto input : rank.left) CHECK(cudaFree(input));
        CHECK(cudaFree(rank.right));
        CHECK(cudaFree(rank.gathered));
        CHECK(cudaFree(rank.product));
    }
}
