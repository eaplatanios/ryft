// A short-lived Linux worker owns exactly one CUDA context and one direct peer read. The two Python workers
// exchange dedicated VMM allocation descriptors over an inherited socket. No virtual address leaves its process.

#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace {
// A driver error makes local completion uncertain. Terminate this worker without recycling any storage.
// The coordinator rejects both outputs and waits for both processes before starting a fresh group.
void check(CUresult status, const char* operation) {
    if (status != CUDA_SUCCESS) {
        std::fprintf(stderr, "%s failed with CUDA status %d\n", operation, static_cast<int>(status));
        std::_Exit(1);
    }
}

#define CHECK(expr) check((expr), #expr)

struct Rank {
    CUdevice device;
    CUcontext context;
    CUmodule module;
    CUfunction kernel;
    CUdeviceptr local;
    CUdeviceptr remote;
    CUdeviceptr result;
    int length;
    size_t allocation_bytes;
};

Rank worker;

// Each mapping keeps the physical allocation alive independently of the original handle and its exported descriptor.
CUdeviceptr bind_input(CUmemGenericAllocationHandle handle, CUmemAccess_flags access) {
    CUdeviceptr address;
    CHECK(cuMemAddressReserve(&address, worker.allocation_bytes, 0, 0, 0));
    CHECK(cuMemMap(address, worker.allocation_bytes, 0, handle, 0));
    CHECK(cuMemRelease(handle));
    CUmemAccessDesc descriptor{};
    descriptor.location = {CU_MEM_LOCATION_TYPE_DEVICE, worker.device};
    descriptor.flags = access;
    CHECK(cuMemSetAccess(address, worker.allocation_bytes, &descriptor, 1));
    return address;
}
}  // namespace

// The coordinator already checked both NVLink directions and matched the ordered device identifiers.
extern "C" int prepare(int rank, const char* image, const char* symbol, int length) {
    CHECK(cuInit(0));
    CHECK(cuDeviceGet(&worker.device, rank));
    for (auto attribute : {CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                           CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                           CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED}) {
        int value;
        CHECK(cuDeviceGetAttribute(&value, attribute, worker.device));
        const int expected = attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR ? 10 :
                             attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR ? 0 : 1;
        if (value != expected) {
            std::fprintf(stderr, "expected a B200 with CUDA VMM and POSIX descriptor support\n");
            std::_Exit(1);
        }
    }

    CHECK(cuDevicePrimaryCtxRetain(&worker.context, worker.device));
    CHECK(cuCtxSetCurrent(worker.context));
    CHECK(cuModuleLoad(&worker.module, image));
    CHECK(cuModuleGetFunction(&worker.kernel, worker.module, symbol));

    worker.length = length;
    const size_t bytes = length * sizeof(float);
    CHECK(cuMemAlloc(&worker.result, bytes));
    CUmemAllocationProp properties{};
    properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location = {CU_MEM_LOCATION_TYPE_DEVICE, worker.device};
    properties.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    CHECK(cuMemGetAllocationGranularity(&worker.allocation_bytes, &properties, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    if (bytes > worker.allocation_bytes) std::_Exit(1);

    CUmemGenericAllocationHandle handle;
    CHECK(cuMemCreate(&handle, worker.allocation_bytes, &properties, 0));
    int descriptor;
    CHECK(cuMemExportToShareableHandle(&descriptor, handle, properties.requestedHandleTypes, 0));
    worker.local = bind_input(handle, CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
    return descriptor;
}

// The caller closes the descriptor after import. The peer can never write through this mapping.
extern "C" void attach(int peer, int descriptor) {
    CUmemGenericAllocationHandle handle;
    auto file = reinterpret_cast<void*>(static_cast<intptr_t>(descriptor));
    CHECK(cuMemImportFromShareableHandle(&handle, file, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
    CUmemAllocationProp properties{};
    CHECK(cuMemGetAllocationPropertiesFromHandle(&properties, handle));
    CUdevice expected;
    CHECK(cuDeviceGet(&expected, peer));
    if (properties.location.type != CU_MEM_LOCATION_TYPE_DEVICE || properties.location.id != expected) {
        std::fprintf(stderr, "unexpected CUDA allocation owner\n");
        std::_Exit(1);
    }
    worker.remote = bind_input(handle, CU_MEM_ACCESS_FLAGS_PROT_READ);
}

// Finish the copy before sending readiness. Neither rank replaces an input until both kernels finish.
extern "C" void upload(const float* values) {
    CHECK(cuMemcpyHtoD(worker.local, values, worker.length * sizeof(float)));
    CHECK(cuCtxSynchronize());
}

extern "C" void submit(unsigned x, unsigned y, unsigned z, unsigned shared) {
    int stride = 1;
    void* arguments[] = {&worker.local, &worker.length, &stride, &worker.remote, &worker.length, &stride,
                         &worker.result, &worker.length, &stride};
    CHECK(cuLaunchKernel(worker.kernel, 1, 1, 1, x, y, z, shared, nullptr, arguments, nullptr));
}

extern "C" void drain() {
    CHECK(cuCtxSynchronize());
}

extern "C" void download(float* values) {
    CHECK(cuMemcpyDtoH(values, worker.result, worker.length * sizeof(float)));
}

extern "C" void retire() {
    for (auto address : {worker.remote, worker.local}) {
        CHECK(cuMemUnmap(address, worker.allocation_bytes));
        CHECK(cuMemAddressFree(address, worker.allocation_bytes));
    }
    CHECK(cuMemFree(worker.result));
    CHECK(cuModuleUnload(worker.module));
    CHECK(cuCtxSetCurrent(nullptr));
    CHECK(cuDevicePrimaryCtxRelease(worker.device));
}
