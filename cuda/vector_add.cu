/*
Moving the computations like matmul, attention, normalization, etc. from C++ on CPU to GPU via CUDA.
*/

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

// CUDA runtime functions report by returning error codes
// acts as a preprocessor macro 
// (everything CUDA function called, CUDA_CHECK is called to insert error-checking code)
// CUDA reports errors through return codes, not exceptions, so wrap every call.
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t status = (call);                                          \
        if (status != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA error: %s at %s:%d\n",                 \
                         cudaGetErrorString(status), __FILE__, __LINE__);     \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)


// __global__ = runs on the GPU, launched from the CPU. Every thread runs this same function.
__global__ void add_kernel(const float* left, const float* right, float* result, int num_elements) {
    /*
    left: pointer to the first array in GPU memory
    right: pointer to the second array in GPU memory
    result: pointer to the output array in GPU memory
    num_elements: number of elements in each array
    */
    int index = blockIdx.x * blockDim.x + threadIdx.x; // unique global index for a specific thread

    if (index < num_elements) {
        // don't want to launch more GPU threads than there are array elements
        result[index] = left[index] + right[index];
    }
}

int main() {
    const int num_elements = 1 << 20;  // 1048576 = num_elements
    const std::size_t num_bytes = num_elements * sizeof(float);

    // host = CPU memory
    std::vector<float> host_left(num_elements); // stores first input
    std::vector<float> host_right(num_elements); // stores second input
    std::vector<float> host_result(num_elements); // stores output

    // ----------- preparing test data to verify that GPU kernel is working correctly -----------
    for (int i = 0; i < num_elements; ++i) {
        host_left[i] = 0.5f * i;
        host_right[i] = 2.0f;
    }

    // ALLOCATING MEMORY SPACE IN GPU
    float* device_left = nullptr;
    float* device_right = nullptr;
    float* device_result = nullptr;

    // CUDA checks to see if running the CUDA function succeeded
    // check CUDA backend documentation for further context (cudaMalloc allocates memory on GPU)
    CUDA_CHECK(cudaMalloc(&device_left, num_bytes));
    CUDA_CHECK(cudaMalloc(&device_right, num_bytes));
    CUDA_CHECK(cudaMalloc(&device_result, num_bytes));

    // COPY DATA FROM HOST (CPU) TO DEVICE (GPU)
    // for reference, cudaMemcpy(destination, source, size, direction)
    // notice there's no std::vector object on the GPU, because CUDA kernels can access raw arrays through pointers
    CUDA_CHECK(cudaMemcpy(device_left, host_left.data(), num_bytes, cudaMemcpyHostToDevice));  // host_left is the object, host_left.data() returns a float* pointing to the first element of the vector's array (the pointer itself)
    CUDA_CHECK(cudaMemcpy(device_right, host_right.data(), num_bytes, cudaMemcpyHostToDevice));

    // launch: enough 256-thread blocks to cover every element
    const int threads_per_block = 256;
    const int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;
    add_kernel<<<num_blocks, threads_per_block>>>(device_left, device_right, device_result, num_elements);

    CUDA_CHECK(cudaGetLastError()); // errors in launch
    CUDA_CHECK(cudaDeviceSynchronize()); // wait for GPU, catches errors while the kernel ran

    // copying GPU's calculated results back to the CPU memory to compare expected answers
    CUDA_CHECK(cudaMemcpy(host_result.data(), device_result, num_bytes, cudaMemcpyDeviceToHost));  

    // verify against CPU
    float max_error = 0.0f;
    for (int i = 0; i < num_elements; ++i) {
        float expected = host_left[i] + host_right[i];
        max_error = std::max(max_error, std::fabs(host_result[i] - expected)); // absolute value of floating-point number
    }
    std::printf("blocks: %d x %d threads, max error vs CPU: %g\n", num_blocks, threads_per_block, max_error);
    std::printf("%s\n", max_error == 0.0f ? "PASS" : "FAIL");

    // freeing GPU memory
    CUDA_CHECK(cudaFree(device_left));
    CUDA_CHECK(cudaFree(device_right));
    CUDA_CHECK(cudaFree(device_result));
    return 0;
}