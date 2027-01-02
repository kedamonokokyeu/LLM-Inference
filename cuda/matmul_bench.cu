/*
Benchmark GPU matmul kernels and compare against cuBLAS (NVIDIA's tuned library).
cuBLAS already has optimized CUDA kernels for linear algebra. 

The first comparison is the naive implementation vs cuBLAS's version, and then after implementing
other optimization techniques (e.g., tiling), we recompare.

The benchmark reports milliseconds, GFLOPS, and each kernel's speed as a percentage of cuBLAS.

GFLOPS -- how many billions of floating-point calculations a processor performs per second.
*/

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cublas_v2.h>

#include "matmul.cuh"

// another macro
// cublasStatus_t is a data type that tells whether a cuBLAS operation succeeded or not
#define CUBLAS_CHECK(call)                                                    \
    do {                                                                      \
        cublasStatus_t status = (call);                                       \
        if (status != CUBLAS_STATUS_SUCCESS) {                                \
            std::fprintf(stderr, "cuBLAS error %d at %s:%d\n",                \
                         static_cast<int>(status), __FILE__, __LINE__);       \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)


// cuBLAS uses column-major storage, but the tensors written are row-major
// row-major matrix transposed = column-major, (left * right)^T = right^T x left^T
// using cuBLAS for right x left (swapped) = row-major result
void cublas_matmul_into(cublasHandle_t handle, const DeviceTensor& left, const DeviceTensor& right, DeviceTensor& result) {
    int num_rows = static_cast<int>(left.shape[0]);
    int inner_dim = static_cast<int>(left.shape[1]);
    int num_cols = static_cast<int>(right.shape[1]);
    const float alpha = 1.0f;  // result = alpha * (left x right) + beta * result
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             num_cols, num_rows, inner_dim,
                             &alpha,
                             right.device_data, num_cols,
                             left.device_data, inner_dim,
                             &beta,
                             result.device_data, num_cols));
}

template <typename GpuWork>                                       // template takes in any data type (a generic function)
float average_milliseconds(GpuWork run_once, int num_repeats) {
    run_once();                          // execute operation once
    CUDA_CHECK(cudaDeviceSynchronize()); // wait for GPU to finish

    cudaEvent_t start, stop;             // event handle
    CUDA_CHECK(cudaEventCreate(&start)); // creates the event and stores the handles
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start)); // start marker into GPU's exeution stream
    for (int repeat = 0; repeat < num_repeats; ++repeat) {
        run_once();
    }
    CUDA_CHECK(cudaEventRecord(stop));   // record end marker
    CUDA_CHECK(cudaEventSynchronize(stop));  // wait until the GPU reaches the stop marker

    float total_milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_milliseconds, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return total_milliseconds / num_repeats;
}

Tensor make_test_matrix(std::size_t num_rows, std::size_t num_cols, float seed) {
    Tensor matrix({num_rows, num_cols});
    for (std::size_t i = 0; i < matrix.data.size(); ++i) {
        matrix.data[i] = std::sin(seed + 0.37f * i);
    }
    return matrix;
}

float max_abs_difference(const Tensor& expected, const Tensor& actual) {
    float max_difference = 0.0f;
    for (std::size_t i = 0; i < expected.data.size(); ++i) {
        max_difference = std::max(max_difference, std::fabs(expected.data[i] - actual.data[i]));
    }
    return max_difference;
}

void print_result(const char* name, float milliseconds, double flops, double cublas_gflops, float difference) {
    double gflops = flops / (milliseconds * 1e6);  // ms -> s is 1e-3, FLOPS -> GFLOPS is 1e-9
    std::printf("    %-8s: %9.3f ms  %8.1f GFLOPS  (%5.1f%% of cuBLAS, max diff %g)\n",
                name, milliseconds, gflops, 100.0 * gflops / cublas_gflops, difference);
}

void benchmark_shape(cublasHandle_t handle, std::size_t num_rows, std::size_t inner_dim, std::size_t num_cols) {
    DeviceTensor left = upload(make_test_matrix(num_rows, inner_dim, 1.0f));
    DeviceTensor right = upload(make_test_matrix(inner_dim, num_cols, 2.0f));
    DeviceTensor cublas_result({num_rows, num_cols});
    DeviceTensor naive_result({num_rows, num_cols});
    DeviceTensor tiled_result({num_rows, num_cols});

    const int num_repeats = 10;
    float cublas_ms = average_milliseconds([&]() { cublas_matmul_into(handle, left, right, cublas_result); }, num_repeats);
    float naive_ms = average_milliseconds([&]() { matmul_naive_into(left, right, naive_result); }, num_repeats);
    float tiled_ms = average_milliseconds([&]() { matmul_tiled_into(left, right, tiled_result); }, num_repeats);

    // a matmul does one multiply and one add per (row, col, k): 2 * M * N * K floating-point operations
    double flops = 2.0 * num_rows * inner_dim * num_cols;
    double cublas_gflops = flops / (cublas_ms * 1e6);

    Tensor cublas_host = download(cublas_result);
    std::printf("[%5zu x %4zu] x [%4zu x %4zu]\n", num_rows, inner_dim, inner_dim, num_cols);
    std::printf("    cuBLAS  : %9.3f ms  %8.1f GFLOPS\n", cublas_ms, cublas_gflops);
    print_result("naive", naive_ms, flops, cublas_gflops, max_abs_difference(cublas_host, download(naive_result)));
    print_result("tiled", tiled_ms, flops, cublas_gflops, max_abs_difference(cublas_host, download(tiled_result)));

    DeviceTensor register_result({num_rows, num_cols});
    float register_ms = average_milliseconds([&]() { matmul_register_tiled_into(left, right, register_result); }, num_repeats);
    print_result("register", register_ms, flops, cublas_gflops, max_abs_difference(cublas_host, download(register_result)));
}

int main() {
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    benchmark_shape(handle, 5, 768, 2304);      // GPT-2 decode-sized (GPU spends more time waiting for memory than performing calculations)
    benchmark_shape(handle, 1024, 768, 3072);   // GPT-2 MLP over a full 1024-token context
    benchmark_shape(handle, 2048, 2048, 2048);  // testing performance on large matrix

    CUBLAS_CHECK(cublasDestroy(handle));
    return 0;
}