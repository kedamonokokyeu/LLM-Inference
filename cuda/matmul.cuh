/*
Naive version of matrix multiplication.
- compare against the CPU version
- then apply tile implementation
*/

#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include "cuda_check.cuh"
#include "device_tensor.cuh"

constexpr int kMatmulTileSize = 16;  // each block is 16 x 16 square of threads, so 256 threads

// result[num_rows, num_cols] = left[num_rows, inner_dim] x right[inner_dim, num_cols]
__global__ void matmul_naive_kernel(const float* left, const float* right, float* result, int num_rows, int inner_dim, int num_cols) {
    /*
    Can represent threads as 1D, 2D, or 3D. Using IDX of x and y is for 2D (and x, y, and z for 3D representations).
    inner_dim = number of multiplications needed to calculate each element
    */
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < num_rows && col < num_cols) {
        float sum = 0.0f;
        for (int k = 0; k < inner_dim; ++k) {
            // can index directly into a pointer
            sum += left[row * inner_dim + k] * right[k * num_cols + col];
        }
        result[row * num_cols + col] = sum;
    }
}

inline void matmul_into(const DeviceTensor& left, const DeviceTensor& right, DeviceTensor& result) {
    /*
    Reuses an already allocated output tensor.
    */
    if (left.shape.size() != 2 || right.shape.size() != 2) {
        throw std::invalid_argument("matmul needs 2D tensors");
    }
    if (left.shape[1] != right.shape[0]) {
        throw std::invalid_argument("matmul inner dimensions must match");
    }
    if (result.shape != std::vector<std::size_t>{left.shape[0], right.shape[1]}) {
        throw std::invalid_argument("matmul result has the wrong shape");
    }
    int num_rows = static_cast<int>(left.shape[0]);
    int inner_dim = static_cast<int>(left.shape[1]);
    int num_cols = static_cast<int>(right.shape[1]);

    // dim3 = CUDA type that stores integer in 3 dimensions (e.g., dim3 example(4, 3, 1))
    // omitting arguments defaults those arguments to 1
    // e.g., dim3 threads_per_block(16, 16) means "organize each block into 16 columns and 16 rows of threads"
    dim3 threads_per_block(kMatmulTileSize, kMatmulTileSize);
    dim3 num_blocks((num_cols + kMatmulTileSize - 1) / kMatmulTileSize,
                    (num_rows + kMatmulTileSize - 1) / kMatmulTileSize);

    // result.device_data is a pointer to the already allocated GPU memory, and fills it in
    matmul_naive_kernel<<<num_blocks, threads_per_block>>>(
        left.device_data, right.device_data, result.device_data, num_rows, inner_dim, num_cols
    );
    CUDA_CHECK(cudaGetLastError());
}

inline DeviceTensor matmul(const DeviceTensor& left, const DeviceTensor& right) {
    if (left.shape.size() != 2 || right.shape.size() != 2) {
        throw std::invalid_argument("matmul needs 2D tensors"); // check before reading shape[1]
    }
    DeviceTensor result({left.shape[0], right.shape[1]}); // result tensor that matmul_into can write into
    matmul_into(left, right, result);
    return result;
}