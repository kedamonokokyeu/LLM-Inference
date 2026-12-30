/*
GPT-2 operations.
C++ engine picks the GPU ersion when gien DeviceTensors.
*/

#pragma once

#include <cstddef>
#include <stdexcept>

#include <cuda_runtime.h>

#include "cuda_check.cuh"
#include "device_tensor.cuh"

constexpr int kThreadsPerBlock = 256;  // allows the evaluation of functions and variables at compile time

// enough blocks needed to cover every element, rounded up
inline int num_blocks_for(std::size_t num_elements) {
    // type conversion into integer (whole number for blocks)
    return static_cast<int>((num_elements + kThreadsPerBlock - 1) / kThreadsPerBlock);
}

// ----------------------------------------- KERNELS (run on GPU)
__global__ void add_kernel(const float* left, const float* right, float* result, std::size_t num_elements) {
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < num_elements) {
        result[index] = left[index] + right[index];
    }
}

__global__ void scale_kernel(const float* input, float factor, float* result, std::size_t num_elements) {
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < num_elements) {
        result[index] = input[index] * factor;
    }
}

__global__ void gelu_kernel(const float* input, float* result, std::size_t num_elements) {
    /* GELU(x) ≈ 0.5 * x * (1 + tanh(0.7978845608 * (x + 0.044715 * x³))) */
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < num_elements) {
        const float sqrt_two_over_pi = 0.7978845608f;
        float x = input[index];
        float inner = sqrt_two_over_pi * (x + 0.044715f * x * x * x);
        result[index] = 0.5f * x * (1.0f + tanhf(inner));
    }
}

// ----------------------------- wrappers that run on CPU and launch the kernels

inline DeviceTensor add(const DeviceTensor& left, const DeviceTensor& right) {
    if (left.shape != right.shape) {
        throw std::invalid_argument("add needs tensors of the same shape");
    }
    DeviceTensor result(left.shape);
    add_kernel<<<num_blocks_for(result.num_elements), kThreadsPerBlock>>>(left.device_data, right.device_data, result.device_data, result.num_elements);
    CUDA_CHECK(cudaGetLastError()); // error state for each thread
    return result;
}

inline DeviceTensor scale(const DeviceTensor& input, float factor) {
    DeviceTensor result(input.shape);
    scale_kernel<<<num_blocks_for(result.num_elements), kThreadsPerBlock>>>(input.device_data, factor, result.device_data, result.num_elements);
    CUDA_CHECK(cudaGetLastError());
    return result;
}

inline DeviceTensor gelu(const DeviceTensor& input) {
    DeviceTensor result(input.shape);
    gelu_kernel<<<num_blocks_for(result.num_elements), kThreadsPerBlock>>>(input.device_data, result.device_data, result.num_elements);
    CUDA_CHECK(cudaGetLastError());
    return result;
}

