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

// ----------------------------------------------- NAIVE IMPLEMENTATION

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

// ----------------------------------------------- SHARED MEMORY TILING

__global__ void matmul_tiled_kernel(const float* left, const float* right, float* result, int num_rows, int inner_dim, int num_cols) {
    /*
    In the naive implementation, a 16 by 16 block would have each value of left (and right) read from slow global memory
    by 16 different threads. This version loads each value into the on-chip shared memory so the 16 threads can reuse it. 
    This results 
    */

    // __shared__ tells CUDA to allocate the specified variables in shared memory
    __shared__ float left_tile[kMatmulTileSize][kMatmulTileSize];
    __shared__ float right_tile[kMatmulTileSize][kMatmulTileSize];

    // position of the thread within the block, so each thread knows which values to load 
    int local_col = threadIdx.x;
    int local_row = threadIdx.y;

    // position of the thread in the entire output matrix
    int col = blockIdx.x * kMatmulTileSize + local_col;
    int row = blockIdx.y * kMatmulTileSize + local_row;

    float sum = 0.0f;

    // rather than just inner_dim / kMatmulTileSize, the + kMatmulTileSize - 1 is to round up the # of tiles
    int num_tiles = (inner_dim + kMatmulTileSize - 1) / kMatmulTileSize;

    for (int tile = 0; tile < num_tiles; ++tile) { // looping through the tiles
        // figuring out which values to load (each thread needs to know which values from the original matrices it should copy into shared memory)
        int left_col = tile * kMatmulTileSize + local_col;
        int right_row = tile * kMatmulTileSize + local_row;

        // load values into shared memory, using the thread positions within the block (each block has its own shared memory)
        // check whether the requested martix element exists --> if it exists, copy it into the tile --> otherwise store 0
        left_tile[local_row][local_col] = (row < num_rows && left_col < inner_dim) ? left[row * inner_dim + left_col] : 0.0f;    // stores 16 x 16 section of left matrix
        right_tile[local_row][local_col] = (right_row < inner_dim && col < num_cols) ? right[right_row * num_cols + col] : 0.0f; // stores 16 x 16 section of right matrix

        __syncthreads(); // must wait until whole block has finished loading both tiles

        // multiply using ONLY shared memory
        for (int k = 0; k < kMatmulTileSize; ++k) {
            sum += left_tile[local_row][k] * right_tile[k][local_col];
        }

        __syncthreads(); // after iteration, threads move on to the next tile, but that overwrites left_tile and right_tile, so all threads must be finished
    }

    // writing the result
    if (row < num_rows && col < num_cols) {
        result[row * num_cols + col] = sum; // row * num_cols + col turns 2D matrix position into an index in flat 1D array
    }
}

// ---------------------------------------- REGISTER + TILING VERSION
constexpr int kRowsPerThread = 4;                                    // each thread computes 4 results
constexpr int kRegisterBlockRows = kMatmulTileSize * kRowsPerThread; // one block covers 64 rows * 16 cols

__global__ void matmul_register_tiled_kernel(const float* left, const float* right, float* result, int num_rows, int inner_dim, int num_cols) {
    /* Each thread will be calculating 4 output values in the same column. */
    __shared__ float left_tile[kRegisterBlockRows][kMatmulTileSize];
    __shared__ float right_tile[kMatmulTileSize][kMatmulTileSize];

    // position in 16 x 16 block
    int local_col = threadIdx.x;
    int local_row = threadIdx.y;

    int col = blockIdx.x * kMatmulTileSize + local_col;    // which output column this thread is responsible for
    int block_first_row = blockIdx.y * kRegisterBlockRows; // tells the thread where its block's output rows begin

    // REGISTER
    // each thread has four sums, we sum all the things to get the output in matrix multiplication
    float sums[kRowsPerThread] = {0.0f, 0.0f, 0.0f, 0.0f};

    int num_tiles = (inner_dim + kMatmulTileSize - 1) / kMatmulTileSize;
    for (int tile = 0; tile < num_tiles; ++tile) {
        // each thread loads 4 values of the taller left tile, and 1 of the right tile
        int left_col = tile * kMatmulTileSize + local_col;
        for (int i = 0; i < kRowsPerThread; ++i) {
            /*
            tile_row: row position inside the 64 x 16 shared-memory tile (store the value in shared memory via this)
            row: corresponding row position in the entire original matrix (read from this)
            */
            int tile_row = local_row + i * kMatmulTileSize;
            int row = block_first_row + tile_row;
            left_tile[tile_row][local_col] = (row < num_rows && left_col < inner_dim) ? left[row * inner_dim + left_col] : 0.0f;
        }
        int right_row = tile * kMatmulTileSize + local_row;
        right_tile[local_row][local_col] = (right_row < inner_dim && col < num_cols) ? right[right_row * num_cols + col] : 0.0f;

        __syncthreads();

        // read each right value from shared memory once into the register, and reuse it for all 4 rows
        for (int k = 0; k < kMatmulTileSize; ++k) {
            float right_value = right_tile[k][local_col]; // right_value is our REGISTER, taken from shared memory, that we reuse
            for (int i = 0; i < kRowsPerThread; ++i) {
                sums[i] += left_tile[local_row + i * kMatmulTileSize][k] * right_value;
            }
        }
        __syncthreads();
    }

    // writing sums into output matrix
    for (int i = 0; i < kRowsPerThread; ++i) {
        int row = block_first_row + local_row + i * kMatmulTileSize;
        if (row < num_rows && col < num_cols) {
            result[row * num_cols + col] = sums[i];
        }
    }
}


// ------------------------------------ helpers
/*
This struct is the return data type for when you pass in three DeviceTensors (the left, right, and result).
It tells whether this results in a valid matrix multiplication and also the number of blocks there are given a specific tile size.
*/

struct MatmulDims {
    int num_rows;
    int inner_dim;
    int num_cols;
};

// validate shape wrapper
inline MatmulDims check_matmul_shapes(const DeviceTensor& left, const DeviceTensor& right, const DeviceTensor& result) {
    if (left.shape.size() != 2 || right.shape.size() != 2) {
        throw std::invalid_argument("matmul needs 2D tensors");
    }
    if (left.shape[1] != right.shape[0]) {
        throw std::invalid_argument("matmul inner dimensions must match");
    }
    if (result.shape != std::vector<std::size_t>{left.shape[0], right.shape[1]}) {
        throw std::invalid_argument("matmul result has wrong shape");
    }
    // returning all dimensions needed for matmul (num_rows, inner_dim, num_cols)
    return {
        static_cast<int>(left.shape[0]),
        static_cast<int>(left.shape[1]),
        static_cast<int>(right.shape[1])
    };
}

// dim3 = CUDA type that stores integer in 3 dimensions (e.g., dim3 example(4, 3, 1))
// omitting arguments defaults those arguments to 1
// e.g., dim3 threads_per_block(16, 16) means "organize each block into 16 columns and 16 rows of threads"
inline dim3 matmul_num_blocks(const MatmulDims& dims) {
    return dim3((dims.num_cols + kMatmulTileSize - 1) / kMatmulTileSize,
                (dims.num_rows + kMatmulTileSize - 1) / kMatmulTileSize);
}


// ------------------------------ wrappers

// reuses an already allocated tensor
inline void matmul_naive_into(const DeviceTensor& left, const DeviceTensor& right, DeviceTensor& result) {
    MatmulDims dims = check_matmul_shapes(left, right, result);
    dim3 threads_per_block(kMatmulTileSize, kMatmulTileSize);
    matmul_naive_kernel<<<matmul_num_blocks(dims), threads_per_block>>>(
        left.device_data, right.device_data, result.device_data, dims.num_rows, dims.inner_dim, dims.num_cols
    );
    CUDA_CHECK(cudaGetLastError());
}

inline void matmul_tiled_into(const DeviceTensor& left, const DeviceTensor& right, DeviceTensor& result) {
    MatmulDims dims = check_matmul_shapes(left, right, result);
    dim3 threads_per_block(kMatmulTileSize, kMatmulTileSize);
    matmul_tiled_kernel<<<matmul_num_blocks(dims), threads_per_block>>>(
      left.device_data, right.device_data, result.device_data, dims.num_rows, dims.inner_dim, dims.num_cols
    );
    CUDA_CHECK(cudaGetLastError());
}

inline void matmul_register_tiled_into(const DeviceTensor& left, const DeviceTensor& right, DeviceTensor& result) {
    MatmulDims dims = check_matmul_shapes(left, right, result);
    dim3 threads_per_block(kMatmulTileSize, kMatmulTileSize);                        // still 16 x 16 = 256 threads
    dim3 num_blocks((dims.num_cols + kMatmulTileSize - 1) / kMatmulTileSize,
                    (dims.num_rows + kRegisterBlockRows - 1) / kRegisterBlockRows);  // but 4x fewer blocks down rows
    matmul_register_tiled_kernel<<<num_blocks, threads_per_block>>>(
        left.device_data, right.device_data, result.device_data, dims.num_rows, dims.inner_dim, dims.num_cols);
    CUDA_CHECK(cudaGetLastError());
}

inline DeviceTensor matmul(const DeviceTensor& left, const DeviceTensor& right) {
    if (left.shape.size() != 2 || right.shape.size() != 2) {
        throw std::invalid_argument("matmul needs 2D tensors");
    }
    DeviceTensor result({left.shape[0], right.shape[1]}); // creating DeviceTensor to write into
    matmul_tiled_into(left, right, result);
    return result;
}
