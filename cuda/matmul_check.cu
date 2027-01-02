/*
Checks the GPU matmul against the CPU matmul.
*/

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "../ops.h"  // CPU matmul
#include "matmul.cuh"

Tensor make_test_matrix(std::size_t num_rows, std::size_t num_cols, float seed) {
    Tensor matrix({num_rows, num_cols});
    for (std::size_t i = 0; i < matrix.data.size(); ++i) {
        matrix.data[i] = std::sin(seed + 0.37f * i);  // deterministic values in [-1, 1]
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

void check_matmul(std::size_t num_rows, std::size_t inner_dim, std::size_t num_cols) {
    Tensor left = make_test_matrix(num_rows, inner_dim, 1.0f);
    Tensor right = make_test_matrix(inner_dim, num_cols, 2.0f);
    Tensor expected = matmul(left, right);  // CPU

    DeviceTensor device_left = upload(left);
    DeviceTensor device_right = upload(right);
    DeviceTensor naive_result({num_rows, num_cols});
    DeviceTensor tiled_result({num_rows, num_cols});
    matmul_naive_into(device_left, device_right, naive_result);
    matmul_tiled_into(device_left, device_right, tiled_result);

    float naive_difference = max_abs_difference(expected, download(naive_result));
    float tiled_difference = max_abs_difference(expected, download(tiled_result));
    DeviceTensor register_result({num_rows, num_cols});
    matmul_register_tiled_into(device_left, device_right, register_result);
    float register_difference = max_abs_difference(expected, download(register_result));
    bool passed = naive_difference < 1e-3f && tiled_difference < 1e-3f && register_difference < 1e-3f;
    std::printf("[%zu x %zu] x [%zu x %zu]: naive diff %g, tiled diff %g, register diff %g  %s\n",
                num_rows, inner_dim, inner_dim, num_cols, naive_difference, tiled_difference, register_difference,
                passed ? "PASS" : "FAIL");
}

int main() {
    check_matmul(3, 2, 4);       // tiny, smaller than one block
    check_matmul(37, 53, 29);    // not multiples of 16: tests the bounds check
    check_matmul(5, 768, 2304);  // GPT-2 attention projection (c_attn)
    check_matmul(5, 768, 3072);  // GPT-2 MLP expand (c_fc)
    check_matmul(130, 40, 50);   // more than 64 rows: tests several row blocks in the register version
    return 0;
}