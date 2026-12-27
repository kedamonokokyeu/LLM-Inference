/*
Operations. Free functions to separate storing data from calculation processes.
*/

#pragma once
#include <stdexcept>
#include "tensor.h"

inline Tensor matmul(const Tensor& left, const Tensor& right) {
    if (left.shape.size() != 2 || right.shape.size() != 2) {
        throw std::invalid_argument("matmul needs two 2D tensors");
    }
    std::size_t num_rows = left.shape[0];
    std::size_t inner_dim = left.shape[1];
    std::size_t num_cols = right.shape[1];
    if (right.shape[0] != inner_dim) {
        throw std::invalid_argument("matmul inner dimensions must match");
    }

    Tensor result({num_rows, num_cols});  // starts all zeros
    const float* left_data = left.data.data();      // raw pointers: no bounds check per access
    const float* right_data = right.data.data();    // the * act as pointers, so that there's no need to call the at() function
    float* result_data = result.data.data();

    // loop order row -> k -> col: the inner loop walks right and result
    // left-to-right along a row, i.e. through consecutive memory addresses
    // CPU cache reads data from RAM. and loas a chunk of nearby bytes into its cache, so accessing consecutive memory addresses is faster than jumping around memory
    for (std::size_t row = 0; row < num_rows; ++row) {
        for (std::size_t k = 0; k < inner_dim; ++k) {
            float left_value = left_data[row * inner_dim + k];  // fixed for the whole inner loop
            const float* right_row = right_data + k * num_cols;
            float* result_row = result_data + row * num_cols;
            for (std::size_t col = 0; col < num_cols; ++col) {
                result_row[col] += left_value * right_row[col];
            }
        }
    }
    return result;
}


inline Tensor add(const Tensor& left, const Tensor& right) {
    if (left.shape != right.shape) {
        throw std::invalid_argument("add needs tensors of the same shape");
    }
    Tensor result(left.shape);
    for (std::size_t i = 0; i < left.data.size(); ++i) {
        result.data[i] = left.data[i] + right.data[i];
    }
    return result;
}

inline Tensor scale(const Tensor& input, float factor) {
    Tensor result(input.shape);
    for (std::size_t i = 0; i < input.data.size(); ++i) {
        result.data[i] = input.data[i] * factor;
    }
    return result;
}

// OPERATIONS -- for attention (for NN to determine how much earlier tokens matter)
// ATTENTION LAYER -- assigns learned importance weights to different input elements 
// determines how important each part of an input sequence is relative to others
// One linear layer has Query set (what information to look for), Key set (what information to offer), Value set (what info to pass along)
// Swap rows and columns: [rows, cols] -> [cols, rows].

// each head performs Q times transpose of K, divided by sqrt(64)
inline Tensor transpose(const Tensor& input) {
    if (input.shape.size() != 2) {
        throw std::invalid_argument("transpose needs a 2D input");
    }
    std::size_t num_rows = input.shape[0];
    std::size_t num_cols = input.shape[1];
    Tensor result({num_cols, num_rows});
    for (std::size_t row = 0; row < num_rows; ++row) {
        for (std::size_t col = 0; col < num_cols; ++col) {
            result.at(col, row) = input.at(row, col);
        }
    }
    return result;
}

// rather than doing attention once using all 768 numbers split into groups called attention heads
// each head independently deatermines which tokens to focus on
inline Tensor slice_columns(const Tensor& input, std::size_t start_col, std::size_t num_cols) {
    /*
    Copies columns into smaller tensors.
    */
    if (input.shape.size() != 2) {
        throw std::invalid_argument("slice_columns needs a 2D input");
    }
    if (start_col + num_cols > input.shape[1]) {
        throw std::out_of_range("slice_columns: columns past the end of the input");
    }
    std::size_t num_rows = input.shape[0];
    Tensor result({num_rows, num_cols});
    for (std::size_t row = 0; row < num_rows; ++row) {
        for (std::size_t col = 0; col < num_cols; ++col) {
            result.at(row, col) = input.at(row, start_col + col);
        }
    }
    return result;
}