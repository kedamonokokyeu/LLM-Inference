/*
Transformer layers built from basic operations.
*/

#pragma once

#include <cmath>
#include <limits>
#include <stdexcept>

#include "ops.h"
#include "tensor.h"

inline Tensor layernorm(const Tensor& input, const Tensor& weight, const Tensor& bias, float epsilon = 1e-5f) {
    /*
    Layer normalization (first component of GPT-2 transformer).
    Keeps the values flowing through the neural network on a manageable scale. 
    Transforms values with mean = 0 and variance = 1, before applying weights + biases.
    */
    if (input.shape.size() != 2) {
        throw std::invalid_argument("layernorm needs a 2D input");
    }
    std::size_t num_rows = input.shape[0];
    std::size_t row_length = input.shape[1];
    if (weight.data.size() != row_length || bias.data.size() != row_length) {
        throw std::invalid_argument("layernorm weight and bias must match the row length");
    }

    Tensor result(input.shape);
    for (std::size_t row = 0; row < num_rows; ++row) {
        float mean = 0.0f;
        for (std::size_t col = 0; col < row_length; ++col) {
            mean += input.at(row, col);
        }
        mean /= row_length;

        float variance = 0.0f;
        for (std::size_t col = 0; col < row_length; ++col) {
            float difference = input.at(row, col) - mean;
            variance += difference * difference;
        }
        variance /= row_length;
        
        float inverse_std = 1.0f / std::sqrt(variance + epsilon);
        for (std::size_t col = 0; col < row_length; ++col) {
            float normalized = (input.at(row, col) - mean) * inverse_std;
            result.at(row, col) = normalized * weight.data[col] + bias.data[col];  // applied from GPT2's models 
        }
    }
    return result;
}

// GELU activation, tanh approximation
// helps NN determine how much of each neuron's signal to preserve 
// gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// negative numbers squashed towards 0, positive numbers that are big pass through almost unchanged
inline Tensor gelu(const Tensor& input) {
    const float sqrt_two_over_pi = 0.7978845608f;
    Tensor output(input.shape);
    for (std::size_t i = 0; i < input.data.size(); ++i) {
        float x = input.data[i];
        float inner = sqrt_two_over_pi * (x + 0.044715f * x * x * x);
        output.data[i] = 0.5f * x * (1.0f + std::tanh(inner));
    }
    return output;
}

// softmax activation (turns row probabilities that sum to 1)
// forms weights for mixing tokens together
// gives each token a row of scores for how relevant it is
inline Tensor softmax_rows(const Tensor& input) {
    /*
    softmax(x)ᵢ = exp(xᵢ) / Σ exp(xⱼ)
    */
    if (input.shape.size() != 2) {
        throw std::invalid_argument("soft_maxrows: input must be 2D");
    }
    std::size_t num_rows = input.shape[0];
    std::size_t row_length = input.shape[1];
    Tensor output(input.shape);

    for (std::size_t row = 0; row < num_rows; ++row) {
        // computing max
        float row_max = input.at(row, 0);
        for (std::size_t col = 1; col < row_length; ++col) {
            if (input.at(row, col) > row_max) {
                row_max = input.at(row, col);
            }
        }

        float sum = 0.0f;
        for (std::size_t col = 0; col < row_length; ++col) {
            // computing exp(x - max) for each value; adding to running sum
            float shifted_exp = std::exp(input.at(row, col) - row_max);
            output.at(row, col) = shifted_exp;
            sum += shifted_exp;
        }

        for (std::size_t col = 0; col < row_length; ++col) {
            output.at(row, col) /= sum;
        }
    }
    return output;
}

// LINEAR LAYER
// transforms an input vector into an output vector by multiplying it by a weight matrix and adding a bias
inline Tensor linear(const Tensor& input, const Tensor& weight, const Tensor& bias) {
    Tensor output = matmul(input, weight);   // applying weights
    std::size_t num_rows = output.shape[0];
    std::size_t out_features = output.shape[1];
    if (bias.data.size() != out_features) {
        throw std::invalid_argument("linear: bias size must equal out_features");
    }

    for (std::size_t row = 0; row < num_rows; ++row) {
        for (std::size_t col = 0; col < out_features; ++col) {
            output.at(row, col) += bias.data[col];  // adding biases
        }
    }
    return output;
}

// single-attention head: determines how much each token should focus on itself and earlier tokens
inline Tensor attention_head(const Tensor& query, const Tensor& key, const Tensor& value) {
    // getting dimensions
    std::size_t num_tokens = query.shape[0];
    std::size_t head_dim = query.shape[1];

    // scores[i][j] = a matrix telling how much token i should look at token j
    // calculated via Q by K (transpose), divided by sqrt(64)
    Tensor scores = scale(matmul(query, transpose(key)), 1.0f / std::sqrt(static_cast<float>(head_dim)));

    // causal mask: token i may not look at later tokens j > i (because tokens cannot use info from future positions)
    // -infinity becomes exp(-inf) = 0 inside softmax, so those get zero weight.
    const float negative_infinity = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < num_tokens; ++i) {
        for (std::size_t j = i + 1; j < num_tokens; ++j) {
            scores.at(i, j) = negative_infinity;
        }
    }

    Tensor probabilities = softmax_rows(scores);
    return matmul(probabilities, value);
}

// combining single attention head implementation into the full 12-head attention
// for focusing on different relationships between tokens simultaenously
// input is [num_tokens, model_dim], and qkv_weight [model_dim, 3 * model_dim] makes Q | K | V side by side
inline Tensor multi_head_attention(const Tensor& input,
                                   const Tensor& qkv_weight, const Tensor& qkv_bias,
                                   const Tensor& proj_weight, const Tensor& proj_bias,
                                   std::size_t num_heads) {
    std::size_t num_tokens = input.shape[0];
    std::size_t model_dim = input.shape[1];
    if (model_dim % num_heads != 0) {
        throw std::invalid_argument("multi_head_attention: model_dim must divide evenly into heads");
    }
    std::size_t head_dim = model_dim / num_heads;

    Tensor qkv = linear(input, qkv_weight, qkv_bias);  // [num_tokens, 3 * model_dim]

    Tensor combined({num_tokens, model_dim});
    for (std::size_t head = 0; head < num_heads; ++head) {
        std::size_t start_col = head * head_dim;

        // slicing to extract attention head's 64 columns
        Tensor query = slice_columns(qkv, start_col, head_dim);
        Tensor key = slice_columns(qkv, model_dim + start_col, head_dim);
        Tensor value = slice_columns(qkv, 2 * model_dim + start_col, head_dim);

        Tensor head_output = attention_head(query, key, value);

        // put this head's output back into its own columns of the combined result
        for (std::size_t row = 0; row < num_tokens; ++row) {
            for (std::size_t col = 0; col < head_dim; ++col) {
                combined.at(row, start_col + col) = head_output.at(row, col);
            }
        }
    }
    return linear(combined, proj_weight, proj_bias);
}

// GPT-2 feed-forward block: expand to 4x width, GELU, project back.
// input [num_tokens, 768] -> [num_tokens, 3072] -> GELU -> [num_tokens, 768]
inline Tensor mlp(const Tensor& input,
                  const Tensor& fc_weight, const Tensor& fc_bias,
                  const Tensor& proj_weight, const Tensor& proj_bias) {
    Tensor hidden = gelu(linear(input, fc_weight, fc_bias));
    return linear(hidden, proj_weight, proj_bias);
}