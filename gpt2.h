/*
GPT-2 model pieces that read their weights from the loaded weights map.
*/

#pragma once

#include <cstddef>
#include <vector>
#include <string>
#include <unordered_map>

#include "layers.h"
#include "ops.h"
#include "tensor.h"

// mapping weight names to tensors
using WeightMap = std::unordered_map<std::string, Tensor>;

inline const Tensor& block_weight(const WeightMap& weights, std::size_t layer_index, const std::string& name) {
    // helping retrieve a particular weight tensor
    return weights.at("transformer.h." + std::to_string(layer_index) + "." + name);
}

inline Tensor transformer_block(const Tensor& input, const WeightMap& weights, std::size_t layer_index) {
    const std::size_t num_heads = 12;

    // retrieve weight tensors & normalizing the input
    Tensor attention_input = layernorm(input,
                                       block_weight(weights, layer_index, "ln_1.weight"),
                                       block_weight(weights, layer_index, "ln_1.bias"));

    // run multi-head attention
    Tensor attention_output = multi_head_attention(attention_input,
                                                   block_weight(weights, layer_index, "attn.c_attn.weight"),
                                                   block_weight(weights, layer_index, "attn.c_attn.bias"),
                                                   block_weight(weights, layer_index, "attn.c_proj.weight"),
                                                   block_weight(weights, layer_index, "attn.c_proj.bias"),
                                                   num_heads);

    // adding input with attention output
    Tensor after_attention = add(input, attention_output);

    // run implemented MLP after normalization
    Tensor mlp_input = layernorm(after_attention,
                                 block_weight(weights, layer_index, "ln_2.weight"),
                                 block_weight(weights, layer_index, "ln_2.bias"));
    Tensor mlp_output = mlp(mlp_input,
                            block_weight(weights, layer_index, "mlp.c_fc.weight"),
                            block_weight(weights, layer_index, "mlp.c_fc.bias"),
                            block_weight(weights, layer_index, "mlp.c_proj.weight"),
                            block_weight(weights, layer_index, "mlp.c_proj.bias"));
    return add(after_attention, mlp_output);
}

// GPT-2 forward pass: token ids -> logits [num_tokens, vocab_size]
// logits[t][v] = score for "token v comes right after position t"
// for every position, one score per vocabulary word saying how likely that word is to come next
inline Tensor gpt2_forward(const std::vector<std::size_t>& token_ids, const WeightMap& weights) {
    const std::size_t num_layers = 12;

    // token embedding + position embedding
    const Tensor& token_embedding = weights.at("transformer.wte.weight"); // [50257, 768]
    const Tensor& position_embedding = weights.at("transformer.wpe.weight"); // [1024, 768]
    std::size_t num_tokens = token_ids.size();
    std::size_t model_dim = token_embedding.shape[1];

    Tensor hidden({num_tokens, model_dim});   // stores numerical representation of every token
    for (std::size_t position = 0; position < num_tokens; ++position) {
        std::size_t token = token_ids[position];
        for (std::size_t col = 0; col < model_dim; ++col) {
            hidden.at(position, col) = token_embedding.at(token, col) + position_embedding.at(position, col);  // so each token has information about identity & position
        }
    }

    for (std::size_t layer = 0; layer < num_layers; ++layer) {
        hidden = transformer_block(hidden, weights, layer);
    }

    hidden = layernorm(hidden, weights.at("transformer.ln_f.weight"), weights.at("transformer.ln_f.bias"));

    // GPT-2 reuses the token embedding as the output layer
    // after the 12 transformer blocks, each token has 768 numbers representing its context
        // transpose the token_embedding for matrix multiplication (dot product between final 768-number representation and token embedding)
        // larger dot product = higher score for vocab token (vector projection, tells you how much one vector points in the direction of another)
        // therefore, it represents how strongly the hiedn representation aligns with a token's learned embedding
    return matmul(hidden, transpose(token_embedding));
}