/*
Sampling: pick the next token at random, weighted by the model's probabilities,
instead of always taking the top one. Makes output varied instead of repetitive.
*/

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

#include "gpt2.h"
#include "tensor.h"

// temperature < 1 sharpes distribution (safer), > 1 flattens it (more random)
// top_k keeps k highest-scoring tokens, otherwise prob. value of 0
inline std::size_t sample_last_row(const Tensor& logits, float temperature, std::size_t top_k, std::mt19937& rng) {
    if (temperature <= 0.0f) {
        throw std::invalid_argument("temperature must be > 0");
    }
    std::size_t vocab_size = logits.shape[1]; 
    std::size_t last_row = logits.shape[0] - 1;
    top_k = std::min(top_k, vocab_size);
    if (top_k == 0) {
        throw std::invalid_argument("top_k must be >= 1");
    }

    std::vector<std::size_t> candidates(vocab_size);
    for (std::size_t token = 0; token < vocab_size; ++token) {
        candidates[token] = token;
    }
    // sorted by prediction scores, but only for the top k (the remaining candidates are left in an unspecified order)
    std::partial_sort(candidates.begin(), candidates.begin() + top_k, candidates.end(),
                      [&](std::size_t a, std::size_t b) {
                          return logits.at(last_row, a) > logits.at(last_row, b);
                      });
    
    // each surviving token, subtract max score to prevent numerical overflow, divide by temperature, apply exponential function
    // softmax over the survivors, with scores divided by temperature
    float max_score = logits.at(last_row, candidates[0]);
    std::vector<float> weights(top_k);
    for (std::size_t i = 0; i < top_k; ++i) {
        float score = logits.at(last_row, candidates[i]);
        weights[i] = std::exp((score - max_score) / temperature);  
    }

    // discrete_distribution normalizes the weights itself and picks index i with prob weights[i]/sum
    std::discrete_distribution<std::size_t> pick(weights.begin(), weights.end());
    return candidates[pick(rng)]; // convert index into token ID
}

inline std::vector<std::size_t> generate_sampled(const std::vector<std::size_t>& prompt_ids,
                                                 std::size_t num_new_tokens,
                                                 const WeightMap& weights,
                                                 float temperature, std::size_t top_k,
                                                 unsigned int seed) {
    std::mt19937 rng(seed);  // same seed -> same "random" choices -> reproducible output
    std::vector<std::size_t> token_ids = prompt_ids;
    for (std::size_t step = 0; step < num_new_tokens; ++step) {
        Tensor logits = gpt2_forward(token_ids, weights);
        token_ids.push_back(sample_last_row(logits, temperature, top_k, rng)); // add selected token ID to sequence
    }
    return token_ids;
}