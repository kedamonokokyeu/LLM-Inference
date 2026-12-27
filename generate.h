/*
Text generation (run model, pick nxt token, append, repeat).

Here is the structure of the logits object for reference.
                   dog   cat  runs .
The               {1.2, 3.5, 0.8, 2.1},  // Input token 0
The cat           {2.4, 1.1, 4.6, 0.9},  // Input token 1
The cat sleeps    {0.5, 2.3, 1.7, 5.2}   // Input token 2

First row: After "The", the model favors " cat".
Second row: After "The cat", the model favors " runs".
Third row: After "The cat sleeps", the model favors ".".

*/

#pragma once

#include <cstddef>
#include <vector>

#include "gpt2.h"
#include "tensor.h"

// index of the largest value in the last row of logits = the model's top pick
inline std::size_t argmax_last_row(const Tensor& logits) {
    std::size_t last_row = logits.shape[0] - 1;
    std::size_t best_token = 0;                 // updated as better tokens found
    for (std::size_t token = 1; token < logits.shape[1]; ++token) {
        // looping through every vocabulary token, and keep the token with the best score
        if (logits.at(last_row, token) > logits.at(last_row, best_token)) {
            best_token = token;
        }
    }
    return best_token;
}

// greedy decoding: always take the single most likely next token
inline std::vector<std::size_t> generate_greedy(const std::vector<std::size_t>& prompt_ids, std::size_t num_new_tokens, const WeightMap& weights) {
    /*
    gpt2_forward() calculates prediction scores, argmax_last_row() finds the highest-scoring next token.
    Combining both of them to generate multiple tokens.
    */
    std::vector<std::size_t> token_ids = prompt_ids; // copy to add new tokens without modifying original prompt
    for (std::size_t step = 0; step < num_new_tokens; ++step) {
        Tensor logits = gpt2_forward(token_ids, weights); // reruns the whole sequence each step, result is scores for every possible next token
        token_ids.push_back(argmax_last_row(logits)); // find the next highest-scoring token ID, add it to the end of token_ids
    }
    return token_ids; // still not yet readable
}